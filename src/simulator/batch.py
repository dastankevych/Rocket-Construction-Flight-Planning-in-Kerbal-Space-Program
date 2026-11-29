"""Run kerbin_sim at scale without the game: batch evaluation, rewards and a GRPO reward function.

Pure standard library (runs on any CPU node; `python -S` works). Three ways in:

* CLI, JSONL in -> JSONL out, all cores:
      PYTHONPATH=src python -m simulator.batch run in.jsonl out.jsonl [--workers N] [--telemetry]
      PYTHONPATH=src python -m simulator.batch validate missions.jsonl
  Input rows: {"id"?, "mission": {...}} plus either "completion": "<model text>" or
  "rocket" + "flight_plan" objects. Each output row carries the verdict, the reward,
  key flight numbers and `sim_version`.
* Python: `evaluate(mission, completion=...)` for one sample, `SimPool(workers).map(jobs)` for many.
* TRL GRPOTrainer: `reward_funcs=[make_grpo_reward()]`; the mission comes from a `mission` dataset
  column (keep `remove_unused_columns=False`) or is parsed from the prompt's <mission> block.

Model outputs can never crash a run: anything malformed scores the invalid-output reward, and
unexpected simulator exceptions are scored the same but flagged `sim_exception` (a simulator bug
to report). Malformed *missions* are generator bugs: `validate` them before training.

Reward (docs/07 section 3), with two guards so a valid rocket never scores below invalid output:
    invalid output / forbidden part                     -3.0
    no lift-off (launch TWR < 1)                        -1.5
    flew and failed (flip, spin, crash, short dV ...)   -1 .. +1 by progress (altitude, speed)
    stable orbit but wrong altitude / inclination       +2 - penalty, penalty capped at 1
    mission achieved                                    +10 (+ efficiency bonus if no violation)
    budget / launch-mass violation                      -2.5 on top (no G-limit: KSP has none)
    any valid design is floored at VALID_FLOOR (-2.9) > -3.0
"""

from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import os
import re
import sys
import time
import traceback
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

from simulator import SIM_VERSION
from simulator.constants import KERBIN_CONSTANTS
from simulator.kerbin_sim import SimResult, simulate_mission
from simulator.mission import parse_mission
from simulator.orbit import MU, R_KERBIN

REWARD_PARAMS: dict[str, float] = {
    "INVALID": -3.0,
    "NO_LIFTOFF": -1.5,
    "FAILED_MIN": -1.0,
    "FAILED_MAX": 1.0,
    "MISMATCH_BASE": 2.0,
    "MISMATCH_PENALTY_CAP": 1.0,  # keeps the mismatch tier in [+1, +2], above every failed flight
    "MISMATCH_PENALTY_PER_TOL": 0.25,  # penalty per tolerance-width of Ap/Pe or inclination error
    "SUCCESS": 10.0,
    "VIOLATION": -2.5,
    "EFFICIENCY_COST": 2.0,
    "EFFICIENCY_MASS": 1.0,
    "VALID_FLOOR": -2.9,  # any parseable, valid design scores above invalid output
}
_VIOLATIONS = ("ERR_BUDGET", "ERR_MASS_LIMIT")


class AnswerParseError(ValueError):
    """The completion does not contain a parseable <rocket> + <flight_plan> answer."""


# ----------------------------------------------------------------------------- parsing
def _reject_constant(name: str) -> float:
    raise ValueError(f"non-finite JSON number {name}")


def _loads(text: str) -> Any:
    return json.loads(text, parse_constant=_reject_constant)


def _last_block(text: str, tag: str) -> str | None:
    matches = re.findall(rf"<{tag}>(.*?)</{tag}>", text, flags=re.DOTALL)
    return matches[-1] if matches else None


def extract_answer(completion: str) -> tuple[Any, Any]:
    """(rocket, flight_plan) from a model completion.

    Only the text after the last </think> counts (drafts inside the reasoning are ignored), and the
    last <rocket>/<flight_plan> blocks win. Falls back to one JSON object holding "rocket" and
    "flight_plan" (the docs/00 section 3.2 layout). JSON is strict: NaN / Infinity are rejected.
    """
    if not isinstance(completion, str):
        raise AnswerParseError("completion is not text")
    answer = completion.rsplit("</think>", 1)[-1]
    rocket_txt, plan_txt = _last_block(answer, "rocket"), _last_block(answer, "flight_plan")
    try:
        if rocket_txt is not None and plan_txt is not None:
            return _loads(rocket_txt), _loads(plan_txt)
        start, end = answer.find("{"), answer.rfind("}")
        if start != -1 and end > start:
            obj = _loads(answer[start : end + 1])
            if isinstance(obj, Mapping) and "rocket" in obj and "flight_plan" in obj:
                return obj["rocket"], obj["flight_plan"]
    except (ValueError, RecursionError) as exc:
        raise AnswerParseError(f"bad JSON in answer: {exc}") from exc
    raise AnswerParseError("no <rocket> and <flight_plan> blocks in the answer")


def extract_mission(prompt: str) -> dict:
    """The mission JSON from a prompt's <mission>...</mission> block (last one wins)."""
    block = _last_block(prompt, "mission")
    if block is None:
        raise ValueError("prompt has no <mission> block")
    return _loads(block)


def _text(message: Any) -> str:
    """Plain text of a TRL prompt/completion (string, or conversational list of messages)."""
    if isinstance(message, str):
        return message
    if isinstance(message, Sequence):
        return "\n".join(m.get("content", "") for m in message if isinstance(m, Mapping))
    if isinstance(message, Mapping):
        return str(message.get("content", ""))
    return ""


# ------------------------------------------------------------------------------ reward
def compute_reward(mission: Mapping[str, Any], result: SimResult | None) -> float:
    """docs/07 reward for one simulated (or invalid, result=None) answer; see module docstring."""
    rp = REWARD_PARAMS
    if result is None or result.status == "INVALID":
        return rp["INVALID"]
    violations = [v for v in result.violations if v in _VIOLATIONS]
    if result.status == "ORBIT" and not violations:
        return rp["SUCCESS"] + _efficiency_bonus(mission, result)
    if result.status == "ORBIT":
        base = rp["SUCCESS"]
    elif result.status == "ORBIT_MISMATCH":
        base = rp["MISMATCH_BASE"] - min(
            rp["MISMATCH_PENALTY_CAP"], _mismatch_penalty(mission, result)
        )
    elif result.launch_twr < 1.0:  # held on the pad; a rocket that falls back later scores progress
        base = rp["NO_LIFTOFF"]
    else:
        base = rp["FAILED_MIN"] + (rp["FAILED_MAX"] - rp["FAILED_MIN"]) * flight_progress(
            mission, result
        )
    if violations:
        base += rp["VIOLATION"]
    return max(rp["VALID_FLOOR"], base)


def flight_progress(mission: Mapping[str, Any], result: SimResult) -> float:
    """0..1: half for altitude reached (vs the atmosphere edge), half for horizontal speed
    (vs circular speed at the target altitude)."""
    alt_target = float(mission["milestones"][0]["alt_km"]) * 1000.0
    v_circ = math.sqrt(MU / (R_KERBIN + alt_target))
    alt_part = min(1.0, max(0.0, result.max_alt_m / KERBIN_CONSTANTS["ATM_HEIGHT_M"]))
    speed_part = min(1.0, max(0.0, result.max_horizontal_speed_ms / v_circ))
    return 0.5 * alt_part + 0.5 * speed_part


def _mismatch_penalty(mission: Mapping[str, Any], result: SimResult) -> float:
    ms = parse_mission(mission).milestones[0]
    orbit = result.orbit
    alt_err = max(abs(orbit.ap_alt_m - ms.alt_m), abs(orbit.pe_alt_m - ms.alt_m))
    inc_err = abs(orbit.inc_deg - ms.inc_deg)
    over_alt = max(0.0, alt_err / ms.alt_tolerance_m - 1.0)
    over_inc = max(0.0, inc_err / ms.inc_tolerance_deg - 1.0)
    return REWARD_PARAMS["MISMATCH_PENALTY_PER_TOL"] * (over_alt + over_inc)


def _efficiency_bonus(mission: Mapping[str, Any], result: SimResult) -> float:
    c = mission.get("constraints", {}) or {}
    bonus = 0.0
    if c.get("max_budget"):
        bonus += REWARD_PARAMS["EFFICIENCY_COST"] * max(
            0.0, 1.0 - result.cost / float(c["max_budget"])
        )
    if c.get("max_start_mass_t"):
        frac = result.start_mass_t / float(c["max_start_mass_t"])
        bonus += REWARD_PARAMS["EFFICIENCY_MASS"] * max(0.0, 1.0 - frac)
    return bonus


# ---------------------------------------------------------------------------- evaluate
def evaluate(
    mission: Mapping[str, Any],
    *,
    completion: str | None = None,
    rocket: Any = None,
    flight_plan: Any = None,
    telemetry: bool = False,
) -> dict:
    """Simulate one answer and score it. Never raises for model-side problems.

    Raises ValueError only for an invalid *mission* (a data-generator bug).
    """
    parse_mission(mission)  # mission bugs surface here, outside the reward path
    row: dict[str, Any] = {"sim_version": SIM_VERSION, "sim_exception": False}
    try:
        if completion is not None:
            rocket, flight_plan = extract_answer(completion)
        result = simulate_mission(mission, rocket, flight_plan, record_telemetry=telemetry)
    except AnswerParseError as exc:
        row.update(
            verdict="ERR_INVALID_DESIGN",
            status="INVALID",
            detail=str(exc),
            reward=REWARD_PARAMS["INVALID"],
        )
        return row
    except Exception as exc:  # noqa: BLE001 - a model output must never kill the run
        row.update(
            verdict="ERR_INVALID_DESIGN",
            status="INVALID",
            detail=f"simulator exception {type(exc).__name__}: {exc}",
            reward=REWARD_PARAMS["INVALID"],
            sim_exception=True,
            traceback=traceback.format_exc(limit=4),
        )
        return row
    orbit = result.orbit
    row.update(
        verdict="ORBIT" if result.success else (result.error_code or result.status),
        status=result.status,
        error_code=result.error_code,
        violations=list(result.violations),
        detail=result.error_detail,
        reward=compute_reward(mission, result),
        max_g=round(result.max_g, 4),
        max_q_pa=round(result.max_q_pa, 1),
        max_alt_m=round(result.max_alt_m, 1),
        flight_time_s=round(result.flight_time_s, 2),
        cost=result.cost,
        start_mass_t=round(result.start_mass_t, 4),
        launch_twr=round(result.launch_twr, 4),
        dv_remaining_vac_ms=round(result.dv_remaining_vac_ms, 1),
        orbit=None
        if orbit is None
        else {
            "pe_km": round(orbit.pe_alt_m / 1000, 3) if math.isfinite(orbit.pe_alt_m) else None,
            "ap_km": round(orbit.ap_alt_m / 1000, 3) if math.isfinite(orbit.ap_alt_m) else None,
            "inc_deg": round(orbit.inc_deg, 4) if math.isfinite(orbit.inc_deg) else None,
        },
    )
    if telemetry:
        row["events"] = [[e.t, e.kind, round(e.alt_m, 1), e.message] for e in result.events]
        row["telemetry"] = [
            {k: (round(v, 4) if isinstance(v, float) else v) for k, v in vars(s).items()}
            for s in result.telemetry
        ]
    return row


def _evaluate_job(job: Mapping[str, Any]) -> dict:
    """Pool worker: one JSONL row in, one result row out (mission errors reported, not raised)."""
    out: dict[str, Any] = {"id": job.get("id")}
    try:
        out.update(
            evaluate(
                job["mission"],
                completion=job.get("completion"),
                rocket=job.get("rocket"),
                flight_plan=job.get("flight_plan"),
                telemetry=bool(job.get("telemetry")),
            )
        )
    except (KeyError, ValueError, TypeError) as exc:
        out.update(
            verdict="MISSION_INVALID",
            status="MISSION_INVALID",
            detail=str(exc),
            reward=None,
            sim_version=SIM_VERSION,
        )
    return out


# -------------------------------------------------------------------------------- pool
def default_workers() -> int:
    """KERBIN_SIM_WORKERS, else the CPUs this job may use split across local training ranks.

    CPU affinity (Linux) respects Slurm/cgroup allocations; os.cpu_count() would count the
    whole node and oversubscribe it.
    """
    env = os.environ.get("KERBIN_SIM_WORKERS")
    if env:
        return max(1, int(env))
    if hasattr(os, "sched_getaffinity"):
        cpus = len(os.sched_getaffinity(0))
    else:
        cpus = os.cpu_count() or 1
    ranks = int(os.environ.get("LOCAL_WORLD_SIZE", "1") or 1)
    return max(1, cpus // max(1, ranks))


class SimPool:
    """Persistent process pool for simulations. Uses `spawn` (safe after CUDA init); with one
    worker it runs in-process. Create it once and reuse it; close it (or use `with`) at the end."""

    def __init__(self, workers: int | None = None) -> None:
        self.workers = workers or default_workers()
        self._pool = mp.get_context("spawn").Pool(self.workers) if self.workers > 1 else None

    def map(self, jobs: Iterable[Mapping[str, Any]], chunksize: int | None = None) -> list[dict]:
        jobs = list(jobs)
        if self._pool is None:
            return [_evaluate_job(j) for j in jobs]
        chunk = chunksize or max(1, len(jobs) // (self.workers * 4))
        return self._pool.map(_evaluate_job, jobs, chunksize=chunk)

    def imap(self, jobs: Iterable[Mapping[str, Any]], chunksize: int = 8):
        if self._pool is None:
            return (_evaluate_job(j) for j in jobs)
        return self._pool.imap(_evaluate_job, jobs, chunksize=chunksize)

    def close(self) -> None:
        if self._pool is not None:
            self._pool.close()
            self._pool.join()
            self._pool = None

    def __enter__(self) -> SimPool:  # noqa: PYI034 - typing.Self needs Python 3.11
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


# ------------------------------------------------------------------------- TRL reward
def make_grpo_reward(pool: SimPool | None = None, workers: int | None = None):
    """A TRL GRPOTrainer reward function: reward(prompts, completions, **kwargs) -> list[float].

    The mission comes from a `mission` dataset column (dict or JSON string; set
    `remove_unused_columns=False`) or, failing that, from the <mission> block of the prompt.
    The simulation pool is created on first use and reused for the whole run.
    """
    state: dict[str, SimPool | None] = {"pool": pool}

    def kerbin_sim_reward(
        prompts: Sequence[Any], completions: Sequence[Any], **kwargs: Any
    ) -> list[float]:
        missions = kwargs.get("mission")
        jobs = []
        for i, completion in enumerate(completions):
            if missions is not None:
                m = missions[i]
                mission = _loads(m) if isinstance(m, str) else m
            else:
                mission = extract_mission(_text(prompts[i]))
            jobs.append({"mission": mission, "completion": _text(completion)})
        if state["pool"] is None:
            state["pool"] = SimPool(workers)
        rows = state["pool"].map(jobs)
        bad = [r for r in rows if r.get("status") == "MISSION_INVALID"]
        if bad:
            raise ValueError(f"invalid mission in the training data: {bad[0]['detail']}")
        return [float(r["reward"]) for r in rows]

    return kerbin_sim_reward


# --------------------------------------------------------------------------------- CLI
def _read_jsonl(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def cmd_run(args: argparse.Namespace) -> None:
    jobs = _read_jsonl(args.input)
    if args.telemetry:
        for j in jobs:
            j["telemetry"] = True
    t0 = time.perf_counter()
    verdicts: Counter[str] = Counter()
    rewards, sim_bugs = [], 0
    with SimPool(args.workers) as pool, open(args.output, "w", encoding="utf-8") as out:
        chunk = max(1, min(64, len(jobs) // (pool.workers * 4)))
        for row in pool.imap(jobs, chunksize=chunk):
            out.write(json.dumps(row) + "\n")
            verdicts[row["verdict"]] += 1
            sim_bugs += bool(row.get("sim_exception"))
            if row.get("reward") is not None:
                rewards.append(row["reward"])
    dt = time.perf_counter() - t0
    print(
        f"{len(jobs)} flights in {dt:.1f} s ({len(jobs) / max(dt, 1e-9):.0f}/s, "
        f"{pool.workers} workers), sim_version {SIM_VERSION}",
        file=sys.stderr,
    )
    print("verdicts: " + ", ".join(f"{k}={v}" for k, v in verdicts.most_common()), file=sys.stderr)
    if rewards:
        print(f"mean reward {sum(rewards) / len(rewards):.3f}", file=sys.stderr)
    if sim_bugs:
        print(f"WARNING: {sim_bugs} simulator exceptions (see 'traceback' fields)", file=sys.stderr)
    if verdicts.get("MISSION_INVALID"):
        print(
            f"WARNING: {verdicts['MISSION_INVALID']} invalid missions (generator bug)",
            file=sys.stderr,
        )


def cmd_validate(args: argparse.Namespace) -> None:
    bad = 0
    for i, row in enumerate(_read_jsonl(args.input)):
        try:
            parse_mission(row.get("mission", row))
        except (KeyError, ValueError, TypeError) as exc:
            bad += 1
            print(f"line {i + 1}: {exc}", file=sys.stderr)
    print(f"{bad} invalid mission(s)", file=sys.stderr)
    raise SystemExit(1 if bad else 0)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(
        prog="python -m simulator.batch",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="simulate and score every row of a JSONL file")
    r.add_argument("input")
    r.add_argument("output")
    r.add_argument(
        "--workers", type=int, default=None, help="default: KERBIN_SIM_WORKERS or all cores"
    )
    r.add_argument(
        "--telemetry", action="store_true", help="include events + telemetry (Long Context data)"
    )
    r.set_defaults(func=cmd_run)
    v = sub.add_parser("validate", help="check that every mission in a JSONL file parses")
    v.add_argument("input")
    v.set_defaults(func=cmd_validate)
    args = ap.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
