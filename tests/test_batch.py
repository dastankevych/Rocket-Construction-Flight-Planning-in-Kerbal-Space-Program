"""Cluster runner, reward and GRPO reward function (simulator.batch)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

import simulator
from simulator.batch import (
    REWARD_PARAMS,
    AnswerParseError,
    SimPool,
    compute_reward,
    evaluate,
    extract_answer,
    make_grpo_reward,
)
from simulator.kerbin_sim import SimResult

REPO = Path(__file__).resolve().parent.parent
UPPER = ["PAYLOAD_1.2T", "TANK_FLT400", "ENG_TERRIER"]
BOOSTER = ["DECOUPLER", "TANK_FLT800", "ENG_SWIVEL", "FINS_BASIC", "SYM_X4"]
MISSION = {
    "payload": {"mass_t": 1.2},
    "milestones": [{"type": "ORBIT", "body": "KERBIN", "alt_km": 85, "inc_deg": 0}],
    "constraints": {},
}
PLAN = {
    "launch_azimuth_deg": 90,
    "gravity_turn_start_m": 1000,
    "initial_pitch_deg": 16,
    "max_q_throttle_pct": 75,
    "milestone_burns": [{"milestone_idx": 0, "action": "CIRCULARIZE"}],
}


def rocket(upper: list[str] = UPPER, booster: list[str] = BOOSTER) -> dict:
    return {"stages_top_down": [{"parts": upper}, {"parts": booster}]}


def answer(r: object, p: object, think: str = "") -> str:
    return f"<think>{think}</think><rocket>{json.dumps(r)}</rocket><flight_plan>{json.dumps(p)}</flight_plan>"


def mission(**constraints) -> dict:
    return {**MISSION, "constraints": {**MISSION["constraints"], **constraints}}


# ------------------------------------------------------------------------------ reward
def test_reward_tiers_are_ordered_and_invalid_output_is_strictly_worst() -> None:
    def reward(m=MISSION, r=None, p=PLAN, **kw):
        return evaluate(m, completion=answer(r or rocket(), p), **kw)

    success = reward()
    assert success["verdict"] == "ORBIT"
    assert success["reward"] == REWARD_PARAMS["SUCCESS"]
    budget = reward(m=mission(max_budget=20_000))
    assert budget["reward"] > REWARD_PARAMS["SUCCESS"]  # efficiency bonus for a cheap rocket

    mismatch = reward(m={**MISSION, "milestones": [{**MISSION["milestones"][0], "inc_deg": 40}]})
    assert mismatch["status"] == "ORBIT_MISMATCH"
    assert 1.0 <= mismatch["reward"] <= 2.0

    flip = reward(r=rocket(booster=[*BOOSTER[:3], "SRB_HAMMER", "SYM_X2"]))  # no fins, 33 kPa
    assert flip["verdict"] == "ERR_AERO_FLIP"
    assert -1.0 <= flip["reward"] <= 1.0

    pad = reward(r=rocket(booster=["DECOUPLER", "TANK_FLT800", "ENG_TERRIER"]))
    assert pad["verdict"] == "ERR_LOW_TWR"
    assert pad["reward"] == REWARD_PARAMS["NO_LIFTOFF"]

    # KSP has no G-limit: a legacy max_g constraint is ignored, never scored as a violation.
    srb = reward(m=mission(max_g=2.0), r=rocket(booster=[*BOOSTER, "SRB_HAMMER", "SYM_X2"]))
    assert srb["verdict"] != "ERR_G_LIMIT" and srb["max_g"] > 2.0
    assert -1.0 <= srb["reward"] <= REWARD_PARAMS["SUCCESS"]

    # No lift-off (-1.5) plus a budget violation (-2.5) would undercut invalid output: floored.
    broke = reward(
        m=mission(max_budget=1_000),
        r=rocket(booster=["DECOUPLER", "TANK_FLT800", "ENG_TERRIER"]),
    )
    assert broke["reward"] == REWARD_PARAMS["VALID_FLOOR"]

    invalid = [
        evaluate(MISSION, completion="no answer at all"),
        evaluate(MISSION, completion=answer(rocket(upper=["PAYLOAD_1.2T", "ENG_WARP"]), PLAN)),
        evaluate(mission(), completion=answer(rocket(), {**PLAN, "initial_pitch_deg": 120})),
    ]
    assert all(row["reward"] == REWARD_PARAMS["INVALID"] for row in invalid)
    valid = [success, budget, mismatch, flip, pad, srb, broke]
    assert max(r["reward"] for r in invalid) < min(r["reward"] for r in valid)
    assert pad["reward"] < flip["reward"] < mismatch["reward"] < success["reward"]


def test_reward_guards_hold_at_the_extremes() -> None:
    from simulator.orbit import OrbitalElements

    far = OrbitalElements(
        sma_m=1e9, ecc=0.5, inc_deg=90.0, ap_alt_m=1.5e9, pe_alt_m=5e8, period_s=1e6
    )
    wild = SimResult(
        success=False, status="ORBIT_MISMATCH", error_code="ERR_ALT_MISMATCH", orbit=far
    )
    assert compute_reward(MISSION, wild) == REWARD_PARAMS["MISMATCH_BASE"] - 1.0
    worst_valid = SimResult(
        success=False,
        status="FAILED",
        error_code="ERR_BUDGET",
        violations=("ERR_BUDGET", "ERR_MASS_LIMIT"),
        launch_twr=0.5,
    )
    assert compute_reward(MISSION, worst_valid) == REWARD_PARAMS["VALID_FLOOR"]
    assert compute_reward(MISSION, None) == REWARD_PARAMS["INVALID"] < REWARD_PARAMS["VALID_FLOOR"]


# ----------------------------------------------------------------------------- parsing
def test_only_the_final_answer_after_think_counts() -> None:
    good, bad = rocket(), rocket(upper=["PAYLOAD_1.2T"])
    draft = f"<rocket>{json.dumps(bad)}</rocket><flight_plan>{json.dumps(PLAN)}</flight_plan>"
    r, _ = extract_answer(answer(good, PLAN, think=draft))
    assert r == good
    with pytest.raises(AnswerParseError):  # a draft inside <think> is not an answer
        extract_answer(f"<think>{answer(good, PLAN)}</think> I give up")
    two = answer(bad, PLAN) + f"<rocket>{json.dumps(good)}</rocket>"
    assert extract_answer(two)[0] == good  # last block wins
    single = "</think>" + json.dumps({"rocket": good, "flight_plan": PLAN})
    assert extract_answer(single) == (good, PLAN)


@pytest.mark.parametrize(
    "plan_text",
    [
        '{"launch_azimuth_deg": NaN, "gravity_turn_start_m": 1000, "initial_pitch_deg": 16}',
        '{"launch_azimuth_deg": 90, "gravity_turn_start_m": 1e400, "initial_pitch_deg": 16}',
        '{"launch_azimuth_deg": 90, "gravity_turn_start_m": 1000, "initial_pitch_deg": Infinity}',
    ],
)
def test_non_finite_numbers_are_invalid_output(plan_text: str) -> None:
    completion = f"<rocket>{json.dumps(rocket())}</rocket><flight_plan>{plan_text}</flight_plan>"
    row = evaluate(MISSION, completion=completion)
    assert row["reward"] == REWARD_PARAMS["INVALID"]
    assert not row["sim_exception"]


GARBAGE = [
    "",
    "<rocket></rocket><flight_plan></flight_plan>",
    "<rocket>[]</rocket><flight_plan>{}</flight_plan>",
    answer({"stages_top_down": "abc"}, PLAN),
    answer({"stages_top_down": [[1, 2, 3]]}, PLAN),
    answer({"stages_top_down": [{"parts": UPPER, "stage": "x"}]}, PLAN),
    answer({"stages_top_down": [{"parts": UPPER, "stage": 1e400}]}, PLAN),
    answer({"stages_top_down": [{"parts": UPPER}] * 7}, PLAN),
    answer({"stages_top_down": [{"parts": ["TANK_FLT800"] * 33}]}, PLAN),
    answer({"stages_top_down": [{"parts": {"a": 1}}]}, PLAN),
    answer(rocket(), []),
    answer(rocket(), {**PLAN, "milestone_burns": "x"}),
    answer(rocket(), {**PLAN, "milestone_burns": [{"milestone_idx": 5, "action": "CIRCULARIZE"}]}),
    answer(rocket(), {**PLAN, "gravity_turn_start_m": 90_000}),
    answer(rocket(), {**PLAN, "max_q_throttle_pct": "fast"}),
    "<rocket>" + "[" * 100_000 + "</rocket><flight_plan>{}</flight_plan>",
]


@pytest.mark.parametrize("completion", GARBAGE)
def test_model_garbage_scores_invalid_without_simulator_exceptions(completion: str) -> None:
    row = evaluate(MISSION, completion=completion)
    assert row["reward"] == REWARD_PARAMS["INVALID"], row
    assert not row["sim_exception"], row.get("traceback")


# ------------------------------------------------------------------------- GRPO + pool
def test_grpo_reward_reads_mission_column_or_prompt_and_conversational_completions() -> None:
    reward_fn = make_grpo_reward(workers=1)
    prompt = f"<mission>{json.dumps(MISSION)}</mission>"
    good = answer(rocket(), PLAN)
    completions = [
        [{"role": "assistant", "content": good}],
        [{"role": "assistant", "content": "?"}],
    ]
    from_prompt = reward_fn(prompts=[prompt, prompt], completions=completions)
    assert from_prompt == [REWARD_PARAMS["SUCCESS"], REWARD_PARAMS["INVALID"]]
    from_column = reward_fn(
        prompts=["", ""], completions=[good, "?"], mission=[json.dumps(MISSION), MISSION]
    )
    assert from_column == from_prompt
    assert all(isinstance(x, float) for x in from_column)
    with pytest.raises(ValueError, match="invalid mission"):
        reward_fn(prompts=[""], completions=[good], mission=[{"milestones": []}])


def test_pool_results_equal_sequential_results() -> None:
    jobs = [
        {
            "id": i,
            "mission": MISSION,
            "rocket": rocket(),
            "flight_plan": {**PLAN, "initial_pitch_deg": 6 + 3 * i},
        }
        for i in range(8)
    ]
    with SimPool(1) as seq:
        expected = seq.map(jobs)
    with SimPool(2) as par:
        assert par.map(jobs) == expected
    assert {r["sim_version"] for r in expected} == {simulator.SIM_VERSION}
    assert len(simulator.SIM_VERSION) == 12


def test_sim_version_ignores_line_endings(tmp_path: Path) -> None:
    for p in (REPO / "src" / "simulator").glob("*.py"):
        text = p.read_bytes().replace(b"\r\n", b"\n")
        (tmp_path / "lf").mkdir(exist_ok=True)
        (tmp_path / "crlf").mkdir(exist_ok=True)
        (tmp_path / "lf" / p.name).write_bytes(text)
        (tmp_path / "crlf" / p.name).write_bytes(text.replace(b"\n", b"\r\n"))
    lf = simulator.source_version(tmp_path / "lf")
    assert lf == simulator.source_version(tmp_path / "crlf") == simulator.SIM_VERSION


def test_default_workers_respects_the_job_cpu_allocation(monkeypatch: pytest.MonkeyPatch) -> None:
    from simulator import batch

    monkeypatch.delenv("KERBIN_SIM_WORKERS", raising=False)
    monkeypatch.setattr(batch.os, "cpu_count", lambda: 128)  # whole node
    monkeypatch.setattr(batch.os, "sched_getaffinity", lambda pid: set(range(8)), raising=False)
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "2")
    assert batch.default_workers() == 4  # 8 allocated CPUs / 2 ranks, not 128 / 2
    monkeypatch.setenv("KERBIN_SIM_WORKERS", "3")
    assert batch.default_workers() == 3


def test_cli_runs_with_the_standard_library_only(tmp_path: Path) -> None:
    rows = [
        {"id": "a", "mission": MISSION, "completion": answer(rocket(), PLAN)},
        {"id": "b", "mission": MISSION, "rocket": rocket(), "flight_plan": PLAN},
        {"id": "c", "mission": MISSION, "completion": "garbage"},
        {"id": "d", "mission": {"milestones": []}, "completion": "x"},
    ]
    src, out = tmp_path / "in.jsonl", tmp_path / "out.jsonl"
    src.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    env = {**os.environ, "PYTHONPATH": str(REPO / "src")}
    # -S: no site-packages, so any third-party import in the simulator would fail here.
    cmd = [
        sys.executable,
        "-S",
        "-m",
        "simulator.batch",
        "run",
        str(src),
        str(out),
        "--workers",
        "2",
    ]
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=120, check=False)
    assert proc.returncode == 0, proc.stderr
    got = {r["id"]: r for r in map(json.loads, out.read_text(encoding="utf-8").splitlines())}
    assert got["a"]["verdict"] == got["b"]["verdict"] == "ORBIT"
    assert got["c"]["reward"] == REWARD_PARAMS["INVALID"]
    assert got["d"]["status"] == "MISSION_INVALID"
    assert "invalid missions" in proc.stderr
    val = subprocess.run(
        [sys.executable, "-S", "-m", "simulator.batch", "validate", str(src)],
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert val.returncode == 1 and "line 4" in val.stderr
