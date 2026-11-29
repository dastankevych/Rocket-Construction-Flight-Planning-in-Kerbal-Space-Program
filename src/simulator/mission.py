"""Typed views of the `<mission>` and `<flight_plan>` JSON contracts (docs/00 3, docs/04 3).

Mission JSON is produced by our own generators, so malformed missions raise `ValueError`.
Flight plans and rockets come from the model, so their defects raise `DesignError`, which the
simulator converts into an `ERR_INVALID_DESIGN` result instead of crashing a training loop.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from simulator.constants import KERBIN_CONSTANTS, SIM_PARAMS


class DesignError(ValueError):
    """The model's rocket or flight plan is structurally invalid (-> ERR_INVALID_DESIGN)."""


SUPPORTED_MILESTONES = ("ORBIT",)
SUPPORTED_TRIGGERS = ("AT_APOAPSIS",)
SUPPORTED_ATTITUDES = ("PROGRADE",)
SUPPORTED_ACTIONS = ("CIRCULARIZE",)


@dataclass(frozen=True)
class OrbitMilestone:
    """Reach a closed orbit around Kerbin at `alt_km` (circular) with inclination `inc_deg`."""

    alt_km: float
    inc_deg: float = 0.0
    body: str = "KERBIN"
    alt_tol_km: float | None = None
    inc_tol_deg: float | None = None

    @property
    def alt_m(self) -> float:
        return self.alt_km * 1000.0

    @property
    def alt_tolerance_m(self) -> float:
        if self.alt_tol_km is not None:
            return self.alt_tol_km * 1000.0
        return max(SIM_PARAMS["ALT_TOL_MIN_M"], SIM_PARAMS["ALT_TOL_FRAC"] * self.alt_m)

    @property
    def inc_tolerance_deg(self) -> float:
        return self.inc_tol_deg if self.inc_tol_deg is not None else SIM_PARAMS["INC_TOL_DEG"]


@dataclass(frozen=True)
class Constraints:
    max_budget: float | None = None
    max_start_mass_t: float | None = None


@dataclass(frozen=True)
class Mission:
    payload_mass_t: float
    milestones: tuple[OrbitMilestone, ...]
    constraints: Constraints = Constraints()
    available_parts: tuple[str, ...] | None = None  # None = whole catalog allowed
    crew: int = 0


@dataclass(frozen=True)
class MilestoneBurn:
    milestone_idx: int
    trigger: str = "AT_APOAPSIS"
    attitude: str = "PROGRADE"
    action: str = "CIRCULARIZE"
    throttle_pct: float = 100.0
    target_pe_km: float | None = None


@dataclass(frozen=True)
class FlightPlan:
    launch_azimuth_deg: float
    gravity_turn_start_m: float
    initial_pitch_deg: float
    max_q_throttle_pct: float = 100.0
    milestone_burns: tuple[MilestoneBurn, ...] = ()


def _opt_float(d: Mapping[str, Any], key: str) -> float | None:
    val = d.get(key)
    return None if val is None else float(val)


def parse_mission(data: Mapping[str, Any] | Mission) -> Mission:
    if isinstance(data, Mission):
        return data
    payload = data.get("payload", {}) or {}
    payload_mass = float(payload.get("mass_t", 0.0))
    if payload_mass < 0.0:
        raise ValueError(f"payload.mass_t must be >= 0, got {payload_mass}")

    raw_ms = data.get("milestones") or []
    if len(raw_ms) != 1:
        raise ValueError(
            f"Exactly one ORBIT milestone is supported for now, got {len(raw_ms)} milestones"
        )
    milestones: list[OrbitMilestone] = []
    min_alt_km = KERBIN_CONSTANTS["MIN_SAFE_PE_M"] / 1000.0
    for i, m in enumerate(raw_ms):
        mtype = str(m.get("type", "")).upper()
        body = str(m.get("body", "KERBIN")).upper()
        if mtype not in SUPPORTED_MILESTONES or body != "KERBIN":
            raise ValueError(f"Milestone {i}: only ORBIT around KERBIN is supported, got {m!r}")
        alt_km = float(m["alt_km"])
        if alt_km < min_alt_km:
            raise ValueError(f"Milestone {i}: alt_km={alt_km} is inside the atmosphere")
        milestones.append(
            OrbitMilestone(
                alt_km=alt_km,
                inc_deg=float(m.get("inc_deg", 0.0)),
                body=body,
                alt_tol_km=_opt_float(m, "alt_tol_km"),
                inc_tol_deg=_opt_float(m, "inc_tol_deg"),
            )
        )

    c = data.get("constraints", {}) or {}
    constraints = Constraints(
        max_budget=_opt_float(c, "max_budget"),
        max_start_mass_t=_opt_float(c, "max_start_mass_t"),
    )  # other keys (e.g. a legacy "max_g": KSP has no G-limit) are ignored
    avail = data.get("available_parts")
    return Mission(
        payload_mass_t=payload_mass,
        milestones=tuple(milestones),
        constraints=constraints,
        available_parts=None if avail is None else tuple(str(p) for p in avail),
        crew=int(payload.get("crew", 0) or 0),
    )


def parse_flight_plan(data: Mapping[str, Any] | FlightPlan, mission: Mission) -> FlightPlan:
    if isinstance(data, FlightPlan):
        plan = data
    else:
        if not isinstance(data, Mapping):
            raise DesignError(f"flight_plan must be an object, got {type(data).__name__}")
        try:
            burns = []
            for b in data.get("milestone_burns") or []:
                tgt = b.get("target_pe_km")
                burns.append(
                    MilestoneBurn(
                        milestone_idx=int(b.get("milestone_idx", 0)),
                        trigger=str(b.get("trigger", "AT_APOAPSIS")).upper(),
                        attitude=str(b.get("attitude", "PROGRADE")).upper(),
                        action=str(b.get("action", "CIRCULARIZE")).upper(),
                        throttle_pct=float(b.get("throttle_pct", 100.0)),
                        target_pe_km=None if tgt is None else float(tgt),
                    )
                )
            plan = FlightPlan(
                launch_azimuth_deg=float(data["launch_azimuth_deg"]),
                gravity_turn_start_m=float(data["gravity_turn_start_m"]),
                initial_pitch_deg=float(data["initial_pitch_deg"]),
                max_q_throttle_pct=float(data.get("max_q_throttle_pct", 100.0)),
                milestone_burns=tuple(burns),
            )
        except KeyError as exc:
            raise DesignError(f"flight_plan is missing required field {exc.args[0]!r}") from exc
        except (TypeError, ValueError, AttributeError) as exc:
            raise DesignError(f"flight_plan has a malformed field: {exc}") from exc

    numbers = [plan.launch_azimuth_deg, plan.gravity_turn_start_m, plan.initial_pitch_deg,
               plan.max_q_throttle_pct]
    for b in plan.milestone_burns:
        numbers += [b.throttle_pct] + ([b.target_pe_km] if b.target_pe_km is not None else [])
    if not all(math.isfinite(x) for x in numbers):
        raise DesignError("flight_plan contains a non-finite number (NaN or infinity)")
    if plan.gravity_turn_start_m > KERBIN_CONSTANTS["ATM_HEIGHT_M"]:
        raise DesignError(f"gravity_turn_start_m={plan.gravity_turn_start_m:g} is above the atmosphere")
    if not 0.0 <= plan.initial_pitch_deg <= 90.0:
        raise DesignError(f"initial_pitch_deg must be in [0, 90], got {plan.initial_pitch_deg}")
    if plan.gravity_turn_start_m < 0.0:
        raise DesignError(f"gravity_turn_start_m must be >= 0, got {plan.gravity_turn_start_m}")
    if not 0.0 <= plan.max_q_throttle_pct <= 100.0:
        raise DesignError(f"max_q_throttle_pct must be in [0, 100], got {plan.max_q_throttle_pct}")
    for b in plan.milestone_burns:
        if not 0 <= b.milestone_idx < len(mission.milestones):
            raise DesignError(f"milestone_idx {b.milestone_idx} does not exist in the mission")
        if b.trigger not in SUPPORTED_TRIGGERS:
            raise DesignError(f"Unsupported burn trigger {b.trigger!r}")
        if b.attitude not in SUPPORTED_ATTITUDES:
            raise DesignError(f"Unsupported burn attitude {b.attitude!r}")
        if b.action not in SUPPORTED_ACTIONS:
            raise DesignError(f"Unsupported burn action {b.action!r}")
        if not 0.0 < b.throttle_pct <= 100.0:
            raise DesignError(f"Burn throttle_pct must be in (0, 100], got {b.throttle_pct}")
        if b.target_pe_km is not None and not 0.0 < b.target_pe_km < 100_000.0:
            raise DesignError(f"Burn target_pe_km must be in (0, 100000), got {b.target_pe_km}")
    return plan
