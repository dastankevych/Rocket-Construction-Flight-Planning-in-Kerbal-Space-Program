"""The KSP test fleet: one rocket that reaches orbit and variants that fail in specific ways.

Shared by craft export (`make_test_crafts.py`), the simulator predictions and the in-game runner
(`krpc_calibrate.py fleet`), so the game and kerbin_sim fly exactly the same rockets and plans.
Every craft carries a Mk1 Command Pod (0.8 t) as its payload, i.e. PAYLOAD_0.8T in the simulator.
"""

from __future__ import annotations

import copy

POD = "PAYLOAD_0.8T"
UPPER = [POD, "TANK_FLT400", "ENG_TERRIER"]
BOOSTER = ["DECOUPLER", "TANK_FLT800", "ENG_SWIVEL", "FINS_BASIC", "SYM_X4"]

# Equatorial 80 km orbit: azimuth 90 keeps the test about the physics, not plane guidance.
MISSION = {
    "payload": {"mass_t": 0.8, "crew": 1},
    "milestones": [{"type": "ORBIT", "body": "KERBIN", "alt_km": 80, "inc_deg": 0.0}],
    "constraints": {},
}
PLAN = {
    "launch_azimuth_deg": 90,
    "gravity_turn_start_m": 1000,
    "initial_pitch_deg": 14,
    "max_q_throttle_pct": 75,
    "milestone_burns": [
        {
            "milestone_idx": 0,
            "trigger": "AT_APOAPSIS",
            "attitude": "PROGRADE",
            "action": "CIRCULARIZE",
        }
    ],
}


def rocket(upper: list[str] = UPPER, booster: list[str] = BOOSTER) -> dict:
    return {
        "stages_top_down": [
            {"stage": 2, "parts": list(upper)},
            {"stage": 1, "parts": list(booster)},
        ]
    }


def plan(**overrides: object) -> dict:
    p = copy.deepcopy(PLAN)
    p.update(overrides)
    return p


def mission(**constraints: float) -> dict:
    m = copy.deepcopy(MISSION)
    m["constraints"].update(constraints)
    return m


# name -> (description, rocket, plan, mission, expected simulator code or None for orbit)
FLEET: dict[str, tuple[str, dict, dict, dict, str | None]] = {
    "KSPSIM_REF": ("reference: reaches an 80 km orbit", rocket(), plan(), mission(), None),
    "KSPSIM_NOFINS": (
        "no fins: tumbles when the 14 deg kick builds angle of attack at ~10 kPa",
        rocket(booster=["DECOUPLER", "TANK_FLT800", "ENG_SWIVEL"]),
        plan(),
        mission(),
        "ERR_AERO_FLIP",
    ),
    "KSPSIM_FINS2": (
        "two fins (SYM_X2): asymmetric fin set spins the rocket in roll",
        rocket(booster=["DECOUPLER", "TANK_FLT800", "ENG_SWIVEL", "FINS_BASIC", "SYM_X2"]),
        plan(),
        mission(),
        "ERR_ROLL_SPIN",
    ),
    "KSPSIM_HARDKICK": (
        (
            "reference rocket, 35 deg kick at 500 m: goes flat and dives into the ground "
            "(the game should overheat it first: the sim has no heating model yet)"
        ),
        rocket(),
        plan(gravity_turn_start_m=500, initial_pitch_deg=35),
        mission(),
        "ERR_CRASH",
    ),
    "KSPSIM_SRB": (
        (
            "two Hammer SRBs strapped to the booster (TWR 3.4): 33 kPa at the 1 km kick, the fins "
            "keep it on prograde (no tumble in KSP), up through ~58 kPa max-Q to orbit"
        ),
        rocket(
            booster=[
                "DECOUPLER",
                "TANK_FLT800",
                "ENG_SWIVEL",
                "SRB_HAMMER",
                "SYM_X2",
                "FINS_BASIC",
                "SYM_X4",
            ]
        ),
        plan(),
        mission(),
        None,
    ),
    "KSPSIM_LOWTWR": (
        "Terrier as the first-stage engine: TWR < 1, never leaves the pad",
        rocket(booster=["DECOUPLER", "TANK_FLT800", "ENG_TERRIER", "FINS_BASIC", "SYM_X4"]),
        plan(),
        mission(),
        "ERR_LOW_TWR",
    ),
    "KSPSIM_DVSHORT": (
        "FL-T100 instead of FL-T400 on top: runs dry on a suborbital arc",
        rocket(upper=[POD, "TANK_FLT100", "ENG_TERRIER"]),
        plan(),
        mission(),
        "ERR_DV_SHORT",
    ),
    "KSPSIM_RELIANT": (
        "Reliant (no gimbal) first stage, no reaction wheel: cannot steer the kick in the sim",
        rocket(booster=["DECOUPLER", "TANK_FLT800", "ENG_RELIANT", "FINS_BASIC", "SYM_X4"]),
        plan(),
        mission(),
        "ERR_NO_CONTROL",
    ),
}
