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


def mission(payload_t: float = 0.8, inc_deg: float = 0.0, **constraints: float) -> dict:
    m = copy.deepcopy(MISSION)
    m["payload"]["mass_t"] = payload_t
    m["milestones"][0]["inc_deg"] = inc_deg
    m["constraints"].update(constraints)
    return m


# name -> (description, rocket, plan, mission, expected simulator code or None for orbit)
FLEET: dict[str, tuple[str, dict, dict, dict, str | None]] = {
    "KSPSIM_REF": ("reference: reaches an 80 km orbit", rocket(), plan(), mission(), None),
    "KSPSIM_NOFINS": (
        (
            "no fins: at ~10 kPa the Swivel's gimbal still holds the 14 deg kick against the "
            "body lift, so it reaches orbit (as in KSP)"
        ),
        rocket(booster=["DECOUPLER", "TANK_FLT800", "ENG_SWIVEL"]),
        plan(),
        mission(),
        None,
    ),
    "KSPSIM_FINS2": (
        (
            "two fins (SYM_X2): the pair's roll torques cancel and the gimbal holds the kick, "
            "orbit (as in KSP)"
        ),
        rocket(booster=["DECOUPLER", "TANK_FLT800", "ENG_SWIVEL", "FINS_BASIC", "SYM_X2"]),
        plan(),
        mission(),
        None,
    ),
    "KSPSIM_SRB_NOFINS": (
        (
            "KSPSIM_SRB without fins: in KSP it holds the kick at 33 kPa (AoA 10.5 deg, autopilot "
            "error 0.6 deg) and reaches orbit; the sim still tumbles it (docs/09 section 6.4)"
        ),
        rocket(booster=["DECOUPLER", "TANK_FLT800", "ENG_SWIVEL", "SRB_HAMMER", "SYM_X2"]),
        plan(),
        mission(),
        None,
    ),
    "KSPSIM_FIN1": (
        (
            "one lone fin: its lift rolls the rocket, but the pod's reaction wheel holds the "
            "roll easily, orbit"
        ),
        rocket(booster=["DECOUPLER", "TANK_FLT800", "ENG_SWIVEL", "FINS_BASIC"]),
        plan(),
        mission(),
        None,
    ),
    "KSPSIM_FIN1_HARD": (
        (
            "one lone fin, 20 deg kick east: the fin sits on the west side, edge-on to the flow, "
            "so it does not roll (KSP: orbit, roll rate < 0.1 deg/s)"
        ),
        rocket(booster=["DECOUPLER", "TANK_FLT800", "ENG_SWIVEL", "FINS_BASIC"]),
        plan(initial_pitch_deg=20),
        mission(),
        None,
    ),
    "KSPSIM_FIN1_POLAR": (
        (
            "one lone fin, 20 deg kick north (polar orbit): the flow hits the fin flat, the rocket "
            "rolls up to ~50 deg/s, turns ~90 deg until the fin is edge-on and settles (KSP: orbit)"
        ),
        rocket(booster=["DECOUPLER", "TANK_FLT800", "ENG_SWIVEL", "FINS_BASIC"]),
        plan(launch_azimuth_deg=0, initial_pitch_deg=20),
        mission(inc_deg=90.0),
        None,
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


# The part zoo: between them these crafts carry every catalog part and both payload builds (Mk1
# pod and RC-001S probe core, with flow-locked ballast tanks), so flying them in the game checks
# the exporter and the simulator part by part. Same tuple layout as FLEET.
ZOO: dict[str, tuple[str, dict, dict, dict, str | None]] = {
    "KSPZOO_PROBE": (
        "0.5 t payload: RC-001S probe core + ballast FL-T100 on the reference rocket",
        rocket(upper=["PAYLOAD_0.5T", "TANK_FLT400", "ENG_TERRIER"]),
        plan(),
        mission(payload_t=0.5),
        None,
    ),
    "KSPZOO_HEAVY": (
        "4.6 t payload (pod + FL-T800 + FL-T100 ballast) on a Jumbo-64 / Mainsail core",
        rocket(
            upper=["PAYLOAD_4.6T", "TANK_FLT800", "ENG_TERRIER"],
            booster=["DECOUPLER", "TANK_JUMBO64", "ENG_MAINSAIL", "FINS_BASIC", "SYM_X4"],
        ),
        plan(),
        mission(payload_t=4.6),
        None,
    ),
    "KSPZOO_RECOVERY": (
        "parachute, reaction wheel and heat shield on the pod; Reliant core with two Fleas",
        rocket(
            upper=["PARACHUTE_MK16", "PAYLOAD_0.8T", "REACTION_WHEEL", "HEATSHIELD_1M",
                   "TANK_FLT200", "ENG_TERRIER"],
            booster=["DECOUPLER", "TANK_FLT800", "ENG_RELIANT", "SRB_FLEA", "SYM_X2",
                     "FINS_BASIC", "SYM_X4"],
        ),
        plan(),
        mission(),
        None,
    ),
    "KSPZOO_NOSE": (
        "nose cone on a 1.2 t payload; Thumper SRB core with three fins",
        rocket(
            upper=["NOSECONE_AERO", "PAYLOAD_1.2T", "TANK_FLT400", "ENG_TERRIER"],
            booster=["DECOUPLER", "SRB_THUMPER", "FINS_BASIC", "SYM_X3"],
        ),
        plan(),
        mission(payload_t=1.2),
        None,
    ),
    "KSPZOO_SKIPPER": (
        "2 t payload; Jumbo-64 / Skipper core with four Hammers and four fins",
        rocket(
            upper=["PAYLOAD_2.0T", "TANK_FLT800", "ENG_TERRIER"],
            booster=["DECOUPLER", "TANK_JUMBO64", "ENG_SKIPPER", "SRB_HAMMER", "SYM_X4",
                     "FINS_BASIC", "SYM_X4"],
        ),
        plan(),
        mission(payload_t=2.0),
        None,
    ),
}  # fmt: skip


# Expanded zoo: one rocket per family of the 238-part catalog, each flies to the 80 km orbit in the
# simulator (tests/test_kerbin_sim.py) and is checked in KSP like ZOO (krpc_calibrate.py zoo/fleet).
ZOO_EXPANDED: dict[str, tuple[str, dict, dict, dict, str | None]] = {
    "KSPZOO_MICROSAT": (
        ("0.625 m microsatellite: OKTO probe, RA-2 relay, two OX-4L panels, 2x Oscar-B + Spark, "
        "on an FL-T800 + FL-T400 / Swivel booster that reaches the apoapsis itself (in KSP a "
        "finless satellite released at 8.8 kPa tumbles, docs/09)"),
        rocket(
            upper=["PROBE_OKTO", "ANT_RA2_RELAY", "SOLAR_OX4L", "SYM_X2", "TANK_OSCARB",
                   "TANK_OSCARB", "ENG_SPARK"],
            booster=["DECOUPLER", "TANK_FLT800", "TANK_FLT400", "ENG_SWIVEL", "FINS_BASIC",
                     "SYM_X4"],
        ),
        plan(),
        mission(payload_t=0.0),
        None,
    ),
    "KSPZOO_BOBCAT": (
        "1.875 m Making History: FL-TX1800 + Bobcat booster, FL-TX900 + Cheetah upper stage",
        rocket(
            upper=["PAYLOAD_1.0T", "TANK_FLTX900", "ENG_CHEETAH"],
            booster=["DECOUPLER_1P5M", "TANK_FLTX1800", "ENG_BOBCAT", "FINS_BASIC", "SYM_X4"],
        ),
        plan(),
        mission(payload_t=1.0),
        None,
    ),
    "KSPZOO_TWINBOAR": (
        ("2.5 m: X200-32 + Twin-Boar (integral tank, bottom-only) with four Delta-Deluxe "
        "control fins, X200-16 + Poodle upper stage"),
        rocket(
            upper=["PAYLOAD_2.0T", "TANK_ROCKOMAX16", "ENG_POODLE"],
            booster=["DECOUPLER_2M", "TANK_ROCKOMAX32", "ENG_TWINBOAR", "FINS_DELTA", "SYM_X4"],
        ),
        plan(),
        mission(payload_t=2.0),
        None,
    ),
    "KSPZOO_MAMMOTH": (
        "3.75 m: S3-7200 + Mammoth (bottom-only) with four tail fins, S3-14400 + Rhino upper stage",
        rocket(
            upper=["PAYLOAD_5.0T", "TANK_S3_14400", "ENG_RHINO"],
            booster=["DECOUPLER_3M", "TANK_S3_7200", "ENG_MAMMOTH", "FINS_TAIL", "SYM_X4"],
        ),
        plan(),
        mission(payload_t=5.0),
        None,
    ),
    "KSPZOO_NERV": (
        ("nuclear upper stage: Mk1 liquid-fuel fuselage + LV-N Nerv (LiquidFuel only) with two "
        "radiators, on an X200-32 / Skipper booster, 24 deg kick"),
        rocket(
            upper=["PAYLOAD_1.0T", "TANK_LF_MK1", "ENG_NERV", "RADIATOR_PANEL_SM", "SYM_X2"],
            booster=["DECOUPLER", "TANK_ROCKOMAX32", "ENG_SKIPPER", "FINS_BASIC", "SYM_X4"],
        ),
        plan(initial_pitch_deg=24),
        mission(payload_t=1.0),
        None,
    ),
    "KSPZOO_KICKBACK": (
        ("heavy SRB core: Kickback (no gimbal) steered by four AV-R8 control fins, 1.25 m reaction "
         "wheel under the payload, X200-16 + Poodle upper stage with four fins (in KSP a finless "
         "upper stage released at 27 kPa tumbles, docs/09), 20 deg kick"),
        rocket(
            upper=["PAYLOAD_2.0T", "REACTION_WHEEL_1M", "TANK_ROCKOMAX16", "ENG_POODLE",
                   "FINS_BASIC", "SYM_X4"],
            booster=["DECOUPLER", "SRB_KICKBACK", "FINS_AVR8", "SYM_X4"],
        ),
        plan(initial_pitch_deg=20),
        mission(payload_t=2.0),
        None,
    ),
}  # fmt: skip
