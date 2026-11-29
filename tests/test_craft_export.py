"""Tests for the .craft exporter (need a local KSP 1.12 install; skipped otherwise)."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

from demo.ksp_files import DEFAULT_KSP, children, parse_confignode, value

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "scripts" / "ksp_calibration"))

pytestmark = pytest.mark.skipif(
    not (DEFAULT_KSP / "GameData" / "Squad").is_dir(), reason="KSP install not found"
)


@pytest.fixture(scope="module")
def ksp():
    from demo.craft_export import KspInstall

    return KspInstall(DEFAULT_KSP)


def test_every_fleet_craft_is_structurally_valid(ksp) -> None:
    from make_test_crafts import validate_craft
    from test_fleet import FLEET

    from demo.craft_export import rocket_to_craft

    for name, (desc, rocket, *_rest) in FLEET.items():
        assert validate_craft(rocket_to_craft(rocket, name, ksp, desc), ksp) == [], name


def test_reference_craft_layout_and_staging(ksp) -> None:
    from test_fleet import FLEET

    from demo.craft_export import rocket_to_craft

    _desc, rocket, *_ = FLEET["KSPSIM_REF"]
    parts = [
        n
        for name, n in parse_confignode(rocket_to_craft(rocket, "T", ksp))["nodes"]
        if name == "PART"
    ]
    names = [value(p, "part").rsplit("_", 1)[0] for p in parts]
    assert names[0] == "mk1pod.v2"  # command pod is the root
    assert names.count("basicFin") == 4
    by_name = {value(p, "part").rsplit("_", 1)[0]: p for p in parts}
    istg = {n: int(value(p, "istg")) for n, p in by_name.items()}
    # Booster engine fires first; decoupler and upper engine share the next stage.
    assert istg["liquidEngine2.v2"] == 1
    assert istg["Decoupler.1"] == istg["liquidEngine3.v2"] == 0
    # The stack is ordered top to bottom along the rocket axis.
    y = {n: float(value(p, "pos").split(",")[1]) for n, p in by_name.items()}
    assert (
        y["mk1pod.v2"]
        > y["fuelTank"]
        > y["liquidEngine3.v2"]
        > y["Decoupler.1"]
        > y["fuelTank.long"]
    )
    fins = [p for p in parts if value(p, "part").startswith("basicFin")]
    assert all(len([v for k, v in f["values"] if k == "sym"]) == 3 for f in fins)
    # Templates are sanitized: tanks full, the pod without propellant (but with its massless
    # electric charge, which powers its reaction wheel), limiters off.
    for p in parts:
        payload = value(p, "part").startswith("mk1pod")
        for res in children(p, "RESOURCE"):
            empty = payload and value(res, "name") != "ElectricCharge"
            assert value(res, "amount") == ("0" if empty else value(res, "maxAmount"))
        for mod in children(p, "MODULE"):
            if value(mod, "thrustPercentage") is not None:
                assert value(mod, "thrustPercentage") == "100"


# ------------------------------------------------------------------ simulator <-> game agreement
UPPER = ["PAYLOAD_0.8T", "TANK_FLT400", "ENG_TERRIER"]
LOWER = ["DECOUPLER", "TANK_FLT800", "ENG_SWIVEL", "FINS_BASIC", "SYM_X4"]
DENSITY = {"LiquidFuel": 0.005, "Oxidizer": 0.005, "SolidFuel": 0.0075, "Ablator": 0.001,
           "MonoPropellant": 0.004, "XenonGas": 0.0001}  # fmt: skip


def _cases() -> dict[str, list[list[str]]]:
    from simulator.parts import KSP_PARTS_CATALOG

    cases = {}
    for tok in KSP_PARTS_CATALOG:  # every part on top of, inside and under each stage
        cases[f"{tok} top"] = [[tok, *UPPER], LOWER]
        cases[f"{tok} upper"] = [[*UPPER, tok], LOWER]
        cases[f"{tok} lower"] = [UPPER, [*LOWER, tok]]
    cases.update(
        {
            "hammers x2": [UPPER, [*LOWER, "SRB_HAMMER", "SYM_X2"]],
            "two srb groups": [UPPER, [*LOWER, "SRB_HAMMER", "SYM_X2", "SRB_FLEA", "SYM_X2"]],
            "tanks side by side": [UPPER, ["DECOUPLER", "TANK_FLT800", "SYM_X2", "ENG_SWIVEL"]],
            "srb core with fins": [UPPER, ["DECOUPLER", "SRB_THUMPER", "FINS_BASIC", "SYM_X4"]],
            "fins, nothing to hold them": [UPPER, ["DECOUPLER", "ENG_SWIVEL", "FINS_BASIC", "SYM_X4"]],
            "jumbo core": [UPPER, ["DECOUPLER", "TANK_JUMBO64", "ENG_MAINSAIL", "SRB_HAMMER",
                                   "SYM_X3", "FINS_BASIC", "SYM_X4"]],
            "nose cone and parachute": [["PARACHUTE_MK16", "NOSECONE_AERO", *UPPER], LOWER],
            "heavy payload": [["PAYLOAD_10.0T", "TANK_JUMBO64", "ENG_SKIPPER"], LOWER],
            "light payload": [["PAYLOAD_0.3T", "TANK_FLT200", "ENG_TERRIER"], LOWER],
        }
    )  # fmt: skip
    return cases


def _rocket(stages: list[list[str]]) -> dict:
    n = len(stages)
    return {"stages_top_down": [{"stage": n - i, "parts": st} for i, st in enumerate(stages)]}


def _craft_parts(text: str) -> list[dict]:
    return [n for name, n in parse_confignode(text)["nodes"] if name == "PART"]


def _cname(part: dict) -> str:
    return value(part, "part").rsplit("_", 1)[0]


def _cfg_of(ksp, part: dict) -> dict:
    from demo.craft_export import craft_name

    return next(c for n, c in ksp.parts.items() if craft_name(n) == _cname(part))


def test_simulator_and_exporter_build_the_same_rockets(ksp) -> None:
    """Every design the simulator flies exports, every one it rejects the exporter rejects too,
    and both put each part in the same place with the same mass."""
    from make_test_crafts import validate_craft

    from demo.craft_export import cfg_name, craft_name, rocket_to_craft
    from simulator.mission import DesignError
    from simulator.vehicle import Vehicle

    for name, stages in _cases().items():
        rocket = _rocket(stages)
        try:
            vehicle = Vehicle.from_rocket_json(rocket)
        except DesignError:
            vehicle = None
        try:
            text = rocket_to_craft(rocket, "T", ksp)
        except ValueError:
            text = None
        assert (vehicle is None) == (text is None), name
        if vehicle is None:
            continue
        parts = _craft_parts(text)
        stack = sorted(
            (p for p in parts if value(p, "attm") == "0"),
            key=lambda p: -float(value(p, "pos").split(",")[1]),
        )
        sim_stack = [craft_name(cfg_name(t)) for s in vehicle.stages for t, _ in s.axial]
        assert [_cname(p) for p in stack] == sim_stack, name
        radial = sorted(_cname(p) for p in parts if value(p, "attm") == "1")
        sim_radial = sorted(
            craft_name(cfg_name(t)) for s in vehicle.stages for t, c in s.radial for _ in range(c)
        )
        assert radial == sim_radial, name
        mass = sum(
            float(value(_cfg_of(ksp, p), "mass"))
            + sum(float(value(r, "amount")) * DENSITY.get(value(r, "name"), 0.0)
                  for r in children(p, "RESOURCE"))
            for p in parts
        )  # fmt: skip
        assert abs(mass - vehicle.mass_t) < 1e-6, (name, mass, vehicle.mass_t)
        assert validate_craft(text, ksp) == [], name


def test_payload_ballast_is_locked_and_pod_powered(ksp) -> None:
    from demo.craft_export import rocket_to_craft

    for payload, core in (("PAYLOAD_4.6T", "mk1pod.v2"), ("PAYLOAD_0.5T", "probeStackSmall")):
        parts = _craft_parts(rocket_to_craft(_rocket([[payload, *UPPER[1:]], LOWER]), "T", ksp))
        assert _cname(parts[0]) == core
        ballast = [p for p in parts if value(p, "part").startswith("fuelTank")]
        locked = [
            p
            for p in ballast
            if all(value(r, "flowState") == "False" for r in children(p, "RESOURCE"))
        ]
        assert locked, payload
        for r in children(parts[0], "RESOURCE"):
            if value(r, "name") == "ElectricCharge":
                assert value(r, "amount") == value(r, "maxAmount")
        # A template's VESSELNAMING would rename the vessel (the probe's launched as "Ariane 5").
        assert not any(children(p, "VESSELNAMING") for p in parts), payload


def test_radial_parts_sit_on_the_host_surface(ksp) -> None:
    import math

    from demo.craft_export import rocket_to_craft

    stages = [UPPER, ["DECOUPLER", "TANK_JUMBO64", "ENG_MAINSAIL", "SRB_HAMMER", "SYM_X2",
                      "FINS_BASIC", "SYM_X4"]]  # fmt: skip
    for p in _craft_parts(rocket_to_craft(_rocket(stages), "T", ksp)):
        x, _, z = (float(c) for c in value(p, "pos").split(","))
        r = math.hypot(x, z)
        if _cname(p) == "basicFin":
            assert abs(r - 1.2473) < 1e-3  # Jumbo-64 surface (1.25 m), not inside the tank
        elif _cname(p) == "solidBooster.v2":
            assert abs(r - 1.875) < 1e-3  # 1.25 m + the Hammer's 0.625 m side node


def test_heat_shield_and_parachute_stay_out_of_staging(ksp) -> None:
    from demo.craft_export import rocket_to_craft

    stages = [["PARACHUTE_MK16", "PAYLOAD_0.8T", "HEATSHIELD_1M", *UPPER[1:]], LOWER]
    seen = 0
    for p in _craft_parts(rocket_to_craft(_rocket(stages), "T", ksp)):
        if _cname(p) not in ("HeatShield1", "parachuteSingle"):
            continue
        for mod in children(p, "MODULE"):
            if value(mod, "name") in ("ModuleDecouple", "ModuleJettison", "ModuleParachute"):
                seen += 1
                assert value(mod, "stagingEnabled") == "False", (_cname(p), value(mod, "name"))
    assert seen == 3


def _craft_mass(ksp, parts: list[dict]) -> float:
    return sum(
        float(value(_cfg_of(ksp, p), "mass"))
        + sum(float(value(r, "amount")) * DENSITY.get(value(r, "name"), 0.0)
              for r in children(p, "RESOURCE"))
        for p in parts
    )  # fmt: skip


def test_zoo_crafts_are_valid_and_weigh_what_the_simulator_flies(ksp) -> None:
    """Every part-zoo craft (ZOO, ZOO_EXPANDED: all 238-part families) exports structurally valid
    and at exactly the simulator's launch mass (KSP showed the same on the pad)."""
    from make_test_crafts import validate_craft
    from test_fleet import ZOO, ZOO_EXPANDED

    from demo.craft_export import rocket_to_craft
    from simulator.vehicle import Vehicle

    for name, (desc, rocket, *_rest) in {**ZOO, **ZOO_EXPANDED}.items():
        text = rocket_to_craft(rocket, name, ksp, desc)
        assert validate_craft(text, ksp) == [], name
        mass = _craft_mass(ksp, _craft_parts(text))
        assert abs(mass - Vehicle.from_rocket_json(rocket).mass_t) < 1e-6, name


def test_control_surfaces_answer_every_axis(ksp) -> None:
    # The AV-R8 template comes from a stock plane with yaw and roll ignored (KSPZOO_KICKBACK could
    # not turn in KSP); the export switches every axis on.
    from test_fleet import ZOO_EXPANDED

    from demo.craft_export import rocket_to_craft

    _desc, rocket, *_ = ZOO_EXPANDED["KSPZOO_KICKBACK"]
    seen = 0
    for p in _craft_parts(rocket_to_craft(rocket, "T", ksp)):
        for mod in children(p, "MODULE"):
            if value(mod, "name") == "ModuleControlSurface":
                seen += 1
                for axis in ("ignorePitch", "ignoreYaw", "ignoreRoll"):
                    assert value(mod, axis) in (None, "False"), (_cname(p), axis)
    assert seen == 4
