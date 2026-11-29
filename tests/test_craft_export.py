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
    # Templates are sanitized: tanks full (payload proxy empty), limiters off.
    for p in parts:
        payload = value(p, "part").startswith("mk1pod")
        for res in children(p, "RESOURCE"):
            assert value(res, "amount") == ("0" if payload else value(res, "maxAmount"))
        for mod in children(p, "MODULE"):
            if value(mod, "thrustPercentage") is not None:
                assert value(mod, "thrustPercentage") == "100"
