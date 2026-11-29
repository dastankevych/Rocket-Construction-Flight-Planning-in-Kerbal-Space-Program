"""Read a local KSP install (read-only) and check the simulator's data against it.

    python scripts/ksp_calibration/extract_ksp_parts.py ["C:/.../Kerbal Space Program"]

Reports, for every catalog token: mass / fuel / thrust / Isp / gimbal / cost mismatches against
KSP_PARTS_CATALOG (docs/08 section 2), drag-cube and length drift against simulator.parts
(docs/08 section 4.7), and Physics.cfg drag-curve drift against KSP_DRAG_CURVES (section 4.6).
Nothing is written; game files are never copied into the repository.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

from demo.ksp_files import DEFAULT_KSP, children, floats, parse_confignode, value, values
from simulator.constants import (
    KSP_DRAG_CURVES,
    KSP_DRAG_GLOBALS,
    KSP_LIFT_CURVES,
    KSP_LIFT_GLOBALS,
    SIM_PARAMS,
)
from simulator.parts import (
    KSP_DRAG_CUBES,
    KSP_NODE_SIZE,
    KSP_PART_LENGTH_M,
    KSP_PARTS_CATALOG,
    PAYLOAD_CORE_CUBES,
    PAYLOAD_CORES,
)

# KSP resource densities, t per unit.
DENSITY = {"LiquidFuel": 0.005, "Oxidizer": 0.005, "SolidFuel": 0.0075, "Ablator": 0.001}
FIXED_RESOURCES = {"Ablator"}  # heat-shield ablator: only burns off in reentry heating
TITLES = {
    "TANK_FLT100": "FL-T100 Fuel Tank", "TANK_FLT200": "FL-T200 Fuel Tank",
    "TANK_FLT400": "FL-T400 Fuel Tank", "TANK_FLT800": "FL-T800 Fuel Tank",
    "TANK_JUMBO64": "Rockomax Jumbo-64 Fuel Tank", "ENG_TERRIER": 'LV-909 "Terrier"',
    "ENG_SWIVEL": 'LV-T45 "Swivel"', "ENG_RELIANT": 'LV-T30 "Reliant"',
    "ENG_SKIPPER": 'RE-I5 "Skipper"', "ENG_MAINSAIL": 'RE-M3 "Mainsail"', "SRB_FLEA": 'RT-5 "Flea"',
    "SRB_HAMMER": 'RT-10 "Hammer"', "SRB_THUMPER": 'BACC "Thumper"', "DECOUPLER": "TD-12 Decoupler",
    "FINS_BASIC": "Basic Fin", "REACTION_WHEEL": "Small Inline Reaction Wheel",
    "NOSECONE_AERO": "Aerodynamic Nose Cone", "HEATSHIELD_1M": "Heat Shield (1.25m)",
    "PARACHUTE_MK16": "Mk16 Parachute",
}  # fmt: skip


def load_parts(ksp: Path) -> dict[str, dict]:
    found: dict[str, dict] = {}
    for cfg in (ksp / "GameData" / "Squad" / "Parts").rglob("*.cfg"):
        text = cfg.read_text(encoding="utf-8-sig", errors="replace")
        title = next((ln for ln in text.splitlines() if re.match(r"\s*title\s*=", ln)), "")
        token = next((t for t, name in TITLES.items() if name in title), None)
        if token is None:
            continue
        for name, part in parse_confignode(text)["nodes"]:
            if name == "PART" and value(part, "category") != "none":  # skip hidden legacy parts
                found[token] = part
    return found


def load_cubes(ksp: Path) -> dict[str, list[str]]:
    pdb = parse_confignode(
        (ksp / "PartDatabase.cfg").read_text(encoding="utf-8-sig", errors="replace")
    )
    cubes = {}
    for name, node in pdb["nodes"]:
        if name == "PART":
            for dc in children(node, "DRAG_CUBE"):
                cubes[value(node, "url").split("/")[-1]] = values(dc, "cube")
    return cubes


def check_catalog(parts: dict[str, dict]) -> list[str]:
    issues = []
    for token, spec in KSP_PARTS_CATALOG.items():
        part = parts.get(token)
        if part is None:
            issues.append(f"{token}: not found in GameData")
            continue
        dry = float(value(part, "mass", "nan"))
        fuel = 0.0
        for r in children(part, "RESOURCE"):
            t = float(value(r, "maxAmount", value(r, "amount", "0"))) * DENSITY.get(
                value(r, "name"), 0.0
            )
            if value(r, "name") in FIXED_RESOURCES:
                dry += t  # carried, never burned on ascent: part of the fixed mass
            else:
                fuel += t
        got = {"m_dry": dry, "m_wet": dry + fuel, "cost": float(value(part, "cost", "nan"))}
        for mod in children(part, "MODULE"):
            mname = value(mod, "name")
            if mname in ("ModuleEngines", "ModuleEnginesFX"):
                curve = {
                    k[0]: k[1]
                    for c in children(mod, "atmosphereCurve")
                    for k in map(floats, values(c, "key"))
                }
                got.update(
                    thrust_vac=float(value(mod, "maxThrust", "nan")),
                    isp_vac=curve.get(0.0),
                    isp_asl=curve.get(1.0),
                )
            elif mname == "ModuleGimbal":
                got["gimbal_deg"] = float(value(mod, "gimbalRange", "0"))
        for field, game in got.items():
            ours = getattr(spec, field)
            if game is not None and abs(game - ours) > 1e-6 * max(1.0, abs(ours)):
                issues.append(f"{token}.{field}: catalog {ours:g} vs KSP {game:g}")
    return issues


def check_cubes(parts: dict[str, dict], cubes: dict[str, list[str]]) -> list[str]:
    issues = []
    for token, ours in KSP_DRAG_CUBES.items():
        lines = cubes.get(value(parts[token], "name"), [])
        variants = {ln.split(",")[0].strip(): [float(x) for x in ln.split(",")[1:]] for ln in lines}
        nums = next(
            (variants[k] for k in ("Default", "Clean", "0", "PACKED") if k in variants), None
        )
        if nums is None:
            issues.append(
                f"{token}: no drag cube in PartDatabase.cfg (launch KSP once to build it)"
            )
            continue
        faces = [(nums[i * 3], nums[i * 3 + 1]) for i in range(6)]
        game = (faces[2], faces[3], faces[0], faces[1], faces[4], faces[5])
        mine = (ours.top, ours.bottom, *ours.sides)
        for (ga, gd), (oa, od) in zip(game, mine, strict=True):
            if abs(ga - oa) > 2e-3 * max(1.0, oa) or abs(gd - od) > 2e-3:
                issues.append(f"{token}: drag cube differs (KSP {game} vs ours {mine})")
                break
        rescale = float(value(parts[token], "rescaleFactor", "1.25"))
        ys = [
            floats(v)[1] * rescale
            for k, v in parts[token]["values"]
            if k in ("node_stack_top", "node_stack_bottom")
        ]
        if (
            len(ys) == 2
            and KSP_PART_LENGTH_M[token] is not None
            and abs(max(ys) - min(ys) - KSP_PART_LENGTH_M[token]) > 2e-3
        ):
            issues.append(
                f"{token}: length {KSP_PART_LENGTH_M[token]} vs KSP {max(ys) - min(ys):.4f}"
            )
    for token, (top, bottom) in KSP_NODE_SIZE.items():  # stack-node size classes (occlusion)
        part = parts[token]

        def size(key: str, part: dict = part) -> int | None:
            raw = value(part, key)
            if raw is None:
                return None
            fields = [f.strip() for f in raw.split(",")]
            return int(float(fields[6])) if len(fields) > 6 and fields[6] else 1

        bottom_key = (
            "node_stack_bottom" if value(part, "node_stack_bottom") else "node_stack_bottom01"
        )
        game = (size("node_stack_top"), size(bottom_key))
        if game != (top, bottom):
            issues.append(f"{token}: node sizes {(top, bottom)} vs KSP {game}")
    for core, ours in PAYLOAD_CORE_CUBES.items():  # payload command parts
        line = next((ln for ln in cubes.get(core, []) if ln.startswith("Default")), None)
        if line is None:
            issues.append(f"payload core {core}: no Default drag cube in PartDatabase.cfg")
            continue
        nums = [float(x) for x in line.split(",")[1:]]
        faces = [(nums[i * 3], nums[i * 3 + 1]) for i in range(6)]
        game = (faces[2], faces[3], faces[0], faces[1], faces[4], faces[5])
        mine = (ours.top, ours.bottom, *ours.sides)
        if any(
            abs(ga - oa) > 2e-3 * max(1.0, oa) or abs(gd - od) > 2e-3
            for (ga, gd), (oa, od) in zip(game, mine, strict=True)
        ):
            issues.append(f"payload core {core}: drag cube differs (KSP {game} vs ours {mine})")
    return issues


def check_physics(ksp: Path) -> list[str]:
    text = (ksp / "Physics.cfg").read_text(encoding="utf-8-sig", errors="replace")
    issues = []
    for key, ours in (
        ("dragMultiplier", KSP_DRAG_GLOBALS["DRAG_MULTIPLIER"]),
        ("dragCubeMultiplier", KSP_DRAG_GLOBALS["DRAG_CUBE_MULTIPLIER"]),
    ):
        m = re.search(rf"^\s*{key}\s*=\s*([-\d.eE]+)", text, re.MULTILINE)
        if not m or abs(float(m.group(1)) - ours) > 1e-9:
            issues.append(f"{key}: ours {ours} vs KSP {m.group(1) if m else 'missing'}")
    for name, ours in KSP_DRAG_CURVES.items():
        m = re.search(rf"^{name}\b[^\n]*\n\{{(.*?)\}}", text, re.MULTILINE | re.DOTALL)
        game = (
            [tuple(floats(k)) for k in re.findall(r"key\s*=\s*([^\n]+)", m.group(1))] if m else []
        )
        if len(game) != len(ours) or any(
            abs(a - b) > 1e-6
            for g, o in zip(game, ours, strict=False)
            for a, b in zip(g, o, strict=False)
        ):
            issues.append(f"{name}: ours {ours} vs KSP {game}")
    return issues


def check_lift(ksp: Path) -> list[str]:
    """Lift multipliers and the Default / BodyLift curve sets vs Physics.cfg, and the fin's
    deflectionLiftCoeff vs basicFin.cfg."""
    text = (ksp / "Physics.cfg").read_text(encoding="utf-8-sig", errors="replace")
    issues = []
    for key, ours in (
        ("liftMultiplier", KSP_LIFT_GLOBALS["LIFT_MULTIPLIER"]),
        ("liftDragMultiplier", KSP_LIFT_GLOBALS["LIFT_DRAG_MULTIPLIER"]),
        ("bodyLiftMultiplier", KSP_LIFT_GLOBALS["BODY_LIFT_MULTIPLIER"]),
    ):
        m = re.search(rf"^\s*{key}\s*=\s*([-\d.eE]+)", text, re.MULTILINE)
        if not m or abs(float(m.group(1)) - ours) > 1e-9:
            issues.append(f"{key}: ours {ours} vs KSP {m.group(1) if m else 'missing'}")
    for name, ours in KSP_LIFT_CURVES.items():
        surface, curve = name.split(".")
        block = re.search(
            rf"name\s*=\s*{surface}\s*\n(.*?)\n\t}}", text, re.DOTALL
        )  # one LIFTING_SURFACE block
        m = block and re.search(
            rf"^\s*{curve}\b[^\n]*\n\s*\{{(.*?)\}}", block.group(1), re.MULTILINE | re.DOTALL
        )
        game = (
            [tuple(floats(k)) for k in re.findall(r"key\s*=\s*([^\n]+)", m.group(1))] if m else []
        )
        if len(game) != len(ours) or any(
            abs(a - b) > 1e-6
            for g, o in zip(game, ours, strict=False)
            for a, b in zip(g, o, strict=False)
        ):
            issues.append(f"{name}: ours {ours} vs KSP {game}")
    fin = (ksp / "GameData/Squad/Parts/Aero/basicFin/basicFin.cfg").read_text(
        encoding="utf-8-sig", errors="replace"
    )
    m = re.search(r"deflectionLiftCoeff\s*=\s*([-\d.eE]+)", fin)
    ours = KSP_LIFT_GLOBALS["FIN_DEFLECTION_LIFT_COEFF"]
    if not m or abs(float(m.group(1)) - ours) > 1e-9:
        issues.append(f"basicFin deflectionLiftCoeff: ours {ours} vs KSP {m and m.group(1)}")
    return issues


def check_torques(ksp: Path) -> list[str]:
    """Reaction-wheel torques in SIM_PARAMS vs the stock parts they stand for."""
    wanted = {  # payloads fly as a Mk1 pod in the game (demo.craft_export)
        "COMMAND_POD_TORQUE_KNM": "Command/mk1pod_v2/mk1pod_v2.cfg",
        "REACTION_WHEEL_TORQUE_KNM": "Command/inlineReactionWheel/inlineReactionWheel.cfg",
    }
    issues = []
    for key, rel in wanted.items():
        cfg = ksp / "GameData" / "Squad" / "Parts" / rel
        if not cfg.exists():
            issues.append(f"{key}: {rel} not found")
            continue
        torque = None
        for name, part in parse_confignode(cfg.read_text(encoding="utf-8-sig", errors="replace"))[
            "nodes"
        ]:
            if name != "PART":
                continue
            for mod in children(part, "MODULE"):
                if value(mod, "name") == "ModuleReactionWheel":
                    torque = float(value(mod, "PitchTorque", "nan"))
        if torque is None:
            issues.append(f"{key}: no ModuleReactionWheel in {rel}")
        elif abs(torque - SIM_PARAMS[key]) > 1e-9:
            issues.append(f"{key}: ours {SIM_PARAMS[key]} vs KSP {torque} kN*m")
    # Payload command parts (simulator.parts.payload_build): mass and built-in wheel.
    for core, (mass, wheel) in PAYLOAD_CORES.items():
        cfgs = list((ksp / "GameData" / "Squad" / "Parts" / "Command").rglob("*.cfg"))
        part = next(
            (
                node
                for cfg in cfgs
                for name, node in parse_confignode(
                    cfg.read_text(encoding="utf-8-sig", errors="replace")
                )["nodes"]
                if name == "PART" and value(node, "name") == core
            ),
            None,
        )
        if part is None:
            issues.append(f"payload core {core}: not found in GameData")
            continue
        game_wheel = next(
            (
                float(value(m, "PitchTorque", "nan"))
                for m in children(part, "MODULE")
                if value(m, "name") == "ModuleReactionWheel"
            ),
            0.0,
        )
        if abs(float(value(part, "mass", "nan")) - mass) > 1e-9 or abs(game_wheel - wheel) > 1e-9:
            issues.append(
                f"payload core {core}: ours {mass} t / {wheel} kN*m vs KSP "
                f"{value(part, 'mass')} t / {game_wheel} kN*m"
            )
    return issues


def main() -> None:
    ksp = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_KSP
    build_file = ksp / "buildID64.txt"
    build_text = (
        build_file.read_text(encoding="utf-8", errors="replace") if build_file.exists() else ""
    )
    build = re.search(r"build id\s*=\s*(\S+)", build_text)
    print(f"KSP at {ksp}  (build {build.group(1) if build else '?'})")
    parts = load_parts(ksp)
    sections = {
        "catalog (docs/08 section 2)": check_catalog(parts),
        "drag cubes & lengths (section 4.7)": check_cubes(parts, load_cubes(ksp)),
        "Physics.cfg drag (section 4.6)": check_physics(ksp),
        "reaction-wheel torques & payload cores (section 3)": check_torques(ksp),
        "lift curves & multipliers (section 4.8)": check_lift(ksp),
    }
    for title, issues in sections.items():
        print(f"\n== {title}: {'OK' if not issues else f'{len(issues)} difference(s)'}")
        for issue in issues:
            print("  -", issue)


if __name__ == "__main__":
    main()
