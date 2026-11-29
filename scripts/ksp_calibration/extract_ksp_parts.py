"""Read a local KSP install (read-only) and check the simulator's data against it.

    python scripts/ksp_calibration/extract_ksp_parts.py ["C:/.../Kerbal Space Program"]

For every one of the catalog's parts (src/simulator/ksp_parts_catalog.json): mass, propellant,
thrust, Isp (vacuum / sea level / zero-Isp pressure / explicit curve), gimbal, cost, drag cube and
engine shroud cube (PartDatabase.cfg), stack length, stack-node size classes, reaction-wheel
torque, fin lift / control / centre-of-lift and body-lift flags; plus the Physics.cfg drag and lift
curves and the payload command parts. Without an argument the install is found automatically
(demo.ksp_files.find_ksp_install). Nothing is written; game files are never copied.
"""

from __future__ import annotations

import importlib.util
import math
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

from demo.ksp_files import (
    DEFAULT_KSP,
    children,
    floats,
    load_part_configs,
    parse_confignode,
    value,
    values,
)
from simulator.constants import (
    KSP_DRAG_CURVES,
    KSP_DRAG_GLOBALS,
    KSP_LIFT_CURVES,
    KSP_LIFT_GLOBALS,
    SIM_PARAMS,
)
from simulator.parts import (
    KSP_PARTS_CATALOG,
    PAYLOAD_CORE_CUBES,
    PAYLOAD_CORES,
    DragCube,
)

# The catalog generator (scripts/extract_ksp_parts.py) shares this file's name: load it under
# another one for its PartDatabase reader and launch-variant choice, so both agree on which cube
# is "the" cube of a part.
_spec = importlib.util.spec_from_file_location(
    "catalog_gen", REPO / "scripts" / "extract_ksp_parts.py"
)
catalog_gen = importlib.util.module_from_spec(_spec)
sys.modules["catalog_gen"] = catalog_gen  # dataclasses look their module up while defining
_spec.loader.exec_module(catalog_gen)

# Drag cubes are rendered by the game on the local GPU; Windows/D3D and macOS/Metal builds of the
# same KSP differ by up to ~0.006 in a face area or coefficient. Anything beyond is real drift.
CUBE_AREA_TOL = 0.01  # relative (or 0.003 m^2 absolute, whichever is larger)
CUBE_COEF_TOL = 0.01  # absolute
BOTTOM_KEYS = ("node_stack_bottom", "node_stack_bottom01", "node_stack_bottom1")


def load_parts(ksp: Path) -> dict[str, dict]:
    """Catalog token -> its PART node (Squad and Making History)."""
    names = {spec.ksp_name: tok for tok, spec in KSP_PARTS_CATALOG.items()}
    cfgs = load_part_configs(ksp, set(names))
    return {names[n]: node for n, node in cfgs.items()}


def _close(a: float, b: float, rel: float = 1e-6) -> bool:
    return abs(a - b) <= rel * max(1.0, abs(b))


def _node_scale(part: dict) -> float:
    return float(value(part, "scale", "1.0")) * float(value(part, "rescaleFactor", "1.25"))


def check_catalog(ksp: Path, parts: dict[str, dict]) -> list[str]:
    """Masses, propellant, engine numbers and cost of every part vs its config."""
    dens = catalog_gen.load_resource_densities(ksp / "GameData")
    issues = []
    for token, spec in KSP_PARTS_CATALOG.items():
        part = parts.get(token)
        if part is None:
            issues.append(f"{token}: {spec.ksp_name} not found in GameData")
            continue
        dry = float(value(part, "mass", "nan"))
        res = {}
        for r in children(part, "RESOURCE"):
            amount = float(value(r, "maxAmount", value(r, "amount", "0")))
            res[value(r, "name")] = res.get(value(r, "name"), 0.0) + amount * dens.get(
                value(r, "name"), 0.0
            )
        lfo = res.get("LiquidFuel", 0.0) + res.get("Oxidizer", 0.0)
        if spec.category == "fuel_tank":
            want = (dry, dry + (lfo if spec.propellant == "LFO" else res.get(spec.propellant, 0.0)))
        elif spec.category == "liquid_engine":
            want = (dry, dry + lfo)  # Twin-Boar carries its own tank
        elif spec.category == "srb":
            want = (dry, dry + res.get("SolidFuel", 0.0))
        elif spec.category in ("command_pod", "recovery"):  # monoprop / ablator: fixed mass
            total = dry + sum(res.values())
            want = (total, total)
        else:  # probes, structure, science...: the catalog takes them dry
            want = (dry, dry)
        got = {"m_dry": want[0], "m_wet": want[1], "cost": float(value(part, "cost", "nan"))}
        engines = [
            m
            for m in children(part, "MODULE")
            if value(m, "name") in ("ModuleEngines", "ModuleEnginesFX")
        ]
        if spec.category in ("liquid_engine", "srb"):
            if not engines:
                issues.append(f"{token}: no ModuleEngines in {spec.ksp_name}")
                continue
            eng = engines[0]
            keys = sorted(
                (floats(k) for c in children(eng, "atmosphereCurve") for k in values(c, "key")),
                key=lambda k: k[0],
            )
            curve = {k[0]: k[1] for k in keys}
            got.update(
                thrust_vac=float(value(eng, "maxThrust", "nan")),
                isp_vac=curve.get(0.0, 0.0),
                isp_asl=curve.get(1.0, 0.0),
                isp_zero_atm=keys[-1][0] if keys else 0.0,
            )
            locked = (value(eng, "throttleLocked", "False") or "False").lower() == "true"
            if spec.category == "liquid_engine" and spec.throttleable == locked:
                issues.append(
                    f"{token}.throttleable: catalog {spec.throttleable} vs KSP locked={locked}"
                )
            if (
                spec.isp_vac > 0
                and abs(spec.thrust_asl - spec.thrust_vac * spec.isp_asl / spec.isp_vac) > 0.05
            ):
                issues.append(
                    f"{token}.thrust_asl: {spec.thrust_asl} != thrust_vac * isp_asl / isp_vac"
                )
            if len(keys) > 3 or any(len(k) >= 4 for k in keys):
                _, want_curve = catalog_gen._expand_atmosphere_curve([list(k) for k in keys])
                ours = [list(k) for k in spec.isp_curve]
                if (
                    not want_curve
                    or len(ours) != len(want_curve)
                    or any(
                        abs(a - b) > 1e-6
                        for o, w in zip(ours, want_curve, strict=True)
                        for a, b in zip(o, w, strict=True)
                    )
                ):
                    issues.append(f"{token}.isp_curve: catalog {ours} vs KSP {want_curve}")
            gimbal = max(
                (
                    float(value(m, "gimbalRange", "0"))
                    for m in children(part, "MODULE")
                    if value(m, "name") == "ModuleGimbal"
                ),
                default=0.0,
            )
            got["gimbal_deg"] = gimbal
        for field, game in got.items():
            ours = getattr(spec, field)
            if not _close(game, ours):
                issues.append(f"{token}.{field}: catalog {ours:g} vs KSP {game:g}")
    return issues


def _cube_of(nums: list[float]) -> tuple[tuple[float, float], ...]:
    faces = [(nums[i * 3], nums[i * 3 + 1]) for i in range(6)]
    return (faces[2], faces[3], faces[0], faces[1], faces[4], faces[5])  # top, bottom, 4 sides


def _cube_diff(game: tuple, ours: DragCube) -> float:
    """Largest face mismatch in units of its tolerance (> 1 = out of tolerance)."""
    mine = (ours.top, ours.bottom, *ours.sides)
    return max(
        max(abs(ga - oa) / max(CUBE_AREA_TOL * oa, 0.003), abs(gd - od) / CUBE_COEF_TOL)
        for (ga, gd), (oa, od) in zip(game, mine, strict=True)
    )


def check_cubes(ksp: Path, parts: dict[str, dict]) -> tuple[list[str], list[str]]:
    """(issues, notes): drag cubes, shroud cubes, stack lengths and node size classes."""
    pdb = catalog_gen.load_part_database(ksp)
    reference = catalog_gen.load_reference_cubes()
    issues: list[str] = []
    procedural: list[str] = []
    local_drift: list[str] = []
    worst = (0.0, "")

    def compare(token: str, key: str, game: tuple, ours: DragCube | None) -> None:
        """A calibrated reference cube (docs/08 4.7) must equal the table; the local render may
        drift from it (noted). Any other cube must match the local render within tolerance."""
        nonlocal worst
        ref = reference.get(token, {}).get(key)
        if ours is None:
            issues.append(f"{token}: KSP has a {key}, the catalog none")
            return
        d = _cube_diff(game, ours)
        if ref is not None:
            mine = (ours.top, ours.bottom, *ours.sides)
            want = (tuple(ref["top"]), tuple(ref["bottom"]), *(tuple(f) for f in ref["sides"]))
            if mine != want:
                issues.append(f"{token}: {key} differs from the calibrated docs/08 table")
            if d > 1.0:
                local_drift.append(f"{token} {key} ({d:.0f}x tolerance)")
            return
        worst = max(worst, (d, token))
        if d > 1.0:
            issues.append(f"{token}: {key} differs (KSP {game} vs ours {ours})")

    for token, spec in KSP_PARTS_CATALOG.items():
        part = parts[token]
        variants, is_proc = pdb.get(spec.ksp_name, ({}, False))
        if spec.drag_cube_procedural or is_proc:
            if not (spec.drag_cube_procedural and is_proc):
                issues.append(
                    f"{token}: procedural flag catalog {spec.drag_cube_procedural} vs KSP {is_proc}"
                )
            procedural.append(token)
        else:
            nums = catalog_gen._select_launch_cube_variant(variants)
            if nums is None:
                issues.append(f"{token}: no drag cube in PartDatabase.cfg")
            else:
                compare(token, "drag_cube", _cube_of(nums), spec.drag_cube)
            if spec.category == "liquid_engine" and "Fairing" in variants:
                compare(
                    token,
                    "drag_cube_shrouded",
                    _cube_of(variants["Fairing"]),
                    spec.drag_cube_shrouded,
                )
        # stack length and node size classes (the inflatable shield / MTM name them upside down)
        s = _node_scale(part)
        top_raw = value(part, "node_stack_top")
        bot_key = next((k for k in BOTTOM_KEYS if value(part, k) is not None), None)
        bot_raw = value(part, bot_key) if bot_key else None

        def size(raw: str | None) -> int | None:
            if raw is None:
                return None
            f = [x.strip() for x in raw.split(",")]
            return int(float(f[6])) if len(f) > 6 and f[6] else 1

        sizes = (size(top_raw), size(bot_raw))
        if top_raw and bot_raw:
            y_top, y_bot = floats(top_raw)[1] * s, floats(bot_raw)[1] * s
            if y_bot > y_top:
                sizes = (sizes[1], sizes[0])
            if (
                spec.attach_mode != "radial"
                and spec.length_m is not None
                and abs(abs(y_top - y_bot) - spec.length_m) > 2e-3
            ):
                issues.append(f"{token}: length {spec.length_m} vs KSP {abs(y_top - y_bot):.4f}")
        if sizes != tuple(spec.node_sizes):
            issues.append(f"{token}: node sizes {spec.node_sizes} vs KSP {sizes}")
    for core, ours in PAYLOAD_CORE_CUBES.items():  # payload command parts
        nums = catalog_gen._select_launch_cube_variant(pdb.get(core, ({}, False))[0])
        if nums is None or _cube_diff(_cube_of(nums), ours) > 1.0:
            issues.append(f"payload core {core}: drag cube differs or missing")
    notes = [
        (
            f"{len(procedural)} procedural parts have no rendered cube in PartDatabase.cfg; the "
            f"catalog's cylinders built from their size are used: {', '.join(procedural)}"
        ),
        f"largest rendered-cube difference: {worst[0]:.2f} of tolerance ({worst[1]})",
        (
            f"{sum(len(v) for v in reference.values())} cubes pinned to the calibrated docs/08 4.7 "
            "table; this install's render of them differs beyond GPU tolerance for: "
            + (", ".join(local_drift) if local_drift else "none")
        ),
    ]
    return issues, notes


def check_control(parts: dict[str, dict]) -> tuple[list[str], list[str]]:
    """Reaction wheels (parts and built-in), fins (lift / control area / centre of lift) and the
    body-lift flags of every part."""
    issues = []
    n_wheels = n_fins = 0
    for token, spec in KSP_PARTS_CATALOG.items():
        part = parts[token]
        mods = children(part, "MODULE")
        wheel = max(
            (
                float(value(m, "PitchTorque", "0"))
                for m in mods
                if value(m, "name") == "ModuleReactionWheel"
            ),
            default=0.0,
        )
        n_wheels += wheel > 0.0
        if not _close(wheel, spec.wheel_torque_knm):
            issues.append(
                f"{token}.wheel_torque_knm: catalog {spec.wheel_torque_knm} vs KSP {wheel}"
            )
        if spec.category == "aero_fin":
            n_fins += 1
            lift = max(
                (
                    float(value(m, "deflectionLiftCoeff", "0"))
                    for m in mods
                    if value(m, "name") in ("ModuleLiftingSurface", "ModuleControlSurface")
                ),
                default=0.0,
            )
            ctrl = max(
                (
                    float(value(m, "ctrlSurfaceArea", "0"))
                    for m in mods
                    if value(m, "name") == "ModuleControlSurface"
                ),
                default=0.0,
            )
            col = value(part, "CoLOffset")
            col_x = abs(floats(col)[0]) if col else 0.0
            for field, game in (
                ("fin_lift_coeff", lift),
                ("fin_ctrl_frac", ctrl),
                ("fin_col_out_m", col_x),
            ):
                if not _close(game, getattr(spec, field), 1e-4):
                    issues.append(f"{token}.{field}: catalog {getattr(spec, field)} vs KSP {game}")
        if spec.attach_mode == "radial":  # side node -> upright; base node -> lies on its side
            att_raw = value(part, "node_attach")
            mount = "upright"
            if att_raw:
                att = floats(att_raw)
                off = math.hypot(att[0], att[2]) * _node_scale(part)
                if off < 1e-3 and len(att) >= 6 and abs(att[4]) >= 0.7:
                    mount = "base"
            if mount != spec.radial_mount:
                issues.append(f"{token}.radial_mount: catalog {spec.radial_mount!r} vs KSP {mount!r}")
        blm = value(part, "bodyLiftMultiplier")
        unattached = (
            value(part, "bodyLiftOnlyUnattachedLift", "False") or "False"
        ).lower() == "true"
        game_blm = 0.0 if (blm is not None and float(blm) == 0.0) or unattached else 1.0
        if game_blm != spec.body_lift_mult:
            issues.append(
                f"{token}.body_lift_mult: catalog {spec.body_lift_mult} vs KSP {game_blm}"
            )
    return issues, [f"{n_wheels} parts with reaction wheels, {n_fins} fins checked"]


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
    print(f"{len(parts)} of {len(KSP_PARTS_CATALOG)} catalog parts found in GameData")
    cube_issues, cube_notes = check_cubes(ksp, parts)
    control_issues, control_notes = check_control(parts)
    sections = {
        f"catalog: masses, propellant, engines, cost ({len(KSP_PARTS_CATALOG)} parts, docs/08 section 2)": (
            check_catalog(ksp, parts),
            [],
        ),
        "drag cubes, shrouds, lengths, node sizes (section 4.7)": (cube_issues, cube_notes),
        "reaction wheels, fins, body lift (sections 3, 4.8)": (control_issues, control_notes),
        "Physics.cfg drag (section 4.6)": (check_physics(ksp), []),
        "reaction-wheel constants & payload cores (section 3)": (check_torques(ksp), []),
        "lift curves & multipliers (section 4.8)": (check_lift(ksp), []),
    }
    for title, (issues, notes) in sections.items():
        print(f"\n== {title}: {'OK' if not issues else f'{len(issues)} difference(s)'}")
        for note in notes:
            print("  *", note)
        for issue in issues:
            print("  -", issue)


if __name__ == "__main__":
    main()
