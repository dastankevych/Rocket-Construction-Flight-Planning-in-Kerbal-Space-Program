"""Build the KSP test fleet as .craft files, validate them, and record simulator predictions.

    python scripts/ksp_calibration/make_test_crafts.py [--ksp PATH] [--save SANDBOX_SAVE]

Writes artifacts/ksp_craft/<NAME>.craft and artifacts/ksp_craft/predictions.json; with --save the
crafts are also copied into <KSP>/saves/<SAVE>/Ships/VAB (only KSPSIM_* / KSPZOO_* files).
Use a sandbox save: every part is unlocked there. Then fly them with
    python scripts/ksp_calibration/krpc_calibrate.py fleet
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_fleet import FLEET, ZOO, ZOO_EXPANDED

from demo.craft_export import KspInstall, craft_name, rocket_to_craft
from demo.ksp_files import DEFAULT_KSP, children, parse_confignode, value
from simulator.kerbin_sim import simulate_mission
from simulator.parts import parse_stage_tokens

OUT = REPO / "artifacts" / "ksp_craft"
# Modules KSP adds to parts at load time (present in game-saved crafts but not in part configs).
RUNTIME_MODULES = {"ModuleTripLogger"}


def validate_craft(text: str, ksp: KspInstall) -> list[str]:
    """Structural checks KSP would otherwise fail on at load time."""
    root = parse_confignode(text)
    parts = [n for name, n in root["nodes"] if name == "PART"]
    refs = {value(p, "part") for p in parts}
    problems = []
    if len(refs) != len(parts):
        problems.append("duplicate part ids")
    linked = set()
    for p in parts:
        ref = value(p, "part")
        for key in ("link", "sym"):
            for target in (v for k, v in p["values"] if k == key):
                if target not in refs:
                    problems.append(f"{ref}: {key} -> unknown {target}")
                if key == "link":
                    linked.add(target)
        for k, v in p["values"]:
            if k in ("attN", "srfN"):
                target = v.split(",")[1].split("|")[0]
                target = target[:-2] if k == "attN" and target.endswith("_0") else target
                if target not in refs:
                    problems.append(f"{ref}: {k} -> unknown {target}")
        cname = ref.rsplit("_", 1)[0]
        cfg = next((n for n, part in ksp.parts.items() if craft_name(n) == cname), None)
        if cfg is None:
            problems.append(f"{ref}: no part config")
            continue
        allowed = {value(m, "name") for m in children(ksp.parts[cfg], "MODULE")} | RUNTIME_MODULES
        for module in children(p, "MODULE"):
            if value(module, "name") not in allowed:
                problems.append(f"{ref}: module {value(module, 'name')} not on {cfg}")
    roots = refs - linked
    if len(roots) != 1:
        problems.append(f"part tree has {len(roots)} roots: {sorted(roots)}")
    return problems


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--ksp", default=str(DEFAULT_KSP))
    ap.add_argument(
        "--save", help="sandbox save folder under <KSP>/saves to install the crafts into"
    )
    args = ap.parse_args()

    ksp = KspInstall(args.ksp)
    OUT.mkdir(parents=True, exist_ok=True)
    vab = None
    if args.save:
        vab = Path(args.ksp) / "saves" / args.save / "Ships" / "VAB"
        if not vab.parent.parent.is_dir():
            raise SystemExit(f"No save folder {vab.parent.parent}")
        vab.mkdir(parents=True, exist_ok=True)

    predictions = {}
    print(f"{'craft':16s} {'sim verdict':28s} {'max G':>6} {'max Q kPa':>9}  parts")
    for name, (desc, rocket, plan, mission, expected) in {**FLEET, **ZOO, **ZOO_EXPANDED}.items():
        assert re.fullmatch(r"KSP(SIM|ZOO)_[A-Z0-9_]+", name)
        text = rocket_to_craft(rocket, name, ksp, desc)
        problems = validate_craft(text, ksp)
        if problems:
            raise SystemExit(f"{name}: invalid craft:\n  " + "\n  ".join(problems))
        (OUT / f"{name}.craft").write_text(text, encoding="utf-8")
        if vab is not None:
            (vab / f"{name}.craft").write_text(text, encoding="utf-8")
        res = simulate_mission(mission, rocket, plan, record_telemetry=False)
        verdict = "ORBIT" if res.success else str(res.error_code)
        predictions[name] = {
            "description": desc,
            "rocket": rocket,
            "plan": plan,
            "mission": mission,
            "expected": expected or "ORBIT",
            "sim_verdict": verdict,
            "sim_detail": res.error_detail,
            "sim_max_g": res.max_g,
            "sim_max_q_pa": res.max_q_pa,
            "sim_orbit_km": [res.orbit.pe_alt_m / 1000, res.orbit.ap_alt_m / 1000],
            "sim_events": [(e.t, e.kind, e.message) for e in res.events],
        }
        n_parts = sum(
            c for st in rocket["stages_top_down"] for _, c in parse_stage_tokens(st["parts"]).items
        )
        print(f"{name:16s} {verdict:28s} {res.max_g:6.2f} {res.max_q_pa / 1000:9.1f}  {n_parts}")
    (OUT / "predictions.json").write_text(json.dumps(predictions, indent=1), encoding="utf-8")
    print(f"\nwrote {len(FLEET) + len(ZOO) + len(ZOO_EXPANDED)} crafts to {OUT}" + (f" and {vab}" if vab else ""))


if __name__ == "__main__":
    main()
