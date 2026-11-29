"""Isolate the drag of an exposed stack ring ("narrow part on a wide one") in KSP.

The part zoo mixed rings into whole rockets and gave contradicting answers (a 1.25 m TD-12 on a
2.5 m Jumbo shows the ring in full, a 1.25 m FL-T100 on a 1.875 m FL-TX900 almost not at all), so
no occlusion rule fit every craft. Here the same Mk1 pod + FL-T100 sits on wide tanks of every
size, with and without a TD-12 above the step, plus a no-ring control; each craft stands on the
pad and KSP's own aero model (Flight.simulate_aerodynamic_force_at) gives the drag at AoA 0.

    python scripts/ksp_calibration/ring_experiment.py export [--save default]
    python scripts/ksp_calibration/ring_experiment.py measure      # needs KSP + kRPC, pad free
    python scripts/ksp_calibration/ring_experiment.py analyse [FILE]

The ring's share in the game is (game - sim without the ring) / (sim ring alone).
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

OUT = REPO / "artifacts" / "calibration"
# lower tank + matching engine (no second ring at the engine), per diameter
WIDE = {
    "1P25": ("TANK_FLT400", "ENG_SWIVEL"),
    "1P875": ("TANK_FLTX440", "ENG_BOBCAT"),
    "2P5": ("TANK_ROCKOMAX16", "ENG_SKIPPER"),
    "3P75": ("TANK_S3_3600", "ENG_RHINO"),
}
MACHS = (0.5, 1.2, 3.0)


def rockets() -> dict[str, dict]:
    out = {}
    for d, (tank, eng) in WIDE.items():
        out[f"KSPZOO_RING_T_{d}"] = {  # tank above the step: pod / FL-T100 / wide tank / engine
            "stages_top_down": [{"stage": 1, "parts": ["PAYLOAD_0.8T", "TANK_FLT100", tank, eng]}]
        }
        out[f"KSPZOO_RING_D_{d}"] = {  # decoupler above the step: ... / FL-T100 / TD-12 / wide
            "stages_top_down": [
                {"stage": 2, "parts": ["PAYLOAD_0.8T", "TANK_FLT100"]},
                {"stage": 1, "parts": ["DECOUPLER", tank, eng]},
            ]
        }
    return out


def sim_drag(rocket: dict, rho: float, speed: float, mach: float, ring: bool | None) -> float:
    """Simulator drag (N) at AoA 0 with the current rule (ring None), or with every upstream
    stack ring forced on (True) / off (False)."""
    from krpc_calibrate import sim_drag_lift_newton

    from simulator import vehicle as V

    if ring is None:
        return sim_drag_lift_newton(V.Vehicle.from_rocket_json(rocket), rho, speed, mach, 0.0)[0]
    v = V.Vehicle.from_rocket_json(rocket)
    n = len(v._stack_node_sizes())
    # distinct size classes everywhere -> every upstream ring counts; one class -> none does
    v._stack_node_sizes = (lambda n=n: [(i, i + 100) for i in range(n)]) if ring else (
        lambda n=n: [(0, 0)] * n
    )
    v._aero_key = -1
    return sim_drag_lift_newton(v, rho, speed, mach, 0.0)[0]


def cmd_export(args: argparse.Namespace) -> None:
    from make_test_crafts import validate_craft

    from demo.craft_export import KspInstall, rocket_to_craft

    ksp = KspInstall()
    dirs = [REPO / "artifacts" / "ksp_craft"]
    for save in args.save or []:
        dirs.append(ksp.path / "saves" / save / "Ships" / "VAB")
    for name, rocket in rockets().items():
        text = rocket_to_craft(rocket, name, ksp, "ring experiment")
        problems = validate_craft(text, ksp)
        if problems:
            raise SystemExit(f"{name}: {problems}")
        for d in dirs:
            d.mkdir(parents=True, exist_ok=True)
            (d / f"{name}.craft").write_text(text, encoding="utf-8")
    print(f"wrote {len(rockets())} crafts to", ", ".join(str(d) for d in dirs))


def cmd_measure(args: argparse.Namespace) -> None:
    from krpc_calibrate import active_vessel, connect, ksp_sound_speed

    from simulator.orbit import R_KERBIN, v_dot, v_scale, v_unit

    sc = connect().space_center
    kerbin = sc.bodies["Kerbin"]
    ref = kerbin.reference_frame
    rows = {}
    for name in rockets():
        if args.only and name not in args.only:
            continue
        vessel = active_vessel(sc, launch=True, craft=name)
        flight = vessel.flight(ref)
        up = v_unit(vessel.position(ref))
        nose = v_unit(vessel.direction(ref))
        rot = vessel.rotation(ref)
        pos = v_scale(up, R_KERBIN + args.alt)
        rho = kerbin.atmospheric_density_at_position(pos, ref)
        sound = ksp_sound_speed(kerbin.temperature_at(pos, ref))
        rows[name] = {"mass_t": vessel.mass / 1000.0, "points": []}
        for mach in MACHS:
            speed = mach * sound
            force = flight.simulate_aerodynamic_force_at(kerbin, pos, v_scale(nose, speed), rot)
            rows[name]["points"].append(
                {"mach": mach, "rho": rho, "speed": speed, "game_drag_n": -v_dot(force, nose)}
            )
        print(name, "mass", round(vessel.mass / 1000, 4), [round(p["game_drag_n"]) for p in rows[name]["points"]])
    path = OUT / f"ring_{time.strftime('%Y%m%d_%H%M%S')}.json"
    path.write_text(json.dumps(rows, indent=1), encoding="utf-8")
    print("saved", path)


def cmd_analyse(args: argparse.Namespace) -> None:
    f = args.file or max(glob.glob(str(OUT / "ring_*.json")), key=os.path.getmtime)
    data = json.loads(Path(f).read_text(encoding="utf-8"))
    rk = rockets()
    print(f"{f}\n{'craft':22s} {'Mach':>4} {'game N':>9} {'sim no-ring':>11} {'ring alone':>10} "
          f"{'share':>6} {'game/sim':>8}")
    for name, row in data.items():
        for p in row["points"]:
            off = sim_drag(rk[name], p["rho"], p["speed"], p["mach"], False)
            on = sim_drag(rk[name], p["rho"], p["speed"], p["mach"], True)
            cur = sim_drag(rk[name], p["rho"], p["speed"], p["mach"], None)
            share = (p["game_drag_n"] - off) / (on - off) if on - off > 1.0 else math.nan
            print(f"{name:22s} {p['mach']:4.1f} {p['game_drag_n']:9.0f} {off:11.0f} {on - off:10.0f} "
                  f"{share:6.2f} {p['game_drag_n'] / cur:8.3f}")


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("export")
    e.add_argument("--save", nargs="*")
    e.set_defaults(func=cmd_export)
    m = sub.add_parser("measure")
    m.add_argument("--only", nargs="+")
    m.add_argument("--alt", type=float, default=2000.0)
    m.set_defaults(func=cmd_measure)
    a = sub.add_parser("analyse")
    a.add_argument("file", nargs="?")
    a.set_defaults(func=cmd_analyse)
    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
