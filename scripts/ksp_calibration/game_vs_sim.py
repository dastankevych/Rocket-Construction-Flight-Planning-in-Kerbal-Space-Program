"""Fly the same control program in KSP (kRPC) and in kerbin_sim, and compare where each goes.

A program is a time-tagged pitch / heading / throttle timeline from first ignition (see
simulator.replay). The game flies it open loop with the kRPC autopilot (staging when the active
stage burns out, exactly like the sim); the sim flies it twice:

* `track`: the same program, with the sim's attitude model turning the ship (same input),
* `exact`: pointed exactly where the game's rocket actually pointed (physics only).

Programs: `vertical` (straight up at full throttle) and `orbit` (the sim autopilot's ascent and
circularization for the craft, recorded as a timeline).

    python scripts/ksp_calibration/game_vs_sim.py run --program vertical --repeats 2
    python scripts/ksp_calibration/game_vs_sim.py run --program orbit --repeats 2
    python scripts/ksp_calibration/game_vs_sim.py compare artifacts/calibration/game_vs_sim/<run>.json
    python scripts/ksp_calibration/game_vs_sim.py dry-run --program orbit     # sim only

Needs KSP at the Space Center with the kRPC server running and the KSPSIM_* crafts in the VAB
(make_test_crafts.py --save <save>). Results go to artifacts/calibration/game_vs_sim/.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_fleet import FLEET

from simulator.replay import Program, fly_program, record_program

OUT_DIR = REPO / "artifacts" / "calibration" / "game_vs_sim"
VERTICAL_T_END_S = 180.0
FIELDS = [  # (key, label, scale, format)
    ("alt_m", "alt km", 1e-3, "{:8.2f}"),
    ("speed_ms", "speed", 1.0, "{:7.1f}"),
    ("v_horizontal_ms", "v_hor", 1.0, "{:7.1f}"),
    ("mass_t", "mass t", 1.0, "{:7.3f}"),
    ("q_pa", "Q kPa", 1e-3, "{:6.2f}"),
    ("downrange_km", "dnrg km", 1.0, "{:7.2f}"),
]


# ---------------------------------------------------------------------------- programs
def build_program(name: str, craft: str, t_end: float | None) -> tuple[dict, list[dict], float]:
    _desc, rocket, plan, mission, _expected = FLEET[craft]
    if name == "vertical":
        end = t_end or VERTICAL_T_END_S
        controls = [
            {"t": 0.0, "pitch_deg": 90.0, "heading_deg": 90.0, "throttle": 1.0},
            {"t": end, "pitch_deg": 90.0, "heading_deg": 90.0, "throttle": 1.0},
        ]
        return rocket, controls, end
    if name == "orbit":
        controls = record_program(mission, rocket, plan)["controls"]
        return rocket, controls, t_end or controls[-1]["t"] + 10.0
    raise SystemExit(f"unknown program {name!r} (vertical, orbit)")


# -------------------------------------------------------------------------------- game
def surface_direction(pitch_deg: float, heading_deg: float) -> tuple[float, float, float]:
    """Unit vector in a vessel's surface frame (x up, y north, z east)."""
    p, h = math.radians(pitch_deg), math.radians(heading_deg)
    return (math.sin(p), math.cos(p) * math.cos(h), math.cos(p) * math.sin(h))


def _norm(a) -> float:
    return math.sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2])


def _cross(a, b):
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def _dot(a, b) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def pick_pilot(sc) -> str:
    """Name of a hired, unassigned kerbal; creates one when the roster has none left.

    Every test flight that ends in flight (orbit, escape) keeps its kerbal, so a save runs out
    of crew after a few runs. An uncrewed Mk1 pod has no control (it cannot even stage), so
    the rocket must always be launched with someone aboard.
    """
    names = set()
    for k in sc.kerbals:
        names.add(k.name)
        if k.type == sc.CrewMemberType.crew and k.roster_status == sc.RosterStatus.available:
            return k.name
    n = 1
    while f"Simtest{n} Kerman" in names:
        n += 1
    name = f"Simtest{n} Kerman"
    sc.create_kerbal(name, "Pilot", True)
    print(f"    no free crew in the save: created {name}")
    return name


def launch(conn, craft: str, timeout_s: float = 180.0):
    """Roll `craft` out of the VAB with a pilot and return it once it sits on the pad."""
    sc = conn.space_center
    try:
        old = sc.active_vessel
    except Exception:  # noqa: BLE001 - no vessel outside the flight scene
        old = None
    sc.launch_vessel("VAB", craft, "LaunchPad", crew=[pick_pilot(sc)], recover=True)
    pre_launch = sc.VesselSituation.pre_launch
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        try:
            v = sc.active_vessel
            if v is not None and v != old and v.name == craft and v.situation == pre_launch:
                time.sleep(3.0)  # let the pad physics settle
                if v.crew_count < 1 or v.control.state == sc.ControlState.none:
                    raise SystemExit(f"{craft} is on the pad without crew/control; not flying it")
                return v
        except SystemExit:
            raise
        except Exception:  # noqa: BLE001, S110 - kRPC raises while the scene loads
            pass
        time.sleep(1.0)
    raise SystemExit(f"{craft} did not reach the launch pad within {timeout_s:.0f} s")


def fly_in_game(
    conn, craft: str, n_stages: int, prog: Program, t_end: float, log_dt: float
) -> dict:
    """Fly `prog` open loop in KSP and log frame-independent state every `log_dt` s."""
    sc = conn.space_center
    v = launch(conn, craft)
    body = v.orbit.body
    radius = body.equatorial_radius
    nonrot = body.non_rotating_reference_frame
    srf = v.surface_reference_frame
    f_srf, f_body, orbit = v.flight(srf), v.flight(body.reference_frame), v.orbit
    s = {
        "ut": conn.add_stream(getattr, sc, "ut"),
        "pos": conn.add_stream(v.position, nonrot),
        "vel": conn.add_stream(v.velocity, nonrot),
        "mass": conn.add_stream(getattr, v, "mass"),
        "thrust": conn.add_stream(getattr, v, "thrust"),
        "avail": conn.add_stream(getattr, v, "available_thrust"),
        "pitch": conn.add_stream(getattr, f_srf, "pitch"),
        "heading": conn.add_stream(getattr, f_srf, "heading"),
        "srf_speed": conn.add_stream(getattr, f_body, "speed"),
        "q": conn.add_stream(getattr, f_body, "dynamic_pressure"),
        "mach": conn.add_stream(getattr, f_body, "mach"),
        "rho": conn.add_stream(getattr, f_body, "atmosphere_density"),
        "temp": conn.add_stream(getattr, f_body, "static_air_temperature"),
        "ap": conn.add_stream(getattr, orbit, "apoapsis_altitude"),
        "pe": conn.add_stream(getattr, orbit, "periapsis_altitude"),
        "inc": conn.add_stream(getattr, orbit, "inclination"),
    }
    ctrl, ap = v.control, v.auto_pilot
    ctrl.sas = False
    ctrl.rcs = False
    ap.reference_frame = srf
    pitch, heading, throttle = prog.at(0.0)
    ap.target_direction = surface_direction(pitch, heading)
    ap.engaged = True
    ctrl.throttle = throttle
    mass_pad = s["mass"]() / 1000.0
    r0 = s["pos"]()
    alt_pad = _norm(r0) - radius
    parts = [
        {
            "name": p.name,
            "title": p.title,
            "mass_t": p.mass / 1000.0,
            "dry_mass_t": p.dry_mass / 1000.0,
        }
        for p in v.parts.all
    ]
    crew = v.crew_count
    # t=0 is the clock just before the ignition command: the call itself returns frames later.
    t0 = sc.ut
    ctrl.activate_next_stage()
    stage_call_s = sc.ut - t0
    presses, seen_thrust, last_press = 1, False, t0
    events: list[list] = [[0.0, "IGNITION", "stage press 1"]]
    samples: list[dict] = []
    next_log, last_u, lifted = 0.0, throttle, False
    end = "program end"

    def sample(t: float, u: float) -> dict:
        r, vel = s["pos"](), s["vel"]()
        rn = _norm(r)
        cos_dr = max(-1.0, min(1.0, _dot(r, r0) / (rn * _norm(r0))))
        return {
            "t": round(t, 3),
            "alt_m": rn - radius,
            "speed_ms": _norm(vel),
            "v_radial_ms": _dot(vel, r) / rn,
            "v_horizontal_ms": _norm(_cross(r, vel)) / rn,
            "srf_speed_ms": s["srf_speed"](),
            "downrange_km": math.acos(cos_dr) * radius / 1000.0,
            "mass_t": s["mass"]() / 1000.0,
            "thrust_kn": s["thrust"]() / 1000.0,
            "throttle": u,
            "pitch_deg": s["pitch"](),
            "heading_deg": s["heading"](),
            "q_pa": s["q"](),
            "mach": s["mach"](),
            "rho": s["rho"](),
            "temp_k": s["temp"](),
            "ap_m": s["ap"](),
            "pe_m": s["pe"](),
            "inc_deg": math.degrees(s["inc"]()),
            "presses": presses,
        }

    try:
        while True:
            now = s["ut"]()
            t = now - t0
            if t >= t_end:
                break
            pitch, heading, u = prog.at(t)
            ap.target_direction = surface_direction(pitch, heading)
            if u != last_u:
                ctrl.throttle = u
                last_u = u
            # Staging: next press once the active stage has burnt out, as the sim does.
            if s["avail"]() > 0.0:
                seen_thrust = True
            elif presses < n_stages and (seen_thrust or now - last_press > 1.5):
                ctrl.activate_next_stage()
                presses, seen_thrust, last_press = presses + 1, False, now
                events.append([round(t, 3), "STAGE", f"stage press {presses}"])
            if t >= next_log:
                samples.append(sample(t, u))
                next_log = t + log_dt
            alt = _norm(s["pos"]()) - radius
            lifted = lifted or alt > 200.0
            if lifted and alt < 30.0:
                end = "hit the ground"
                break
            # Warp across a gap in the program (the sim's on-rails coast to the burn).
            t_next = prog.next_time_after(t)
            if u == 0.0 and alt > 70_500.0 and t_next is not None and t_next - t > 20.0:
                events.append([round(t, 3), "WARP", f"to t={t_next - 5.0:.1f}"])
                sc.warp_to(t0 + t_next - 5.0, max_physics_rate=1.0)
                continue
            time.sleep(0.005)
    except Exception as exc:  # noqa: BLE001 - a destroyed vessel invalidates every handle
        end = f"vessel lost ({type(exc).__name__}: {exc})"
    try:
        ctrl.throttle = 0.0
        samples.append(sample(s["ut"]() - t0, 0.0))
    except Exception:  # noqa: BLE001, S110 - the vessel may be gone
        pass
    for stream in s.values():
        try:
            stream.remove()
        except Exception:  # noqa: BLE001, S110 - the vessel may be gone
            pass
    return {
        "craft": craft,
        "mass_pad_t": mass_pad,
        "alt_pad_m": alt_pad,
        "parts": parts,
        "crew": crew,
        "stage_call_s": stage_call_s,
        "samples": samples,
        "events": events,
        "end": end,
    }


# --------------------------------------------------------------------------- compare
def interp(samples: list[dict], t: float, key: str) -> float | None:
    """Linear interpolation of samples[key] at time t (None outside the logged range)."""
    if not samples or t < samples[0]["t"] or t > samples[-1]["t"]:
        return None
    lo, hi = 0, len(samples) - 1
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if samples[mid]["t"] <= t:
            lo = mid
        else:
            hi = mid
    a, b = samples[lo], samples[hi]
    if a[key] is None or b[key] is None:
        return None
    if b["t"] == a["t"]:
        return a[key]
    f = (t - a["t"]) / (b["t"] - a["t"])
    return a[key] + f * (b[key] - a[key])


def exact_program(game: dict) -> list[dict]:
    """The attitude the game's rocket actually held, plus the commanded throttle."""
    return [
        {
            "t": x["t"],
            "pitch_deg": x["pitch_deg"],
            "heading_deg": x["heading_deg"],
            "throttle": x["throttle"],
        }
        for x in game["samples"]
    ]


def first_event_t(events: list, kinds: tuple[str, ...]) -> float | None:
    for e in events:
        kind = e["kind"] if isinstance(e, dict) else e[1]
        if kind in kinds:
            return e["t"] if isinstance(e, dict) else e[0]
    return None


def summarize(run: dict) -> str:
    lines = []
    games, track = run["games"], run["sim_track"]
    for i, game in enumerate(games):
        exact = run["sim_exact"][i]
        gs, ts, xs = game["samples"], track["samples"], exact["samples"]
        t_last = min(gs[-1]["t"], ts[-1]["t"], xs[-1]["t"])
        lines.append(f"\n=== game run {i + 1}: ended '{game['end']}' at t={gs[-1]['t']:.1f} s")
        lines.append(f"    sim track ended '{track['end']}', sim exact ended '{exact['end']}'")
        lines.append(
            f"    pad: game CoM alt {game.get('alt_pad_m', float('nan')):.1f} m, crew {game.get('crew')}, "
            f"ignition call took {game.get('stage_call_s', float('nan')):.2f} s of game time"
        )
        lines.append(
            f"    pad mass: game {game['mass_pad_t']:.3f} t, sim {ts[0]['mass_t']:.3f} t; "
            f"thrust at t=2 s: game {interp(gs, 2.0, 'thrust_kn') or 0:.1f} kN, "
            f"sim {interp(ts, 2.0, 'thrust_kn') or 0:.1f} kN"
        )
        g_stage = first_event_t(game["events"], ("STAGE",))
        s_stage = first_event_t(track["events"], ("STAGE_SEP", "STAGE_NO_SEP", "BURNOUT"))
        lines.append(f"    first burnout/staging: game t={g_stage}, sim t={s_stage}")
        head = f"{'t s':>6} " + " ".join(f"{label:>23}" for _, label, _, _ in FIELDS)
        lines.append("    each cell: game value | sim(track) - game | sim(exact) - game")
        lines.append(head)
        checkpoints = [float(x) for x in range(10, int(t_last) + 1, 10)] + [t_last]
        for t in checkpoints:
            cells = []
            for key, _label, scale, fmt in FIELDS:
                g = interp(gs, t, key)
                a = interp(ts, t, key)
                b = interp(xs, t, key)
                if g is None:
                    cells.append(f"{'-':>23}")
                    continue
                da = "  -  " if a is None else f"{(a - g) * scale:+.2f}"
                db = "  -  " if b is None else f"{(b - g) * scale:+.2f}"
                cells.append(f"{fmt.format(g * scale)}|{da:>7}|{db:>7}")
            lines.append(f"{t:6.1f} " + " ".join(cells))
        end_rows = [("game", gs[-1]), ("sim track", ts[-1]), ("sim exact", xs[-1])]
        for label, x in end_rows:
            ap = "inf" if x["ap_m"] is None else f"{x['ap_m'] / 1000:.2f}"
            lines.append(
                f"    final {label:9s}: Ap {ap} km  Pe {x['pe_m'] / 1000:.2f} km  "
                f"inc {x['inc_deg']:.3f} deg  alt {x['alt_m'] / 1000:.2f} km  mass {x['mass_t']:.3f} t"
            )
    if len(games) > 1:
        a, b = games[0]["samples"], games[1]["samples"]
        t_last = min(a[-1]["t"], b[-1]["t"])
        spread = {
            label: max(
                abs((interp(a, t, key) or 0) - (interp(b, t, key) or 0)) * scale
                for t in [float(x) for x in range(5, int(t_last) + 1, 5)] + [t_last]
            )
            for key, label, scale, _ in FIELDS
        }
        lines.append(
            "\n=== game-to-game spread (run 1 vs 2, max over the flight): "
            + ", ".join(f"{k} {v:.2f}" for k, v in spread.items())
        )
    return "\n".join(lines)


def simulate_against(run: dict) -> None:
    rocket, t_end = run["rocket"], run["t_end"]
    alt0 = run["games"][0].get("alt_pad_m")
    run["sim_track"] = fly_program(
        rocket, run["program"], attitude="track", t_end=t_end, sample_dt=0.1, launch_alt_m=alt0
    )
    run["sim_exact"] = [
        fly_program(
            rocket,
            exact_program(g),
            attitude="exact",
            t_end=g["samples"][-1]["t"],
            sample_dt=0.1,
            launch_alt_m=g.get("alt_pad_m"),
        )
        for g in run["games"]
    ]


# --------------------------------------------------------------------------------- CLI
def cmd_run(args: argparse.Namespace) -> None:
    import krpc

    rocket, controls, t_end = build_program(args.program, args.craft, args.t_end)
    prog = Program(controls)
    conn = krpc.connect(name="kerbin_sim game_vs_sim")
    run = {
        "craft": args.craft,
        "program_name": args.program,
        "rocket": rocket,
        "program": controls,
        "t_end": t_end,
        "games": [],
    }
    n_stages = len(rocket["stages_top_down"])
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / f"{args.craft}_{args.program}_{time.strftime('%Y%m%d_%H%M%S')}.json"
    for i in range(args.repeats):
        print(
            f"--- {args.craft} / {args.program}: game run {i + 1}/{args.repeats} ({t_end:.0f} s of flight)"
        )
        game = fly_in_game(conn, args.craft, n_stages, prog, t_end, args.log_dt)
        print(
            f"    ended: {game['end']} after {game['samples'][-1]['t']:.1f} s, {len(game['samples'])} samples"
        )
        run["games"].append(game)
        # Save after every flight so finished runs survive a later failure.
        path.write_text(json.dumps(run), encoding="utf-8")
    simulate_against(run)
    path.write_text(json.dumps(run), encoding="utf-8")
    print(summarize(run))
    print("\nsaved", path)


def cmd_compare(args: argparse.Namespace) -> None:
    run = json.loads(Path(args.file).read_text(encoding="utf-8"))
    if args.resim:
        simulate_against(run)
    print(summarize(run))


def cmd_dry_run(args: argparse.Namespace) -> None:
    rocket, controls, t_end = build_program(args.program, args.craft, args.t_end)
    out = fly_program(rocket, controls, attitude="track", t_end=t_end, sample_dt=0.1)
    x = out["samples"][-1]
    print(f"{len(controls)} controls, {t_end:.1f} s; sim ended '{out['end']}'")
    print("events:", [(e["t"], e["kind"]) for e in out["events"]])
    ap = "inf" if x["ap_m"] is None else f"{x['ap_m'] / 1000:.2f}"
    print(
        f"final: Ap {ap} km Pe {x['pe_m'] / 1000:.2f} km inc {x['inc_deg']:.3f} alt {x['alt_m'] / 1000:.2f} km"
    )


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name, func in (("run", cmd_run), ("dry-run", cmd_dry_run)):
        p = sub.add_parser(name)
        p.add_argument("--program", choices=["vertical", "orbit"], default="vertical")
        p.add_argument("--craft", default="KSPSIM_REF")
        p.add_argument("--t-end", type=float, default=None, help="seconds of flight to compare")
        p.set_defaults(func=func)
        if name == "run":
            p.add_argument("--repeats", type=int, default=1)
            p.add_argument("--log-dt", type=float, default=0.1, help="game seconds between samples")
    c = sub.add_parser("compare")
    c.add_argument("file")
    c.add_argument("--resim", action="store_true", help="re-run the sim side with the current code")
    c.set_defaults(func=cmd_compare)
    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
