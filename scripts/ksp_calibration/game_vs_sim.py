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

from simulator.atmosphere import kerbin_pressure_temperature, sun_mult, surface_offset_k
from simulator.constants import KSC_LAUNCH_SITE
from simulator.replay import Program, fly_program, record_program

KSC_LAT_DEG = KSC_LAUNCH_SITE["LATITUDE_DEG"]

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


def recover_pad_vessel(sc, vessel) -> None:
    """Recover `vessel` if it still sits on the pad (its crew becomes available again)."""
    try:
        if vessel is not None and vessel.situation == sc.VesselSituation.pre_launch:
            vessel.recover()
            time.sleep(3.0)
    except Exception:  # noqa: BLE001, S110 - nothing to recover, or the scene is changing
        pass


def launch(conn, craft: str, timeout_s: float = 180.0):
    """Roll `craft` out of the VAB with a pilot and return it once it sits on the pad."""
    sc = conn.space_center
    try:
        old = sc.active_vessel
    except Exception:  # noqa: BLE001 - no vessel outside the flight scene
        old = None
    recover_pad_vessel(sc, old)  # frees its pilot, so launches do not keep hiring kerbals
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


TRIM_GAIN = 0.5  # 1/s: the trim converges over ~2 s
TRIM_MAX_DEG = 1.5
TRIM_FREEZE_DEG = 2.0


def _safe(stream):
    try:
        return stream()
    except Exception:  # noqa: BLE001 - e.g. the autopilot disengaged: log nothing, keep flying
        return None


def _angle_deg(a, b) -> float:
    c = _dot(a, b) / (_norm(a) * _norm(b))
    return math.degrees(math.acos(max(-1.0, min(1.0, c))))


def sun_hour_angle(sc, body) -> float:
    """Sun hour angle at the launch pad now, deg (0 = local noon, grows through the day)."""
    from krpc_calibrate import KSC_LON_DEG, _hour_angle_deg

    return _hour_angle_deg(sc, body, KSC_LAT_DEG, KSC_LON_DEG)[0]


def fly_in_game(
    conn,
    craft: str,
    n_stages: int,
    prog: Program,
    t_end: float,
    log_dt: float,
    use_trim: bool = True,
) -> dict:
    """Fly `prog` open loop in KSP and log frame-independent state every `log_dt` s."""
    sc = conn.space_center
    v = launch(conn, craft)
    body = v.orbit.body
    radius = body.equatorial_radius
    nonrot = body.non_rotating_reference_frame
    srf = v.surface_reference_frame
    f_srf, f_body, orbit = v.flight(srf), v.flight(body.reference_frame), v.orbit
    # airspeed vector in the local up/north/east axes (srf itself moves with the vessel)
    hybrid = sc.ReferenceFrame.create_hybrid(position=body.reference_frame, rotation=srf)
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
        "dir": conn.add_stream(v.direction, srf),
        # actual in-flight aerodynamic force and airflow (surface frame), to check lift directly
        "aero": conn.add_stream(getattr, f_srf, "aerodynamic_force"),
        "v_srf_s": conn.add_stream(getattr, v.flight(hybrid), "velocity"),
    }
    # actual thrust direction of every engine (includes gimbal deflection), surface frame
    thrust_dirs = [
        conn.add_stream(e.thrusters[0].thrust_direction, srf)
        for e in v.parts.engines
        if e.thrusters
    ]
    ctrl, ap = v.control, v.auto_pilot
    hour_angle = sun_hour_angle(sc, body)
    ctrl.sas = False
    ctrl.rcs = False
    ap.reference_frame = srf
    pitch, heading, throttle = prog.at(0.0)
    ap.target_direction = surface_direction(pitch, heading)
    ap.engaged = True
    s["ap_err"] = conn.add_stream(getattr, ap, "error")  # only valid once engaged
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
            "ap_error_deg": _safe(s["ap_err"]),
            "dir_srf": s["dir"](),
            "aero_srf_n": _safe(s["aero"]),
            "v_srf_srf": _safe(s["v_srf_s"]),
            "thrust_dirs": [_safe(d) for d in thrust_dirs],
            "trim_deg": math.degrees(math.asin(min(1.0, _norm(trim)))),
        }

    # Outer trim loop (`trim=True`): kRPC's autopilot settles ~0.5 deg off the target in steady
    # burns. Integrate the measured pointing error (as a vector in the surface frame) and add it
    # to the target, slowly (TRIM_GAIN per s), capped, and frozen while the command moves fast or
    # the ship is far off target (e.g. during the pitch kick), so it only removes steady offsets.
    trim = (0.0, 0.0, 0.0)
    last_t = 0.0
    try:
        while True:
            now = s["ut"]()
            t = now - t0
            if t >= t_end:
                break
            pitch, heading, u = prog.at(t)
            cmd = surface_direction(pitch, heading)
            if use_trim:
                dt = max(0.0, t - last_t)
                ahead = surface_direction(*prog.at(t + 0.5)[:2])
                meas = s["dir"]()
                err = tuple(c - m for c, m in zip(cmd, meas, strict=True))
                moving = _angle_deg(cmd, ahead) > 0.25  # command turning faster than 0.5 deg/s
                if not moving and _angle_deg(cmd, meas) < TRIM_FREEZE_DEG and dt < 1.0:
                    trim = tuple(x + TRIM_GAIN * e * dt for x, e in zip(trim, err, strict=True))
                    cap = math.sin(math.radians(TRIM_MAX_DEG))
                    if _norm(trim) > cap:
                        trim = tuple(x * cap / _norm(trim) for x in trim)
                target = tuple(c + x for c, x in zip(cmd, trim, strict=True))
                n = _norm(target)
                ap.target_direction = tuple(x / n for x in target)
            else:
                ap.target_direction = cmd
            last_t = t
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
    for stream in [*s.values(), *thrust_dirs]:
        try:
            stream.remove()
        except Exception:  # noqa: BLE001, S110 - the vessel may be gone
            pass
    return {
        "craft": craft,
        "ut0": t0,
        "hour_angle_deg": hour_angle,
        "trim": use_trim,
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
    """The attitude the game's rocket actually held, and its throttle: the commanded one, except
    where the game produced no thrust although throttle was up (the moment between a stage
    burning out and the script pressing 'stage'), so the sim waits for the next stage like the
    game did instead of lighting it at the instant of flameout."""
    return [
        {
            "t": x["t"],
            "pitch_deg": x["pitch_deg"],
            "heading_deg": x["heading_deg"],
            "throttle": 0.0 if x["t"] > 1.0 and x["thrust_kn"] < 0.5 else x["throttle"],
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


def air_offset_k(game: dict) -> float:
    """The game's pad air-temperature offset for this flight: from the recorded sun hour angle,
    or (older recordings) from the temperature the game logged on the pad."""
    if game.get("hour_angle_deg") is not None:
        return surface_offset_k(game["hour_angle_deg"])
    first = game["samples"][0]
    alt = first["alt_m"]
    return (first["temp_k"] - kerbin_pressure_temperature(alt)[1]) / sun_mult(alt)


def simulate_against(run: dict) -> None:
    rocket, t_end = run["rocket"], run["t_end"]
    first = run["games"][0]
    run["sim_track"] = fly_program(
        rocket,
        run["program"],
        attitude="track",
        t_end=t_end,
        sample_dt=0.1,
        launch_alt_m=first.get("alt_pad_m"),
        temp_offset_k=air_offset_k(first),
    )
    run["sim_exact"] = [
        fly_program(
            rocket,
            exact_program(g),
            attitude="exact",
            t_end=g["samples"][-1]["t"],
            sample_dt=0.1,
            launch_alt_m=g.get("alt_pad_m"),
            temp_offset_k=air_offset_k(g),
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
        game = fly_in_game(
            conn, args.craft, n_stages, prog, t_end, args.log_dt, use_trim=not args.no_trim
        )
        last_t = game["samples"][-1]["t"] if game["samples"] else 0.0
        print(f"    ended: {game['end']} after {last_t:.1f} s, {len(game['samples'])} samples")
        if not game["samples"]:
            raise SystemExit("no samples logged: stopping (see 'ended' above)")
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
            p.add_argument(
                "--no-trim", action="store_true", help="plain kRPC autopilot (no pointing trim)"
            )
    c = sub.add_parser("compare")
    c.add_argument("file")
    c.add_argument("--resim", action="store_true", help="re-run the sim side with the current code")
    c.set_defaults(func=cmd_compare)
    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
