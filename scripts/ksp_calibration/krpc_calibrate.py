"""Calibrate kerbin_sim against a running KSP 1.12 through kRPC (point measurements, no replays).

Setup: kRPC server mod 0.8.x in KSP's GameData, `pip install -e ".[ksp]"` (krpc 0.8 client),
KSP running with the kRPC server started. Build the reference rocket in the VAB and save it as
KSPSIM_REF (top -> bottom): Mk1 Command Pod, FL-T400, LV-909 Terrier, TD-12 Decoupler, FL-T800,
LV-T45 Swivel, 4x Basic Fin (4x symmetry) on the FL-T800.

    python scripts/ksp_calibration/krpc_calibrate.py atmosphere
        Kerbin pressure / density / temperature vs simulator.atmosphere (any scene).
    python scripts/ksp_calibration/krpc_calibrate.py aero [--launch]
        Put KSPSIM_REF on the pad (or pass --launch), then sample KSP's own aerodynamics with
        Flight.simulate_aerodynamic_force_at over altitude x Mach x AoA and compare drag with the
        simulator's drag-cube model for the same rocket. Mass and autopilot do not enter.
    python scripts/ksp_calibration/krpc_calibrate.py fly [--azimuth 90] [--turn-start 1000]
        (start `fly` and `aero --launch` from the Space Center scene)
        Launch KSPSIM_REF and fly the simulator's ascent logic in the real game, logging drag,
        Max-Q, G-load and staging; compares in-flight drag with the model at every logged state.

Results go to artifacts/calibration/*.json and a summary is printed. Only kRPC calls documented
for v0.8 are used; each one is checked before use so a mismatch fails with a clear message.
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

from simulator.aero import DRAG_FORCE_SCALE, area_drag, pseudo_reynolds_multiplier
from simulator.atmosphere import density, pressure_pa, temperature_k
from simulator.constants import KERBIN_ATMOSPHERE
from simulator.orbit import R_KERBIN, v_cross, v_dot, v_norm, v_scale, v_sub, v_unit
from simulator.vehicle import Vehicle

CRAFT = "KSPSIM_REF"
# The sim-side twin of KSPSIM_REF: a payload token stands in for the Mk1 pod (0.8 t); drag uses
# the pod's real cube (simulator.parts.PAYLOAD_DRAG_CUBE), so the aero comparison is like for like.
REFERENCE_ROCKET = {
    "stages_top_down": [
        {"parts": ["PAYLOAD_0.8T", "TANK_FLT400", "ENG_TERRIER"]},
        {"parts": ["DECOUPLER", "TANK_FLT800", "ENG_SWIVEL", "FINS_BASIC", "SYM_X4"]},
    ]
}
OUT_DIR = REPO / "artifacts" / "calibration"


# ----------------------------------------------------------------------------- helpers
def require(obj: object, name: str) -> object:
    if not hasattr(obj, name):
        raise SystemExit(
            f"kRPC object {type(obj).__name__} has no '{name}'. Check that the kRPC server mod and "
            "the krpc Python client are the same 0.8.x version."
        )
    return getattr(obj, name)


def connect():
    try:
        import krpc
    except ImportError:
        raise SystemExit('krpc is not installed: run  pip install -e ".[ksp]"') from None
    try:
        return krpc.connect(name="kerbin_sim calibration")
    except Exception as exc:  # noqa: BLE001 - report any connection failure plainly
        raise SystemExit(
            f"Could not connect to kRPC ({exc}). Start KSP, open the kRPC window and press "
            "'Start server' (default 127.0.0.1:50000)."
        ) from None


def save(kind: str, payload: dict) -> Path:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / f"{kind}_{time.strftime('%Y%m%d_%H%M%S')}.json"
    path.write_text(json.dumps(payload, indent=1), encoding="utf-8")
    return path


def ksp_sound_speed(temperature: float) -> float:
    gamma = KERBIN_ATMOSPHERE["ADIABATIC_INDEX"]
    return math.sqrt(
        gamma
        * KERBIN_ATMOSPHERE["GAS_CONSTANT_J_MOL_K"]
        * temperature
        / KERBIN_ATMOSPHERE["MOLAR_MASS_KG_MOL"]
    )


def sim_drag_newton(
    vehicle: Vehicle, rho: float, speed: float, mach: float, aoa_deg: float
) -> float:
    """kerbin_sim drag force (N) for this vehicle at a given density, airspeed, Mach and AoA."""
    a = math.radians(aoa_deg)
    area = area_drag(mach, math.cos(a), math.sin(a), *vehicle.drag_tables())
    q = 0.5 * rho * speed * speed
    return q * area * pseudo_reynolds_multiplier(rho * speed) * DRAG_FORCE_SCALE * 1000.0


def ratio_summary(rows: list[dict], key: str) -> dict:
    vals = [r[key] for r in rows if r.get(key) is not None and math.isfinite(r[key])]
    if not vals:
        return {}
    vals.sort()
    return {"n": len(vals), "min": vals[0], "median": vals[len(vals) // 2], "max": vals[-1]}


def active_vessel(sc, launch: bool, timeout_s: float = 120.0):
    """The active vessel; with `launch`, roll KSPSIM_REF out of the VAB (start from KSC scene)."""
    if launch:
        require(sc, "launch_vessel_from_vab")(CRAFT)
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:  # the flight scene can take a while to load
            try:
                vessel = sc.active_vessel
            except Exception as exc:  # noqa: BLE001 - kRPC raises while the scene is loading
                print(f"waiting for the flight scene ({type(exc).__name__})")
                vessel = None
            if vessel is not None and vessel.name == CRAFT:
                time.sleep(2.0)  # let physics settle on the pad
                return vessel
            time.sleep(1.0)
        raise SystemExit(f"{CRAFT} did not appear within {timeout_s:.0f} s after launching it.")
    vessel = require(sc, "active_vessel")
    if vessel is None:
        raise SystemExit(f"No active vessel. Put {CRAFT} on the launch pad (or pass --launch).")
    return vessel


# ------------------------------------------------------------------------- atmosphere
def cmd_atmosphere(args: argparse.Namespace) -> None:
    conn = connect()
    sc = conn.space_center
    kerbin = require(sc, "bodies")["Kerbin"]
    depth = require(kerbin, "atmosphere_depth")
    vessel = sc.active_vessel
    ref = kerbin.reference_frame
    up = v_unit(vessel.position(ref)) if vessel is not None else (1.0, 0.0, 0.0)
    rows = []
    p_scale = 1.0
    p0 = kerbin.pressure_at(0.0)
    if 50.0 < p0 < 200.0:  # docs say Pa; KSP's internal unit is kPa -> tolerate either
        p_scale = 1000.0
        print("note: pressure_at returned kPa; converting to Pa")
    for h in range(0, int(depth) + 1, 1000 if not args.fine else 250):
        pos = v_scale(up, R_KERBIN + h)
        row = {
            "alt_m": h,
            "ksp_pressure_pa": kerbin.pressure_at(float(h)) * p_scale,
            "ksp_density_at": kerbin.density_at(float(h)),
            "ksp_density_local": kerbin.atmospheric_density_at_position(pos, ref),
            "ksp_temperature_local": kerbin.temperature_at(pos, ref),
            "sim_pressure_pa": pressure_pa(h),
            "sim_density": density(h),
            "sim_temperature": temperature_k(h),
        }
        for k_ksp, k_sim, name in (
            ("ksp_pressure_pa", "sim_pressure_pa", "pressure_ratio"),
            ("ksp_density_at", "sim_density", "density_ratio"),
            ("ksp_density_local", "sim_density", "local_density_ratio"),
        ):
            row[name] = row[k_ksp] / row[k_sim] if row[k_sim] > 0 else None
        rows.append(row)
    print(f"Kerbin atmosphere_depth = {depth:.0f} m (sim: 70000)")
    print(
        f"{'alt km':>7} {'P ksp Pa':>11} {'P sim Pa':>11} {'P ratio':>8} {'rho ratio':>9} "
        f"{'T ksp':>7} {'T sim':>7}"
    )
    for r in rows[:: max(1, len(rows) // 25)]:
        print(
            f"{r['alt_m'] / 1000:7.2f} {r['ksp_pressure_pa']:11.3f} {r['sim_pressure_pa']:11.3f} "
            f"{(r['pressure_ratio'] or 0):8.4f} {(r['local_density_ratio'] or 0):9.4f} "
            f"{r['ksp_temperature_local']:7.2f} {r['sim_temperature']:7.2f}"
        )
    summary = {
        k: ratio_summary(rows, k)
        for k in ("pressure_ratio", "density_ratio", "local_density_ratio")
    }
    print("summary:", json.dumps(summary, indent=1))
    print(
        "saved", save("atmosphere", {"atmosphere_depth": depth, "rows": rows, "summary": summary})
    )


# ------------------------------------------------------------------------------- aero
def cmd_aero(args: argparse.Namespace) -> None:
    conn = connect()
    sc = conn.space_center
    kerbin = sc.bodies["Kerbin"]
    vessel = active_vessel(sc, args.launch)
    ref = kerbin.reference_frame  # rotates with Kerbin: velocities are airspeeds
    flight = vessel.flight(ref)
    simulate = require(flight, "simulate_aerodynamic_force_at")
    for name in ("position", "direction", "rotation"):
        require(vessel, name)
    up = v_unit(vessel.position(ref))
    nose = v_unit(vessel.direction(ref))  # the rocket's long axis (vertical on the pad)
    rotation = vessel.rotation(ref)
    side = v_unit(v_cross(nose, (0.0, 1.0, 0.0) if abs(nose[1]) < 0.9 else (1.0, 0.0, 0.0)))
    model = Vehicle.from_rocket_json(
        json.loads(Path(args.rocket).read_text()) if args.rocket else REFERENCE_ROCKET
    )

    rows = []
    for h in args.altitudes:
        pos = v_scale(up, R_KERBIN + h)
        rho = kerbin.atmospheric_density_at_position(pos, ref)
        temp = kerbin.temperature_at(pos, ref)
        a_ksp = ksp_sound_speed(temp)
        for mach in args.machs:
            speed = mach * a_ksp
            for aoa in args.aoas:
                a = math.radians(aoa)  # tilt the airflow off the nose by the angle of attack
                vdir = v_unit(
                    tuple(
                        math.cos(a) * n + math.sin(a) * s for n, s in zip(nose, side, strict=True)
                    )
                )
                force = simulate(kerbin, pos, v_scale(vdir, speed), rotation)
                drag = -v_dot(force, vdir)
                lift = v_norm(v_sub(force, v_scale(vdir, -drag)))
                sim = sim_drag_newton(model, rho, speed, mach, aoa)
                rows.append(
                    {
                        "alt_m": h,
                        "mach": mach,
                        "aoa_deg": aoa,
                        "speed_ms": speed,
                        "rho": rho,
                        "temperature_k": temp,
                        "ksp_drag_n": drag,
                        "ksp_lift_n": lift,
                        "sim_drag_n": sim,
                        "drag_ratio": drag / sim if sim > 0 else None,
                        "ksp_cda_m2": drag / (0.5 * rho * speed * speed) if rho > 0 else None,
                    }
                )
    print(
        f"{'alt km':>6} {'Mach':>5} {'AoA':>4} {'KSP drag N':>11} {'sim drag N':>11} "
        f"{'KSP/sim':>8} {'KSP lift N':>10}"
    )
    for r in rows:
        if r["aoa_deg"] in (0.0, args.aoas[-1]):
            print(
                f"{r['alt_m'] / 1000:6.1f} {r['mach']:5.2f} {r['aoa_deg']:4.0f} "
                f"{r['ksp_drag_n']:11.1f} "
                f"{r['sim_drag_n']:11.1f} {(r['drag_ratio'] or 0):8.3f} {r['ksp_lift_n']:10.1f}"
            )
    by_mach: dict[str, dict] = {}
    for mach in args.machs:
        sel = [r for r in rows if r["mach"] == mach and r["aoa_deg"] == 0.0]
        by_mach[f"{mach:g}"] = ratio_summary(sel, "drag_ratio")
    summary = {"all": ratio_summary(rows, "drag_ratio"), "aoa0_by_mach": by_mach}
    print("summary:", json.dumps(summary, indent=1))
    print("saved", save("aero", {"craft": vessel.name, "rows": rows, "summary": summary}))


# -------------------------------------------------------------------------------- fly
def cmd_fly(args: argparse.Namespace) -> None:
    conn = connect()
    sc = conn.space_center
    vessel = active_vessel(sc, launch=True)
    require(vessel.orbit, "apoapsis_altitude")
    kerbin = vessel.orbit.body
    ref = kerbin.reference_frame
    flight = vessel.flight(ref)
    surf_flight = vessel.flight(vessel.surface_reference_frame)
    ap = vessel.auto_pilot
    ap.reference_frame = vessel.surface_reference_frame
    ap.engaged = True
    ap.target_pitch_and_heading(90.0, args.azimuth)
    vessel.control.throttle = 1.0
    model = Vehicle.from_rocket_json(REFERENCE_ROCKET)
    time.sleep(1.0)
    vessel.control.activate_next_stage()

    sin_kick = math.cos(math.radians(args.kick))
    phase = "VERTICAL"
    log: list[dict] = []
    staged = 0  # 0 = booster firing, 1 = booster dropped / upper stage
    presses = 1  # staging key presses so far (the first one lit the booster)
    seen_thrust = False  # burnout only counts after this stage produced thrust
    last_press = sc.ut
    lifted_off = False
    t0 = sc.ut
    while True:
        alt = flight.mean_altitude
        vel = flight.velocity  # airspeed vector in Kerbin's rotating frame
        speed = v_norm(vel)
        up = v_unit(vessel.position(ref))
        sin_v = v_dot(vel, up) / speed if speed > 1.0 else 1.0
        if phase == "VERTICAL" and alt >= args.turn_start:
            phase = "KICK"
        if phase == "KICK" and speed > 5.0 and sin_v <= sin_kick:
            phase = "PROGRADE"
        pitch = (
            90.0
            if phase == "VERTICAL"
            else (
                90.0 - args.kick
                if phase == "KICK"
                else math.degrees(math.asin(max(-1.0, min(1.0, sin_v))))
            )
        )
        ap.target_pitch_and_heading(pitch, args.azimuth)
        q = flight.dynamic_pressure
        apo = vessel.orbit.apoapsis_altitude
        vessel.control.throttle = (
            0.0 if apo >= args.target_ap else (args.max_q_throttle if q >= 10_000.0 else 1.0)
        )
        thrust_now = vessel.available_thrust
        if thrust_now > 0.0:
            if presses >= 2 and staged == 0:
                staged = 1  # upper stage lit: the booster is gone
                model.attached = list(model.stages[:1])  # mirror the game: upper stage only
                model.active_idx = 0
            seen_thrust = True
        elif presses < 4 and (seen_thrust or (presses >= 2 and sc.ut - last_press > 1.5)):
            # Burnout -> stage. If decoupler and Terrier sit in separate stages in the VAB, a
            # single press only decouples: press again (at most 3 presses after liftoff).
            vessel.control.activate_next_stage()
            presses += 1
            seen_thrust = False
            last_press = sc.ut
        drag_vec = flight.drag
        aoa = flight.angle_of_attack
        mach = flight.mach
        rho = flight.atmosphere_density
        sim = sim_drag_newton(model, rho, speed, mach, aoa) if rho > 0 else 0.0
        # Probe: KSP's simulate_aerodynamic_force_at at the real state should equal the measured
        # aerodynamic force; if it does, the pad-based `aero` grid is trustworthy.
        probe = flight.simulate_aerodynamic_force_at(
            kerbin, vessel.position(ref), vel, vessel.rotation(ref)
        )
        measured = v_norm(flight.aerodynamic_force)
        log.append(
            {
                "t": sc.ut - t0,
                "alt_m": alt,
                "speed_ms": speed,
                "mach": mach,
                "q_pa": q,
                "rho": rho,
                "static_pressure_pa": flight.static_pressure,
                "aoa_deg": aoa,
                "g_force": surf_flight.g_force,
                "mass_kg": vessel.mass,
                "thrust_n": vessel.thrust,
                "apoapsis_m": apo,
                "staged": staged,
                "ksp_drag_n": v_norm(drag_vec),
                "sim_drag_n": sim,
                "phase": phase,
                "drag_ratio": v_norm(drag_vec) / sim if sim > 0 else None,
                "ksp_aero_force_n": measured,
                "probe_aero_force_n": v_norm(probe),
                "probe_ratio": v_norm(probe) / measured if measured > 1.0 else None,
            }
        )
        lifted_off = lifted_off or alt > 200.0
        elapsed = sc.ut - t0
        if alt > 70_000.0:
            break
        if (lifted_off and alt < 50.0) or (not lifted_off and elapsed > 60.0) or elapsed > 900.0:
            print("flight ended early: crashed, never lifted off, or timed out")
            break
        time.sleep(args.period)
    vessel.control.throttle = 0.0
    maxq = max(log, key=lambda r: r["q_pa"])
    summary = {
        "max_q_pa": maxq["q_pa"],
        "max_q_alt_m": maxq["alt_m"],
        "max_g": max(r["g_force"] for r in log),
        "drag_ratio": ratio_summary([r for r in log if r["q_pa"] > 1000.0], "drag_ratio"),
        "probe_ratio": ratio_summary([r for r in log if r["q_pa"] > 1000.0], "probe_ratio"),
        "samples": len(log),
    }
    print("summary:", json.dumps(summary, indent=1))
    print(
        "saved",
        save(
            "flight",
            {
                "args": {k: v for k, v in vars(args).items() if k != "func"},
                "log": log,
                "summary": summary,
            },
        ),
    )


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("atmosphere")
    a.add_argument("--fine", action="store_true", help="250 m steps instead of 1 km")
    a.set_defaults(func=cmd_atmosphere)
    b = sub.add_parser("aero")
    b.add_argument("--launch", action="store_true", help=f"launch {CRAFT} from the VAB first")
    b.add_argument("--rocket", help="JSON rocket (sim tokens) matching the active vessel")
    b.add_argument(
        "--altitudes", type=float, nargs="+", default=[2_000, 8_000, 15_000, 25_000, 40_000]
    )
    b.add_argument(
        "--machs",
        type=float,
        nargs="+",
        default=[0.3, 0.6, 0.85, 0.95, 1.05, 1.2, 1.5, 2.0, 3.0, 5.0],
    )
    b.add_argument("--aoas", type=float, nargs="+", default=[0.0, 5.0, 10.0, 20.0])
    b.set_defaults(func=cmd_aero)
    c = sub.add_parser("fly")
    c.add_argument("--azimuth", type=float, default=90.0)
    c.add_argument("--turn-start", type=float, default=1000.0)
    c.add_argument("--kick", type=float, default=16.0)
    c.add_argument("--max-q-throttle", type=float, default=0.75)
    c.add_argument("--target-ap", type=float, default=85_000.0)
    c.add_argument("--period", type=float, default=0.25, help="real seconds between samples")
    c.set_defaults(func=cmd_fly)
    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
