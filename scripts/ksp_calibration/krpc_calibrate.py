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

from simulator.atmosphere import density, pressure_pa, temperature_k
from simulator.constants import KERBIN_ATMOSPHERE
from simulator.orbit import R_KERBIN, v_cross, v_dot, v_norm, v_scale, v_sub, v_unit
from simulator.vehicle import Vehicle

CRAFT = "KSPSIM_REF"
# The sim-side twin of KSPSIM_REF: a payload token stands in for the Mk1 pod (0.8 t); drag uses
# the pod's real cube (simulator.parts.payload_build), so the aero comparison is like for like.
REFERENCE_ROCKET = {
    "stages_top_down": [
        {"parts": ["PAYLOAD_0.8T", "TANK_FLT400", "ENG_TERRIER"]},
        {"parts": ["DECOUPLER", "TANK_FLT800", "ENG_SWIVEL", "FINS_BASIC", "SYM_X4"]},
    ]
}
OUT_DIR = REPO / "artifacts" / "calibration"


# ----------------------------------------------------------------------------- helpers
def require(obj: object, name: str) -> object:
    # Check the class: reading some properties raises in the wrong state (autopilot.error).
    if not hasattr(type(obj), name) and not hasattr(obj, name):
        raise SystemExit(
            f"kRPC object {type(obj).__name__} has no '{name}'. Check that the kRPC server mod and "
            "the krpc Python client are the same 0.8.x version."
        )
    if isinstance(getattr(type(obj), name, None), property):
        return None  # exists; do not read it here (some raise in the wrong state)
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


def sim_drag_lift_newton(
    vehicle: Vehicle, rho: float, speed: float, mach: float, aoa_deg: float
) -> tuple[float, float]:
    """kerbin_sim (drag, lift) in N for this vehicle at a given density, airspeed, Mach and AoA:
    drag cubes, body lift and the fins' lifting-surface forces. Lift is positive toward the
    nose, as in cmd_lift."""
    from simulator.aero import lift_coefficients
    from simulator.kerbin_sim import _aero_kn

    a = math.radians(aoa_deg)
    body, fins = vehicle.lift_geometry()
    weights = (
        math.cos(a),
        math.sin(a),
        *vehicle.drag_tables(),
        (0.0, 0.0, 1.0),
        *lift_coefficients(aoa_deg, body, fins),
        None,
    )
    f = _aero_kn(math.sin(a) * speed, 0.0, math.cos(a) * speed, speed, rho, speed / mach, weights)
    drag = -(f[0] * math.sin(a) + f[2] * math.cos(a)) * 1000.0
    lift = (-f[0] * math.cos(a) + f[2] * math.sin(a)) * 1000.0
    return drag, lift


def sim_drag_newton(
    vehicle: Vehicle, rho: float, speed: float, mach: float, aoa_deg: float
) -> float:
    """kerbin_sim drag force (N); see sim_drag_lift_newton."""
    return sim_drag_lift_newton(vehicle, rho, speed, mach, aoa_deg)[0]


def ratio_summary(rows: list[dict], key: str) -> dict:
    vals = [r[key] for r in rows if r.get(key) is not None and math.isfinite(r[key])]
    if not vals:
        return {}
    vals.sort()
    return {"n": len(vals), "min": vals[0], "median": vals[len(vals) // 2], "max": vals[-1]}


def active_vessel(sc, launch: bool, timeout_s: float = 120.0, craft: str = CRAFT):
    """The active vessel; with `launch`, roll `craft` out of the VAB (recovering what is there)."""
    if launch:
        try:
            old = sc.active_vessel
        except Exception:  # noqa: BLE001 - no vessel outside the flight scene
            old = None
        # Always with a pilot: an uncrewed Mk1 pod fails KSP's "no control sources" pre-flight
        # check, which pops a confirmation dialog in the game and blocks the launch call.
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from game_vs_sim import pick_pilot, recover_pad_vessel

        recover_pad_vessel(sc, old)
        try:
            sc.launch_vessel("VAB", craft, "LaunchPad", crew=[pick_pilot(sc)], recover=True)
        except Exception as exc:
            if "seats" not in str(exc):
                raise
            # A probe-core payload (simulator.parts.payload_build) has no seat; the core itself
            # is the control source, so KSP's pre-flight check passes uncrewed.
            sc.launch_vessel("VAB", craft, "LaunchPad", crew=[], recover=True)
        deadline = time.monotonic() + timeout_s
        on_pad = (sc.VesselSituation.pre_launch, sc.VesselSituation.landed)
        last_note = 0.0
        while time.monotonic() < deadline:  # the flight scene can take a while to load
            try:
                vessel = sc.active_vessel
                fresh = (
                    vessel is not None
                    and vessel != old
                    and vessel.name.startswith(craft)
                    and vessel.situation in on_pad
                )
                if not fresh and vessel is not None and time.monotonic() - last_note > 15.0:
                    last_note = time.monotonic()
                    print(f"    waiting: active vessel {vessel.name!r}, {vessel.situation}")
            except Exception as exc:  # noqa: BLE001 - kRPC raises while the scene is loading
                print(f"waiting for the flight scene ({type(exc).__name__})")
                fresh = False
            if fresh:
                time.sleep(2.0)  # let physics settle on the pad
                return vessel
            time.sleep(1.0)
        raise SystemExit(f"{craft} did not appear within {timeout_s:.0f} s after launching it.")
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


# ------------------------------------------------------------------------------- lift
def cmd_lift(args: argparse.Namespace) -> None:
    """Signed lift and drag from KSP's own aero model for each fleet craft on the pad.

    Lift is the force component perpendicular to the airflow, positive toward the nose (it turns
    the velocity toward where the rocket points); `side` is the out-of-plane remainder. Two roll
    planes 90 deg apart show whether the fin orientation matters.
    """
    conn = connect()
    sc = conn.space_center
    kerbin = sc.bodies["Kerbin"]
    ref = kerbin.reference_frame
    out: dict[str, list[dict]] = {}
    for craft in args.crafts:
        vessel = active_vessel(sc, launch=True, craft=craft)
        flight = vessel.flight(ref)
        simulate = require(flight, "simulate_aerodynamic_force_at")
        up = v_unit(vessel.position(ref))
        nose = v_unit(vessel.direction(ref))
        rotation = vessel.rotation(ref)
        side_a = v_unit(v_cross(nose, (0.0, 1.0, 0.0) if abs(nose[1]) < 0.9 else (1.0, 0.0, 0.0)))
        side_b = v_unit(v_cross(nose, side_a))
        rows = []
        for h in args.altitudes:
            pos = v_scale(up, R_KERBIN + h)
            rho = kerbin.atmospheric_density_at_position(pos, ref)
            temp = kerbin.temperature_at(pos, ref)
            sound = ksp_sound_speed(temp)
            for mach in args.machs:
                speed = mach * sound
                q = 0.5 * rho * speed * speed
                for plane, side in (("a", side_a), ("b", side_b)):
                    for aoa in args.aoas:
                        a = math.radians(aoa)
                        vdir = v_unit(
                            tuple(
                                math.cos(a) * n + math.sin(a) * s
                                for n, s in zip(nose, side, strict=True)
                            )
                        )
                        force = simulate(kerbin, pos, v_scale(vdir, speed), rotation)
                        drag = -v_dot(force, vdir)
                        # unit vector perpendicular to the airflow, toward the nose
                        perp = v_sub(nose, v_scale(vdir, v_dot(nose, vdir)))
                        lift_dir = v_unit(perp) if v_norm(perp) > 1e-9 else v_scale(side, -1.0)
                        lift = v_dot(force, lift_dir)
                        rest = v_sub(force, v_add3(v_scale(vdir, -drag), v_scale(lift_dir, lift)))
                        rows.append(
                            {
                                "alt_m": h,
                                "mach": mach,
                                "aoa_deg": aoa,
                                "plane": plane,
                                "speed_ms": speed,
                                "rho": rho,
                                "temperature_k": temp,
                                "q_pa": q,
                                "drag_n": drag,
                                "lift_n": lift,
                                "side_n": v_norm(rest),
                            }
                        )
        out[craft] = rows
        ten = [r for r in rows if r["aoa_deg"] == 10.0 and r["plane"] == "a"]
        for r in ten[:: max(1, len(ten) // 4)]:
            print(
                f"{craft:15s} alt {r['alt_m'] / 1000:4.0f} km M {r['mach']:4.2f} AoA 10: "
                f"lift {r['lift_n']:9.1f} N  drag {r['drag_n']:9.1f} N  q {r['q_pa']:8.0f} Pa"
            )
    print("saved", save("lift", {"crafts": out}))


def v_add3(a, b):
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


# ------------------------------------------------------------------------------- zoo
def cmd_zoo(args: argparse.Namespace) -> None:
    """Put each part-zoo craft (test_fleet.ZOO) on the pad and check it against the simulator:
    total mass, part count, which parts sit in the staging sequence, and KSP's own aerodynamic
    force (simulate_aerodynamic_force_at) vs the simulator's drag and lift."""
    from demo.craft_export import KspInstall, rocket_to_craft

    zoo = {k: v for k, v in _fleet().items() if k.startswith("KSPZOO_")}
    conn = connect()
    sc = conn.space_center
    kerbin = sc.bodies["Kerbin"]
    ref = kerbin.reference_frame
    ksp = KspInstall()
    out = {}
    for craft in args.only or list(zoo):
        _desc, rocket, *_ = zoo[craft]
        model = Vehicle.from_rocket_json(rocket)
        n_craft = rocket_to_craft(rocket, craft, ksp).count("\nPART\n")
        vessel = active_vessel(sc, launch=True, craft=craft)
        parts = vessel.parts.all
        staged = sorted({(p.name, p.stage) for p in parts if p.stage >= 0})
        unstaged = sorted({p.name for p in parts if p.stage < 0})
        row = {
            "game_mass_t": vessel.mass / 1000.0,
            "sim_mass_t": model.mass_t,
            "game_parts": len(parts),
            "craft_parts": n_craft,
            "activated_in_staging": staged,
            "never_staged": unstaged,
            "part_masses": [(p.name, p.mass / 1000.0, p.dry_mass / 1000.0) for p in parts],
            "aero": [],
        }
        flight = vessel.flight(ref)
        simulate = require(flight, "simulate_aerodynamic_force_at")
        up = v_unit(vessel.position(ref))
        nose = v_unit(vessel.direction(ref))
        rotation = vessel.rotation(ref)
        side = v_unit(v_cross(nose, (0.0, 1.0, 0.0) if abs(nose[1]) < 0.9 else (1.0, 0.0, 0.0)))
        for h in args.altitudes:
            pos = v_scale(up, R_KERBIN + h)
            rho = kerbin.atmospheric_density_at_position(pos, ref)
            sound = ksp_sound_speed(kerbin.temperature_at(pos, ref))
            for mach in args.machs:
                speed = mach * sound
                for aoa in args.aoas:
                    a = math.radians(aoa)
                    vdir = v_unit(
                        tuple(
                            math.cos(a) * n + math.sin(a) * w
                            for n, w in zip(nose, side, strict=True)
                        )
                    )
                    force = simulate(kerbin, pos, v_scale(vdir, speed), rotation)
                    drag = -v_dot(force, vdir)
                    perp = v_sub(nose, v_scale(vdir, v_dot(nose, vdir)))
                    lift = v_dot(force, v_unit(perp)) if v_norm(perp) > 1e-9 else 0.0
                    sim_drag, sim_lift = sim_drag_lift_newton(model, rho, speed, mach, aoa)
                    row["aero"].append(
                        {
                            "alt_m": h,
                            "mach": mach,
                            "aoa_deg": aoa,
                            "game_drag_n": drag,
                            "sim_drag_n": sim_drag,
                            "game_lift_n": lift,
                            "sim_lift_n": sim_lift,
                        }
                    )
        out[craft] = row
        print(
            f"\n{craft}: mass game {row['game_mass_t']:.4f} t / sim {row['sim_mass_t']:.4f} t, "
            f"parts game {row['game_parts']} / craft {n_craft}"
        )
        print(f"    staged: {staged}")
        print(f"    never staged: {unstaged}")
        for r in row["aero"]:
            dr = r["game_drag_n"] / r["sim_drag_n"] if r["sim_drag_n"] else float("nan")
            big = abs(r["sim_lift_n"]) > 1.0
            lr = r["game_lift_n"] / r["sim_lift_n"] if big else float("nan")
            print(
                f"    {r['alt_m'] / 1000:4.0f} km M{r['mach']:4.2f} AoA {r['aoa_deg']:4.1f}: "
                f"drag {r['game_drag_n']:9.0f} / {r['sim_drag_n']:9.0f} N ({dr:5.3f})  "
                f"lift {r['game_lift_n']:9.0f} / {r['sim_lift_n']:9.0f} N ({lr:5.3f})"
            )
    print("saved", save("zoo", {"crafts": out}))


# ---------------------------------------------------------------------------- climate
KSC_LON_DEG = -74.55767  # launchpad


def _hour_angle_deg(sc, kerbin, lat: float, lon: float) -> tuple[float, float]:
    """(sun hour angle at the site in deg, cos of the sun's zenith angle).

    0 = local noon; the angle grows with time (negative in the morning, positive in the
    afternoon), wrapping at +-180 (midnight).
    """
    ref = kerbin.reference_frame
    site = v_unit(kerbin.surface_position(lat, lon, ref))
    sun = v_unit(sc.bodies["Sun"].position(ref))
    # kRPC body frames: y is the rotation axis; project both onto the equatorial plane
    s2, p2 = (sun[0], sun[2]), (site[0], site[2])
    ha = -math.degrees(math.atan2(p2[0] * s2[1] - p2[1] * s2[0], p2[0] * s2[0] + p2[1] * s2[1]))
    return ha, v_dot(site, sun)


def cmd_climate(args: argparse.Namespace) -> None:
    """Kerbin's air temperature over one solar day at the pad (and a few latitudes), plus the
    pressure curve, straight from the game: T depends on altitude, latitude and sun angle."""
    conn = connect()
    sc = conn.space_center
    kerbin = sc.bodies["Kerbin"]
    ref = kerbin.reference_frame
    lat0 = -0.0972
    alts = [float(h) for h in range(0, 20_000, 250)] + [
        float(h) for h in range(20_000, 70_001, 1000)
    ]
    p_scale = 1000.0 if 50.0 < kerbin.pressure_at(0.0) < 200.0 else 1.0
    pressure = [
        {"alt_m": float(h), "p_pa": kerbin.pressure_at(float(h)) * p_scale}
        for h in range(0, 70_001, 50)
    ]
    day = kerbin.rotational_period * 1.0  # sidereal; the solar day is ~0.2% longer
    t_start = sc.ut
    samples = []
    for k in range(args.steps + 1):
        if k:
            sc.warp_to(t_start + k * day / args.steps)
        ha, cosz = _hour_angle_deg(sc, kerbin, lat0, KSC_LON_DEG)
        row = {"ut": sc.ut, "hour_angle_deg": ha, "cos_zenith": cosz, "lat": {}}
        for lat in [lat0, *args.lats]:
            grid = alts if lat == lat0 else alts[::8]
            temps = []
            for h in grid:
                pos = kerbin.position_at_altitude(lat, KSC_LON_DEG, h, ref)
                temps.append(kerbin.temperature_at(pos, ref))
            row["lat"][f"{lat:g}"] = {"alt_m": grid, "t_k": temps}
        if k % 4 == 0:  # density = p M / (R T) check
            pos = kerbin.position_at_altitude(lat0, KSC_LON_DEG, 0.0, ref)
            row["rho_check"] = {
                "rho_game": kerbin.atmospheric_density_at_position(pos, ref),
                "p_pa": kerbin.pressure_at(0.0) * p_scale,
                "t_k": kerbin.temperature_at(pos, ref),
            }
        samples.append(row)
        t_pad = row["lat"][f"{lat0:g}"]["t_k"]
        print(
            f"step {k:2d}  hour angle {ha:7.1f}  T(0) {t_pad[0]:6.2f} K  T(10 km) {t_pad[40]:6.2f} K"
        )
    payload = {"lon_deg": KSC_LON_DEG, "pressure": pressure, "samples": samples, "day_s": day}
    print("saved", save("climate", payload))


# ------------------------------------------------------------------------------ flights
G0 = 9.80665


def run_flight(sc, craft: str, rocket: dict, plan: dict, mission: dict, period: float) -> dict:
    """Launch `craft`, fly `plan` with the simulator's ascent logic and classify what happens.

    Verdicts mirror kerbin_sim's codes: ORBIT, ERR_LOW_TWR, ERR_AERO_FLIP (AoA > 45 deg at
    q > 2 kPa), ERR_ROLL_SPIN (> 40 deg/s), ERR_NO_CONTROL (autopilot error > 10 deg for 5 s while
    powered), ERR_CRASH (impact or parts lost outside staging), ERR_DV_SHORT (out of propellant on
    a suborbital path). Peak G is logged, never judged (KSP has no G-limit). First failure wins.
    """
    vessel = active_vessel(sc, launch=True, craft=craft)
    for obj, name in (
        (vessel, "angular_velocity"),
        (vessel, "orbital_reference_frame"),
        (vessel.orbit, "time_to_apoapsis"),
        (vessel.auto_pilot, "error"),
    ):
        require(obj, name)
    body = vessel.orbit.body
    ref = body.reference_frame
    flight = vessel.flight(ref)
    g_flight = vessel.flight(vessel.surface_reference_frame)
    ap = vessel.auto_pilot
    ap.reference_frame = vessel.surface_reference_frame
    ap.engaged = True
    azimuth = float(plan["launch_azimuth_deg"])
    turn_start = float(plan["gravity_turn_start_m"])
    kick = float(plan["initial_pitch_deg"])
    max_q_throttle = float(plan.get("max_q_throttle_pct", 100.0)) / 100.0
    target_alt = float(mission["milestones"][0]["alt_km"]) * 1000.0
    model = Vehicle.from_rocket_json(rocket)
    ap.target_pitch_and_heading(90.0, azimuth)
    vessel.control.throttle = 1.0
    time.sleep(1.0)
    vessel.control.activate_next_stage()

    sin_kick = math.cos(math.radians(kick))
    phase, verdict, detail = "VERTICAL", None, ""
    log: list[dict] = []
    circ_log: list[dict] = []
    events: list[tuple[float, str]] = []
    staged, presses, seen_thrust = 0, 1, False
    t0 = sc.ut
    last_press, launch_alt = t0, flight.mean_altitude
    lifted, meco = False, False
    expected_parts = len(vessel.parts.all)
    ctrl_bad_since = spin_since = dry_since = flip_since = None
    err_at_bad = 0.0
    max_g_seen = 0.0

    def fail(code: str, why: str) -> None:
        nonlocal verdict, detail
        if verdict is None:
            verdict, detail = code, why
            events.append((sc.ut - t0, f"{code}: {why}"))

    try:
        while verdict is None:
            now = sc.ut
            elapsed = now - t0
            alt = flight.mean_altitude
            vel = flight.velocity  # airspeed vector in Kerbin's rotating frame
            speed = v_norm(vel)
            up = v_unit(vessel.position(ref))
            sin_v = v_dot(vel, up) / speed if speed > 1.0 else 1.0
            lifted = lifted or alt > launch_alt + 30.0
            if phase == "VERTICAL" and alt >= turn_start:
                phase = "KICK"
                events.append((elapsed, "GRAVITY_TURN"))
            if phase == "KICK" and speed > 5.0 and sin_v <= sin_kick:
                phase = "PROGRADE"
            if phase == "VERTICAL":
                pitch = 90.0
            elif phase == "KICK":
                pitch = 90.0 - kick
            else:
                pitch = math.degrees(math.asin(max(-1.0, min(1.0, sin_v))))
            ap.target_pitch_and_heading(pitch, azimuth)

            q = flight.dynamic_pressure
            apo = vessel.orbit.apoapsis_altitude
            if apo >= target_alt:
                if not meco:
                    events.append((elapsed, f"MECO Ap={apo / 1000:.1f} km"))
                meco, throttle = True, 0.0
            elif meco and alt < 70_000.0 and apo < target_alt - 500.0:
                meco, throttle = False, 0.5  # drag ate the apoapsis: re-light
            else:
                throttle = 0.0 if meco else (max_q_throttle if q >= 10_000.0 else 1.0)
            vessel.control.throttle = throttle

            # Staging: burnout counts only after this stage produced thrust. A burned-out engine can
            # keep reporting available thrust (KSPZOO_NERV's Skipper did, and the rocket fell back
            # unstaged): with the throttle open, a second without real thrust is burnout too.
            avail, actual = vessel.available_thrust, vessel.thrust
            dry_since = (dry_since or now) if throttle > 0.0 and actual < 1.0 else None
            burned = avail <= 0.0 or (dry_since is not None and now - dry_since > 1.0)
            thrust_now = 0.0 if burned else max(avail, actual)
            if thrust_now > 0.0:
                if presses >= 2 and staged == 0:
                    staged = 1
                    model.attached = list(model.stages[:1])
                    model.active_idx = 0
                    events.append((elapsed, "UPPER STAGE LIT"))
                seen_thrust = True
            elif presses < 4 and (seen_thrust or (presses >= 2 and now - last_press > 1.5)):
                before = len(vessel.parts.all)
                ctrl_before = _controlling_name(vessel)
                vessel.control.activate_next_stage()
                time.sleep(0.3)
                expected_parts -= before - len(vessel.parts.all)
                presses, seen_thrust, last_press = presses + 1, False, now
                events.append((elapsed, f"STAGE press {presses}"))
                # After a split KSP can move the vessel's reference transform off the command part:
                # `direction` then jumps ~85 deg with no rotation (KSPZOO_KICKBACK: turn rate 6
                # deg/s), and the autopilot turns the real ship to null that phantom error and
                # tumbles it. Put control back on the command part, as a pilot would.
                fixed = _control_from_command_part(vessel)
                if fixed or ctrl_before != _controlling_name(vessel):
                    events.append((elapsed, f"control {ctrl_before} -> {_controlling_name(vessel)}"))

            # --- failure detectors
            # Angle between the nose and the airspeed vector, both in Kerbin's rotating frame
            # (Flight.angle_of_attack reads ~0 in this frame even during the pitch kick).
            axis = v_unit(vessel.direction(ref))
            aoa = (
                math.degrees(math.acos(max(-1.0, min(1.0, v_dot(axis, vel) / speed))))
                if speed > 1.0
                else 0.0
            )
            g_now = g_flight.g_force
            if lifted:
                max_g_seen = max(max_g_seen, g_now)
            omega = vessel.angular_velocity(ref)
            roll_rate = math.degrees(v_dot(omega, axis))
            # Pitch/yaw rate: a real tumble needs one; a jump in `direction` without it is the
            # reference transform moving (staging), not the ship turning.
            turn_rate = math.degrees(v_norm(v_sub(omega, v_scale(axis, v_dot(omega, axis)))))
            n_now = len(vessel.parts.all)
            flip_since = (flip_since or now) if lifted and q > 2_000.0 and abs(aoa) > 45.0 else None
            if not lifted and elapsed > 20.0:
                fail("ERR_LOW_TWR", "never left the pad")
            elif lifted and q > 2_000.0 and abs(aoa) > 45.0 and now - (flip_since or now) >= 1.0:
                # A tumble lasts; kRPC can report a one-sample 90 deg jump in the vessel's direction
                # at the instant of staging (KSPZOO_KICKBACK, the first KSPZOO_MICROSAT flight).
                fail("ERR_AERO_FLIP", f"AoA {aoa:.0f} deg at Q={q / 1000:.1f} kPa for 1 s")
            elif n_now < expected_parts:
                lost = expected_parts - n_now
                fail("ERR_CRASH", f"lost {lost} part(s) outside staging (breakup or overheat)")
            elif lifted and alt < launch_alt + 30.0:
                fail("ERR_CRASH", "hit the ground")
            spin_since = (spin_since or now) if abs(roll_rate) > 40.0 else None
            if spin_since is not None and now - spin_since > 1.0:
                fail("ERR_ROLL_SPIN", f"roll rate {roll_rate:.0f} deg/s")
            # No control: the error stays above 10 deg for 5 s without closing. A heavy rocket
            # steered by fins and a wheel turns slowly but surely (KSPZOO_KICKBACK: ~2 deg/s), which
            # is a slow kick, not a lost one.
            err = ap.error
            bad = thrust_now > 0.0 and phase != "VERTICAL" and err > 10.0 and alt < 70_000.0
            if bad and ctrl_bad_since is None:
                ctrl_bad_since, err_at_bad = now, err
            elif not bad:
                ctrl_bad_since = None
            if ctrl_bad_since is not None and now - ctrl_bad_since > 5.0:
                if err_at_bad - err < 2.0:
                    fail("ERR_NO_CONTROL", f"autopilot error {err:.0f} deg for 5 s, not closing")
                else:
                    ctrl_bad_since, err_at_bad = now, err  # closing: watch the next 5 s
            if presses >= 4 and thrust_now <= 0.0 and vessel.orbit.periapsis_altitude < 70_000.0:
                fail("ERR_DV_SHORT", f"out of propellant, Ap={apo / 1000:.1f} km")

            mach = flight.mach
            rho = flight.atmosphere_density
            sim = sim_drag_newton(model, rho, speed, mach, aoa) if rho > 0 else 0.0
            ksp_drag = v_norm(flight.drag)
            log.append(
                {
                    "t": elapsed,
                    "alt_m": alt,
                    "speed_ms": speed,
                    "mach": mach,
                    "q_pa": q,
                    "rho": rho,
                    "aoa_deg": aoa,
                    "ap_error_deg": ap.error,
                    "roll_dps": roll_rate,
                    "turn_dps": turn_rate,
                    "n_parts": n_now,
                    "g_force": g_now,
                    "throttle": throttle,
                    "thrust_n": vessel.thrust,
                    "mass_kg": vessel.mass,
                    "apoapsis_m": apo,
                    "phase": phase,
                    "staged": staged,
                    "ksp_drag_n": ksp_drag,
                    "sim_drag_n": sim,
                    "drag_ratio": ksp_drag / sim if sim > 0 else None,
                }
            )
            if meco and alt > 70_000.0:
                break  # coasting above the atmosphere: circularize
            if elapsed > 900.0:
                fail("ERR_CRASH", "timed out in the atmosphere")
            time.sleep(period)
        if verdict is None:
            verdict, detail = circularize(sc, vessel, body, target_alt, events, t0, circ_log)
    except Exception as exc:  # noqa: BLE001 - a destroyed vessel invalidates every kRPC handle
        if verdict is None:
            verdict, detail = "ERR_CRASH", f"vessel destroyed ({type(exc).__name__})"
    try:
        vessel.control.throttle = 0.0
        orbit = vessel.orbit
        final = {
            "pe_km": orbit.periapsis_altitude / 1000,
            "ap_km": orbit.apoapsis_altitude / 1000,
            "inc_deg": math.degrees(orbit.inclination),
        }
    except Exception:  # noqa: BLE001 - vessel gone
        final = None
    maxq = max(log, key=lambda r: r["q_pa"]) if log else {"q_pa": 0.0, "alt_m": 0.0}
    return {
        "craft": craft,
        "verdict": verdict,
        "detail": detail,
        "events": events,
        "final_orbit": final,
        "max_g": max_g_seen,
        "max_q_pa": maxq["q_pa"],
        "max_q_alt_m": maxq["alt_m"],
        "drag_ratio": ratio_summary([r for r in log if r["q_pa"] > 1000.0], "drag_ratio"),
        "log": log,
        "circ_log": circ_log,
    }


def _controlling_name(vessel) -> str:
    try:
        return vessel.parts.controlling.name
    except Exception:  # noqa: BLE001 - no controlling part
        return "?"


def _control_from_command_part(vessel) -> bool:
    """Make the top-most command part (pod / probe core) the control point; True if it moved."""
    try:
        cmds = [m.part for m in vessel.parts.modules_with_name("ModuleCommand")]
        if not cmds:
            return False
        top = max(cmds, key=lambda p: p.position(vessel.reference_frame)[1])
        if vessel.parts.controlling == top:
            return False
        vessel.parts.controlling = top
        return True
    except Exception:  # noqa: BLE001 - best effort: keep flying
        return False


def circularize(
    sc, vessel, body, target_alt: float, events: list, t0: float, circ_log: list | None = None
) -> tuple[str, str]:
    """Warp to apoapsis and burn prograde until the periapsis reaches the target.

    `circ_log` (if given) gets a 1-s record of the burn: altitude, orbital speed, Ap/Pe, thrust,
    mass, the angle of the nose above the horizon and the autopilot error, so the simulator's
    circularization can be compared with the game's (KSPZOO_HEAVY, docs/09).
    """
    orbit = vessel.orbit
    mu = body.gravitational_parameter
    r_ap = orbit.apoapsis
    v_ap = math.sqrt(mu * (2.0 / r_ap - 1.0 / orbit.semi_major_axis))
    dv = math.sqrt(mu / r_ap) - v_ap
    thrust = max(vessel.available_thrust, 1.0)
    isp = max(vessel.vacuum_specific_impulse, 1.0)
    burn = vessel.mass * isp * G0 / thrust * (1.0 - math.exp(-dv / (isp * G0)))
    ap = vessel.auto_pilot
    ap.reference_frame = vessel.orbital_reference_frame
    ap.target_direction = (0.0, 1.0, 0.0)  # orbital prograde
    start = sc.ut + orbit.time_to_apoapsis - burn / 2.0
    events.append((sc.ut - t0, f"CIRCULARIZE dV={dv:.0f} m/s burn {burn:.0f} s"))
    sc.warp_to(start - 10.0)
    while sc.ut < start:
        time.sleep(0.05)
    no_thrust_since = None
    next_rec = sc.ut
    surf = vessel.surface_reference_frame
    while True:
        pe, apo = orbit.periapsis_altitude, orbit.apoapsis_altitude
        if circ_log is not None and sc.ut >= next_rec:
            next_rec = sc.ut + 1.0
            d = vessel.direction(surf)  # (up, north, east)
            circ_log.append(
                {
                    "t": sc.ut - t0,
                    "alt_m": vessel.flight().mean_altitude,
                    "orb_speed_ms": orbit.speed,
                    "ap_m": apo,
                    "pe_m": pe,
                    "thrust_n": vessel.thrust,
                    "throttle": vessel.control.throttle,
                    "mass_kg": vessel.mass,
                    "nose_above_horizon_deg": math.degrees(math.asin(max(-1.0, min(1.0, d[0])))),
                    "ap_error_deg": ap.error,
                }
            )
        if pe >= min(target_alt, apo) - 300.0:
            break
        if vessel.available_thrust <= 0.0:
            vessel.control.activate_next_stage()
            time.sleep(0.5)
            if vessel.available_thrust <= 0.0:
                break
        # Throttle open but no thrust: the craft cannot control its engines (KSPZOO_PROBE's probe
        # core ran out of electric charge at apoapsis). Give up instead of looping forever.
        no_thrust_since = (no_thrust_since or sc.ut) if vessel.thrust < 1.0 else None
        if no_thrust_since is not None and sc.ut - no_thrust_since > 5.0:
            ec = vessel.resources.amount("ElectricCharge")
            events.append((sc.ut - t0, f"no thrust with the throttle open (ElectricCharge {ec:.0f})"))
            break
        gap = min(target_alt, apo) - pe
        vessel.control.throttle = 1.0 if gap > 5_000.0 else max(0.05, gap / 5_000.0)
        time.sleep(0.05)
    vessel.control.throttle = 0.0
    pe, apo = orbit.periapsis_altitude, orbit.apoapsis_altitude
    events.append((sc.ut - t0, f"ORBIT {pe / 1000:.1f} x {apo / 1000:.1f} km"))
    if pe < 70_000.0:
        return "ERR_DV_SHORT", f"ran dry circularizing: Pe={pe / 1000:.1f} km"
    return "ORBIT", f"{pe / 1000:.1f} x {apo / 1000:.1f} km"


def _fleet() -> dict:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from test_fleet import FLEET, ZOO, ZOO_EXPANDED

    return {**FLEET, **ZOO, **ZOO_EXPANDED}


def cmd_fly(args: argparse.Namespace) -> None:
    conn = connect()
    _desc, rocket, plan, mission, expected = _fleet()[args.craft]
    result = run_flight(conn.space_center, args.craft, rocket, plan, mission, args.period)
    print(f"{args.craft}: {result['verdict']} ({result['detail']}); expected {expected or 'ORBIT'}")
    print("saved", save("flight", result))


def cmd_fleet(args: argparse.Namespace) -> None:
    conn = connect()
    fleet = _fleet()
    names = args.only or [n for n in fleet if n.startswith("KSPSIM_")]
    preds_path = REPO / "artifacts" / "ksp_craft" / "predictions.json"
    preds = json.loads(preds_path.read_text(encoding="utf-8")) if preds_path.exists() else {}
    results = []
    path = save("fleet", {"results": results})  # rewritten after every flight
    for name in names:
        desc, rocket, plan, mission, expected = fleet[name]
        print(f"\n=== {name}: {desc}")
        result = run_flight(conn.space_center, name, rocket, plan, mission, args.period)
        sim = preds.get(name, {}).get("sim_verdict", expected or "ORBIT")
        result["sim_verdict"] = sim
        result["match"] = result["verdict"] == sim
        results.append(result)
        path.write_text(json.dumps({"results": results}, indent=1), encoding="utf-8")
        print(
            f"    game: {result['verdict']} ({result['detail']})  sim: {sim}  "
            f"{'MATCH' if result['match'] else 'MISMATCH'}  maxG={result['max_g']:.2f}"
        )
    print(f"\n{'craft':16s} {'game':16s} {'sim':16s} {'max G':>6} {'max Q kPa':>9}  drag ratio")
    for r in results:
        dr = r["drag_ratio"].get("median") if r["drag_ratio"] else None
        print(
            f"{r['craft']:16s} {r['verdict']:16s} {r['sim_verdict']:16s} {r['max_g']:6.2f} "
            f"{r['max_q_pa'] / 1000:9.1f}  {dr if dr is None else round(dr, 3)}"
        )
    print(f"\n{sum(r['match'] for r in results)}/{len(results)} verdicts match the simulator")
    print("saved", path)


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
    lf = sub.add_parser("lift", help="signed lift/drag sweep of fleet crafts on the pad")
    lf.add_argument(
        "--crafts",
        nargs="+",
        default=[
            "KSPSIM_NOFINS",
            "KSPSIM_REF",
            "KSPSIM_FINS2",
            "KSPSIM_SRB",
            "KSPSIM_RELIANT",
            "KSPSIM_LOWTWR",
        ],
    )
    lf.add_argument("--altitudes", type=float, nargs="+", default=[5_000, 20_000])
    lf.add_argument(
        "--machs",
        type=float,
        nargs="+",
        default=[0.3, 0.5, 0.7, 0.85, 0.95, 1.05, 1.2, 1.5, 2.0, 3.0, 5.0],
    )
    lf.add_argument(
        "--aoas",
        type=float,
        nargs="+",
        default=[0.0, 1.0, 2.0, 4.0, 6.0, 8.0, 10.0, 15.0, 20.0, 30.0, 45.0, 60.0, 90.0],
    )
    lf.set_defaults(func=cmd_lift)
    cl = sub.add_parser("climate", help="temperature over one day + pressure curve")
    cl.add_argument("--steps", type=int, default=48, help="samples over one Kerbin day")
    cl.add_argument("--lats", type=float, nargs="*", default=[3.0, 6.0, -6.0])
    cl.set_defaults(func=cmd_climate)
    c = sub.add_parser("fly", help="launch one fleet craft and fly its plan")
    c.add_argument("--craft", default="KSPSIM_REF")
    c.add_argument("--period", type=float, default=0.1, help="real seconds between samples")
    c.set_defaults(func=cmd_fly)
    z = sub.add_parser("zoo", help="part-zoo crafts on the pad: mass, staging, aero vs the sim")
    z.add_argument("--only", nargs="+", help="subset of KSPZOO_* craft names")
    z.add_argument("--altitudes", type=float, nargs="+", default=[2_000, 15_000])
    z.add_argument("--machs", type=float, nargs="+", default=[0.5, 1.2, 3.0])
    z.add_argument("--aoas", type=float, nargs="+", default=[0.0, 5.0, 10.0])
    z.set_defaults(func=cmd_zoo)

    d = sub.add_parser("fleet", help="fly every test craft and compare with the simulator")
    d.add_argument("--only", nargs="+", help="subset of craft names (KSPZOO_* too)")
    d.add_argument("--period", type=float, default=0.1, help="real seconds between samples")
    d.set_defaults(func=cmd_fleet)
    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
