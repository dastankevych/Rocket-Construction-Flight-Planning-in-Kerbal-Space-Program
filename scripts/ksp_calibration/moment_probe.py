"""Static aerodynamic moment about the CoM, part by part, at the start of each fleet craft's unpowered
coast (vehicle state from kerbin_sim at MECO / burnout), and the AoA its wheels (pod/probe + reaction
wheels) can hold against an unstable moment. A probe for the moment-balance model (docs/reports/
SIMULATOR_238_PROGRESS.md): run from the repo root, `--rows` prints every element."""

import math
import sys

sys.path.insert(0, "src")
sys.path.insert(0, "scripts/ksp_calibration")
from test_fleet import FLEET, ZOO, ZOO_EXPANDED

import simulator.kerbin_sim as K
from simulator.aero import (
    DRAG_FORCE_SCALE,
    area_drag,
    face_sum_table,
    lift_coefficients,
    lift_mach_factors,
)
from simulator.constants import SIM_PARAMS
from simulator.parts import (
    KSP_PART_LENGTH_M,
    KSP_PARTS_CATALOG,
    PAYLOAD_CATALOG,
    payload_build,
)
from simulator.vehicle import _FIN_DEFLECTION_REF, mounted_cube, ring_share

FIN_ABOVE_BOTTOM_M = 0.3


def elements(veh):
    """[(z, mass), ...] and aero elements [(z, tip_faces, tail_faces, side_faces, body_area, fins)]."""
    cubes = veh._stack_cubes()
    sizes = veh._stack_node_sizes()
    parts = []  # top-down: (token, mass, length, cube, stage, body_area)
    k = 0
    for st in veh.attached:
        cap = st.liquid_capacity_t
        frac = st.liquid_fuel_t / cap if cap > 0 else 0.0
        for token, m_wet in st.axial:
            if token in PAYLOAD_CATALOG:
                length = (
                    KSP_PART_LENGTH_M.get(payload_build(PAYLOAD_CATALOG[token].m_wet).core) or 0.5
                )
                m, bl = m_wet, 0.0
            else:
                spec = KSP_PARTS_CATALOG[token]
                length = KSP_PART_LENGTH_M.get(token) or 0.5
                m = m_wet
                if spec.category == "fuel_tank" and m_wet > spec.m_dry:
                    m = spec.m_dry + (m_wet - spec.m_dry) * frac
                elif spec.category == "srb":
                    m = spec.m_dry + sum(sr.fuel_t for sr in st.srbs if sr.group.spec is spec)
                bl = (
                    SIM_PARAMS["BODY_LIFT_AREA_PER_SIDE"]
                    * spec.body_lift_mult
                    * sum(a for a, _ in cubes[k].sides)
                    / 4
                )
            parts.append([token, m, length, cubes[k], st, bl])
            k += 1
    # heights: bottom of the stack is z = 0
    z = 0.0
    for p in reversed(parts):
        p.append(z)  # bottom z
        z += p[2]
    masses, aero = [], []
    for i, (token, m, length, cube, st, bl, zb) in enumerate(parts):
        zc = zb + 0.5 * length
        masses.append((zc, m))
        aero.append((zc, [], [], [(a / 4.0, d) for a, d in cube.sides], bl, 0.0))
        if i == 0:
            aero.append((zb + length, [cube.top], [], [], 0.0, 0.0))
        if i == len(parts) - 1:
            aero.append((zb, [], [cube.bottom], [], 0.0, 0.0))
        if i > 0:
            up = parts[i - 1][3]
            su, sl = sizes[i - 1], sizes[i]
            if su[1] != sl[0] and cube.top[0] - up.bottom[0] > SIM_PARAMS["RING_MIN_AREA_M2"]:
                aero.append(
                    (
                        zb + length,
                        [(ring_share(token) * (cube.top[0] - up.bottom[0]), cube.top[1])],
                        [],
                        [],
                        0.0,
                        0.0,
                    )
                )
            if up.bottom[0] - cube.top[0] > SIM_PARAMS["RING_MIN_AREA_M2"]:
                aero.append(
                    (zb + length, [], [(up.bottom[0] - cube.top[0], up.bottom[1])], [], 0.0, 0.0)
                )
    # radial parts: on the stage's first tank (host): fins at its bottom, the rest half way up
    for st in veh.attached:
        own = [p for p in parts if p[4] is st]
        host = next(
            (
                p
                for p in own
                if KSP_PARTS_CATALOG.get(p[0])
                and KSP_PARTS_CATALOG[p[0]].category in ("fuel_tank", "srb")
            ),
            own[0] if own else None,
        )
        if host is None:
            continue
        for token, count in st.radial:
            spec = KSP_PARTS_CATALOG[token]
            if spec.category == "aero_fin":
                aero.append(
                    (
                        host[6] + FIN_ABOVE_BOTTOM_M,
                        [],
                        [],
                        [],
                        0.0,
                        count * spec.fin_lift_coeff / _FIN_DEFLECTION_REF,
                    )
                )
                masses.append((host[6] + FIN_ABOVE_BOTTOM_M, count * spec.m_wet))
                continue
            zc = host[6] + 0.5 * host[2]
            if spec.category == "srb":
                m = count * spec.m_dry + sum(sr.fuel_t for sr in st.srbs if sr.group.spec is spec)
            else:
                m = count * spec.m_wet
            masses.append((zc, m))
            cube = mounted_cube(spec)
            bl = (
                SIM_PARAMS["BODY_LIFT_AREA_PER_RADIAL_SIDE"]
                * spec.body_lift_mult
                * count
                * sum(a for a, _ in cube.sides)
                / 4
            )
            aero.append(
                (
                    zc,
                    [(count * cube.top[0], cube.top[1])],
                    [(count * cube.bottom[0], cube.bottom[1])],
                    [(count * a / 4.0, d) for a, d in cube.sides],
                    bl,
                    0.0,
                )
            )
    return masses, aero


def normal_force(el, aoa, mach):
    """Force normal to the axis (toward the side the airflow comes from = restoring if behind CoM)
    per Pa of q, kN/Pa, of one element at `aoa`."""
    _z, tip, tail, side, bl, fins = el
    a = math.radians(aoa)
    d = (
        area_drag(
            mach,
            math.cos(a),
            math.sin(a),
            face_sum_table(tip),
            face_sum_table(tail),
            face_sum_table(side),
        )
        * DRAG_FORCE_SCALE
    )
    body_k, fin_k, prof_k = lift_coefficients(aoa, bl, fins)
    blm, flm, fdm = lift_mach_factors(mach)
    drag = d + fin_k * flm * math.sin(a) + prof_k * fdm
    lift = body_k * blm + fin_k * flm * abs(math.cos(a))
    # drag along -v, lift perpendicular to v toward the nose side; resolve normal to the axis
    # (positive = pushes this point away from the velocity side, i.e. the tail-ward restoring side)
    return drag * math.sin(a) + lift * math.cos(a)


def moment_slope(veh, mach, aoa=2.0):
    masses, aero = elements(veh)
    m = sum(mm for _, mm in masses)
    zcm = sum(z * mm for z, mm in masses) / m
    # restoring moment (positive = stable): normal force at points behind the CoM turns the nose back
    tot = 0.0
    rows = []
    for el in aero:
        n = normal_force(el, aoa, mach)
        mom = n * (zcm - el[0])  # behind CoM (z < zcm) -> positive (restoring)
        tot += mom
        rows.append((el[0], n, mom))
    return zcm, tot, rows


def coast_state(rocket, plan, mission):
    """Vehicle copy, q and Mach at the first unpowered step in air after liftoff."""
    snap = {}
    orig = K._Flight._step

    def spy(self, cmd, throttle, **kw):
        out = orig(self, cmd, throttle, **kw)
        if "veh" not in snap and self.t > 5 and out[0] <= 0.0 and self.alt < 70_000:
            vs = K.surface_velocity(self.r, self.v)
            rho, sound = self.air.density_and_sound(self.alt)
            sp = K.v_norm(vs)
            import copy

            snap.update(
                veh=copy.deepcopy(self.veh),
                q=0.5 * rho * sp * sp,
                mach=sp / sound,
                t=self.t,
                alt=self.alt,
            )
        return out

    K._Flight._step = spy
    try:
        K.simulate_mission(mission, rocket, plan, record_telemetry=False)
    finally:
        K._Flight._step = orig
    return snap


fleet = {**FLEET, **ZOO, **ZOO_EXPANDED}
names = [a for a in sys.argv[1:] if not a.startswith("--")] or list(fleet)
for n in names:
    d, r, p, m, e = fleet[n]
    s = coast_state(r, p, m)
    if not s:
        print(f"{n:18s} no unpowered flight in air")
        continue
    veh = s["veh"]
    zcm, slope, rows = moment_slope(veh, s["mach"])
    torque = veh._wheel_torque_knm + veh._passive_torque_knm
    q = s["q"]
    # AoA the wheels can hold against an unstable slope (linear): torque / (q * |moment per Pa at 2 deg| / 2 deg)
    hold = (torque / (q * -slope) * 2.0) if slope < 0 else float("inf")
    print(
        f"{n:18s} t {s['t']:5.1f} q {q / 1000:5.1f} kPa M {s['mach']:4.2f}  zcm {zcm:5.2f}  restoring @2deg {slope * 1000:+8.3f} kN.m/kPa  torque {torque:5.2f} kN.m  hold {hold:6.2f} deg"
    )
    if "--rows" in sys.argv:
        for z, nf, mom in rows:
            print(f"      z {z:5.2f} normal {nf * 1000:7.4f} kN/kPa  moment {mom * 1000:+8.4f}")
