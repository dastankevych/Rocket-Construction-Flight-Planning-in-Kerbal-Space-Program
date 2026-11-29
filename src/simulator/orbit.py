"""Kerbin-centred inertial (KCI) orbital mechanics: vectors, elements, Kepler propagation.

Frame: origin at Kerbin's centre, +Z along the rotation axis (north pole), X/Y in the
equatorial plane, non-rotating. Kerbin is a point mass (as in KSP: no J2, no n-body).
Vectors are plain 3-tuples, which is faster than numpy for single-vehicle loops.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from simulator.constants import KERBIN_CONSTANTS, KSC_LAUNCH_SITE

Vec3 = tuple[float, float, float]

MU = KERBIN_CONSTANTS["MU_M3_S2"]
R_KERBIN = KERBIN_CONSTANTS["R_KERBIN_M"]
# Sidereal angular rate derived from the equatorial surface speed (174.94 m/s -> 21 549 s day).
OMEGA_KERBIN = KERBIN_CONSTANTS["ROTATION_SPEED_MS"] / R_KERBIN


# ----------------------------------------------------------------------------- vector helpers
def v_add(a: Vec3, b: Vec3) -> Vec3:
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def v_sub(a: Vec3, b: Vec3) -> Vec3:
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def v_scale(a: Vec3, k: float) -> Vec3:
    return (a[0] * k, a[1] * k, a[2] * k)


def v_dot(a: Vec3, b: Vec3) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def v_cross(a: Vec3, b: Vec3) -> Vec3:
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def v_norm(a: Vec3) -> float:
    return math.sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2])


def v_unit(a: Vec3) -> Vec3:
    n = v_norm(a)
    if n == 0.0:
        return (0.0, 0.0, 0.0)
    return (a[0] / n, a[1] / n, a[2] / n)


def angle_between_deg(a: Vec3, b: Vec3) -> float:
    na, nb = v_norm(a), v_norm(b)
    if na == 0.0 or nb == 0.0:
        return 0.0
    c = max(-1.0, min(1.0, v_dot(a, b) / (na * nb)))
    return math.degrees(math.acos(c))


def rotate_towards(current: Vec3, target: Vec3, max_angle_rad: float) -> Vec3:
    """Rotate unit vector `current` towards unit vector `target` by at most `max_angle_rad`."""
    c = max(-1.0, min(1.0, v_dot(current, target)))
    angle = math.acos(c)
    if angle <= max_angle_rad or angle < 1e-9:
        return target
    # Orthonormal direction in the (current, target) plane, perpendicular to current.
    perp = v_unit(v_sub(target, v_scale(current, c)))
    if perp == (0.0, 0.0, 0.0):  # anti-parallel: pick any perpendicular axis
        perp = v_unit(v_cross(current, (0.0, 0.0, 1.0)))
        if perp == (0.0, 0.0, 0.0):
            perp = (1.0, 0.0, 0.0)
    return v_add(v_scale(current, math.cos(max_angle_rad)), v_scale(perp, math.sin(max_angle_rad)))


def transport(vec: Vec3, old_dir: Vec3, new_dir: Vec3) -> Vec3:
    """Rotate `vec` by the smallest rotation taking unit `old_dir` to unit `new_dir` (Rodrigues):
    a body-fixed vector following an attitude change that has no roll of its own."""
    axis = v_cross(old_dir, new_dir)
    s = v_norm(axis)
    c = max(-1.0, min(1.0, v_dot(old_dir, new_dir)))
    if s < 1e-12:
        return vec
    k = v_scale(axis, 1.0 / s)
    return v_add(
        v_add(v_scale(vec, c), v_scale(v_cross(k, vec), s)),
        v_scale(k, v_dot(k, vec) * (1.0 - c)),
    )


# ------------------------------------------------------------------------------ local frames
def surface_velocity(r: Vec3, v: Vec3) -> Vec3:
    """Velocity relative to the rotating surface/atmosphere: v - omega x r."""
    return (v[0] + OMEGA_KERBIN * r[1], v[1] - OMEGA_KERBIN * r[0], v[2])


def local_frame(r: Vec3) -> tuple[Vec3, Vec3, Vec3]:
    """(up, east, north) unit vectors at position r."""
    up = v_unit(r)
    east = v_cross((0.0, 0.0, 1.0), up)
    if v_norm(east) < 1e-12:  # over a pole: east is undefined, pick +Y
        east = (0.0, 1.0, 0.0)
    east = v_unit(east)
    north = v_cross(up, east)
    return up, east, north


def direction_from_pitch_heading(r: Vec3, pitch_deg: float, heading_deg: float) -> Vec3:
    """Unit vector with `pitch_deg` above the local horizon, `heading_deg` clockwise from north."""
    up, east, north = local_frame(r)
    p, h = math.radians(pitch_deg), math.radians(heading_deg)
    cp = math.cos(p)
    return v_unit(
        v_add(
            v_add(v_scale(north, cp * math.cos(h)), v_scale(east, cp * math.sin(h))),
            v_scale(up, math.sin(p)),
        )
    )


def pitch_heading_of(r: Vec3, d: Vec3) -> tuple[float, float]:
    """(pitch above horizon, heading clockwise from north) of direction d at position r, deg."""
    up, east, north = local_frame(r)
    du = v_unit(d)
    pitch = math.degrees(math.asin(max(-1.0, min(1.0, v_dot(du, up)))))
    heading = math.degrees(math.atan2(v_dot(du, east), v_dot(du, north))) % 360.0
    return pitch, heading


def launch_site_state(
    lat_deg: float = KSC_LAUNCH_SITE["LATITUDE_DEG"],
    alt_m: float = KSC_LAUNCH_SITE["ALTITUDE_M"],
) -> tuple[Vec3, Vec3]:
    """Inertial (r, v) of a vehicle resting on the pad at t=0 (longitude 0)."""
    rr = R_KERBIN + alt_m
    lat = math.radians(lat_deg)
    r = (rr * math.cos(lat), 0.0, rr * math.sin(lat))
    v = (-OMEGA_KERBIN * r[1], OMEGA_KERBIN * r[0], 0.0)
    return r, v


# -------------------------------------------------------------------------- orbital elements
@dataclass(frozen=True)
class OrbitalElements:
    """Osculating Keplerian elements around Kerbin (altitudes above sea level, metres)."""

    sma_m: float  # Semi-major axis (negative for hyperbolic, inf for parabolic)
    ecc: float  # Eccentricity
    inc_deg: float  # Inclination to Kerbin's equator
    ap_alt_m: float  # Apoapsis altitude (inf if unbound)
    pe_alt_m: float  # Periapsis altitude
    period_s: float  # Orbital period (inf if unbound)

    @property
    def is_bound(self) -> bool:
        return self.ecc < 1.0 and math.isfinite(self.ap_alt_m)

    def is_stable(self, min_pe_m: float = KERBIN_CONSTANTS["MIN_SAFE_PE_M"]) -> bool:
        """Closed orbit whose periapsis clears the atmosphere."""
        return self.is_bound and self.pe_alt_m >= min_pe_m


def orbital_elements(r: Vec3, v: Vec3, mu: float = MU) -> OrbitalElements:
    rn = v_norm(r)
    v2 = v_dot(v, v)
    h = v_cross(r, v)
    hn = v_norm(h)
    energy = 0.5 * v2 - mu / rn
    rv = v_dot(r, v)
    # Eccentricity vector: ((v^2 - mu/r) r - (r.v) v) / mu
    k = v2 - mu / rn
    e_vec = ((k * r[0] - rv * v[0]) / mu, (k * r[1] - rv * v[1]) / mu, (k * r[2] - rv * v[2]) / mu)
    ecc = v_norm(e_vec)
    inc = math.degrees(math.acos(max(-1.0, min(1.0, h[2] / hn)))) if hn > 0.0 else 0.0

    p = hn * hn / mu  # semi-latus rectum
    pe_r = p / (1.0 + ecc)
    if abs(energy) < 1e-9:
        sma, ap_r, period = math.inf, math.inf, math.inf
    else:
        sma = -mu / (2.0 * energy)
        if energy < 0.0 and ecc < 1.0:
            ap_r = sma * (1.0 + ecc)
            period = 2.0 * math.pi * math.sqrt(sma**3 / mu)
        else:
            ap_r, period = math.inf, math.inf
    return OrbitalElements(
        sma_m=sma,
        ecc=ecc,
        inc_deg=inc,
        ap_alt_m=ap_r - R_KERBIN,
        pe_alt_m=pe_r - R_KERBIN,
        period_s=period,
    )


def apoapsis_altitude(r: Vec3, v: Vec3, mu: float = MU) -> float:
    """Fast apoapsis altitude (inf if unbound) for per-step guidance."""
    rn = v_norm(r)
    v2 = v_dot(v, v)
    energy = 0.5 * v2 - mu / rn
    if energy >= 0.0:
        return math.inf
    sma = -mu / (2.0 * energy)
    h = v_cross(r, v)
    h2 = v_dot(h, h)
    ecc = math.sqrt(max(0.0, 1.0 - h2 / (mu * sma)))
    return sma * (1.0 + ecc) - R_KERBIN


def circular_speed(radius_m: float, mu: float = MU) -> float:
    return math.sqrt(mu / radius_m)


def time_to_apoapsis(r: Vec3, v: Vec3, mu: float = MU) -> float:
    """Time until the next apoapsis passage, s (0 for near-circular or unbound orbits)."""
    rn = v_norm(r)
    v2 = v_dot(v, v)
    energy = 0.5 * v2 - mu / rn
    if energy >= 0.0:
        return 0.0
    a = -mu / (2.0 * energy)
    h = v_cross(r, v)
    ecc = math.sqrt(max(0.0, 1.0 - v_dot(h, h) / (mu * a)))
    if ecc < 1e-7:
        return 0.0
    cos_e = max(-1.0, min(1.0, (1.0 - rn / a) / ecc))
    ecc_anom = math.acos(cos_e)
    if v_dot(r, v) < 0.0:  # descending towards periapsis
        ecc_anom = 2.0 * math.pi - ecc_anom
    mean_anom = ecc_anom - ecc * math.sin(ecc_anom)
    n = math.sqrt(mu / a**3)
    return ((math.pi - mean_anom) % (2.0 * math.pi)) / n


# --------------------------------------------------------------- Kepler propagation (warp)
def _stumpff_c(z: float) -> float:
    if z > 1e-8:
        return (1.0 - math.cos(math.sqrt(z))) / z
    if z < -1e-8:
        return (math.cosh(math.sqrt(-z)) - 1.0) / (-z)
    return 0.5 - z / 24.0


def _stumpff_s(z: float) -> float:
    if z > 1e-8:
        sz = math.sqrt(z)
        return (sz - math.sin(sz)) / (sz**3)
    if z < -1e-8:
        sz = math.sqrt(-z)
        return (math.sinh(sz) - sz) / (sz**3)
    return 1.0 / 6.0 - z / 120.0


def propagate_kepler(r0: Vec3, v0: Vec3, dt: float, mu: float = MU) -> tuple[Vec3, Vec3]:
    """Analytic two-body propagation by `dt` seconds (universal-variable formulation).

    This is the simulator's "Time Warp": unpowered vacuum arcs are jumped in one call.
    """
    if dt == 0.0:
        return r0, v0
    sqrt_mu = math.sqrt(mu)
    r0n = v_norm(r0)
    vr0 = v_dot(r0, v0) / r0n
    alpha = 2.0 / r0n - v_dot(v0, v0) / mu

    chi = sqrt_mu * abs(alpha) * dt if abs(alpha) > 1e-12 else sqrt_mu * dt / r0n
    for _ in range(60):
        z = alpha * chi * chi
        c, s = _stumpff_c(z), _stumpff_s(z)
        f_val = (
            r0n * vr0 / sqrt_mu * chi * chi * c
            + (1.0 - alpha * r0n) * chi**3 * s
            + r0n * chi
            - sqrt_mu * dt
        )
        df = (
            r0n * vr0 / sqrt_mu * chi * (1.0 - alpha * chi * chi * s)
            + (1.0 - alpha * r0n) * chi * chi * c
            + r0n
        )
        step = f_val / df
        chi -= step
        if abs(step) < 1e-9:
            break

    z = alpha * chi * chi
    c, s = _stumpff_c(z), _stumpff_s(z)
    f = 1.0 - chi * chi / r0n * c
    g = dt - chi**3 / sqrt_mu * s
    r = v_add(v_scale(r0, f), v_scale(v0, g))
    rn = v_norm(r)
    fdot = sqrt_mu / (rn * r0n) * (alpha * chi**3 * s - chi)
    gdot = 1.0 - chi * chi / rn * c
    v = v_add(v_scale(r0, fdot), v_scale(v0, gdot))
    return r, v


# ------------------------------------------------------------------------- launch azimuth
def launch_azimuth_for_inclination(
    inc_deg: float,
    lat_deg: float = KSC_LAUNCH_SITE["LATITUDE_DEG"],
    northbound: bool = True,
) -> float:
    """Inertial launch azimuth for a target inclination: asin(cos(i) / cos(lat)) (docs/00, docs/06).

    This is the `flight_plan.launch_azimuth_deg` contract: the azimuth of the target orbital plane.
    The simulator's autopilot (like MechJeb) absorbs Kerbin's rotation by steering the surface
    heading a little further from east, so the plan does not need a rotation correction.
    Inclinations below |lat| are unreachable and clamp to due east (90 deg).
    """
    cos_lat = math.cos(math.radians(lat_deg))
    sin_beta = max(-1.0, min(1.0, math.cos(math.radians(inc_deg)) / cos_lat))
    beta = math.degrees(math.asin(sin_beta))
    if not northbound:
        beta = 180.0 - beta
    return beta % 360.0
