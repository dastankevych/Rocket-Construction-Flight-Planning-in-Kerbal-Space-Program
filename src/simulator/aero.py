"""KSP 1.x stock drag model: drag-cube faces weighted by the stock Physics.cfg curves.

KSP gives every part a "drag cube" (6 faces with area and drag coefficient). Each step, for each
face it takes dot = (face normal . flow direction), maps it to [0, 1], and interpolates the
Mach-dependent curves (PhysicsGlobals.DragCurveValue):

    dotN <= 0.5 :  lerp(TAIL(M), SURFACE(M), 2 dotN)       (faces looking downstream)
    dotN >  0.5 :  lerp(SURFACE(M), TIP(M), 2 dotN - 1)    (faces looking upstream)
    value *= MULTIPLIER(M)

    area_drag = sum(face_area * DRAG_CD(face_cube_drag) * value)
    F [kN]    = q [kPa] * area_drag * dragMultiplier (8) * dragCubeMultiplier (0.1)
                * PSEUDOREYNOLDS(rho * v)

Curves are copied from a stock Physics.cfg (KSP 1.x, see docs/08 section 4.6). We have no
per-part cubes, so the vehicle is approximated by one stack cube: a tip face and a tail face with
the stack's frontal area, and four side faces of area length x diameter (length estimated from
part volume). With flow at angle of attack `a` in one side-face plane the face dots are cos(a),
-cos(a), sin(a), -sin(a), 0, 0, which makes AoA drag large exactly as in KSP.

All curves are tabulated once at import so the integrator pays a few list lookups per force.
"""

from __future__ import annotations

import math
from bisect import bisect_right

from simulator.constants import KSP_DRAG_CURVES, KSP_DRAG_GLOBALS

Key = tuple[float, float, float, float]  # (time, value, in_tangent, out_tangent)


class FloatCurve:
    """Unity/KSP FloatCurve: cubic Hermite between keys with explicit tangents, clamped ends."""

    def __init__(self, keys: tuple[Key, ...]) -> None:
        if not keys:
            raise ValueError("FloatCurve needs at least one key")
        self.keys = tuple(sorted(keys))
        self._times = [k[0] for k in self.keys]

    def evaluate(self, t: float) -> float:
        keys = self.keys
        if t <= keys[0][0]:
            return keys[0][1]
        if t >= keys[-1][0]:
            return keys[-1][1]
        i = bisect_right(self._times, t) - 1
        t0, v0, _, out0 = keys[i]
        t1, v1, in1, _ = keys[i + 1]
        dt = t1 - t0
        s = (t - t0) / dt
        s2 = s * s
        s3 = s2 * s
        return (
            (2.0 * s3 - 3.0 * s2 + 1.0) * v0
            + (s3 - 2.0 * s2 + s) * dt * out0
            + (-2.0 * s3 + 3.0 * s2) * v1
            + (s3 - s2) * dt * in1
        )


TIP = FloatCurve(KSP_DRAG_CURVES["DRAG_TIP"])
SURFACE = FloatCurve(KSP_DRAG_CURVES["DRAG_SURFACE"])
TAIL = FloatCurve(KSP_DRAG_CURVES["DRAG_TAIL"])
MULTIPLIER = FloatCurve(KSP_DRAG_CURVES["DRAG_MULTIPLIER"])
DRAG_CD = FloatCurve(KSP_DRAG_CURVES["DRAG_CD"])
PSEUDO_REYNOLDS = FloatCurve(KSP_DRAG_CURVES["DRAG_PSEUDOREYNOLDS"])

# q [Pa] -> q [kPa] times the global multipliers: F [kN] = q_Pa * area_drag * DRAG_FORCE_SCALE.
DRAG_FORCE_SCALE = (
    KSP_DRAG_GLOBALS["DRAG_MULTIPLIER"] * KSP_DRAG_GLOBALS["DRAG_CUBE_MULTIPLIER"] / 1000.0
)


def drag_curve_value(dot_normalized: float, mach: float) -> float:
    """KSP PhysicsGlobals.DragCurveValue for one face (dot mapped to [0, 1])."""
    surface = SURFACE.evaluate(mach)
    if dot_normalized <= 0.5:
        value = TAIL.evaluate(mach) + (surface - TAIL.evaluate(mach)) * (dot_normalized * 2.0)
    else:
        value = surface + (TIP.evaluate(mach) - surface) * (dot_normalized * 2.0 - 1.0)
    return value * MULTIPLIER.evaluate(mach)


# ------------------------------------------------------------------------- lookup tables
_MACH_STEP = 0.01
_MACH_MAX = 25.0
_INV_MACH_STEP = 1.0 / _MACH_STEP
_N_MACH = round(_MACH_MAX / _MACH_STEP)
_M_SURF: list[float] = []
_M_TIP: list[float] = []
_M_TAIL: list[float] = []
for _i in range(_N_MACH + 1):
    _m = _i * _MACH_STEP
    _mult = MULTIPLIER.evaluate(_m)
    _M_SURF.append(SURFACE.evaluate(_m) * _mult)
    _M_TIP.append(TIP.evaluate(_m) * _mult)
    _M_TAIL.append(TAIL.evaluate(_m) * _mult)

_RE_LOG_MIN, _RE_LOG_MAX, _RE_LOG_STEP = -4.0, 4.0, 0.01
_N_RE = round((_RE_LOG_MAX - _RE_LOG_MIN) / _RE_LOG_STEP)
_RE_TABLE = [
    PSEUDO_REYNOLDS.evaluate(10.0 ** (_RE_LOG_MIN + i * _RE_LOG_STEP)) for i in range(_N_RE + 1)
]


def mach_coefficients(mach: float) -> tuple[float, float, float]:
    """(SURFACE*MULT, TIP*MULT, TAIL*MULT) at a Mach number, from the tabulated stock curves."""
    x = mach * _INV_MACH_STEP
    if x >= _N_MACH:
        return _M_SURF[-1], _M_TIP[-1], _M_TAIL[-1]
    x = max(x, 0.0)
    i = int(x)
    f = x - i
    return (
        _M_SURF[i] + f * (_M_SURF[i + 1] - _M_SURF[i]),
        _M_TIP[i] + f * (_M_TIP[i + 1] - _M_TIP[i]),
        _M_TAIL[i] + f * (_M_TAIL[i + 1] - _M_TAIL[i]),
    )


def pseudo_reynolds_multiplier(rho_v: float) -> float:
    """DRAG_PSEUDOREYNOLDS(rho * v): more drag in thin, slow flow; less in dense, fast flow."""
    if rho_v <= 1e-4:
        return _RE_TABLE[0]
    x = (math.log10(rho_v) - _RE_LOG_MIN) / _RE_LOG_STEP
    if x >= _N_RE:
        return _RE_TABLE[-1]
    i = int(x)
    f = x - i
    return _RE_TABLE[i] + f * (_RE_TABLE[i + 1] - _RE_TABLE[i])


def face_weights(
    aoa_deg: float, tip_cda: float, tail_cda: float, side_cda: float
) -> tuple[float, float, float]:
    """Weights (w_surface, w_tip, w_tail) so that area_drag = w_s*S' + w_tip*TIP' + w_tail*TAIL'.

    `*_cda` are face area x DRAG_CD(cube drag) for the tip face, tail face and ONE side face;
    S', TIP', TAIL' are the MULTIPLIER-scaled curves from `mach_coefficients`. Flow at angle of
    attack `aoa_deg` lies in one side-face plane: face dots cos a, -cos a, sin a, -sin a, 0, 0.
    """
    a = math.radians(min(max(aoa_deg, 0.0), 180.0))
    c, s = math.cos(a), abs(math.sin(a))
    if c >= 0.0:  # nose into the wind: tip face upstream, tail face downstream
        up_face, down_face = tip_cda, tail_cda
    else:  # flying backwards: the tail face leads
        up_face, down_face = tail_cda, tip_cda
        c = -c
    w_surface = (up_face + down_face) * (1.0 - c) + side_cda * (4.0 - 2.0 * s)
    w_tip = up_face * c + side_cda * s
    w_tail = down_face * c + side_cda * s
    return w_surface, w_tip, w_tail


def area_drag(mach: float, weights: tuple[float, float, float]) -> float:
    """Total KSP area-drag (m^2) for precomputed face weights at a Mach number."""
    surf, tip, tail = mach_coefficients(mach)
    return weights[0] * surf + weights[1] * tip + weights[2] * tail


def cube_cd(cube_drag: float) -> float:
    """DRAG_CD: maps a drag-cube face coefficient (0..1) to the effective face Cd."""
    return DRAG_CD.evaluate(cube_drag)
