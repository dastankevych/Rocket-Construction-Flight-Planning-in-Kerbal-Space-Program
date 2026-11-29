"""KSP 1.12 stock drag model: per-part drag-cube faces weighted by the stock Physics.cfg curves.

Every KSP part has a "drag cube": 6 faces, each with an area and a raw drag coefficient. For each
face, with dot = (face normal . flight direction) mapped to dotN = (dot + 1) / 2:

    Cd_face = DRAG_CD(cube_drag) ** DRAG_CD_POWER(M)
    value   = lerp(TAIL(M), SURFACE(M), 2 dotN)        if dotN <= 0.5   (face looks downstream)
            = lerp(SURFACE(M), TIP(M), 2 dotN - 1)     otherwise        (face looks upstream)
    area_drag = MULTIPLIER(M) * sum(face_area * Cd_face * value)
    F [kN]    = q [kPa] * area_drag * dragMultiplier (8) * dragCubeMultiplier (0.1)
                * PSEUDOREYNOLDS(rho * v)

Curves and multipliers are the stock KSP 1.12.5 Physics.cfg (docs/08 section 4.6); the order of
operations follows that file's own comments. Faces come from the per-part drag cubes in KSP's
PartDatabase.cfg (simulator.parts.KSP_DRAG_CUBES), assembled into a vehicle by vehicle.py.

With flow at angle of attack `a` in one side-face plane, the face dots are cos a (tip faces),
-cos a (tail faces) and sin a, -sin a, 0, 0 for the four side directions. Because DRAG_CD_POWER
depends on Mach, the per-vehicle sums  T_g(M) = sum_g(area * Cd_face(M))  for the tip, tail and
side face groups are tabulated once per staging state (`face_sum_table`), and the integrator
combines them with the global curves in `area_drag`.
"""

from __future__ import annotations

import math
from bisect import bisect_right
from collections.abc import Iterable
from functools import lru_cache

from simulator.constants import (
    BODY_LIFT_AOA_SHAPE,
    KSP_DRAG_CURVES,
    KSP_DRAG_GLOBALS,
    KSP_LIFT_CURVES,
    KSP_LIFT_GLOBALS,
)

Key = tuple[float, float, float, float]  # (time, value, in_tangent, out_tangent)
Face = tuple[float, float]  # (area m^2, raw drag-cube coefficient)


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
DRAG_CD_POWER = FloatCurve(KSP_DRAG_CURVES["DRAG_CD_POWER"])
PSEUDO_REYNOLDS = FloatCurve(KSP_DRAG_CURVES["DRAG_PSEUDOREYNOLDS"])

# q [Pa] -> q [kPa] times the global multipliers: F [kN] = q_Pa * area_drag * DRAG_FORCE_SCALE.
DRAG_FORCE_SCALE = (
    KSP_DRAG_GLOBALS["DRAG_MULTIPLIER"] * KSP_DRAG_GLOBALS["DRAG_CUBE_MULTIPLIER"] / 1000.0
)


def face_cd(cube_drag: float, mach: float) -> float:
    """Effective Cd of one face: DRAG_CD(cube drag) ** DRAG_CD_POWER(Mach)."""
    return DRAG_CD.evaluate(cube_drag) ** DRAG_CD_POWER.evaluate(mach)


def drag_curve_value(dot_normalized: float, mach: float) -> float:
    """KSP PhysicsGlobals.DragCurveValue for one face (dot mapped to [0, 1]), incl. MULTIPLIER."""
    surface = SURFACE.evaluate(mach)
    if dot_normalized <= 0.5:
        tail = TAIL.evaluate(mach)
        value = tail + (surface - tail) * (dot_normalized * 2.0)
    else:
        value = surface + (TIP.evaluate(mach) - surface) * (dot_normalized * 2.0 - 1.0)
    return value * MULTIPLIER.evaluate(mach)


def reference_area_drag(faces: Iterable[tuple[float, float, float]], mach: float) -> float:
    """Direct per-face KSP sum over (area, cube_drag, dot) triples. Slow; for tests and audits."""
    total = 0.0
    for area, cube_drag, dot in faces:
        total += area * face_cd(cube_drag, mach) * drag_curve_value((dot + 1.0) * 0.5, mach)
    return total


# ------------------------------------------------------------------------- lookup tables
MACH_STEP = 0.01
_MACH_MAX = 25.0
_INV_MACH_STEP = 1.0 / MACH_STEP
_N_MACH = round(_MACH_MAX / MACH_STEP)
_SURF: list[float] = []
_TIPV: list[float] = []
_TAILV: list[float] = []
for _i in range(_N_MACH + 1):
    _m = _i * MACH_STEP
    _mult = MULTIPLIER.evaluate(_m)
    _SURF.append(SURFACE.evaluate(_m) * _mult)
    _TIPV.append(TIP.evaluate(_m) * _mult)
    _TAILV.append(TAIL.evaluate(_m) * _mult)

# Per-vehicle face sums depend on Mach only through DRAG_CD_POWER, which is constant above its
# last key (Mach 5): tabulate up to there and clamp beyond.
SUM_MACH_STEP = 0.02
SUM_MACH_MAX = KSP_DRAG_CURVES["DRAG_CD_POWER"][-1][0]
_N_SUM = round(SUM_MACH_MAX / SUM_MACH_STEP)
_POWER_GRID = [DRAG_CD_POWER.evaluate(i * SUM_MACH_STEP) for i in range(_N_SUM + 1)]

_RE_LOG_MIN, _RE_LOG_MAX, _RE_LOG_STEP = -4.0, 4.0, 0.01
_N_RE = round((_RE_LOG_MAX - _RE_LOG_MIN) / _RE_LOG_STEP)
_RE_TABLE = [
    PSEUDO_REYNOLDS.evaluate(10.0 ** (_RE_LOG_MIN + i * _RE_LOG_STEP)) for i in range(_N_RE + 1)
]


def face_sum_table(faces: Iterable[Face]) -> list[float]:
    """Tabulate sum(area * DRAG_CD(d) ** DRAG_CD_POWER(M)) on the SUM_MACH grid (cached)."""
    merged: dict[float, float] = {}
    for area, cube_drag in faces:
        if area > 0.0:
            merged[cube_drag] = merged.get(cube_drag, 0.0) + area
    return _face_sum_table(tuple(sorted(merged.items())))


@lru_cache(maxsize=4096)
def _face_sum_table(faces: tuple[tuple[float, float], ...]) -> list[float]:
    items = [(DRAG_CD.evaluate(d), math.log(DRAG_CD.evaluate(d)), a) for d, a in faces]
    return [sum(a * math.exp(p * log_cd) for _, log_cd, a in items) for p in _POWER_GRID]


def _lookup(table: list[float], x: float) -> float:
    i = int(x)
    if i >= len(table) - 1:
        return table[-1]
    f = x - i
    return table[i] + f * (table[i + 1] - table[i])


def area_drag(
    mach: float,
    cos_a: float,
    sin_a: float,
    tip: list[float],
    tail: list[float],
    side: list[float],
) -> float:
    """Total KSP area-drag (m^2) from tabulated face-group sums at a Mach number and AoA.

    `cos_a` >= 0 means nose first (tip faces upstream); negative means flying tail first.
    `side` is the sum for ONE side direction (each part's four side faces averaged).
    """
    m = max(mach, 0.0)
    x = m * _INV_MACH_STEP
    if x >= _N_MACH:
        surf, tipv, tailv = _SURF[-1], _TIPV[-1], _TAILV[-1]
    else:
        i = int(x)
        f = x - i
        surf = _SURF[i] + f * (_SURF[i + 1] - _SURF[i])
        tipv = _TIPV[i] + f * (_TIPV[i + 1] - _TIPV[i])
        tailv = _TAILV[i] + f * (_TAILV[i + 1] - _TAILV[i])
    xs = m / SUM_MACH_STEP
    t_tip, t_tail, t_side = _lookup(tip, xs), _lookup(tail, xs), _lookup(side, xs)
    if cos_a < 0.0:  # flying backwards: the tail faces lead
        t_tip, t_tail = t_tail, t_tip
        cos_a = -cos_a
    sin_a = abs(sin_a)
    lead = t_tip * (surf * (1.0 - cos_a) + tipv * cos_a)
    trail = t_tail * (surf * (1.0 - cos_a) + tailv * cos_a)
    sides = t_side * (surf * (4.0 - 2.0 * sin_a) + (tipv + tailv) * sin_a)
    return lead + trail + sides


# ---------------------------------------------------------------------------------- lift
# KSP 1.12 lift, verified against the game's own aero model (krpc_calibrate.py lift):
#   fin (ModuleLiftingSurface, per fin facing the flow), force along the fin normal:
#       N = q[Pa] * 1000 * liftMultiplier * deflectionLiftCoeff * Default.lift(sin a) * liftMach(M)
#     -> lift N cos a, drag N sin a; plus profile drag
#       q * 1000 * liftDragMultiplier * deflectionLiftCoeff * Default.drag(sin a) * dragMach(M)
#   body lift (every other part except the payload pod and the parachute), perpendicular to flow:
#       L = q * bodyLiftMultiplier * BodyLift.liftMach(M) * area * BodyLift.lift(sin a) * sin a
#           * shape(a)
# A symmetric fin group of n fins acts like n/2 fins facing the flow (in KSP's linear range, for
# any roll), which is what the simulator uses since it does not track roll.
FIN_LIFT = FloatCurve(KSP_LIFT_CURVES["Default.lift"])
FIN_LIFT_MACH = FloatCurve(KSP_LIFT_CURVES["Default.liftMach"])
FIN_DRAG = FloatCurve(KSP_LIFT_CURVES["Default.drag"])
FIN_DRAG_MACH = FloatCurve(KSP_LIFT_CURVES["Default.dragMach"])
BODY_LIFT = FloatCurve(KSP_LIFT_CURVES["BodyLift.lift"])
BODY_LIFT_MACH = FloatCurve(KSP_LIFT_CURVES["BodyLift.liftMach"])
_FIN_DLC = KSP_LIFT_GLOBALS["FIN_DEFLECTION_LIFT_COEFF"]
FIN_NORMAL_SCALE = KSP_LIFT_GLOBALS["LIFT_MULTIPLIER"] * _FIN_DLC  # kN per Pa per facing fin
FIN_PROFILE_SCALE = KSP_LIFT_GLOBALS["LIFT_DRAG_MULTIPLIER"] * _FIN_DLC
BODY_LIFT_SCALE = KSP_LIFT_GLOBALS["BODY_LIFT_MULTIPLIER"] / 1000.0  # kN per Pa per m^2
_SHAPE_DEG = [a for a, _ in BODY_LIFT_AOA_SHAPE]
_SHAPE_VAL = [s for _, s in BODY_LIFT_AOA_SHAPE]

_BLM: list[float] = []
_FLM: list[float] = []
_FDM: list[float] = []
for _i in range(_N_MACH + 1):
    _m = _i * MACH_STEP
    _BLM.append(BODY_LIFT_MACH.evaluate(_m))
    _FLM.append(FIN_LIFT_MACH.evaluate(_m))
    _FDM.append(FIN_DRAG_MACH.evaluate(_m))


def body_lift_shape(aoa_deg: float) -> float:
    a = min(max(aoa_deg, 0.0), 90.0)
    i = min(bisect_right(_SHAPE_DEG, a) - 1, len(_SHAPE_DEG) - 2)
    f = (a - _SHAPE_DEG[i]) / (_SHAPE_DEG[i + 1] - _SHAPE_DEG[i])
    return _SHAPE_VAL[i] + f * (_SHAPE_VAL[i + 1] - _SHAPE_VAL[i])


def lift_coefficients(
    aoa_deg: float, body_area_m2: float, n_fins: float
) -> tuple[float, float, float]:
    """AoA-dependent factors held over a step: (body lift, fin normal, fin profile drag) in kN per
    Pa of dynamic pressure, before the Mach factors of `lift_mach_factors`."""
    a = min(max(aoa_deg, 0.0), 180.0)
    if a > 90.0:  # tail first: same geometry, mirrored
        a = 180.0 - a
    s = math.sin(math.radians(a))
    body = BODY_LIFT_SCALE * body_area_m2 * BODY_LIFT.evaluate(s) * s * body_lift_shape(a)
    facing = 0.5 * n_fins
    fin_normal = FIN_NORMAL_SCALE * facing * FIN_LIFT.evaluate(s)
    fin_profile = FIN_PROFILE_SCALE * facing * (FIN_DRAG.evaluate(s) + FIN_DRAG.evaluate(0.0))
    return body, fin_normal, fin_profile


def lift_mach_factors(mach: float) -> tuple[float, float, float]:
    """(BodyLift.liftMach, Default.liftMach, Default.dragMach) at a Mach number (tabulated)."""
    x = max(mach, 0.0) * _INV_MACH_STEP
    if x >= _N_MACH:
        return _BLM[-1], _FLM[-1], _FDM[-1]
    i = int(x)
    f = x - i
    return (
        _BLM[i] + f * (_BLM[i + 1] - _BLM[i]),
        _FLM[i] + f * (_FLM[i + 1] - _FLM[i]),
        _FDM[i] + f * (_FDM[i + 1] - _FDM[i]),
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
