"""Kerbin atmosphere as KSP 1.x models it: the US Standard Atmosphere 1976, shrunk to 70 km.

KSP builds Kerbin's pressure and temperature curves from the USSA 1976 equations: the Earth
profile is taken against geometric height and every height is multiplied by 0.8 (so the 86 km
USSA top lands near Kerbin's 70 km edge). The tell-tale values match the KSP wiki: sea level
101 325 Pa / 288.15 K / 1.225 kg/m^3, minimum temperature 186.95 K, molar mass 28.9644 g/mol.

Compared with the exponential approximation of docs/08 section 1 (scale height 5.6 km), pressure
agrees within ~10%, but the cold tropopause makes the air 25-40% denser around Max-Q (5-15 km)
and drops the speed of sound from 340 m/s to ~295 m/s, which moves the transonic drag peak.

Values are tabulated once at import (25 m grid, log-linear interpolation) so the integrator
pays one table lookup per force evaluation.
"""

from __future__ import annotations

import math
from itertools import pairwise

from simulator.constants import KERBIN_ATMOSPHERE, KERBIN_CONSTANTS, USSA1976_LAYERS

_ATM_HEIGHT = KERBIN_CONSTANTS["ATM_HEIGHT_M"]
_R = KERBIN_ATMOSPHERE["GAS_CONSTANT_J_MOL_K"]
_M = KERBIN_ATMOSPHERE["MOLAR_MASS_KG_MOL"]
_GAMMA = KERBIN_ATMOSPHERE["ADIABATIC_INDEX"]
_G0 = KERBIN_ATMOSPHERE["USSA_G0"]
_R0 = KERBIN_ATMOSPHERE["USSA_EARTH_RADIUS_M"]
_SCALE = KERBIN_ATMOSPHERE["HEIGHT_SCALE"]
_P0 = KERBIN_ATMOSPHERE["SEA_LEVEL_PRESSURE_PA"]


def _layer_bases() -> list[tuple[float, float, float, float]]:
    """(base geopotential height m, base T K, lapse K/m, base pressure Pa) for each USSA layer."""
    bases = []
    pressure = _P0
    for (h_b, t_b, lapse), (h_next, _, _) in pairwise((*USSA1976_LAYERS, (math.inf, 0.0, 0.0))):
        bases.append((h_b, t_b, lapse, pressure))
        if math.isinf(h_next):
            break
        pressure = _ussa_pressure_in_layer(h_next, h_b, t_b, lapse, pressure)
    return bases


def _ussa_pressure_in_layer(h: float, h_b: float, t_b: float, lapse: float, p_b: float) -> float:
    if lapse == 0.0:
        return p_b * math.exp(-_G0 * _M * (h - h_b) / (_R * t_b))
    t = t_b + lapse * (h - h_b)
    return p_b * (t_b / t) ** (_G0 * _M / (_R * lapse))


_BASES = _layer_bases()


def ussa1976(geopotential_m: float) -> tuple[float, float]:
    """(pressure Pa, temperature K) of the US Standard Atmosphere 1976 at a geopotential height.

    Above the 84.852 km top the last layer's temperature is held (isothermal extension).
    """
    h = max(0.0, geopotential_m)
    top_h, top_t, top_lapse, top_p = _BASES[-1]
    for (h_b, t_b, lapse, p_b), (h_next, *_rest) in pairwise(_BASES):
        if h < h_next:
            return _ussa_pressure_in_layer(h, h_b, t_b, lapse, p_b), t_b + lapse * (h - h_b)
    if h <= KERBIN_ATMOSPHERE["USSA_TOP_GEOPOTENTIAL_M"]:
        return _ussa_pressure_in_layer(h, top_h, top_t, top_lapse, top_p), top_t + top_lapse * (
            h - top_h
        )
    h_top = KERBIN_ATMOSPHERE["USSA_TOP_GEOPOTENTIAL_M"]
    p_top = _ussa_pressure_in_layer(h_top, top_h, top_t, top_lapse, top_p)
    t_top = top_t + top_lapse * (h_top - top_h)
    return _ussa_pressure_in_layer(h, h_top, t_top, 0.0, p_top), t_top


def kerbin_pressure_temperature(alt_m: float) -> tuple[float, float]:
    """Exact (pressure Pa, temperature K) at a Kerbin altitude; pressure is 0 above 70 km."""
    z_earth = max(0.0, alt_m) / _SCALE  # Kerbin height -> Earth geometric height
    geopotential = _R0 * z_earth / (_R0 + z_earth)
    p, t = ussa1976(geopotential)
    return (0.0 if alt_m >= _ATM_HEIGHT else p), t


# ------------------------------------------------------------------------- lookup tables
_STEP_M = 25.0
_INV_STEP = 1.0 / _STEP_M
_N = round(_ATM_HEIGHT / _STEP_M)
_LN_P: list[float] = []
_LN_RHO: list[float] = []
_SOUND: list[float] = []
_TEMP: list[float] = []
for _i in range(_N + 1):
    # Sample just below the cutoff at the top node so log-interpolation stays finite.
    _p, _t = kerbin_pressure_temperature(min(_i * _STEP_M, _ATM_HEIGHT - 1e-6))
    _LN_P.append(math.log(_p))
    _LN_RHO.append(math.log(_p * _M / (_R * _t)))
    _SOUND.append(math.sqrt(_GAMMA * _R * _t / _M))
    _TEMP.append(_t)
_P_SEA = math.exp(_LN_P[0])
_SOUND_TOP = _SOUND[-1]


def density_and_sound(alt_m: float) -> tuple[float, float]:
    """(density kg/m^3, speed of sound m/s); density is 0 above the atmosphere."""
    if alt_m >= _ATM_HEIGHT:
        return 0.0, _SOUND_TOP
    x = max(0.0, alt_m) * _INV_STEP
    i = int(x)
    f = x - i
    lo = _LN_RHO[i]
    return math.exp(lo + f * (_LN_RHO[i + 1] - lo)), _SOUND[i] + f * (_SOUND[i + 1] - _SOUND[i])


def density(alt_m: float) -> float:
    """Air density at altitude above sea level, kg/m^3 (0 above the atmosphere)."""
    return density_and_sound(alt_m)[0]


def speed_of_sound(alt_m: float) -> float:
    return density_and_sound(alt_m)[1]


def pressure_pa(alt_m: float) -> float:
    if alt_m >= _ATM_HEIGHT:
        return 0.0
    x = max(0.0, alt_m) * _INV_STEP
    i = int(x)
    f = x - i
    return math.exp(_LN_P[i] + f * (_LN_P[i + 1] - _LN_P[i]))


def pressure_atm(alt_m: float) -> float:
    """Static pressure in standard atmospheres (1.0 at sea level, 0.0 in vacuum).

    This is the key KSP uses to interpolate engine Isp between its vacuum and sea-level values.
    """
    return pressure_pa(alt_m) / _P_SEA


def temperature_k(alt_m: float) -> float:
    x = min(max(alt_m, 0.0), _ATM_HEIGHT) * _INV_STEP
    i = min(int(x), _N - 1)
    f = x - i
    return _TEMP[i] + f * (_TEMP[i + 1] - _TEMP[i])


# Drag-coefficient multiplier vs Mach (KSP 1.x style transonic drag rise), linearly interpolated.
MACH_DRAG_CURVE: tuple[tuple[float, float], ...] = (
    (0.00, 1.00),
    (0.80, 1.00),
    (1.00, 1.60),
    (1.20, 1.70),
    (2.00, 1.40),
    (3.00, 1.20),
    (5.00, 1.05),
)


def mach_drag_multiplier(mach: float) -> float:
    """Piecewise-linear transonic drag-rise multiplier applied to the base drag coefficient."""
    curve = MACH_DRAG_CURVE
    if mach <= curve[0][0]:
        return curve[0][1]
    for (m0, c0), (m1, c1) in pairwise(curve):
        if mach <= m1:
            return c0 + (c1 - c0) * (mach - m0) / (m1 - m0)
    return curve[-1][1]


def mach_number(alt_m: float, airspeed_ms: float) -> float:
    return airspeed_ms / speed_of_sound(alt_m)


def dynamic_pressure(alt_m: float, airspeed_ms: float) -> float:
    """q = 0.5 * rho * v^2, Pa."""
    return 0.5 * density(alt_m) * airspeed_ms * airspeed_ms
