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
from bisect import bisect_right
from functools import lru_cache
from itertools import pairwise

from simulator import ksp_air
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


def mach_number(alt_m: float, airspeed_ms: float) -> float:
    return airspeed_ms / speed_of_sound(alt_m)


def dynamic_pressure(alt_m: float, airspeed_ms: float) -> float:
    """q = 0.5 * rho * v^2, Pa."""
    return 0.5 * density(alt_m) * airspeed_ms * airspeed_ms


# ------------------------------------------------------------------ the game's actual air
# The USSA functions above are KSP's *base* curves. What the game actually flies through at the
# launch site is warmer: T = T_ussa(alt) + SUN_MULT(alt) * offset, where the offset follows the
# sun (17..26 K at the pad over a Kerbin day), and the pressure curve fades to 0 near 70 km.
# Both were measured in KSP 1.12 (simulator.ksp_air). Air density is p M / (R T) as in the game.


def _interp(rows: tuple[tuple[float, float], ...], x: float) -> float:
    if x <= rows[0][0]:
        return rows[0][1]
    if x >= rows[-1][0]:
        return rows[-1][1]
    i = bisect_right([r[0] for r in rows], x) - 1
    (x0, y0), (x1, y1) = rows[i], rows[i + 1]
    return y0 + (y1 - y0) * (x - x0) / (x1 - x0)


def sun_mult(alt_m: float) -> float:
    """How much of the pad's temperature offset applies at an altitude (1 at the ground)."""
    return _interp(ksp_air.SUN_MULT, alt_m)


def surface_offset_k(hour_angle_deg: float) -> float:
    """KSP's air-temperature offset at the pad for a sun hour angle (deg, 0 = local noon)."""
    rows = ksp_air.SURFACE_OFFSET_K
    ha = (hour_angle_deg - rows[0][0]) % 360.0 + rows[0][0]
    return _interp(rows, ha)


class KerbinAir:
    """Kerbin's atmosphere as KSP computes it at the launch site for one temperature offset.

    Same 25 m lookup-table scheme as the module functions; build through `kerbin_air` (cached).
    """

    def __init__(self, temp_offset_k: float) -> None:
        self.temp_offset_k = temp_offset_k
        pressure = ksp_air.PRESSURE_PA
        self._ln_rho: list[float] = []
        self._sound: list[float] = []
        self._temp: list[float] = []
        self._p_atm: list[float] = []
        p_sea = pressure[0][1]
        for i in range(_N + 1):
            h = min(i * _STEP_M, _ATM_HEIGHT - 1e-6)
            t = kerbin_pressure_temperature(h)[1] + _interp(ksp_air.SUN_MULT, h) * temp_offset_k
            p = max(_interp(pressure, h), 1e-12)  # tiny, not 0, so log-interpolation stays finite
            self._ln_rho.append(math.log(p * _M / (_R * t)))
            self._sound.append(math.sqrt(_GAMMA * _R * t / _M))
            self._temp.append(t)
            self._p_atm.append(p / p_sea)

    def density_and_sound(self, alt_m: float) -> tuple[float, float]:
        """(density kg/m^3, speed of sound m/s); density is 0 above the atmosphere."""
        if alt_m >= _ATM_HEIGHT:
            return 0.0, self._sound[-1]
        x = max(0.0, alt_m) * _INV_STEP
        i = int(x)
        f = x - i
        lo = self._ln_rho[i]
        snd = self._sound
        return math.exp(lo + f * (self._ln_rho[i + 1] - lo)), snd[i] + f * (snd[i + 1] - snd[i])

    def pressure_atm(self, alt_m: float) -> float:
        """Static pressure in atmospheres (the key KSP uses for engine Isp)."""
        if alt_m >= _ATM_HEIGHT:
            return 0.0
        x = max(0.0, alt_m) * _INV_STEP
        i = int(x)
        f = x - i
        return self._p_atm[i] + f * (self._p_atm[i + 1] - self._p_atm[i])

    def temperature_k(self, alt_m: float) -> float:
        x = min(max(alt_m, 0.0), _ATM_HEIGHT) * _INV_STEP
        i = min(int(x), _N - 1)
        f = x - i
        return self._temp[i] + f * (self._temp[i + 1] - self._temp[i])


@lru_cache(maxsize=64)
def _kerbin_air(offset_centi_k: int) -> KerbinAir:
    return KerbinAir(offset_centi_k / 100.0)


def kerbin_air(
    hour_angle_deg: float | None = None, temp_offset_k: float | None = None
) -> KerbinAir:
    """The game's air for a launch at a sun hour angle, or for an explicit pad temperature
    offset; with neither, the daily mean (the simulator's default launch time)."""
    if temp_offset_k is None:
        temp_offset_k = (
            ksp_air.SURFACE_OFFSET_MEAN_K
            if hour_angle_deg is None
            else surface_offset_k(hour_angle_deg)
        )
    return _kerbin_air(round(temp_offset_k * 100.0))
