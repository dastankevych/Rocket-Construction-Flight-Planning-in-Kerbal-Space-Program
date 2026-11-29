"""Kerbin atmosphere model: density, pressure, Mach number and transonic drag rise.

Follows docs/08: isothermal exponential atmosphere rho(h) = RHO_0 * exp(-h / SCALE_HEIGHT_M),
cut off at ATM_HEIGHT_M. For an isothermal gas pressure scales like density, so the static
pressure in atmospheres (the key KSP uses to interpolate engine Isp) is rho / RHO_0.
"""

from __future__ import annotations

import math
from itertools import pairwise

from simulator.constants import KERBIN_CONSTANTS, SIM_PARAMS

_RHO_0 = KERBIN_CONSTANTS["RHO_0"]
_SCALE_HEIGHT = KERBIN_CONSTANTS["SCALE_HEIGHT_M"]
_ATM_HEIGHT = KERBIN_CONSTANTS["ATM_HEIGHT_M"]
_SPEED_OF_SOUND = SIM_PARAMS["SPEED_OF_SOUND_MS"]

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


def density(alt_m: float) -> float:
    """Air density at altitude above sea level, kg/m^3 (0 above the atmosphere)."""
    if alt_m >= _ATM_HEIGHT:
        return 0.0
    if alt_m <= 0.0:
        return _RHO_0
    return _RHO_0 * math.exp(-alt_m / _SCALE_HEIGHT)


def pressure_atm(alt_m: float) -> float:
    """Static pressure in standard atmospheres (1.0 at sea level, 0.0 in vacuum)."""
    return density(alt_m) / _RHO_0


def mach_number(airspeed_ms: float) -> float:
    return airspeed_ms / _SPEED_OF_SOUND


def mach_drag_multiplier(mach: float) -> float:
    """Piecewise-linear transonic drag-rise multiplier applied to the base drag coefficient."""
    curve = MACH_DRAG_CURVE
    if mach <= curve[0][0]:
        return curve[0][1]
    for (m0, c0), (m1, c1) in pairwise(curve):
        if mach <= m1:
            return c0 + (c1 - c0) * (mach - m0) / (m1 - m0)
    return curve[-1][1]


def dynamic_pressure(alt_m: float, airspeed_ms: float) -> float:
    """q = 0.5 * rho * v^2, Pa."""
    return 0.5 * density(alt_m) * airspeed_ms * airspeed_ms
