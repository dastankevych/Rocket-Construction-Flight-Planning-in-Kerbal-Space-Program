"""Lift, air and engine Isp against numbers measured in KSP 1.12 (krpc_calibrate.py lift/climate,
game_vs_sim.py logs). If one of these fails, the simulator has drifted away from the game."""

from __future__ import annotations

import math

import pytest

from simulator.aero import lift_coefficients
from simulator.atmosphere import kerbin_air, surface_offset_k
from simulator.kerbin_sim import _aero_kn
from simulator.parts import get_part_spec
from simulator.vehicle import Vehicle

REF = {
    "stages_top_down": [
        {"parts": ["PAYLOAD_0.8T", "TANK_FLT400", "ENG_TERRIER"]},
        {"parts": ["DECOUPLER", "TANK_FLT800", "ENG_SWIVEL", "FINS_BASIC", "SYM_X4"]},
    ]
}
NOFINS = {
    "stages_top_down": [
        {"parts": ["PAYLOAD_0.8T", "TANK_FLT400", "ENG_TERRIER"]},
        {"parts": ["DECOUPLER", "TANK_FLT800", "ENG_SWIVEL"]},
    ]
}
# (rocket, AoA deg, Mach, rho, airspeed m/s, game lift N, game drag N): KSP's own aero model
# (Flight.simulate_aerodynamic_force_at) for the KSPSIM_REF / KSPSIM_NOFINS crafts at 5 km.
GAME_AERO = [
    (NOFINS, 4.0, 0.5, 0.612589, 161.4524, 1826.1, 7175.0),
    (NOFINS, 10.0, 1.05, 0.612589, 339.0501, 35706.5, 39559.4),
    (NOFINS, 20.0, 2.0, 0.612589, 645.8097, 353472.7, 136883.0),
    (REF, 4.0, 0.5, 0.612595, 161.4516, 5045.5, 7498.4),
    (REF, 10.0, 1.05, 0.612595, 339.0484, 48390.1, 45075.3),
    (REF, 20.0, 2.0, 0.612595, 645.8065, 423664.7, 172087.1),
]


def sim_lift_drag(rocket: dict, aoa: float, mach: float, rho: float, speed: float):
    v = Vehicle.from_rocket_json(rocket)
    a = math.radians(aoa)
    body, fins = v.lift_geometry()
    weights = (
        math.cos(a),
        math.sin(a),
        *v.drag_tables(),
        (0.0, 0.0, 1.0),  # nose
        *lift_coefficients(aoa, body, fins),
        None,
    )
    vs = (math.sin(a) * speed, 0.0, math.cos(a) * speed)
    f = _aero_kn(*vs, speed, rho, speed / mach, weights)
    drag = -(f[0] * math.sin(a) + f[2] * math.cos(a))
    lift = -f[0] * math.cos(a) + f[2] * math.sin(a)  # perpendicular to the flow, toward the nose
    return lift * 1000.0, drag * 1000.0


@pytest.mark.parametrize(("rocket", "aoa", "mach", "rho", "speed", "lift", "drag"), GAME_AERO)
def test_lift_and_drag_match_the_game(rocket, aoa, mach, rho, speed, lift, drag) -> None:
    sim_lift, sim_drag = sim_lift_drag(rocket, aoa, mach, rho, speed)
    assert sim_lift == pytest.approx(lift, rel=0.03)
    assert sim_drag == pytest.approx(drag, rel=0.01)


def test_fins_add_lift_and_have_no_drag_cube() -> None:
    no_fins, _ = Vehicle.from_rocket_json(NOFINS).lift_geometry()
    with_fins, fins = Vehicle.from_rocket_json(REF).lift_geometry()
    assert fins == 4 and with_fins == pytest.approx(no_fins)  # fins are lifting surfaces only
    assert lift_coefficients(0.0, with_fins, fins)[:2] == (0.0, 0.0)  # no lift at zero AoA


def test_air_follows_the_games_day() -> None:
    # Measured at the pad: +17.0 K before dawn, +26.0 K mid-afternoon over the USSA base.
    assert surface_offset_k(-133.0) == pytest.approx(17.0, abs=0.1)
    assert surface_offset_k(47.0) == pytest.approx(26.0, abs=0.1)
    assert surface_offset_k(47.0 + 360.0) == pytest.approx(surface_offset_k(47.0))
    warm, cold = kerbin_air(hour_angle_deg=47.0), kerbin_air(hour_angle_deg=-133.0)
    assert warm.temperature_k(0.0) == pytest.approx(288.15 + 26.0, abs=0.1)
    assert warm.temperature_k(20_000.0) == pytest.approx(cold.temperature_k(20_000.0), abs=0.05)
    # Game density at the pad's sea level, 1.15231 kg/m^3 at an 18.17 K offset (rho = p M / R T).
    assert kerbin_air(temp_offset_k=18.17).density_and_sound(0.0)[0] == pytest.approx(
        1.15231, rel=0.002
    )
    # KSP's pressure curve fades to zero toward 70 km instead of stopping abruptly.
    air = kerbin_air()
    assert air.pressure_atm(69_900.0) < 0.01 * air.pressure_atm(60_000.0)


def test_engine_isp_follows_the_games_curve() -> None:
    # Swivel Isp derived from the game's logged thrust at three pressures (atm).
    swivel = get_part_spec("ENG_SWIVEL")
    for p_atm, game_isp in ((0.1025, 312.688), (0.5289, 281.562), (0.8575, 258.855)):
        assert swivel.isp_at(p_atm) == pytest.approx(game_isp, abs=0.15)
    assert swivel.isp_at(0.0) == 320.0 and swivel.isp_at(1.0) == pytest.approx(250.0)


def test_gimbal_pushes_against_fin_lift_while_holding_attitude() -> None:
    # Measured in KSP (thrust directions in flight): holding an AoA, the Swivel's gimbal pushes
    # sideways against the lift, ~0.74 of the fins' normal force, saturating at its 3 degrees.
    from simulator.atmosphere import kerbin_air
    from simulator.kerbin_sim import _Flight
    from simulator.mission import parse_flight_plan, parse_mission

    mission = parse_mission(
        {"payload": {"mass_t": 0.8}, "milestones": [{"type": "ORBIT", "alt_km": 80}]}
    )
    plan = parse_flight_plan(
        {"launch_azimuth_deg": 90, "gravity_turn_start_m": 1000, "initial_pitch_deg": 10}, mission
    )
    fl = _Flight(Vehicle.from_rocket_json(REF), plan, mission, 0.2, False, kerbin_air())
    fl.att = (0.0, 0.0, 1.0)
    a = math.radians(4.0)
    vs = (math.sin(a) * 300.0, 0.0, math.cos(a) * 300.0)  # flow 4 deg off the nose
    side = fl._gimbal_trim(vs, 300.0, 20_000.0, 330.0, 4.0, 0.5, 1.0)
    lift_dir = (-math.cos(a), 0.0, math.sin(a))
    push = sum(x * y for x, y in zip(side, lift_dir, strict=True))
    assert push < 0.0  # against the lift
    cap = fl.veh.gimbal_side_force_kN(0.5, 1.0)
    big = fl._gimbal_trim(vs, 300.0, 200_000.0, 330.0, 4.0, 0.5, 1.0)
    assert math.sqrt(sum(x * x for x in big)) == pytest.approx(cap)  # saturates
    assert fl._gimbal_trim(vs, 300.0, 20_000.0, 330.0, 4.0, 0.5, 0.0) == (0.0, 0.0, 0.0)  # no burn


def _ring_rocket(tank: str, engine: str) -> dict:
    return {"stages_top_down": [{"parts": ["PAYLOAD_0.8T", "TANK_FLT100", tank, engine]}]}


# Mk1 pod + FL-T100 standing on a wider tank: the exposed ring at the step, KSP's drag at AoA 0
# and 2 km (scripts/ksp_calibration/ring_experiment.py, artifacts/calibration/ring_20261130_*).
GAME_RING = [
    (_ring_rocket("TANK_FLTX440", "ENG_BOBCAT"), 0.5, 0.901226, 170.3136, 12374.5),
    (_ring_rocket("TANK_FLTX440", "ENG_BOBCAT"), 1.2, 0.901226, 408.7527, 53809.5),
    (_ring_rocket("TANK_FLTX440", "ENG_BOBCAT"), 3.0, 0.901226, 1021.8817, 158634.2),
    (_ring_rocket("TANK_ROCKOMAX16", "ENG_SKIPPER"), 0.5, 0.901254, 170.3111, 27260.5),
    (_ring_rocket("TANK_ROCKOMAX16", "ENG_SKIPPER"), 1.2, 0.901254, 408.7465, 555042.8),
    (_ring_rocket("TANK_S3_3600", "ENG_RHINO"), 0.5, 0.901281, 170.3084, 56012.0),
    (_ring_rocket("TANK_S3_3600", "ENG_RHINO"), 1.2, 0.901281, 408.7402, 953982.0),
]


@pytest.mark.parametrize(("rocket", "mach", "rho", "speed", "drag"), GAME_RING)
def test_stack_ring_drag_matches_the_game(rocket, mach, rho, speed, drag) -> None:
    """A 1.875 m (size1p5) tank shows only a fifth of the ring in KSP, 2.5/3.75 m tanks all of it:
    without that the FL-TX440 craft drags 1.4x (subsonic) to 4.7x (Mach 3) what the game says."""
    _, sim_drag = sim_lift_drag(rocket, 0.0, mach, rho, speed)
    assert sim_drag == pytest.approx(drag, rel=0.2)
