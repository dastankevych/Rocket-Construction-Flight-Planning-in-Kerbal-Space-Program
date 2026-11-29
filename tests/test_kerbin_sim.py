"""Tests for the kerbin_sim 3D flight simulator (roadmap stage A, AGENTS.md section 3).

The reference rocket is the docs/00 + docs/04 example (FL-T400 + Terrier over FL-T800 + Swivel +
4 fins, 1.2 t payload, 85 km / 10 deg orbit). Its plan uses a KSP 1.x-realistic gravity turn
(1 km, 16 deg kick): the docs' 7.5 km / 9 deg turn is far too late for KSP 1.x aerodynamics and
correctly runs out of delta-v (see `test_docs_late_gravity_turn_is_too_steep`).
Every sabotaged variant below was checked to fail with exactly its intended error code.
"""

from __future__ import annotations

import copy
import math
from pathlib import Path

import pytest

from simulator.aero import (
    DRAG_CD,
    DRAG_CD_POWER,
    MULTIPLIER,
    TAIL,
    TIP,
    FloatCurve,
    area_drag,
    face_cd,
    face_sum_table,
    pseudo_reynolds_multiplier,
    reference_area_drag,
)
from simulator.atmosphere import (
    _BASES,
    density,
    kerbin_pressure_temperature,
    pressure_atm,
    pressure_pa,
    speed_of_sound,
    temperature_k,
)
from simulator.constants import (
    ERROR_CODES,
    KERBIN_ATMOSPHERE,
    KERBIN_CONSTANTS,
    KSC_LAUNCH_SITE,
    KSP_DRAG_CURVES,
    KSP_DRAG_GLOBALS,
    SIM_ERROR_CODES,
    SIM_EXTRA_ERROR_CODES,
    SIM_PARAMS,
    USSA1976_LAYERS,
)
from simulator.kerbin_sim import format_flight_log, simulate_mission
from simulator.mission import DesignError, parse_mission
from simulator.orbit import (
    MU,
    R_KERBIN,
    circular_speed,
    launch_azimuth_for_inclination,
    orbital_elements,
    propagate_kepler,
    time_to_apoapsis,
    v_dot,
    v_norm,
)
from simulator.parts import KSP_DRAG_CUBES, KSP_NODE_SIZE, KSP_PARTS_CATALOG, get_part_spec
from simulator.vehicle import EngineGroup, Vehicle

# --------------------------------------------------------------------------- fixtures
STAGE2 = ["PAYLOAD_1.2T", "TANK_FLT400", "ENG_TERRIER"]
STAGE1 = ["DECOUPLER", "TANK_FLT800", "ENG_SWIVEL", "FINS_BASIC", "SYM_X4"]

MISSION = {
    "payload": {"mass_t": 1.2, "crew": 1},
    "milestones": [{"type": "ORBIT", "body": "KERBIN", "alt_km": 85, "inc_deg": 10.0}],
    "constraints": {"max_budget": 12000, "max_start_mass_t": 24.0},
}
PLAN = {
    "launch_azimuth_deg": 80,  # docs formula: asin(cos(10 deg)) -- an inertial azimuth
    "gravity_turn_start_m": 1000,
    "initial_pitch_deg": 16,
    "max_q_throttle_pct": 75,
    "milestone_burns": [
        {
            "milestone_idx": 0,
            "trigger": "AT_APOAPSIS",
            "attitude": "PROGRADE",
            "throttle_pct": 100,
            "action": "CIRCULARIZE",
            "target_pe_km": 85,
        }
    ],
}


def rocket(stage1: list[str] = STAGE1, stage2: list[str] = STAGE2) -> dict:
    return {
        "stages_top_down": [
            {"stage": 2, "role": "orbital_insertion", "parts": list(stage2)},
            {"stage": 1, "role": "booster_ascent", "parts": list(stage1)},
        ]
    }


def mission(**overrides) -> dict:
    m = copy.deepcopy(MISSION)
    for key, val in overrides.items():
        if key in ("max_budget", "max_start_mass_t"):
            if val is None:
                m["constraints"].pop(key, None)
            else:
                m["constraints"][key] = val
        elif key in ("alt_km", "inc_deg"):
            m["milestones"][0][key] = val
        elif key == "available_parts":
            m["available_parts"] = val
        else:
            raise KeyError(key)
    return m


def plan(**overrides) -> dict:
    p = copy.deepcopy(PLAN)
    p.update(overrides)
    return p


@pytest.fixture(scope="module")
def reference_result():
    return simulate_mission(MISSION, rocket(), PLAN)


# ----------------------------------------------------------------- physics building blocks
def test_circular_orbit_elements_match_reference_constant() -> None:
    r = (R_KERBIN + 80_000.0, 0.0, 0.0)
    v_circ = circular_speed(R_KERBIN + 80_000.0)
    assert v_circ == pytest.approx(KERBIN_CONSTANTS["ORBIT_VEL_80K_MS"], abs=0.1)
    el = orbital_elements(r, (0.0, v_circ, 0.0))
    assert el.ecc == pytest.approx(0.0, abs=1e-9)
    assert el.ap_alt_m == pytest.approx(80_000.0, abs=1.0)
    assert el.pe_alt_m == pytest.approx(80_000.0, abs=1.0)
    assert el.inc_deg == pytest.approx(0.0, abs=1e-9)
    assert el.is_stable()


def test_kepler_propagation_closes_orbit_and_finds_apoapsis() -> None:
    r0 = (R_KERBIN + 75_000.0, 0.0, 0.0)
    v0 = (0.0, 2_350.0, 300.0)  # inclined ellipse
    el = orbital_elements(r0, v0)
    r1, v1 = propagate_kepler(r0, v0, el.period_s)
    assert v_norm((r1[0] - r0[0], r1[1] - r0[1], r1[2] - r0[2])) < 1.0
    assert v_norm((v1[0] - v0[0], v1[1] - v0[1], v1[2] - v0[2])) < 1e-3

    t_ap = time_to_apoapsis(r0, v0)
    r_ap, v_ap = propagate_kepler(r0, v0, t_ap)
    assert v_norm(r_ap) - R_KERBIN == pytest.approx(el.ap_alt_m, abs=1.0)
    assert abs(v_dot(r_ap, v_ap)) / (v_norm(r_ap) * v_norm(v_ap)) < 1e-6  # flight-path angle 0
    # Energy is conserved by the analytic warp.
    energy = lambda r, v: 0.5 * v_dot(v, v) - MU / v_norm(r)
    assert energy(r_ap, v_ap) == pytest.approx(energy(r0, v0), rel=1e-9)


def test_atmosphere_is_ksp_ussa1976_scaled_by_0_8() -> None:
    # USSA 1976 layer base pressures come out of the layer equations exactly.
    expected_bases = [101_325.0, 22_632.06, 5_474.889, 868.0187, 110.9063, 66.93887, 3.956420]
    assert [b[3] for b in _BASES] == pytest.approx(expected_bases, rel=1e-5)
    # KSP wiki anchors: sea level 101 325 Pa / 288.15 K / 1.225 kg/m^3, minimum 186.95 K.
    assert density(0.0) == pytest.approx(KERBIN_CONSTANTS["RHO_0"], rel=1e-4)
    assert temperature_k(0.0) == pytest.approx(288.15)
    assert temperature_k(69_000.0) == pytest.approx(186.95, abs=0.01)
    assert speed_of_sound(0.0) == pytest.approx(340.3, abs=0.1)
    # Tropopause: Earth 11 km geopotential -> Kerbin ~8.8 km; cold air is denser than the
    # exponential approximation even though pressure is close.
    assert temperature_k(10_000.0) == pytest.approx(216.65, abs=0.01)
    assert speed_of_sound(10_000.0) == pytest.approx(295.1, abs=0.1)
    assert pressure_pa(2_500.0) == pytest.approx(69_015.0, rel=1e-3)
    rho0, scale_h = KERBIN_CONSTANTS["RHO_0"], KERBIN_CONSTANTS["SCALE_HEIGHT_M"]
    expo_10km = rho0 * math.exp(-10_000.0 / scale_h)
    assert density(10_000.0) / expo_10km == pytest.approx(1.40, abs=0.02)
    for h in (5_000.0, 10_000.0, 20_000.0, 40_000.0):  # pressure within ~10% of the exponential
        assert pressure_pa(h) / (101_325.0 * math.exp(-h / 5_600.0)) == pytest.approx(1.0, abs=0.12)
    # The tabulated lookup matches the exact equations.
    for h in (123.0, 7_777.0, 33_333.0, 61_234.0):
        p, t = kerbin_pressure_temperature(h)
        assert pressure_pa(h) == pytest.approx(p, rel=1e-4)
        assert temperature_k(h) == pytest.approx(t, rel=1e-4)
    assert density(70_000.0) == 0.0
    assert pressure_atm(0.0) == pytest.approx(1.0)
    assert pressure_atm(80_000.0) == 0.0


def test_stock_drag_curves_reproduce_physics_cfg_keys() -> None:
    for name, keys in KSP_DRAG_CURVES.items():
        curve = FloatCurve(keys)
        for t, value, *_ in keys:
            assert curve.evaluate(t) == pytest.approx(value, abs=1e-9), (name, t)
    # KSP 1.12.5 shapes: tip drag rises transonic, base drag collapses supersonic, and the Cd
    # power turns pointed faces nearly drag-free at high Mach.
    assert TIP.evaluate(1.1) == pytest.approx(2.83) and TIP.evaluate(8.0) == pytest.approx(4.0)
    assert MULTIPLIER.evaluate(0.5) == 0.5 and MULTIPLIER.evaluate(1.1) == pytest.approx(1.3)
    assert TAIL.evaluate(3.0) < 0.25
    assert DRAG_CD_POWER.evaluate(0.0) == 1.0 and DRAG_CD_POWER.evaluate(6.0) == 3.0
    assert DRAG_CD.evaluate(1.0) == pytest.approx(1.0)
    assert face_cd(0.32, 2.0) < 0.01  # pointed nose cone face
    assert face_cd(0.91, 2.0) > 0.5  # blunt tank top


@pytest.mark.parametrize("aoa", [0.0, 7.0, 35.0, 90.0, 150.0])
@pytest.mark.parametrize("mach", [0.3, 1.05, 3.0, 7.0])
def test_tabulated_drag_matches_ksp_per_face_sum(aoa: float, mach: float) -> None:
    """aero.area_drag (tabulated group sums) equals KSP's direct per-face sum incl. Cd power."""
    tip_faces = [(1.213, 0.4635), (0.3, 0.95)]
    tail_faces = [(1.213, 0.8416)]
    side_faces = [(2.431 / 4, 0.7695), (4.779 / 4, 0.7737), (0.5039 / 4, 0.9864)]
    a = math.radians(aoa)
    c, s = math.cos(a), math.sin(a)
    faces = [(ar, d, c) for ar, d in tip_faces] + [(ar, d, -c) for ar, d in tail_faces]
    for dot in (s, -s, 0.0, 0.0):
        faces += [(ar, d, dot) for ar, d in side_faces]
    direct = reference_area_drag(faces, mach)
    tables = (face_sum_table(tip_faces), face_sum_table(tail_faces), face_sum_table(side_faces))
    assert area_drag(mach, c, s, *tables) == pytest.approx(direct, rel=3e-3)


def test_drag_follows_ksp_shape_rules() -> None:
    def cda(vehicle: Vehicle, mach: float, aoa: float = 0.0) -> float:
        a = math.radians(aoa)
        return area_drag(mach, math.cos(a), math.sin(a), *vehicle.drag_tables())

    pod_topped = Vehicle.from_rocket_json(rocket())
    blunt = Vehicle.from_rocket_json(
        {"stages_top_down": [{"parts": ["TANK_FLT400", "ENG_SWIVEL"]}]}
    )
    # A blunt (tank) top has the transonic drag peak; a pointed (pod) top loses drag supersonic.
    assert cda(blunt, 1.1) > 1.5 * cda(blunt, 0.5)
    assert cda(pod_topped, 2.0) < 0.5 * cda(pod_topped, 0.5)
    assert cda(pod_topped, 2.0) < 0.3 * cda(blunt, 2.0)
    # Angle of attack exposes the long side faces.
    assert cda(pod_topped, 0.5, aoa=10.0) > 1.5 * cda(pod_topped, 0.5)
    # A nose cone on a tank-topped rocket beats the blunt top at every Mach number.
    nosed = Vehicle.from_rocket_json(
        {"stages_top_down": [{"parts": ["TANK_FLT400", "NOSECONE_AERO", "ENG_SWIVEL"]}]}
    )
    assert nosed.stages[0].axial[0][0] == "NOSECONE_AERO"  # moved to the top of its stage
    for mach in (0.5, 1.1, 3.0):
        assert cda(nosed, mach) < cda(blunt, mach)
    # Payloads above an engine get its shrouded cube; the bottom engine stays clean.
    assert pseudo_reynolds_multiplier(1e-3) > 2.0
    assert pseudo_reynolds_multiplier(200.0) == pytest.approx(0.82, abs=0.01)


def test_mixed_diameter_stack_pays_for_exposed_ring() -> None:
    narrow_on_wide = Vehicle.from_rocket_json(
        {
            "stages_top_down": [
                {"parts": ["PAYLOAD_1.2T", "TANK_FLT400", "ENG_TERRIER"]},
                {"parts": ["DECOUPLER", "TANK_JUMBO64", "ENG_SKIPPER"]},
            ]
        }
    )
    wide_only = Vehicle.from_rocket_json(
        {"stages_top_down": [{"parts": ["PAYLOAD_1.2T", "TANK_JUMBO64", "ENG_SKIPPER"]}]}
    )
    ring = area_drag(0.5, 1.0, 0.0, *narrow_on_wide.drag_tables())
    assert ring > area_drag(0.5, 1.0, 0.0, *wide_only.drag_tables())


@pytest.mark.parametrize(
    ("inc", "expected"),
    [(10.0, 80.0), (45.0, 45.0), (90.0, 0.0), (0.0, 90.0), (170.0, 280.0)],
)
def test_launch_azimuth_follows_docs_formula(inc: float, expected: float) -> None:
    assert launch_azimuth_for_inclination(inc) == pytest.approx(expected, abs=0.05)


def test_engine_model_matches_catalog_at_sea_level_and_vacuum() -> None:
    for token in ("ENG_SWIVEL", "ENG_TERRIER", "ENG_RELIANT", "SRB_HAMMER"):
        spec = get_part_spec(token)
        group = EngineGroup(spec, 2)
        assert group.thrust(1.0) == pytest.approx(2 * spec.thrust_asl, rel=2e-3)
        assert group.thrust(0.0) == pytest.approx(2 * spec.thrust_vac, rel=1e-9)


def test_srb_ignores_throttle_but_liquid_engine_obeys_it() -> None:
    v = Vehicle.from_rocket_json(
        rocket(["DECOUPLER", "TANK_FLT800", "ENG_SWIVEL", "SRB_HAMMER", "SYM_X2"])
    )
    full, *_ = v.propulsion(1.0, 1.0)
    cut, _, liq_mdot, srb_mdots = v.propulsion(1.0, 0.0)
    assert liq_mdot == 0.0
    assert cut == pytest.approx(2 * get_part_spec("SRB_HAMMER").thrust_asl, rel=2e-3)
    assert full > cut
    assert all(m > 0.0 for m in srb_mdots)


def test_staging_drops_spent_stage_only_with_decoupler() -> None:
    with_dec = Vehicle.from_rocket_json(rocket())
    no_dec = Vehicle.from_rocket_json(rocket(["TANK_FLT800", "ENG_SWIVEL", "FINS_BASIC", "SYM_X4"]))
    for v in (with_dec, no_dec):
        _, _, liq, srb = v.propulsion(1.0, 1.0)
        v.burn(v.time_to_flameout(liq, srb), liq, srb)
        events = v.stage_if_spent()
        assert len(events) == 1 and v.active_stage_number == 2
    assert with_dec.mass_t == pytest.approx(3.95)  # booster jettisoned
    assert no_dec.mass_t == pytest.approx(3.95 + 0.5 + 1.5 + 0.04)  # empty tank+engine+fins kept


# --------------------------------------------------------------------- reference flight
def test_reference_rocket_reaches_85km_orbit(reference_result) -> None:
    res = reference_result
    assert res.success, res.error_detail
    assert res.status == "ORBIT" and res.error_code is None and res.violations == ()
    assert res.orbit.ap_alt_m == pytest.approx(85_000.0, abs=1_500.0)
    assert res.orbit.pe_alt_m == pytest.approx(85_000.0, abs=1_500.0)
    assert res.orbit.inc_deg == pytest.approx(10.0, abs=0.2)
    assert res.max_g < 3.5
    assert res.reached_space
    assert res.launch_twr == pytest.approx(1.7, abs=0.05)
    assert res.cost == 3190 and res.start_mass_t == pytest.approx(10.03)
    kinds = [e.kind for e in res.events]
    for kind in (
        "LIFTOFF",
        "GRAVITY_TURN",
        "MAX_Q",
        "STAGE_SEP",
        "MECO",
        "ATMO_EXIT",
        "TIME_WARP",
        "BURN_START",
        "ORBIT",
    ):
        assert kind in kinds, kind
    assert 10_000.0 < res.max_q_pa < 35_000.0  # lift deepens the turn: ~31 kPa


def test_reference_flight_log_is_event_driven(reference_result) -> None:
    log = format_flight_log(reference_result)
    assert "[TIME WARP]" in log and "[STAGE_SEP]" in log and "[MECO]" in log
    assert log.strip().endswith("STATUS: ORBIT_SUCCESS.")
    # Dense telemetry during powered flight, but the vacuum coast is a single warp line.
    assert 20 < len(reference_result.telemetry) < 120


def test_simulation_is_deterministic(reference_result) -> None:
    again = simulate_mission(MISSION, rocket(), PLAN)
    assert again.orbit == reference_result.orbit
    assert again.flight_time_s == reference_result.flight_time_s


def test_result_is_stable_under_smaller_time_step(reference_result) -> None:
    fine = simulate_mission(MISSION, rocket(), PLAN, dt=0.1)
    assert fine.success
    assert fine.orbit.ap_alt_m == pytest.approx(reference_result.orbit.ap_alt_m, abs=1_000.0)
    assert fine.orbit.inc_deg == pytest.approx(reference_result.orbit.inc_deg, abs=0.1)


@pytest.mark.parametrize(("start_m", "kick", "max_q"), [(1000, 16, 75), (2000, 10, 100)])
def test_adaptive_steps_match_fixed_steps(
    monkeypatch, start_m: float, kick: float, max_q: float
) -> None:
    """Longer thin-air / coast steps are a pure speed-up: same verdict and orbit as fixed DT_S."""
    p = plan(gravity_turn_start_m=start_m, initial_pitch_deg=kick, max_q_throttle_pct=max_q)
    adaptive = simulate_mission(MISSION, rocket(), p, record_telemetry=False)
    monkeypatch.setitem(SIM_PARAMS, "THIN_AIR_DT_MULT", 1.0)
    monkeypatch.setitem(SIM_PARAMS, "COAST_DT_MULT", 1.0)
    fixed = simulate_mission(MISSION, rocket(), p, record_telemetry=False)
    assert adaptive.error_code == fixed.error_code
    # Within integration noise (fixed 0.2 s is not the converged answer either; tolerance 2.5 km).
    assert adaptive.orbit.pe_alt_m == pytest.approx(fixed.orbit.pe_alt_m, abs=750.0)
    assert adaptive.orbit.ap_alt_m == pytest.approx(fixed.orbit.ap_alt_m, abs=750.0)


@pytest.mark.parametrize("inc", [45.0, 90.0])
def test_docs_azimuth_formula_hits_any_inclination(inc: float) -> None:
    res = simulate_mission(
        mission(inc_deg=inc), rocket(), plan(launch_azimuth_deg=launch_azimuth_for_inclination(inc))
    )
    assert res.success, res.error_detail
    assert res.orbit.inc_deg == pytest.approx(inc, abs=0.2)


def test_higher_orbit_target_is_reached() -> None:
    res = simulate_mission(
        mission(alt_km=150),
        rocket(),
        plan(milestone_burns=[{"milestone_idx": 0, "action": "CIRCULARIZE"}]),
    )
    assert res.success, res.error_detail
    assert res.orbit.pe_alt_m == pytest.approx(150_000.0, abs=1_500.0)


def test_finless_rocket_survives_a_gentle_low_q_turn() -> None:
    # Realism check: fins are not magic -- an early, gentle kick keeps q*AoA low enough.
    res = simulate_mission(
        MISSION,
        rocket(["DECOUPLER", "TANK_FLT800", "ENG_SWIVEL"]),
        plan(gravity_turn_start_m=500, initial_pitch_deg=10),
    )
    assert res.success, res.error_detail


# ------------------------------------------------------------ sabotaged designs (ERR_*)
FINLESS_SRB = ["DECOUPLER", "TANK_FLT800", "ENG_SWIVEL", "SRB_HAMMER", "SYM_X2"]


@pytest.mark.xfail(
    strict=True,
    reason="docs/09 section 6.4: KSP flies KSPSIM_SRB_NOFINS to orbit (AoA 10.5 deg at 32.5 kPa, "
    "autopilot error 0.6 deg); the sim's body-lift trim rule, fitted on KSPSIM_REF, still flips it",
)
def test_finless_rocket_with_srbs_holds_its_kick_like_in_ksp() -> None:
    res = simulate_mission(MISSION, rocket(FINLESS_SRB), PLAN)
    assert res.error_code != "ERR_AERO_FLIP"


def test_finless_rocket_holds_a_gentle_kick_on_its_gimbal() -> None:
    # KSPSIM_NOFINS reaches orbit in KSP: at ~10 kPa the gimbal balances the body lift.
    res = simulate_mission(MISSION, rocket(["DECOUPLER", "TANK_FLT800", "ENG_SWIVEL"]), PLAN)
    assert res.success, res.error_detail


def test_fin_pair_cancels_its_roll_torque() -> None:
    # KSPSIM_FINS2 reaches orbit in KSP: two fins 180 deg apart roll in opposite senses.
    fins = ["DECOUPLER", "TANK_FLT800", "ENG_SWIVEL", "FINS_BASIC", "SYM_X2"]
    res = simulate_mission(MISSION, rocket(fins), plan(initial_pitch_deg=22))
    assert res.error_code != "ERR_ROLL_SPIN"


LONE_FIN = ["DECOUPLER", "TANK_FLT800", "ENG_SWIVEL", "FINS_BASIC"]
POLAR = {**MISSION, "milestones": [{**MISSION["milestones"][0], "inc_deg": 90.0}]}


def test_lone_fin_edge_on_to_the_kick_does_not_roll() -> None:
    # KSPSIM_FIN1_HARD in KSP: the fin sits on the west side, the kick goes east (roll < 0.1 deg/s).
    res = simulate_mission(MISSION, rocket(LONE_FIN), plan(initial_pitch_deg=22))
    assert res.error_code != "ERR_ROLL_SPIN", res.error_detail


def test_lone_fin_facing_the_flow_rolls_once_and_settles(monkeypatch) -> None:
    # KSPSIM_FIN1_POLAR in KSP: roll peaks at 52 deg/s for ~0.6 s above 40, the fin turns
    # edge-on downwind and the roll stops; the flight reaches orbit.
    monkeypatch.setitem(SIM_PARAMS, "TELEMETRY_INTERVAL_S", 0.2)
    hard = plan(launch_azimuth_deg=0, initial_pitch_deg=20)
    res = simulate_mission(POLAR, rocket(LONE_FIN), hard)
    assert res.success, res.error_detail
    rolls = [abs(s.roll_rate_dps) for s in res.telemetry]
    assert 40.0 < max(rolls) < 60.0
    assert sum(0.2 for r in rolls if r > 40.0) < SIM_PARAMS["ROLL_SPIN_HOLD_S"]
    assert rolls[-1] < 1.0  # settled
    # The spin detector itself: with no hold time, that transient counts as a spin.
    monkeypatch.setitem(SIM_PARAMS, "ROLL_SPIN_HOLD_S", 0.0)
    assert simulate_mission(POLAR, rocket(LONE_FIN), hard).error_code == "ERR_ROLL_SPIN"


def test_three_symmetric_fins_are_enough() -> None:
    res = simulate_mission(
        MISSION, rocket(["DECOUPLER", "TANK_FLT800", "ENG_SWIVEL", "FINS_BASIC", "SYM_X3"]), PLAN
    )
    assert res.success, res.error_detail


def test_reaction_wheel_holds_the_roll_of_a_lone_fin() -> None:
    lone = ["DECOUPLER", "TANK_FLT800", "ENG_SWIVEL", "REACTION_WHEEL", "FINS_BASIC"]
    res = simulate_mission(POLAR, rocket(lone), plan(launch_azimuth_deg=0, initial_pitch_deg=22))
    assert res.error_code != "ERR_ROLL_SPIN"


def test_peak_g_is_measured_but_never_ends_a_flight() -> None:
    # KSP has no G-limit: a legacy "max_g" constraint is ignored, peak G is only reported.
    legacy = copy.deepcopy(MISSION)
    legacy["constraints"]["max_g"] = 1.0
    res = simulate_mission(legacy, rocket(), PLAN)
    assert res.success and res.violations == () and res.max_g > 1.0
    srb = rocket(
        ["DECOUPLER", "TANK_FLT800", "ENG_SWIVEL", "SRB_HAMMER", "SYM_X2", "FINS_BASIC", "SYM_X4"]
    )
    res = simulate_mission(legacy, srb, PLAN)
    assert res.error_code != "ERR_G_LIMIT" and "ERR_G_LIMIT" not in res.violations
    assert res.max_g > 3.0


@pytest.mark.parametrize("target_inc", [10.0, 45.0])
def test_wrong_azimuth_misses_inclination(target_inc: float) -> None:
    res = simulate_mission(mission(inc_deg=target_inc), rocket(), plan(launch_azimuth_deg=90))
    assert res.status == "ORBIT_MISMATCH"
    assert res.error_code == "ERR_INC_MISMATCH"
    assert res.orbit.is_stable() and res.orbit.inc_deg < 1.0


def test_engine_without_gimbal_and_no_wheel_has_no_control() -> None:
    reliant = ["DECOUPLER", "TANK_FLT800", "ENG_RELIANT", "FINS_BASIC", "SYM_X4"]
    assert simulate_mission(MISSION, rocket(reliant), PLAN).error_code == "ERR_NO_CONTROL"
    res = simulate_mission(MISSION, rocket([*reliant, "REACTION_WHEEL"]), PLAN)
    assert res.success, res.error_detail


def test_underpowered_booster_cannot_leave_pad() -> None:
    res = simulate_mission(
        MISSION, rocket(["DECOUPLER", "TANK_FLT800", "ENG_TERRIER", "FINS_BASIC", "SYM_X4"]), PLAN
    )
    assert res.error_code == "ERR_LOW_TWR"
    assert res.launch_twr < 1.0 and res.flight_time_s == 0.0


def test_small_upper_stage_runs_out_of_delta_v() -> None:
    res = simulate_mission(
        MISSION, rocket(stage2=["PAYLOAD_1.2T", "TANK_FLT100", "ENG_TERRIER"]), PLAN
    )
    assert res.error_code == "ERR_DV_SHORT"
    assert res.dv_remaining_vac_ms == 0.0


def test_missing_decoupler_drags_dead_stage_and_fails() -> None:
    res = simulate_mission(
        MISSION, rocket(["TANK_FLT800", "ENG_SWIVEL", "FINS_BASIC", "SYM_X4"]), PLAN
    )
    assert "STAGE_NO_SEP" in [e.kind for e in res.events]
    assert res.error_code == "ERR_DV_SHORT"


def test_plan_without_circularization_ends_suborbital() -> None:
    res = simulate_mission(MISSION, rocket(), plan(milestone_burns=[]))
    assert res.error_code == "ERR_CRASH"
    assert not res.orbit.is_stable()


def test_docs_late_gravity_turn_is_too_steep() -> None:
    # 9 deg at 7.5 km leaves the stack near-vertical: realistic KSP 1.x outcome is running dry.
    steep = plan(gravity_turn_start_m=7500, initial_pitch_deg=9)
    res = simulate_mission(MISSION, rocket(), steep)
    # It burns (almost) everything and still ends below 70 km: dry or never circularized.
    assert not res.success and res.error_code in ("ERR_DV_SHORT", "ERR_CRASH")
    assert res.orbit.pe_alt_m < 70_000.0 and res.dv_remaining_vac_ms < 50.0
    # The pod-topped booster burns out near F/m_dry = 3.6 g, as the static G_max formula predicts.
    assert res.max_g == pytest.approx(3.6, abs=0.15)


# ------------------------------------------------------------ constraints & validation
def test_budget_and_mass_violations_are_reported_but_flight_still_flown() -> None:
    res = simulate_mission(mission(max_budget=3000, max_start_mass_t=8.0), rocket(), PLAN)
    assert not res.success
    assert res.error_code == "ERR_BUDGET"
    assert set(res.violations) == {"ERR_BUDGET", "ERR_MASS_LIMIT"}
    assert res.status == "ORBIT" and res.orbit.is_stable()


@pytest.mark.parametrize(
    ("m", "r", "p"),
    [
        (
            mission(
                available_parts=[
                    "TANK_FLT400",
                    "TANK_FLT800",
                    "ENG_TERRIER",
                    "FINS_BASIC",
                    "DECOUPLER",
                ]
            ),
            rocket(),
            PLAN,
        ),
        (MISSION, rocket(stage2=["PAYLOAD_1.2T", "TANK_FLT400", "ENG_WARP_DRIVE"]), PLAN),
        (MISSION, rocket(stage2=["TANK_FLT400", "ENG_TERRIER"]), PLAN),  # payload missing
        (
            MISSION,
            rocket(stage2=["PAYLOAD_2.0T", "TANK_FLT400", "ENG_TERRIER"]),
            PLAN,
        ),  # wrong payload
        (
            MISSION,
            rocket(stage1=["PAYLOAD_1.2T", *STAGE1], stage2=["TANK_FLT400", "ENG_TERRIER"]),
            PLAN,
        ),
        (MISSION, rocket(stage1=["SYM_X4", *STAGE1]), PLAN),  # dangling SYM
        (MISSION, rocket(), {k: v for k, v in PLAN.items() if k != "launch_azimuth_deg"}),
        (MISSION, rocket(), plan(milestone_burns=[{"milestone_idx": 3, "action": "CIRCULARIZE"}])),
        (MISSION, {"stages_top_down": []}, PLAN),
    ],
)
def test_invalid_designs_return_invalid_result(m, r, p) -> None:
    res = simulate_mission(m, r, p)
    assert res.status == "INVALID" and res.error_code == "ERR_INVALID_DESIGN"
    assert not res.success and res.error_detail


def test_malformed_mission_is_a_programming_error() -> None:
    with pytest.raises(ValueError):
        parse_mission({"payload": {"mass_t": 1.0}, "milestones": [{"type": "ORBIT", "alt_km": 50}]})
    with pytest.raises(ValueError):
        parse_mission({"payload": {"mass_t": 1.0}, "milestones": []})
    assert not issubclass(ValueError, DesignError)


def test_sim_params_match_reference_doc() -> None:
    """AGENTS.md invariant 2: every simulator number is mirrored in docs/08 section 4."""
    doc = (
        Path(__file__).resolve().parent.parent / "docs" / "08_PARTS_AND_CONSTANTS_REFERENCE.md"
    ).read_text(encoding="utf-8")
    table = doc[doc.index("### 4.3.") : doc.index("### 4.4.")]
    documented: dict[str, float] = {}
    for line in table.splitlines():
        if not line.startswith("| `"):
            continue
        keys_col, values_col = line.split("|")[1:3]
        keys = [k.strip().strip("`") for k in keys_col.split("/")]
        values = [float(v.strip().strip("`").replace(" ", "")) for v in values_col.split("/")]
        documented.update(zip(keys, values))
    assert documented == {k: float(v) for k, v in SIM_PARAMS.items()}
    assert (
        f"`{KSC_LAUNCH_SITE['LATITUDE_DEG']}°`" in doc
        and f"`{KSC_LAUNCH_SITE['ALTITUDE_M']:.0f} м`" in doc
    )
    for code in SIM_EXTRA_ERROR_CODES:
        assert f"`{code}`" in doc
    atmo = doc[doc.index("**Атмосфера (как в KSP 1.x") : doc.index("### 4.2.")]

    def fmt(x: float) -> str:
        return f"{x:,.0f}".replace(",", " ") if x >= 1000 else f"{x:g}"

    for h_b, t_b, lapse in USSA1976_LAYERS:
        assert f"| `{fmt(h_b)}` | `{t_b:g}` |" in atmo, (h_b, t_b)
        assert (f"`{lapse:+g}`" if lapse > 0 else f"`{lapse:g}`") in atmo
    assert f"`{KERBIN_ATMOSPHERE['HEIGHT_SCALE']:g}`" in atmo
    assert "`M = 0.0289644" in atmo and "`R = 8.31432" in atmo and "`γ = 1.4`" in atmo
    cube_doc = doc[doc.index("### 4.7.") :]

    def face(f: tuple[float, float]) -> str:
        return f"{f[0]:g} / {f[1]:g}"

    assert set(KSP_DRAG_CUBES) == set(KSP_PARTS_CATALOG)
    assert set(KSP_NODE_SIZE) == set(KSP_PARTS_CATALOG)
    for line in cube_doc.splitlines():
        if not line.startswith("| `"):
            continue
        token = line.split("|")[1].strip().strip("`")
        if token in KSP_DRAG_CUBES:
            cube = KSP_DRAG_CUBES[token]
            for f in (cube.top, cube.bottom, *cube.sides):
                assert face(f) in line, (token, f)
    drag_doc = doc[doc.index("### 4.6.") : doc.index("### 4.7.")]
    assert f"dragMultiplier = {KSP_DRAG_GLOBALS['DRAG_MULTIPLIER']:g}" in drag_doc
    assert f"dragCubeMultiplier = {KSP_DRAG_GLOBALS['DRAG_CUBE_MULTIPLIER']:g}" in drag_doc
    for name, keys in KSP_DRAG_CURVES.items():
        block = drag_doc[drag_doc.index(name) :]
        for key in keys:
            assert "key = " + " ".join(f"{x:.10g}" for x in key) in block, (name, key)


def test_every_emitted_code_is_known() -> None:
    assert set(ERROR_CODES) <= set(SIM_ERROR_CODES)
    assert not set(SIM_EXTRA_ERROR_CODES) & set(ERROR_CODES)
    cases = [
        (MISSION, rocket(FINLESS_SRB), PLAN),
        (MISSION, rocket(), plan(milestone_burns=[])),
        (mission(inc_deg=45.0), rocket(), plan(launch_azimuth_deg=90)),
    ]
    for m, r, p in cases:
        res = simulate_mission(m, r, p, record_telemetry=False)
        assert res.error_code in SIM_ERROR_CODES
        assert set(res.violations) <= set(SIM_ERROR_CODES)
        assert res.telemetry == []


def test_payload_build_matches_every_payload_token() -> None:
    """Each payload token is buildable in the game at exactly its mass: Mk1 pod (or RC-001S probe
    under 0.8 t) plus partly filled, flow-locked 1.25 m tanks."""
    from simulator.parts import KSP_PARTS_CATALOG, PAYLOAD_CATALOG, payload_build

    for token, spec in PAYLOAD_CATALOG.items():
        b = payload_build(spec.m_wet)
        assert b.core == ("mk1pod_v2" if spec.m_wet >= 0.8 else "probeStackSmall"), token
        mass = b.core_mass_t + sum(KSP_PARTS_CATALOG[t].m_dry + f for t, f in b.ballast)
        assert abs(mass - spec.m_wet) < 1e-9, token
        for t, fuel in b.ballast:
            assert 0.0 <= fuel <= KSP_PARTS_CATALOG[t].fuel_mass + 1e-9, token


def test_designs_the_game_cannot_build_are_invalid() -> None:
    for stage1 in (
        ["DECOUPLER", "TANK_FLT800", "SYM_X2", "ENG_SWIVEL"],  # side-by-side tanks
        ["DECOUPLER", "TANK_FLT800", "ENG_SWIVEL", "SRB_HAMMER"],  # lone off-axis SRB
        ["DECOUPLER", "TANK_FLT800", "ENG_SWIVEL", "NOSECONE_AERO"],  # cone inside the stack
        ["DECOUPLER", "ENG_SWIVEL", "FINS_BASIC", "SYM_X4"],  # fins with nothing to hold them
    ):
        result = simulate_mission(MISSION, rocket(stage1=stage1), PLAN)
        assert result.error_code == "ERR_INVALID_DESIGN", stage1


# ------------------------------------------------------------- the 238-part catalog in flight
def _fleet_module():
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts" / "ksp_calibration"))
    import test_fleet

    return test_fleet


@pytest.mark.parametrize("name", sorted(_fleet_module().ZOO_EXPANDED))
def test_expanded_zoo_rockets_reach_orbit(name: str) -> None:
    """One rocket per catalog family (scripts/ksp_calibration/test_fleet.py ZOO_EXPANDED)."""
    _desc, rocket_json, plan_json, mission_json, _ = _fleet_module().ZOO_EXPANDED[name]
    res = simulate_mission(mission_json, rocket_json, plan_json, record_telemetry=False)
    assert res.success, (name, res.error_code, res.error_detail)


@pytest.mark.parametrize("engine", ["ENG_NERV", "ENG_DAWN"])
def test_engine_on_the_wrong_propellant_never_ignites(engine: str) -> None:
    # LV-N burns LiquidFuel only, Dawn XenonGas: an LFO tank feeds neither (as in KSP).
    wrong = Vehicle.from_rocket_json(rocket(stage2=["PAYLOAD_1.0T", "TANK_FLT400", engine]))
    assert not wrong.stages[0].liquid_can_fire
    own = {"ENG_NERV": "TANK_LF_MK1", "ENG_DAWN": "TANK_PBX150"}[engine]
    right = Vehicle.from_rocket_json(rocket(stage2=["PAYLOAD_1.0T", own, engine]))
    assert right.stages[0].liquid_can_fire


def test_twin_boar_carries_its_tank_and_sits_at_the_bottom() -> None:
    v = Vehicle.from_rocket_json(rocket(stage1=["DECOUPLER_2M", "ENG_TWINBOAR"]))
    boar = KSP_PARTS_CATALOG["ENG_TWINBOAR"]
    assert v.stages[1].propellant_pools["LFO"] == pytest.approx(boar.fuel_mass)  # integral tank
    assert boar.attach_mode == "bottom_only"
    upper = {"stages_top_down": [{"parts": ["PAYLOAD_1.0T", "ENG_TWINBOAR"]}, {"parts": STAGE1}]}
    with pytest.raises(DesignError, match="bottom"):
        Vehicle.from_rocket_json(upper)


def test_rcs_blocks_give_no_wheel_torque_unlike_reaction_wheels() -> None:
    def authority(parts: list[str]) -> float:
        v = Vehicle.from_rocket_json(rocket(stage1=STAGE1, stage2=parts))
        return v.control_side_force_kN(0.0, 0.0)  # throttle 0: no gimbal, wheels only

    base = authority(STAGE2)
    assert authority([*STAGE2, "RCS_BLOCK_RV105", "SYM_X4"]) == pytest.approx(base)
    lever = SIM_PARAMS["CONTROL_LEVER_M"]
    for wheel, torque in (("REACTION_WHEEL_1M", 15.0), ("REACTION_WHEEL_2M", 30.0)):
        assert KSP_PARTS_CATALOG[wheel].wheel_torque_knm == torque
        with_wheel = authority([STAGE2[0], wheel, *STAGE2[1:]])
        assert with_wheel - base == pytest.approx(torque / lever)


def test_control_fins_steer_an_engine_without_gimbal() -> None:
    # A Kickback core has no gimbal; Basic fins only stabilize, AV-R8 surfaces also steer.
    def core(fin: str) -> list[str]:
        return ["DECOUPLER", "SRB_KICKBACK", fin, "SYM_X4"]

    fixed = Vehicle.from_rocket_json(rocket(stage1=core("FINS_BASIC")))
    steer = Vehicle.from_rocket_json(rocket(stage1=core("FINS_AVR8")))
    assert not fixed.has_pitch_authority(0.5, 1.0, q=10_000.0, mach=0.5)
    assert steer.has_pitch_authority(0.5, 1.0, q=10_000.0, mach=0.5)
    assert not steer.has_pitch_authority(0.5, 1.0, q=0.0, mach=0.0)  # no air, no steering
    free = mission(max_budget=None, max_start_mass_t=None)
    res = simulate_mission(free, rocket(stage1=core("FINS_BASIC")), PLAN, record_telemetry=False)
    assert res.error_code == "ERR_NO_CONTROL"


def test_aerospike_follows_its_five_key_curve() -> None:
    dart = KSP_PARTS_CATALOG["ENG_DART"]
    assert len(dart.isp_curve) == 5
    for p_atm, isp in ((0.0, 340.0), (1.0, 290.0), (5.0, 230.0), (10.0, 170.0)):
        assert dart.isp_at(p_atm) == pytest.approx(isp)
    assert 290.0 < dart.isp_at(0.5) < 340.0  # Hermite between the keys, monotone here


def test_every_engine_reaches_zero_isp_above_one_atmosphere() -> None:
    engines = [s for s in KSP_PARTS_CATALOG.values() if s.category in ("liquid_engine", "srb")]
    assert len(engines) == 37
    for spec in engines:
        assert spec.isp_zero_atm > 1.0, spec.token
        assert spec.isp_at(spec.isp_zero_atm + 0.5) == pytest.approx(0.001), spec.token
