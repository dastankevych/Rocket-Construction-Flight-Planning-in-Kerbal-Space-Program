"""Open-loop control programs (simulator.replay): the bridge for game-vs-sim comparisons."""

from __future__ import annotations

import pytest

from simulator.replay import Program, fly_program, record_program

ROCKET = {
    "stages_top_down": [
        {"parts": ["PAYLOAD_0.8T", "TANK_FLT400", "ENG_TERRIER"]},
        {"parts": ["DECOUPLER", "TANK_FLT800", "ENG_SWIVEL", "FINS_BASIC", "SYM_X4"]},
    ]
}
MISSION = {
    "payload": {"mass_t": 0.8},
    "milestones": [{"type": "ORBIT", "body": "KERBIN", "alt_km": 80, "inc_deg": 0}],
}
PLAN = {
    "launch_azimuth_deg": 90,
    "gravity_turn_start_m": 1000,
    "initial_pitch_deg": 14,
    "max_q_throttle_pct": 75,
    "milestone_burns": [{"milestone_idx": 0, "action": "CIRCULARIZE"}],
}


def test_program_interpolates_attitude_and_holds_throttle() -> None:
    prog = Program(
        [
            {"t": 0, "pitch_deg": 90, "heading_deg": 350, "throttle": 1.0},
            {"t": 1, "pitch_deg": 80, "heading_deg": 10, "throttle": 0.5},
            {"t": 10, "pitch_deg": 0, "heading_deg": 90, "throttle": 0.0},
        ]
    )
    pitch, heading, throttle = prog.at(0.5)
    assert pitch == pytest.approx(85.0)
    assert heading == pytest.approx(0.0, abs=1e-9) or heading == pytest.approx(360.0)  # via north
    assert throttle == 1.0  # sample-and-hold
    assert prog.at(5.0) == (80.0, 10.0, 0.5)  # gap > HOLD_GAP_S: hold, don't interpolate
    assert prog.next_time_after(0.5) == 1.0
    assert prog.next_time_after(10.0) is None
    assert prog.next_burn_after(0.0) == 1.0


def test_replaying_the_autopilot_program_reproduces_its_orbit() -> None:
    rec = record_program(MISSION, ROCKET, PLAN)
    orbit = rec["result"].orbit
    assert rec["result"].status == "ORBIT"
    for attitude in ("exact", "track"):
        out = fly_program(
            ROCKET, rec["controls"], attitude=attitude, t_end=rec["controls"][-1]["t"] + 20
        )
        end = out["samples"][-1]
        assert out["end"] == "program end"
        assert end["pe_m"] == pytest.approx(orbit.pe_alt_m, abs=200.0)
        assert end["ap_m"] == pytest.approx(orbit.ap_alt_m, abs=200.0)
        assert end["inc_deg"] == pytest.approx(orbit.inc_deg, abs=0.01)


def test_vertical_program_stages_and_coasts_after_burnout() -> None:
    vertical = [
        {"t": 0, "pitch_deg": 90, "heading_deg": 90, "throttle": 1.0},
        {"t": 200, "pitch_deg": 90, "heading_deg": 90, "throttle": 1.0},
    ]
    out = fly_program(ROCKET, vertical, launch_alt_m=77.0)
    kinds = [e["kind"] for e in out["events"]]
    assert "STAGE_SEP" in kinds and "BURNOUT" in kinds
    assert out["end"] == "program end"  # running dry is not the end of a replay
    assert out["samples"][0]["alt_m"] == pytest.approx(77.0, abs=0.01)
    assert out["samples"][-1]["t"] == pytest.approx(200.0)
    assert out["samples"][-1]["v_radial_ms"] > 0.0  # still climbing after burnout


def test_unstable_program_ends_with_the_flight_check() -> None:
    hard_over = [
        {"t": 0, "pitch_deg": 90, "heading_deg": 90, "throttle": 1.0},
        {"t": 10, "pitch_deg": 0, "heading_deg": 90, "throttle": 1.0},
        {"t": 60, "pitch_deg": 0, "heading_deg": 90, "throttle": 1.0},
    ]
    out = fly_program(ROCKET, hard_over, attitude="exact")
    assert out["end"].startswith("ERR_AERO_FLIP")
