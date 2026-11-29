"""Open-loop control programs: fly the same pitch/heading/throttle timeline in the sim and in KSP.

A *program* is a time-tagged list of controls measured from liftoff (the first stage ignition):
``{"t": s, "pitch_deg": ..., "heading_deg": ..., "throttle": 0..1}``, pitch above the local
horizon and heading clockwise from north, as on KSP's navball. Staging is not part of the
program: like the game test runner, the sim stages when the active stage burns out.

* `record_program(mission, rocket, plan)` flies the normal autopilot and returns what it did as
  a program (the attitude actually held each step, plus the throttle).
* `fly_program(rocket, program, attitude=...)` flies a program and returns frame-independent
  samples (altitude, radial / horizontal / surface speed, downrange, mass, thrust, Ap, Pe,
  inclination, ...) comparable with a kRPC log of the same program flown in the game.
  ``attitude="track"`` turns the ship toward each commanded direction at the sim's slew rate
  (same input as the game's autopilot gets); ``attitude="exact"`` points it exactly as the
  program says (used with the attitude the game actually held, to compare physics alone).
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

from simulator.atmosphere import kerbin_air
from simulator.constants import KERBIN_CONSTANTS, SIM_PARAMS
from simulator.kerbin_sim import _Abort, _Flight
from simulator.mission import parse_flight_plan, parse_mission
from simulator.orbit import (
    R_KERBIN,
    direction_from_pitch_heading,
    launch_site_state,
    orbital_elements,
    pitch_heading_of,
    surface_velocity,
    v_cross,
    v_dot,
    v_norm,
)
from simulator.vehicle import Vehicle

# Placeholder mission/plan for _Flight when flying a program (no guidance, no constraints).
_MISSION = {"payload": {"mass_t": 0.0}, "milestones": [{"type": "ORBIT", "alt_km": 80}]}
_PLAN = {"launch_azimuth_deg": 90, "gravity_turn_start_m": 1000, "initial_pitch_deg": 10}
HOLD_GAP_S = 2.0  # between samples further apart than this, hold instead of interpolating


class Program:
    """Piecewise control timeline: linear in pitch/heading, sample-and-hold throttle."""

    def __init__(self, controls: Sequence[Mapping[str, float]]) -> None:
        if not controls:
            raise ValueError("empty control program")
        self.c = sorted(
            (
                (
                    float(x["t"]),
                    float(x["pitch_deg"]),
                    float(x["heading_deg"]) % 360.0,
                    min(1.0, max(0.0, float(x["throttle"]))),
                )
                for x in controls
            ),
            key=lambda row: row[0],
        )
        self._i = 0

    @property
    def t_end(self) -> float:
        return self.c[-1][0]

    def at(self, t: float) -> tuple[float, float, float]:
        """(pitch_deg, heading_deg, throttle) at time t."""
        c = self.c
        i = self._i if self._i < len(c) and c[self._i][0] <= t else 0
        while i + 1 < len(c) and c[i + 1][0] <= t:
            i += 1
        self._i = i
        t0, p0, h0, u0 = c[i]
        if t <= t0 or i + 1 >= len(c) or c[i + 1][0] - t0 > HOLD_GAP_S:
            return p0, h0, u0
        t1, p1, h1, _ = c[i + 1]
        f = (t - t0) / (t1 - t0)
        dh = (h1 - h0 + 180.0) % 360.0 - 180.0  # shortest way round
        return p0 + f * (p1 - p0), (h0 + f * dh) % 360.0, u0

    def next_time_after(self, t: float) -> float | None:
        """Timestamp of the first control after t (integration steps end there)."""
        c = self.c
        i = self._i if self._i < len(c) and c[self._i][0] <= t else 0
        while i < len(c) and c[i][0] <= t:
            i += 1
        return c[i][0] if i < len(c) else None

    def next_burn_after(self, t: float) -> float | None:
        """Time of the first control with throttle > 0 after t (for warping in the game)."""
        for row in self.c:
            if row[0] > t and row[3] > 0.0:
                return row[0]
        return None


def record_program(
    mission: Mapping[str, Any], rocket: Any, plan: Mapping[str, Any], *, min_dt: float = 0.2
) -> dict:
    """Fly the sim's own autopilot and return its control program and result.

    Each integration step logs (t, pitch, heading of the attitude it held, liquid throttle);
    samples closer than `min_dt` are merged unless the throttle changed.
    """
    from simulator.kerbin_sim import simulate_mission

    controls: list[dict] = []
    original = _Flight._step

    def recording_step(self, cmd, throttle, **kw):
        t, r = self.t, self.r
        out = original(self, cmd, throttle, **kw)
        pitch, heading = pitch_heading_of(r, self.att)
        u = throttle if self.veh.active else 0.0
        last = controls[-1] if controls else None
        if last is None or t - last["t"] >= min_dt - 1e-9 or u != last["throttle"]:
            controls.append(
                {"t": round(t, 4), "pitch_deg": pitch, "heading_deg": heading, "throttle": u}
            )
        return out

    _Flight._step = recording_step
    try:
        result = simulate_mission(mission, rocket, plan)
    finally:
        _Flight._step = original
    if controls:  # engines off once the autopilot is done (the program holds its last entry)
        last = controls[-1]
        controls.append(
            {**last, "t": round(max(result.flight_time_s, last["t"]), 4), "throttle": 0.0}
        )
    return {"controls": controls, "result": result}


def _sample(fl: _Flight, r0, throttle: float) -> dict:
    r, v = fl.r, fl.v
    rn = v_norm(r)
    alt = rn - R_KERBIN
    vs = surface_velocity(r, v)
    srf = v_norm(vs)
    rho, sound = fl.air.density_and_sound(alt)
    el = orbital_elements(r, v)
    thrust = fl.veh.propulsion(fl.air.pressure_atm(alt), throttle)[0] if fl.veh.active else 0.0
    pitch, heading = pitch_heading_of(r, fl.att)
    cos_dr = v_dot(r, r0) / (rn * v_norm(r0))
    return {
        "t": round(fl.t, 3),
        "alt_m": alt,
        "speed_ms": v_norm(v),
        "v_radial_ms": v_dot(v, r) / rn,
        "v_horizontal_ms": v_norm(v_cross(r, v)) / rn,
        "srf_speed_ms": srf,
        "downrange_km": math.acos(max(-1.0, min(1.0, cos_dr))) * R_KERBIN / 1000.0,
        "mass_t": fl.veh.mass_t,
        "thrust_kn": thrust,
        "throttle": throttle,
        "pitch_deg": pitch,
        "heading_deg": heading,
        "q_pa": 0.5 * rho * srf * srf,
        "mach": srf / sound if sound > 0 else 0.0,
        "rho": rho,
        "ap_m": el.ap_alt_m if math.isfinite(el.ap_alt_m) else None,
        "pe_m": el.pe_alt_m,
        "inc_deg": el.inc_deg,
        "stage": fl.veh.active_stage_number if fl.veh.active else None,
    }


def fly_program(
    rocket: Any,
    program: Sequence[Mapping[str, float]] | Program,
    *,
    attitude: str = "track",
    t_end: float | None = None,
    sample_dt: float = 0.5,
    dt: float | None = None,
    launch_alt_m: float | None = None,
    hour_angle_deg: float | None = None,
    temp_offset_k: float | None = None,
) -> dict:
    """Fly `program` open loop; returns {"samples": [...], "events": [...], "end": reason}.

    Flight checks that end a real flight (flip, roll spin, loss of control, ground impact) stop
    the replay and are reported as the end reason; running out of propellant does not.
    Every integration step ends at the next control timestamp, so throttle changes (ignition,
    cutoff) happen exactly when the program says. Steps are `dt` (default DT_S) long, or
    COAST_DT_MULT times that when coasting above the atmosphere. `launch_alt_m` starts the
    vehicle at that pad altitude (e.g. the game rocket's measured centre of mass) instead of the
    launch-site default. `hour_angle_deg` (sun at the pad, 0 = noon) or `temp_offset_k` (pad air
    temperature above the USSA base) set the game's air for that launch time; default: daily mean.
    """
    if attitude not in ("track", "exact"):
        raise ValueError("attitude must be 'track' or 'exact'")
    prog = program if isinstance(program, Program) else Program(program)
    t_stop = prog.t_end if t_end is None else t_end
    mission = parse_mission(_MISSION)
    base_dt = dt or SIM_PARAMS["DT_S"]
    atm = KERBIN_CONSTANTS["ATM_HEIGHT_M"]
    fl = _Flight(
        Vehicle.from_rocket_json(rocket),
        parse_flight_plan(_PLAN, mission),
        mission,
        base_dt,
        False,
        kerbin_air(hour_angle_deg, temp_offset_k),
    )
    if launch_alt_m is not None:
        fl.r, fl.v = launch_site_state(alt_m=launch_alt_m)
    r0 = fl.r
    samples: list[dict] = []
    end = "program end"
    next_sample = 0.0
    try:
        fl._launch_checks()
        while fl.t < t_stop:
            pitch, heading, throttle = prog.at(fl.t)
            cmd = direction_from_pitch_heading(fl.r, pitch, heading)
            if attitude == "exact":
                fl._set_att(cmd)
            if fl.t >= next_sample - 1e-9:
                samples.append(_sample(fl, r0, throttle))
                next_sample = fl.t + sample_dt
            coast = throttle == 0.0 and fl.alt >= atm
            h = base_dt * (SIM_PARAMS["COAST_DT_MULT"] if coast else 1.0)
            t_next = prog.next_time_after(fl.t)
            if t_next is not None:
                h = min(h, t_next - fl.t)
            fl.dt = max(1e-4, min(h, t_stop - fl.t))  # `fine` steps are exactly fl.dt long
            try:
                fl._step(None if attitude == "exact" else cmd, throttle, fine=True)
            except _Abort as abort:
                if abort.code != "ERR_DV_SHORT":  # out of propellant: keep coasting
                    raise
    except _Abort as abort:
        end = f"{abort.code}: {abort.detail}"
        fl.event("FAIL", end)
    samples.append(_sample(fl, r0, prog.at(fl.t)[2]))
    events = [{"t": e.t, "kind": e.kind, "alt_m": e.alt_m, "message": e.message} for e in fl.events]
    return {"samples": samples, "events": events, "end": end, "launch_twr": fl.launch_twr}
