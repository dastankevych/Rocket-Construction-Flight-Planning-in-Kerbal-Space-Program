"""kerbin_sim: fast 3D launch-to-orbit simulator for Kerbin (KSP physics, pure Python).

Flight model
------------
* 3D translational dynamics in the Kerbin-centred inertial frame, RK4, point-mass gravity,
  rotating atmosphere (drag acts on surface-relative velocity, launch gets the 175 m/s spin).
* KSP engine model (fixed mass flow, Isp/thrust on the game's own atmosphereCurve shape), SRBs,
  decoupler staging.
* KSP 1.12 aerodynamics: stock drag cubes and Physics.cfg drag curves; body lift on every part and
  lifting-surface lift/drag on fins (aero.py), checked against the game's own aero model.
* The game's air at the pad: KSP's pressure curve and its sun-warmed temperature
  (atmosphere.kerbin_air; `hour_angle_deg` picks the launch time, default the daily mean).
* Autopilot executes `<flight_plan>` like MechJeb's ascent guidance + node executor:
  - vertical climb, pitch kick of `initial_pitch_deg` at `gravity_turn_start_m`;
  - gravity turn: pitch follows prograde, heading steers into the plane whose inertial azimuth at
    the pad is `launch_azimuth_deg` (so i = acos(cos(lat) * sin(az)); Kerbin's spin is absorbed);
  - `max_q_throttle_pct` above MAX_Q_ZONE_PA, MECO on target apoapsis, re-light if drag eats it;
  - analytic Kepler coast to apoapsis ("Time Warp"), then a circularization node centred on
    apoapsis, flown closed-loop (KSP GetBurnVector), plus a small touch-up trim if needed.
* 3D stability: rate-limited attitude; the control side force a held angle of attack needs
  (measured in KSP) vs gimbal / reaction-wheel authority: symmetric fins (x3+) on the bottom
  stage weathervane, a finless stack tumbles past its control (ERR_AERO_FLIP); a lone fin's roll
  torque vs the wheels (ERR_ROLL_SPIN); a pitch kick without gimbal or REACTION_WHEEL
  (ERR_NO_CONTROL). Peak G (proper acceleration, like KSP's G-meter) is measured and reported
  but never ends a flight: KSP has no G-limit.
* Known simplifications: no part geometry along the axis (CoM/CoP), so stability uses gimbal
  trim coefficients measured on KSPSIM_REF; attitude is kinematic (slew-rate limited, no
  torques); no heating; single ORBIT milestone. Why, and the open questions:
  docs/09_SIMULATOR_DESIGN_DECISIONS.md.

Entry point: `simulate_mission(mission, rocket, flight_plan) -> SimResult`.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from simulator.aero import (
    DRAG_FORCE_SCALE,
    area_drag,
    lift_coefficients,
    lift_mach_factors,
    pseudo_reynolds_multiplier,
)
from simulator.atmosphere import KerbinAir, kerbin_air
from simulator.constants import KERBIN_CONSTANTS, KSC_LAUNCH_SITE, KSP_LIFT_GLOBALS, SIM_PARAMS
from simulator.mission import (
    DesignError,
    FlightPlan,
    Mission,
    OrbitMilestone,
    parse_flight_plan,
    parse_mission,
)
from simulator.orbit import (
    MU,
    OMEGA_KERBIN,
    R_KERBIN,
    OrbitalElements,
    Vec3,
    angle_between_deg,
    apoapsis_altitude,
    circular_speed,
    launch_site_state,
    local_frame,
    orbital_elements,
    pitch_heading_of,
    propagate_kepler,
    rotate_towards,
    surface_velocity,
    time_to_apoapsis,
    transport,
    v_add,
    v_cross,
    v_dot,
    v_norm,
    v_scale,
    v_sub,
    v_unit,
)
from simulator.parts import PAYLOAD_CATALOG
from simulator.vehicle import G0, Vehicle

ATM_HEIGHT = KERBIN_CONSTANTS["ATM_HEIGHT_M"]
_FLIP_MIN_Q_PA = SIM_PARAMS["FLIP_MIN_Q_PA"]


# =============================================================================== results
@dataclass(frozen=True)
class FlightEvent:
    t: float
    kind: str
    alt_m: float
    message: str


@dataclass(frozen=True)
class TelemetrySample:
    t: float
    alt_m: float
    srf_speed_ms: float
    orb_speed_ms: float
    pitch_deg: float
    heading_deg: float
    aoa_deg: float
    roll_rate_dps: float
    q_pa: float
    g_load: float
    throttle: float
    mass_t: float
    stage: int | None
    ap_alt_m: float


@dataclass
class SimResult:
    success: bool
    status: str  # ORBIT | ORBIT_MISMATCH | FAILED | INVALID
    error_code: str | None
    error_detail: str = ""
    violations: tuple[str, ...] = ()
    orbit: OrbitalElements | None = None
    reached_space: bool = False
    max_alt_m: float = 0.0
    max_q_pa: float = 0.0
    max_q_alt_m: float = 0.0
    max_g: float = 0.0
    flight_time_s: float = 0.0
    cost: int = 0
    start_mass_t: float = 0.0
    launch_twr: float = 0.0
    dv_remaining_vac_ms: float = 0.0
    max_horizontal_speed_ms: float = 0.0  # inertial, for the progress reward of failed flights
    final_speed_ms: float = 0.0  # inertial speed when the simulation stopped
    final_alt_m: float = 0.0
    events: list[FlightEvent] = field(default_factory=list)
    telemetry: list[TelemetrySample] = field(default_factory=list)


class _Abort(Exception):
    """Internal: terminates the flight with an error code at the current state."""

    def __init__(self, code: str, detail: str) -> None:
        super().__init__(f"{code}: {detail}")
        self.code = code
        self.detail = detail


# ============================================================================= dynamics
# Aero state held fixed over a step: (cos AoA, sin AoA, tip / tail / side drag tables, nose
# direction, body-lift, fin-normal and fin-profile factors from aero.lift_coefficients, the
# air's density-and-sound lookup).
Weights = tuple[float, float, list[float], list[float], list[float], Vec3, float, float, float, Any]


def _aero_kn(
    vsx: float, vsy: float, vsz: float, sp: float, rho: float, sound: float, weights: Weights
) -> Vec3:
    """KSP aerodynamic force for airflow velocity vs (speed sp > 0), kN: drag-cube drag along
    -vs, body lift and fin lift perpendicular to it toward the nose, fin drag along -vs."""
    cos_a, sin_a, tip, tail, side, att, body_k, fin_k, prof_k, _air = weights
    mach = sp / sound
    q = 0.5 * rho * sp * sp
    drag = (
        q
        * area_drag(mach, cos_a, sin_a, tip, tail, side)
        * pseudo_reynolds_multiplier(rho * sp)
        * DRAG_FORCE_SCALE
    )
    lift = 0.0
    if body_k > 0.0 or fin_k > 0.0 or prof_k > 0.0:
        blm, flm, fdm = lift_mach_factors(mach)
        normal = q * fin_k * flm  # fins: force along their normal -> lift and induced drag
        drag += normal * sin_a + q * prof_k * fdm
        lift = q * body_k * blm + normal * abs(cos_a)
    inv = 1.0 / sp
    ux, uy, uz = vsx * inv, vsy * inv, vsz * inv
    fx, fy, fz = -drag * ux, -drag * uy, -drag * uz
    if lift > 0.0:
        d = att[0] * ux + att[1] * uy + att[2] * uz
        px, py, pz = att[0] - d * ux, att[1] - d * uy, att[2] - d * uz
        pn = math.sqrt(px * px + py * py + pz * pz)
        if pn > 1e-9:
            k = lift / pn
            fx, fy, fz = fx + k * px, fy + k * py, fz + k * pz
    return fx, fy, fz


def _accel(r: Vec3, v: Vec3, m: float, thrust: Vec3, weights: Weights) -> Vec3:
    """Total acceleration (gravity + aerodynamics + thrust), m/s^2. Forces in kN, mass in t."""
    rx, ry, rz = r
    rn2 = rx * rx + ry * ry + rz * rz
    rn = math.sqrt(rn2)
    k = -MU / (rn2 * rn)
    ax, ay, az = k * rx, k * ry, k * rz
    alt = rn - R_KERBIN
    if alt < ATM_HEIGHT:
        rho, sound = weights[9](alt)
        vsx = v[0] + OMEGA_KERBIN * ry
        vsy = v[1] - OMEGA_KERBIN * rx
        vsz = v[2]
        sp = math.sqrt(vsx * vsx + vsy * vsy + vsz * vsz)
        if sp > 0.0 and rho > 0.0:
            fx, fy, fz = _aero_kn(vsx, vsy, vsz, sp, rho, sound, weights)
            ax += fx / m
            ay += fy / m
            az += fz / m
    return (ax + thrust[0] / m, ay + thrust[1] / m, az + thrust[2] / m)


def _rk4(
    r: Vec3, v: Vec3, m0: float, mdot: float, thrust: Vec3, weights: Weights, h: float
) -> tuple[Vec3, Vec3]:
    hh = 0.5 * h
    m_mid = m0 - mdot * hh
    m_end = m0 - mdot * h
    a1 = _accel(r, v, m0, thrust, weights)
    r2 = (r[0] + v[0] * hh, r[1] + v[1] * hh, r[2] + v[2] * hh)
    v2 = (v[0] + a1[0] * hh, v[1] + a1[1] * hh, v[2] + a1[2] * hh)
    a2 = _accel(r2, v2, m_mid, thrust, weights)
    r3 = (r[0] + v2[0] * hh, r[1] + v2[1] * hh, r[2] + v2[2] * hh)
    v3 = (v[0] + a2[0] * hh, v[1] + a2[1] * hh, v[2] + a2[2] * hh)
    a3 = _accel(r3, v3, m_mid, thrust, weights)
    r4 = (r[0] + v3[0] * h, r[1] + v3[1] * h, r[2] + v3[2] * h)
    v4 = (v[0] + a3[0] * h, v[1] + a3[1] * h, v[2] + a3[2] * h)
    a4 = _accel(r4, v4, m_end, thrust, weights)
    s = h / 6.0
    r_new = tuple(r[i] + s * (v[i] + 2.0 * v2[i] + 2.0 * v3[i] + v4[i]) for i in range(3))
    v_new = tuple(v[i] + s * (a1[i] + 2.0 * a2[i] + 2.0 * a3[i] + a4[i]) for i in range(3))
    return r_new, v_new  # type: ignore[return-value]


# ============================================================================== flight
class _Flight:
    """One flight: mutable state + phase logic. Use `simulate_mission` instead of this class."""

    def __init__(
        self,
        vehicle: Vehicle,
        plan: FlightPlan,
        mission: Mission,
        dt: float,
        record: bool,
        air: KerbinAir | None = None,
    ) -> None:
        self.air = air or kerbin_air()  # the game's air at the pad (default: daily mean)
        self.veh = vehicle
        self.plan = plan
        self.mission = mission
        self.milestone: OrbitMilestone = mission.milestones[0]
        self.dt = dt
        self.record = record
        self.launch_twr = 0.0

        self.r, self.v = launch_site_state()
        self.t = 0.0
        # launch_azimuth_deg is the inertial azimuth of the target plane at the pad (as in MechJeb):
        # it fixes the inclination the autopilot flies to, i = acos(cos(lat) * sin(azimuth)).
        # The autopilot absorbs Kerbin's rotation and latitude drift itself.
        lat0 = math.radians(KSC_LAUNCH_SITE["LATITUDE_DEG"])
        az0 = math.radians(plan.launch_azimuth_deg)
        self.plan_inc_cos = math.cos(lat0) * math.sin(az0)  # cos(i) of the plane the plan asks for
        self.northbound = math.cos(az0) >= 0.0
        self.v_target_orbit = circular_speed(R_KERBIN + self.milestone.alt_m)
        self.att: Vec3 = v_unit(self.r)
        self.roll_rate = 0.0  # signed, deg/s about the nose
        self.spin_since: float | None = None  # when |roll_rate| first passed the limit
        # Lone fins: the normal of each fin's plane, body-fixed. On the pad a fin at azimuth a
        # spans the vertical plane through a, so its normal is horizontal at a + 90 deg; it then
        # turns with the rocket (_set_att, no roll: the game's autopilot holds roll steady).
        _up, east, north = local_frame(self.r)
        self.lone_fins: list[tuple[object, Any, Vec3]] = []
        for stage in vehicle.stages:
            for spec, az in stage.lone_fin_specs:
                a = math.radians(az + 90.0)
                normal = v_add(v_scale(north, math.cos(a)), v_scale(east, math.sin(a)))
                self.lone_fins.append((stage, spec, normal))
        self.events: list[FlightEvent] = []
        self.telemetry: list[TelemetrySample] = []
        self.next_sample_t = 0.0

        self.max_alt = KSC_LAUNCH_SITE["ALTITUDE_M"]
        self.max_q = 0.0
        self.max_q_alt = 0.0
        self.max_q_t = 0.0
        self.max_g = 0.0
        self.max_h_speed = 0.0
        self.reached_space = False
        self.apex_twr: float | None = None
        self.prev_vup = 0.0

    # ------------------------------------------------------------------ helpers
    def plane_frame(self, r: Vec3) -> tuple[Vec3, Vec3]:
        """(along-track, plane-normal) unit vectors at r for the plan's inclination (any LAN)."""
        up, east, north = local_frame(r)
        cos_lat = math.sqrt(max(1e-12, 1.0 - up[2] * up[2]))
        sin_beta = max(-1.0, min(1.0, self.plan_inc_cos / cos_lat))
        cos_beta = math.sqrt(1.0 - sin_beta * sin_beta)
        if not self.northbound:
            cos_beta = -cos_beta
        along = (
            cos_beta * north[0] + sin_beta * east[0],
            cos_beta * north[1] + sin_beta * east[1],
            cos_beta * north[2] + sin_beta * east[2],
        )
        return along, v_cross(up, along)

    def guidance_horizontal(self) -> Vec3:
        """Unit horizontal direction of the velocity still to gain in the target plane.

        Velocity-to-be-gained steering: along-track deficit to orbital speed minus the cross-track
        velocity (e.g. Kerbin's 175 m/s spin component), so the inclination comes out right
        regardless of how lofted the ascent is.
        """
        v = self.v
        along, normal = self.plane_frame(self.r)
        deficit = max(self.v_target_orbit - v_dot(v, along), 50.0)
        return v_unit(v_sub(v_scale(along, deficit), v_scale(normal, v_dot(v, normal))))

    def guidance_heading(self) -> float:
        """Surface heading (deg from north) of `guidance_horizontal`, for logs."""
        return pitch_heading_of(self.r, self.guidance_horizontal())[1]

    def _pitched(self, sin_pitch: float) -> Vec3:
        """Commanded direction: `asin(sin_pitch)` above the horizon along `guidance_horizontal`."""
        up = v_unit(self.r)
        h = self.guidance_horizontal()
        cos_pitch = math.sqrt(max(0.0, 1.0 - sin_pitch * sin_pitch))
        return (
            up[0] * sin_pitch + h[0] * cos_pitch,
            up[1] * sin_pitch + h[1] * cos_pitch,
            up[2] * sin_pitch + h[2] * cos_pitch,
        )

    @property
    def alt(self) -> float:
        return v_norm(self.r) - R_KERBIN

    def _set_att(self, new: Vec3) -> None:
        """Point the rocket at `new`; body-fixed vectors (lone fin normals) turn along."""
        if self.lone_fins:
            self.lone_fins = [(s, spec, transport(n, self.att, new)) for s, spec, n in self.lone_fins]
        self.att = new

    def event(self, kind: str, message: str) -> None:
        self.events.append(FlightEvent(round(self.t, 2), kind, self.alt, message))

    def _stage_events(self) -> None:
        for ev in self.veh.stage_if_spent():
            if ev.separated:
                self.event("STAGE_SEP", f"Stage {ev.spent_stage} burnout -> decoupled")
            elif ev.next_stage is None:
                self.event(
                    "BURNOUT", f"Stage {ev.spent_stage} burnout: no propellant left on board"
                )
            else:
                self.event(
                    "STAGE_NO_SEP",
                    f"Stage {ev.spent_stage} burnout -> no decoupler, dead mass kept",
                )
            if ev.next_stage is not None:
                self.event("IGNITION", f"Stage {ev.next_stage} active")

    def _sample(
        self, alt: float, vs: Vec3, q: float, g_load: float, throttle: float, aoa: float
    ) -> None:
        if not self.record or self.t + 1e-9 < self.next_sample_t:
            return
        self.next_sample_t = self.t + SIM_PARAMS["TELEMETRY_INTERVAL_S"]
        pitch, heading = pitch_heading_of(self.r, self.att)
        self.telemetry.append(
            TelemetrySample(
                t=round(self.t, 2),
                alt_m=alt,
                srf_speed_ms=v_norm(vs),
                orb_speed_ms=v_norm(self.v),
                pitch_deg=pitch,
                heading_deg=heading,
                aoa_deg=aoa,
                roll_rate_dps=self.roll_rate,
                q_pa=q,
                g_load=g_load,
                throttle=throttle,
                mass_t=self.veh.mass_t,
                stage=self.veh.active_stage_number,
                ap_alt_m=apoapsis_altitude(self.r, self.v),
            )
        )

    # ------------------------------------------------------------------ one powered/atmo step
    def _gimbal_trim(
        self, vs: Vec3, speed: float, q: float, sound: float, aoa: float, p_atm: float, u: float
    ) -> Vec3:
        """Side force of the engine gimbal holding the attitude against the aerodynamic moment, kN.

        At an angle of attack the fins (and the body) push the tail sideways; to hold the nose
        where guidance wants it, the gimbal must push back. Measured in KSP 1.12 (thrust
        directions logged in flight, game_vs_sim.py): the side force is
        GIMBAL_TRIM_FIN * fin normal force + GIMBAL_TRIM_BODY * body lift, against the lift
        direction, capped by the burning engines' gimbal range. Reaction wheels hold attitude
        with torque alone, so without a gimballed engine burning there is no such force.
        """
        if q <= 0.0 or aoa <= 0.0 or speed <= 0.0:
            return (0.0, 0.0, 0.0)
        cap = self.veh.gimbal_side_force_kN(p_atm, u)
        if cap <= 0.0:
            return (0.0, 0.0, 0.0)
        body_area, n_fins = self.veh.lift_geometry()
        body_k, fin_k, _ = lift_coefficients(aoa, body_area, n_fins)
        blm, flm, _ = lift_mach_factors(speed / sound)
        force = q * (
            SIM_PARAMS["GIMBAL_TRIM_FIN"] * fin_k * flm
            + SIM_PARAMS["GIMBAL_TRIM_BODY"] * body_k * blm
        )
        force = max(-cap, min(cap, force))
        u_hat = v_scale(vs, 1.0 / speed)
        perp = v_sub(self.att, v_scale(u_hat, v_dot(self.att, u_hat)))
        n = v_norm(perp)
        return v_scale(perp, -force / n) if n > 1e-9 else (0.0, 0.0, 0.0)

    def _trim_needed_kn(self, aoa: float, q: float, mach: float) -> float:
        """Control side force needed to hold a finned stack at `aoa` (see _gimbal_trim), kN."""
        body_area, n_fins = self.veh.lift_geometry()
        body_k, fin_k, _ = lift_coefficients(aoa, body_area, n_fins)
        blm, flm, _ = lift_mach_factors(mach)
        return q * (
            SIM_PARAMS["GIMBAL_TRIM_FIN"] * fin_k * flm
            + SIM_PARAMS["GIMBAL_TRIM_BODY"] * body_k * blm
        )

    def _body_trim_kn(self, aoa: float, q: float, mach: float) -> float:
        """Control side force needed to hold a stack without a stable fin set at `aoa`: the body
        lift's share of _gimbal_trim (fins are left out, they may sit edge-on to the flow), kN."""
        body_area, _ = self.veh.lift_geometry()
        body_k, _, _ = lift_coefficients(aoa, body_area, 0)
        return q * abs(SIM_PARAMS["GIMBAL_TRIM_BODY"]) * body_k * lift_mach_factors(mach)[0]

    def _limit_aoa_to_control(
        self, vs: Vec3, speed: float, q: float, sound: float, p_atm: float, u: float
    ) -> None:
        """A finned (stable) stack cannot be held further off the airflow than its control can
        balance: past that angle the fins win and it weathervanes back toward prograde.

        In KSP, KSPSIM_REF's 16-deg kick at 11 kPa pins the Swivel's gimbal and peaks at the AoA
        where the needed side force reaches the gimbal's range; KSPSIM_SRB (33 kPa at its kick)
        never gets past 0.1 deg instead of tumbling.
        """
        aoa = angle_between_deg(self.att, vs)
        mach = speed / sound
        cap = self.veh.control_side_force_kN(p_atm, u, q=q, mach=mach)
        if aoa <= 0.0 or self._trim_needed_kn(aoa, q, mach) <= cap:
            return
        lo, hi = 0.0, aoa
        for _ in range(20):
            mid = 0.5 * (lo + hi)
            if self._trim_needed_kn(mid, q, mach) > cap:
                hi = mid
            else:
                lo = mid
        self._set_att(rotate_towards(self.att, v_unit(vs), math.radians(aoa - lo)))

    def _step(
        self, cmd: Vec3 | None, throttle: float, *, kick_phase: bool = False, fine: bool = False
    ) -> tuple[float, float]:
        """Advance one step with commanded attitude `cmd` (None = hold) and liquid throttle.

        Runs the 3D stability / control / G checks on the pre-step state, then integrates.
        The step is DT_S where control matters (dense air, kick, `fine` tapers) and longer in thin
        air (THIN_AIR_DT_MULT) or when coasting unpowered (COAST_DT_MULT).
        Returns (thrust kN, g_load) at the start of the step.
        """
        veh = self.veh
        r, v = self.r, self.v
        rn = v_norm(r)
        alt = rn - R_KERBIN
        up = (r[0] / rn, r[1] / rn, r[2] / rn)
        rho, sound = self.air.density_and_sound(alt)
        p_atm = self.air.pressure_atm(alt)
        vs = surface_velocity(r, v)
        speed = v_norm(vs)
        q = 0.5 * rho * speed * speed
        if q > self.max_q:
            self.max_q, self.max_q_alt, self.max_q_t = q, alt, self.t

        thrust, mdot, liq_mdot, srb_mdots = veh.propulsion(p_atm, throttle)
        powered = thrust > 0.0
        h = self.dt
        # Dense air keeps DT_S: longer steps there flip marginal outcomes (convergence-tested).
        if not (kick_phase or fine) and q < SIM_PARAMS["FINE_STEP_Q_PA"]:
            h *= SIM_PARAMS["THIN_AIR_DT_MULT"] if powered else SIM_PARAMS["COAST_DT_MULT"]
            vup = v_dot(v, up)
            if alt < ATM_HEIGHT and vup > 0.0:
                # Land a long step just past the atmosphere edge: guidance hands over there.
                h = min(h, max(self.dt, (ATM_HEIGHT - alt) / vup + 1e-3))
        in_air = alt < ATM_HEIGHT
        mach = speed / sound if in_air and speed > 0.0 else 0.0
        q_air = q if in_air else 0.0
        authority = veh.has_pitch_authority(p_atm, throttle, q=q_air, mach=mach)
        stable = veh.has_stable_fins()

        # --- attitude: rate-limited slew. Gimbal/REACTION_WHEEL give steering authority. Without
        # them the pod/probe core's weak built-in wheel only drifts the nose slowly (enough to hold
        # prograde while coasting, never enough for a pitch kick); finned stacks weathervane.
        max_turn = math.radians(SIM_PARAMS["SLEW_RATE_DPS"]) * h
        if cmd is not None:
            if kick_phase and not authority:
                raise _Abort(
                    "ERR_NO_CONTROL",
                    "Pitch kick commanded but no gimbal on burning engines and no reaction wheel",
                )
            if authority:
                self._set_att(rotate_towards(self.att, cmd, max_turn))
            elif in_air and stable and q > _FLIP_MIN_Q_PA and speed > 1.0:
                self._set_att(rotate_towards(self.att, v_unit(vs), max_turn))
            else:
                self._set_att(
                    rotate_towards(self.att, cmd, math.radians(SIM_PARAMS["POD_SAS_SLEW_DPS"]) * h)
                )
            if powered and not authority and in_air:
                err = angle_between_deg(self.att, cmd)
                if err > SIM_PARAMS["NO_CONTROL_MAX_ERR_DEG"]:
                    raise _Abort(
                        "ERR_NO_CONTROL",
                        f"Cannot follow guidance: attitude error {err:.1f} deg "
                        "with no gimbal/SAS authority",
                    )
            if authority and stable and in_air and speed > 1.0 and q > 0.0:
                self._limit_aoa_to_control(vs, speed, q, sound, p_atm, throttle)

        # --- aerodynamic stability: overturning moment vs control authority
        aoa = angle_between_deg(self.att, vs) if speed > 1.0 else 0.0
        if alt < ATM_HEIGHT and q > _FLIP_MIN_Q_PA and aoa > 0.0:
            if stable:
                # Fins restore the nose as long as they still lift (stock Default.lift peaks at
                # sin a = 0.5); the AoA a controller can hold is already capped by
                # _limit_aoa_to_control, so a finned stack only tumbles past that range.
                if aoa > SIM_PARAMS["STABLE_FLIP_AOA_DEG"]:
                    raise _Abort(
                        "ERR_AERO_FLIP",
                        f"AoA {aoa:.1f} deg at Q={q / 1000:.1f} kPa: past the fins' "
                        "restoring range, the stack tumbles",
                    )
            else:
                # No fin set turns the nose back into the airflow (fins in fewer than three
                # directions may not face it), so the controller must hold the whole moment of
                # the body lift, which acts ahead of the CoM: |GIMBAL_TRIM_BODY| x body lift of
                # side force, as measured in KSP (_gimbal_trim). Past its capacity the stack
                # diverges and tumbles. KSPSIM_NOFINS / KSPSIM_FINS2 hold their 14-deg kick at
                # ~10 kPa on the Swivel's gimbal in the game and reach orbit.
                need = self._body_trim_kn(aoa, q, speed / sound)
                control = veh.control_side_force_kN(p_atm, throttle, q=q, mach=speed / sound)
                if need > control:
                    raise _Abort(
                        "ERR_AERO_FLIP",
                        f"No stabilizing fins: AoA {aoa:.1f} deg at Q={q / 1000:.1f} kPa needs "
                        f"{need:.1f} kN of control side force, the rocket has {control:.1f} kN",
                    )

        # --- roll: a lone fin's lift at its radius vs the wheels / differential gimbal. The fin
        # only lifts on the airflow across its plane, and its torque rolls the rocket until the
        # fin lies edge-on downwind, where it stops: a one-off roll, not a spin. In KSP,
        # KSPSIM_FIN1_HARD (fin edge-on to an east kick) never rolls; KSPSIM_FIN1_POLAR (fin flat
        # to a north kick) rolls up to 52 deg/s for ~1 s, turns ~90 deg and settles.
        unpaired = sum(1 for s, _, _ in self.lone_fins if s in veh.attached)
        if unpaired or self.roll_rate != 0.0:
            aero_dps2 = 0.0
            if unpaired and q > 0.0 and speed > 1.0:
                r_core = veh.core_radius_m()
                flm = lift_mach_factors(speed / sound)[1]
                ref_dlc = KSP_LIFT_GLOBALS["FIN_DEFLECTION_LIFT_COEFF"]
                torque_knm = 0.0
                for stage, spec, normal in self.lone_fins:
                    cross = -v_dot(vs, normal) / speed  # airflow across the fin (sin of its AoA)
                    if stage in veh.attached and abs(cross) > 1e-6:
                        fin_aoa = math.degrees(math.asin(min(1.0, abs(cross))))
                        scale = spec.fin_lift_coeff / ref_dlc
                        _, one_fin_k, _ = lift_coefficients(fin_aoa, 0.0, 2.0 * scale)
                        lever = r_core + (spec.fin_col_out_m or SIM_PARAMS["FIN_COL_OUT_M"])
                        # force along the normal, downstream; at radius (att x normal): torque
                        # about the nose = -lever * force * sign(cross)
                        torque_knm -= math.copysign(q * one_fin_k * flm * lever, cross)
                aero_dps2 = math.degrees(1000.0 * torque_knm / max(veh.roll_inertia_kgm2(), 1e-9))
            # Wheels / differential gimbal null the roll rate within their authority.
            auth = veh.roll_authority_dps2(p_atm, throttle)
            wheel = max(-auth, min(auth, -(aero_dps2 + self.roll_rate / h)))
            self.roll_rate += (aero_dps2 + wheel) * h
            turn = math.radians(self.roll_rate * h)
            if self.lone_fins and turn != 0.0:
                c, s_ = math.cos(turn), math.sin(turn)
                self.lone_fins = [
                    (st, spec, v_add(v_scale(n, c), v_scale(v_cross(self.att, n), s_)))
                    for st, spec, n in self.lone_fins
                ]
            if abs(self.roll_rate) > SIM_PARAMS["ROLL_SPIN_LIMIT_DPS"]:
                self.spin_since = self.t if self.spin_since is None else self.spin_since
                if self.t - self.spin_since >= SIM_PARAMS["ROLL_SPIN_HOLD_S"]:
                    raise _Abort(
                        "ERR_ROLL_SPIN",
                        f"Roll rate {abs(self.roll_rate):.0f} deg/s for "
                        f"{SIM_PARAMS['ROLL_SPIN_HOLD_S']:.0f} s from {unpaired} unpaired fin(s) "
                        f"at Q={q / 1000:.1f} kPa: the wheels cannot hold the roll",
                    )
            else:
                self.spin_since = None

        # --- forces and the G-meter (proper acceleration = non-gravitational force / mass)
        m = veh.mass_t
        a_rad = math.radians(aoa)  # AoA exposes the long side faces
        body_area, n_fins = veh.lift_geometry()
        weights = (
            math.cos(a_rad),
            math.sin(a_rad),
            *veh.drag_tables(),
            self.att,
            *lift_coefficients(aoa, body_area, n_fins),
            self.air.density_and_sound,
        )
        thrust_vec = v_add(
            v_scale(self.att, thrust), self._gimbal_trim(vs, speed, q, sound, aoa, p_atm, throttle)
        )
        if speed > 0.0 and rho > 0.0:
            drag_vec = _aero_kn(vs[0], vs[1], vs[2], speed, rho, sound, weights)
        else:
            drag_vec = (0.0, 0.0, 0.0)
        g_load = v_norm(v_add(thrust_vec, drag_vec)) / (m * G0)
        self.max_g = max(self.max_g, g_load)

        self._sample(alt, vs, q, g_load, throttle if veh.active else 0.0, aoa)

        # --- apex bookkeeping for crash attribution (low TWR vs bad trajectory)
        vup = v_dot(v, up)
        if self.prev_vup > 0.0 >= vup and alt < ATM_HEIGHT and apoapsis_altitude(r, v) < ATM_HEIGHT:
            self.apex_twr = thrust / (m * MU / (rn * rn))
        self.prev_vup = vup

        # --- integrate, cutting the step at the exact flameout instant
        if powered:
            h = min(h, max(veh.time_to_flameout(liq_mdot, srb_mdots), 1e-4))
        self.r, self.v = _rk4(r, v, m, mdot, thrust_vec, weights, h)
        veh.burn(h, liq_mdot, srb_mdots)
        self.t += h
        if powered:
            # G peaks at the end of a burn (lightest vehicle): measure the post-step mass too.
            g_end = v_norm(v_add(thrust_vec, drag_vec)) / (max(m - mdot * h, 1e-9) * G0)
            self.max_g = max(self.max_g, g_end)

        new_alt = self.alt
        self.max_alt = max(self.max_alt, new_alt)
        h_speed = v_norm(v_cross(self.r, self.v)) / v_norm(self.r)  # |r x v| / r
        self.max_h_speed = max(self.max_h_speed, h_speed)
        if not self.reached_space and new_alt >= ATM_HEIGHT:
            self.reached_space = True
            self.event(
                "ATMO_EXIT",
                f"Left the atmosphere, Ap={apoapsis_altitude(self.r, self.v) / 1000:.1f} km",
            )
        self._stage_events()
        self._check_propellant_and_ground(new_alt)
        return thrust, g_load

    def _check_propellant_and_ground(self, alt: float) -> None:
        if not self.veh.has_propellant:
            el = orbital_elements(self.r, self.v)
            if not el.is_stable():
                raise _Abort(
                    "ERR_DV_SHORT",
                    f"Propellant exhausted on a suborbital path (Ap={el.ap_alt_m / 1000:.1f} km, "
                    f"Pe={el.pe_alt_m / 1000:.1f} km)",
                )
        if alt <= 0.0:
            if self.apex_twr is not None and self.apex_twr < 1.0:
                raise _Abort(
                    "ERR_LOW_TWR", f"Fell back and crashed: TWR at apex {self.apex_twr:.2f} < 1"
                )
            raise _Abort(
                "ERR_CRASH", "Impacted terrain with propellant left (trajectory too flat?)"
            )
        if self.t > SIM_PARAMS["MAX_FLIGHT_TIME_S"]:
            raise _Abort("ERR_CRASH", "Mission time limit exceeded without reaching orbit")

    # ------------------------------------------------------------------ phases
    def run(self) -> OrbitalElements:
        self._launch_checks()
        self._ascent()
        for burn in self.plan.milestone_burns:
            self._circularize(burn.target_pe_km, burn.throttle_pct / 100.0)
        return orbital_elements(self.r, self.v)

    def _launch_checks(self) -> None:
        r = self.r
        rn = v_norm(r)
        thrust, *_ = self.veh.propulsion(self.air.pressure_atm(self.alt), 1.0)
        weight = self.veh.mass_t * MU / (rn * rn)
        self.launch_twr = thrust / weight
        if self.launch_twr < 1.0:
            raise _Abort(
                "ERR_LOW_TWR", f"Launch TWR {self.launch_twr:.2f} < 1.0: cannot leave the pad"
            )
        self.event(
            "LIFTOFF", f"Liftoff, TWR={self.launch_twr:.2f}, stage {self.veh.active_stage_number}"
        )

    def _ascent(self) -> None:
        plan = self.plan
        target_ap = self.milestone.alt_m
        sin_kick = math.cos(math.radians(plan.initial_pitch_deg))  # sin(90 deg - kick)
        maxq_throttle = plan.max_q_throttle_pct / 100.0
        phase = "VERTICAL"
        meco = False
        blend0, blend1 = SIM_PARAMS["PROGRADE_BLEND_START_M"], SIM_PARAMS["PROGRADE_BLEND_END_M"]

        while True:
            r, v = self.r, self.v
            alt = self.alt
            vs = surface_velocity(r, v)

            if phase == "VERTICAL" and alt >= plan.gravity_turn_start_m:
                phase = "KICK"
                self.event(
                    "GRAVITY_TURN",
                    f"Pitch kick {plan.initial_pitch_deg:.1f} deg, "
                    f"plane azimuth {plan.launch_azimuth_deg:.1f} "
                    f"(surface heading {self.guidance_heading():.1f})",
                )
            srf_speed = v_norm(vs)
            up = v_unit(r)
            if phase == "KICK" and srf_speed > 5.0 and v_dot(vs, up) / srf_speed <= sin_kick + 1e-9:
                phase = "PROGRADE"

            if phase == "VERTICAL" or (phase == "PROGRADE" and srf_speed < 1.0):
                cmd = up
            elif phase == "KICK":
                cmd = self._pitched(sin_kick)
            else:
                # Gravity turn: pitch follows prograde (surface -> orbital), heading steers into the
                # target plane (MechJeb-style ascent guidance).
                w = min(1.0, max(0.0, (alt - blend0) / (blend1 - blend0)))
                pro = v_unit(v_add(v_scale(v_unit(vs), 1.0 - w), v_scale(v_unit(v), w)))
                cmd = self._pitched(v_dot(pro, up))

            # Throttle law: Max-Q limit, taper into target Ap, MECO, re-light if drag lowers Ap.
            ap = apoapsis_altitude(r, v)
            q = 0.5 * self.air.density_and_sound(alt)[0] * v_dot(vs, vs)
            throttle = maxq_throttle if q >= SIM_PARAMS["MAX_Q_ZONE_PA"] else 1.0
            margin = SIM_PARAMS["AP_RESUME_MARGIN_M"] if meco else 0.0
            if ap >= target_ap - margin:
                throttle = 0.0
                if not meco:
                    meco = True
                    self.event("MECO", f"Target Ap reached: Ap={ap / 1000:.1f} km")
            else:
                taper = (target_ap - ap) / SIM_PARAMS["AP_FINE_BAND_M"]
                throttle = min(throttle, max(SIM_PARAMS["MIN_FINE_THROTTLE"], taper))
                if meco and alt < ATM_HEIGHT:
                    meco = False
                    self.event("RELIGHT", f"Drag lowered Ap to {ap / 1000:.1f} km, re-lighting")

            if meco and alt >= ATM_HEIGHT:
                thrust, *_ = self.veh.propulsion(0.0, 0.0)  # SRBs cannot be shut down
                if thrust == 0.0:
                    return
            near_target = target_ap - ap < SIM_PARAMS["AP_FINE_BAND_M"] * 2.0
            self._step(cmd, throttle, kick_phase=(phase == "KICK"), fine=near_target and not meco)

    def _circularize(self, target_pe_km: float | None, max_throttle: float) -> None:
        """Execute a circularization maneuver node at apoapsis, like MechJeb's node executor.

        The node (horizontal, in-plane delta-v at apoapsis that lifts Pe to the target) is planned
        once; the burn is centred on it. Every step the remaining burn vector is recomputed as
        "planned post-node velocity at node time" minus "current orbit's velocity propagated to
        node time" (KSP's ManeuverNode.GetBurnVector), so long burns still converge on the plan.
        """
        target_pe = (target_pe_km if target_pe_km is not None else self.milestone.alt_km) * 1000.0
        if not self.veh.has_propellant:
            return
        el = orbital_elements(self.r, self.v)
        if el.pe_alt_m >= target_pe or not el.is_bound:
            return

        # Already past apoapsis (e.g. a long SRB burn): burn now rather than warp a full orbit.
        t_ap = time_to_apoapsis(self.r, self.v) if v_dot(self.r, self.v) > 0.0 else 0.0
        r_n, v_n = propagate_kepler(self.r, self.v, t_ap)
        rn = v_norm(r_n)
        horizontal, _ = self.plane_frame(r_n)  # in the target-inclination plane: trims residual inc
        rp = R_KERBIN + min(target_pe, rn - R_KERBIN)
        v_req = math.sqrt(2.0 * MU * rp / (rn * (rn + rp)))
        node_dv = v_sub(v_scale(horizontal, v_req), v_n)
        planned = v_norm(node_dv)
        v_target_at_node = v_add(v_n, node_dv)
        t_node = self.t + t_ap

        thrust_vac, mdot, *_ = self.veh.propulsion(0.0, max_throttle)
        if thrust_vac > 0.0 and mdot > 0.0:
            burn_time = self.veh.mass_t / mdot * (1.0 - math.exp(-planned * mdot / thrust_vac))
        else:
            burn_time = 0.0
        # Point the ship at the node before ignition: leave time for the attitude slew.
        slew = (
            SIM_PARAMS["SLEW_RATE_DPS"]
            if self.veh.reaction_wheels()
            else SIM_PARAMS["POD_SAS_SLEW_DPS"]
        )
        align_time = angle_between_deg(self.att, node_dv) / slew + 1.0
        t_ignite = t_node - 0.5 * burn_time
        warp = max(0.0, t_ignite - align_time - self.t)
        if warp > 0.0:
            self.r, self.v = propagate_kepler(self.r, self.v, warp)
            self.t += warp
            self.max_alt = max(self.max_alt, self.alt)
            self.event("TIME_WARP", f"Coasted {warp:.0f} s toward Ap={el.ap_alt_m / 1000:.1f} km")

        self.event(
            "BURN_START",
            f"Circularize at Ap: attitude PROGRADE, dV={planned:.0f} m/s, "
            f"est. burn {burn_time:.0f} s, "
            f"stage {self.veh.active_stage_number}",
        )
        self.next_sample_t = self.t

        def node_burn_vector() -> Vec3:
            _, v_now_at_node = propagate_kepler(self.r, self.v, t_node - self.t)
            return v_sub(v_target_at_node, v_now_at_node)

        self._burn(node_burn_vector, node_dv, max_throttle, t_ignite)
        el = orbital_elements(self.r, self.v)

        # Trim: a finite (long, low-TWR) burn leaves Ap/Pe split around the target. Like a pilot's
        # touch-up burn, null a small residual -- only near the target altitude, never a rescue.
        start_vec = v_sub(self._circularization_velocity(target_pe), self.v)
        if (
            self.veh.has_propellant
            and el.is_bound
            and el.ap_alt_m - el.pe_alt_m > SIM_PARAMS["TRIM_MIN_SPLIT_M"]
            and abs(self.alt - self.milestone.alt_m) <= self.milestone.alt_tolerance_m
            and v_norm(start_vec) <= SIM_PARAMS["TRIM_MAX_DV_MS"]
        ):
            self.event(
                "TRIM",
                f"Trim burn {v_norm(start_vec):.0f} m/s "
                f"(orbit {el.pe_alt_m / 1000:.1f}x{el.ap_alt_m / 1000:.1f} km)",
            )
            self._burn(
                lambda: v_sub(self._circularization_velocity(target_pe), self.v),
                start_vec,
                max_throttle,
                self.t,
            )
            el = orbital_elements(self.r, self.v)
        self.event(
            "BURN_END",
            f"Orbit Ap={el.ap_alt_m / 1000:.1f} km, Pe={el.pe_alt_m / 1000:.1f} km, "
            f"Inc={el.inc_deg:.2f} deg",
        )

    def _circularization_velocity(self, target_pe_m: float) -> Vec3:
        """Velocity wanted here: horizontal, in the target plane, Ap here and Pe at the target."""
        rn = v_norm(self.r)
        horizontal, _ = self.plane_frame(self.r)
        rp = R_KERBIN + min(target_pe_m, rn - R_KERBIN)
        return v_scale(horizontal, math.sqrt(2.0 * MU * rp / (rn * (rn + rp))))

    def _burn(self, burn_vector, reference: Vec3, max_throttle: float, t_ignite: float) -> None:
        """Fly a closed-loop burn along `burn_vector()` (remaining delta-v) until it is nulled.

        Points the ship first (unpowered, with wheels or the pod's SAS), waits for
        `t_ignite`, then burns with a throttle taper over the last BURN_TAPER_S of delta-v.
        Stops when converged, when the remaining delta-v grows again, or when its direction swings
        more than BURN_VECTOR_MAX_SWING_DEG away from `reference`.
        """
        best = math.inf
        min_thr = SIM_PARAMS["MIN_FINE_THROTTLE"]
        while self.veh.has_propellant:
            vec = burn_vector()
            remaining = v_norm(vec)
            if (
                remaining < 0.5
                or remaining > best + 5.0
                or angle_between_deg(vec, reference) > SIM_PARAMS["BURN_VECTOR_MAX_SWING_DEG"]
            ):
                return
            burn_dir = v_unit(vec)
            fine = True
            if angle_between_deg(self.att, burn_dir) > SIM_PARAMS["BURN_ALIGN_DEG"]:
                throttle = 0.0  # point first (wheels / pod SAS turn the ship unpowered)
            elif self.t < t_ignite:
                throttle = 0.0  # aligned early: wait for the ignition time
                fine = t_ignite - self.t < self.dt * SIM_PARAMS["COAST_DT_MULT"]
            else:
                best = min(best, remaining)
                thrust_full, *_ = self.veh.propulsion(0.0, 1.0)
                accel = thrust_full / self.veh.mass_t
                taper = remaining / max(accel * SIM_PARAMS["BURN_TAPER_S"], 1e-6)
                throttle = max_throttle * min(1.0, max(min_thr, taper))
                # Long steps while far from cutoff; fine steps for the last seconds of the burn.
                fine = remaining < accel * self.dt * SIM_PARAMS["THIN_AIR_DT_MULT"] * 4.0
            self._step(burn_dir, throttle, fine=fine)


# ============================================================================ public API
def _validate_design(vehicle: Vehicle, mission: Mission) -> None:
    if mission.available_parts is not None:
        allowed = set(mission.available_parts)
        forbidden = sorted(
            t for t in vehicle.part_tokens() if t not in PAYLOAD_CATALOG and t not in allowed
        )
        if forbidden:
            raise DesignError(f"Parts not in available_parts: {', '.join(forbidden)}")
    for stage in vehicle.stages[1:]:
        if stage.payload_mass_t > 0.0:
            raise DesignError(f"Payload must ride on the top stage, found in stage {stage.number}")
    if mission.payload_mass_t > 0.0:
        expected = round(mission.payload_mass_t, 1)
        if abs(vehicle.payload_mass_t - expected) > 0.05:
            raise DesignError(
                f"Rocket carries {vehicle.payload_mass_t:.1f} t of payload, "
                f"mission requires {expected:.1f} t"
            )


def _invalid(detail: str) -> SimResult:
    return SimResult(
        success=False,
        status="INVALID",
        error_code="ERR_INVALID_DESIGN",
        error_detail=detail,
        violations=("ERR_INVALID_DESIGN",),
    )


def simulate_mission(
    mission: Mapping[str, Any] | Mission,
    rocket: Mapping[str, Any] | list[Any] | Vehicle,
    flight_plan: Mapping[str, Any] | FlightPlan,
    *,
    dt: float | None = None,
    record_telemetry: bool = True,
    hour_angle_deg: float | None = None,
) -> SimResult:
    """Fly `rocket` with `flight_plan` against `mission` and grade the outcome.

    `mission` problems raise ValueError (our generator's bug). Rocket / plan problems produced by
    the model return status="INVALID", error_code="ERR_INVALID_DESIGN" instead of raising.

    Error priority in `error_code`: invalid design > pre-flight constraint violations
    (ERR_BUDGET, ERR_MASS_LIMIT) > first fatal flight error > orbit mismatch. All violations
    found are listed in `violations`; the flight is always simulated if the design is valid.

    `hour_angle_deg` is the sun's hour angle at the pad at launch (0 = local noon): KSP warms the
    low atmosphere with the sun (17-26 K over a day), which changes air density by up to ~3%.
    None uses the daily mean.
    """
    mission = parse_mission(mission)
    try:
        vehicle = rocket if isinstance(rocket, Vehicle) else Vehicle.from_rocket_json(rocket)
        plan = parse_flight_plan(flight_plan, mission)
        _validate_design(vehicle, mission)
    except DesignError as exc:
        return _invalid(str(exc))

    violations: list[str] = []
    c = mission.constraints
    cost = vehicle.cost
    start_mass = vehicle.mass_t
    details: list[str] = []
    if c.max_budget is not None and cost > c.max_budget:
        violations.append("ERR_BUDGET")
        details.append(f"Cost {cost} > budget {c.max_budget:.0f}")
    if c.max_start_mass_t is not None and start_mass > c.max_start_mass_t + 1e-9:
        violations.append("ERR_MASS_LIMIT")
        details.append(f"Launch mass {start_mass:.2f} t > limit {c.max_start_mass_t:.2f} t")

    flight = _Flight(
        vehicle,
        plan,
        mission,
        dt or SIM_PARAMS["DT_S"],
        record_telemetry,
        kerbin_air(hour_angle_deg),
    )
    flight_error: str | None = None
    orbit: OrbitalElements | None = None
    status = "FAILED"
    try:
        orbit = flight.run()
    except _Abort as abort:
        flight_error = abort.code
        details.append(abort.detail)
        flight.event("FAIL", f"{abort.code}: {abort.detail}")

    if orbit is not None:
        ms = flight.milestone
        if not orbit.is_stable():
            flight_error = "ERR_DV_SHORT" if not vehicle.has_propellant else "ERR_CRASH"
            details.append(
                f"No stable orbit: Ap={orbit.ap_alt_m / 1000:.1f} km, "
                f"Pe={orbit.pe_alt_m / 1000:.1f} km"
                + ("" if not vehicle.has_propellant else " (plan never finished circularizing)")
            )
            flight.event("FAIL", f"{flight_error}: suborbital trajectory")
        else:
            inc_err = abs(orbit.inc_deg - ms.inc_deg)
            ap_err = abs(orbit.ap_alt_m - ms.alt_m)
            pe_err = abs(orbit.pe_alt_m - ms.alt_m)
            mismatches: list[str] = []
            if inc_err > ms.inc_tolerance_deg:
                mismatches.append("ERR_INC_MISMATCH")
                details.append(
                    f"Inclination {orbit.inc_deg:.2f} deg vs target {ms.inc_deg:.2f} "
                    f"+/- {ms.inc_tolerance_deg:.2f}"
                )
            if max(ap_err, pe_err) > ms.alt_tolerance_m:
                mismatches.append("ERR_ALT_MISMATCH")
                details.append(
                    f"Orbit {orbit.pe_alt_m / 1000:.1f}x{orbit.ap_alt_m / 1000:.1f} km vs target "
                    f"{ms.alt_km:.1f} km +/- {ms.alt_tolerance_m / 1000:.1f}"
                )
            status = "ORBIT_MISMATCH" if mismatches else "ORBIT"
            violations.extend(mismatches)
            if mismatches:
                flight_error = mismatches[0]
            flight.event(
                "ORBIT",
                f"Stable orbit {orbit.pe_alt_m / 1000:.1f}x{orbit.ap_alt_m / 1000:.1f} km, "
                f"inc {orbit.inc_deg:.2f} deg",
            )
    if flight_error is not None and flight_error not in violations:
        violations.append(flight_error)

    pre_flight = [code for code in violations if code in ("ERR_BUDGET", "ERR_MASS_LIMIT")]
    error_code = pre_flight[0] if pre_flight else flight_error
    if flight.max_q > 0.0:
        flight.events.append(
            FlightEvent(
                round(flight.max_q_t, 2),
                "MAX_Q",
                flight.max_q_alt,
                f"Max-Q {flight.max_q / 1000:.1f} kPa",
            )
        )
    flight.events.sort(key=lambda e: e.t)
    return SimResult(
        success=error_code is None and status == "ORBIT",
        status=status,
        error_code=error_code,
        error_detail="; ".join(details),
        violations=tuple(violations),
        orbit=orbit if orbit is not None else orbital_elements(flight.r, flight.v),
        reached_space=flight.reached_space,
        max_alt_m=flight.max_alt,
        max_q_pa=flight.max_q,
        max_q_alt_m=flight.max_q_alt,
        max_g=flight.max_g,
        flight_time_s=flight.t,
        cost=cost,
        start_mass_t=start_mass,
        launch_twr=flight.launch_twr,
        dv_remaining_vac_ms=vehicle.remaining_dv_vac(),
        max_horizontal_speed_ms=flight.max_h_speed,
        final_speed_ms=v_norm(flight.v),
        final_alt_m=flight.alt,
        events=flight.events,
        telemetry=flight.telemetry,
    )


def format_flight_log(result: SimResult) -> str:
    """Render an event-driven flight log (dense telemetry + events), docs/03 style."""
    rows: list[tuple[float, int, str]] = []
    for s in result.telemetry:
        rows.append(
            (
                s.t,
                1,
                (
                    f"T+{s.t:05.1f}s: Alt={s.alt_m / 1000:.1f}km, Vel={s.srf_speed_ms:.0f}m/s, "
                    f"Pitch={s.pitch_deg:.0f}, AoA={s.aoa_deg:.1f}, "
                    f"RollRate={s.roll_rate_dps:.1f}, "
                    f"Q={s.q_pa / 1000:.1f}kPa, G={s.g_load:.1f}, Thr={s.throttle * 100:.0f}%, "
                    f"Ap={s.ap_alt_m / 1000:.1f}km, Stage={s.stage}"
                ),
            )
        )
    for e in result.events:
        tag = "TIME WARP" if e.kind == "TIME_WARP" else e.kind
        rows.append((e.t, 0, f"T+{e.t:05.1f}s: [{tag}] {e.message}"))
    rows.sort(key=lambda x: (x[0], x[1]))
    lines = [line for _, _, line in rows]
    if result.success:
        lines.append("STATUS: ORBIT_SUCCESS.")
    else:
        lines.append(f"STATUS: {result.status} ({result.error_code}). {result.error_detail}")
    return "\n".join(lines)


__all__ = [
    "FlightEvent",
    "SimResult",
    "TelemetrySample",
    "format_flight_log",
    "simulate_mission",
]
