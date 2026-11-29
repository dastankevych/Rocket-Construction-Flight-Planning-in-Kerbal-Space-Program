"""Mutable vehicle model built from `<rocket>.stages_top_down`, with KSP staging semantics.

Units: tonnes, kN, metres, seconds (kN / t = m/s^2, kN / (m/s) = t/s).

KSP rules reproduced here:
* Liquid engines have a fixed mass flow at full throttle, mdot = F_vac / (Isp_vac * g0). Thrust
  varies with ambient pressure through Isp (linear between Isp_vac at 0 atm and Isp_asl at 1 atm).
* Liquid engines drink only from tanks of their own stage (TD-12 decouplers block crossfeed).
* SRBs burn only their own solid fuel at 100% thrust and cannot be throttled or shut down.
  Empty SRB casings stay attached until their stage is decoupled.
* Staging fires when every engine of the active stage has flamed out. A stage with a DECOUPLER
  is jettisoned together with everything still hanging below it; without a decoupler the spent
  stage stays attached as dead mass (and drag) while the next stage's engines ignite.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from simulator.aero import cube_cd
from simulator.constants import KERBIN_CONSTANTS, SIM_PARAMS
from simulator.mission import DesignError
from simulator.parts import PartSpec, parse_stage_tokens

G0 = KERBIN_CONSTANTS["G0"]
_EPS_FUEL_T = 1e-9


@dataclass
class EngineGroup:
    """`count` identical engines (one catalog part x SYM multiplier)."""

    spec: PartSpec
    count: int

    @property
    def is_srb(self) -> bool:
        return self.spec.category == "srb"

    @property
    def mdot_max(self) -> float:
        """Full-throttle propellant mass flow of the whole group, t/s."""
        return self.count * self.spec.thrust_vac / (self.spec.isp_vac * G0)

    def isp(self, p_atm: float) -> float:
        s = self.spec
        return max(0.001, s.isp_vac + (s.isp_asl - s.isp_vac) * p_atm)

    def thrust(self, p_atm: float, throttle: float = 1.0) -> float:
        """Group thrust at ambient pressure `p_atm`, kN."""
        return self.mdot_max * throttle * self.isp(p_atm) * G0


@dataclass
class SrbState:
    group: EngineGroup
    fuel_t: float


@dataclass(eq=False)  # identity semantics: two stages with identical parts are still distinct
class Stage:
    number: int
    role: str
    items: tuple[tuple[PartSpec, int], ...]
    dry_mass_t: float
    liquid_capacity_t: float
    liquid_fuel_t: float
    liquid_engines: list[EngineGroup]
    srbs: list[SrbState]
    has_decoupler: bool
    n_reaction_wheels: int
    has_nosecone: bool
    tank_area_m2: float
    radial_srb_area_m2: float
    core_srb_area_m2: float
    sym_fins: int
    asym_fins: int
    payload_mass_t: float
    cost: int
    side_area_m2: float = 0.0  # one drag-cube side face: sum of part length x diameter

    @property
    def mass_t(self) -> float:
        return self.dry_mass_t + self.liquid_fuel_t + sum(s.fuel_t for s in self.srbs)

    @property
    def liquid_can_fire(self) -> bool:
        return bool(self.liquid_engines) and self.liquid_fuel_t > _EPS_FUEL_T

    @property
    def is_spent(self) -> bool:
        """True when no engine of this stage can produce thrust any more."""
        return not self.liquid_can_fire and all(s.fuel_t <= _EPS_FUEL_T for s in self.srbs)

    @property
    def has_engines(self) -> bool:
        return bool(self.liquid_engines or self.srbs)


def _build_stage(number: int, role: str, tokens: list[str]) -> Stage:
    try:
        summary = parse_stage_tokens(list(tokens))
    except (KeyError, ValueError) as exc:
        raise DesignError(f"Stage {number}: {exc}") from exc

    dry = liquid = payload = 0.0
    cost = 0
    engines: list[EngineGroup] = []
    srbs: list[SrbState] = []
    tank_area = 0.0
    srb_groups: list[EngineGroup] = []
    n_wheels = sym_fins = asym_fins = 0
    has_decoupler = has_nosecone = False

    side_area = 0.0
    bulk = SIM_PARAMS["PART_BULK_DENSITY_T_M3"]
    stack_area = max(
        [SIM_PARAMS["DEFAULT_STACK_AREA_M2"]] + [sp.drag_area for sp, _ in summary.items]
    )
    for spec, count in summary.items:
        cost += spec.cost * count
        if spec.category != "aero_fin":
            # Approximate length from the part's volume; side face = length x diameter.
            area = spec.drag_area if spec.drag_area > 0.0 else stack_area
            length = spec.m_wet / (bulk * area)
            side_area += count * length * 2.0 * math.sqrt(area / math.pi)
        if spec.category == "fuel_tank":
            dry += spec.m_dry * count
            liquid += spec.fuel_mass * count
            tank_area = max(tank_area, spec.drag_area)
        elif spec.category == "liquid_engine":
            dry += spec.m_dry * count
            engines.append(EngineGroup(spec, count))
        elif spec.category == "srb":
            dry += spec.m_dry * count
            group = EngineGroup(spec, count)
            srbs.append(SrbState(group, spec.fuel_mass * count))
            srb_groups.append(group)
        else:
            dry += spec.m_dry * count
            if spec.category == "payload":
                payload += spec.m_dry * count
            elif spec.category == "decoupler":
                has_decoupler = True
            elif spec.category == "control":
                n_wheels += count
            elif spec.category == "aero_nosecone":
                has_nosecone = True
            elif spec.category == "aero_fin":
                if count >= 3:
                    sym_fins += count
                else:
                    asym_fins += count

    # SRBs are radial strap-ons when mirrored (x2+) or mounted beside a liquid core;
    # a lone SRB in a stage without tanks/engines is the core stack itself.
    has_liquid_core = bool(engines) or liquid > 0.0
    radial = core = 0.0
    for g in srb_groups:
        if g.count >= 2 or has_liquid_core:
            radial += g.spec.drag_area * g.count
        else:
            core = max(core, g.spec.drag_area)

    return Stage(
        number=number,
        role=role,
        items=summary.items,
        dry_mass_t=dry,
        liquid_capacity_t=liquid,
        liquid_fuel_t=liquid,
        liquid_engines=engines,
        srbs=srbs,
        has_decoupler=has_decoupler,
        n_reaction_wheels=n_wheels,
        has_nosecone=has_nosecone,
        tank_area_m2=tank_area,
        radial_srb_area_m2=radial,
        core_srb_area_m2=core,
        sym_fins=sym_fins,
        asym_fins=asym_fins,
        payload_mass_t=payload,
        cost=cost,
        side_area_m2=side_area,
    )


@dataclass
class StagingEvent:
    spent_stage: int
    separated: bool
    next_stage: int | None


@dataclass
class Vehicle:
    stages: list[Stage]  # top-down, immutable order
    attached: list[Stage] = field(default_factory=list)
    active_idx: int | None = None  # index into `stages` of the firing stage
    _aero_key: int = field(default=-1, repr=False)
    _frontal: float = field(default=0.0, repr=False)
    _faces: tuple[float, float, float] = field(default=(0.0, 0.0, 0.0), repr=False)
    _core_radius: float = field(default=0.0, repr=False)
    _wheels: int = field(default=0, repr=False)
    _asym_fins: int = field(default=0, repr=False)

    # ------------------------------------------------------------------ construction
    @classmethod
    def from_rocket_json(cls, rocket: Mapping[str, Any] | list[Any]) -> Vehicle:
        if isinstance(rocket, Mapping) and "rocket" in rocket:
            rocket = rocket["rocket"]
        raw = rocket.get("stages_top_down") if isinstance(rocket, Mapping) else rocket
        if not isinstance(raw, list) or not raw:
            raise DesignError("rocket.stages_top_down must be a non-empty list")
        stages: list[Stage] = []
        n = len(raw)
        for i, st in enumerate(raw):
            if isinstance(st, Mapping):
                parts = st.get("parts")
                number = int(st.get("stage", n - i))
                role = str(st.get("role", ""))
            else:
                parts, number, role = st, n - i, ""
            if not isinstance(parts, list) or not parts:
                raise DesignError(f"Stage #{i} has no parts")
            stages.append(_build_stage(number, role, [str(p) for p in parts]))
        v = cls(stages=stages, attached=list(stages), active_idx=len(stages) - 1)
        if not any(s.has_engines for s in stages):
            raise DesignError("Rocket has no engines")
        v._skip_spent_stages()
        return v

    # ------------------------------------------------------------------ static properties
    @property
    def cost(self) -> int:
        return sum(s.cost for s in self.stages)

    @property
    def payload_mass_t(self) -> float:
        return sum(s.payload_mass_t for s in self.stages)

    def part_tokens(self) -> set[str]:
        return {spec.token for s in self.stages for spec, _ in s.items}

    # ------------------------------------------------------------------ dynamic properties
    @property
    def active(self) -> Stage | None:
        return None if self.active_idx is None else self.stages[self.active_idx]

    @property
    def active_stage_number(self) -> int | None:
        a = self.active
        return None if a is None else a.number

    @property
    def mass_t(self) -> float:
        return sum(s.mass_t for s in self.attached)

    @property
    def has_propellant(self) -> bool:
        return self.active is not None

    def propulsion(self, p_atm: float, throttle: float) -> tuple[float, float, float, list[float]]:
        """(thrust kN, total mdot t/s, liquid mdot t/s, per-SRB mdot t/s) of the active stage."""
        a = self.active
        if a is None:
            return 0.0, 0.0, 0.0, []
        thrust = 0.0
        liq_mdot = 0.0
        if a.liquid_can_fire and throttle > 0.0:
            for e in a.liquid_engines:
                thrust += e.thrust(p_atm, throttle)
                liq_mdot += e.mdot_max * throttle
        srb_mdots: list[float] = []
        for s in a.srbs:
            if s.fuel_t > _EPS_FUEL_T:
                thrust += s.group.thrust(p_atm, 1.0)
                srb_mdots.append(s.group.mdot_max)
            else:
                srb_mdots.append(0.0)
        return thrust, liq_mdot + sum(srb_mdots), liq_mdot, srb_mdots

    def time_to_flameout(self, liq_mdot: float, srb_mdots: list[float]) -> float:
        """Seconds until the first propellant pool of the active stage runs dry."""
        a = self.active
        if a is None:
            return math.inf
        t = math.inf
        if liq_mdot > 0.0:
            t = a.liquid_fuel_t / liq_mdot
        for s, md in zip(a.srbs, srb_mdots):
            if md > 0.0:
                t = min(t, s.fuel_t / md)
        return t

    def burn(self, dt: float, liq_mdot: float, srb_mdots: list[float]) -> None:
        a = self.active
        if a is None:
            return
        a.liquid_fuel_t = max(0.0, a.liquid_fuel_t - liq_mdot * dt)
        if a.liquid_fuel_t <= _EPS_FUEL_T:
            a.liquid_fuel_t = 0.0
        for s, md in zip(a.srbs, srb_mdots):
            s.fuel_t = max(0.0, s.fuel_t - md * dt)
            if s.fuel_t <= _EPS_FUEL_T:
                s.fuel_t = 0.0

    def stage_if_spent(self) -> list[StagingEvent]:
        """Advance staging while the active stage is spent. Returns the staging events."""
        events: list[StagingEvent] = []
        while self.active is not None and self.active.is_spent:
            spent_idx = self.active_idx
            spent = self.stages[spent_idx]
            has_stage_above = spent_idx > 0
            separated = spent.has_decoupler and has_stage_above
            if separated:
                # Decoupler sits on top of the spent stage: drop it and everything below it.
                self.attached = list(self.stages[:spent_idx])
            self.active_idx = spent_idx - 1 if has_stage_above else None
            events.append(StagingEvent(spent.number, separated, self.active_stage_number))
        return events

    def _skip_spent_stages(self) -> None:
        """At build time, move activation past bottom stages that can never fire."""
        while self.active is not None and self.active.is_spent and self.active_idx > 0:
            self.active_idx -= 1

    # ------------------------------------------------------------------ aerodynamics
    def _refresh_aero(self) -> None:
        """Recompute per-configuration values (aero faces, wheels, fins); they change at staging."""
        key = len(self.attached)
        if key == self._aero_key:
            return
        core = SIM_PARAMS["DEFAULT_STACK_AREA_M2"]
        radial = side = 0.0
        fins = 0
        for s in self.attached:
            core = max(core, s.tank_area_m2, s.core_srb_area_m2)
            radial += s.radial_srb_area_m2
            fins += s.sym_fins + s.asym_fins
            side += s.side_area_m2
        frontal = core + radial + fins * SIM_PARAMS["FIN_DRAG_AREA_M2"]
        has_nose = any(s.has_nosecone for s in self.attached)
        nose = SIM_PARAMS["NOSECONE_DRAG_FACTOR"] if has_nose else 1.0
        self._frontal = frontal
        self._core_radius = math.sqrt(core / math.pi)
        self._wheels = sum(s.n_reaction_wheels for s in self.attached)
        self._asym_fins = sum(s.asym_fins for s in self.attached)
        self._faces = (
            nose * frontal * cube_cd(SIM_PARAMS["CUBE_TIP_DRAG"]),
            nose * frontal * cube_cd(SIM_PARAMS["CUBE_TAIL_DRAG"]),
            nose * side * cube_cd(SIM_PARAMS["CUBE_SIDE_DRAG"]),
        )
        self._aero_key = key

    def frontal_area_m2(self) -> float:
        self._refresh_aero()
        return self._frontal

    def drag_faces(self) -> tuple[float, float, float]:
        """(tip, tail, one side) face area x DRAG_CD(cube drag), m^2, nosecone factor applied."""
        self._refresh_aero()
        return self._faces

    def core_radius_m(self) -> float:
        self._refresh_aero()
        return self._core_radius

    # ------------------------------------------------------------------ stability & control
    def has_stable_fins(self) -> bool:
        """Symmetric (x3+) fins on the bottom-most attached stage move CoP behind CoM."""
        return bool(self.attached) and self.attached[-1].sym_fins >= 3

    def asymmetric_fin_count(self) -> int:
        self._refresh_aero()
        return self._asym_fins

    def reaction_wheels(self) -> int:
        self._refresh_aero()
        return self._wheels

    def gimbal_side_force_kN(self, p_atm: float, throttle: float) -> float:
        """Max lateral control force from gimballed, burning liquid engines, kN."""
        a = self.active
        if a is None or not a.liquid_can_fire or throttle <= 0.0:
            return 0.0
        return sum(
            e.thrust(p_atm, throttle) * math.sin(math.radians(e.spec.gimbal_deg))
            for e in a.liquid_engines
        )

    def control_side_force_kN(self, p_atm: float, throttle: float) -> float:
        """Force-equivalent authority resisting aerodynamic overturning, kN.

        Gimbal side force + REACTION_WHEEL torque + the command pod / probe core's small built-in
        wheel, torques converted to side force over CONTROL_LEVER_M. The built-in wheel can hold
        against small aero moments but is too weak to steer a launch vehicle (see
        `has_pitch_authority`).
        """
        torque = (
            self.reaction_wheels() * SIM_PARAMS["REACTION_WHEEL_TORQUE_KNM"]
            + SIM_PARAMS["COMMAND_POD_TORQUE_KNM"]
        )
        return self.gimbal_side_force_kN(p_atm, throttle) + torque / SIM_PARAMS["CONTROL_LEVER_M"]

    def has_pitch_authority(self, p_atm: float, throttle: float) -> bool:
        return self.reaction_wheels() > 0 or self.gimbal_side_force_kN(p_atm, throttle) > 0.0

    def roll_authority_dps2(self, p_atm: float, throttle: float) -> float:
        """Max roll acceleration from reaction wheels and differential gimbal, deg/s^2.

        A single gimballed engine on the centreline cannot produce roll torque (as in KSP);
        two or more engines in one group can, through differential gimbal.
        """
        mass_kg = self.mass_t * 1000.0
        r = self.core_radius_m()
        inertia = 0.5 * mass_kg * r * r  # solid cylinder about its long axis, kg*m^2
        torque_nm = self.reaction_wheels() * SIM_PARAMS["REACTION_WHEEL_TORQUE_KNM"] * 1000.0
        a = self.active
        if a is not None and a.liquid_can_fire and throttle > 0.0:
            for e in a.liquid_engines:
                if e.count >= 2 and e.spec.gimbal_deg > 0.0:
                    side_n = (
                        e.thrust(p_atm, throttle)
                        * 1000.0
                        * math.sin(math.radians(e.spec.gimbal_deg))
                    )
                    torque_nm += side_n * r
        return math.degrees(torque_nm / inertia) if inertia > 0.0 else 0.0

    # ------------------------------------------------------------------ reporting
    def remaining_dv_vac(self) -> float:
        """Ideal vacuum delta-v left in the firing sequence (sim propellant rules), m/s."""
        if self.active_idx is None:
            return 0.0
        m = self.mass_t
        dv = 0.0
        for idx in range(self.active_idx, -1, -1):
            s = self.stages[idx]
            usable_liq = s.liquid_fuel_t if s.liquid_engines else 0.0
            impulse = 0.0
            fuel = 0.0
            if usable_liq > 0.0:
                flow = sum(e.mdot_max for e in s.liquid_engines)
                isp = sum(e.mdot_max * e.spec.isp_vac for e in s.liquid_engines) / flow
                impulse += usable_liq * isp
                fuel += usable_liq
            for srb in s.srbs:
                impulse += srb.fuel_t * srb.group.spec.isp_vac
                fuel += srb.fuel_t
            if fuel > 0.0 and m - fuel > 0.0:
                dv += (impulse / fuel) * G0 * math.log(m / (m - fuel))
            m -= fuel
            if s.has_decoupler and idx > 0:
                m = sum(st.mass_t for st in self.stages[:idx] if st in self.attached)
        return dv
