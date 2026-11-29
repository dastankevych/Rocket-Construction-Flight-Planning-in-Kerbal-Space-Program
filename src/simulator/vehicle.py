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
from itertools import pairwise
from typing import Any

from simulator.aero import face_sum_table, lift_mach_factors
from simulator.constants import KERBIN_CONSTANTS, KSP_LIFT_CURVES, KSP_LIFT_GLOBALS, SIM_PARAMS
from simulator.mission import DesignError
from simulator.parts import (
    KSP_DRAG_CUBES,
    KSP_DRAG_CUBES_SHROUDED,
    KSP_NODE_SIZE,
    KSP_PARTS_CATALOG,
    PAYLOAD_CATALOG,
    PAYLOAD_CORE_CUBES,
    PAYLOAD_CORE_NODE_SIZE,
    DragCube,
    PartSpec,
    fin_phi_deg,
    pad_azimuth_deg,
    parse_stage_tokens,
    payload_build,
    stage_layout,
)

G0 = KERBIN_CONSTANTS["G0"]


def mounted_cube(spec: PartSpec) -> DragCube:
    """A radial part's drag cube in the rocket's axes. Parts attached by their base (antennas,
    RTG, scanners: radial_mount == "base") lie on their side on the host, so their own top and
    bottom faces look across the flow and two of their side faces along it (which two depends on
    the azimuth: their mean is taken). Measured in KSP: KSPZOO_MICROSAT's RA-2 relay drags as if
    its dish faced sideways (taking its top face upstream overstated the craft's drag by 35 %)."""
    cube = KSP_DRAG_CUBES[spec.token]
    if spec.radial_mount != "base":
        return cube
    n = len(cube.sides)
    mean = (sum(a for a, _ in cube.sides) / n, sum(d for _, d in cube.sides) / n)
    return DragCube(top=mean, bottom=mean, sides=(cube.top, cube.bottom, mean, mean))
# Measured in KSP 1.12: the Terrier flies with its shroud ("Fairing") drag cube even with nothing
# below it, whether it was never attached (KSPSIM_LOWTWR on the pad) or after its decoupler fired
# (KSPSIM_REF upper stage in flight); game drag matches that cube within 2%, the clean one is ~40%
# low. Other engines use the clean cube at the bottom of the stack, as measured for the Swivel.
_ALWAYS_SHROUDED = ("ENG_TERRIER",)
_EPS_FUEL_T = 1e-9
_FIN_DEFLECTION_REF = KSP_LIFT_GLOBALS["FIN_DEFLECTION_LIFT_COEFF"]
# Share of an exposed upstream stack ring ("narrow part on a wide one") that KSP's drag shows,
# measured on the pad (scripts/ksp_calibration/ring_experiment.py: the same Mk1 pod + FL-T100,
# with and without a TD-12, on wide tanks of each size; KSP's own aero model at Mach 0.5/1.2/3):
# 1.875 m Making History parts (bulkhead size1p5) show only 0.16-0.23 of it; 2.5 m and 3.75 m
# tanks 0.84-1.08. The part above the step (tank or decoupler) makes no difference.
RING_SHARE_DEFAULT = 1.0
RING_SHARE_SIZE1P5 = 0.2


def ring_share(lower_token: str) -> float:
    """Fraction of the upstream ring on top of `lower_token` that meets the flow in KSP."""
    spec = KSP_PARTS_CATALOG.get(lower_token)
    if spec is not None and spec.bulkhead.split(",")[0].strip() == "size1p5":
        return RING_SHARE_SIZE1P5
    return RING_SHARE_DEFAULT
_CTRL_FIN_LIFT_FACTOR = (
    KSP_LIFT_GLOBALS["LIFT_MULTIPLIER"]
    * next(v for t, v, *_ in KSP_LIFT_CURVES["Default.lift"] if t >= 0.25)  # ~20 deg max deflection
)


@dataclass
class EngineGroup:
    """`count` identical engines (one catalog part x SYM multiplier)."""

    spec: PartSpec
    count: int

    @property
    def is_srb(self) -> bool:
        return self.spec.category == "srb"

    @property
    def propellant(self) -> str:
        return self.spec.propellant or "LFO"

    @property
    def mdot_max(self) -> float:
        """Full-throttle propellant mass flow of the whole group, t/s."""
        return self.count * self.spec.thrust_vac / (self.spec.isp_vac * G0)

    def isp(self, p_atm: float) -> float:
        s = self.spec
        return s.isp_at(p_atm)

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
    propellant_capacity: dict[str, float]
    propellant_pools: dict[str, float]
    liquid_engines: list[EngineGroup]
    srbs: list[SrbState]
    has_decoupler: bool
    n_reaction_wheels: int
    wheel_torque_knm: float
    # stack parts top-down: (token, mass t); a payload is its command part (payload token) followed
    # by its ballast tanks, as built in the game (simulator.parts.payload_build)
    axial: tuple[tuple[str, float], ...]
    radial: tuple[tuple[str, int], ...]  # side-mounted parts: (token, count)
    sym_fins: int
    unpaired_fins: int  # single fins (no SYM): nothing balances their roll torque
    lone_fin_azimuths: tuple[float, ...]  # where each sits on the pad, deg from north
    lone_fin_specs: tuple[tuple[PartSpec, float], ...]  # (fin PartSpec, pad azimuth deg)
    ctrl_fin_dlc: float  # controllable fin area (count * deflectionLiftCoeff * ctrlSurfaceArea)
    payload_mass_t: float
    payload_torque_knm: float  # built-in wheel of payload / pod / probe command parts
    cost: int

    @property
    def liquid_capacity_t(self) -> float:
        return sum(self.propellant_capacity.values())

    @property
    def liquid_fuel_t(self) -> float:
        return sum(self.propellant_pools.values())

    @property
    def mass_t(self) -> float:
        return self.dry_mass_t + self.liquid_fuel_t + sum(s.fuel_t for s in self.srbs)

    @property
    def liquid_can_fire(self) -> bool:
        return any(self.propellant_pools.get(e.propellant, 0.0) > _EPS_FUEL_T for e in self.liquid_engines)

    @property
    def is_spent(self) -> bool:
        """True when no engine of this stage can produce thrust any more."""
        return not self.liquid_can_fire and all(s.fuel_t <= _EPS_FUEL_T for s in self.srbs)

    @property
    def has_engines(self) -> bool:
        return bool(self.liquid_engines or self.srbs)


def _build_stage(
    number: int, role: str, tokens: list[str], *, top_stage: bool, bottom_stage: bool = True
) -> Stage:
    try:
        summary = parse_stage_tokens(list(tokens))
        layout = stage_layout(summary.items, top_stage=top_stage, bottom_stage=bottom_stage)
        builds = {
            t: payload_build(PAYLOAD_CATALOG[t].m_wet) for t in layout.axial if t in PAYLOAD_CATALOG
        }
    except (KeyError, ValueError) as exc:
        raise DesignError(f"Stage {number}: {exc}") from exc

    dry = payload = wheel_torque = payload_torque = ctrl_fin_dlc = 0.0
    pools: dict[str, float] = {}
    cost = 0
    engines: list[EngineGroup] = []
    srbs: list[SrbState] = []
    n_wheels = sym_fins = unpaired_fins = 0
    lone_fin_items: list[PartSpec] = []
    has_decoupler = False

    for spec, count in summary.items:
        cost += spec.cost * count
        if spec.category == "fuel_tank":
            dry += spec.m_dry * count
            prop = spec.propellant or "LFO"
            pools[prop] = pools.get(prop, 0.0) + spec.fuel_mass * count
        elif spec.category == "liquid_engine":
            dry += spec.m_dry * count
            engines.append(EngineGroup(spec, count))
            if spec.fuel_mass > 0.0:  # integral tank (e.g. ENG_TWINBOAR)
                prop = spec.propellant or "LFO"
                pools[prop] = pools.get(prop, 0.0) + spec.fuel_mass * count
        elif spec.category == "srb":
            dry += spec.m_dry * count
            group = EngineGroup(spec, count)
            srbs.append(SrbState(group, spec.fuel_mass * count))
        else:
            dry += spec.m_dry * count
            if spec.category == "payload":
                payload += spec.m_dry * count
            elif spec.category in ("command_pod", "probe") and spec.wheel_torque_knm > 0.0:
                payload_torque += spec.wheel_torque_knm * count
            elif spec.category == "decoupler" and not spec.is_radial_decoupler:
                has_decoupler = True
            elif spec.category == "control" and spec.wheel_torque_knm > 0.0:
                n_wheels += count
                wheel_torque += spec.wheel_torque_knm * count
            elif spec.category == "aero_fin":
                if spec.fin_ctrl_frac > 0.0 and count >= 2:
                    ctrl_fin_dlc += count * spec.fin_lift_coeff * spec.fin_ctrl_frac
                if count >= 3:
                    sym_fins += count
                elif count == 1:  # a SYM_X2 pair sits 180 deg apart: its roll torques cancel
                    unpaired_fins += count
                    lone_fin_items.append(spec)

    srbs_radial = any(KSP_PARTS_CATALOG[t].category == "srb" for t, _ in layout.radial)
    lone_fin_az = pad_azimuth_deg(fin_phi_deg(0, 1, srbs_radial))
    lone_fin_specs = tuple((spec, lone_fin_az) for spec in lone_fin_items)
    axial: list[tuple[str, float]] = []
    for token in layout.axial:
        if token in builds:
            b = builds[token]
            axial.append((token, b.core_mass_t))
            axial += [(t, KSP_PARTS_CATALOG[t].m_dry + fuel) for t, fuel in b.ballast]
        else:
            axial.append((token, KSP_PARTS_CATALOG[token].m_wet))

    return Stage(
        number=number,
        role=role,
        items=summary.items,
        dry_mass_t=dry,
        propellant_capacity=dict(pools),
        propellant_pools=dict(pools),
        liquid_engines=engines,
        srbs=srbs,
        has_decoupler=has_decoupler,
        n_reaction_wheels=n_wheels,
        wheel_torque_knm=wheel_torque,
        axial=tuple(axial),
        radial=layout.radial,
        sym_fins=sym_fins,
        unpaired_fins=unpaired_fins,
        lone_fin_azimuths=tuple(az for _, az in lone_fin_specs),
        lone_fin_specs=lone_fin_specs,
        ctrl_fin_dlc=ctrl_fin_dlc,
        payload_mass_t=payload,
        payload_torque_knm=payload_torque + sum(b.torque_knm for b in builds.values()),
        cost=cost,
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
    _drag_tables: tuple[list[float], list[float], list[float]] = field(
        default=([0.0], [0.0], [0.0]), repr=False
    )
    _core_radius: float = field(default=0.0, repr=False)
    _wheels: int = field(default=0, repr=False)
    _wheel_torque_knm: float = field(default=0.0, repr=False)
    _passive_torque_knm: float = field(default=0.0, repr=False)
    _ctrl_fin_dlc: float = field(default=0.0, repr=False)
    _unpaired_fins: int = field(default=0, repr=False)
    _body_lift_area: float = field(default=0.0, repr=False)
    _fins: float = field(default=0.0, repr=False)
    _last_pool_mdots: dict[str, float] = field(default_factory=dict, repr=False)

    # ------------------------------------------------------------------ construction
    @classmethod
    def from_rocket_json(cls, rocket: Mapping[str, Any] | list[Any]) -> Vehicle:
        if isinstance(rocket, Mapping) and "rocket" in rocket:
            rocket = rocket["rocket"]
        raw = rocket.get("stages_top_down") if isinstance(rocket, Mapping) else rocket
        if not isinstance(raw, list) or not raw:
            raise DesignError("rocket.stages_top_down must be a non-empty list")
        if len(raw) > SIM_PARAMS["MAX_STAGES"]:
            raise DesignError(f"{len(raw)} stages; at most {SIM_PARAMS['MAX_STAGES']:.0f} allowed")
        stages: list[Stage] = []
        n = len(raw)
        for i, st in enumerate(raw):
            try:
                if isinstance(st, Mapping):
                    parts = st.get("parts")
                    number = int(st.get("stage", n - i))
                    role = str(st.get("role", ""))
                else:
                    parts, number, role = st, n - i, ""
            except (TypeError, ValueError, OverflowError) as exc:
                raise DesignError(f"Stage #{i} is malformed: {exc}") from exc
            if not isinstance(parts, list) or not parts:
                raise DesignError(f"Stage #{i} has no parts")
            if len(parts) > SIM_PARAMS["MAX_TOKENS_PER_STAGE"]:
                raise DesignError(
                    f"Stage #{i} lists {len(parts)} tokens; at most "
                    f"{SIM_PARAMS['MAX_TOKENS_PER_STAGE']:.0f} allowed"
                )
            if not all(isinstance(p, str) for p in parts):
                raise DesignError(f"Stage #{i}: part tokens must be strings")
            stages.append(
                _build_stage(number, role, list(parts), top_stage=i == 0, bottom_stage=i == n - 1)
            )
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
            self._last_pool_mdots = {}
            return 0.0, 0.0, 0.0, []
        thrust = 0.0
        liq_mdot = 0.0
        pool_mdots: dict[str, float] = {}
        if a.liquid_can_fire and throttle > 0.0:
            for e in a.liquid_engines:
                if a.propellant_pools.get(e.propellant, 0.0) > _EPS_FUEL_T:
                    thrust += e.thrust(p_atm, throttle)
                    md = e.mdot_max * throttle
                    liq_mdot += md
                    pool_mdots[e.propellant] = pool_mdots.get(e.propellant, 0.0) + md
        self._last_pool_mdots = pool_mdots
        srb_mdots: list[float] = []
        for s in a.srbs:
            if s.fuel_t > _EPS_FUEL_T:
                thrust += s.group.thrust(p_atm, 1.0)
                srb_mdots.append(s.group.mdot_max)
            else:
                srb_mdots.append(0.0)
        return thrust, liq_mdot + sum(srb_mdots), liq_mdot, srb_mdots

    def time_to_flameout(self, liq_mdot: float, srb_mdots: list[float]) -> float:
        """Seconds until the first active propellant pool of the active stage runs dry."""
        a = self.active
        if a is None:
            return math.inf
        t = math.inf
        if liq_mdot > 0.0:
            if self._last_pool_mdots:
                for prop, p_mdot in self._last_pool_mdots.items():
                    if p_mdot > 0.0:
                        t = min(t, a.propellant_pools.get(prop, 0.0) / p_mdot)
            else:
                t = a.liquid_fuel_t / liq_mdot
        for s, md in zip(a.srbs, srb_mdots):
            if md > 0.0:
                t = min(t, s.fuel_t / md)
        return t

    def burn(self, dt: float, liq_mdot: float, srb_mdots: list[float]) -> None:
        a = self.active
        if a is None:
            return
        if liq_mdot > 0.0:
            if self._last_pool_mdots and abs(sum(self._last_pool_mdots.values()) - liq_mdot) < 1e-6:
                for prop, p_mdot in self._last_pool_mdots.items():
                    rem = max(0.0, a.propellant_pools.get(prop, 0.0) - p_mdot * dt)
                    a.propellant_pools[prop] = 0.0 if rem <= _EPS_FUEL_T else rem
            else:
                # Fallback if called directly without a prior propulsion() call
                rem_total = max(0.0, a.liquid_fuel_t - liq_mdot * dt)
                scale = (rem_total / a.liquid_fuel_t) if a.liquid_fuel_t > _EPS_FUEL_T else 0.0
                for prop in list(a.propellant_pools):
                    val = a.propellant_pools[prop] * scale
                    a.propellant_pools[prop] = 0.0 if val <= _EPS_FUEL_T else val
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
    def _stack_node_sizes(self) -> list[tuple[int | None, int | None]]:
        """(top, bottom) stack-node size class of each attached axial part, top-down."""
        sizes = []
        for s in self.attached:
            for token, _ in s.axial:
                if token in PAYLOAD_CATALOG:
                    core = payload_build(PAYLOAD_CATALOG[token].m_wet).core
                    sizes.append(PAYLOAD_CORE_NODE_SIZE[core])
                else:
                    sizes.append(KSP_NODE_SIZE[token])
        return sizes

    def _stack_cubes(self) -> list[DragCube]:
        """Drag cubes of the attached axial stack, top-down (engines shrouded if not last)."""
        axial = [item for s in self.attached for item in s.axial]
        cubes = []
        for i, (token, _mass) in enumerate(axial):
            if token in PAYLOAD_CATALOG:  # its command part; ballast tanks follow as tanks
                cubes.append(PAYLOAD_CORE_CUBES[payload_build(PAYLOAD_CATALOG[token].m_wet).core])
            elif token in KSP_DRAG_CUBES_SHROUDED and (
                i < len(axial) - 1 or token in _ALWAYS_SHROUDED
            ):
                cubes.append(KSP_DRAG_CUBES_SHROUDED[token])
            else:
                cubes.append(KSP_DRAG_CUBES[token])
        return cubes

    def _refresh_aero(self) -> None:
        """Recompute per-configuration values (drag cube, wheels, fins); they change at staging.

        Stack occlusion follows KSP: only the top part's top face and the bottom part's bottom face
        meet the flow head-on, plus the exposed ring wherever a wider part sits under a narrower
        one (e.g. a 2.5 m tank below a 1.25 m stage) or vice versa. Every part's side faces are
        exposed; radial parts add their whole cubes, while fins act as lifting surfaces.
        """
        key = len(self.attached)
        if key == self._aero_key:
            return
        cubes = self._stack_cubes()
        ring_min = SIM_PARAMS["RING_MIN_AREA_M2"]
        tip: list[tuple[float, float]] = []
        tail: list[tuple[float, float]] = []
        side: list[tuple[float, float]] = []
        if cubes:
            tip.append(cubes[0].top)
            tail.append(cubes[-1].bottom)
            sizes = self._stack_node_sizes()
            stack_tokens = [token for s in self.attached for token, _ in s.axial]
            for (upper, lower), (su, sl), lower_tok in zip(
                pairwise(cubes), pairwise(sizes), stack_tokens[1:], strict=True
            ):
                # A wider lower part shows an upstream ring only if the touching nodes differ in
                # size class; downstream rings (wider upper part) always count. Measured in KSP:
                # KSPZOO_NOSE's Thumper under a TD-12 shows no ring, KSPZOO_PROBE's RC-001S lip
                # over its FL-T100 does (subsonic drag 0.98 with it, 1.04 without). How much of
                # the ring the game shows: ring_share (scripts/ksp_calibration/ring_experiment.py).
                if su[1] != sl[0] and lower.top[0] - upper.bottom[0] > ring_min:
                    share = ring_share(lower_tok)
                    tip.append((share * (lower.top[0] - upper.bottom[0]), lower.top[1]))
                if upper.bottom[0] - lower.top[0] > ring_min:
                    tail.append((upper.bottom[0] - lower.top[0], upper.bottom[1]))
            for cube in cubes:
                side.extend((a / 4.0, d) for a, d in cube.sides)
        core = max(
            [SIM_PARAMS["DEFAULT_STACK_AREA_M2"]] + [max(c.top[0], c.bottom[0]) for c in cubes]
        )
        frontal = core
        # KSP body lift: every stack part except payload pod, unattached-only pods and parachutes
        # (body_lift_mult == 0); radial parts are partly occluded by the core. Fins are lifting
        # surfaces instead (no drag cube in KSP either).
        axial = [token for s in self.attached for token, _ in s.axial]
        body_lift = SIM_PARAMS["BODY_LIFT_AREA_PER_SIDE"] * sum(
            KSP_PARTS_CATALOG[token].body_lift_mult * sum(a for a, _ in cube.sides) / 4.0
            for token, cube in zip(axial, cubes, strict=True)
            if token not in PAYLOAD_CATALOG
        )
        fins = 0.0
        for s in self.attached:
            for token, count in s.radial:
                spec = KSP_PARTS_CATALOG[token]
                if spec.category == "aero_fin":
                    fins += count * (spec.fin_lift_coeff / _FIN_DEFLECTION_REF)
                    continue
                cube = mounted_cube(spec)
                body_lift += (
                    SIM_PARAMS["BODY_LIFT_AREA_PER_RADIAL_SIDE"]
                    * spec.body_lift_mult
                    * count
                    * sum(a for a, _ in cube.sides)
                    / 4.0
                )
                tip.append((cube.top[0] * count, cube.top[1]))
                tail.append((cube.bottom[0] * count, cube.bottom[1]))
                side.extend((a * count / 4.0, d) for a, d in cube.sides)
                frontal += cube.top[0] * count
        self._frontal = frontal
        self._body_lift_area = body_lift
        self._fins = fins
        self._core_radius = math.sqrt(core / math.pi)
        self._wheels = sum(s.n_reaction_wheels for s in self.attached)
        self._wheel_torque_knm = sum(s.wheel_torque_knm for s in self.attached)
        self._passive_torque_knm = sum(s.payload_torque_knm for s in self.attached)
        self._ctrl_fin_dlc = sum(s.ctrl_fin_dlc for s in self.attached)
        self._unpaired_fins = sum(s.unpaired_fins for s in self.attached)
        self._drag_tables = (face_sum_table(tip), face_sum_table(tail), face_sum_table(side))
        self._aero_key = key

    def frontal_area_m2(self) -> float:
        self._refresh_aero()
        return self._frontal

    def lift_geometry(self) -> tuple[float, float]:
        """(KSP body-lift area m^2, effective fin count scaled to Basic Fin) for lift_coefficients."""
        self._refresh_aero()
        return self._body_lift_area, self._fins

    def drag_tables(self) -> tuple[list[float], list[float], list[float]]:
        """Mach-tabulated KSP face sums (tip, tail, one side) for aero.area_drag."""
        self._refresh_aero()
        return self._drag_tables

    def core_radius_m(self) -> float:
        self._refresh_aero()
        return self._core_radius

    # ------------------------------------------------------------------ stability & control
    def has_stable_fins(self) -> bool:
        """Symmetric (x3+) fins on the bottom-most attached stage move CoP behind CoM."""
        return bool(self.attached) and self.attached[-1].sym_fins >= 3

    def unpaired_fin_count(self) -> int:
        """Fins without a mirror partner (a lone fin): their lift rolls the rocket."""
        self._refresh_aero()
        return self._unpaired_fins

    def roll_inertia_kgm2(self) -> float:
        """Roll moment of inertia: solid cylinder of the core radius, kg*m^2."""
        r = self.core_radius_m()
        return 0.5 * self.mass_t * 1000.0 * r * r

    def reaction_wheels(self) -> int:
        self._refresh_aero()
        return self._wheels

    def gimbal_side_force_kN(self, p_atm: float, throttle: float) -> float:
        """Max lateral control force from gimballed burning engines (liquid and SRB), kN."""
        a = self.active
        if a is None:
            return 0.0
        force = 0.0
        if a.liquid_can_fire and throttle > 0.0:
            for e in a.liquid_engines:
                if e.spec.gimbal_deg > 0.0 and a.propellant_pools.get(e.propellant, 0.0) > _EPS_FUEL_T:
                    force += e.thrust(p_atm, throttle) * math.sin(math.radians(e.spec.gimbal_deg))
        for s in a.srbs:
            if s.fuel_t > _EPS_FUEL_T and s.group.spec.gimbal_deg > 0.0:
                force += s.group.thrust(p_atm, 1.0) * math.sin(math.radians(s.group.spec.gimbal_deg))
        return force

    def aero_control_side_force_kN(self, q: float, mach: float) -> float:
        """Max lateral control force from controllable fins (AV-R8, Delta-Deluxe, Tail Fin), kN."""
        self._refresh_aero()
        if q <= 0.0 or self._ctrl_fin_dlc <= 0.0:
            return 0.0
        return (
            0.5
            * self._ctrl_fin_dlc
            * q
            * _CTRL_FIN_LIFT_FACTOR
            * lift_mach_factors(mach)[1]
        )

    def control_side_force_kN(
        self, p_atm: float, throttle: float, *, q: float = 0.0, mach: float = 0.0
    ) -> float:
        """Force-equivalent authority resisting aerodynamic overturning, kN.

        Gimbal side force + controllable fins + reaction wheels + built-in pod/probe wheels,
        torques converted to side force over CONTROL_LEVER_M.
        """
        self._refresh_aero()
        torque = self._wheel_torque_knm + self._passive_torque_knm
        return (
            self.gimbal_side_force_kN(p_atm, throttle)
            + self.aero_control_side_force_kN(q, mach)
            + torque / SIM_PARAMS["CONTROL_LEVER_M"]
        )

    def has_pitch_authority(
        self, p_atm: float, throttle: float, *, q: float = 0.0, mach: float = 0.0
    ) -> bool:
        self._refresh_aero()
        return (
            self._wheel_torque_knm > 0.0
            or self.gimbal_side_force_kN(p_atm, throttle) > 0.0
            or (q > 0.0 and self._ctrl_fin_dlc > 0.0)
        )

    def roll_authority_dps2(self, p_atm: float, throttle: float) -> float:
        """Max roll acceleration from reaction wheels and differential gimbal, deg/s^2."""
        self._refresh_aero()
        r = self.core_radius_m()
        inertia = self.roll_inertia_kgm2()
        torque_nm = 1000.0 * (self._wheel_torque_knm + self._passive_torque_knm)
        a = self.active
        if a is not None:
            if a.liquid_can_fire and throttle > 0.0:
                for e in a.liquid_engines:
                    if (
                        e.count >= 2
                        and e.spec.gimbal_deg > 0.0
                        and a.propellant_pools.get(e.propellant, 0.0) > _EPS_FUEL_T
                    ):
                        side_n = (
                            e.thrust(p_atm, throttle)
                            * 1000.0
                            * math.sin(math.radians(e.spec.gimbal_deg))
                        )
                        torque_nm += side_n * r
            for s in a.srbs:
                if s.fuel_t > _EPS_FUEL_T and s.group.count >= 2 and s.group.spec.gimbal_deg > 0.0:
                    side_n = (
                        s.group.thrust(p_atm, 1.0)
                        * 1000.0
                        * math.sin(math.radians(s.group.spec.gimbal_deg))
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
            active_liq = [e for e in s.liquid_engines if s.propellant_pools.get(e.propellant, 0.0) > 0.0]
            usable_liq = sum(
                s.propellant_pools.get(prop, 0.0)
                for prop in {e.propellant for e in active_liq}
            )
            impulse = 0.0
            fuel = 0.0
            if usable_liq > 0.0 and active_liq:
                flow = sum(e.mdot_max for e in active_liq)
                isp = sum(e.mdot_max * e.spec.isp_vac for e in active_liq) / flow
                impulse += usable_liq * isp
                fuel += usable_liq
            for srb in s.srbs:
                if srb.fuel_t > 0.0:
                    impulse += srb.fuel_t * srb.group.spec.isp_vac
                    fuel += srb.fuel_t
            if fuel > 0.0 and m - fuel > 0.0:
                dv += (impulse / fuel) * G0 * math.log(m / (m - fuel))
            m -= fuel
            if s.has_decoupler and idx > 0:
                m = sum(st.mass_t for st in self.stages[:idx] if st in self.attached)
        return dv
