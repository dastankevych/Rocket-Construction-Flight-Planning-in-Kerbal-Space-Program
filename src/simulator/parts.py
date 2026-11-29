"""Unified KSP parts catalog, discrete payload tokens, passport vectors, and stage token parser."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

from simulator.constants import (
    KERBIN_CONSTANTS,
    PASSPORT_SCALES,
    SIM_PARAMS,
    SYMMETRY_TOKENS,
)


@dataclass(frozen=True)
class DragCube:
    top: tuple[float, float]
    bottom: tuple[float, float]
    sides: tuple[tuple[float, float], ...]


def _parse_drag_cube(raw: dict[str, object]) -> DragCube:
    return DragCube(
        top=(float(raw["top"][0]), float(raw["top"][1])),  # type: ignore[index]
        bottom=(float(raw["bottom"][0]), float(raw["bottom"][1])),  # type: ignore[index]
        sides=tuple((float(s[0]), float(s[1])) for s in raw["sides"]),  # type: ignore[attr-defined]
    )


@dataclass(frozen=True)
class PartSpec:
    """Single canonical KSP part specification."""

    token: str
    display_name: str
    category: str
    m_wet: float
    m_dry: float
    thrust_asl: float = 0.0
    thrust_vac: float = 0.0
    isp_asl: float = 0.0
    isp_vac: float = 0.0
    isp_zero_atm: float = 0.0  # pressure (atm) of the atmosphereCurve's last key (Isp 0.001)
    isp_curve: tuple[tuple[float, float, float, float], ...] = ()  # explicit FloatCurve keys if >3 or curved
    cost: int = 0
    drag_area: float = 0.0
    gimbal_deg: float = 0.0
    throttleable: bool = False
    role: str = ""
    ksp_name: str = ""
    bulkhead: str = ""
    propellant: str = ""
    pack: str = "Squad"
    attach_mode: str = "stack"  # stack | top_only | bottom_only | radial
    node_sizes: tuple[int | None, int | None] = (None, None)
    length_m: float | None = None
    wheel_torque_knm: float = 0.0
    fin_lift_coeff: float = 0.0
    fin_ctrl_frac: float = 0.0
    fin_col_out_m: float = 0.0
    body_lift_mult: float = 1.0
    is_radial_decoupler: bool = False
    is_rcs: bool = False
    radial_mount: str = ""  # radial parts: "upright" (side node) or "base" (lies on its side)
    drag_cube: DragCube | None = None
    drag_cube_shrouded: DragCube | None = None
    drag_cube_procedural: bool = False

    @property
    def fuel_mass(self) -> float:
        return round(self.m_wet - self.m_dry, 6)

    def isp_at(self, p_atm: float) -> float:
        """Isp (s) at ambient pressure, as KSP evaluates the engine's atmosphereCurve."""
        if self.isp_curve:
            keys = self.isp_curve
            if p_atm <= keys[0][0]:
                return max(0.001, keys[0][1])
            if p_atm >= keys[-1][0]:
                return max(0.001, keys[-1][1])
            for i in range(len(keys) - 1):
                t0, v0, _, out0 = keys[i]
                t1, v1, in1, _ = keys[i + 1]
                if p_atm <= t1:
                    span = t1 - t0
                    x = (p_atm - t0) / span
                    x2 = x * x
                    x3 = x2 * x
                    return max(
                        0.001,
                        (2.0 * x3 - 3.0 * x2 + 1.0) * v0
                        + (x3 - 2.0 * x2 + x) * span * out0
                        + (-2.0 * x3 + 3.0 * x2) * v1
                        + (x3 - x2) * span * in1,
                    )
        vac, asl = self.isp_vac, self.isp_asl
        if p_atm <= 0.0:
            return vac
        m01 = asl - vac
        if self.isp_zero_atm <= 1.0:  # no third key known: linear
            return max(0.001, vac + m01 * p_atm)
        span = self.isp_zero_atm - 1.0
        m12 = (0.001 - asl) / span
        t1 = 0.5 * (m01 + m12)
        if p_atm <= 1.0:
            x, y0, y1, a, b, dt = p_atm, vac, asl, m01, t1, 1.0
        elif p_atm < self.isp_zero_atm:
            x, y0, y1, a, b, dt = (p_atm - 1.0) / span, asl, 0.001, t1, m12, span
        else:
            return 0.001
        x2 = x * x
        x3 = x2 * x
        return max(
            0.001,
            (2 * x3 - 3 * x2 + 1) * y0
            + (x3 - 2 * x2 + x) * dt * a
            + (-2 * x3 + 3 * x2) * y1
            + (x3 - x2) * dt * b,
        )


def _load_parts_catalog() -> dict[str, PartSpec]:
    """Load the unified curated KSP rocket & satellite parts catalog from JSON."""
    catalog_path = Path(__file__).with_name("ksp_parts_catalog.json")
    raw_items = json.loads(catalog_path.read_text(encoding="utf-8"))
    out: dict[str, PartSpec] = {}
    for item in raw_items:
        raw_curve = item.get("isp_curve")
        isp_curve = (
            tuple((float(k[0]), float(k[1]), float(k[2]), float(k[3])) for k in raw_curve)
            if raw_curve
            else ()
        )
        raw_dc = item.get("drag_cube")
        raw_dcs = item.get("drag_cube_shrouded")
        raw_ns = item.get("node_sizes") or [None, None]
        node_sizes = (
            None if raw_ns[0] is None else int(raw_ns[0]),
            None if raw_ns[1] is None else int(raw_ns[1]),
        )
        length = item.get("length_m")
        out[item["token"]] = PartSpec(
            token=item["token"],
            display_name=item["display_name"],
            category=item["category"],
            m_wet=float(item["m_wet"]),
            m_dry=float(item["m_dry"]),
            thrust_asl=float(item.get("thrust_asl", 0.0)),
            thrust_vac=float(item.get("thrust_vac", 0.0)),
            isp_asl=float(item.get("isp_asl", 0.0)),
            isp_vac=float(item.get("isp_vac", 0.0)),
            isp_zero_atm=float(item.get("isp_zero_atm", 0.0)),
            isp_curve=isp_curve,
            cost=int(item.get("cost", 0)),
            drag_area=float(item.get("drag_area", 0.0)),
            gimbal_deg=float(item.get("gimbal_deg", 0.0)),
            throttleable=bool(item.get("throttleable", False)),
            role=str(item.get("role", "")),
            ksp_name=str(item.get("ksp_name", "")),
            bulkhead=str(item.get("bulkhead", "")),
            propellant=str(item.get("propellant", "")),
            pack=str(item.get("pack", "Squad")),
            attach_mode=str(item.get("attach_mode", "stack")),
            node_sizes=node_sizes,
            length_m=None if length is None else float(length),
            wheel_torque_knm=float(item.get("wheel_torque_knm", 0.0)),
            fin_lift_coeff=float(item.get("fin_lift_coeff", 0.0)),
            fin_ctrl_frac=float(item.get("fin_ctrl_frac", 0.0)),
            fin_col_out_m=float(item.get("fin_col_out_m", 0.0)),
            body_lift_mult=float(item.get("body_lift_mult", 1.0)),
            is_radial_decoupler=bool(item.get("is_radial_decoupler", False)),
            is_rcs=bool(item.get("is_rcs", False)),
            radial_mount=str(item.get("radial_mount", "")),
            drag_cube=_parse_drag_cube(raw_dc) if raw_dc is not None else None,
            drag_cube_shrouded=_parse_drag_cube(raw_dcs) if raw_dcs is not None else None,
            drag_cube_procedural=bool(item.get("drag_cube_procedural", False)),
        )
    return out


# Canonical catalog of base KSP rocket & satellite parts (symmetry specified separately via SYM_X*).
KSP_PARTS_CATALOG: dict[str, PartSpec] = _load_parts_catalog()

# Discretized payload tokens PAYLOAD_0.1T .. PAYLOAD_10.0T (step 0.1t).
PAYLOAD_CATALOG: dict[str, PartSpec] = {
    f"PAYLOAD_{tenths / 10:.1f}T": PartSpec(
        token=f"PAYLOAD_{tenths / 10:.1f}T",
        display_name=f"Payload ({tenths / 10:.1f} t)",
        category="payload",
        m_wet=round(tenths / 10.0, 1),
        m_dry=round(tenths / 10.0, 1),
        cost=0,
        role="Discretized mission payload mass token",
    )
    for tenths in range(1, 101)
}


# ---------------------------------------------------------------------------------------------
# KSP 1.12.5 geometry and drag cubes, sourced from KSP GameData + PartDatabase.cfg via
# scripts/extract_ksp_parts.py (stored in ksp_parts_catalog.json; zero runtime game dependency).
# Engines get their clean cube at the bottom of the stack and their shrouded ("Fairing") cube
# when a part hangs below them.
KSP_DRAG_CUBES: dict[str, DragCube] = {
    tok: spec.drag_cube
    for tok, spec in KSP_PARTS_CATALOG.items()
    if spec.drag_cube is not None
}
KSP_DRAG_CUBES_SHROUDED: dict[str, DragCube] = {
    tok: spec.drag_cube_shrouded
    for tok, spec in KSP_PARTS_CATALOG.items()
    if spec.drag_cube_shrouded is not None
}
KSP_PART_LENGTH_M: dict[str, float | None] = {
    tok: spec.length_m for tok, spec in KSP_PARTS_CATALOG.items()
}

# Mk1 Command Pod (mk1pod_v2, conical top), the command part of payloads >= 0.8 t (see
# payload_build below).
PAYLOAD_DRAG_CUBE = KSP_DRAG_CUBES["POD_MK1"]


# What a payload token is in the game (demo.craft_export builds exactly this, the simulator flies
# it): a command part plus flow-locked "ballast" tanks below it holding the rest of the mass.
# >= 0.8 t: Mk1 Command Pod (crewed, 0.8 t, 5 kN*m wheel); lighter: RC-001S Remote Guidance Unit
# (1.25 m probe core, 0.1 t, 0.5 kN*m wheel). Ballast is LF/Ox the engines cannot draw
# (flowState = False), so it stays put like real payload mass.
@dataclass(frozen=True)
class PayloadBuild:
    core: str  # KSP part name of the command part
    core_mass_t: float
    torque_knm: float  # built-in reaction wheel, each axis
    ballast: tuple[tuple[str, float], ...]  # top-down (tank token, locked propellant t)


PAYLOAD_CORES: dict[str, tuple[float, float]] = {  # part name -> (mass t, wheel torque kN*m)
    "mk1pod_v2": (0.8, SIM_PARAMS["COMMAND_POD_TORQUE_KNM"]),
    "probeStackSmall": (0.1, 0.5),
}
PAYLOAD_CORE_CUBES: dict[str, DragCube] = {
    "mk1pod_v2": PAYLOAD_DRAG_CUBE,
    "probeStackSmall": KSP_DRAG_CUBES["PROBE_RC001S"],
}
BALLAST_TANKS: tuple[str, ...] = ("TANK_FLT100", "TANK_FLT200", "TANK_FLT400", "TANK_FLT800")


# A probe core's own charge does not last an ascent: KSPZOO_PROBE's RC-001S (15 EC) went dark at
# apoapsis in KSP and could not throttle the circularization. Probe payloads that have the mass
# to spare carry a Z-1K battery (0.05 t, 1000 EC) right under the core, out of the ballast budget.
PROBE_BATTERIES = ("BAT_Z1K", "BAT_Z200")  # largest first; 1000 / 200 EC


def payload_build(mass_t: float) -> PayloadBuild:
    """The game-side build of a payload of `mass_t` tonnes (see PayloadBuild). A battery in the
    ballast list carries no propellant (0.0)."""
    core = "mk1pod_v2" if mass_t >= PAYLOAD_CORES["mk1pod_v2"][0] - 1e-9 else "probeStackSmall"
    core_mass, torque = PAYLOAD_CORES[core]
    rest = round(mass_t - core_mass, 6)
    if rest < -1e-9:
        raise ValueError(f"Payload {mass_t} t is lighter than its {core} ({core_mass} t)")
    tanks = [KSP_PARTS_CATALOG[t] for t in BALLAST_TANKS]
    biggest, smallest = tanks[-1], tanks[0]
    ballast: list[tuple[str, float]] = []
    if core == "probeStackSmall":
        for tok in PROBE_BATTERIES:  # the biggest battery that leaves a buildable remainder
            left = round(rest - KSP_PARTS_CATALOG[tok].m_wet, 6)
            if abs(left) < 1e-9 or left >= smallest.m_dry - 1e-9:
                ballast.append((tok, 0.0))
                rest = max(0.0, left)
                break
    if rest > 1e-9:
        n_full = int(rest // biggest.m_wet)
        tail = round(rest - n_full * biggest.m_wet, 6)
        if 1e-9 < tail < smallest.m_dry and n_full:  # too little for a tank: refill the last one
            n_full, tail = n_full - 1, round(tail + biggest.m_wet, 6)
        ballast += [(biggest.token, biggest.fuel_mass)] * n_full
        if tail > 1e-9:
            tank = next((t for t in tanks if t.m_dry <= tail <= t.m_wet + 1e-9), None)
            if tank is None:
                raise ValueError(f"Payload {mass_t} t: {tail} t of ballast fits no tank")
            ballast.append((tank.token, round(tail - tank.m_dry, 6)))
    return PayloadBuild(core, core_mass, torque, tuple(ballast))


# Size class of each part's top / bottom stack node (0 = 0.625 m, 1 = 1.25 m, 1.875 m = size1p5
# class 1/2 per .cfg, 2 = 2.5 m, 3 = 3.75 m, 4 = 5.0 m; None = no such node). Stack neighbours
# whose touching nodes share a size class occlude each other completely in KSP: the Thumper's
# 1.43 m^2 top face under a TD-12 shows no ring (KSPZOO_NOSE drags 7 kN at Mach 1.2, not 31 kN).
KSP_NODE_SIZE: dict[str, tuple[int | None, int | None]] = {
    tok: spec.node_sizes for tok, spec in KSP_PARTS_CATALOG.items()
}
PAYLOAD_CORE_NODE_SIZE: dict[str, tuple[int | None, int | None]] = {
    "mk1pod_v2": KSP_NODE_SIZE["POD_MK1"],
    "probeStackSmall": KSP_NODE_SIZE["PROBE_RC001S"],
}
PAYLOAD_TOKENS: tuple[str, ...] = tuple(PAYLOAD_CATALOG.keys())
ALL_PART_TOKENS: tuple[str, ...] = tuple(KSP_PARTS_CATALOG.keys())


def get_payload_token(mass_t: float) -> str:
    """Round payload mass in tonnes to the nearest 0.1t token in [0.1, 10.0]."""
    if mass_t <= 0.0:
        raise ValueError(f"Payload mass must be positive, got {mass_t}")
    tenths = max(1, min(100, round(mass_t * 10.0)))
    return f"PAYLOAD_{tenths / 10:.1f}T"


def get_part_spec(token: str) -> PartSpec:
    """Look up a canonical part or payload PartSpec by token name."""
    if token in KSP_PARTS_CATALOG:
        return KSP_PARTS_CATALOG[token]
    if token in PAYLOAD_CATALOG:
        return PAYLOAD_CATALOG[token]
    raise KeyError(f"Unknown part or payload token: {token!r}")


def get_part_passport_vector(token: str) -> list[float]:
    """Return the 7-slot normalized passport vector (dims 752..758) for a part or payload."""
    spec = get_part_spec(token)
    return [
        spec.m_wet / PASSPORT_SCALES["m_wet"],
        spec.m_dry / PASSPORT_SCALES["m_dry"],
        spec.thrust_asl / PASSPORT_SCALES["thrust_asl"],
        spec.thrust_vac / PASSPORT_SCALES["thrust_vac"],
        spec.isp_asl / PASSPORT_SCALES["isp_asl"],
        spec.isp_vac / PASSPORT_SCALES["isp_vac"],
        spec.cost / PASSPORT_SCALES["cost"],
    ]


@dataclass(frozen=True)
class ParsedStageSummary:
    """Aggregated physical and structural metrics for a stage token sequence."""

    items: tuple[tuple[PartSpec, int], ...]
    m_wet: float
    m_dry: float
    fuel_mass: float
    thrust_asl: float
    thrust_vac: float
    isp_asl: float
    isp_vac: float
    cost: int
    twr_asl: float
    twr_vac: float
    g_max: float
    dv_vac: float
    dv_asl: float
    fin_count: int
    has_symmetric_fins: bool
    has_decoupler: bool
    has_reaction_wheel: bool
    has_nosecone: bool
    has_heatshield: bool
    has_parachute: bool
    max_gimbal_deg: float
    has_throttleable_engine: bool
    has_probe_or_pod: bool = False
    has_antenna: bool = False
    has_power: bool = False


def parse_stage_tokens(tokens: list[str]) -> ParsedStageSummary:
    """Parse stage tokens (e.g. ['PAYLOAD_1.2T', 'TANK_FLT800', 'ENG_SWIVEL', 'FINS_BASIC', 'SYM_X4']).

    Symmetry tokens (SYM_X*) multiply the immediately preceding part token.
    """
    if not tokens:
        raise ValueError("Stage token list cannot be empty")

    grouped: list[tuple[PartSpec, int]] = []
    for idx, tok in enumerate(tokens):
        if tok in SYMMETRY_TOKENS:
            if idx == 0 or tokens[idx - 1] in SYMMETRY_TOKENS:
                raise ValueError(f"Symmetry token {tok!r} at index {idx} must follow a part token")
            prev_spec, prev_mult = grouped[-1]
            grouped[-1] = (prev_spec, prev_mult * SYMMETRY_TOKENS[tok])
        else:
            spec = get_part_spec(tok)
            grouped.append((spec, 1))

    m_wet = 0.0
    m_dry = 0.0
    thrust_asl = 0.0
    thrust_vac = 0.0
    mass_flow_asl = 0.0
    mass_flow_vac = 0.0
    cost = 0
    fin_count = 0
    has_symmetric_fins = False
    has_decoupler = False
    has_reaction_wheel = False
    has_nosecone = False
    has_heatshield = False
    has_parachute = False
    max_gimbal_deg = 0.0
    has_throttleable_engine = False
    has_probe_or_pod = False
    has_antenna = False
    has_power = False

    g0 = KERBIN_CONSTANTS["G0"]

    for spec, count in grouped:
        m_wet += spec.m_wet * count
        m_dry += spec.m_dry * count
        cost += spec.cost * count

        if spec.thrust_vac > 0.0:
            stage_t_asl = spec.thrust_asl * count
            stage_t_vac = spec.thrust_vac * count
            thrust_asl += stage_t_asl
            thrust_vac += stage_t_vac
            if spec.isp_asl > 0.0:
                mass_flow_asl += stage_t_asl / (spec.isp_asl * g0)
            if spec.isp_vac > 0.0:
                mass_flow_vac += stage_t_vac / (spec.isp_vac * g0)
            max_gimbal_deg = max(max_gimbal_deg, spec.gimbal_deg)
            if spec.throttleable:
                has_throttleable_engine = True

        if spec.category == "aero_fin":
            fin_count += count
            if count >= 3:
                has_symmetric_fins = True
        elif spec.category == "decoupler" and not spec.is_radial_decoupler:
            has_decoupler = True
        elif spec.category == "control" and not spec.is_rcs:
            has_reaction_wheel = True
        elif spec.category in {"aero_nosecone", "fairing"}:
            has_nosecone = True
        elif spec.category == "recovery":
            if "HEATSHIELD" in spec.token:
                has_heatshield = True
            elif "PARACHUTE" in spec.token:
                has_parachute = True
        elif spec.category in {"probe", "command_pod"}:
            has_probe_or_pod = True
        elif spec.category == "antenna":
            has_antenna = True
        elif spec.category == "electrical":
            has_power = True

    isp_asl = (thrust_asl / (mass_flow_asl * g0)) if mass_flow_asl > 0.0 else 0.0
    isp_vac = (thrust_vac / (mass_flow_vac * g0)) if mass_flow_vac > 0.0 else 0.0

    twr_asl = (thrust_asl / (m_wet * g0)) if m_wet > 0.0 else 0.0
    twr_vac = (thrust_vac / (m_wet * g0)) if m_wet > 0.0 else 0.0
    g_max = (thrust_vac / (m_dry * g0)) if m_dry > 0.0 else 0.0
    dv_vac = (
        (isp_vac * g0 * math.log(m_wet / m_dry)) if (m_wet > m_dry > 0.0 and isp_vac > 0.0) else 0.0
    )
    dv_asl = (
        (isp_asl * g0 * math.log(m_wet / m_dry)) if (m_wet > m_dry > 0.0 and isp_asl > 0.0) else 0.0
    )

    return ParsedStageSummary(
        items=tuple(grouped),
        m_wet=round(m_wet, 6),
        m_dry=round(m_dry, 6),
        fuel_mass=round(m_wet - m_dry, 6),
        thrust_asl=round(thrust_asl, 4),
        thrust_vac=round(thrust_vac, 4),
        isp_asl=round(isp_asl, 4),
        isp_vac=round(isp_vac, 4),
        cost=cost,
        twr_asl=round(twr_asl, 4),
        twr_vac=round(twr_vac, 4),
        g_max=round(g_max, 4),
        dv_vac=round(dv_vac, 2),
        dv_asl=round(dv_asl, 2),
        fin_count=fin_count,
        has_symmetric_fins=has_symmetric_fins,
        has_decoupler=has_decoupler,
        has_reaction_wheel=has_reaction_wheel,
        has_nosecone=has_nosecone,
        has_heatshield=has_heatshield,
        has_parachute=has_parachute,
        max_gimbal_deg=max_gimbal_deg,
        has_throttleable_engine=has_throttleable_engine,
        has_probe_or_pod=has_probe_or_pod,
        has_antenna=has_antenna,
        has_power=has_power,
    )


# ---------------------------------------------------------------------------------------------
# How a stage is assembled in the game. Shared by the simulator (vehicle.Vehicle) and the .craft
# exporter (demo.craft_export), so every design the simulator flies is one the game can build,
# part for part in the same place. Stack order, top-down: parts without a top attach node (they
# must top the rocket), the decoupler, payload / pod / probe, inline reaction wheels, remaining
# stack parts in the order listed, and bottom-only engines at the bottom.
TOP_ONLY_PARTS: tuple[str, ...] = tuple(
    tok for tok, spec in KSP_PARTS_CATALOG.items() if spec.attach_mode == "top_only"
)
BOTTOM_ONLY_PARTS: tuple[str, ...] = tuple(
    tok for tok, spec in KSP_PARTS_CATALOG.items() if spec.attach_mode == "bottom_only"
)


def fin_phi_deg(k: int, count: int, srbs_in_stage: bool) -> float:
    """Angle of fin `k` of `count` around its tank in the .craft (from +X toward +Z), deg: the
    first fin at 180 deg as in the stock "Kerbal 1-5", turned 45 deg when strap-on SRBs share
    the stage (they take 0 deg)."""
    return 180.0 + 360.0 * k / count + (45.0 if srbs_in_stage else 0.0)


def pad_azimuth_deg(phi_deg: float) -> float:
    """Compass azimuth (clockwise from north) a .craft angle points to on the launch pad.

    Measured in KSP 1.12 with kRPC: a VAB craft stands on the pad with its +X axis east and +Z
    north, so the first fin (180 deg) sits on the west side of the rocket.
    """
    return (90.0 - phi_deg) % 360.0


def _stack_rank(token: str) -> int:
    if token in PAYLOAD_CATALOG:
        return 2
    spec = KSP_PARTS_CATALOG[token]
    if spec.attach_mode == "top_only":
        return 0
    if spec.category == "decoupler":
        return 1
    if spec.category in ("command_pod", "probe"):
        return 2
    if spec.category == "control" and spec.wheel_torque_knm > 0.0:
        return 3
    if spec.attach_mode == "bottom_only":
        return 5
    return 4


@dataclass(frozen=True)
class StageLayout:
    axial: tuple[str, ...]  # stack parts, top-down
    radial: tuple[tuple[str, int], ...]  # surface-mounted groups: (token, count)


def stage_layout(
    items: tuple[tuple[PartSpec, int], ...], *, top_stage: bool, bottom_stage: bool = True
) -> StageLayout:
    """Place a parsed stage's parts (ParsedStageSummary.items); ValueError if KSP can't build it.

    Radial parts (fins, antennas, solar panels, radial thrusters/tanks, etc.) and mirrored SRBs
    or radial booster pods (SYM_X2+) are surface-attached to the stage's first fuel tank (or stack
    SRB / Twin-Boar); everything else stacks node to node, one of each.
    """
    has_liquid_core = any(s.category in ("fuel_tank", "liquid_engine") for s, _ in items)
    axial: list[str] = []
    radial: list[tuple[str, int]] = []
    for spec, count in items:
        if spec.attach_mode == "radial":
            if spec.category in ("liquid_engine", "srb") and count < 2:
                raise ValueError(
                    f"a single radial {spec.token} would thrust off-axis: mirror it (SYM_X2+)"
                )
            radial.append((spec.token, count))
        elif (
            spec.category == "srb" or spec.token in ("TANK_FLC1000", "ENG_TWINBOAR")
        ) and count >= 2:
            radial.append((spec.token, count))
        elif count != 1:
            raise ValueError(
                f"{spec.token} x{count}: only radial parts and strap-on boosters can be mirrored around the stack"
            )
        elif spec.category == "srb" and has_liquid_core:
            raise ValueError(
                f"a single {spec.token} beside a liquid core would thrust off-axis: mirror it "
                "(SYM_X2+) or give it a stage of its own"
            )
        else:
            axial.append(spec.token)
    if (
        sum(
            1
            for t, _ in radial
            if KSP_PARTS_CATALOG[t].category == "srb" or t in ("TANK_FLC1000", "ENG_TWINBOAR")
        )
        > 1
    ):
        raise ValueError("one group of strap-on SRBs per stage (two groups would overlap)")
    if radial and not any(
        t in KSP_PARTS_CATALOG
        and (
            KSP_PARTS_CATALOG[t].category in ("fuel_tank", "srb")
            or (KSP_PARTS_CATALOG[t].category == "liquid_engine" and KSP_PARTS_CATALOG[t].fuel_mass > 0.0)
        )
        for t in axial
    ):
        names = ", ".join(t for t, _ in radial)
        raise ValueError(f"{names} need a fuel tank or SRB in the stack to mount on")
    tops = [t for t in axial if t in TOP_ONLY_PARTS]
    if tops and not top_stage:
        raise ValueError(f"{tops[0]} has no top attach node: it can only top the upper stage")
    if len(tops) > 1:
        raise ValueError(f"{' and '.join(tops)} both need the top of the rocket")
    bottoms = [t for t in axial if t in BOTTOM_ONLY_PARTS]
    if bottoms and not bottom_stage:
        raise ValueError(
            f"{bottoms[0]} has no bottom attach node: it can only sit at the bottom of the lowest stage"
        )
    if len(bottoms) > 1:
        raise ValueError(f"{' and '.join(bottoms)} both need the bottom of the rocket")
    axial.sort(key=_stack_rank)
    return StageLayout(tuple(axial), tuple(radial))
