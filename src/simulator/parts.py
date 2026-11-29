"""Unified KSP parts catalog, discrete payload tokens, passport vectors, and stage token parser."""

from __future__ import annotations

import math
from dataclasses import dataclass

from simulator.constants import (
    KERBIN_CONSTANTS,
    PASSPORT_SCALES,
    SYMMETRY_TOKENS,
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
    cost: int = 0
    drag_area: float = 0.0
    gimbal_deg: float = 0.0
    throttleable: bool = False
    role: str = ""

    @property
    def fuel_mass(self) -> float:
        return round(self.m_wet - self.m_dry, 6)


# Canonical catalog of base KSP parts (symmetry/multiplicity is specified separately via SYM_X*).
KSP_PARTS_CATALOG: dict[str, PartSpec] = {
    # --- 2.1 Fuel Tanks (Liquid Fuel + Oxidizer) ---
    "TANK_FLT100": PartSpec(
        token="TANK_FLT100",
        display_name="FL-T100 Fuel Tank",
        category="fuel_tank",
        m_wet=0.5625,
        m_dry=0.0625,
        cost=150,
        drag_area=1.2,
        role="Micro liquid fuel tank (0.5t propellant)",
    ),
    "TANK_FLT200": PartSpec(
        token="TANK_FLT200",
        display_name="FL-T200 Fuel Tank",
        category="fuel_tank",
        m_wet=1.125,
        m_dry=0.125,
        cost=275,
        drag_area=1.2,
        role="Small liquid fuel tank (1.0t propellant)",
    ),
    "TANK_FLT400": PartSpec(
        token="TANK_FLT400",
        display_name="FL-T400 Fuel Tank",
        category="fuel_tank",
        m_wet=2.250,
        m_dry=0.250,
        cost=500,
        drag_area=1.2,
        role="Medium 1.25m liquid fuel tank (2.0t propellant)",
    ),
    "TANK_FLT800": PartSpec(
        token="TANK_FLT800",
        display_name="FL-T800 Fuel Tank",
        category="fuel_tank",
        m_wet=4.500,
        m_dry=0.500,
        cost=800,
        drag_area=1.2,
        role="Large 1.25m liquid fuel tank (4.0t propellant)",
    ),
    "TANK_JUMBO64": PartSpec(
        token="TANK_JUMBO64",
        display_name="Rockomax Jumbo-64",
        category="fuel_tank",
        m_wet=36.00,
        m_dry=4.00,
        cost=5750,
        drag_area=4.9,
        role="Heavy 2.5m liquid fuel tank (32.0t propellant)",
    ),
    # --- 2.2 Liquid Fuel Engines (throttleable 0%..100%) ---
    "ENG_TERRIER": PartSpec(
        token="ENG_TERRIER",
        display_name='LV-909 "Terrier"',
        category="liquid_engine",
        m_wet=0.50,
        m_dry=0.50,
        thrust_asl=14.78,
        thrust_vac=60.0,
        isp_asl=85.0,
        isp_vac=345.0,
        gimbal_deg=4.0,
        cost=390,
        throttleable=True,
        role="High-efficiency vacuum upper stage engine",
    ),
    "ENG_SWIVEL": PartSpec(
        token="ENG_SWIVEL",
        display_name='LV-T45 "Swivel"',
        category="liquid_engine",
        m_wet=1.50,
        m_dry=1.50,
        thrust_asl=167.97,
        thrust_vac=215.0,
        isp_asl=250.0,
        isp_vac=320.0,
        gimbal_deg=3.0,
        cost=1200,
        throttleable=True,
        role="Steerable first-stage atmospheric booster engine",
    ),
    "ENG_RELIANT": PartSpec(
        token="ENG_RELIANT",
        display_name='LV-T30 "Reliant"',
        category="liquid_engine",
        m_wet=1.25,
        m_dry=1.25,
        thrust_asl=205.16,
        thrust_vac=240.0,
        isp_asl=265.0,
        isp_vac=310.0,
        gimbal_deg=0.0,
        cost=1100,
        throttleable=True,
        role="High-thrust first-stage engine without thrust vectoring",
    ),
    "ENG_SKIPPER": PartSpec(
        token="ENG_SKIPPER",
        display_name='RE-I5 "Skipper"',
        category="liquid_engine",
        m_wet=3.00,
        m_dry=3.00,
        thrust_asl=568.75,
        thrust_vac=650.0,
        isp_asl=280.0,
        isp_vac=320.0,
        gimbal_deg=2.0,
        cost=5300,
        throttleable=True,
        role="Medium-heavy 2.5m sustainer engine",
    ),
    "ENG_MAINSAIL": PartSpec(
        token="ENG_MAINSAIL",
        display_name='RE-M3 "Mainsail"',
        category="liquid_engine",
        m_wet=6.00,
        m_dry=6.00,
        thrust_asl=1379.0,
        thrust_vac=1500.0,
        isp_asl=285.0,
        isp_vac=310.0,
        gimbal_deg=2.0,
        cost=13000,
        throttleable=True,
        role="Super-heavy 2.5m booster engine",
    ),
    # --- 2.3 Solid Rocket Boosters (SRB, non-throttleable) ---
    "SRB_FLEA": PartSpec(
        token="SRB_FLEA",
        display_name='RT-5 "Flea"',
        category="srb",
        m_wet=1.50,
        m_dry=0.45,
        thrust_asl=162.9,
        thrust_vac=192.0,
        isp_asl=140.0,
        isp_vac=165.0,
        cost=200,
        drag_area=1.2,
        throttleable=False,
        role="Small solid rocket booster",
    ),
    "SRB_HAMMER": PartSpec(
        token="SRB_HAMMER",
        display_name='RT-10 "Hammer"',
        category="srb",
        m_wet=3.56,
        m_dry=0.75,
        thrust_asl=197.9,
        thrust_vac=227.0,
        isp_asl=170.0,
        isp_vac=195.0,
        cost=400,
        drag_area=1.2,
        throttleable=False,
        role="Standard low-cost solid booster (high-G risk near burnout)",
    ),
    "SRB_THUMPER": PartSpec(
        token="SRB_THUMPER",
        display_name='BACC "Thumper"',
        category="srb",
        m_wet=7.65,
        m_dry=1.50,
        thrust_asl=250.0,
        thrust_vac=300.0,
        isp_asl=175.0,
        isp_vac=210.0,
        cost=850,
        drag_area=1.2,
        throttleable=False,
        role="Heavy solid strap-on/core booster",
    ),
    # --- 2.4 Structure, Aerodynamics, Control & Recovery ---
    "DECOUPLER": PartSpec(
        token="DECOUPLER",
        display_name="TD-12 Decoupler",
        category="decoupler",
        m_wet=0.05,
        m_dry=0.05,
        cost=200,
        role="Interstage decoupler separating spent lower stage",
    ),
    "FINS_BASIC": PartSpec(
        token="FINS_BASIC",
        display_name="Basic Fin",
        category="aero_fin",
        m_wet=0.01,
        m_dry=0.01,
        cost=25,
        role="Single aerodynamic fin; pair with SYM_X3/SYM_X4 for roll/pitch stability",
    ),
    "REACTION_WHEEL": PartSpec(
        token="REACTION_WHEEL",
        display_name="Small Inline Reaction Wheel",
        category="control",
        m_wet=0.05,
        m_dry=0.05,
        cost=600,
        role="SAS reaction wheel providing attitude torque in vacuum or without gimbal",
    ),
    "NOSECONE_AERO": PartSpec(
        token="NOSECONE_AERO",
        display_name="Aerodynamic Nose Cone",
        category="aero_nosecone",
        m_wet=0.03,
        m_dry=0.03,
        cost=240,
        role="Reduces atmospheric drag coefficient by 35%",
    ),
    "HEATSHIELD_1M": PartSpec(
        token="HEATSHIELD_1M",
        display_name="Heat Shield (1.25m)",
        category="recovery",
        m_wet=0.20,
        m_dry=0.20,
        cost=300,
        role="Required for safe atmospheric reentry on RETURN milestones",
    ),
    "PARACHUTE_MK16": PartSpec(
        token="PARACHUTE_MK16",
        display_name="Mk16 Parachute",
        category="recovery",
        m_wet=0.10,
        m_dry=0.10,
        cost=422,
        role="Required for safe landing on RETURN milestones",
    ),
}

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
        elif spec.category == "decoupler":
            has_decoupler = True
        elif spec.category == "control":
            has_reaction_wheel = True
        elif spec.category == "aero_nosecone":
            has_nosecone = True
        elif spec.category == "recovery":
            if spec.token == "HEATSHIELD_1M":
                has_heatshield = True
            elif spec.token == "PARACHUTE_MK16":
                has_parachute = True

    isp_asl = (thrust_asl / (mass_flow_asl * g0)) if mass_flow_asl > 0.0 else 0.0
    isp_vac = (thrust_vac / (mass_flow_vac * g0)) if mass_flow_vac > 0.0 else 0.0

    twr_asl = (thrust_asl / (m_wet * g0)) if m_wet > 0.0 else 0.0
    twr_vac = (thrust_vac / (m_wet * g0)) if m_wet > 0.0 else 0.0
    g_max = (thrust_vac / (m_dry * g0)) if m_dry > 0.0 else 0.0
    dv_vac = (isp_vac * g0 * math.log(m_wet / m_dry)) if (m_wet > m_dry > 0.0 and isp_vac > 0.0) else 0.0
    dv_asl = (isp_asl * g0 * math.log(m_wet / m_dry)) if (m_wet > m_dry > 0.0 and isp_asl > 0.0) else 0.0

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
    )
