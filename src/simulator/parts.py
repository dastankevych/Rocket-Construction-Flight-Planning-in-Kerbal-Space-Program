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
    isp_zero_atm: float = 0.0  # pressure (atm) of the atmosphereCurve's last key (Isp 0.001)
    cost: int = 0
    drag_area: float = 0.0
    gimbal_deg: float = 0.0
    throttleable: bool = False
    role: str = ""

    @property
    def fuel_mass(self) -> float:
        return round(self.m_wet - self.m_dry, 6)

    def isp_at(self, p_atm: float) -> float:
        """Isp (s) at ambient pressure, as KSP evaluates the engine's atmosphereCurve.

        The stock curve has keys (0, isp_vac), (1, isp_asl), (isp_zero_atm, 0.001) without
        tangents, so Unity smooths them: an interior key takes the mean of its two neighbouring
        slopes, an end key the slope of its one segment (fits the game's in-flight thrust within
        0.06 s of Isp; a straight line between vacuum and sea level is off by up to 1.6 s).
        """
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
        isp_zero_atm=3.0,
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
        isp_zero_atm=6.0,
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
        isp_zero_atm=7.0,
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
        isp_zero_atm=6.0,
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
        isp_zero_atm=9.0,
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
        isp_zero_atm=6.0,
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
        isp_zero_atm=7.0,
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
        isp_zero_atm=6.0,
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
        m_wet=0.04,
        m_dry=0.04,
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
        role="Pointed nose cone: replaces the blunt stack top, cutting drag most at high Mach",
    ),
    "HEATSHIELD_1M": PartSpec(
        token="HEATSHIELD_1M",
        display_name="Heat Shield (1.25m)",
        category="recovery",
        # KSP: 0.1 t shield + 200 units of ablator (0.2 t). Ablator only burns off during
        # reentry heating, never on ascent, so it is fixed mass here, not propellant.
        m_wet=0.30,
        m_dry=0.30,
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


# ---------------------------------------------------------------------------------------------
# KSP 1.12.5 (build 03190) geometry and drag cubes, read from the game's GameData part configs and
# PartDatabase.cfg (docs/08 section 4.7). Used by the simulator only; the model's part passports
# above are unchanged. A face is (area m^2, raw drag-cube coefficient); `sides` lists the four
# side faces (+X, -X, +Z, -Z). Engines get the "Clean" cube when nothing hangs below them and the
# shrouded "Fairing" cube when a part is attached under the engine.


@dataclass(frozen=True)
class DragCube:
    top: tuple[float, float]
    bottom: tuple[float, float]
    sides: tuple[tuple[float, float], ...]


KSP_DRAG_CUBES: dict[str, DragCube] = {
    "TANK_FLT100": DragCube(  # fuelTankSmallFlat
        top=(1.213, 0.9103),
        bottom=(1.213, 0.9103),
        sides=((0.8515, 0.7481), (0.8515, 0.7481), (0.8515, 0.7481), (0.8515, 0.7481)),
    ),
    "TANK_FLT200": DragCube(  # fuelTankSmall
        top=(1.213, 0.9103),
        bottom=(1.213, 0.9103),
        sides=((1.451, 0.7645), (1.451, 0.7645), (1.451, 0.7645), (1.451, 0.7645)),
    ),
    "TANK_FLT400": DragCube(  # fuelTank
        top=(1.213, 0.9103),
        bottom=(1.213, 0.9103),
        sides=((2.431, 0.7695), (2.431, 0.7695), (2.431, 0.7695), (2.431, 0.7695)),
    ),
    "TANK_FLT800": DragCube(  # fuelTank_long
        top=(1.213, 0.9103),
        bottom=(1.213, 0.9103),
        sides=((4.779, 0.7737), (4.779, 0.7737), (4.779, 0.7737), (4.779, 0.7737)),
    ),
    "TANK_JUMBO64": DragCube(  # Rockomax64_BW
        top=(4.853, 0.942),
        bottom=(4.853, 0.9419),
        sides=((18.69, 0.7825), (18.69, 0.7825), (18.69, 0.781), (18.69, 0.7809)),
    ),
    "ENG_TERRIER": DragCube(  # liquidEngine3_v2
        top=(1.25, 0.8731),
        bottom=(1.25, 0.7881),
        sides=((0.7073, 0.7091), (0.7073, 0.7091), (0.7119, 0.7102), (0.7119, 0.7116)),
    ),
    "ENG_SWIVEL": DragCube(  # liquidEngine2_v2
        top=(1.213, 0.9359),
        bottom=(1.213, 0.8416),
        sides=((0.9307, 0.7168), (0.9307, 0.7145), (1.142, 0.7373), (1.142, 0.7378)),
    ),
    "ENG_RELIANT": DragCube(  # liquidEngine_v2
        top=(1.213, 0.9359),
        bottom=(1.213, 0.8052),
        sides=((1.145, 0.7209), (1.145, 0.7232), (1.355, 0.7387), (1.355, 0.7387)),
    ),
    "ENG_SKIPPER": DragCube(  # engineLargeSkipper_v2
        top=(4.853, 0.953),
        bottom=(4.853, 0.6776),
        sides=((3.405, 0.642), (3.405, 0.6477), (3.495, 0.6591), (3.495, 0.6536)),
    ),
    "ENG_MAINSAIL": DragCube(  # liquidEngineMainsail_v2
        top=(4.853, 0.958),
        bottom=(4.853, 0.571),
        sides=((5.359, 0.7194), (5.359, 0.7193), (4.807, 0.6795), (4.807, 0.6821)),
    ),
    "SRB_FLEA": DragCube(  # solidBooster_sm_v2
        top=(1.246, 0.9521),
        bottom=(1.246, 0.7793),
        sides=((1.938, 0.7511), (1.938, 0.7511), (1.938, 0.7512), (1.938, 0.7509)),
    ),
    "SRB_HAMMER": DragCube(  # solidBooster_v2
        top=(1.246, 0.9445),
        bottom=(1.246, 0.7793),
        sides=((3.303, 0.7601), (3.303, 0.7601), (3.303, 0.7602), (3.303, 0.7601)),
    ),
    "SRB_THUMPER": DragCube(  # solidBooster1-1
        top=(1.432, 0.8568),
        bottom=(1.432, 0.6525),
        sides=((9.669, 0.7725), (9.669, 0.7726), (10.07, 0.794), (10.07, 0.7936)),
    ),
    "DECOUPLER": DragCube(  # Decoupler_1
        top=(1.217, 0.9952),
        bottom=(1.217, 0.9952),
        sides=((0.1988, 0.7448), (0.1988, 0.7448), (0.1988, 0.7442), (0.1988, 0.7442)),
    ),
    "FINS_BASIC": DragCube(  # basicFin
        top=(0.0258, 0.2292),
        bottom=(0.0258, 0.2819),
        sides=((0.0457, 0.9754), (0.0457, 0.2997), (0.5039, 0.9864), (0.5039, 0.9864)),
    ),
    "REACTION_WHEEL": DragCube(  # sasModule
        top=(0.3063, 0.9479),
        bottom=(0.3063, 0.9478),
        sides=((0.1158, 0.7677), (0.1158, 0.7677), (0.1158, 0.7657), (0.1158, 0.758)),
    ),
    "NOSECONE_AERO": DragCube(  # noseCone
        top=(1.213, 0.3225),
        bottom=(1.213, 0.0421),
        sides=((0.561, 0.0412), (0.561, 0.5357), (0.5609, 0.0413), (0.5609, 0.5358)),
    ),
    "HEATSHIELD_1M": DragCube(  # HeatShield1
        top=(1.27, 0.9574),
        bottom=(1.27, 0.9507),
        sides=((0.181, 0.468), (0.181, 0.468), (0.181, 0.4664), (0.181, 0.4695)),
    ),
    "PARACHUTE_MK16": DragCube(  # parachuteSingle
        top=(0.2765, 0.6425),
        bottom=(0.2765, 0.8647),
        sides=((0.1569, 0.6557), (0.1569, 0.6559), (0.1612, 0.6554), (0.1612, 0.6706)),
    ),
}
KSP_DRAG_CUBES_SHROUDED: dict[str, DragCube] = {
    "ENG_TERRIER": DragCube(
        top=(1.25, 0.8731),
        bottom=(1.25, 0.8512),
        sides=((1.04, 0.7696), (1.04, 0.7696), (1.04, 0.7696), (1.04, 0.7695)),
    ),
    "ENG_SWIVEL": DragCube(
        top=(1.225, 0.9363),
        bottom=(1.225, 0.8691),
        sides=((2.111, 0.7825), (2.111, 0.783), (2.111, 0.7789), (2.111, 0.7791)),
    ),
    "ENG_RELIANT": DragCube(
        top=(1.225, 0.9364),
        bottom=(1.225, 0.8365),
        sides=((2.227, 0.7794), (2.227, 0.7794), (2.227, 0.7794), (2.227, 0.7794)),
    ),
    "ENG_SKIPPER": DragCube(
        top=(4.856, 0.9524),
        bottom=(4.856, 0.7137),
        sides=((6.053, 0.7763), (6.053, 0.7763), (6.062, 0.7752), (6.062, 0.7759)),
    ),
    "ENG_MAINSAIL": DragCube(
        top=(4.856, 0.9574),
        bottom=(4.856, 0.5916),
        sides=((7.553, 0.7761), (7.553, 0.7761), (7.553, 0.7761), (7.553, 0.7758)),
    ),
}

# Payloads are generic mass tokens with no shape: model them as a Mk1 Command Pod (conical top),
# the classic 1.25 m crewed payload. Its side area scales with payload mass (min 1x the pod).
PAYLOAD_PROXY_PART = "mk1pod_v2"
PAYLOAD_PROXY_MASS_T = 0.8
PAYLOAD_PROXY_LENGTH_M = 1.0474
PAYLOAD_DRAG_CUBE = DragCube(
    top=(1.213, 0.4635),
    bottom=(1.213, 0.9675),
    sides=((1.058, 0.7167), (1.058, 0.7167), (1.063, 0.7148), (1.063, 0.7148)),
)

# Stack length between the top and bottom attach nodes (x rescaleFactor), m. Parts without a
# stack node pair use their model height (nose cone, parachute) or none (radial fin).
KSP_PART_LENGTH_M: dict[str, float | None] = {
    "TANK_FLT100": 0.625, "TANK_FLT200": 1.1105, "TANK_FLT400": 1.8942, "TANK_FLT800": 3.7625,
    "TANK_JUMBO64": 7.46, "ENG_TERRIER": 0.83, "ENG_SWIVEL": 1.63, "ENG_RELIANT": 1.63,
    "ENG_SKIPPER": 2.375, "ENG_MAINSAIL": 2.9706, "SRB_FLEA": 1.755, "SRB_HAMMER": 2.8439,
    "SRB_THUMPER": 7.8346, "DECOUPLER": 0.1, "FINS_BASIC": None, "REACTION_WHEEL": 0.1822,
    "NOSECONE_AERO": 0.6694, "HEATSHIELD_1M": 0.192, "PARACHUTE_MK16": 0.3626,
}  # fmt: skip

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
    )
