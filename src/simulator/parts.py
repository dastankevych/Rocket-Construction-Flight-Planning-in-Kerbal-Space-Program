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
    ksp_name: str = ""
    bulkhead: str = ""
    propellant: str = ""
    pack: str = "Squad"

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


def _load_parts_catalog() -> dict[str, PartSpec]:
    """Load the unified curated KSP rocket & satellite parts catalog from JSON."""
    catalog_path = Path(__file__).with_name("ksp_parts_catalog.json")
    raw_items = json.loads(catalog_path.read_text(encoding="utf-8"))
    return {
        item["token"]: PartSpec(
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
            cost=int(item.get("cost", 0)),
            drag_area=float(item.get("drag_area", 0.0)),
            gimbal_deg=float(item.get("gimbal_deg", 0.0)),
            throttleable=bool(item.get("throttleable", False)),
            role=str(item.get("role", "")),
            ksp_name=str(item.get("ksp_name", "")),
            bulkhead=str(item.get("bulkhead", "")),
            propellant=str(item.get("propellant", "")),
            pack=str(item.get("pack", "Squad")),
        )
        for item in raw_items
    }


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

# Mk1 Command Pod (mk1pod_v2, conical top), the command part of payloads >= 0.8 t (see
# payload_build below).
PAYLOAD_DRAG_CUBE = DragCube(
    top=(1.213, 0.4632),
    bottom=(1.213, 0.9674),
    sides=((1.058, 0.7166), (1.058, 0.7185), (1.063, 0.7145), (1.063, 0.7064)),
)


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
    "probeStackSmall": DragCube(
        top=(1.398, 0.9704),
        bottom=(1.398, 0.9739),
        sides=((0.2933, 0.7014), (0.2933, 0.7014), (0.2852, 0.6618), (0.2852, 0.6626)),
    ),
}
BALLAST_TANKS: tuple[str, ...] = ("TANK_FLT100", "TANK_FLT200", "TANK_FLT400", "TANK_FLT800")


def payload_build(mass_t: float) -> PayloadBuild:
    """The game-side build of a payload of `mass_t` tonnes (see PayloadBuild)."""
    core = "mk1pod_v2" if mass_t >= PAYLOAD_CORES["mk1pod_v2"][0] - 1e-9 else "probeStackSmall"
    core_mass, torque = PAYLOAD_CORES[core]
    rest = round(mass_t - core_mass, 6)
    if rest < -1e-9:
        raise ValueError(f"Payload {mass_t} t is lighter than its {core} ({core_mass} t)")
    tanks = [KSP_PARTS_CATALOG[t] for t in BALLAST_TANKS]
    biggest, smallest = tanks[-1], tanks[0]
    ballast: list[tuple[str, float]] = []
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


# Size class of each part's top / bottom stack node (0 = 0.625 m, 1 = 1.25 m, 2 = 2.5 m; the 7th
# field of node_stack_* in the part config, 1 when absent; None = no such node). Stack neighbours
# whose touching nodes share a size class occlude each other completely in KSP: the Thumper's
# 1.43 m^2 top face under a TD-12 shows no ring (KSPZOO_NOSE drags 7 kN at Mach 1.2, not 31 kN).
KSP_NODE_SIZE: dict[str, tuple[int | None, int | None]] = {
    "TANK_FLT100": (1, 1), "TANK_FLT200": (1, 1), "TANK_FLT400": (1, 1), "TANK_FLT800": (1, 1),
    "TANK_JUMBO64": (2, 2), "ENG_TERRIER": (1, 1), "ENG_SWIVEL": (1, 1), "ENG_RELIANT": (1, 1),
    "ENG_SKIPPER": (2, 2), "ENG_MAINSAIL": (2, 2), "SRB_FLEA": (1, 1), "SRB_HAMMER": (1, 1),
    "SRB_THUMPER": (1, 1), "DECOUPLER": (1, 1), "FINS_BASIC": (None, None),
    "REACTION_WHEEL": (0, 0), "NOSECONE_AERO": (None, 1), "HEATSHIELD_1M": (1, 1),
    "PARACHUTE_MK16": (None, 0),
}  # fmt: skip
PAYLOAD_CORE_NODE_SIZE: dict[str, tuple[int | None, int | None]] = {
    "mk1pod_v2": (0, 1),
    "probeStackSmall": (1, 1),
}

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
        elif spec.category == "decoupler":
            has_decoupler = True
        elif spec.category == "control" and not spec.token.startswith("RCS_"):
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
# must top the rocket), the decoupler, the payload, the reaction wheel right under it, then the
# remaining stack parts in the order listed.
TOP_ONLY_PARTS: tuple[str, ...] = ("PARACHUTE_MK16", "NOSECONE_AERO")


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


_STACK_RANK = {"PARACHUTE_MK16": 0, "NOSECONE_AERO": 0, "DECOUPLER": 1, "REACTION_WHEEL": 3}


@dataclass(frozen=True)
class StageLayout:
    axial: tuple[str, ...]  # stack parts, top-down
    radial: tuple[tuple[str, int], ...]  # surface-mounted groups: (token, count)


def stage_layout(items: tuple[tuple[PartSpec, int], ...], *, top_stage: bool) -> StageLayout:
    """Place a parsed stage's parts (ParsedStageSummary.items); ValueError if KSP can't build it.

    Fins (any count) and mirrored SRBs (SYM_X2+) are surface-attached to the stage's first fuel
    tank (or its stack SRB); everything else stacks node to node, one of each.
    """
    has_liquid_core = any(s.category in ("fuel_tank", "liquid_engine") for s, _ in items)
    axial: list[str] = []
    radial: list[tuple[str, int]] = []
    for spec, count in items:
        if spec.category == "aero_fin" or (spec.category == "srb" and count >= 2):
            radial.append((spec.token, count))
        elif count != 1:
            raise ValueError(
                f"{spec.token} x{count}: only fins and SRBs can be mirrored around the stack"
            )
        elif spec.category == "srb" and has_liquid_core:
            raise ValueError(
                f"a single {spec.token} beside a liquid core would thrust off-axis: mirror it "
                "(SYM_X2+) or give it a stage of its own"
            )
        else:
            axial.append(spec.token)
    if sum(1 for t, _ in radial if KSP_PARTS_CATALOG[t].category == "srb") > 1:
        raise ValueError("one group of strap-on SRBs per stage (two groups would overlap)")
    if radial and not any(get_part_spec(t).category in ("fuel_tank", "srb") for t in axial):
        names = ", ".join(t for t, _ in radial)
        raise ValueError(f"{names} need a fuel tank or SRB in the stack to mount on")
    tops = [t for t in axial if t in TOP_ONLY_PARTS]
    if tops and not top_stage:
        raise ValueError(f"{tops[0]} has no top attach node: it can only top the upper stage")
    if len(tops) > 1:
        raise ValueError(f"{' and '.join(tops)} both need the top of the rocket")
    axial.sort(key=lambda t: _STACK_RANK.get(t, 2 if t in PAYLOAD_CATALOG else 4))
    return StageLayout(tuple(axial), tuple(radial))
