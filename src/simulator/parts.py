"""Unified KSP parts catalog, discrete payload tokens, passport vectors, and stage token parser."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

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
    ksp_name: str = ""
    bulkhead: str = ""
    propellant: str = ""
    pack: str = "Squad"

    @property
    def fuel_mass(self) -> float:
        return round(self.m_wet - self.m_dry, 6)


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
        has_probe_or_pod=has_probe_or_pod,
        has_antenna=has_antenna,
        has_power=has_power,
    )
