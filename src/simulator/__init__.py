"""Kerbin physics constants, parts catalog, stage parsing, and the kerbin_sim flight simulator.

Pure standard-library Python: no game install and no third-party packages are needed at runtime,
so the simulator runs anywhere (laptop, CPU cluster nodes, GRPO reward workers).
"""

import hashlib as _hashlib
from pathlib import Path as _Path


def source_version(directory: _Path) -> str:
    """Hash of the *.py sources in `directory`, independent of CRLF/LF checkouts."""
    digest = _hashlib.sha1()
    for p in sorted(directory.glob("*.py")):
        digest.update(p.name.encode() + b"\0" + p.read_bytes().replace(b"\r\n", b"\n"))
    return digest.hexdigest()[:12]


# Provenance stamp: changes whenever any simulator source file (code or data tables) changes.
SIM_VERSION: str = source_version(_Path(__file__).parent)

from simulator.constants import (
    CALC_OUT_END_DIM,
    CALC_OUT_FIELDS,
    CALC_OUT_START_DIM,
    D_MODEL,
    ERROR_CODES,
    KERBIN_CONSTANTS,
    KSC_LAUNCH_SITE,
    PART_PASSPORT_END_DIM,
    PART_PASSPORT_FIELDS,
    PART_PASSPORT_START_DIM,
    PASSPORT_END_DIM,
    PASSPORT_SCALES,
    PASSPORT_START_DIM,
    SIM_ERROR_CODES,
    SIM_EXTRA_ERROR_CODES,
    SIM_PARAMS,
    STAGE_SUM_END_DIM,
    STAGE_SUM_FIELDS,
    STAGE_SUM_START_DIM,
    STRUCTURAL_SPECIAL_TOKENS,
    SYMMETRY_TOKENS,
)
from simulator.kerbin_sim import (
    FlightEvent,
    SimResult,
    TelemetrySample,
    format_flight_log,
    simulate_mission,
)
from simulator.mission import DesignError, FlightPlan, Mission, parse_flight_plan, parse_mission
from simulator.orbit import OrbitalElements, launch_azimuth_for_inclination, orbital_elements
from simulator.parts import (
    ALL_PART_TOKENS,
    KSP_PARTS_CATALOG,
    PAYLOAD_CATALOG,
    PAYLOAD_TOKENS,
    ParsedStageSummary,
    PartSpec,
    get_part_passport_vector,
    get_part_spec,
    get_payload_token,
    parse_stage_tokens,
)
from simulator.vehicle import Vehicle

__all__ = [
    "ALL_PART_TOKENS",
    "CALC_OUT_END_DIM",
    "CALC_OUT_FIELDS",
    "CALC_OUT_START_DIM",
    "D_MODEL",
    "ERROR_CODES",
    "KERBIN_CONSTANTS",
    "KSC_LAUNCH_SITE",
    "KSP_PARTS_CATALOG",
    "PART_PASSPORT_END_DIM",
    "PART_PASSPORT_FIELDS",
    "PART_PASSPORT_START_DIM",
    "PASSPORT_END_DIM",
    "PASSPORT_SCALES",
    "PASSPORT_START_DIM",
    "PAYLOAD_CATALOG",
    "PAYLOAD_TOKENS",
    "SIM_ERROR_CODES",
    "SIM_EXTRA_ERROR_CODES",
    "SIM_PARAMS",
    "SIM_VERSION",
    "STAGE_SUM_END_DIM",
    "STAGE_SUM_FIELDS",
    "STAGE_SUM_START_DIM",
    "STRUCTURAL_SPECIAL_TOKENS",
    "SYMMETRY_TOKENS",
    "DesignError",
    "FlightEvent",
    "FlightPlan",
    "Mission",
    "OrbitalElements",
    "ParsedStageSummary",
    "PartSpec",
    "SimResult",
    "TelemetrySample",
    "Vehicle",
    "format_flight_log",
    "get_part_passport_vector",
    "get_part_spec",
    "get_payload_token",
    "launch_azimuth_for_inclination",
    "orbital_elements",
    "parse_flight_plan",
    "parse_mission",
    "parse_stage_tokens",
    "simulate_mission",
    "source_version",
]
