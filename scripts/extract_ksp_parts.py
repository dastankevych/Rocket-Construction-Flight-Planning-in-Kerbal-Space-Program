"""Extract and curate KSP 1.12.5 rocket & satellite parts from local GameData & PartDatabase.cfg."""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))

from demo.ksp_files import (
    children,
    find_ksp_install,
    floats,
    parse_confignode,
    read_text,
    value,
    values,
)

DEFAULT_OUTPUT_JSON = REPO / "src" / "simulator" / "ksp_parts_catalog.json"

BULKHEAD_DRAG_AREA: dict[str, float] = {
    "size0": 0.31,
    "size1": 1.23,
    "size1p5": 2.76,
    "size2": 4.91,
    "size3": 11.04,
    "size4": 19.63,
    "srf": 0.15,
}
BULKHEAD_DIAMETER_M: dict[str, float] = {
    "size0": 0.625,
    "size1": 1.25,
    "size1p5": 1.875,
    "size2": 2.5,
    "size3": 3.75,
    "size4": 5.0,
}
NODE_SIZE_DIAMETER_M: dict[int, float] = {
    0: 0.625,
    1: 1.25,
    2: 2.5,
    3: 3.75,
    4: 5.0,
}

# Surface-mountable satellite/structural parts whose `.cfg` also allows stack nodes, but
# which mount radially cleanly on any booster/probe body in spacecraft assemblies.
RADIAL_FIRST_TOKENS: frozenset[str] = frozenset(
    {
        "ANT_COMM16",
        "ANT_COMM88",
        "ANT_HG5_RELAY",
        "ANT_RA2_RELAY",
        "ANT_RA15_RELAY",
        "ANT_RA100_RELAY",
        "SCI_MAGNETOMETER",
        "SCI_SCANNER_M700",
        "SCI_SCANNER_M4435",
        "CLAW_STD",
        "CLAW_SMALL",
        "RADIAL_ATTACH",
        "PWR_RTG",
    }
)


@dataclass(frozen=True)
class CuratedSpec:
    token: str
    display_name: str
    category: str
    propellant: str
    role: str


# All 238 curated rocket & satellite parts (19 original MVP tokens preserved + 219 additions).
CURATED_ROCKET_SAT_PARTS: dict[str, CuratedSpec] = {
    # --- Original 19 MVP parts (exact numerical overrides preserved in MVP_OVERRIDES) ---
    "fuelTankSmallFlat": CuratedSpec("TANK_FLT100", "FL-T100 Fuel Tank", "fuel_tank", "LFO", "Micro liquid fuel tank (0.5t propellant)"),
    "fuelTankSmall": CuratedSpec("TANK_FLT200", "FL-T200 Fuel Tank", "fuel_tank", "LFO", "Small liquid fuel tank (1.0t propellant)"),
    "fuelTank": CuratedSpec("TANK_FLT400", "FL-T400 Fuel Tank", "fuel_tank", "LFO", "Medium 1.25m liquid fuel tank (2.0t propellant)"),
    "fuelTank_long": CuratedSpec("TANK_FLT800", "FL-T800 Fuel Tank", "fuel_tank", "LFO", "Large 1.25m liquid fuel tank (4.0t propellant)"),
    "Rockomax64_BW": CuratedSpec("TANK_JUMBO64", "Rockomax Jumbo-64", "fuel_tank", "LFO", "Heavy 2.5m liquid fuel tank (32.0t propellant)"),
    "liquidEngine3_v2": CuratedSpec("ENG_TERRIER", 'LV-909 "Terrier"', "liquid_engine", "LFO", "High-efficiency vacuum upper stage engine"),
    "liquidEngine2_v2": CuratedSpec("ENG_SWIVEL", 'LV-T45 "Swivel"', "liquid_engine", "LFO", "Steerable first-stage atmospheric booster engine"),
    "liquidEngine_v2": CuratedSpec("ENG_RELIANT", 'LV-T30 "Reliant"', "liquid_engine", "LFO", "High-thrust first-stage engine without thrust vectoring"),
    "engineLargeSkipper_v2": CuratedSpec("ENG_SKIPPER", 'RE-I5 "Skipper"', "liquid_engine", "LFO", "Medium-heavy 2.5m sustainer engine"),
    "liquidEngineMainsail_v2": CuratedSpec("ENG_MAINSAIL", 'RE-M3 "Mainsail"', "liquid_engine", "LFO", "Super-heavy 2.5m booster engine"),
    "solidBooster_sm_v2": CuratedSpec("SRB_FLEA", 'RT-5 "Flea"', "srb", "SolidFuel", "Small solid rocket booster"),
    "solidBooster_v2": CuratedSpec("SRB_HAMMER", 'RT-10 "Hammer"', "srb", "SolidFuel", "Standard low-cost solid booster (high-G risk near burnout)"),
    "solidBooster1-1": CuratedSpec("SRB_THUMPER", 'BACC "Thumper"', "srb", "SolidFuel", "Heavy solid strap-on/core booster"),
    "Decoupler_1": CuratedSpec("DECOUPLER", "TD-12 Decoupler", "decoupler", "", "Interstage decoupler separating spent lower stage"),
    "basicFin": CuratedSpec("FINS_BASIC", "Basic Fin", "aero_fin", "", "Single aerodynamic fin; pair with SYM_X3/SYM_X4 for roll/pitch stability"),
    "sasModule": CuratedSpec("REACTION_WHEEL", "Small Inline Reaction Wheel", "control", "", "SAS reaction wheel providing attitude torque in vacuum or without gimbal"),
    "noseCone": CuratedSpec("NOSECONE_AERO", "Aerodynamic Nose Cone", "aero_nosecone", "", "Reduces atmospheric drag coefficient by 35%"),
    "HeatShield1": CuratedSpec("HEATSHIELD_1M", "Heat Shield (1.25m)", "recovery", "", "Required for safe atmospheric reentry on RETURN milestones"),
    "parachuteSingle": CuratedSpec("PARACHUTE_MK16", "Mk16 Parachute", "recovery", "", "Required for safe landing on RETURN milestones"),

    # --- Additional Fuel Tanks: 0.625m / Radial LFO ---
    "miniFuelTank": CuratedSpec("TANK_OSCARB", "Oscar-B Fuel Tank", "fuel_tank", "LFO", "Tiny 0.625m satellite/probe LFO tank"),
    "externalTankCapsule": CuratedSpec("TANK_BAGUETTE", 'R-11 "Baguette" External Tank', "fuel_tank", "LFO", "Radial-mount compact LFO tank for probes and landers"),
    "externalTankRound": CuratedSpec("TANK_DUMPLING", 'R-4 "Dumpling" External Tank', "fuel_tank", "LFO", "Ultra-compact spherical radial LFO tank"),
    "externalTankToroid": CuratedSpec("TANK_DONUT", 'R-12 "Doughnut" External Tank', "fuel_tank", "LFO", "Toroidal low-profile LFO tank for landers and satellites"),

    # --- Additional Fuel Tanks: 1.875m LFO (Making History) ---
    "Size1p5_Tank_01": CuratedSpec("TANK_FLTX220", "FL-TX220 Fuel Tank", "fuel_tank", "LFO", "Short 1.875m LFO tank"),
    "Size1p5_Tank_02": CuratedSpec("TANK_FLTX440", "FL-TX440 Fuel Tank", "fuel_tank", "LFO", "Compact 1.875m LFO tank"),
    "Size1p5_Tank_03": CuratedSpec("TANK_FLTX900", "FL-TX900 Fuel Tank", "fuel_tank", "LFO", "Medium 1.875m LFO tank"),
    "Size1p5_Tank_04": CuratedSpec("TANK_FLTX1800", "FL-TX1800 Fuel Tank", "fuel_tank", "LFO", "Large 1.875m LFO tank"),
    "Size1p5_Tank_05": CuratedSpec("TANK_FLC1000", "FL-C1000 Fuel Tank", "fuel_tank", "LFO", "1.875m LFO stage tank"),
    "Size1p5_Size0_Adapter_01": CuratedSpec("TANK_ADAPTER_1P5_06", "FL-A150 Fuel Tank Adapter", "fuel_tank", "LFO", "Fuel-carrying 1.875m to 0.625m adapter tank"),
    "Size1p5_Size1_Adapter_01": CuratedSpec("TANK_ADAPTER_1P5_1L", "FL-A151L Fuel Tank Adapter", "fuel_tank", "LFO", "Tall fuel-carrying 1.875m to 1.25m adapter tank"),
    "Size1p5_Size1_Adapter_02": CuratedSpec("TANK_ADAPTER_1P5_1S", "FL-A151S Fuel Tank Adapter", "fuel_tank", "LFO", "Short fuel-carrying 1.875m to 1.25m adapter tank"),
    "Size1p5_Size2_Adapter_01": CuratedSpec("TANK_ADAPTER_2_1P5", "FL-A215 Fuel Tank Adapter", "fuel_tank", "LFO", "Fuel-carrying 2.5m to 1.875m adapter tank"),

    # --- Additional Fuel Tanks: 2.5m LFO ---
    "Rockomax8BW": CuratedSpec("TANK_ROCKOMAX8", "Rockomax X200-8 Fuel Tank", "fuel_tank", "LFO", "Compact 2.5m upper-stage LFO tank"),
    "Rockomax16_BW": CuratedSpec("TANK_ROCKOMAX16", "Rockomax X200-16 Fuel Tank", "fuel_tank", "LFO", "Medium-short 2.5m LFO tank"),
    "Rockomax32_BW": CuratedSpec("TANK_ROCKOMAX32", "Rockomax X200-32 Fuel Tank", "fuel_tank", "LFO", "Medium-long 2.5m LFO tank"),
    "adapterSize2-Size1": CuratedSpec("TANK_ADAPTER_2_1", "C7 Brand Adapter (2.5m to 1.25m)", "fuel_tank", "LFO", "Fuel-carrying 2.5m to 1.25m adapter tank"),
    "Size3To2Adapter_v2": CuratedSpec("TANK_ADAPTER_3_2", "Kerbodyne ADTP-2-3 Adapter", "fuel_tank", "LFO", "Fuel-carrying 3.75m to 2.5m adapter tank"),

    # --- Additional Fuel Tanks: 3.75m LFO ---
    "Size3SmallTank": CuratedSpec("TANK_S3_3600", "Kerbodyne S3-3600 Tank", "fuel_tank", "LFO", "Short 3.75m heavy LFO tank"),
    "Size3MediumTank": CuratedSpec("TANK_S3_7200", "Kerbodyne S3-7200 Tank", "fuel_tank", "LFO", "Medium 3.75m heavy LFO tank"),
    "Size3LargeTank": CuratedSpec("TANK_S3_14400", "Kerbodyne S3-14400 Tank", "fuel_tank", "LFO", "Large 3.75m super-heavy LFO tank"),

    # --- Additional Fuel Tanks: 5.0m LFO (Making History) ---
    "Size4_Tank_01": CuratedSpec("TANK_S4_64", "Kerbodyne S4-64 Fuel Tank", "fuel_tank", "LFO", "Short 5.0m super-heavy LFO tank"),
    "Size4_Tank_02": CuratedSpec("TANK_S4_128", "Kerbodyne S4-128 Fuel Tank", "fuel_tank", "LFO", "Medium-short 5.0m super-heavy LFO tank"),
    "Size4_Tank_03": CuratedSpec("TANK_S4_256", "Kerbodyne S4-256 Fuel Tank", "fuel_tank", "LFO", "Medium-long 5.0m super-heavy LFO tank"),
    "Size4_Tank_04": CuratedSpec("TANK_S4_512", "Kerbodyne S4-512 Fuel Tank", "fuel_tank", "LFO", "Massive 5.0m super-heavy LFO tank"),
    "Size3_Size4_Adapter_01": CuratedSpec("TANK_ADAPTER_4_3", "Kerbodyne S3-S4 Adapter Tank", "fuel_tank", "LFO", "Fuel-carrying 5.0m to 3.75m adapter tank"),
    "Size4_EngineAdapter_01": CuratedSpec("TANK_ADAPTER_4_ENG", "Kerbodyne Engine Cluster Adapter Tank", "fuel_tank", "LFO", "Fuel-carrying 5.0m multi-engine mount tank"),

    # --- LiquidFuel-Only Tanks (for Nuclear LV-N) ---
    "miniFuselage": CuratedSpec("TANK_LF_MK0", "Mk0 Liquid Fuel Fuselage", "fuel_tank", "LiquidFuel", "Tiny 0.625m LiquidFuel-only tank for nuclear stages"),
    "MK1Fuselage": CuratedSpec("TANK_LF_MK1", "Mk1 Liquid Fuel Fuselage", "fuel_tank", "LiquidFuel", "1.25m LiquidFuel-only tank for nuclear stages"),
    "noseConeAdapter": CuratedSpec("TANK_LF_NCS", "NCS Adapter", "fuel_tank", "LiquidFuel", "1.25m to 0.625m LiquidFuel adapter tank"),

    # --- Xenon Tanks (for Ion Dawn) ---
    "xenonTankRadial": CuratedSpec("TANK_PBX50R", "PB-X50R Xenon Container", "fuel_tank", "XenonGas", "Radial xenon propellant tank for ion satellites"),
    "xenonTank": CuratedSpec("TANK_PBX150", "PB-X150 Xenon Container", "fuel_tank", "XenonGas", "0.625m xenon propellant tank for ion probes"),
    "xenonTankLarge": CuratedSpec("TANK_PBX750", "PB-X750 Xenon Container", "fuel_tank", "XenonGas", "1.25m large xenon tank for deep-space ion propulsion"),

    # --- MonoPropellant Tanks (for RCS & Puff OMS) ---
    "monopropMiniSphere": CuratedSpec("TANK_MONO_SPHERE", "Stratus-V Minified Monopropellant Tank", "fuel_tank", "MonoPropellant", "Micro radial monopropellant tank for satellites"),
    "rcsTankMini": CuratedSpec("TANK_MONO_MINI", "FL-R20 RCS Fuel Tank", "fuel_tank", "MonoPropellant", "0.625m inline monopropellant tank"),
    "radialRCSTank": CuratedSpec("TANK_MONO_RADIAL_SM", "Stratus-V Roundified Monopropellant Tank", "fuel_tank", "MonoPropellant", "Small radial spherical monopropellant tank"),
    "rcsTankRadialLong": CuratedSpec("TANK_MONO_RADIAL_LG", "Stratus-V Cylindrified Monopropellant Tank", "fuel_tank", "MonoPropellant", "Large radial cylindrical monopropellant tank"),
    "RCSFuelTank": CuratedSpec("TANK_MONO_1M", "FL-R120 RCS Fuel Tank", "fuel_tank", "MonoPropellant", "1.25m inline monopropellant tank"),
    "Size1p5_Monoprop": CuratedSpec("TANK_MONO_1P5M", "FL-R400 Monopropellant Tank", "fuel_tank", "MonoPropellant", "1.875m inline monopropellant tank"),
    "RCSTank1-2": CuratedSpec("TANK_MONO_2M", "FL-R750 RCS Fuel Tank", "fuel_tank", "MonoPropellant", "2.5m large inline monopropellant tank"),

    # --- Additional Liquid / Vacuum / Ion / Nuclear Engines ---
    "microEngine_v2": CuratedSpec("ENG_ANT", 'LV-1 "Ant"', "liquid_engine", "LFO", "Ultra-light 0.625m micro satellite thruster"),
    "radialEngineMini_v2": CuratedSpec("ENG_SPIDER", 'LV-1R "Spider"', "liquid_engine", "LFO", "Tiny radial gimballed probe/lander engine"),
    "smallRadialEngine_v2": CuratedSpec("ENG_TWITCH", '24-77 "Twitch"', "liquid_engine", "LFO", "Compact radial high-gimbal lander/probe engine"),
    "liquidEngineMini_v2": CuratedSpec("ENG_SPARK", '48-7S "Spark"', "liquid_engine", "LFO", "High-TWR 0.625m upper stage and satellite engine"),
    "LiquidEngineRV-1": CuratedSpec("ENG_CUB", 'RV-1 "Cub" Vernier Engine', "liquid_engine", "LFO", "High-gimbal 0.625m radial/inline vernier engine"),
    "omsEngine": CuratedSpec("ENG_PUFF", 'O-10 "Puff" MonoPropellant Engine', "liquid_engine", "MonoPropellant", "Radial monopropellant orbital maneuvering engine"),
    "ionEngine": CuratedSpec("ENG_DAWN", 'IX-6315 "Dawn" Electric Propulsion', "liquid_engine", "XenonGas", "Ultra-high-Isp xenon ion engine for deep-space satellites"),
    "radialLiquidEngine1-2": CuratedSpec("ENG_THUD", 'Mk-55 "Thud"', "liquid_engine", "LFO", "Radial-mount atmospheric/sustainer gimballed engine"),
    "toroidalAerospike": CuratedSpec("ENG_DART", 'T-1 Toroidal Aerospike "Dart"', "liquid_engine", "LFO", "High-efficiency sea-level and vacuum aerospike engine"),
    "SSME": CuratedSpec("ENG_VECTOR", 'S3 KS-25 "Vector"', "liquid_engine", "LFO", "Extreme-thrust high-gimbal 1.25m/radial booster engine"),
    "nuclearEngine": CuratedSpec("ENG_NERV", 'LV-N "Nerv" Atomic Rocket Motor', "liquid_engine", "LiquidFuel", "800s Isp LiquidFuel-only nuclear vacuum transfer engine"),
    "LiquidEngineLV-T91": CuratedSpec("ENG_CHEETAH", 'LV-T91 "Cheetah"', "liquid_engine", "LFO", "High-Isp 1.875m vacuum upper stage engine"),
    "LiquidEngineLV-TX87": CuratedSpec("ENG_BOBCAT", 'LV-TX87 "Bobcat"', "liquid_engine", "LFO", "1.875m first-stage booster engine"),
    "LiquidEngineRK-7": CuratedSpec("ENG_KODIAK", 'RK-7 "Kodiak"', "liquid_engine", "LFO", "High-thrust 1.875m core booster engine without gimbal"),
    "liquidEngine2-2_v2": CuratedSpec("ENG_POODLE", 'RE-L10 "Poodle"', "liquid_engine", "LFO", "High-efficiency 2.5m orbital transfer and lander engine"),
    "Size2LFB_v2": CuratedSpec("ENG_TWINBOAR", 'KR-1x2 "Twin-Boar"', "liquid_engine", "LFO", "Integrated 2.5m twin booster engine with built-in fuel tank"),
    "LiquidEngineRE-I2": CuratedSpec("ENG_SKIFF", 'RE-I2 "Skiff"', "liquid_engine", "LFO", "Lightweight 2.5m sustainer and upper stage engine"),
    "LiquidEngineRE-J10": CuratedSpec("ENG_WOLFHOUND", 'RE-J10 "Wolfhound"', "liquid_engine", "LFO", "380s Isp heavy 2.5m vacuum transfer engine"),
    "LiquidEngineKE-1": CuratedSpec("ENG_MASTODON", 'KE-1 "Mastodon"', "liquid_engine", "LFO", "Heavy 2.5m/1.875m first-stage booster engine"),
    "Size3AdvancedEngine": CuratedSpec("ENG_RHINO", 'KR-2L+ "Rhino"', "liquid_engine", "LFO", "High-thrust 3.75m vacuum upper stage engine"),
    "Size3EngineCluster": CuratedSpec("ENG_MAMMOTH", 'S3 KS-25x4 "Mammoth"', "liquid_engine", "LFO", "4000 kN 3.75m heavy-lift booster cluster"),

    # --- Additional Solid Rocket Boosters ---
    "Mite": CuratedSpec("SRB_MITE", 'FM1 "Mite"', "srb", "SolidFuel", "Tiny 0.625m solid rocket motor"),
    "Shrimp": CuratedSpec("SRB_SHRIMP", 'F3S0 "Shrimp"', "srb", "SolidFuel", "Compact 0.625m high-thrust solid rocket booster"),
    "MassiveBooster": CuratedSpec("SRB_KICKBACK", 'S1 SRB-KD25k "Kickback"', "srb", "SolidFuel", "Long-burn 1.25m heavy solid rocket booster"),
    "Pollux": CuratedSpec("SRB_POLLUX", 'THK "Pollux"', "srb", "SolidFuel", "1.875m heavy solid rocket booster"),
    "Thoroughbred": CuratedSpec("SRB_THOROUGHBRED", 'S2-17 "Thoroughbred"', "srb", "SolidFuel", "2.5m heavy solid booster with thrust vectoring"),
    "Clydesdale": CuratedSpec("SRB_CLYDESDALE", 'S2-33 "Clydesdale"', "srb", "SolidFuel", "Ultra-heavy 2.5m solid rocket booster with thrust vectoring"),
    "sepMotor1": CuratedSpec("SRB_SEPRATRON", "Sepratron I", "srb", "SolidFuel", "Small radial solid stage-separation retro motor"),
    "LaunchEscapeSystem": CuratedSpec("SRB_LES", "Launch Escape System", "srb", "SolidFuel", "Crew capsule abort escape tower"),

    # --- Probe Cores (Satellites & Unmanned Rockets) ---
    "probeCoreSphere_v2": CuratedSpec("PROBE_STAYPUTNIK", "Probodobodyne Stayputnik", "probe", "", "Basic spherical satellite probe core without SAS"),
    "probeCoreCube": CuratedSpec("PROBE_QBE", "Probodobodyne QBE", "probe", "", "Compact cubic satellite core with basic SAS"),
    "probeCoreOcto_v2": CuratedSpec("PROBE_OKTO", "Probodobodyne OKTO", "probe", "", "0.625m octagonal satellite probe core with SAS and reaction wheel"),
    "probeCoreOcto2_v2": CuratedSpec("PROBE_OKTO2", "Probodobodyne OKTO2", "probe", "", "Ultra-light flat 0.625m satellite core"),
    "probeCoreHex_v2": CuratedSpec("PROBE_HECS", "Probodobodyne HECS", "probe", "", "0.625m hexagonal probe core with prograde/retrograde SAS"),
    "HECS2_ProbeCore": CuratedSpec("PROBE_HECS2", "Probodobodyne HECS2", "probe", "", "1.25m high-capacity satellite bus with battery and reaction wheel"),
    "probeStackSmall": CuratedSpec("PROBE_RC001S", "RC-001S Remote Guidance Unit", "probe", "", "1.25m inline autonomous rocket guidance unit"),
    "probeStackLarge": CuratedSpec("PROBE_RCL01", "RC-L01 Remote Guidance Unit", "probe", "", "2.5m inline heavy rocket guidance unit"),
    "MpoProbe": CuratedSpec("PROBE_MPO", "MPO Probe", "probe", "", "Deep-space science orbiter probe bus"),
    "MtmStage": CuratedSpec("PROBE_MTM", "MTM Transfer Stage", "probe", "", "Deep-space solar/ion transfer probe bus"),

    # --- Crew Command Pods & Lander Cabins ---
    "mk1pod_v2": CuratedSpec("POD_MK1", "Mk1 Command Pod", "command_pod", "", "1-crew 1.25m orbital reentry capsule"),
    "mk1-3pod": CuratedSpec("POD_MK1_3", "Mk1-3 Command Pod", "command_pod", "", "3-crew 2.5m orbital reentry capsule"),
    "Mk2Pod": CuratedSpec("POD_MK2", "Mk2 Command Pod", "command_pod", "", "2-crew 1.875m reentry command pod"),
    "kv1Pod": CuratedSpec("POD_KV1", 'KV-1 "Onion" Reentry Module', "command_pod", "", "1-crew 1.25m spherical reentry capsule with heatshield"),
    "kv2Pod": CuratedSpec("POD_KV2", 'KV-2 "Pea" Reentry Module', "command_pod", "", "2-crew 1.25m spherical reentry capsule with heatshield"),
    "kv3Pod": CuratedSpec("POD_KV3", 'KV-3 "Pomegranate" Reentry Module', "command_pod", "", "3-crew 1.25m spherical reentry capsule with heatshield"),
    "landerCabinSmall": CuratedSpec("POD_LANDER_MK1", "Mk1 Lander Can", "command_pod", "", "Lightweight 1-crew 1.25m vacuum lander cabin"),
    "mk2LanderCabin_v2": CuratedSpec("POD_LANDER_MK2", "Mk2 Lander Can", "command_pod", "", "2-crew 2.5m vacuum lander cabin"),
    "MEMLander": CuratedSpec("POD_MEM", "Munar Excursion Module (MEM)", "command_pod", "", "2-crew integrated lunar lander command module"),
    "cupola": CuratedSpec("POD_CUPOLA", "PPD-12 Cupola Module", "command_pod", "", "1-crew orbital observation station module"),
    "crewCabin": CuratedSpec("POD_HITCHHIKER", "PPD-10 Hitchhiker Storage Container", "command_pod", "", "4-crew 2.5m orbital station habitation module"),

    # --- Satellite & Deep-Space Antennas ---
    "longAntenna": CuratedSpec("ANT_COMM16", "Communotron 16", "antenna", "", "Lightweight deployable omnidirectional satellite antenna"),
    "SurfAntenna": CuratedSpec("ANT_COMM16S", "Communotron 16-S", "antenna", "", "Fixed surface-mount omnidirectional satellite antenna"),
    "mediumDishAntenna": CuratedSpec("ANT_DTS_M1", "Communotron DTS-M1", "antenna", "", "Deployable medium-range directional satellite dish"),
    "HighGainAntenna": CuratedSpec("ANT_HG55", "Communotron HG-55", "antenna", "", "Long-range directional deep-space communication dish"),
    "commDish": CuratedSpec("ANT_COMM88", "Communotron 88-88", "antenna", "", "Extreme-range interplanetary directional communication dish"),
    "HighGainAntenna5_v2": CuratedSpec("ANT_HG5_RELAY", "HG-5 High Gain Antenna", "antenna", "", "Compact deployable relay antenna for LKO/Mun comsat networks"),
    "RelayAntenna5": CuratedSpec("ANT_RA2_RELAY", "RA-2 Relay Antenna", "antenna", "", "Medium relay dish for Mun/Minmus satellite constellations"),
    "RelayAntenna50": CuratedSpec("ANT_RA15_RELAY", "RA-15 Relay Antenna", "antenna", "", "Long-range relay dish for interplanetary relay satellites"),
    "RelayAntenna100": CuratedSpec("ANT_RA100_RELAY", "RA-100 Relay Antenna", "antenna", "", "Deep-space heavyweight relay dish"),

    # --- Electrical: Solar Panels, RTG, Fuel Cells, Batteries ---
    "solarPanels5": CuratedSpec("SOLAR_OXSTAT", "OX-STAT Photovoltaic Panels", "electrical", "", "Ultra-light static solar panel for small satellites"),
    "LgRadialSolarPanel": CuratedSpec("SOLAR_OXSTAT_LARGE", "OX-STAT-XL Photovoltaic Panels", "electrical", "", "Large static radial solar panel"),
    "solarPanels4": CuratedSpec("SOLAR_OX4L", "OX-4L 1x6 Photovoltaic Panels", "electrical", "", "Lightweight deployable 1x6 tracking solar array"),
    "solarPanels3": CuratedSpec("SOLAR_OX4W", "OX-4W 3x2 Photovoltaic Panels", "electrical", "", "Lightweight deployable 3x2 tracking solar array"),
    "solarPanels2": CuratedSpec("SOLAR_SPL", "SP-L 1x6 Photovoltaic Panels", "electrical", "", "Shrouded deployable 1x6 tracking solar array"),
    "solarPanels1": CuratedSpec("SOLAR_SPW", "SP-W 3x2 Photovoltaic Panels", "electrical", "", "Shrouded deployable 3x2 tracking solar array"),
    "solarPanelOX10L": CuratedSpec("SOLAR_OX10L", "OX-10L 1x5 Photovoltaic Panels", "electrical", "", "Medium unshielded 1x5 satellite solar array"),
    "solarPanelOX10C": CuratedSpec("SOLAR_OX10C", "OX-10C Photovoltaic Panels", "electrical", "", "Compact unshielded circular/wide solar array"),
    "solarPanelSP10L": CuratedSpec("SOLAR_SP10L", "SP-10L 1x5 Photovoltaic Panels", "electrical", "", "Medium shrouded 1x5 satellite solar array"),
    "solarPanelSP10C": CuratedSpec("SOLAR_SP10C", "SP-10C Photovoltaic Panels", "electrical", "", "Medium shrouded satellite solar array"),
    "largeSolarPanel": CuratedSpec("SOLAR_GIGANTOR", "Gigantor XL Solar Array", "electrical", "", "High-output solar array for stations and ion satellites"),
    "rtg": CuratedSpec("PWR_RTG", "PB-NUK Radioisotope Thermoelectric Generator", "electrical", "", "Continuous nuclear power source independent of sunlight"),
    "FuelCell": CuratedSpec("PWR_FUELCELL", "Fuel Cell", "electrical", "", "Converts LFO into high electrical power"),
    "FuelCellArray": CuratedSpec("PWR_FUELCELL_ARRAY", "Fuel Cell Array", "electrical", "", "High-output fuel cell bank for heavy craft"),
    "batteryPack": CuratedSpec("BAT_Z100", "Z-100 Rechargeable Battery Pack", "electrical", "", "Radial 100 EC satellite battery"),
    "batteryBankMini": CuratedSpec("BAT_Z200", "Z-200 Rechargeable Battery Bank", "electrical", "", "Inline 0.625m 200 EC satellite battery"),
    "ksp_r_largeBatteryPack": CuratedSpec("BAT_Z400", "Z-400 Rechargeable Battery", "electrical", "", "Radial 400 EC satellite battery"),
    "batteryBank": CuratedSpec("BAT_Z1K", "Z-1k Rechargeable Battery Bank", "electrical", "", "Inline 1.25m 1000 EC battery bank"),
    "batteryBankLarge": CuratedSpec("BAT_Z4K", "Z-4K Rechargeable Battery Bank", "electrical", "", "Inline 2.5m 4000 EC battery bank"),

    # --- Science & Orbital Survey Payloads ---
    "sensorThermometer": CuratedSpec("SCI_THERMOMETER", "2HOT Thermometer", "science", "", "Compact radial temperature science sensor"),
    "sensorBarometer": CuratedSpec("SCI_BAROMETER", "PresMat Barometer", "science", "", "Compact radial atmospheric pressure science sensor"),
    "sensorAccelerometer": CuratedSpec("SCI_ACCELEROMETER", "Double-C Seismic Accelerometer", "science", "", "Surface seismic science instrument"),
    "sensorGravimeter": CuratedSpec("SCI_GRAVIMETER", "GRAVMAX Negative Gravioli Detector", "science", "", "Orbital gravity science sensor for satellites"),
    "Magnetometer": CuratedSpec("SCI_MAGNETOMETER", "Magnetometer Boom", "science", "", "Deployable magnetic field science sensor for satellites"),
    "sensorAtmosphere": CuratedSpec("SCI_ATMO", "Atmospheric Fluid Spectro-Variometer", "science", "", "Atmospheric composition science instrument"),
    "GooExperiment": CuratedSpec("SCI_GOO", "Mystery Goo Containment Unit", "science", "", "Radial biological/materials science canister"),
    "science_module": CuratedSpec("SCI_MATERIALS", "SC-9001 Science Jr.", "science", "", "1.25m materials science bay"),
    "ScienceBox": CuratedSpec("SCI_STORAGE", "Experiment Storage Unit", "science", "", "Compact 0.625m returnable science data container"),
    "SurveyScanner": CuratedSpec("SCI_SCANNER_M700", "M700 Survey Scanner", "science", "", "Polar-orbit resource survey satellite scanner"),
    "OrbitalScanner": CuratedSpec("SCI_SCANNER_M4435", "M4435 Narrow-Band Scanner", "science", "", "Orbital high-resolution resource scanner"),
    "InfraredTelescope": CuratedSpec("SCI_TELESCOPE", "SENTINEL Infrared Telescope", "science", "", "Space telescope payload for orbital asteroid survey"),
    "Large_Crewed_Lab": CuratedSpec("SCI_LAB", "Mobile Processing Lab MPL-LG-2", "science", "", "2.5m orbital science processing station lab"),

    # --- Decouplers, Separators, Radial Decouplers & Engine Plates ---
    "Decoupler_0": CuratedSpec("DECOUPLER_06M", "TD-06 Decoupler", "decoupler", "", "0.625m interstage decoupler"),
    "Decoupler_1p5": CuratedSpec("DECOUPLER_1P5M", "TD-18 Decoupler", "decoupler", "", "1.875m interstage decoupler"),
    "Decoupler_2": CuratedSpec("DECOUPLER_2M", "TD-25 Decoupler", "decoupler", "", "2.5m interstage decoupler"),
    "Decoupler_3": CuratedSpec("DECOUPLER_3M", "TD-37 Decoupler", "decoupler", "", "3.75m interstage decoupler"),
    "Decoupler_4": CuratedSpec("DECOUPLER_4M", "TD-50 Decoupler", "decoupler", "", "5.0m interstage decoupler"),
    "Separator_0": CuratedSpec("SEPARATOR_06M", "TS-06 Stack Separator", "decoupler", "", "0.625m dual-side stack separator"),
    "Separator_1": CuratedSpec("SEPARATOR_1M", "TS-12 Stack Separator", "decoupler", "", "1.25m dual-side stack separator"),
    "Separator_1p5": CuratedSpec("SEPARATOR_1P5M", "TS-18 Stack Separator", "decoupler", "", "1.875m dual-side stack separator"),
    "Separator_2": CuratedSpec("SEPARATOR_2M", "TS-25 Stack Separator", "decoupler", "", "2.5m dual-side stack separator"),
    "Separator_3": CuratedSpec("SEPARATOR_3M", "TS-37 Stack Separator", "decoupler", "", "3.75m dual-side stack separator"),
    "Separator_4": CuratedSpec("SEPARATOR_4M", "TS-50 Stack Separator", "decoupler", "", "5.0m dual-side stack separator"),
    "radialDecoupler": CuratedSpec("DECOUPLER_RADIAL_TT38K", "TT-38K Radial Decoupler", "decoupler", "", "Low-profile radial booster decoupler"),
    "radialDecoupler2": CuratedSpec("DECOUPLER_RADIAL_TT70", "TT-70 Radial Decoupler", "decoupler", "", "Wide-clearance radial booster decoupler"),
    "radialDecoupler1-2": CuratedSpec("DECOUPLER_RADIAL_HYDRA", "Hydraulic Detachment Manifold", "decoupler", "", "Heavy-duty radial booster decoupler"),
    "Size1p5_Strut_Decoupler": CuratedSpec("DECOUPLER_STRUT_1P5M", "Size 1.5 Structural Decoupler", "decoupler", "", "1.875m structural shroud decoupler"),
    "EnginePlate5": CuratedSpec("ENGPLATE_1M", "EP-12 Engine Plate", "decoupler", "", "1.25m engine cluster mount with integrated decoupler"),
    "EnginePlate1p5": CuratedSpec("ENGPLATE_1P5M", "EP-18 Engine Plate", "decoupler", "", "1.875m engine cluster mount with integrated decoupler"),
    "EnginePlate2": CuratedSpec("ENGPLATE_2M", "EP-25 Engine Plate", "decoupler", "", "2.5m engine cluster mount with integrated decoupler"),
    "EnginePlate3": CuratedSpec("ENGPLATE_3M", "EP-37 Engine Plate", "decoupler", "", "3.75m engine cluster mount with integrated decoupler"),
    "EnginePlate4": CuratedSpec("ENGPLATE_4M", "EP-50 Engine Plate", "decoupler", "", "5.0m engine cluster mount with integrated decoupler"),

    # --- Docking Ports & Capture Claws ---
    "dockingPort3": CuratedSpec("DOCKING_JR", "Clamp-O-Tron Docking Port Jr.", "docking", "", "0.625m small satellite/probe docking port"),
    "dockingPort2": CuratedSpec("DOCKING_STD", "Clamp-O-Tron Docking Port", "docking", "", "1.25m standard orbital docking port"),
    "dockingPort1": CuratedSpec("DOCKING_SHIELDED", "Clamp-O-Tron Shielded Docking Port", "docking", "", "1.25m shielded reentry-safe docking port"),
    "dockingPortLarge": CuratedSpec("DOCKING_SR", "Clamp-O-Tron Docking Port Sr.", "docking", "", "2.5m heavy orbital station docking port"),
    "GrapplingDevice": CuratedSpec("CLAW_STD", "Advanced Grabbing Unit (Klaw)", "docking", "", "Surface-capture claw for asteroid/debris rendezvous"),
    "smallClaw": CuratedSpec("CLAW_SMALL", "Advanced Grabbing Unit Jr.", "docking", "", "0.625m compact capture claw for debris/satellite servicing"),

    # --- Attitude Control: Reaction Wheels & RCS ---
    "advSasModule": CuratedSpec("REACTION_WHEEL_1M", "Advanced Inline Stabilizer", "control", "", "1.25m high-torque SAS reaction wheel"),
    "asasmodule1-2": CuratedSpec("REACTION_WHEEL_2M", "Advanced Reaction Wheel Module, Large", "control", "", "2.5m heavy SAS reaction wheel"),
    "RCSBlock_v2": CuratedSpec("RCS_BLOCK_RV105", "RV-105 RCS Thruster Block", "control", "", "4-way radial monopropellant attitude/translation thruster"),
    "RCSblock_01_small": CuratedSpec("RCS_BLOCK_SMALL", "RV-1X Variable Thruster Block", "control", "", "Compact low-mass satellite RCS thruster block"),
    "linearRcs": CuratedSpec("RCS_LINEAR", "Place-Anywhere 7 Linear RCS Port", "control", "", "Single-axis radial monopropellant RCS thruster"),
    "RCSLinearSmall": CuratedSpec("RCS_LINEAR_SMALL", "Place-Anywhere 1 Linear RCS Port", "control", "", "Micro linear RCS port for satellites"),
    "vernierEngine": CuratedSpec("RCS_VERNIER", "Vernor Engine", "control", "", "High-thrust LFO attitude control vernier thruster"),

    # --- Rocket Aerodynamic Fins ---
    "winglet": CuratedSpec("FINS_AVT1", "AV-T1 Winglet", "aero_fin", "", "Static medium aerodynamic stabilizing fin"),
    "R8winglet": CuratedSpec("FINS_AVR8", "AV-R8 Winglet", "aero_fin", "", "All-moving controllable rocket aerodynamic fin"),
    "winglet3": CuratedSpec("FINS_DELTA", "Delta-Deluxe Winglet", "aero_fin", "", "Controllable aerodynamic rocket fin with trailing elevon"),
    "tailfin": CuratedSpec("FINS_TAIL", "Tail Fin", "aero_fin", "", "Large controllable aerodynamic stabilizer fin"),

    # --- Nose Cones ---
    "standardNoseCone": CuratedSpec("NOSECONE_SMALL", "Small Nose Cone", "aero_nosecone", "", "0.625m aerodynamic nose cone"),
    "pointyNoseConeA": CuratedSpec("NOSECONE_ADV_A", "Advanced Nose Cone - Type A", "aero_nosecone", "", "1.25m low-drag pointed aerodynamic nose cone"),
    "pointyNoseConeB": CuratedSpec("NOSECONE_ADV_B", "Advanced Nose Cone - Type B", "aero_nosecone", "", "1.25m slanted radial booster nose cone"),
    "Size_1_5_Cone": CuratedSpec("NOSECONE_1P5M", "Protective Nose Cone Mk5A", "aero_nosecone", "", "1.875m aerodynamic rocket nose cone"),
    "rocketNoseCone_v3": CuratedSpec("NOSECONE_2M", "Protective Rocket Nose Cone Mk7", "aero_nosecone", "", "2.5m aerodynamic rocket nose cone"),
    "rocketNoseConeSize3": CuratedSpec("NOSECONE_3M", "Protective Rocket Nose Cone Mk12A", "aero_nosecone", "", "3.75m aerodynamic rocket nose cone"),
    "rocketNoseConeSize4": CuratedSpec("NOSECONE_4M", "Protective Rocket Nose Cone Mk16A", "aero_nosecone", "", "5.0m aerodynamic rocket nose cone"),

    # --- Payload Fairings ---
    "fairingSize1": CuratedSpec("FAIRING_1M", "AE-FF1 Airstream Protective Shell (1.25m)", "fairing", "", "1.25m jettisonable payload fairing reducing ascent drag"),
    "fairingSize1p5": CuratedSpec("FAIRING_1P5M", "AE-FF1.5 Airstream Protective Shell (1.875m)", "fairing", "", "1.875m jettisonable payload fairing"),
    "fairingSize2": CuratedSpec("FAIRING_2M", "AE-FF2 Airstream Protective Shell (2.5m)", "fairing", "", "2.5m jettisonable payload fairing"),
    "fairingSize3": CuratedSpec("FAIRING_3M", "AE-FF3 Airstream Protective Shell (3.75m)", "fairing", "", "3.75m jettisonable payload fairing"),
    "fairingSize4": CuratedSpec("FAIRING_4M", "AE-FF5 Airstream Protective Shell (5m)", "fairing", "", "5.0m jettisonable payload fairing"),

    # --- Service Bays / Modules ---
    "ServiceBay_125_v2": CuratedSpec("SERVICEBAY_1M", "Service Bay (1.25m)", "service_bay", "", "1.25m inline shielded equipment bay for satellite instruments"),
    "ServiceModule18": CuratedSpec("SERVICEBAY_1P5M", "SM-18 Service Module", "service_bay", "", "1.875m inline equipment service bay"),
    "ServiceBay_250_v2": CuratedSpec("SERVICEBAY_2M", "Service Bay (2.5m)", "service_bay", "", "2.5m inline shielded equipment bay"),
    "ServiceModule25": CuratedSpec("SERVICEBAY_SM25", "SM-25 Service Module", "service_bay", "", "2.5m heavy command service module bay"),
    "Size1to0ServiceModule": CuratedSpec("SERVICEBAY_SM6A", "SM-6A Service Module", "service_bay", "", "1.25m to 0.625m tapered service bay"),

    # --- Recovery: Heat Shields & Parachutes ---
    "HeatShield0": CuratedSpec("HEATSHIELD_06M", "Heat Shield (0.625m)", "recovery", "", "0.625m ablative reentry heat shield"),
    "HeatShield1p5": CuratedSpec("HEATSHIELD_1P5M", "Heat Shield (1.875m)", "recovery", "", "1.875m ablative reentry heat shield"),
    "HeatShield2": CuratedSpec("HEATSHIELD_2M", "Heat Shield (2.5m)", "recovery", "", "2.5m ablative reentry heat shield"),
    "HeatShield3": CuratedSpec("HEATSHIELD_3M", "Heat Shield (3.75m)", "recovery", "", "3.75m ablative reentry heat shield"),
    "InflatableHeatShield": CuratedSpec("HEATSHIELD_INFLATABLE", "Heat Shield (10m) Inflatable", "recovery", "", "10m inflatable decelerator heat shield"),
    "parachuteLarge": CuratedSpec("PARACHUTE_MK16_LARGE", "Mk16-XL Parachute", "recovery", "", "1.25m heavy inline landing parachute"),
    "parachuteRadial": CuratedSpec("PARACHUTE_RADIAL", "Mk2-R Radial-Mount Parachute", "recovery", "", "Radial landing parachute for heavy capsules/boosters"),
    "parachuteDrogue": CuratedSpec("PARACHUTE_DROGUE", "Mk25 Parachute", "recovery", "", "1.25m inline supersonic drogue parachute"),
    "radialDrogue": CuratedSpec("PARACHUTE_DROGUE_RADIAL", "Mk12-R Radial-Mount Drogue Chute", "recovery", "", "Radial supersonic drogue deceleration chute"),

    # --- Thermal Radiators (for Nuclear LV-N & Satellites) ---
    "radPanelSm": CuratedSpec("RADIATOR_PANEL_SM", "Radiator Panel (small)", "thermal", "", "Small static spacecraft heat radiator"),
    "radPanelLg": CuratedSpec("RADIATOR_PANEL_LG", "Radiator Panel (large)", "thermal", "", "Large static spacecraft heat radiator"),
    "foldingRadSmall": CuratedSpec("RADIATOR_FOLD_SM", "Thermal Control System (small)", "thermal", "", "Small deployable active spacecraft radiator"),
    "foldingRadMed": CuratedSpec("RADIATOR_FOLD_MED", "Thermal Control System (medium)", "thermal", "", "Medium deployable active spacecraft radiator"),
    "foldingRadLarge": CuratedSpec("RADIATOR_FOLD_LG", "Thermal Control System (large)", "thermal", "", "Large deployable active spacecraft radiator"),

    # --- Landing Legs (for Moon/Lander Missions) ---
    "miniLandingLeg": CuratedSpec("LEG_LT05", "LT-05 Micro Landing Strut", "landing", "", "Lightweight micro lander leg for small probes"),
    "landingLeg1": CuratedSpec("LEG_LT1", "LT-1 Landing Struts", "landing", "", "Medium retractable lander leg"),
    "landingLeg1-2": CuratedSpec("LEG_LT2", "LT-2 Landing Strut", "landing", "", "Heavy retractable lander leg"),

    # --- Structural Rocket Adapters, Multi-Couplers, Struts, Clamps & Satellite Buses ---
    "adapterSmallMiniShort": CuratedSpec("ADAPTER_1_06_SHORT", "FL-A5 Adapter", "structural", "", "Short 1.25m to 0.625m structural adapter"),
    "adapterSmallMiniTall": CuratedSpec("ADAPTER_1_06_TALL", "FL-A10 Adapter", "structural", "", "Tall 1.25m to 0.625m structural adapter"),
    "largeAdapter": CuratedSpec("ADAPTER_2_1_BRAND", "Rockomax Brand Adapter", "structural", "", "Tall 2.5m to 1.25m structural adapter"),
    "largeAdapter2": CuratedSpec("ADAPTER_2_1_FLAT", "Rockomax Brand Adapter 02", "structural", "", "Flat 2.5m to 1.25m structural adapter"),
    "stackBiCoupler_v2": CuratedSpec("COUPLER_BI_1M", "TVR-200 Stack Bi-Coupler", "structural", "", "1.25m twin-engine/tank splitter"),
    "stackTriCoupler_v2": CuratedSpec("COUPLER_TRI_1M", "TVR-1180C Mk1 Stack Tri-Coupler", "structural", "", "1.25m triple-engine/tank splitter"),
    "stackQuadCoupler": CuratedSpec("COUPLER_QUAD_1M", "TVR-2160C Mk2 Stack Quad-Coupler", "structural", "", "1.25m quad-engine/tank splitter"),
    "adapterLargeSmallBi": CuratedSpec("COUPLER_BI_2M", "TVR-200L Stack Bi-Adapter", "structural", "", "2.5m to dual 1.25m adapter"),
    "adapterLargeSmallTri": CuratedSpec("COUPLER_TRI_2M", "TVR-300L Stack Tri-Adapter", "structural", "", "2.5m to triple 1.25m adapter"),
    "adapterLargeSmallQuad": CuratedSpec("COUPLER_QUAD_2M", "TVR-400L Stack Quad-Adapter", "structural", "", "2.5m to quad 1.25m adapter"),
    "strutConnector": CuratedSpec("STRUT_EAS4", "EAS-4 Strut Connector", "structural", "", "Reinforcing structural strut stabilizing heavy boosters"),
    "fuelLine": CuratedSpec("FUEL_DUCT", "FTX-2 External Fuel Duct", "structural", "", "Cross-feed fuel line for asparagus/parallel staging"),
    "launchClamp1": CuratedSpec("LAUNCH_CLAMP", "TT18-A Launch Stability Enhancer", "structural", "", "Pad launch clamp holding rocket until engine ignition"),
    "strutOcto": CuratedSpec("TRUSS_OCTO", "Octagonal Strut", "structural", "", "Lightweight octagonal satellite bus frame"),
    "strutCube": CuratedSpec("TRUSS_CUBIC", "Cubic Octagonal Strut", "structural", "", "Micro cubic satellite/engine mounting truss"),
    "trussPiece1x": CuratedSpec("TRUSS_MODULAR", "Modular Girder Segment", "structural", "", "Structural girder truss for satellites and orbital frames"),
    "stackPoint1": CuratedSpec("RADIAL_ATTACH", "BZ-52 Radial Attachment Point", "structural", "", "Radial surface node adapter for tanks and engines"),
}

# Only verified numeric calibrations / rounded MVP passport figures that keep docs/08 & Stage 1
# checkpoints bit-identical while sourcing all 219 new parts 100% from local KSP 1.12.5 files.
def _cube(top: tuple[float, float], bottom: tuple[float, float], sides: tuple[tuple[float, float], ...]) -> dict[str, Any]:
    return {"top": list(top), "bottom": list(bottom), "sides": [list(s) for s in sides]}


MVP_CALIBRATED_OVERRIDES: dict[str, dict[str, Any]] = {
    "TANK_FLT100": {"drag_area": 1.2, "length_m": 0.625},
    "TANK_FLT200": {"drag_area": 1.2, "length_m": 1.1105},
    "TANK_FLT400": {"drag_area": 1.2, "length_m": 1.8942},
    "TANK_FLT800": {"drag_area": 1.2, "length_m": 3.7625},
    "TANK_JUMBO64": {"drag_area": 4.9, "length_m": 7.46},
    "ENG_MAINSAIL": {"thrust_asl": 1379.0},
    "SRB_FLEA": {"thrust_asl": 162.9, "drag_area": 1.2},
    "SRB_HAMMER": {"thrust_asl": 197.9, "drag_area": 1.2},
    "SRB_THUMPER": {"thrust_asl": 250.0, "drag_area": 1.2},
    # The calibrated drag cubes of the MVP parts come from docs/08 section 4.7
    # (load_reference_cubes), not from the local PartDatabase.cfg.
}


DOC08 = REPO / "docs" / "08_PARTS_AND_CONSTANTS_REFERENCE.md"
# Rows of the docs/08 section 4.7 table that stand for a payload command part.
_DOC08_PAYLOAD_ROWS = {"от 0.8 т": "POD_MK1", "легче 0.8 т": "PROBE_RC001S"}


def load_reference_cubes(doc: Path = DOC08) -> dict[str, dict[str, Any]]:
    """Drag cubes the simulator was calibrated with in KSP (docs/08 section 4.7): the 19 MVP parts,
    the five engine shrouds and the two payload command parts.

    PartDatabase.cfg is rendered by each game install on its own GPU and shifts in the 4th digit
    even between launches of one install (FL-T100 0.9103 -> 0.9102), so these cubes are pinned
    to the table the in-game calibration used instead of being re-read on every extraction.
    """
    text = doc.read_text(encoding="utf-8")
    table = text[text.index("### 4.7.") : text.index("### 4.8.")]

    def face(cell: str) -> list[float]:
        a, d = (float(x) for x in cell.split("/"))
        return [a, d]

    out: dict[str, dict[str, Any]] = {}
    for line in table.splitlines():
        if not line.startswith("| `"):
            continue
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        label = cells[0]
        token = label.split("`")[1]
        if token == "PAYLOAD_*":
            token = next((t for key, t in _DOC08_PAYLOAD_ROWS.items() if key in label), "")
            if not token:
                continue
        cube = {
            "top": face(cells[2]),
            "bottom": face(cells[3]),
            "sides": [face(c) for c in cells[4].split(";")],
        }
        key = "drag_cube_shrouded" if "кожух" in label else "drag_cube"
        out.setdefault(token, {})[key] = cube
    return out


def load_resource_densities(gamedata_dir: Path) -> dict[str, float]:
    """Read resource densities (tonnes/unit) from Squad/Resources/*.cfg."""
    densities: dict[str, float] = {}
    for rcfg in sorted((gamedata_dir / "Squad" / "Resources").glob("*.cfg")):
        rn = parse_confignode(read_text(rcfg))
        for ch in children(rn, "RESOURCE_DEFINITION"):
            name = value(ch, "name", "")
            if name:
                densities[name] = float(value(ch, "density", "0"))
    return densities


def _infer_drag_area(bulkhead: str, category: str) -> float:
    if category not in {"fuel_tank", "command_pod", "probe", "aero_nosecone", "fairing"}:
        return 0.0
    for prof in (p.strip() for p in bulkhead.split(",")):
        if prof in BULKHEAD_DRAG_AREA:
            return BULKHEAD_DRAG_AREA[prof]
    return 0.0


def _cube_from_24(nums: list[float]) -> dict[str, Any]:
    """Convert KSP 24-float cube [6*(area,drag,depth), center(3), size(3)] to top/bottom/sides."""
    faces = [[round(nums[i * 3], 4), round(nums[i * 3 + 1], 4)] for i in range(6)]
    return {
        "top": faces[2],
        "bottom": faces[3],
        "sides": [faces[0], faces[1], faces[4], faces[5]],
    }


def load_part_database(ksp_dir: Path) -> dict[str, tuple[dict[str, list[float]], bool]]:
    """Read PartDatabase.cfg -> {part_name: ({variant: floats}, is_procedural)}."""
    pdb_path = ksp_dir / "PartDatabase.cfg"
    if not pdb_path.is_file():
        raise FileNotFoundError(f"PartDatabase.cfg not found in {ksp_dir}")
    pdb = parse_confignode(read_text(pdb_path))
    out: dict[str, tuple[dict[str, list[float]], bool]] = {}
    for node in children(pdb, "PART"):
        url = value(node, "url", "") or ""
        pname = url.split("/")[-1]
        if not pname:
            continue
        dc = next(iter(children(node, "DRAG_CUBE")), None)
        if dc is None:
            continue
        is_proc = (value(dc, "procedural", "False") or "False").lower() == "true"
        variants: dict[str, list[float]] = {}
        for line in values(dc, "cube"):
            parts = [s.strip() for s in line.split(",")]
            if len(parts) >= 25:
                variants[parts[0]] = [float(x) for x in parts[1:25]]
        out[pname] = (variants, is_proc)
    return out


def _select_launch_cube_variant(variants: dict[str, list[float]]) -> list[float] | None:
    """Pick the stowed/clean launch drag cube variant matching KSP assembly state."""
    for key in ("Default", "Clean", "0", "PACKED", "RETRACTED", "Retracted", "neutral"):
        if key in variants:
            return variants[key]
    if not variants:
        return None
    # Animated bays / shields / docked ports ("A"/"B", etc.): pick stowed (minimum area sum).
    return min(variants.values(), key=lambda nums: sum(nums[i * 3] for i in range(6)))


def _node_diameter(part_node: dict[str, Any], key: str, default_d: float) -> float:
    raw = value(part_node, key)
    if raw is None:
        return default_d
    nums = floats(raw)
    if len(nums) >= 7:
        return NODE_SIZE_DIAMETER_M.get(round(nums[6]), default_d)
    return default_d


def _procedural_cubes(
    raw: dict[str, Any], length_m: float | None, category: str
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """Build cylindrical drag cubes calibrated to KSP PartDatabase.cfg for procedural parts."""
    bulk_list = [p.strip() for p in raw["bulkhead"].split(",") if p.strip() in BULKHEAD_DIAMETER_M]
    default_d = BULKHEAD_DIAMETER_M[bulk_list[0]] if bulk_list else 1.25
    d_top = _node_diameter(raw["node"], "node_stack_top", default_d)
    d_bot = default_d
    for k in ("node_stack_bottom", "node_stack_bottom01", "node_stack_bottom1"):
        if value(raw["node"], k) is not None:
            d_bot = _node_diameter(raw["node"], k, default_d)
            break
    if raw["ksp_name"] == "ServiceModule25":
        d_top = d_bot = 2.5
    top_area = round(0.988 * math.pi * (0.5 * d_top) ** 2, 4)
    bot_area = round(0.988 * math.pi * (0.5 * d_bot) ** 2, 4)
    height = length_m if length_m is not None else 0.5
    d_mid = 0.5 * (d_top + d_bot)
    is_engine = category == "liquid_engine"
    clean_side = round((0.65 if is_engine else 0.99) * d_mid * height, 4)
    side_cd = 0.72 if is_engine else 0.76
    clean = _cube(
        (top_area, 0.95),
        (bot_area, 0.95),
        tuple((clean_side, side_cd) for _ in range(4)),
    )
    shrouded = None
    if is_engine and any(value(m, "name") == "ModuleJettison" for m in children(raw["node"], "MODULE")):
        shroud_side = round(0.99 * d_mid * height, 4)
        shrouded = _cube(
            (top_area, 0.95),
            (bot_area, 0.95),
            tuple((shroud_side, 0.775) for _ in range(4)),
        )
    return clean, shrouded


def _expand_atmosphere_curve(raw_keys: list[list[float]]) -> tuple[float, list[list[float]] | None]:
    """Return (isp_zero_atm, explicit_curve_if_needed)."""
    if not raw_keys:
        return 0.0, None
    sorted_keys = sorted(raw_keys, key=lambda k: k[0])
    isp_zero = sorted_keys[-1][0]
    has_tangents = any(len(k) >= 4 for k in sorted_keys)
    if len(sorted_keys) <= 3 and not has_tangents:
        return isp_zero, None
    # Fill 2-float endpoints using Unity's neighbor-slope rule if mixed with 4-float tangent keys.
    n = len(sorted_keys)
    out: list[list[float]] = []
    slopes = [
        (sorted_keys[i + 1][1] - sorted_keys[i][1]) / max(1e-9, sorted_keys[i + 1][0] - sorted_keys[i][0])
        for i in range(n - 1)
    ]
    for i, k in enumerate(sorted_keys):
        if len(k) >= 4:
            out.append([float(k[0]), float(k[1]), float(k[2]), float(k[3])])
        else:
            if i == 0:
                t = slopes[0] if slopes else 0.0
            elif i == n - 1:
                t = slopes[-1] if slopes else 0.0
            else:
                t = 0.5 * (slopes[i - 1] + slopes[i])
            out.append([float(k[0]), float(k[1]), round(t, 7), round(t, 7)])
    return isp_zero, out


def _extract_raw_parts(gamedata_dir: Path, densities: dict[str, float]) -> dict[str, dict[str, Any]]:
    raw_by_name: dict[str, dict[str, Any]] = {}
    pack_globs = [
        ("Squad", "Squad/Parts/**/*.cfg"),
        ("MakingHistory", "SquadExpansion/MakingHistory/Parts/**/*.cfg"),
    ]
    for pack, glob_pat in pack_globs:
        for cfg_path in sorted(gamedata_dir.glob(glob_pat)):
            if "@thumbs" in cfg_path.parts:
                continue
            rn = parse_confignode(read_text(cfg_path))
            for ch in children(rn, "PART"):
                name = value(ch, "name", "") or ""
                cat = value(ch, "category", "none") or "none"
                tech = value(ch, "TechRequired", "") or ""
                if not name or cat.lower() == "none" or tech.lower() == "unresearchable":
                    continue

                mass = float(value(ch, "mass", "0"))
                cost = round(float(value(ch, "cost", "0")))
                bulk = value(ch, "bulkheadProfiles", "") or ""
                node_scale = float(value(ch, "scale", "1.0")) * float(value(ch, "rescaleFactor", "1.25"))

                ar_raw = value(ch, "attachRules", "1,1,1,1,0") or "1,1,1,1,0"
                ar = [int(float(x)) for x in ar_raw.split(",")[:5]]
                can_stack = bool(ar and ar[0] == 1)

                ntop = value(ch, "node_stack_top")
                nbot = value(ch, "node_stack_bottom") or value(ch, "node_stack_bottom01") or value(ch, "node_stack_bottom1")
                top_y = floats(ntop)[1] * node_scale if ntop else None
                bot_y = floats(nbot)[1] * node_scale if nbot else None

                def _node_size(raw_val: str | None) -> int | None:
                    if raw_val is None:
                        return None
                    parts_n = [f.strip() for f in raw_val.split(",")]
                    return int(float(parts_n[6])) if len(parts_n) > 6 and parts_n[6] else 1

                node_sizes = [_node_size(ntop), _node_size(nbot)]
                if top_y is not None and bot_y is not None and bot_y > top_y:
                    node_sizes = [node_sizes[1], node_sizes[0]]

                # How a surface-attached part sits on its host: by a node on its side (SRBs, radial
                # tanks: it stands upright, its Y axis along the rocket) or by its base (antennas,
                # panels: node at its origin with a vertical normal, so it lies on its side and its
                # Y faces point across the flow).
                att_raw = value(ch, "node_attach")
                radial_mount = "upright"
                if att_raw:
                    att = floats(att_raw)
                    offset = math.hypot(att[0], att[2]) * node_scale
                    if offset < 1e-3 and len(att) >= 6 and abs(att[4]) >= 0.7:
                        radial_mount = "base"

                col_raw = value(ch, "CoLOffset")
                col_x = abs(floats(col_raw)[0]) if col_raw else 0.0

                blm = value(ch, "bodyLiftMultiplier")
                bl_unatt = (value(ch, "bodyLiftOnlyUnattachedLift", "False") or "False").lower() == "true"
                if (blm is not None and float(blm) == 0.0) or bl_unatt:
                    body_lift_mult = 0.0
                else:
                    body_lift_mult = 1.0

                resources: dict[str, float] = {}
                for sub in children(ch, "RESOURCE"):
                    rname = value(sub, "name", "") or ""
                    amt = float(value(sub, "maxAmount", value(sub, "amount", "0")))
                    resources[rname] = resources.get(rname, 0.0) + amt

                engines: list[dict[str, Any]] = []
                gimbal = 0.0
                wheel_torque = 0.0
                fin_lift = 0.0
                fin_ctrl = 0.0
                for sub in children(ch, "MODULE"):
                    mname = value(sub, "name", "") or ""
                    if mname in {"ModuleEngines", "ModuleEnginesFX"}:
                        raw_keys: list[list[float]] = []
                        isp_map: dict[float, float] = {}
                        for s2 in children(sub, "atmosphereCurve"):
                            for keyline in values(s2, "key"):
                                toks = floats(keyline)
                                if len(toks) >= 2:
                                    raw_keys.append(toks)
                                    isp_map[toks[0]] = toks[1]
                        isp_zero, isp_curve = _expand_atmosphere_curve(raw_keys)
                        engines.append(
                            {
                                "max_thrust": float(value(sub, "maxThrust", "0")),
                                "isp_vac": isp_map.get(0.0, 0.0),
                                "isp_asl": isp_map.get(1.0, 0.0),
                                "isp_zero_atm": isp_zero,
                                "isp_curve": isp_curve,
                                "throttle_locked": (value(sub, "throttleLocked", "False") or "False").lower() == "true",
                            }
                        )
                    elif mname == "ModuleGimbal":
                        gimbal = max(gimbal, float(value(sub, "gimbalRange", "0")))
                    elif mname == "ModuleReactionWheel":
                        wheel_torque = max(wheel_torque, float(value(sub, "PitchTorque", "0")))
                    elif mname in {"ModuleLiftingSurface", "ModuleControlSurface"}:
                        fin_lift = max(fin_lift, float(value(sub, "deflectionLiftCoeff", "0")))
                        if mname == "ModuleControlSurface":
                            fin_ctrl = max(fin_ctrl, float(value(sub, "ctrlSurfaceArea", "0")))

                raw_by_name[name] = {
                    "pack": pack,
                    "ksp_name": name,
                    "node": ch,
                    "mass_dry": mass,
                    "cost": cost,
                    "bulkhead": bulk,
                    "can_stack": can_stack,
                    "top_y": top_y,
                    "bot_y": bot_y,
                    "node_sizes": node_sizes,
                    "col_x": col_x,
                    "radial_mount": radial_mount,
                    "body_lift_mult": body_lift_mult,
                    "resources": resources,
                    "total_res_mass": sum(amt * densities.get(r, 0.0) for r, amt in resources.items()),
                    "lfo_mass": (
                        resources.get("LiquidFuel", 0.0) * densities.get("LiquidFuel", 0.005)
                        + resources.get("Oxidizer", 0.0) * densities.get("Oxidizer", 0.005)
                    ),
                    "engines": engines,
                    "gimbal": gimbal,
                    "wheel_torque": wheel_torque,
                    "fin_lift": fin_lift,
                    "fin_ctrl": fin_ctrl,
                }
    return raw_by_name


def build_catalog(ksp_dir: Path) -> list[dict[str, Any]]:
    """Build and validate the curated rocket & satellite catalog from local KSP install."""
    gamedata_dir = ksp_dir / "GameData"
    if not gamedata_dir.is_dir():
        raise FileNotFoundError(f"KSP GameData directory not found: {gamedata_dir}")

    densities = load_resource_densities(gamedata_dir)
    raw_by_name = _extract_raw_parts(gamedata_dir, densities)
    pdb = load_part_database(ksp_dir)

    missing = [ksp_name for ksp_name in CURATED_ROCKET_SAT_PARTS if ksp_name not in raw_by_name]
    if missing:
        raise KeyError(f"Curated KSP parts missing from GameData: {missing}")

    reference_cubes = load_reference_cubes()
    seen_tokens: set[str] = set()
    catalog: list[dict[str, Any]] = []

    for ksp_name, spec in CURATED_ROCKET_SAT_PARTS.items():
        if "_x" in spec.token.lower():
            raise ValueError(f"Token {spec.token!r} violates '_x' multiplicity exclusion invariant")
        if spec.token in seen_tokens:
            raise ValueError(f"Duplicate curated token: {spec.token!r}")
        seen_tokens.add(spec.token)

        raw = raw_by_name[ksp_name]
        m_dry = round(raw["mass_dry"], 6)
        m_wet = m_dry
        thrust_asl = 0.0
        thrust_vac = 0.0
        isp_asl = 0.0
        isp_vac = 0.0
        isp_zero_atm = 0.0
        isp_curve = None
        gimbal_deg = 0.0
        throttleable = False

        if spec.category == "fuel_tank":
            if spec.propellant == "LFO":
                m_wet = round(m_dry + raw["lfo_mass"], 6)
            else:
                prop_amt = raw["resources"].get(spec.propellant, 0.0)
                m_wet = round(m_dry + prop_amt * densities.get(spec.propellant, 0.0), 6)
        elif spec.category == "liquid_engine":
            if not raw["engines"]:
                raise ValueError(f"Expected ModuleEngines on liquid_engine {ksp_name}")
            eng = raw["engines"][0]
            thrust_vac = round(eng["max_thrust"], 4)
            isp_asl = round(eng["isp_asl"], 2)
            isp_vac = round(eng["isp_vac"], 2)
            isp_zero_atm = round(eng["isp_zero_atm"], 4)
            isp_curve = eng["isp_curve"]
            thrust_asl = round(thrust_vac * isp_asl / isp_vac, 2) if isp_vac > 0 else 0.0
            gimbal_deg = round(raw["gimbal"], 2)
            throttleable = not eng["throttle_locked"]
            # Twin-Boar (Size2LFB_v2) carries integrated LFO fuel mass
            if raw["lfo_mass"] > 0.0:
                m_wet = round(m_dry + raw["lfo_mass"], 6)
        elif spec.category == "srb":
            if not raw["engines"]:
                raise ValueError(f"Expected ModuleEngines on srb {ksp_name}")
            eng = raw["engines"][0]
            thrust_vac = round(eng["max_thrust"], 4)
            isp_asl = round(eng["isp_asl"], 2)
            isp_vac = round(eng["isp_vac"], 2)
            isp_zero_atm = round(eng["isp_zero_atm"], 4)
            isp_curve = eng["isp_curve"]
            thrust_asl = round(thrust_vac * isp_asl / isp_vac, 2) if isp_vac > 0 else 0.0
            gimbal_deg = round(raw["gimbal"], 2)
            throttleable = False
            sf_mass = raw["resources"].get("SolidFuel", 0.0) * densities.get("SolidFuel", 0.0075)
            m_wet = round(m_dry + sf_mass, 6)
        elif spec.category in {"command_pod", "recovery"}:
            # Count total loaded mass (incl. ablator/cabin reserves) with m_wet == m_dry
            total_m = round(m_dry + raw["total_res_mass"], 6)
            m_dry = total_m
            m_wet = total_m
        else:
            # Probes, antennas, electrical, science, structural, decouplers, docking, fairings, etc.
            m_wet = m_dry

        # Attach mode (used by stage_layout and craft_export)
        if not raw["can_stack"] or spec.token in RADIAL_FIRST_TOKENS:
            attach_mode = "radial"
        elif raw["top_y"] is None and raw["bot_y"] is not None:
            attach_mode = "top_only"
        elif raw["top_y"] is not None and raw["bot_y"] is None:
            attach_mode = "bottom_only"
        else:
            attach_mode = "stack"

        # Stack length & PartDatabase.cfg drag cubes
        variants, is_proc = pdb.get(ksp_name, ({}, False))
        launch_nums = _select_launch_cube_variant(variants)
        if attach_mode == "radial":
            length_m: float | None = None
        elif raw["top_y"] is not None and raw["bot_y"] is not None:
            length_m = round(abs(raw["top_y"] - raw["bot_y"]), 4)
        elif launch_nums is not None:
            length_m = round(launch_nums[22], 4)
        else:
            length_m = None

        drag_cube_shrouded: dict[str, Any] | None = None
        if launch_nums is not None and not is_proc:
            drag_cube = _cube_from_24(launch_nums)
            if spec.category == "liquid_engine" and "Fairing" in variants:
                drag_cube_shrouded = _cube_from_24(variants["Fairing"])
        elif is_proc:
            drag_cube, drag_cube_shrouded = _procedural_cubes(raw, length_m, spec.category)
        else:
            raise ValueError(f"No drag cube in PartDatabase.cfg for {spec.token} ({ksp_name})")

        fin_lift = round(raw["fin_lift"], 4) if spec.category == "aero_fin" else 0.0
        fin_ctrl = round(raw["fin_ctrl"], 4) if spec.category == "aero_fin" else 0.0
        fin_col = round(raw["col_x"], 4) if spec.category == "aero_fin" else 0.0

        entry: dict[str, Any] = {
            "token": spec.token,
            "display_name": spec.display_name,
            "category": spec.category,
            "m_wet": m_wet,
            "m_dry": m_dry,
            "thrust_asl": thrust_asl,
            "thrust_vac": thrust_vac,
            "isp_asl": isp_asl,
            "isp_vac": isp_vac,
            "isp_zero_atm": isp_zero_atm,
            "cost": int(raw["cost"]),
            "drag_area": _infer_drag_area(raw["bulkhead"], spec.category),
            "gimbal_deg": gimbal_deg,
            "throttleable": throttleable,
            "role": spec.role,
            "ksp_name": ksp_name,
            "bulkhead": raw["bulkhead"],
            "propellant": spec.propellant,
            "pack": raw["pack"],
            "attach_mode": attach_mode,
            "node_sizes": raw["node_sizes"],
            "length_m": length_m,
            "wheel_torque_knm": round(raw["wheel_torque"], 4),
            "fin_lift_coeff": fin_lift,
            "fin_ctrl_frac": fin_ctrl,
            "fin_col_out_m": fin_col,
            "body_lift_mult": raw["body_lift_mult"],
            "is_radial_decoupler": spec.category == "decoupler" and attach_mode == "radial",
            "is_rcs": spec.category == "control" and raw["wheel_torque"] == 0.0,
            "radial_mount": raw["radial_mount"] if attach_mode == "radial" else "",
            "drag_cube": drag_cube,
        }
        if drag_cube_shrouded is not None:
            entry["drag_cube_shrouded"] = drag_cube_shrouded
        if is_proc:
            entry["drag_cube_procedural"] = True
        if isp_curve is not None:
            entry["isp_curve"] = isp_curve

        if spec.token in MVP_CALIBRATED_OVERRIDES:
            entry.update(MVP_CALIBRATED_OVERRIDES[spec.token])
        if spec.token in reference_cubes:
            entry.update(reference_cubes[spec.token])

        if not (entry["m_wet"] >= entry["m_dry"] > 0.0):
            raise ValueError(f"Invalid mass for {spec.token}: m_wet={entry['m_wet']}, m_dry={entry['m_dry']}")
        if entry["cost"] <= 0:
            raise ValueError(f"Invalid cost for {spec.token}: cost={entry['cost']}")

        catalog.append(entry)

    return catalog


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract curated KSP 1.12.5 rocket & satellite parts to JSON.")
    parser.add_argument("--ksp", type=Path, default=None, help="Path to KSP install root (contains GameData and PartDatabase.cfg).")
    parser.add_argument("--gamedata", type=Path, default=None, help="Path to KSP GameData directory (infers --ksp from parent).")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_JSON, help="Output catalog JSON path.")
    args = parser.parse_args()

    if args.ksp is not None:
        ksp_dir = args.ksp
    elif args.gamedata is not None:
        ksp_dir = args.gamedata.parent
    else:
        ksp_dir = find_ksp_install()

    catalog = build_catalog(ksp_dir)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(catalog, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    counts: dict[str, int] = {}
    for item in catalog:
        counts[item["category"]] = counts.get(item["category"], 0) + 1
    print(f"Wrote {len(catalog)} curated rocket & satellite parts to {args.output}")
    for cat, cnt in sorted(counts.items()):
        print(f"  {cat}: {cnt}")


if __name__ == "__main__":
    main()
