"""Extract and curate KSP rocket & satellite parts from local GameData .cfg files."""

from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

DEFAULT_GAMEDATA_DIR = (
    Path.home() / "Library" / "Application Support" / "Steam" / "steamapps" / "common" / "Kerbal Space Program" / "GameData"
)
DEFAULT_OUTPUT_JSON = Path(__file__).resolve().parent.parent / "src" / "simulator" / "ksp_parts_catalog.json"

BULKHEAD_DRAG_AREA: dict[str, float] = {
    "size0": 0.31,
    "size1": 1.23,
    "size1p5": 2.76,
    "size2": 4.91,
    "size3": 11.04,
    "size4": 19.63,
    "srf": 0.15,
}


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

# Preserve exact numeric compatibility with docs/08 and existing Stage 1 unit tests for the 19 MVP parts.
MVP_OVERRIDES: dict[str, dict[str, Any]] = {
    "TANK_FLT100": {"m_wet": 0.5625, "m_dry": 0.0625, "cost": 150, "drag_area": 1.2},
    "TANK_FLT200": {"m_wet": 1.125, "m_dry": 0.125, "cost": 275, "drag_area": 1.2},
    "TANK_FLT400": {"m_wet": 2.250, "m_dry": 0.250, "cost": 500, "drag_area": 1.2},
    "TANK_FLT800": {"m_wet": 4.500, "m_dry": 0.500, "cost": 800, "drag_area": 1.2},
    "TANK_JUMBO64": {"m_wet": 36.00, "m_dry": 4.00, "cost": 5750, "drag_area": 4.9},
    "ENG_TERRIER": {"m_wet": 0.50, "m_dry": 0.50, "thrust_asl": 14.78, "thrust_vac": 60.0, "isp_asl": 85.0, "isp_vac": 345.0, "isp_zero_atm": 3.0, "gimbal_deg": 4.0, "cost": 390, "throttleable": True},
    "ENG_SWIVEL": {"m_wet": 1.50, "m_dry": 1.50, "thrust_asl": 167.97, "thrust_vac": 215.0, "isp_asl": 250.0, "isp_vac": 320.0, "isp_zero_atm": 6.0, "gimbal_deg": 3.0, "cost": 1200, "throttleable": True},
    "ENG_RELIANT": {"m_wet": 1.25, "m_dry": 1.25, "thrust_asl": 205.16, "thrust_vac": 240.0, "isp_asl": 265.0, "isp_vac": 310.0, "isp_zero_atm": 7.0, "gimbal_deg": 0.0, "cost": 1100, "throttleable": True},
    "ENG_SKIPPER": {"m_wet": 3.00, "m_dry": 3.00, "thrust_asl": 568.75, "thrust_vac": 650.0, "isp_asl": 280.0, "isp_vac": 320.0, "isp_zero_atm": 6.0, "gimbal_deg": 2.0, "cost": 5300, "throttleable": True},
    "ENG_MAINSAIL": {"m_wet": 6.00, "m_dry": 6.00, "thrust_asl": 1379.0, "thrust_vac": 1500.0, "isp_asl": 285.0, "isp_vac": 310.0, "isp_zero_atm": 9.0, "gimbal_deg": 2.0, "cost": 13000, "throttleable": True},
    "SRB_FLEA": {"m_wet": 1.50, "m_dry": 0.45, "thrust_asl": 162.9, "thrust_vac": 192.0, "isp_asl": 140.0, "isp_vac": 165.0, "isp_zero_atm": 6.0, "drag_area": 1.2, "cost": 200, "throttleable": False},
    "SRB_HAMMER": {"m_wet": 3.5625, "m_dry": 0.75, "thrust_asl": 197.9, "thrust_vac": 227.0, "isp_asl": 170.0, "isp_vac": 195.0, "isp_zero_atm": 7.0, "drag_area": 1.2, "cost": 400, "throttleable": False},
    "SRB_THUMPER": {"m_wet": 7.65, "m_dry": 1.50, "thrust_asl": 250.0, "thrust_vac": 300.0, "isp_asl": 175.0, "isp_vac": 210.0, "isp_zero_atm": 6.0, "drag_area": 1.2, "cost": 850, "throttleable": False},
    "DECOUPLER": {"m_wet": 0.04, "m_dry": 0.04, "cost": 200},
    "FINS_BASIC": {"m_wet": 0.01, "m_dry": 0.01, "cost": 25},
    "REACTION_WHEEL": {"m_wet": 0.05, "m_dry": 0.05, "cost": 600},
    "NOSECONE_AERO": {"m_wet": 0.03, "m_dry": 0.03, "cost": 240},
    "HEATSHIELD_1M": {"m_wet": 0.30, "m_dry": 0.30, "cost": 300},
    "PARACHUTE_MK16": {"m_wet": 0.10, "m_dry": 0.10, "cost": 422},
}


def parse_cfg_nodes(text: str) -> dict[str, Any]:
    """Parse KSP ConfigNode syntax while stripping `//` comments and nested blocks."""
    lines = [line.split("//", 1)[0] for line in text.splitlines()]
    clean = "\n".join(lines)
    root: dict[str, Any] = {"_type": "ROOT", "_children": [], "_kv": {}}
    stack: list[dict[str, Any]] = [root]
    pending: str | None = None

    for raw_line in clean.splitlines():
        for tok in re.split(r"(\{|\})", raw_line):
            t = tok.strip()
            if not t:
                continue
            if t == "{":
                node: dict[str, Any] = {"_type": pending or "ANON", "_children": [], "_kv": {}}
                stack[-1]["_children"].append(node)
                stack.append(node)
                pending = None
            elif t == "}":
                if len(stack) > 1:
                    stack.pop()
                pending = None
            elif "=" in t:
                k, v = t.split("=", 1)
                stack[-1]["_kv"].setdefault(k.strip(), []).append(v.strip())
                pending = None
            else:
                pending = t
    return root


def load_resource_densities(gamedata_dir: Path) -> dict[str, float]:
    """Read resource densities (tonnes/unit) from Squad/Resources/*.cfg."""
    densities: dict[str, float] = {}
    for rcfg in sorted((gamedata_dir / "Squad" / "Resources").glob("*.cfg")):
        rn = parse_cfg_nodes(rcfg.read_text(encoding="utf-8-sig", errors="ignore"))
        for ch in rn["_children"]:
            if ch["_type"] == "RESOURCE_DEFINITION":
                name = ch["_kv"].get("name", [""])[0]
                if name:
                    densities[name] = float(ch["_kv"].get("density", ["0"])[0])
    return densities


def _infer_drag_area(bulkhead: str, category: str) -> float:
    if category not in {"fuel_tank", "command_pod", "probe", "aero_nosecone", "fairing"}:
        return 0.0
    for prof in (p.strip() for p in bulkhead.split(",")):
        if prof in BULKHEAD_DRAG_AREA:
            return BULKHEAD_DRAG_AREA[prof]
    return 0.0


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
            rn = parse_cfg_nodes(cfg_path.read_text(encoding="utf-8-sig", errors="ignore"))
            for ch in rn["_children"]:
                if ch["_type"] != "PART":
                    continue
                kv = ch["_kv"]
                name = kv.get("name", [""])[0]
                cat = kv.get("category", ["none"])[0]
                tech = kv.get("TechRequired", [""])[0]
                if not name or cat.lower() == "none" or tech.lower() == "unresearchable":
                    continue

                mass = float(kv.get("mass", ["0"])[0])
                cost = round(float(kv.get("cost", ["0"])[0]))
                bulk = kv.get("bulkheadProfiles", [""])[0]

                resources: dict[str, float] = {}
                for sub in ch["_children"]:
                    if sub["_type"] == "RESOURCE":
                        rname = sub["_kv"].get("name", [""])[0]
                        amt = float(sub["_kv"].get("maxAmount", sub["_kv"].get("amount", ["0"]))[0])
                        resources[rname] = resources.get(rname, 0.0) + amt

                engines: list[dict[str, Any]] = []
                gimbal = 0.0
                for sub in ch["_children"]:
                    if sub["_type"] != "MODULE":
                        continue
                    mname = sub["_kv"].get("name", [""])[0]
                    if mname in {"ModuleEngines", "ModuleEnginesFX"}:
                        isp: dict[float, float] = {}
                        for s2 in sub["_children"]:
                            if s2["_type"] == "atmosphereCurve":
                                for keyline in s2["_kv"].get("key", []):
                                    toks = keyline.split()
                                    if len(toks) >= 2:
                                        isp[float(toks[0])] = float(toks[1])
                        engines.append(
                            {
                                "max_thrust": float(sub["_kv"].get("maxThrust", ["0"])[0]),
                                "isp_vac": isp.get(0.0, 0.0),
                                "isp_asl": isp.get(1.0, 0.0),
                                "throttle_locked": sub["_kv"].get("throttleLocked", ["False"])[0].lower() == "true",
                            }
                        )
                    elif mname == "ModuleGimbal":
                        gimbal = max(gimbal, float(sub["_kv"].get("gimbalRange", ["0"])[0]))

                raw_by_name[name] = {
                    "pack": pack,
                    "ksp_name": name,
                    "mass_dry": mass,
                    "cost": cost,
                    "bulkhead": bulk,
                    "resources": resources,
                    "total_res_mass": sum(amt * densities.get(r, 0.0) for r, amt in resources.items()),
                    "lfo_mass": (
                        resources.get("LiquidFuel", 0.0) * densities.get("LiquidFuel", 0.005)
                        + resources.get("Oxidizer", 0.0) * densities.get("Oxidizer", 0.005)
                    ),
                    "engines": engines,
                    "gimbal": gimbal,
                }
    return raw_by_name


def build_catalog(gamedata_dir: Path) -> list[dict[str, Any]]:
    """Build and validate the curated rocket & satellite catalog from local GameData."""
    if not gamedata_dir.is_dir():
        raise FileNotFoundError(f"KSP GameData directory not found: {gamedata_dir}")

    densities = load_resource_densities(gamedata_dir)
    raw_by_name = _extract_raw_parts(gamedata_dir, densities)

    missing = [ksp_name for ksp_name in CURATED_ROCKET_SAT_PARTS if ksp_name not in raw_by_name]
    if missing:
        raise KeyError(f"Curated KSP parts missing from GameData: {missing}")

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
            "cost": int(raw["cost"]),
            "drag_area": _infer_drag_area(raw["bulkhead"], spec.category),
            "gimbal_deg": gimbal_deg,
            "throttleable": throttleable,
            "role": spec.role,
            "ksp_name": ksp_name,
            "bulkhead": raw["bulkhead"],
            "propellant": spec.propellant,
            "pack": raw["pack"],
        }

        if spec.token in MVP_OVERRIDES:
            entry.update(MVP_OVERRIDES[spec.token])

        if not (entry["m_wet"] >= entry["m_dry"] > 0.0):
            raise ValueError(f"Invalid mass for {spec.token}: m_wet={entry['m_wet']}, m_dry={entry['m_dry']}")
        if entry["cost"] <= 0:
            raise ValueError(f"Invalid cost for {spec.token}: cost={entry['cost']}")

        catalog.append(entry)

    return catalog


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract curated KSP rocket & satellite parts to JSON.")
    parser.add_argument("--gamedata", type=Path, default=DEFAULT_GAMEDATA_DIR, help="Path to KSP GameData directory.")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_JSON, help="Output catalog JSON path.")
    args = parser.parse_args()

    catalog = build_catalog(args.gamedata)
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
