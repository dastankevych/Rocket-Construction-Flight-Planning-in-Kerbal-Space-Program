"""Physical constants, special tokens, symmetry modifiers, and passport layout for Kerbin & Model."""

from __future__ import annotations

KERBIN_CONSTANTS: dict[str, float] = {
    "R_KERBIN_M": 600_000.0,       # Kerbin radius, m
    "MU_M3_S2": 3.5316e12,         # Standard gravitational parameter GM, m^3/s^2
    "G0": 9.81,                    # Standard surface gravity, m/s^2
    "ATM_HEIGHT_M": 70_000.0,      # Top of Kerbin atmosphere, m
    "RHO_0": 1.225,                # Sea-level atmospheric density, kg/m^3
    "SCALE_HEIGHT_M": 5_600.0,     # Exponential atmosphere scale height, m
    "ROTATION_SPEED_MS": 174.94,   # Equatorial surface rotation speed (East launch bonus), m/s
    "ORBIT_VEL_80K_MS": 2278.9,    # Circular orbital velocity at 80 km altitude, m/s
    "MIN_SAFE_PE_M": 70_000.0,     # Minimum periapsis for stable orbit above atmosphere, m
}

# Symmetry / multiplicity tokens kept separate from base part names.
SYMMETRY_TOKENS: dict[str, int] = {
    "SYM_X1": 1,
    "SYM_X2": 2,
    "SYM_X3": 3,
    "SYM_X4": 4,
    "SYM_X6": 6,
    "SYM_X8": 8,
}

# Simulator and reasoning failure codes.
ERROR_CODES: tuple[str, ...] = (
    "ERR_LOW_TWR",
    "ERR_G_LIMIT",
    "ERR_AERO_FLIP",
    "ERR_ROLL_SPIN",
    "ERR_NO_CONTROL",
    "ERR_INC_MISMATCH",
    "ERR_DV_SHORT",
    "ERR_BUDGET",
)

# Atomic structural and reasoning special tokens for the 8K BPE tokenizer.
STRUCTURAL_SPECIAL_TOKENS: tuple[str, ...] = (
    "<pad>",
    "<s>",
    "</s>",
    "<unk>",
    "<mission>",
    "</mission>",
    "<think>",
    "</think>",
    "<rocket>",
    "</rocket>",
    "<flight_plan>",
    "</flight_plan>",
    "[STAGE_SEP]",
    "[CALC]",
    "[BACKTRACK]",
    "[REQ]",
    "[PLAN_REQ]",
    "[DRAFT_1]",
    "[DRAFT_2]",
    "[DRAFT_3]",
    "[SIM_CHECK]",
    "[SIM_CHECK_1]",
    "[SIM_CHECK_2]",
    "[TIME WARP]",
    "[BURN_START]",
    "[BURN_END]",
    "[MECO]",
)

# Model Residual Stream geometry and 16-slot technical passport (dims 752..767).
D_MODEL: int = 768
PASSPORT_START_DIM: int = 752
PASSPORT_END_DIM: int = 768  # Exclusive upper bound (16 slots: 752..767)

# Input part passport slots: dims 752..758 (7 values written into frozen embedding slice).
PART_PASSPORT_START_DIM: int = 752
PART_PASSPORT_END_DIM: int = 759
PART_PASSPORT_FIELDS: tuple[str, ...] = (
    "m_wet",
    "m_dry",
    "thrust_asl",
    "thrust_vac",
    "isp_asl",
    "isp_vac",
    "cost",
)

# Layer 5 (Attention stage accumulator) output slots: dims 759..764 (6 values).
STAGE_SUM_START_DIM: int = 759
STAGE_SUM_END_DIM: int = 765
STAGE_SUM_FIELDS: tuple[str, ...] = (
    "stage_m_wet",
    "stage_m_dry",
    "stage_thrust_asl",
    "stage_thrust_vac",
    "stage_isp_vac",
    "stage_cost",
)

# Layer 6 (FFN physics calculator) output slots: dims 765..767 (3 values).
CALC_OUT_START_DIM: int = 765
CALC_OUT_END_DIM: int = 768
CALC_OUT_FIELDS: tuple[str, ...] = (
    "TWR",
    "dV_vac",
    "G_max",
)

# Normalization divisors so passport values stay in a numerically clean [0..10] range.
PASSPORT_SCALES: dict[str, float] = {
    "m_wet": 10.0,
    "m_dry": 10.0,
    "thrust_asl": 1000.0,
    "thrust_vac": 1000.0,
    "isp_asl": 400.0,
    "isp_vac": 400.0,
    "cost": 10_000.0,
    "twr": 1.0,
    "dv_vac": 1000.0,
    "g_max": 1.0,
}
