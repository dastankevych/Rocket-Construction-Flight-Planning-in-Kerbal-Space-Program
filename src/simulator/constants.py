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

# Simulator and reasoning failure codes. Append-only: the list feeds the tokenizer's atomic tokens.
ERROR_CODES: tuple[str, ...] = (
    "ERR_LOW_TWR",
    "ERR_G_LIMIT",  # retired (KSP has no G-limit): kept only so token ids stay stable
    "ERR_AERO_FLIP",
    "ERR_ROLL_SPIN",
    "ERR_NO_CONTROL",
    "ERR_INC_MISMATCH",
    "ERR_DV_SHORT",
    "ERR_BUDGET",
)

# Extra outcome codes emitted by kerbin_sim.py that are NOT yet atomic tokenizer tokens.
# They are kept out of ERROR_CODES on purpose: ERROR_CODES feeds the trained 8K tokenizer and
# `verify_tokenizer` would reject any tokenizer trained before they existed. Append them to
# ERROR_CODES (at the end, never reordering) the next time the tokenizer is retrained.
SIM_EXTRA_ERROR_CODES: tuple[str, ...] = (
    "ERR_CRASH",           # Impacted terrain / suborbital with propellant left unused
    "ERR_ALT_MISMATCH",    # Stable orbit reached, but Ap/Pe outside the milestone tolerance
    "ERR_MASS_LIMIT",      # Launch mass above constraints.max_start_mass_t
    "ERR_INVALID_DESIGN",  # Unknown/forbidden part, missing payload, malformed rocket or plan
)
SIM_ERROR_CODES: tuple[str, ...] = (*ERROR_CODES, *SIM_EXTRA_ERROR_CODES)
RETIRED_ERROR_CODES: tuple[str, ...] = ("ERR_G_LIMIT",)  # never emitted; reserved tokens only

# Kerbin atmosphere as modelled by KSP 1.x: US Standard Atmosphere 1976 against geometric height,
# all heights multiplied by 0.8 (docs/08 section 4.1). The exponential RHO_0 / SCALE_HEIGHT_M pair
# above is the hand-calculation approximation; kerbin_sim uses this model.
KERBIN_ATMOSPHERE: dict[str, float] = {
    "HEIGHT_SCALE": 0.8,                 # Kerbin altitude = 0.8 * Earth geometric altitude
    "SEA_LEVEL_PRESSURE_PA": 101_325.0,  # 1 atm
    "MOLAR_MASS_KG_MOL": 0.0289644,      # USSA 1976 air
    "GAS_CONSTANT_J_MOL_K": 8.31432,     # USSA 1976 universal gas constant
    "ADIABATIC_INDEX": 1.4,              # Diatomic air (speed of sound)
    "USSA_G0": 9.80665,                  # USSA 1976 reference gravity (pressure equations only)
    "USSA_EARTH_RADIUS_M": 6_356_766.0,  # USSA 1976 geopotential reference radius
    "USSA_TOP_GEOPOTENTIAL_M": 84_852.0, # Top of the tabulated USSA 1976 layers
}

# USSA 1976 layers: (base geopotential height m, base temperature K, lapse rate K/m).
USSA1976_LAYERS: tuple[tuple[float, float, float], ...] = (
    (0.0, 288.15, -0.0065),
    (11_000.0, 216.65, 0.0),
    (20_000.0, 216.65, 0.001),
    (32_000.0, 228.65, 0.0028),
    (47_000.0, 270.65, 0.0),
    (51_000.0, 270.65, -0.0028),
    (71_000.0, 214.65, -0.002),
)

# KSP 1.12.5 (build 03190) stock drag model, from the game's Physics.cfg: global multipliers and
# FloatCurves as (time, value, in_tangent, out_tangent) keys. docs/08 section 4.6 mirrors them.
KSP_DRAG_GLOBALS: dict[str, float] = {
    "DRAG_MULTIPLIER": 8.0,              # dragMultiplier
    "DRAG_CUBE_MULTIPLIER": 0.1,         # dragCubeMultiplier
}
KSP_DRAG_CURVES: dict[str, tuple[tuple[float, float, float, float], ...]] = {
    # Face looking upstream (x = Mach).
    "DRAG_TIP": (
        (0.0, 1.0, 0.0, 0.0),
        (0.85, 1.19, 0.6960422, 0.6960422),
        (1.1, 2.83, 0.730473, 0.730473),
        (5.0, 4.0, 0.0, 0.0),
    ),
    # Face parallel to the flow: skin friction (x = Mach).
    "DRAG_SURFACE": (
        (0.0, 0.02, 0.0, 0.0),
        (0.85, 0.02, 0.0, 0.0),
        (0.9, 0.0152439, -0.07942077, -0.07942077),
        (1.1, 0.0025, -0.005279571, -0.001936768),
        (2.0, 0.002083333, -2.314833e-05, -2.314833e-05),
        (5.0, 0.003333333, -0.000180556, -0.000180556),
        (25.0, 0.001428571, -7.14286e-05, 0.0),
    ),
    # Face looking downstream: base drag collapses once supersonic (x = Mach).
    "DRAG_TAIL": (
        (0.0, 1.0, 0.0, 0.0),
        (0.85, 1.0, 0.0, 0.0),
        (1.1, 0.25, -0.02215106, -0.02487721),
        (1.4, 0.22, -0.03391732, -0.03391732),
        (5.0, 0.15, -0.001198566, -0.001198566),
        (25.0, 0.14, 0.0, 0.0),
    ),
    # Overall Mach multiplier with the transonic peak (x = Mach).
    "DRAG_MULTIPLIER": (
        (0.0, 0.5, 0.0, 0.0),
        (0.85, 0.5, 0.0, 0.0),
        (1.1, 1.3, 0.0, -0.008100224),
        (2.0, 0.7, -0.1104858, -0.1104858),
        (5.0, 0.6, 0.0, 0.0),
        (10.0, 0.85, 0.02198264, 0.02198264),
        (14.0, 0.9, 0.007694946, 0.007694946),
        (25.0, 0.95, 0.0, 0.0),
    ),
    # Drag-cube face coefficient -> Cd (x = cube drag, 0..1).
    "DRAG_CD": (
        (0.05, 0.0025, 0.15, 0.15),
        (0.4, 0.15, 0.3963967, 0.3963967),
        (0.7, 0.35, 0.9066986, 0.9066986),
        (0.75, 0.45, 3.213604, 3.213604),
        (0.8, 0.66, 3.49833, 3.49833),
        (0.85, 0.8, 2.212924, 2.212924),
        (0.9, 0.89, 1.1, 1.1),
        (1.0, 1.0, 1.0, 1.0),
    ),
    # Each face's Cd is then raised to this power (x = Mach): pointed faces win big supersonic.
    "DRAG_CD_POWER": (
        (0.0, 1.0, 0.0, 0.00715953),
        (0.85, 1.25, 0.7780356, 0.7780356),
        (1.1, 2.5, 0.2492796, 0.2492796),
        (5.0, 3.0, 0.0, 0.0),
    ),
    # Pseudo-Reynolds correction (x = density * speed, kg/(m^2 s)).
    "DRAG_PSEUDOREYNOLDS": (
        (0.0, 4.0, 0.0, -2975.412),
        (0.0001, 3.0, -251.1479, -251.1479),
        (0.01, 2.0, -19.63584, -19.63584),
        (0.1, 1.2, -0.7846036, -0.7846036),
        (1.0, 1.0, 0.0, 0.0),
        (100.0, 1.0, 0.0, 0.0),
        (200.0, 0.82, 0.0, 0.0),
        (500.0, 0.86, 0.0001932119, 0.0001932119),
        (1000.0, 0.9, 1.54299e-05, 1.54299e-05),
        (10000.0, 0.95, 0.0, 0.0),
    ),
}

# KSP 1.12.5 Physics.cfg lift: global multipliers and the LIFTING_SURFACE curve sets "Default"
# (fins) and "BodyLift" (every other part). Lift curves take sin(AoA), Mach curves take Mach.
KSP_LIFT_GLOBALS: dict[str, float] = {
    "LIFT_MULTIPLIER": 0.036,  # liftMultiplier (lifting surfaces)
    "LIFT_DRAG_MULTIPLIER": 0.015,  # liftDragMultiplier (lifting-surface drag)
    "BODY_LIFT_MULTIPLIER": 18.0,  # bodyLiftMultiplier (non-lifting parts)
    "FIN_DEFLECTION_LIFT_COEFF": 0.12,  # Basic Fin ModuleLiftingSurface.deflectionLiftCoeff
}
KSP_LIFT_CURVES: dict[str, tuple[tuple[float, float, float, float], ...]] = {
    "Default.lift": (
        (0.0, 0.0, 0.0, 1.965926),
        (0.258819, 0.5114774, 1.990092, 1.905806),
        (0.5, 0.9026583, 0.7074468, -0.7074468),
        (0.7071068, 0.5926583, -2.087948, -1.990095),
        (1.0, 0.0, -2.014386, -2.014386),
    ),
    "Default.liftMach": (
        (0.0, 1.0, 0.0, 0.0),
        (0.3, 0.5, -1.671345, -0.8273422),
        (1.0, 0.125, -0.0005291355, -0.02625772),
        (5.0, 0.0625, 0.0, 0.0),
        (25.0, 0.05, 0.0, 0.0),
    ),
    "Default.drag": (
        (0.0, 0.01, 0.0, 0.0),
        (0.3420201, 0.06, 0.1750731, 0.1750731),
        (0.5, 0.24, 2.60928, 2.60928),
        (0.7071068, 1.7, 3.349777, 3.349777),
        (1.0, 2.4, 1.387938, 0.0),
    ),
    "Default.dragMach": (
        (0.0, 0.35, 0.0, -0.8463008),
        (0.15, 0.125, 0.0, 0.0),
        (0.9, 0.275, 0.541598, 0.541598),
        (1.1, 0.75, 0.0, 0.0),
        (1.4, 0.4, -0.3626955, -0.3626955),
        (1.6, 0.35, -0.1545923, -0.1545923),
        (2.0, 0.3, -0.09013031, -0.09013031),
        (5.0, 0.22, 0.0, 0.0),
        (25.0, 0.3, 0.0006807274, 0.0),
    ),
    "BodyLift.lift": (
        (0.0, 0.0, 0.0, 1.975376),
        (0.309017, 0.5877852, 1.565065, 1.565065),
        (0.5877852, 0.9510565, 0.735902, 0.735902),
        (0.7071068, 1.0, 0.0, 0.0),
        (0.8910065, 0.809017, -2.70827, -2.70827),
        (1.0, 0.0, -11.06124, 0.0),
    ),
    "BodyLift.liftMach": (
        (0.3, 0.167, 0.0, 0.0),
        (0.8, 0.167, 0.0, -0.3904104),
        (1.0, 0.125, -0.0005291355, -0.02625772),
        (5.0, 0.0625, 0.0, 0.0),
        (25.0, 0.05, 0.0, 0.0),
    ),
}
# Body lift beyond the curves above, measured in KSP 1.12 with kRPC's
# simulate_aerodynamic_force_at on six test rockets (krpc_calibrate.py lift): the normal force is
# BODY_LIFT_MULTIPLIER * q * liftMach(M) * area * lift(sin a) * sin a * shape(a), perpendicular to
# the airflow. `shape` (AoA deg -> factor) is the measured fall-off of that product.
BODY_LIFT_AOA_SHAPE: tuple[tuple[float, float], ...] = (
    (0.0, 1.0),
    (2.0, 0.9998),
    (4.0, 0.9931),
    (6.0, 0.9841),
    (8.0, 0.9738),
    (10.0, 0.9623),
    (15.0, 0.9292),
    (20.0, 0.8912),
    (30.0, 0.8137),
    (45.0, 0.6648),
    (60.0, 0.4703),
    (90.0, 0.0),
)

# Launch site: Kerbal Space Center launchpad (KSP stock values).
KSC_LAUNCH_SITE: dict[str, float] = {
    "LATITUDE_DEG": -0.0972,       # KSC launchpad latitude, deg
    "ALTITUDE_M": 70.0,            # Launchpad altitude above sea level, m
}

# kerbin_sim.py model & calibration parameters (mirrored in docs/08 section 4).
# Values marked "calib" are first-guess calibration knobs to be refined against kRPC/MechJeb logs.
SIM_PARAMS: dict[str, float] = {
    # --- Integration ---
    "DT_S": 0.2,                         # RK4 step where control matters (dense air, kick), s
    "THIN_AIR_DT_MULT": 2.5,             # Powered step multiplier when q < FINE_STEP_Q_PA
    "COAST_DT_MULT": 5.0,                # Unpowered step multiplier when q < FINE_STEP_Q_PA
    "FINE_STEP_Q_PA": 1_000.0,           # Above this dynamic pressure always use DT_S, Pa
    "MAX_FLIGHT_TIME_S": 3_600.0,        # Hard cap on simulated mission time, s
    "MAX_STAGES": 6,                     # Designs with more stages are rejected as invalid
    "MAX_TOKENS_PER_STAGE": 32,          # ... and so are stages listing more tokens
    "TELEMETRY_INTERVAL_S": 5.0,         # Dense telemetry sampling period in active phases, s
    # --- Aerodynamics ---
    "RING_MIN_AREA_M2": 0.1,             # Smaller diameter steps between stack parts are ignored
    "DEFAULT_STACK_AREA_M2": 1.2,        # Frontal area when no tank defines it (1.25m payload)
    "CN_ALPHA_PER_RAD": 2.0,             # Slender-body normal-force slope (per radian of AoA)
    "BODY_LIFT_AREA_PER_SIDE": 0.83,     # calib: KSP body-lift area per m^2 of stack side face
    "BODY_LIFT_AREA_PER_RADIAL_SIDE": 0.6,  # calib: same for radial parts (partly occluded)
    "GIMBAL_TRIM_FIN": 0.74,             # calib: gimbal side force per kN of fin normal force
    "GIMBAL_TRIM_BODY": -0.2,            # calib: ... per kN of body lift (acts ahead of the CoM)
    # --- Guidance (MechJeb/kRPC-like autopilot) ---
    "MAX_Q_ZONE_PA": 10_000.0,           # calib: q above which max_q_throttle_pct applies, Pa
    "SLEW_RATE_DPS": 5.0,                # calib: slew rate with gimbal/REACTION_WHEEL, deg/s
    "POD_SAS_SLEW_DPS": 2.0,             # calib: slow unpowered slew from the pod/probe-core wheel
    "PROGRADE_BLEND_START_M": 30_000.0,  # Below: track surface prograde
    "PROGRADE_BLEND_END_M": 50_000.0,    # Above: track orbital prograde (linear blend in between)
    "AP_FINE_BAND_M": 3_000.0,           # Throttle taper over the last metres before target Ap
    "AP_RESUME_MARGIN_M": 500.0,         # Re-light in air if drag drops Ap this far below target
    "BURN_TAPER_S": 2.0,                 # Circularization throttles down for the last ~2 s of dV
    "BURN_ALIGN_DEG": 5.0,               # No ignition until the nose is this close to the node
    "BURN_VECTOR_MAX_SWING_DEG": 45.0,   # End the burn if the remaining-dV vector swings this far
    "TRIM_MIN_SPLIT_M": 1_000.0,         # Ap-Pe split after the node burn that triggers a trim burn
    "TRIM_MAX_DV_MS": 100.0,             # Trim is a touch-up only: skipped if it would cost more
    "MIN_FINE_THROTTLE": 0.05,           # Lowest throttle used by the fine-targeting taper
    # --- 3D stability & control ---
    "AERO_LEVER_RATIO": 3.0,             # calib: CoP lever / gimbal lever for a finless stack
    "STABLE_FLIP_AOA_DEG": 30.0,         # finned stack tumbles past the fin lift peak (sin a 0.5)
    "FLIP_MIN_Q_PA": 2_000.0,            # calib: below this q (~30 km+) stacks drift, never tumble
    "REACTION_WHEEL_TORQUE_KNM": 5.0,    # Small Inline Reaction Wheel torque (KSP stock), kN*m
    "COMMAND_POD_TORQUE_KNM": 5.0,       # Mk1 pod built-in wheel (KSP stock); holds, never steers
    "CONTROL_LEVER_M": 4.0,              # calib: lever converting wheel torque into side force, m
    "NO_CONTROL_MAX_ERR_DEG": 10.0,      # Attitude error in air w/o authority -> ERR_NO_CONTROL
    "ROLL_DISTURB_DPS2_PER_KPA_FIN": 0.75,  # calib: roll accel per kPa of q per asymmetric fin
    "ROLL_SPIN_LIMIT_DPS": 40.0,         # Roll rate that counts as an uncontrollable spin
    # --- Milestone tolerances (defaults; a milestone may override them) ---
    "ALT_TOL_MIN_M": 2_000.0,            # Ap/Pe tolerance: max(ALT_TOL_MIN_M, ALT_TOL_FRAC * alt)
    "ALT_TOL_FRAC": 0.03,
    "INC_TOL_DEG": 1.0,                  # Orbit inclination tolerance, deg
}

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
