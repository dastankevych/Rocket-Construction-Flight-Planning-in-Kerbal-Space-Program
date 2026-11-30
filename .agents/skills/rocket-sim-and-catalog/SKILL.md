---
name: rocket-sim-and-catalog
description: >-
  Protects the single-source KSP 1.12.5 parts catalog (238 parts), 3D kerbin_sim
  physics, shared stage_layout/payload_build contract, and docs/08 markdown parity.
  Use when touching src/simulator/, src/demo/, scripts/extract_ksp_parts.py,
  scripts/ksp_calibration/, or editing docs/08, docs/09, docs/10.
---

# Rocket Simulator, Catalog & `.craft` Export Contract

Keeps `kerbin_sim`, `craft_export`, `ksp_parts_catalog.json`, `docs/08`, and `model/` strictly aligned to KSP 1.12.5.

## Single Source of Truth & Shared Contracts

1. **Catalog & `docs/08` Parity Is Machine-Tested:**
   * `tests/test_kerbin_sim.py::test_sim_params_match_reference_doc` literally parses Markdown tables (`### 4.3.`, USSA layers, `DRAG_*` FloatCurves, `KSP_DRAG_CUBES`) in [`docs/08_PARTS_AND_CONSTANTS_REFERENCE.md`](../../../docs/08_PARTS_AND_CONSTANTS_REFERENCE.md).
   * **Rule:** Whenever changing `SIM_PARAMS`, `KSC_LAUNCH_SITE`, `SIM_EXTRA_ERROR_CODES`, USSA layers, `KSP_DRAG_CURVES`, or MVP drag cubes in code, update `docs/08` §4 identically — and run `pytest tests/test_kerbin_sim.py` immediately.
2. **Do Not Silently Shift Passport Columns in `ksp_parts_catalog.json`:**
   * Adding geometry/export fields (`drag_cube`, `length_m`, `radial_mount`) is safe for existing checkpoints; changing `m_wet`, `m_dry`, `thrust_asl`, `thrust_vac`, `isp_vac`, `cost`, `category`, or `fuel_type` alters slots `752..758` in `stage1_model.pt` / `stage2_model.pt`.
   * **Check command:** Compare `ksp_parts_catalog.json` before/after updates and confirm `0` diffs on those 8 core fields unless intentionally re-injecting passports and retraining.
3. **`stage_layout()` & `payload_build()` Must Remain Shared:**
   * [`src/simulator/vehicle.py`](../../../src/simulator/vehicle.py) and [`src/demo/craft_export.py`](../../../src/demo/craft_export.py) both call `stage_layout()` and `payload_build()` in [`src/simulator/parts.py`](../../../src/simulator/parts.py).
   * `payload_build()` packs `mk1pod_v2` (`>= 0.8 t`) or `probeStackSmall` + `BAT_Z1K`/`BAT_Z200` (so probes survive to circularize!) + fuel-locked ballast tanks.
   * **Rule:** Never duplicate layout/payload logic inside `craft_export.py` or `vehicle.py`; test any change with `pytest tests/test_craft_export.py`.

## KSP Extraction & Calibration Safety Rules

1. **Right Script for the Job:**
   * `python scripts/ksp_calibration/extract_ksp_parts.py` — **read-only check** comparing catalog/physics against installed KSP (`OK` across all checks).
   * `python scripts/extract_ksp_parts.py` — **rewrites** `src/simulator/ksp_parts_catalog.json`. Note that KSP renders `PartDatabase.cfg` differently on macOS GPU vs Windows build `03190` (`load_reference_cubes` pins the 26 calibrated reference cubes to `docs/08 §4.7`).
2. **Never Touch Career Saves (`Chill_zone`):**
   * Export test crafts ONLY to sandbox saves (`--save default` or `песочница`). Never write to or launch in `Chill_zone`.
   * Avoid using previously exported `KSPSIM_*` / `KSPZOO_*` ships as templates (`demo/ksp_files.py`).
3. **`simulator.batch` & GRPO Integration:**
   * `REWARD_PARAMS` has NO G-limit penalty and enforces `VALID_FLOOR = -2.9 > INVALID (-3.0)`.
   * `make_grpo_reward()` uses `spawn` worker pools initialized once per run: wrap training entrypoints in `if __name__ == "__main__":` and set `remove_unused_columns=False` in `GRPOConfig` (prefer storing `mission` as a JSON string column).
   * Always verify `max_g` / `sim_version` expectations after simulator edits.

## Verification Checklist

* `PYTHONPATH=src .venv/bin/pytest -q tests/test_kerbin_sim.py tests/test_craft_export.py tests/test_batch.py tests/test_replay.py`
* Review known KSP mismatches in [`docs/09_SIMULATOR_DESIGN_DECISIONS.md`](../../../docs/09_SIMULATOR_DESIGN_DECISIONS.md) §6.4 / §15 before modifying ascent stability or separation logic.
* Before committing simulator, catalog, or export changes, activate [`rocket-docs-and-decisions`](../rocket-docs-and-decisions/SKILL.md) so `docs/09` (*why*/tradeoffs/open questions), `docs/10`, `docs/reports/SIMULATOR_238_PROGRESS.md`, and affected stage docs stay in sync.
