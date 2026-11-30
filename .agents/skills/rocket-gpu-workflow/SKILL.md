---
name: rocket-gpu-workflow
description: >-
  Standardizes pre-flight local smoke tests, GPU/Colab execution, chunked
  uploads, checkpoint verification, rebase/commit hygiene, and stage report
  updates. Use when running Colab/GPU training, adding a new src/train/ stage,
  rebasing branches, or closing out a training milestone.
---

# Rocket GPU Training, Colab & Repo Workflow

Prevents wasted GPU compute units, failed big-file Colab uploads, stale docs after rebases, and accidental artifact commits.

## Pre-Flight Gate (Mandatory Before Any GPU / Colab Run)

1. **Standalone Stage Trainer:** Create a new script per stage (e.g., `src/train/midtrain.py`, `src/train/long_context.py`) — do **not** break or overwrite earlier stage trainers (`src/train/pretrain.py`).
2. **Run Local Smoke Pipeline First (CPU/MPS):**
   * Build `--mode smoke` dataset -> run 2–3 training steps locally (verify `verify_passport_integrity()`, `verify_physics_floors()`, zero grad leakage in `752..767`, loss finite) -> run the stage evaluator on the smoke checkpoint (verifying `max_new_tokens` isn't truncating!).
   * Build `--mode full` dataset locally and inspect `dataset_stats.json` (token counts, replay %, coverage, 0 holdout overlap) BEFORE uploading.
   * Run `.venv/bin/ruff check` on all touched files + full `.venv/bin/pytest -q`.

## GPU & Colab Execution Rules

1. **Auto-Select Precision by Compute Capability:**
   * `SM < 8.0` (e.g., `Tesla T4` `sm_75`): native **`fp16` + `GradScaler`** (never hardcode `bf16` on Turing!).
   * `SM >= 8.0` (`L4`, `A100`, `H100`): **`bf16`**, enable TF32 on CUDA.
2. **Colab Chunked Upload (`<= 40 MiB` Rule):**
   * Jupyter `/api/contents/` fails with HTTP `500 Server Error` on single uploads around `~300 MiB` (like `stage1_model.pt` + `.bin` shards).
   * Always split bundles into `<= 40 MiB` chunks with per-chunk retries, reassemble on Colab, and verify `BUNDLE_SHA256` (pattern in [`scripts/colab_run_stage2.py`](../../../scripts/colab_run_stage2.py) and [`notebooks/stage2_midtrain_colab.ipynb`](../../../notebooks/stage2_midtrain_colab.ipynb)).
3. **Artifact Checksums & Local Verification:**
   * Generate a `*_checksums.json` manifest (sizes + SHA-256), verify downloads locally, and re-run passport/physics integrity + stage eval locally on the downloaded final `.pt`.
   * Stop the Colab runtime cleanly once verified.

## Git, Rebase & Stage Close-Out Hygiene

1. **Never Stage Forbidden Directories:**
   * **Never** `git add` `artifacts/` or root untracked `skills/` (`.agents/skills/` IS tracked in VCS; root `skills/` is local/untracked). Always stage explicit file paths, never `git add -A` blindly.
2. **Post-Rebase Verification:**
   * When rebasing onto updated `main`, check `ksp_parts_catalog.json` core/passport diffs (`0` expected), re-run the **full** `.venv/bin/pytest -q` (simulator/export fixes may unlock previously excluded tests like `test_craft_export.py`), and update any stale "known failure" notes in stage reports.
3. **Sequential Commits & Onboarding Docs:**
   * Commit logically (`fix(model):`, `feat(data):`, `feat(train):`, `feat(eval):`, `test(...):`, `feat(colab):`, `docs(reports):`).
   * Close every stage and major PR by running [`rocket-docs-and-decisions`](../rocket-docs-and-decisions/SKILL.md): create/update `docs/reports/STAGE_<N>_<NAME>_REPORT.md` (Agent Quick-Start, metrics, *why*/rejected ideas, ablation proof, checksums, artifact location, next-stage handoff), run cross-doc `rg` drift scan across `docs/00..10`, and update links in [`AGENTS.md`](../../../AGENTS.md) and [`README.md`](../../../README.md).
