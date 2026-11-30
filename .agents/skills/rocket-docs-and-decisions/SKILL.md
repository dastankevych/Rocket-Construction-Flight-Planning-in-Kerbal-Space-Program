---
name: rocket-docs-and-decisions
description: >-
  Enforces recording architectural decisions, tradeoffs, rejected alternatives,
  and cross-doc consistency across docs/00..10, reports, AGENTS.md, and README.md.
  Use before committing or finishing any feature, bugfix, refactor, contract change,
  simulator/catalog update, rebase, PR sync, or training milestone.
---

# Documentation Sync & Architectural Decision Capture

Prevents undocumented design choices ("code changed, *why* forgotten") and stale statements drifting across `docs/00..10`, `docs/reports/`, `README.md`, and `AGENTS.md`.

## 1. Trigger & Impact Matrix (Run Before Final Commit)

Run `git diff --name-only HEAD` (and check staged/untracked files), then verify every matching doc group:

* **`src/simulator/*`, `src/demo/*`, `scripts/extract_ksp_parts.py`, `scripts/ksp_calibration/*`:**
  * [08_PARTS_AND_CONSTANTS_REFERENCE.md](../../../docs/08_PARTS_AND_CONSTANTS_REFERENCE.md) — constants, error codes, physics curves, drag cubes, `stage_layout` / `payload_build` rules (must satisfy `test_sim_params_match_reference_doc`).
  * [09_SIMULATOR_DESIGN_DECISIONS.md](../../../docs/09_SIMULATOR_DESIGN_DECISIONS.md) — **WHY** each design choice/compromise exists, KSP measurement findings, rejected rules, open questions.
  * [10_SIMULATOR_GUIDE.md](../../../docs/10_SIMULATOR_GUIDE.md) & [SIMULATOR_238_PROGRESS.md](../../../docs/reports/SIMULATOR_238_PROGRESS.md) — module map, contracts, flight parity status.
* **`src/model/*`:**
  * [00_ARCHITECTURE_AND_OVERVIEW.md](../../../docs/00_ARCHITECTURE_AND_OVERVIEW.md) & active stage spec/report (`01`..`07`, `docs/reports/`) — param counts, RoPE/context limits, `752..767` passport or Floors 5–6 invariants.
* **`src/data/*`, `configs/*`, `src/eval/*`, `src/train/*`, `scripts/colab_*`, `notebooks/*`:**
  * Active stage spec (`01`..`07`) and corresponding `docs/reports/STAGE_*_REPORT.md` — dataset ratios, `[CALC]` / formatting contracts, eval methodology, GPU hyperparameters, failure fixes, and next-stage handoff caveats.
* **New modules, entrypoints, checkpoints, or resolved repo bugs (post-rebase/PR):**
  * [README.md](../../../README.md) (repo tree, quick nav, stage status & checkpoint location) and [AGENTS.md](../../../AGENTS.md) (reading order, invariants, Definition of Done).

## 2. Decision Capture Standard (Always Document *Why*, Not Just *What*)

Whenever a non-obvious decision, workaround, rejected approach, bug fix, or tradeoff is made, document all five elements in the relevant decision doc (`docs/09`) or stage report (`docs/reports/`):

1. **Context / Symptom:** What broke or triggered the choice (exact numbers, failure mode, or measurement).
2. **Decision:** What was implemented (exact file paths, symbols, parameters).
3. **Why & Rejected Alternatives:** Why this option beat alternatives (and what dead ends failed so future agents don't retry them).
4. **Limitations / Open Questions:** What edge cases or approximations remain (e.g., `RMSNorm` jitter, missing `moment balance`, `USE_GDRIVE=0`).
5. **Verification:** Exact command and observed outcome *after the final edit*.

Never leave post-hoc bugs undocumented in chat only—if you hit a subtle bug (e.g., `max_new_tokens=96` truncating, Jupyter 300 MiB upload `500`, `AdamW` weight decay), record it in the report or skill!

## 3. Cross-Doc Drift Scan & Integrity Check

1. **Scan for stale references:** For any changed constant, tag, token limit, timing estimate, error code, part rule, or previously broken test (`KeyError`, `ERR_G_LIMIT`, `dt`, `seq_len`, etc.), run:
   ```bash
   rg -n "<changed_term_or_old_value>" docs/ README.md AGENTS.md
   ```
   Check upstream/downstream stage docs (`docs/00..10`) and reports (`docs/reports/`)—older draft examples often go stale first.
2. **Verify Markdown links, skill YAML, and doc-coupled tests:**
   ```bash
   .venv/bin/pytest -q && .venv/bin/ruff check src/ tests/ scripts/
   ```
   Confirm `test_sim_params_match_reference_doc` passes without exclusions, relative links resolve on disk, and only intended files are staged (never `artifacts/` or root `skills/`).
