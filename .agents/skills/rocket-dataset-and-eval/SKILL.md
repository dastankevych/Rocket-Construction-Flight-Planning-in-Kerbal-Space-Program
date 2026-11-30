---
name: rocket-dataset-and-eval
description: >-
  Enforces dataset generation, tokenization, packing, and evaluation safeguards
  for Stages 2-7. Use when writing or modifying builders in src/data/,
  evaluators in src/eval/, JSONL/bin pipelines, or Stage 3+ flight-log,
  SFT, DPO, and Reasoning datasets.
---

# Rocket Dataset Construction & Eval Discipline

Prevents subtle data corruption, silent eval bugs, token truncation, and Floor 5 boundary leaks discovered across Stages 1–2.

## Dataset Construction Rules

1. **JSONL Reading (`\u2028` / `\u2029` Trap):**
   * **Never** use `text.splitlines()` on JSONL files; scraped math/Wiki strings contain Unicode separators `\u2028`/`\u2029` that split single JSON objects across lines. Always iterate line-by-line on the file handle (`for line in f:`).
2. **Kerbin-Only Domain & Offline Fallbacks:**
   * Filter out Earth flight specs (`7800 m/s`, SpaceX/NASA) from domain text and replay sources; clean web boilerplate (`####`, `Share on other sites`) before Stage 1 Data Replay.
   * Any network fetcher (e.g., KSP Wiki MediaWiki API) must maintain a local JSONL cache and a `--no-*` offline flag.
3. **Floor 5 Document & Stage Isolation in `.bin` Shards:**
   * Wrap every document in `<s> ... </s>` before packing to `uint16` `.bin` shards.
   * Never omit `[STAGE_SEP]` between stages.
   * For Stage 3+ flight logs: [`format_flight_log()`](../../../src/simulator/kerbin_sim.py) outputs ONLY `T+...` rows and `STATUS: ...` (NO `[FLIGHT_LOG #...]` or `Mission: ... | Rocket: ...` header!). When prepending a rocket header that uses canonical part tokens (`PAYLOAD_*`, `TANK_*`, `ENG_*`, `SYM_X*`), separate stages with `[STAGE_SEP]` and terminate the header with a stage-boundary token before `T+000.0s` so Floor 5 does not bleed part passports into telemetry.
4. **Canonical Symbols & Simulator Terminology:**
   * In `format_flight_log()`, `FlightEvent.kind == "TIME_WARP"` renders as `[TIME WARP]` (with space).
   * Four codes in `SIM_EXTRA_ERROR_CODES` (`ERR_CRASH`, `ERR_ALT_MISMATCH`, `ERR_MASS_LIMIT`, `ERR_INVALID_DESIGN`) are NOT atomic tokens in `ksp_tokenizer_8k.json` — expect BPE subwords rather than single token IDs. `ERR_G_LIMIT` is retired and never emitted.
   * Generate only buildable assemblies passing `stage_layout()` / `payload_build()` (valid propellants `LFO`/`LiquidFuel`/`XenonGas`/`MonoPropellant`, valid attachment hosts, `SYM_X*` only on radial/SRB/`TANK_FLC1000`/`ENG_TWINBOAR`).
5. **Leak-Free Deduplicated Splits:**
   * Split train / val / holdout by **canonical build key** (0% overlap between train and holdout/eval).

## Evaluation Safeguards (Check Before Running GPU/Long Evals)

1. **Measure Completion Token Lengths First:**
   * Encode 5+ golden reference completions with `artifacts/tokenizers/ksp_tokenizer_8k.json` BEFORE fixing `max_new_tokens` or `seq_len`. In Stage 2, canonical 3-line `[CALC]` answers took `119–126` tokens, so `max_new_tokens=96` truncated 100% of generations before `dV_vac` / `G_max`. Set `max_new_tokens >= 160` for `[CALC]` and measure analogously for `<rocket>` / `<flight_plan>` / `<think>`.
2. **Stratify Eval Slices:**
   * Holdout JSONL files are often written by group (`mvp_single`, `extended_single`, `with_sym`, `multistage`). Taking `records[:200]` evaluates only the first group. Use round-robin stratified selection across categories (`_select_stratified_records()` in [`src/eval/midtrain_eval.py`](../../../src/eval/midtrain_eval.py)).
3. **Flexible Parsing & Causal Ablations:**
   * Match formatting variations (`cost = 1200` vs `cost=1200`) with regex/parser functions rather than literal substring checks.
   * Include Data Replay perplexity/loss (`pretrain_val.bin` / previous stage val) alongside target-task metrics to verify zero catastrophic forgetting.

## Verification Checklist

* Run `PYTHONPATH=src .venv/bin/python -m data.<module> --mode smoke` and inspect printed stats (token count, replay share, 238/238 part coverage, `0` holdout overlap, `<s>...</s>` boundary integrity).
* Run `PYTHONPATH=src .venv/bin/pytest -q tests/test_pretrain_prep.py tests/test_stage2_midtrain.py`.
* Before committing schema, sampling, formatting, or eval methodology changes, activate [`rocket-docs-and-decisions`](../rocket-docs-and-decisions/SKILL.md) to capture *why* and sync target stage spec/report and `docs/00..10` cross-references.
