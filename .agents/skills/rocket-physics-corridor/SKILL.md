---
name: rocket-physics-corridor
description: >-
  Guards the 752..767 Residual Stream passport corridor, frozen Floors 5 and 6,
  and 8K tokenizer invariants in RocketTransformer. Use when editing src/model/,
  writing a training script in src/train/, loading stage checkpoints, changing
  RoPE or context length (Stage 3+), or debugging [CALC] / numeric precision.
---

# Rocket Physics Corridor & Frozen Floors 5–6

Protects the deterministic physics coprocessor (`FrozenStageAccumulatorLayer` and `FrozenPhysicsCalculatorLayer`) embedded inside the 12-layer `RocketTransformer` (`77,087,107` params, `d_model=768`).

## Hard Invariants (Never Violate)

1. **Corridor Slot Map (`752..767`):**
   * `752..758`: 7 normalized input part/payload fields (`m_wet/10`, `m_dry/10`, `thrust_asl/1000`, `thrust_vac/1000`, `isp_asl/400`, `isp_vac/400`, `cost/10000`). Non-part tokens MUST be `0.0` across `752..767`.
   * `759..764`: Floor 5 (`FrozenStageAccumulatorLayer`) stage sums `[stage_m_wet, stage_m_dry, stage_thrust_asl, stage_thrust_vac, stage_isp_vac, stage_cost]`.
   * `765..767`: Floor 6 (`FrozenPhysicsCalculatorLayer`) exact formulas: `TWR_asl = thrust_asl / (m_wet * 9.81)`, `dV_vac / 1000`, `G_max = thrust_vac / (m_dry * 9.81)`.
   * Layers 1–4 and 7–12 mask out writes to `752..767`; Floors 5 and 6 keep `requires_grad = False`.
2. **8K Tokenizer Is Frozen Across Stages:** Never rebuild or mutate `artifacts/tokenizers/ksp_tokenizer_8k.json` (`vocab_size=8192`) unless restarting from Stage 1, because `embed_tokens.weight` (tied with `lm_head`) is bound to those exact IDs.

## Known Pitfalls & Mandatory Defenses

1. **`AdamW` Weight Decay Erodes Frozen Passports (`0fc3a37` bug):**
   * Even with backward hooks zeroing `embed_tokens.weight[:, 752:768]` gradients, decoupled `weight_decay=0.1` shrinks the frozen passport vector every step.
   * **Rule:** Always put `embed_tokens.weight` in a `weight_decay=0.0` optimizer group (as in `build_optimizer()` in `src/train/pretrain.py` and `src/train/midtrain.py`).
2. **Re-binding Hooks & Syncing Catalog Updates on Checkpoint Load:**
   * `RocketTransformer.__init__` registers a passport hook. Loading a checkpoint can overwrite slightly updated catalog masses (e.g. `66e04db`), and calling `inject_part_passports()` blindly stacks duplicate hooks.
   * **Rule:** Follow `load_init_weights_with_passports()` in [`src/train/midtrain.py`](../../../src/train/midtrain.py): load `state_dict`, remove any old `model._passport_hook_handle`, call `inject_part_passports(model.embed_tokens.weight, tokenizer)`, call `model.configure_trainable_parameters()`, and run `verify_passport_integrity()` + `verify_physics_floors()` **before step 1 and at finish**.
3. **Floor 5 Accumulator Leaks Across Boundaries:**
   * Floor 5 uses an exclusive `cumsum` and resets ONLY on `STAGE_BOUNDARY_TOKENS` (`<s>`, `</s>`, `<mission>`, `</mission>`, `<rocket>`, `</rocket>`, `<flight_plan>`, `</flight_plan>`, `[STAGE_SEP]`, `[DRAFT_1..3]`) in [`src/model/physics_layers.py`](../../../src/model/physics_layers.py).
   * **Rule:** Wrap every sequence in `<s> ... </s>`, separate stages with `[STAGE_SEP]`, and place a boundary token between any rocket header containing part tokens (`PAYLOAD_*`, `TANK_*`, `ENG_*`, `SYM_X*`) and subsequent flight logs/text.
4. **Intensive vs. Extensive `SYM_X*` Scaling:**
   * `SYM_X2..SYM_X8` scales mass, thrust, and cost (`slots 0..3, 6`) by `mult`, NEVER `isp_vac` inside `mass_flow_norm = thrust_vac_norm / base_isp_vac_norm`. Keep `state_dict` and buffers unchanged across `physics_layers.py` edits so existing checkpoints stay loadable.
5. **`RMSNorm` Scaling & Context Extension (`Stage 3+`):**
   * `RMSNorm` scales `752..767` dynamically by the vector norm of dims `0..751`, leaving ~1–3% decoded float jitter without a regression head. Distinguish `TWR_asl` vs `TWR_vac` explicitly in prompts/outputs (crucial for vacuum engines like `ENG_TERRIER`).
   * Before extending `max_seq_len` / `rope_theta` (`config.py`, `transformer.py`), verify Floor 5 `cumsum` / attention mask still ignores inter-document tokens across `2048–8192` lengths.

## Verification Checklist

* `PYTHONPATH=src .venv/bin/pytest -q tests/test_stage1_model_and_train.py tests/test_stage2_midtrain.py`
* On trained checkpoints, run stratified Floor 6 ablation (`none`, `zero`, `corrupt` on dims `759..767`) via `python -m eval.midtrain_eval` and verify `TWR_asl` / `dV_vac` / `G_max` collapse sharply under ablation.
* Before committing architecture, RoPE/context, or Floor 5–6 changes, activate [`rocket-docs-and-decisions`](../rocket-docs-and-decisions/SKILL.md) to document *why* and sync `docs/00`, target stage spec/report, and `AGENTS.md`.
