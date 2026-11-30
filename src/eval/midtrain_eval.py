"""Automated Stage 2 Midtrain benchmark: holdout [CALC] accuracy, Floors 5-6 ablation, replay, and part knowledge."""

from __future__ import annotations

import argparse
import json
import math
import re
import statistics
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch
import yaml
from tokenizers import Tokenizer
from torch.utils.data import DataLoader

from model.config import RocketModelConfig
from model.physics_layers import STAGE_SUM_START_DIM, inject_part_passports
from model.tokenizer import load_tokenizer
from model.transformer import RocketTransformer
from simulator.constants import PASSPORT_END_DIM
from simulator.parts import KSP_PARTS_CATALOG
from train.midtrain import MemmapTokenDataset, resolve_device

CALC_TOLERANCES: dict[str, tuple[float, float]] = {
    # (abs_tol, rel_tol) -> pass if abs(pred - target) <= max(abs_tol, rel_tol * abs(target))
    "m_wet": (0.05, 0.01),
    "m_dry": (0.05, 0.01),
    "cost": (15.0, 0.01),
    "twr_asl": (0.03, 0.02),
    "g_max": (0.05, 0.02),
    "dv_vac": (25.0, 0.015),
}

EVAL_FIELDS: tuple[str, ...] = ("m_wet", "m_dry", "cost", "twr_asl", "dv_vac", "g_max")

_FIELD_PATTERNS: dict[str, re.Pattern[str]] = {
    "m_wet": re.compile(r"\bm_wet\s*=\s*([-+]?\d+(?:\.\d+)?)", re.IGNORECASE),
    "m_dry": re.compile(r"\bm_dry\s*=\s*([-+]?\d+(?:\.\d+)?)", re.IGNORECASE),
    "cost": re.compile(r"\bcost\s*=\s*([-+]?\d+(?:\.\d+)?)", re.IGNORECASE),
    "thrust_asl": re.compile(r"\bthrust_asl\s*=\s*([-+]?\d+(?:\.\d+)?)", re.IGNORECASE),
    "thrust_vac": re.compile(r"\bthrust_vac\s*=\s*([-+]?\d+(?:\.\d+)?)", re.IGNORECASE),
    "isp_vac": re.compile(r"\bIsp_vac\s*=\s*([-+]?\d+(?:\.\d+)?)", re.IGNORECASE),
    "twr_asl": re.compile(r"\bTWR_asl\s*=\s*([-+]?\d+(?:\.\d+)?)", re.IGNORECASE),
    "twr_vac": re.compile(r"\bTWR_vac\s*=\s*([-+]?\d+(?:\.\d+)?)", re.IGNORECASE),
    "g_max": re.compile(r"\bG_max\s*=\s*([-+]?\d+(?:\.\d+)?)", re.IGNORECASE),
    "dv_vac": re.compile(r"\b(?:Tsiolkovsky_)?dV_vac\s*=\s*([-+]?\d+(?:\.\d+)?)", re.IGNORECASE),
}

PART_KNOWLEDGE_PROBES: tuple[str, ...] = (
    # 6 core MVP parts
    "ENG_SWIVEL",
    "ENG_TERRIER",
    "TANK_FLT400",
    "SRB_HAMMER",
    "ENG_MAINSAIL",
    "FINS_BASIC",
    # 6 extended 238-catalog parts
    "ENG_NERV",
    "ENG_DAWN",
    "ENG_MAMMOTH",
    "TANK_S3_14400",
    "SRB_CLYDESDALE",
    "PROBE_HECS2",
)


def parse_calc_output(text: str) -> dict[str, float]:
    """Extract numeric physical quantities produced after [CALC]."""
    out: dict[str, float] = {}
    for key, pattern in _FIELD_PATTERNS.items():
        m = pattern.search(text)
        if m is not None:
            try:
                out[key] = float(m.group(1))
            except ValueError:
                pass
    return out


def _register_floor6_ablation_hook(
    model: RocketTransformer,
    ablation_mode: str,
) -> torch.utils.hooks.RemovableHandle | None:
    """Temporarily zero or corrupt passport dims 759..767 exiting Floor 6 (into Floor 7)."""
    if ablation_mode == "none":
        return None
    if ablation_mode not in ("zero", "corrupt"):
        raise ValueError(f"Unsupported ablation_mode={ablation_mode!r}; expected none|zero|corrupt")

    corrupt_vec = torch.tensor(
        [9.9, 8.8, 7.7, 6.6, 5.5, 4.4, 0.12, 9.87, 15.4],
        dtype=torch.float32,
    )

    def _hook(_mod: torch.nn.Module, _inp: Any, output: torch.Tensor) -> torch.Tensor:
        modified = output.clone()
        if ablation_mode == "zero":
            modified[:, :, STAGE_SUM_START_DIM:PASSPORT_END_DIM] = 0.0
        else:
            patch = corrupt_vec.to(device=modified.device, dtype=modified.dtype).view(1, 1, -1)
            modified[:, :, STAGE_SUM_START_DIM:PASSPORT_END_DIM] = patch
        return modified

    floor6_idx = model.config.physics_calculator_layer_idx
    return model.layers[floor6_idx].register_forward_hook(_hook)


@torch.no_grad()
def greedy_decode_batch(
    model: RocketTransformer,
    tokenizer: Tokenizer,
    prompts: Sequence[str],
    device: torch.device,
    max_new_tokens: int = 160,
    stop_tokens: Sequence[str] = ("</s>", "[STAGE_SEP]"),
) -> list[str]:
    """Exact left-aligned length-bucketed greedy decoding matching batch_size=1 RoPE/Floor5."""
    was_training = model.training
    model.eval()
    stop_ids = {
        tid for tok in stop_tokens if (tid := tokenizer.token_to_id(tok)) is not None
    }
    max_ctx = model.config.max_seq_len

    encoded = [tokenizer.encode(p).ids for p in prompts]
    buckets: dict[int, list[tuple[int, list[int]]]] = defaultdict(list)
    for idx, ids in enumerate(encoded):
        if len(ids) >= max_ctx:
            ids = ids[-(max_ctx - 1) :]
        buckets[len(ids)].append((idx, ids))

    results: list[str] = [""] * len(prompts)
    for items in buckets.values():
        # Sub-batch at 32 to avoid OOM on GPU
        for start in range(0, len(items), 32):
            chunk = items[start : start + 32]
            orig_indices = [c[0] for c in chunk]
            x = torch.tensor([c[1] for c in chunk], dtype=torch.long, device=device)
            bsz, prompt_len = x.shape
            finished = torch.zeros(bsz, dtype=torch.bool, device=device)
            generated_cols: list[list[int]] = [[] for _ in range(bsz)]

            steps_allowed = min(max_new_tokens, max(1, max_ctx - prompt_len))
            for _ in range(steps_allowed):
                logits = model(x[:, -max_ctx:])["logits"][:, -1, :]
                next_ids = logits.argmax(dim=-1)
                for b in range(bsz):
                    if not finished[b]:
                        nid = int(next_ids[b].item())
                        if nid in stop_ids:
                            finished[b] = True
                        else:
                            generated_cols[b].append(nid)
                if bool(finished.all().item()):
                    break
                x = torch.cat([x, next_ids.unsqueeze(1)], dim=1)

            for b, orig_idx in enumerate(orig_indices):
                results[orig_idx] = tokenizer.decode(generated_cols[b], skip_special_tokens=True)

    if was_training:
        model.train()
    return results


def _select_stratified_records(
    holdout_records: Sequence[dict[str, Any]],
    max_samples: int | None,
) -> list[dict[str, Any]]:
    """Select up to `max_samples` holdout records evenly via round-robin across categories."""
    if max_samples is None or max_samples >= len(holdout_records):
        return list(holdout_records)
    by_cat: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in holdout_records:
        by_cat[str(row.get("category", "unknown"))].append(row)

    selected: list[dict[str, Any]] = []
    buckets = list(by_cat.values())
    idx = 0
    while len(selected) < max_samples:
        added_in_round = False
        for bucket in buckets:
            if idx < len(bucket):
                selected.append(bucket[idx])
                added_in_round = True
                if len(selected) >= max_samples:
                    break
        if not added_in_round:
            break
        idx += 1
    return selected


def _build_stage_eval_cases(
    holdout_records: Sequence[dict[str, Any]],
    max_samples: int | None = None,
) -> list[dict[str, Any]]:
    """Expand single and 2-stage holdout records into concrete prompt/target cases."""
    cases: list[dict[str, Any]] = []
    subset = _select_stratified_records(holdout_records, max_samples=max_samples)
    for row in subset:
        cat = str(row.get("category", "unknown"))
        stages = row["stages"]
        if len(stages) == 1:
            st = stages[0]
            cases.append({"category": cat, "prompt": f"<s>{st['prompt']}", "target": st})
        else:
            st2 = stages[0]
            st1 = stages[1]
            cases.append({"category": cat, "prompt": f"<s>{st2['prompt']}", "target": st2})
            # Stage 1 follows full Stage 2 reference + [STAGE_SEP] to test Floor 5 segment reset!
            stage2_ref = str(row["reference_text"]).split("\n[STAGE_SEP]\n", 1)[0]
            cases.append(
                {
                    "category": cat,
                    "prompt": f"<s>{stage2_ref}\n[STAGE_SEP]\n{st1['prompt']}",
                    "target": st1,
                }
            )
    return cases


def _within_tol(pred: float, target: float, field: str) -> bool:
    abs_tol, rel_tol = CALC_TOLERANCES[field]
    return abs(pred - target) <= max(abs_tol, rel_tol * abs(target))


def evaluate_calc_accuracy(
    model: RocketTransformer,
    tokenizer: Tokenizer,
    holdout_records: Sequence[dict[str, Any]],
    device: torch.device,
    ablation_mode: str = "none",
    max_samples: int | None = 200,
    max_new_tokens: int = 160,
) -> dict[str, Any]:
    """Evaluate holdout [CALC] prediction accuracy with optional Floor 6 ablation."""
    cases = _build_stage_eval_cases(holdout_records, max_samples=max_samples)
    prompts = [c["prompt"] for c in cases]

    hook = _register_floor6_ablation_hook(model, ablation_mode)
    try:
        outputs = greedy_decode_batch(
            model=model,
            tokenizer=tokenizer,
            prompts=prompts,
            device=device,
            max_new_tokens=max_new_tokens,
        )
    finally:
        if hook is not None:
            hook.remove()

    field_errors: dict[str, list[float]] = {k: [] for k in EVAL_FIELDS}
    field_exact: dict[str, list[bool]] = {k: [] for k in EVAL_FIELDS}
    cat_all_exact: dict[str, list[bool]] = defaultdict(list)
    parsed_count = 0
    all_exact_count = 0
    sample_examples: list[dict[str, Any]] = []

    for idx, (case, out_text) in enumerate(zip(cases, outputs, strict=True)):
        parsed = parse_calc_output(out_text)
        target = case["target"]
        has_all = all(k in parsed for k in EVAL_FIELDS)
        if has_all:
            parsed_count += 1

        row_exact = has_all
        for k in EVAL_FIELDS:
            if k in parsed:
                err = abs(parsed[k] - float(target[k]))
                ok = _within_tol(parsed[k], float(target[k]), k)
                field_errors[k].append(err)
                field_exact[k].append(ok)
                if not ok:
                    row_exact = False
            else:
                row_exact = False

        if row_exact:
            all_exact_count += 1
        cat_all_exact[case["category"]].append(row_exact)

        if idx < 5:
            sample_examples.append(
                {
                    "category": case["category"],
                    "prompt": case["prompt"],
                    "output": out_text,
                    "parsed": parsed,
                    "target": {k: target[k] for k in EVAL_FIELDS},
                }
            )

    n_cases = max(1, len(cases))
    metrics_by_field: dict[str, dict[str, float]] = {}
    for k in EVAL_FIELDS:
        errs = field_errors[k]
        exacts = field_exact[k]
        metrics_by_field[k] = {
            "parsed_n": len(errs),
            "mae": round(sum(errs) / len(errs), 4) if errs else float("nan"),
            "median_ae": round(statistics.median(errs), 4) if errs else float("nan"),
            "exact_match_rate": round(sum(exacts) / n_cases, 4),
        }

    breakdown = {
        cat: {
            "count": len(vals),
            "all_fields_exact_rate": round(sum(vals) / max(1, len(vals)), 4),
        }
        for cat, vals in sorted(cat_all_exact.items())
    }

    return {
        "ablation_mode": ablation_mode,
        "cases_evaluated": len(cases),
        "parse_rate": round(parsed_count / n_cases, 4),
        "all_fields_exact_rate": round(all_exact_count / n_cases, 4),
        "fields": metrics_by_field,
        "by_category": breakdown,
        "samples": sample_examples,
    }


@torch.no_grad()
def evaluate_replay_loss(
    model: RocketTransformer,
    val_bin_path: Path | str,
    device: torch.device,
    seq_len: int = 1024,
    max_batches: int = 30,
    batch_size: int = 8,
) -> dict[str, float]:
    """Compute cross-entropy loss and perplexity on Stage 1 validation shard."""
    path = Path(val_bin_path)
    if not path.is_file():
        return {"replay_val_loss": float("nan"), "replay_ppl": float("nan")}

    was_training = model.training
    model.eval()
    ds = MemmapTokenDataset(path, seq_len=seq_len)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, drop_last=False)

    total_loss = 0.0
    batches = 0
    for batch in loader:
        ids = batch.to(device)
        loss = model(input_ids=ids, labels=ids)["loss"]
        total_loss += float(loss.item())
        batches += 1
        if batches >= max_batches:
            break

    if was_training:
        model.train()
    avg_loss = total_loss / max(1, batches)
    return {
        "replay_val_loss": round(avg_loss, 5),
        "replay_ppl": round(math.exp(min(20.0, avg_loss)), 3),
        "batches": batches,
    }


def evaluate_part_knowledge(
    model: RocketTransformer,
    tokenizer: Tokenizer,
    device: torch.device,
    probe_tokens: Sequence[str] = PART_KNOWLEDGE_PROBES,
) -> dict[str, Any]:
    """Probe greedy recall of part display names and numerical specs for 12 diverse parts."""
    prompts = [f"<s>KSP Engineering Reference — {tok} (" for tok in probe_tokens]
    outputs = greedy_decode_batch(
        model=model,
        tokenizer=tokenizer,
        prompts=prompts,
        device=device,
        max_new_tokens=96,
    )

    records: list[dict[str, Any]] = []
    name_hits = 0
    spec_hits = 0
    prop_probes = 0
    prop_hits = 0
    for tok, out in zip(probe_tokens, outputs, strict=True):
        spec = KSP_PARTS_CATALOG[tok]
        clean_words = [
            w.strip('"-()') for w in spec.display_name.split() if len(w.strip('"-()')) >= 3
        ]
        name_ok = any(w.lower() in out.lower() for w in clean_words) if clean_words else False
        parsed = parse_calc_output(out)
        cost_ok = "cost" in parsed and abs(parsed["cost"] - spec.cost) <= max(10.0, 0.02 * spec.cost)
        mass_ok = "m_wet" in parsed and abs(parsed["m_wet"] - spec.m_wet) <= max(0.02, 0.02 * spec.m_wet)
        if spec.thrust_vac > 0.0:
            prop_probes += 1
            thrust_ok = (
                "thrust_vac" in parsed
                and abs(parsed["thrust_vac"] - spec.thrust_vac) <= max(1.0, 0.02 * spec.thrust_vac)
            )
            isp_ok = (
                "isp_vac" in parsed
                and abs(parsed["isp_vac"] - spec.isp_vac) <= max(1.0, 0.02 * spec.isp_vac)
            )
            prop_ok = thrust_ok and isp_ok
            if prop_ok:
                prop_hits += 1
        else:
            prop_ok = False
        spec_ok = cost_ok or mass_ok or prop_ok
        if name_ok:
            name_hits += 1
        if spec_ok:
            spec_hits += 1
        records.append(
            {
                "token": tok,
                "display_name": spec.display_name,
                "name_hit": name_ok,
                "spec_hit": spec_ok,
                "propulsion_exact": prop_ok if spec.thrust_vac > 0.0 else None,
                "parsed": parsed,
                "completion": out,
            }
        )

    n = max(1, len(probe_tokens))
    return {
        "probes": len(probe_tokens),
        "propulsion_probes": prop_probes,
        "name_recall_rate": round(name_hits / n, 4),
        "spec_recall_rate": round(spec_hits / n, 4),
        "propulsion_exact_rate": round(prop_hits / max(1, prop_probes), 4),
        "details": records,
    }


def load_holdout_records(holdout_jsonl: Path) -> list[dict[str, Any]]:
    """Read holdout evaluation records line-by-line (safe for Unicode line separators)."""
    rows: list[dict[str, Any]] = []
    with open(holdout_jsonl, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def run_midtrain_eval(
    checkpoint_path: Path | str,
    config_path: Path | str = Path("configs/stage2_midtrain.yaml"),
    holdout_path: Path | str | None = None,
    output_dir: Path | str | None = None,
    max_samples: int = 200,
    device_override: str = "auto",
) -> dict[str, Any]:
    """Run full Stage 2 evaluation suite: Calc Accuracy, Floor 6 Ablation, Replay, Part Knowledge."""
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    out_cfg = cfg["output"]
    replay_cfg = cfg.get("replay", {})
    dataset_dir = Path(out_cfg["dataset_dir"])
    tok_path = Path(out_cfg["tokenizer_path"])
    holdout_file = Path(holdout_path or (dataset_dir / out_cfg["calc_holdout_file"]))
    replay_val_bin = Path(replay_cfg.get("val_bin_path", "artifacts/datasets/pretrain/pretrain_val.bin"))

    ckpt_path = Path(checkpoint_path)
    out_dir = Path(output_dir) if output_dir is not None else ckpt_path.parent
    out_dir.mkdir(parents=True, exist_ok=True)

    device = resolve_device(device_override, local_rank=0)
    tokenizer = load_tokenizer(tok_path)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model_cfg = RocketModelConfig.from_dict(ckpt["model_config"])
    model = RocketTransformer(model_cfg, tokenizer=tokenizer)
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    old_hook = getattr(model, "_passport_hook_handle", None)
    if old_hook is not None:
        old_hook.remove()
    model._passport_hook_handle = inject_part_passports(model.embed_tokens.weight, tokenizer)
    model = model.to(device).eval()

    holdout_records = load_holdout_records(holdout_file)

    calc_normal = evaluate_calc_accuracy(
        model, tokenizer, holdout_records, device, ablation_mode="none", max_samples=max_samples
    )
    calc_zero = evaluate_calc_accuracy(
        model, tokenizer, holdout_records, device, ablation_mode="zero", max_samples=max_samples
    )
    calc_corrupt = evaluate_calc_accuracy(
        model, tokenizer, holdout_records, device, ablation_mode="corrupt", max_samples=max_samples
    )
    replay_metrics = evaluate_replay_loss(
        model, replay_val_bin, device, seq_len=int(cfg["training"]["seq_len"])
    )
    part_knowledge = evaluate_part_knowledge(model, tokenizer, device)

    report = {
        "checkpoint": str(ckpt_path),
        "step": ckpt.get("step"),
        "device": str(device),
        "calc_normal": calc_normal,
        "calc_ablation_zero": calc_zero,
        "calc_ablation_corrupt": calc_corrupt,
        "ablation_delta": {
            "all_exact_drop_zero": round(
                calc_normal["all_fields_exact_rate"] - calc_zero["all_fields_exact_rate"], 4
            ),
            "all_exact_drop_corrupt": round(
                calc_normal["all_fields_exact_rate"] - calc_corrupt["all_fields_exact_rate"], 4
            ),
            "dv_exact_drop_zero": round(
                calc_normal["fields"]["dv_vac"]["exact_match_rate"]
                - calc_zero["fields"]["dv_vac"]["exact_match_rate"],
                4,
            ),
            "twr_exact_drop_zero": round(
                calc_normal["fields"]["twr_asl"]["exact_match_rate"]
                - calc_zero["fields"]["twr_asl"]["exact_match_rate"],
                4,
            ),
        },
        "replay": replay_metrics,
        "part_knowledge": part_knowledge,
    }

    report_json = out_dir / "midtrain_eval_report.json"
    report_txt = out_dir / "midtrain_eval_summary.txt"
    report_json.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    summary_lines = [
        f"Stage 2 Midtrain Eval Report — {ckpt_path.name} (step={ckpt.get('step')})",
        f"Holdout cases: {calc_normal['cases_evaluated']} | Parse rate: {calc_normal['parse_rate']:.1%}",
        f"Normal All-Fields Exact: {calc_normal['all_fields_exact_rate']:.1%}",
        (
            f"  m_wet MAE={calc_normal['fields']['m_wet']['mae']:.4f} "
            f"exact={calc_normal['fields']['m_wet']['exact_match_rate']:.1%}"
        ),
        (
            f"  m_dry MAE={calc_normal['fields']['m_dry']['mae']:.4f} "
            f"exact={calc_normal['fields']['m_dry']['exact_match_rate']:.1%}"
        ),
        (
            f"  cost  MAE={calc_normal['fields']['cost']['mae']:.2f} "
            f"exact={calc_normal['fields']['cost']['exact_match_rate']:.1%}"
        ),
        (
            f"  TWR   MAE={calc_normal['fields']['twr_asl']['mae']:.4f} "
            f"exact={calc_normal['fields']['twr_asl']['exact_match_rate']:.1%}"
        ),
        (
            f"  dV    MAE={calc_normal['fields']['dv_vac']['mae']:.2f} "
            f"exact={calc_normal['fields']['dv_vac']['exact_match_rate']:.1%}"
        ),
        (
            f"  G_max MAE={calc_normal['fields']['g_max']['mae']:.4f} "
            f"exact={calc_normal['fields']['g_max']['exact_match_rate']:.1%}"
        ),
        (
            f"Ablation (Zero 759..767):    all_exact={calc_zero['all_fields_exact_rate']:.1%} "
            f"(dV_exact={calc_zero['fields']['dv_vac']['exact_match_rate']:.1%}, "
            f"TWR_exact={calc_zero['fields']['twr_asl']['exact_match_rate']:.1%})"
        ),
        (
            f"Ablation (Corrupt 759..767): all_exact={calc_corrupt['all_fields_exact_rate']:.1%} "
            f"(dV_exact={calc_corrupt['fields']['dv_vac']['exact_match_rate']:.1%}, "
            f"TWR_exact={calc_corrupt['fields']['twr_asl']['exact_match_rate']:.1%})"
        ),
        (
            f"Replay Check (pretrain_val): val_loss={replay_metrics['replay_val_loss']} | "
            f"ppl={replay_metrics['replay_ppl']}"
        ),
        (
            f"Part Knowledge (12 probes):  name_recall={part_knowledge['name_recall_rate']:.1%} | "
            f"spec_recall={part_knowledge['spec_recall_rate']:.1%} | "
            f"propulsion_exact={part_knowledge['propulsion_exact_rate']:.1%}"
        ),
    ]
    summary_text = "\n".join(summary_lines) + "\n"
    report_txt.write_text(summary_text, encoding="utf-8")
    print(summary_text)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Stage 2 Midtrain checkpoint.")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("artifacts/checkpoints/stage2_midtrain/stage2_model.pt"),
        help="Path to stage2_model.pt or latest.pt",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/stage2_midtrain.yaml"),
        help="Path to stage2_midtrain.yaml",
    )
    parser.add_argument("--holdout", type=Path, default=None, help="Override calc_holdout.jsonl path.")
    parser.add_argument("--output-dir", type=Path, default=None, help="Directory for eval reports.")
    parser.add_argument("--max-samples", type=int, default=200, help="Max holdout records to evaluate.")
    parser.add_argument("--device", type=str, default="auto", help="auto, cuda, mps, or cpu.")
    args = parser.parse_args()

    run_midtrain_eval(
        checkpoint_path=args.checkpoint,
        config_path=args.config,
        holdout_path=args.holdout,
        output_dir=args.output_dir,
        max_samples=args.max_samples,
        device_override=args.device,
    )


if __name__ == "__main__":
    main()
