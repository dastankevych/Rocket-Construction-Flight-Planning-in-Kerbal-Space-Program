"""Tests for Stage 2 Midtrain dataset pipeline, Floor 5 SYM_X3+ fix, standalone trainer, and evaluator."""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from data.midtrain_dataset import (
    EARTH_PHYSICS_FILTER,
    MVP_PART_TOKENS,
    _clean_wikitext_to_prose,
    build_ksp_name_to_token_map,
    build_midtrain_dataset,
    generate_ksp_encyclopedia_docs,
    generate_synthetic_calc_dataset,
    is_clean_replay_text,
    load_clean_replay_docs,
    parse_craft_file,
    render_craft_doc,
)
from eval.midtrain_eval import (
    _build_stage_eval_cases,
    _register_floor6_ablation_hook,
    evaluate_calc_accuracy,
    greedy_decode_batch,
    parse_calc_output,
)
from model.config import RocketModelConfig
from model.tokenizer import load_tokenizer
from model.transformer import RocketTransformer
from simulator.constants import (
    CALC_OUT_START_DIM,
    PASSPORT_END_DIM,
    PASSPORT_SCALES,
    PASSPORT_START_DIM,
    STAGE_SUM_END_DIM,
    STAGE_SUM_START_DIM,
)
from simulator.parts import KSP_PARTS_CATALOG, parse_stage_tokens, stage_layout
from train.midtrain import (
    build_optimizer,
    load_init_weights_with_passports,
    run_midtrain,
    verify_passport_integrity,
    verify_physics_floors,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
TOKENIZER_PATH = REPO_ROOT / "artifacts" / "tokenizers" / "ksp_tokenizer_8k.json"


@pytest.fixture(scope="module")
def tokenizer():
    assert TOKENIZER_PATH.is_file(), f"Missing tokenizer at {TOKENIZER_PATH}"
    return load_tokenizer(TOKENIZER_PATH)


@pytest.mark.parametrize("sym_tok", ["SYM_X2", "SYM_X3", "SYM_X4", "SYM_X6", "SYM_X8"])
def test_floor5_symmetry_isp_across_all_multipliers(tokenizer, sym_tok: str) -> None:
    """Regression test: intensive Isp must NOT scale with SYM_X3..SYM_X8 on thrusting parts."""
    cfg = RocketModelConfig(vocab_size=tokenizer.get_vocab_size(), num_layers=8, d_ff=1024, max_seq_len=128)
    model = RocketTransformer(cfg, tokenizer=tokenizer).eval()
    calc_id = tokenizer.token_to_id("[CALC]")

    cases = [
        ["PAYLOAD_1.0T", "TANK_OSCARB", "ENG_ANT", sym_tok],
        ["DECOUPLER", "TANK_FLT800", "ENG_SWIVEL", "SRB_HAMMER", sym_tok, "FINS_BASIC", "SYM_X4"],
    ]
    for stage_toks in cases:
        prompt = f"<s> Stage assembly: {' + '.join(stage_toks)} [CALC] </s>"
        ids = tokenizer.encode(prompt).ids
        calc_pos = ids.index(calc_id)
        with torch.no_grad():
            hidden = model(torch.tensor([ids], dtype=torch.long))["hidden_states"][0]

        expected = parse_stage_tokens(stage_toks)
        sums = hidden[calc_pos, STAGE_SUM_START_DIM:STAGE_SUM_END_DIM]
        calc = hidden[calc_pos, CALC_OUT_START_DIM:PASSPORT_END_DIM]

        assert sums[0].item() * PASSPORT_SCALES["m_wet"] == pytest.approx(expected.m_wet, abs=1e-3)
        assert sums[1].item() * PASSPORT_SCALES["m_dry"] == pytest.approx(expected.m_dry, abs=1e-3)
        assert sums[4].item() * PASSPORT_SCALES["isp_vac"] == pytest.approx(expected.isp_vac, abs=0.1)
        assert calc[0].item() * PASSPORT_SCALES["twr"] == pytest.approx(expected.twr_asl, abs=1e-2)
        assert calc[1].item() * PASSPORT_SCALES["dv_vac"] == pytest.approx(expected.dv_vac, abs=1.0)
        assert calc[2].item() * PASSPORT_SCALES["g_max"] == pytest.approx(expected.g_max, abs=1e-2)


def test_synthetic_calc_alignment_and_zero_leakage(tokenizer) -> None:
    """Generated [CALC] text matches parse_stage_tokens(), Floors 5-6, and does not leak across <s>...</s>."""
    _, _, holdout, _ = generate_synthetic_calc_dataset(600, holdout_eval_count=40, seed=77)
    assert len(holdout) > 10

    cfg = RocketModelConfig(vocab_size=tokenizer.get_vocab_size(), num_layers=8, d_ff=1024, max_seq_len=1024)
    model = RocketTransformer(cfg, tokenizer=tokenizer).eval()
    calc_id = tokenizer.token_to_id("[CALC]")

    # Pack multiple documents into one contiguous window to verify <s>...</s> resets Floor 5
    packed_texts = [f"<s>{row['reference_text']}</s>" for row in holdout[:12]]
    packed_ids: list[int] = []
    expected_stages = []
    for row, txt in zip(holdout[:12], packed_texts, strict=True):
        packed_ids.extend(tokenizer.encode(txt).ids)
        expected_stages.extend(row["stages"])

    packed_ids = packed_ids[:1024]
    # Keep only complete stage records within 1024 window
    calc_positions = [i for i, tid in enumerate(packed_ids) if tid == calc_id]
    assert len(calc_positions) >= 6

    with torch.no_grad():
        hidden = model(torch.tensor([packed_ids], dtype=torch.long))["hidden_states"][0]

    for pos, st in zip(calc_positions, expected_stages[: len(calc_positions)], strict=True):
        parsed_ref = parse_calc_output(
            next(
                r["reference_text"]
                for r in holdout[:12]
                if st in r["stages"]
            )
        )
        assert parsed_ref  # Sanity check regex parser on reference output
        sums = hidden[pos, STAGE_SUM_START_DIM:STAGE_SUM_END_DIM]
        calc = hidden[pos, CALC_OUT_START_DIM:PASSPORT_END_DIM]
        assert sums[0].item() * PASSPORT_SCALES["m_wet"] == pytest.approx(st["m_wet"], abs=1e-3)
        assert sums[1].item() * PASSPORT_SCALES["m_dry"] == pytest.approx(st["m_dry"], abs=1e-3)
        assert sums[5].item() * PASSPORT_SCALES["cost"] == pytest.approx(st["cost"], abs=1.0)
        assert calc[0].item() * PASSPORT_SCALES["twr"] == pytest.approx(st["twr_asl"], abs=1e-2)
        assert calc[1].item() * PASSPORT_SCALES["dv_vac"] == pytest.approx(st["dv_vac"], abs=1.0)
        assert calc[2].item() * PASSPORT_SCALES["g_max"] == pytest.approx(st["g_max"], abs=1e-2)


def test_synthetic_calc_coverage_propellant_and_split_isolation() -> None:
    """Verify 238/238 part coverage, MVP stage_layout validity, propellant matching, and zero train/val leakage."""
    train_docs, val_docs, holdout_rows, stats = generate_synthetic_calc_dataset(
        total_examples=1200, holdout_eval_count=60, mvp_ratio=0.30, multistage_ratio=0.25, val_ratio=0.05, seed=99
    )
    assert stats["catalog_parts_covered"] == len(KSP_PARTS_CATALOG) == 238
    assert stats["missing_catalog_parts"] == []

    def _extract_prompt_stages(text: str) -> tuple[tuple[str, ...], ...]:
        stages: list[tuple[str, ...]] = []
        for seg in text.split("[STAGE_SEP]"):
            m = re.search(r"Stage assembly:\s*(.+?)\s*\[CALC\]", seg)
            if m:
                toks = tuple(t for t in m.group(1).replace("+", " ").split() if t)
                stages.append(toks)
        return tuple(stages)

    train_keys = {_extract_prompt_stages(d["text"]) for d in train_docs}
    val_keys = {_extract_prompt_stages(d["text"]) for d in val_docs}
    holdout_keys = {tuple(tuple(s["tokens"]) for s in r["stages"]) for r in holdout_rows}

    assert train_keys.isdisjoint(val_keys)
    assert train_keys.isdisjoint(holdout_keys)
    assert holdout_keys.issubset(val_keys)

    mvp_set = set(MVP_PART_TOKENS)
    for doc in [*train_docs, *val_docs]:
        stages = _extract_prompt_stages(doc["text"])
        assert len(stages) in (1, 2)
        for st_idx, toks in enumerate(stages):
            top_stage = st_idx == 0
            # Propellant compatibility check
            specs = [KSP_PARTS_CATALOG[t] for t in toks if t in KSP_PARTS_CATALOG]
            tank_props = {s.propellant for s in specs if s.category == "fuel_tank" and s.propellant}
            for s in specs:
                if s.category == "liquid_engine" and s.propellant:
                    if s.token == "ENG_TWINBOAR" and not tank_props:
                        continue
                    assert s.propellant in tank_props, f"Incompatible engine {s.token} with tanks {tank_props} in {toks}"

            # MVP assemblies must pass strict game-buildable stage_layout()
            if all(t in mvp_set or t.startswith(("PAYLOAD_", "SYM_")) for t in toks):
                summary = parse_stage_tokens(list(toks))
                stage_layout(summary.items, top_stage=top_stage)


def test_craft_parser_and_wiki_cleaner(tmp_path: Path) -> None:
    """Verify .craft parsing (#autoLOC, sym collapsing, .->_ mapping) and Wiki Earth-physics filter."""
    craft_text = """ship = #autoLOC_501232 //#autoLOC_501232 = Test Orbiter¨Mk1
description = #autoLOC_501233 //#autoLOC_501233 = Lightweight Kerbin orbiter.
type = VAB
PART
{
  part = mk1pod.v2_100
  dstg = 0
  istg = 0
}
PART
{
  part = fuelTank.long_200
  dstg = 1
  istg = 1
}
PART
{
  part = liquidEngine2.v2_300
  dstg = 1
  istg = 1
}
PART
{
  part = basicFin_401
  dstg = 1
  istg = 1
  sym = basicFin_402
  sym = basicFin_403
  sym = basicFin_404
}
PART
{
  part = basicFin_402
  dstg = 1
  istg = 1
  sym = basicFin_401
}
PART
{
  part = basicFin_403
  dstg = 1
  istg = 1
  sym = basicFin_401
}
PART
{
  part = basicFin_404
  dstg = 1
  istg = 1
  sym = basicFin_401
}
"""
    craft_path = tmp_path / "test_orbiter.craft"
    craft_path.write_text(craft_text, encoding="utf-8")

    name_map = build_ksp_name_to_token_map()
    parsed = parse_craft_file(craft_path, name_map=name_map)
    assert parsed is not None
    assert parsed["ship"] == "Test Orbiter Mk1"
    assert parsed["mapped_parts"] == 7
    assert len(parsed["stages"]) == 2
    assert parsed["stages"][0]["tokens"] == ["POD_MK1"]
    assert parsed["stages"][1]["tokens"] == ["TANK_FLT800", "ENG_SWIVEL", "FINS_BASIC", "SYM_X4"]

    rendered = render_craft_doc(parsed)
    assert "[STAGE_SEP]" in rendered
    assert "ENG_SWIVEL" in rendered

    # Real local KSP Kerbal X check if installed on this machine
    kerbal_x = Path.home() / "Library/Application Support/Steam/steamapps/common/Kerbal Space Program/Ships/VAB/Kerbal X.craft"
    if kerbal_x.is_file():
        kx = parse_craft_file(kerbal_x, name_map=name_map, min_mapped_ratio=0.70, min_mapped_parts=3)
        assert kx is not None
        assert kx["mapped_parts"] >= 20

    # Wiki cleaner & Earth-physics filter
    raw_wiki = "{{Infobox/Body}}\n== Orbit ==\n'''Kerbin''' needs ~3400 [[Delta-v|dV]] to reach [[Orbit]].<ref>test</ref>"
    cleaned = _clean_wikitext_to_prose(raw_wiki)
    assert "{{" not in cleaned and "<ref>" not in cleaned and "Kerbin needs ~3400 dV" in cleaned
    assert EARTH_PHYSICS_FILTER.search("Earth orbital speed is 7.8 km/s via SpaceX Falcon 9") is not None
    assert EARTH_PHYSICS_FILTER.search(cleaned) is None

    encyc = generate_ksp_encyclopedia_docs(repeat=1)
    assert len(encyc) >= 480


def test_replay_noise_filter_and_unicode_jsonl(tmp_path: Path, tokenizer) -> None:
    """Replay filter rejects web-blog markdown noise and handles \\u2028/\\u2029 JSONL safely."""
    assert not is_clean_replay_text("#### Heading\n" + "physics " * 50)
    assert not is_clean_replay_text("Share on other sites\n" + "physics " * 50)
    assert is_clean_replay_text("Orbital mechanics uses conservation of angular momentum. " * 10)

    clean_line_with_u2028 = "Orbital mechanics uses Newton's law of gravitation.\u2028" + ("Kepler orbit equation. " * 20)
    noisy_line = "#### Blog Title\n" + ("math " * 60)
    ksp_line = "Part Token: ENG_SWIVEL " * 20

    jsonl_path = tmp_path / "pretrain_train.jsonl"
    jsonl_path.write_text(
        "\n".join(
            [
                json.dumps({"text": clean_line_with_u2028, "source": "fineweb_edu"}, ensure_ascii=False),
                json.dumps({"text": noisy_line, "source": "open_web_math"}, ensure_ascii=False),
                json.dumps({"text": ksp_line, "source": "ksp_terms"}, ensure_ascii=False),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    docs, tok_count = load_clean_replay_docs(jsonl_path, target_tokens=10_000, tokenizer=tokenizer, seed=1)
    assert len(docs) == 1
    assert docs[0]["source"] == "stage1_replay"
    assert "\u2028" in docs[0]["text"]
    assert tok_count > 50


def test_midtrain_init_passport_lock_and_smoke_run(tmp_path: Path, tokenizer) -> None:
    """Midtrain restores perturbed passports from init ckpt, locks Floors 5-6, and runs 3-step smoke test."""
    small_cfg = RocketModelConfig(
        vocab_size=tokenizer.get_vocab_size(),
        d_model=768,
        num_layers=8,
        num_heads=12,
        d_head=64,
        d_ff=1024,
        max_seq_len=256,
    )
    stage1_model = RocketTransformer(small_cfg, tokenizer=tokenizer)
    # Deliberately corrupt passport slice in checkpoint to verify load_init_weights_with_passports restores it
    corrupt_state = stage1_model.state_dict()
    corrupt_state["embed_tokens.weight"][:, PASSPORT_START_DIM:PASSPORT_END_DIM] *= 0.5
    init_ckpt = tmp_path / "mock_stage1.pt"
    torch.save({"step": 10, "val_loss": 4.0, "model_config": small_cfg.to_dict(), "model_state_dict": corrupt_state}, init_ckpt)

    mid_model = RocketTransformer(small_cfg, tokenizer=tokenizer)
    load_init_weights_with_passports(mid_model, init_ckpt, tokenizer)
    verify_passport_integrity(mid_model, tokenizer)
    verify_physics_floors(mid_model, tokenizer, torch.device("cpu"))

    passport_before = mid_model.embed_tokens.weight[:, PASSPORT_START_DIM:PASSPORT_END_DIM].detach().clone()
    trainable_before = mid_model.embed_tokens.weight[:, :PASSPORT_START_DIM].detach().clone()

    opt = build_optimizer(mid_model, learning_rate=5e-3, weight_decay=0.1)
    ids = torch.tensor(
        [tokenizer.encode("<s> DECOUPLER + TANK_FLT800 + ENG_SWIVEL + SRB_HAMMER + SYM_X4 [CALC] </s>").ids],
        dtype=torch.long,
    )
    mid_model.train()
    for _ in range(5):
        opt.zero_grad(set_to_none=True)
        loss = mid_model(input_ids=ids, labels=ids)["loss"]
        loss.backward()
        for idx in (4, 5):
            for p in mid_model.layers[idx].parameters():
                assert p.grad is None
        opt.step()

    assert torch.equal(mid_model.embed_tokens.weight[:, PASSPORT_START_DIM:PASSPORT_END_DIM].detach(), passport_before)
    assert not torch.equal(mid_model.embed_tokens.weight[:, :PASSPORT_START_DIM].detach(), trainable_before)

    # Full mini end-to-end: build tiny dataset -> run_midtrain smoke test
    ds_dir = tmp_path / "ds"
    replay_src = tmp_path / "replay.jsonl"
    replay_src.write_text(
        json.dumps({"text": "Orbital velocity depends on gravity and radius. " * 25, "source": "fineweb_edu"}) + "\n",
        encoding="utf-8",
    )
    replay_val_bin = tmp_path / "pretrain_val.bin"
    (np.arange(512, dtype=np.uint16) % tokenizer.get_vocab_size()).tofile(replay_val_bin)

    cfg_path = tmp_path / "mid_cfg.yaml"
    cfg_payload = {
        "output": {
            "dataset_dir": str(ds_dir),
            "train_file": "midtrain_train.jsonl",
            "val_file": "midtrain_val.jsonl",
            "calc_holdout_file": "calc_holdout.jsonl",
            "train_bin_file": "midtrain_train.bin",
            "val_bin_file": "midtrain_val.bin",
            "stats_file": "dataset_stats.json",
            "wiki_cache_file": "ksp_wiki_cache.jsonl",
            "tokenizer_path": str(TOKENIZER_PATH),
        },
        "replay": {
            "source_jsonl": str(replay_src),
            "val_bin_path": str(replay_val_bin),
            "target_token_ratio": 0.15,
        },
        "sources": {
            "ksp_install_dir": str(tmp_path / "no_ksp"),
            "wiki_api": {"enabled": False, "timeout_s": 1.0, "max_chunk_chars": 2000, "page_titles": []},
            "craft_parser": {"min_mapped_ratio": 0.70, "min_mapped_parts": 3, "repeat": 1},
            "encyclopedia": {"repeat": 1},
        },
        "modes": {
            "sample": {
                "calc_examples": 300,
                "holdout_eval_count": 20,
                "encyclopedia_repeat": 1,
                "craft_repeat": 1,
                "max_wiki_pages": 0,
            }
        },
        "calc_generator": {"mvp_ratio": 0.30, "multistage_ratio": 0.25, "val_ratio": 0.10, "seed": 11},
        "dataset": {"seed": 11, "val_ratio": 0.10},
        "training": {
            "init_from": str(init_ckpt),
            "seq_len": 128,
            "micro_batch_size": 2,
            "grad_accum_steps": 1,
            "target_epochs": 1.0,
            "learning_rate": 1.0e-4,
            "min_lr": 1.0e-5,
            "weight_decay": 0.1,
            "warmup_steps": 2,
            "max_steps": 3,
            "eval_interval": 3,
            "save_interval": 3,
            "checkpoint_dir": str(tmp_path / "ckpts"),
        },
    }
    cfg_path.write_text(yaml.safe_dump(cfg_payload), encoding="utf-8")

    stats = build_midtrain_dataset(cfg_path, mode="sample", use_wiki_api=False, tokenize=True, show_progress=False)
    assert stats["train_tokens"] > 512
    assert stats["val_tokens"] > 256

    summary = run_midtrain(config_path=cfg_path, device_override="cpu", smoke_test=True)
    assert summary["steps"] == 3
    assert np.isfinite(summary["final_train_loss"])
    assert (tmp_path / "ckpts" / "stage2_model.pt").is_file()
    assert (tmp_path / "ckpts" / "metrics.jsonl").is_file()


def test_midtrain_eval_parser_bucket_parity_and_ablation(tokenizer) -> None:
    """Verify [CALC] regex parsing, bucketed greedy parity vs batch=1, and Floor 6 ablation hooks."""
    canon = (
        "Mass summary: m_wet = 3.950 t, m_dry = 1.950 t, cost = 890.\n"
        "Thrust & Efficiency: thrust_asl = 14.78 kN, thrust_vac = 60.00 kN, Isp_vac = 345.0 s.\n"
        "Performance on Kerbin: TWR_asl = 0.38, TWR_vac = 1.55, G_max = 3.14, dV_vac = 2388 m/s."
    )
    compact = (
        "-> m_wet=3.950t, m_dry=1.950t, cost=890, thrust_asl=14.78kN, thrust_vac=60.00kN, "
        "Isp_vac=345.0s, TWR_asl=0.38, TWR_vac=1.55, G_max=3.14, dV_vac=2388m/s."
    )
    for txt in (canon, compact):
        p = parse_calc_output(txt)
        assert p["m_wet"] == pytest.approx(3.95)
        assert p["m_dry"] == pytest.approx(1.95)
        assert p["cost"] == pytest.approx(890.0)
        assert p["twr_asl"] == pytest.approx(0.38)
        assert p["g_max"] == pytest.approx(3.14)
        assert p["dv_vac"] == pytest.approx(2388.0)

    cfg = RocketModelConfig(
        vocab_size=tokenizer.get_vocab_size(),
        d_model=768,
        num_layers=8,
        num_heads=12,
        d_head=64,
        d_ff=1024,
        max_seq_len=128,
    )
    model = RocketTransformer(cfg, tokenizer=tokenizer).eval()
    prompts = [
        "<s> Stage assembly: PAYLOAD_1.2T + TANK_FLT400 + ENG_TERRIER [CALC]",
        "<s> Stage assembly: PAYLOAD_2.0T + TANK_FLT800 + ENG_SWIVEL [CALC]",
        "<s> Stage assembly: DECOUPLER + TANK_FLT800 + ENG_SWIVEL + FINS_BASIC + SYM_X4 [CALC]",
    ]
    batched = greedy_decode_batch(model, tokenizer, prompts, torch.device("cpu"), max_new_tokens=12)
    single = [
        greedy_decode_batch(model, tokenizer, [p], torch.device("cpu"), max_new_tokens=12)[0]
        for p in prompts
    ]
    assert batched == single

    ids = torch.tensor([tokenizer.encode(prompts[0]).ids], dtype=torch.long)
    with torch.no_grad():
        normal_h = model(ids)["hidden_states"][0, -1, STAGE_SUM_START_DIM:PASSPORT_END_DIM]

    for mode in ("zero", "corrupt"):
        hook = _register_floor6_ablation_hook(model, mode)
        assert hook is not None
        try:
            with torch.no_grad():
                mod_h = model(ids)["hidden_states"][0, -1, STAGE_SUM_START_DIM:PASSPORT_END_DIM]
        finally:
            hook.remove()
        if mode == "zero":
            assert torch.allclose(mod_h, torch.zeros_like(mod_h))
        else:
            assert not torch.allclose(mod_h, normal_h)

    # Confirm hook removed cleanly
    with torch.no_grad():
        restored_h = model(ids)["hidden_states"][0, -1, STAGE_SUM_START_DIM:PASSPORT_END_DIM]
    assert torch.allclose(restored_h, normal_h)

    # Smoke check evaluate_calc_accuracy structure & stratified selection
    _, _, holdout, _ = generate_synthetic_calc_dataset(400, holdout_eval_count=20, seed=5)
    strat_cases = _build_stage_eval_cases(holdout, max_samples=8)
    assert len({c["category"] for c in strat_cases}) >= 3
    report = evaluate_calc_accuracy(
        model, tokenizer, holdout, torch.device("cpu"), ablation_mode="none", max_samples=4, max_new_tokens=8
    )
    assert report["cases_evaluated"] >= 4
    assert "fields" in report
