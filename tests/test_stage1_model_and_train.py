"""Tests for Stage 1 RocketTransformer, frozen physics Floors 5 & 6, gradient locks, and pretrain trainer."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from model.config import RocketModelConfig
from model.tokenizer import load_tokenizer
from model.transformer import RocketTransformer
from simulator.constants import (
    CALC_OUT_START_DIM,
    PART_PASSPORT_END_DIM,
    PART_PASSPORT_START_DIM,
    PASSPORT_END_DIM,
    PASSPORT_SCALES,
    PASSPORT_START_DIM,
    STAGE_SUM_END_DIM,
    STAGE_SUM_START_DIM,
)
from simulator.parts import get_part_passport_vector, parse_stage_tokens
from train.pretrain import (
    MemmapTokenDataset,
    build_optimizer,
    compute_cosine_lr,
    save_checkpoint,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
TOKENIZER_PATH = REPO_ROOT / "artifacts" / "tokenizers" / "ksp_tokenizer_8k.json"


@pytest.fixture(scope="module")
def tokenizer():
    assert TOKENIZER_PATH.is_file(), f"Missing trained tokenizer at {TOKENIZER_PATH}"
    return load_tokenizer(TOKENIZER_PATH)


def test_rocket_model_parameter_counts_and_freezing(tokenizer) -> None:
    cfg = RocketModelConfig(vocab_size=tokenizer.get_vocab_size())
    model = RocketTransformer(cfg, tokenizer=tokenizer)
    counts = model.count_parameters()

    assert counts["total"] > 70_000_000
    assert counts["trainable"] > 70_000_000
    assert counts["frozen"] > 0
    assert model.embed_tokens.weight is model.lm_head.weight

    for idx, layer in enumerate(model.layers):
        is_physics_floor = idx in (4, 5)
        for p in layer.parameters():
            assert p.requires_grad is (not is_physics_floor)


def test_passport_injection_and_gradient_locks(tokenizer) -> None:
    cfg = RocketModelConfig(vocab_size=tokenizer.get_vocab_size(), max_seq_len=64)
    model = RocketTransformer(cfg, tokenizer=tokenizer)
    model.train()

    # Check part and payload passport values in embedding table
    for tok in ("TANK_FLT800", "ENG_SWIVEL", "FINS_BASIC", "PAYLOAD_1.2T"):
        tid = tokenizer.token_to_id(tok)
        expected = torch.tensor(get_part_passport_vector(tok), dtype=torch.float32)
        actual = model.embed_tokens.weight[tid, PART_PASSPORT_START_DIM:PART_PASSPORT_END_DIM].detach()
        assert torch.allclose(actual, expected, atol=1e-5)
        assert torch.allclose(
            model.embed_tokens.weight[tid, STAGE_SUM_START_DIM:PASSPORT_END_DIM].detach(),
            torch.zeros(9),
        )

    # Non-part token must be zeroed across all 16 passport slots (752..767)
    calc_id = tokenizer.token_to_id("[CALC]")
    assert torch.allclose(
        model.embed_tokens.weight[calc_id, PASSPORT_START_DIM:PASSPORT_END_DIM].detach(),
        torch.zeros(16),
    )

    # Run forward + backward and verify passport gradients remain strictly zero
    text = "<s> PAYLOAD_1.2T + TANK_FLT400 + ENG_TERRIER [CALC] </s>"
    ids = torch.tensor([tokenizer.encode(text).ids], dtype=torch.long)
    out = model(input_ids=ids, labels=ids)
    out["loss"].backward()

    grad = model.embed_tokens.weight.grad
    assert grad is not None
    assert torch.allclose(grad[:, PASSPORT_START_DIM:PASSPORT_END_DIM], torch.zeros_like(grad[:, PASSPORT_START_DIM:PASSPORT_END_DIM]))
    assert grad[:, :PASSPORT_START_DIM].abs().sum().item() > 0.0

    for idx in (4, 5):
        for p in model.layers[idx].parameters():
            assert p.grad is None


def test_frozen_floors_5_and_6_exact_physics_with_symmetry(tokenizer) -> None:
    cfg = RocketModelConfig(vocab_size=tokenizer.get_vocab_size(), max_seq_len=128)
    model = RocketTransformer(cfg, tokenizer=tokenizer)
    model.eval()

    stage2_tokens = ["PAYLOAD_1.2T", "TANK_FLT400", "ENG_TERRIER"]
    stage1_tokens = ["DECOUPLER", "TANK_FLT800", "ENG_SWIVEL", "FINS_BASIC", "SYM_X4"]

    prompt = (
        "<s> PAYLOAD_1.2T + TANK_FLT400 + ENG_TERRIER [CALC] "
        "[STAGE_SEP] DECOUPLER + TANK_FLT800 + ENG_SWIVEL + FINS_BASIC + SYM_X4 [CALC] </s>"
    )
    ids_list = tokenizer.encode(prompt).ids
    calc_id = tokenizer.token_to_id("[CALC]")
    calc_positions = [i for i, tid in enumerate(ids_list) if tid == calc_id]
    assert len(calc_positions) == 2

    with torch.no_grad():
        out = model(input_ids=torch.tensor([ids_list], dtype=torch.long))
    hidden = out["hidden_states"][0]

    for pos, stage_toks in zip(calc_positions, (stage2_tokens, stage1_tokens), strict=True):
        expected = parse_stage_tokens(stage_toks)
        sums_slice = hidden[pos, STAGE_SUM_START_DIM:STAGE_SUM_END_DIM]
        calc_slice = hidden[pos, CALC_OUT_START_DIM:PASSPORT_END_DIM]

        expected_sums = torch.tensor(
            [
                expected.m_wet / PASSPORT_SCALES["m_wet"],
                expected.m_dry / PASSPORT_SCALES["m_dry"],
                expected.thrust_asl / PASSPORT_SCALES["thrust_asl"],
                expected.thrust_vac / PASSPORT_SCALES["thrust_vac"],
                expected.isp_vac / PASSPORT_SCALES["isp_vac"],
                expected.cost / PASSPORT_SCALES["cost"],
            ],
            dtype=torch.float32,
        )
        expected_calc = torch.tensor(
            [
                expected.twr_asl / PASSPORT_SCALES["twr"],
                expected.dv_vac / PASSPORT_SCALES["dv_vac"],
                expected.g_max / PASSPORT_SCALES["g_max"],
            ],
            dtype=torch.float32,
        )
        assert torch.allclose(sums_slice, expected_sums, atol=1e-4)
        assert torch.allclose(calc_slice, expected_calc, atol=1e-3)

    # Also verify SRB_HAMMER + SYM_X2 inside JSON formatting keeps Isp_vac = 195s
    srb_json = '<rocket>{"parts": ["DECOUPLER", "TANK_FLT800", "SRB_HAMMER", "SYM_X2"]}[CALC]</rocket>'
    srb_ids = tokenizer.encode(srb_json).ids
    srb_calc_pos = srb_ids.index(calc_id)
    with torch.no_grad():
        srb_hidden = model(input_ids=torch.tensor([srb_ids], dtype=torch.long))["hidden_states"][0]
    srb_expected = parse_stage_tokens(["DECOUPLER", "TANK_FLT800", "SRB_HAMMER", "SYM_X2"])
    assert srb_hidden[srb_calc_pos, STAGE_SUM_START_DIM + 4].item() * 400.0 == pytest.approx(
        srb_expected.isp_vac, abs=1e-2
    )
    assert srb_hidden[srb_calc_pos, CALC_OUT_START_DIM + 1].item() * 1000.0 == pytest.approx(
        srb_expected.dv_vac, abs=0.5
    )


def test_memmap_dataset_cosine_lr_and_checkpoint_roundtrip(tmp_path: Path, tokenizer) -> None:
    bin_path = tmp_path / "toy_train.bin"
    tokens = np.arange(512, dtype=np.uint16) % tokenizer.get_vocab_size()
    tokens.tofile(bin_path)

    ds = MemmapTokenDataset(bin_path, seq_len=64)
    assert len(ds) == 8
    sample = ds[0]
    assert sample.shape == (64,)
    assert sample.dtype == torch.int64

    assert compute_cosine_lr(0, warmup_steps=10, max_steps=100, max_lr=3e-4, min_lr=3e-5) == pytest.approx(3e-5)
    assert compute_cosine_lr(9, warmup_steps=10, max_steps=100, max_lr=3e-4, min_lr=3e-5) == pytest.approx(3e-4)
    assert compute_cosine_lr(100, warmup_steps=10, max_steps=100, max_lr=3e-4, min_lr=3e-5) == pytest.approx(3e-5)

    # Small config checkpoint round-trip
    small_cfg = RocketModelConfig(
        vocab_size=tokenizer.get_vocab_size(),
        d_model=768,
        num_layers=8,
        num_heads=12,
        d_head=64,
        d_ff=1024,
        max_seq_len=128,
    )
    model = RocketTransformer(small_cfg, tokenizer=tokenizer)
    opt = build_optimizer(model, learning_rate=1e-4, weight_decay=0.1)
    ckpt = save_checkpoint(
        checkpoint_dir=tmp_path / "ckpts",
        model=model,
        optimizer=opt,
        step=5,
        val_loss=4.2,
        model_config=small_cfg,
    )
    assert ckpt.is_file()
    loaded = torch.load(ckpt, map_location="cpu", weights_only=False)
    assert loaded["step"] == 5
    assert loaded["val_loss"] == pytest.approx(4.2)
    assert json.dumps(loaded["model_config"])


def test_optimizer_step_preserves_exact_passports(tokenizer) -> None:
    cfg = RocketModelConfig(
        vocab_size=tokenizer.get_vocab_size(),
        d_model=768,
        num_layers=8,
        num_heads=12,
        d_head=64,
        d_ff=1024,
        max_seq_len=64,
    )
    model = RocketTransformer(cfg, tokenizer=tokenizer)
    model.train()

    passport_before = model.embed_tokens.weight[:, PASSPORT_START_DIM:PASSPORT_END_DIM].detach().clone()
    trainable_before = model.embed_tokens.weight[:, :PASSPORT_START_DIM].detach().clone()

    opt = build_optimizer(model, learning_rate=1e-2, weight_decay=0.1)
    probe_text = "<s> DECOUPLER + TANK_FLT800 + ENG_SWIVEL + FINS_BASIC + SYM_X4 [CALC] </s>"
    ids = torch.tensor([tokenizer.encode(probe_text).ids], dtype=torch.long)

    for _ in range(5):
        opt.zero_grad(set_to_none=True)
        loss = model(input_ids=ids, labels=ids)["loss"]
        loss.backward()
        opt.step()

    passport_after = model.embed_tokens.weight[:, PASSPORT_START_DIM:PASSPORT_END_DIM].detach()
    trainable_after = model.embed_tokens.weight[:, :PASSPORT_START_DIM].detach()
    assert torch.equal(passport_after, passport_before)
    assert not torch.equal(trainable_after, trainable_before)

    model.eval()
    calc_pos = ids[0].tolist().index(tokenizer.token_to_id("[CALC]"))
    with torch.no_grad():
        calc_slice = model(input_ids=ids)["hidden_states"][0, calc_pos, CALC_OUT_START_DIM:PASSPORT_END_DIM]
    expected = parse_stage_tokens(["DECOUPLER", "TANK_FLT800", "ENG_SWIVEL", "FINS_BASIC", "SYM_X4"])
    assert calc_slice[0].item() * PASSPORT_SCALES["twr"] == pytest.approx(expected.twr_asl, abs=1e-3)
    assert calc_slice[1].item() * PASSPORT_SCALES["dv_vac"] == pytest.approx(expected.dv_vac, abs=0.5)
    assert calc_slice[2].item() * PASSPORT_SCALES["g_max"] == pytest.approx(expected.g_max, abs=1e-3)
