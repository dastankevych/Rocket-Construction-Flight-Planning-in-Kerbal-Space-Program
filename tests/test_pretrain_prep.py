"""Tests for Stage 1 Pretrain preparation: parts/symmetry/passports, pretrain dataset, and 8K tokenizer."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from data.pretrain_dataset import (
    clean_document_text,
    compile_keyword_pattern,
    generate_ksp_terms_corpus,
    passes_text_filter,
    text_sha1,
)
from model.tokenizer import (
    CORE_SPECIAL_TOKENS,
    get_all_special_tokens,
    load_tokenizer,
    verify_tokenizer,
)
from simulator.constants import (
    CALC_OUT_END_DIM,
    CALC_OUT_START_DIM,
    D_MODEL,
    ERROR_CODES,
    KERBIN_CONSTANTS,
    PART_PASSPORT_END_DIM,
    PART_PASSPORT_START_DIM,
    PASSPORT_END_DIM,
    PASSPORT_START_DIM,
    STAGE_SUM_END_DIM,
    STAGE_SUM_START_DIM,
    SYMMETRY_TOKENS,
)
from simulator.parts import (
    ALL_PART_TOKENS,
    KSP_PARTS_CATALOG,
    PAYLOAD_TOKENS,
    get_part_passport_vector,
    get_payload_token,
    parse_stage_tokens,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
PRETRAIN_DIR = REPO_ROOT / "artifacts" / "datasets" / "pretrain"
TOKENIZER_PATH = REPO_ROOT / "artifacts" / "tokenizers" / "ksp_tokenizer_8k.json"


def test_passport_slot_geometry() -> None:
    assert D_MODEL == 768
    assert PASSPORT_START_DIM == 752
    assert PASSPORT_END_DIM == 768
    assert PASSPORT_END_DIM - PASSPORT_START_DIM == 16
    assert PART_PASSPORT_END_DIM - PART_PASSPORT_START_DIM == 7
    assert STAGE_SUM_START_DIM == PART_PASSPORT_END_DIM
    assert STAGE_SUM_END_DIM - STAGE_SUM_START_DIM == 6
    assert CALC_OUT_START_DIM == STAGE_SUM_END_DIM
    assert CALC_OUT_END_DIM - CALC_OUT_START_DIM == 3
    assert CALC_OUT_END_DIM == PASSPORT_END_DIM


def test_parts_catalog_symmetry_and_payload_integrity() -> None:
    assert len(KSP_PARTS_CATALOG) == 19
    for token, spec in KSP_PARTS_CATALOG.items():
        assert "_x" not in token.lower(), f"Multiplicity must not be baked into part token: {token}"
        assert spec.m_wet >= spec.m_dry > 0.0
        assert spec.cost > 0
        vec = get_part_passport_vector(token)
        assert len(vec) == 7
        assert all(0.0 <= v <= 10.0 for v in vec)
        if spec.category != "fuel_tank" and spec.thrust_vac == 0.0:
            assert spec.m_wet == spec.m_dry
            assert spec.thrust_asl == 0.0
            assert spec.isp_asl == 0.0
            assert spec.isp_vac == 0.0

    assert SYMMETRY_TOKENS == {
        "SYM_X1": 1,
        "SYM_X2": 2,
        "SYM_X3": 3,
        "SYM_X4": 4,
        "SYM_X6": 6,
        "SYM_X8": 8,
    }
    assert len(PAYLOAD_TOKENS) == 100
    assert PAYLOAD_TOKENS[0] == "PAYLOAD_0.1T"
    assert PAYLOAD_TOKENS[-1] == "PAYLOAD_10.0T"
    assert get_payload_token(1.24) == "PAYLOAD_1.2T"
    assert get_payload_token(1.26) == "PAYLOAD_1.3T"

    pvec = get_part_passport_vector("PAYLOAD_1.2T")
    assert pvec == pytest.approx([0.12, 0.12, 0.0, 0.0, 0.0, 0.0, 0.0])


def test_parse_stage_tokens_with_symmetry_modifiers() -> None:
    # Symmetric fins: 1.2t payload + FLT800 (4.5/0.5, 800) + SWIVEL (1.5, 167.97/215, 250/320, 1200) + 4x FINS_BASIC (0.04, 100)
    summary = parse_stage_tokens(["PAYLOAD_1.2T", "TANK_FLT800", "ENG_SWIVEL", "FINS_BASIC", "SYM_X4"])
    expected_m_wet = 1.2 + 4.5 + 1.5 + 4 * 0.01
    expected_m_dry = 1.2 + 0.5 + 1.5 + 4 * 0.01
    assert summary.m_wet == pytest.approx(expected_m_wet, rel=1e-6)
    assert summary.m_dry == pytest.approx(expected_m_dry, rel=1e-6)
    assert summary.cost == 800 + 1200 + 4 * 25
    assert summary.thrust_asl == pytest.approx(167.97)
    assert summary.thrust_vac == pytest.approx(215.0)
    assert summary.isp_vac == pytest.approx(320.0)
    assert summary.fin_count == 4
    assert summary.has_symmetric_fins is True
    assert summary.twr_asl == pytest.approx(167.97 / (expected_m_wet * KERBIN_CONSTANTS["G0"]), rel=1e-3)
    assert summary.dv_vac == pytest.approx(
        320.0 * KERBIN_CONSTANTS["G0"] * math.log(expected_m_wet / expected_m_dry), abs=0.2
    )

    # Asymmetric fins (SYM_X2) -> fin_count == 2, has_symmetric_fins == False
    asym = parse_stage_tokens(["TANK_FLT400", "ENG_SWIVEL", "FINS_BASIC", "SYM_X2"])
    assert asym.fin_count == 2
    assert asym.has_symmetric_fins is False

    # Paired radial SRBs: mass, thrust, cost double; Isp stays 195s
    srb2 = parse_stage_tokens(["DECOUPLER", "SRB_HAMMER", "SYM_X2"])
    assert srb2.m_wet == pytest.approx(0.04 + 2 * 3.5625)
    assert srb2.m_dry == pytest.approx(0.04 + 2 * 0.75)
    assert srb2.thrust_asl == pytest.approx(2 * 197.9)
    assert srb2.thrust_vac == pytest.approx(2 * 227.0)
    assert srb2.isp_vac == pytest.approx(195.0)
    assert srb2.cost == 200 + 2 * 400
    assert srb2.has_decoupler is True

    with pytest.raises(ValueError):
        parse_stage_tokens([])
    with pytest.raises(ValueError):
        parse_stage_tokens(["SYM_X4", "FINS_BASIC"])
    with pytest.raises(ValueError):
        parse_stage_tokens(["FINS_BASIC", "SYM_X2", "SYM_X4"])
    with pytest.raises(KeyError):
        parse_stage_tokens(["NON_EXISTENT_PART"])


def test_pretrain_filters_and_ksp_terms_generator(tmp_path: Path) -> None:
    pattern = compile_keyword_pattern(["physics", "rocket", "thrust", "delta-v", "gravity", "orbital"])

    good_text = clean_document_text(
        "A rocket achieves orbital velocity by generating thrust against gravity. "
        "According to the Tsiolkovsky equation, delta-v scales with specific impulse and mass ratio. "
        "In classical physics, momentum conservation explains propulsion in vacuum and atmosphere."
    )
    assert passes_text_filter(good_text, pattern=pattern, min_keyword_hits=2, min_chars=100)

    off_topic = (
        "Today we baked sourdough bread in a warm kitchen using flour, water, salt, and starter. "
        "After letting the dough ferment overnight, the crust turned golden brown in the oven."
    )
    assert not passes_text_filter(off_topic, pattern=pattern, min_keyword_hits=2, min_chars=50)
    assert not passes_text_filter("rocket physics", pattern=pattern, min_keyword_hits=2, min_chars=100)

    ksp_file = tmp_path / "ksp_terms.txt"
    sections = generate_ksp_terms_corpus(ksp_file)
    content = ksp_file.read_text(encoding="utf-8")
    assert len(sections) > 20
    for tok in (*ALL_PART_TOKENS, *SYMMETRY_TOKENS.keys(), *ERROR_CODES, "PAYLOAD_1.2T", "[CALC]"):
        assert tok in content


def test_generated_pretrain_artifacts_exist_and_are_valid() -> None:
    train_path = PRETRAIN_DIR / "pretrain_train.jsonl"
    val_path = PRETRAIN_DIR / "pretrain_val.jsonl"
    physics_sample = PRETRAIN_DIR / "physics_sample.txt"
    ksp_terms = PRETRAIN_DIR / "ksp_terms.txt"
    stats_path = PRETRAIN_DIR / "dataset_stats.json"

    for p in (train_path, val_path, physics_sample, ksp_terms, stats_path):
        assert p.is_file() and p.stat().st_size > 0, f"Missing or empty artifact: {p}"

    stats = json.loads(stats_path.read_text(encoding="utf-8"))
    assert stats["train_docs"] > 0
    assert stats["val_docs"] > 0
    assert stats["physics_sample_bytes"] > 100_000

    train_hf_hashes: set[str] = set()
    with open(train_path, "r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            assert isinstance(row["text"], str) and len(row["text"]) > 20
            assert row["source"] in {"fineweb_edu", "wikipedia", "open_web_math", "ksp_terms"}
            if row["source"] != "ksp_terms":
                train_hf_hashes.add(text_sha1(row["text"]))

    with open(val_path, "r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            assert isinstance(row["text"], str) and len(row["text"]) > 20
            if row["source"] != "ksp_terms":
                assert text_sha1(row["text"]) not in train_hf_hashes


def test_trained_tokenizer_8k_and_atomic_tokens() -> None:
    assert TOKENIZER_PATH.is_file(), f"Missing trained tokenizer at {TOKENIZER_PATH}"
    report = verify_tokenizer(TOKENIZER_PATH, expected_vocab_size=8192)
    assert report["verified"] is True
    assert report["vocab_size"] == 8192
    assert report["atomic_token_count"] == len(get_all_special_tokens())

    tok = load_tokenizer(TOKENIZER_PATH)
    # Check core special tokens are stripped on skip_special_tokens=True while parts/tags remain
    sample = '<rocket>{"parts": ["DECOUPLER", "TANK_FLT800", "ENG_SWIVEL", "FINS_BASIC", "SYM_X4"]}</rocket>'
    wrapped = f"<s>{sample}</s>"
    ids = tok.encode(wrapped).ids
    assert ids[0] == tok.token_to_id("<s>")
    assert ids[-1] == tok.token_to_id("</s>")
    assert tok.decode(ids, skip_special_tokens=True) == sample
    for core in CORE_SPECIAL_TOKENS:
        assert tok.token_to_id(core) is not None
