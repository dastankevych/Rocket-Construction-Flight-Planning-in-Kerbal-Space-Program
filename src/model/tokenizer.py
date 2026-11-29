"""Custom 8K Byte-Level BPE tokenizer with indivisible KSP part, symmetry, payload, and control tokens."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import yaml
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

from simulator.constants import (
    ERROR_CODES,
    STRUCTURAL_SPECIAL_TOKENS,
    SYMMETRY_TOKENS,
)
from simulator.parts import ALL_PART_TOKENS, PAYLOAD_TOKENS

CORE_SPECIAL_TOKENS: tuple[str, ...] = ("<pad>", "<s>", "</s>", "<unk>")


def get_domain_atomic_tokens() -> list[str]:
    """Return ordered, deduplicated domain/structural tokens encoded as indivisible single IDs."""
    ordered: list[str] = []
    seen: set[str] = set(CORE_SPECIAL_TOKENS)
    for tok in (
        *STRUCTURAL_SPECIAL_TOKENS,
        *SYMMETRY_TOKENS.keys(),
        *ERROR_CODES,
        *ALL_PART_TOKENS,
        *PAYLOAD_TOKENS,
    ):
        if tok not in seen:
            seen.add(tok)
            ordered.append(tok)
    return ordered


def get_all_special_tokens() -> list[str]:
    """Return full deterministic list of core special tokens + domain atomic tokens."""
    return [*CORE_SPECIAL_TOKENS, *get_domain_atomic_tokens()]


def build_and_train_tokenizer(
    corpus_files: Sequence[Path | str],
    output_path: Path | str,
    vocab_size: int = 8192,
    min_frequency: int = 2,
) -> Tokenizer:
    """Train a Byte-Level BPE tokenizer on physics & KSP terms and save to JSON."""
    resolved_files: list[str] = []
    for p in corpus_files:
        path = Path(p)
        if not path.is_file() or path.stat().st_size == 0:
            raise FileNotFoundError(f"Tokenizer training file missing or empty: {path}")
        resolved_files.append(str(path))

    all_specials = get_all_special_tokens()
    core_set = set(CORE_SPECIAL_TOKENS)

    tokenizer = Tokenizer(models.BPE(unk_token="<unk>"))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()

    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        special_tokens=all_specials,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        min_frequency=min_frequency,
        show_progress=True,
    )
    tokenizer.train(files=resolved_files, trainer=trainer)

    # Mark only CORE_SPECIAL_TOKENS as special=True so decode(skip_special_tokens=True)
    # preserves <rocket>, <flight_plan>, part names, SYM_X*, and PAYLOAD_* tokens.
    tok_json = json.loads(tokenizer.to_str())
    for item in tok_json.get("added_tokens", []):
        item["special"] = item["content"] in core_set
    tokenizer = Tokenizer.from_str(json.dumps(tok_json))

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    tokenizer.save(str(out))
    return tokenizer


def load_tokenizer(path: Path | str) -> Tokenizer:
    """Load a trained HuggingFace `tokenizers.Tokenizer` from disk."""
    return Tokenizer.from_file(str(path))


def verify_tokenizer(
    tokenizer_or_path: Tokenizer | Path | str,
    expected_vocab_size: int = 8192,
) -> dict[str, Any]:
    """Verify vocab size, single-token encoding of all atomic tokens, and round-trip decode."""
    tok = (
        tokenizer_or_path
        if isinstance(tokenizer_or_path, Tokenizer)
        else load_tokenizer(tokenizer_or_path)
    )

    actual_vocab_size = tok.get_vocab_size()
    if actual_vocab_size != expected_vocab_size:
        raise AssertionError(
            f"Expected vocab_size={expected_vocab_size}, got {actual_vocab_size}"
        )

    all_specials = get_all_special_tokens()
    for token_str in all_specials:
        tid = tok.token_to_id(token_str)
        if tid is None:
            raise AssertionError(f"Missing token in vocab: {token_str!r}")
        enc_ids = tok.encode(token_str).ids
        if enc_ids != [tid]:
            raise AssertionError(
                f"Token {token_str!r} did not encode to single ID [{tid}], got {enc_ids}"
            )

    probe_samples = [
        '<mission>{"payload": {"mass_t": 1.2}}</mission>',
        '<rocket>{"stages_top_down": [{"parts": ["DECOUPLER", "TANK_FLT800", "ENG_SWIVEL", "FINS_BASIC", "SYM_X4"]}]}</rocket>',
        "Stage 2: PAYLOAD_1.2T + TANK_FLT400 + ENG_TERRIER [CALC] -> ERR_DV_SHORT [BACKTRACK]",
        "A rocket achieves delta-v = 3400 m/s according to Tsiolkovsky's equation.",
    ]
    for sample in probe_samples:
        ids = tok.encode(sample).ids
        decoded = tok.decode(ids, skip_special_tokens=True)
        if decoded != sample:
            raise AssertionError(f"Round-trip mismatch:\n  expected: {sample!r}\n  got:      {decoded!r}")

    return {
        "vocab_size": actual_vocab_size,
        "atomic_token_count": len(all_specials),
        "core_special_count": len(CORE_SPECIAL_TOKENS),
        "domain_atomic_count": len(get_domain_atomic_tokens()),
        "verified": True,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and verify 8K BPE tokenizer for KSP Rocket Designer.")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/stage1_pretrain.yaml"),
        help="Path to stage1_pretrain.yaml",
    )
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    out_cfg = cfg["output"]
    tok_cfg = cfg["tokenizer"]
    dataset_dir = Path(out_cfg["dataset_dir"])
    corpus_files = [
        dataset_dir / out_cfg["physics_sample_file"],
        dataset_dir / out_cfg["ksp_terms_file"],
    ]
    tok_path = Path(out_cfg["tokenizer_path"])

    tok = build_and_train_tokenizer(
        corpus_files=corpus_files,
        output_path=tok_path,
        vocab_size=int(tok_cfg["vocab_size"]),
        min_frequency=int(tok_cfg["min_frequency"]),
    )
    report = verify_tokenizer(tok, expected_vocab_size=int(tok_cfg["vocab_size"]))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
