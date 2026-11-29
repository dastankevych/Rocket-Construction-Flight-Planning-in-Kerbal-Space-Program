"""Stage 1 Pretrain dataset preparation: KSP domain terms, Parquet row-group streaming, and uint16 packing."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import random
import re
import time
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
import yaml
from datasets import load_dataset
from huggingface_hub import HfFileSystem
from tokenizers import Tokenizer
from tqdm import tqdm

from simulator.constants import (
    ERROR_CODES,
    KERBIN_CONSTANTS,
    RETIRED_ERROR_CODES,
    STRUCTURAL_SPECIAL_TOKENS,
    SYMMETRY_TOKENS,
)
from simulator.parts import (
    KSP_PARTS_CATALOG,
    PAYLOAD_CATALOG,
    get_payload_token,
    parse_stage_tokens,
)


@dataclass(frozen=True)
class SourceFilterConfig:
    """Configuration for filtering a single HuggingFace source."""

    key: str
    dataset_name: str
    config_name: str | None
    split: str
    text_field: str
    title_field: str | None
    keywords: tuple[str, ...]
    min_keyword_hits: int
    target_docs: int
    max_scan: int
    target_bytes: int | None = None
    parquet_files: tuple[str, ...] = ()
    parquet_glob: str | None = None
    anchor_keywords: tuple[str, ...] = ()
    exclude_keywords: tuple[str, ...] = ()


BOILERPLATE_PATTERN: re.Pattern[str] = re.compile(
    r"(?:you are not permitted to download"
    r"|printer-friendly format"
    r"|all questions"
    r"|questions with no upvoted"
    r"|difference between revisions"
    r"|cookie policy"
    r"|subscribe to our newsletter"
    r"|curriculum vitae"
    r"|sign up or log in)",
    flags=re.IGNORECASE,
)


def compile_keyword_pattern(keywords: Iterable[str]) -> re.Pattern[str]:
    """Compile a case-insensitive word-boundary regex for fast multi-keyword matching."""
    escaped = [re.escape(kw.strip()) for kw in keywords if kw.strip()]
    if not escaped:
        return re.compile(r"(?!x)x")
    return re.compile(r"\b(?:" + "|".join(escaped) + r")\b", flags=re.IGNORECASE)


def clean_document_text(text: str) -> str:
    """Normalize whitespace and strip NUL/control characters while preserving paragraphs."""
    cleaned = text.replace("\r\n", "\n").replace("\r", "\n").replace("\x00", "")
    cleaned = re.sub(r"[ \t]+", " ", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def passes_text_filter(
    text: str,
    pattern: re.Pattern[str],
    min_keyword_hits: int,
    min_chars: int = 250,
    max_chars: int = 25_000,
    title: str | None = None,
    anchor_pattern: re.Pattern[str] | None = None,
    exclude_pattern: re.Pattern[str] | None = None,
) -> bool:
    """Check length bounds, ASCII legibility, boilerplate/noise rejection, and keyword hits."""
    if not text:
        return False
    n = len(text)
    if n < min_chars or n > max_chars:
        return False

    ascii_chars = sum(1 for ch in text[:2000] if 32 <= ord(ch) < 127 or ch in "\n\t")
    if ascii_chars / min(n, 2000) < 0.85:
        return False

    if text.count("||") >= 3 or BOILERPLATE_PATTERN.search(text) is not None:
        return False

    search_blob = f"{title}\n{text}" if title else text
    if exclude_pattern is not None and exclude_pattern.search(search_blob) is not None:
        return False
    if anchor_pattern is not None and anchor_pattern.search(search_blob) is None:
        return False

    hits: set[str] = set()
    for match in pattern.finditer(search_blob):
        hits.add(match.group(0).lower())
        if len(hits) >= min_keyword_hits:
            return True
    return False


def text_sha1(text: str) -> str:
    """Compute canonical deduplication digest for a cleaned document."""
    normalized = re.sub(r"\s+", " ", text).strip().lower()
    return hashlib.sha1(normalized.encode("utf-8")).hexdigest()


def generate_ksp_terms_sections() -> list[str]:
    """Build deterministic domain text sections for KSP constants, parts, symmetry, and [CALC]."""
    sections: list[str] = []

    kc = KERBIN_CONSTANTS
    sections.append(
        "\n".join(
            [
                "Kerbin Orbital Mechanics & Physical Constants Reference",
                f"Planet Kerbin radius R_KERBIN_M = {kc['R_KERBIN_M']:.1f} m, gravitational parameter MU = {kc['MU_M3_S2']:.4e} m^3/s^2, standard gravity g0 = {kc['G0']:.2f} m/s^2.",
                f"Atmospheric boundary ATM_HEIGHT_M = {kc['ATM_HEIGHT_M']:.1f} m, sea-level density RHO_0 = {kc['RHO_0']:.3f} kg/m^3, scale height = {kc['SCALE_HEIGHT_M']:.1f} m.",
                f"Equatorial surface rotation speed = {kc['ROTATION_SPEED_MS']:.2f} m/s (eastward launch heading 90 deg gain).",
                f"Low Kerbin Orbit (80 km) circular velocity = {kc['ORBIT_VEL_80K_MS']:.1f} m/s, minimum safe periapsis = {kc['MIN_SAFE_PE_M']:.1f} m.",
                "Typical vacuum delta-v budget to LKO (75-100 km, 0 deg inclination): ~3400 m/s. Polar orbit (90 deg inclination): ~3600 m/s.",
                "Tsiolkovsky rocket equation: dV = Isp * g0 * ln(m_wet / m_dry). Thrust-to-weight ratio: TWR = F / (m_wet * g0). Peak acceleration: G_max = F / (m_dry * g0).",
                "Dynamic pressure in atmosphere: Q = 0.5 * rho * v^2, where rho(h) = RHO_0 * exp(-h / SCALE_HEIGHT_M).",
                "3D Launch azimuth for target inclination inc_deg from equatorial launchpad: launch_azimuth_deg = arcsin(cos(inc_deg)).",
            ]
        )
    )

    sections.append(
        "Structural Protocol Tokens: "
        + " ".join(STRUCTURAL_SPECIAL_TOKENS)
        + "\nFailure & Diagnostic Error Codes: "
        + " ".join(c for c in ERROR_CODES if c not in RETIRED_ERROR_CODES)
        + "\nSymmetry Modifiers (applied to preceding part token): "
        + " ".join(f"{tok}={mult}x" for tok, mult in SYMMETRY_TOKENS.items())
    )

    for part in KSP_PARTS_CATALOG.values():
        lines = [
            f"Part Token: {part.token} | Name: {part.display_name} | Category: {part.category}",
            f"Role: {part.role}.",
            f"Mass: m_wet = {part.m_wet:.4f} t, m_dry = {part.m_dry:.4f} t, propellant = {part.fuel_mass:.4f} t. Cost: {part.cost} funds.",
        ]
        if part.thrust_vac > 0.0:
            lines.append(
                f"Propulsion: thrust_asl = {part.thrust_asl:.2f} kN, thrust_vac = {part.thrust_vac:.2f} kN, "
                f"isp_asl = {part.isp_asl:.1f} s, isp_vac = {part.isp_vac:.1f} s, "
                f"gimbal_deg = {part.gimbal_deg:.1f} deg, throttleable = {part.throttleable}."
            )
        if part.drag_area > 0.0:
            lines.append(f"Aerodynamics: drag_area = {part.drag_area:.2f} m^2.")
        sections.append("\n".join(lines))

    sections.append(
        "Symmetry & Multiplicity Rules (SYM_X1, SYM_X2, SYM_X3, SYM_X4, SYM_X6, SYM_X8):\n"
        "Symmetry tokens always follow the part they multiply without changing Isp.\n"
        "Example symmetric fins: FINS_BASIC SYM_X4 gives 4 fins (m_wet = 0.04 t, cost = 100): "
        "the stack weathervanes into the airflow, preventing ERR_AERO_FLIP even at high Q.\n"
        "Example fin pair: FINS_BASIC SYM_X2 gives 2 fins (m_wet = 0.02 t, cost = 50) 180 deg "
        "apart: their roll torques cancel, but they stabilize only one plane.\n"
        "Example lone fin: FINS_BASIC without SYM_X* rolls the rocket at angle of attack; on a "
        "hard kick its torque beats the pod's wheel and causes ERR_ROLL_SPIN.\n"
        "Example radial boosters: SRB_HAMMER SYM_X2 doubles wet mass, dry mass, thrust, and cost "
        "while keeping Isp = 195 s."
    )

    payload_lines = [
        f"{tok}: payload mass m_wet = {spec.m_wet:.1f} t, m_dry = {spec.m_dry:.1f} t, thrust = 0.0 kN, isp = 0.0 s, cost = 0."
        for tok, spec in PAYLOAD_CATALOG.items()
    ]
    sections.append("Discretized Payload Tokens:\n" + "\n".join(payload_lines))

    sample_assemblies: list[list[str]] = [
        ["PAYLOAD_1.2T", "TANK_FLT400", "ENG_TERRIER"],
        ["PAYLOAD_1.2T", "TANK_FLT200", "ENG_TERRIER"],
        ["PAYLOAD_0.8T", "TANK_FLT200", "TANK_FLT100", "ENG_TERRIER", "REACTION_WHEEL"],
        ["DECOUPLER", "TANK_FLT800", "ENG_SWIVEL", "FINS_BASIC", "SYM_X4"],
        ["DECOUPLER", "TANK_FLT800", "TANK_FLT400", "ENG_RELIANT", "REACTION_WHEEL", "FINS_BASIC", "SYM_X4"],
        ["DECOUPLER", "TANK_FLT800", "SRB_HAMMER", "SYM_X2", "FINS_BASIC", "SYM_X4"],
        ["PAYLOAD_5.0T", "TANK_JUMBO64", "ENG_SKIPPER", "NOSECONE_AERO", "FINS_BASIC", "SYM_X4"],
        ["PAYLOAD_8.5T", "TANK_JUMBO64", "ENG_MAINSAIL", "SRB_THUMPER", "SYM_X2", "FINS_BASIC", "SYM_X4"],
        ["PAYLOAD_1.5T", "HEATSHIELD_1M", "PARACHUTE_MK16", "TANK_FLT400", "ENG_TERRIER"],
    ]
    for tokens in sample_assemblies:
        s = parse_stage_tokens(tokens)
        sections.append(
            "\n".join(
                [
                    f"Stage assembly: {' + '.join(tokens)} [CALC]",
                    f"Mass summary: m_wet = {s.m_wet:.4f} t, m_dry = {s.m_dry:.4f} t, cost = {s.cost}.",
                    f"Thrust & Efficiency: thrust_asl = {s.thrust_asl:.2f} kN, thrust_vac = {s.thrust_vac:.2f} kN, Isp_vac = {s.isp_vac:.1f} s.",
                    f"Performance on Kerbin: TWR_asl = {s.twr_asl:.2f}, TWR_vac = {s.twr_vac:.2f}, G_max = {s.g_max:.2f}, Tsiolkovsky_dV_vac = {s.dv_vac:.1f} m/s.",
                ]
            )
        )

    for tenths in range(5, 101, 5):
        ptok = get_payload_token(tenths / 10.0)
        tank = "TANK_FLT400" if tenths <= 30 else "TANK_JUMBO64"
        eng = "ENG_TERRIER" if tenths <= 30 else "ENG_SKIPPER"
        s = parse_stage_tokens([ptok, tank, eng])
        sections.append(
            f"Stage assembly: {ptok} + {tank} + {eng} [CALC] -> "
            f"m_wet={s.m_wet:.3f}t, m_dry={s.m_dry:.3f}t, thrust_vac={s.thrust_vac:.1f}kN, "
            f"Isp_vac={s.isp_vac:.1f}s, TWR_vac={s.twr_vac:.2f}, dV_vac={s.dv_vac:.0f}m/s, cost={s.cost}."
        )

    return sections


def generate_ksp_terms_corpus(output_path: Path | str) -> list[str]:
    """Write the deterministic KSP domain corpus file and return its sections."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    sections = generate_ksp_terms_sections()
    out.write_text("\n\n".join(sections) + "\n", encoding="utf-8")
    return sections


def _iter_parquet_rows(source_cfg: SourceFilterConfig) -> Iterator[dict[str, Any]]:
    """Read rows directly via Parquet row groups (1000 rows per HTTP range request)."""
    fs = HfFileSystem()
    columns = [source_cfg.text_field]
    if source_cfg.title_field:
        columns.append(source_cfg.title_field)

    if source_cfg.parquet_files:
        shard_paths = [
            p if p.startswith("datasets/") else f"datasets/{source_cfg.dataset_name}/{p}"
            for p in source_cfg.parquet_files
        ]
    elif source_cfg.parquet_glob:
        glob_pattern = (
            source_cfg.parquet_glob
            if source_cfg.parquet_glob.startswith("datasets/")
            else f"datasets/{source_cfg.dataset_name}/{source_cfg.parquet_glob}"
        )
        shard_paths = sorted(fs.glob(glob_pattern))
        if not shard_paths:
            raise FileNotFoundError(f"No parquet shards matched glob: {glob_pattern}")
    else:
        shard_paths = []

    for hf_path in shard_paths:
        with fs.open(hf_path, "rb") as f:
            pf = pq.ParquetFile(f)
            for rg_idx in range(pf.num_row_groups):
                table = pf.read_row_group(rg_idx, columns=columns)
                texts = table[source_cfg.text_field].to_pylist()
                if source_cfg.title_field:
                    titles = table[source_cfg.title_field].to_pylist()
                    for text_val, title_val in zip(texts, titles, strict=True):
                        yield {source_cfg.text_field: text_val, source_cfg.title_field: title_val}
                else:
                    for text_val in texts:
                        yield {source_cfg.text_field: text_val}


def collect_filtered_documents(
    source_cfg: SourceFilterConfig,
    min_chars: int,
    max_chars: int,
    seen_hashes: set[str],
    show_progress: bool = True,
) -> tuple[list[dict[str, str]], int]:
    """Stream a HuggingFace source via Parquet row-groups (or datasets fallback) and filter docs."""
    if source_cfg.target_docs <= 0:
        return [], 0

    pattern = compile_keyword_pattern(source_cfg.keywords)
    anchor_pattern = (
        compile_keyword_pattern(source_cfg.anchor_keywords)
        if source_cfg.anchor_keywords
        else None
    )
    exclude_pattern = (
        compile_keyword_pattern(source_cfg.exclude_keywords)
        if source_cfg.exclude_keywords
        else None
    )

    if source_cfg.parquet_files or source_cfg.parquet_glob:
        iterator: Iterator[dict[str, Any]] = _iter_parquet_rows(source_cfg)
        ds_ref = None
    else:
        ds_ref = load_dataset(
            source_cfg.dataset_name,
            source_cfg.config_name,
            split=source_cfg.split,
            streaming=True,
        )
        iterator = iter(ds_ref)

    kept: list[dict[str, str]] = []
    scanned = 0
    kept_bytes = 0
    pbar = tqdm(
        total=source_cfg.target_docs,
        desc=f"Fetching {source_cfg.key}",
        disable=not show_progress,
    )
    try:
        for row in iterator:
            scanned += 1
            raw_text = row.get(source_cfg.text_field) or ""
            raw_title = row.get(source_cfg.title_field) if source_cfg.title_field else None
            cleaned = clean_document_text(str(raw_text))

            if passes_text_filter(
                cleaned,
                pattern=pattern,
                min_keyword_hits=source_cfg.min_keyword_hits,
                min_chars=min_chars,
                max_chars=max_chars,
                title=str(raw_title) if raw_title else None,
                anchor_pattern=anchor_pattern,
                exclude_pattern=exclude_pattern,
            ):
                digest = text_sha1(cleaned)
                if digest not in seen_hashes:
                    seen_hashes.add(digest)
                    text_out = f"{str(raw_title).strip()}\n\n{cleaned}" if raw_title else cleaned
                    kept.append({"text": text_out, "source": source_cfg.key})
                    kept_bytes += len(text_out.encode("utf-8"))
                    pbar.update(1)

            if len(kept) >= source_cfg.target_docs or scanned >= source_cfg.max_scan:
                break
            if source_cfg.target_bytes is not None and kept_bytes >= source_cfg.target_bytes:
                break
    finally:
        pbar.close()
        close_fn = getattr(iterator, "close", None)
        if callable(close_fn):
            close_fn()
        del iterator, ds_ref
        gc.collect()

    return kept, scanned


def _build_source_configs(cfg: dict[str, Any], mode: str) -> list[SourceFilterConfig]:
    mode_limits = cfg["modes"][mode]
    sources_cfg = cfg["sources"]
    result: list[SourceFilterConfig] = []
    for key, s in sources_cfg.items():
        lim = mode_limits[key]
        min_hits = int(lim.get("min_keyword_hits", s.get("min_keyword_hits", 1)))
        target_bytes = lim.get("target_bytes")
        result.append(
            SourceFilterConfig(
                key=key,
                dataset_name=s["dataset_name"],
                config_name=s.get("config_name"),
                split=s.get("split", "train"),
                text_field=s.get("text_field", "text"),
                title_field=s.get("title_field"),
                keywords=tuple(s["keywords"]),
                min_keyword_hits=min_hits,
                target_docs=int(lim["target_docs"]),
                max_scan=int(lim["max_scan"]),
                target_bytes=int(target_bytes) if target_bytes is not None else None,
                parquet_files=tuple(lim.get("parquet_files", s.get("parquet_files", ()))),
                parquet_glob=lim.get("parquet_glob", s.get("parquet_glob")),
                anchor_keywords=tuple(lim.get("anchor_keywords", s.get("anchor_keywords", ()))),
                exclude_keywords=tuple(lim.get("exclude_keywords", s.get("exclude_keywords", ()))),
            )
        )
    return result


def _write_encoded_batch(
    dst: Any,
    batch_texts: list[str],
    tokenizer: Tokenizer,
    bos_id: int,
    eos_id: int,
) -> int:
    """Encode a batch of texts as [bos, ...ids, eos] and write uint16 tokens to binary file."""
    encodings = tokenizer.encode_batch(batch_texts)
    doc_tokens: list[int] = []
    for enc in encodings:
        doc_tokens.append(bos_id)
        doc_tokens.extend(enc.ids)
        doc_tokens.append(eos_id)
    arr = np.asarray(doc_tokens, dtype=np.uint16)
    arr.tofile(dst)
    return int(arr.size)


def _pack_jsonl_to_bin(
    jsonl_path: Path,
    bin_path: Path,
    tokenizer: Tokenizer,
    bos_id: int,
    eos_id: int,
    batch_size: int = 1024,
    show_progress: bool = True,
) -> int:
    """Batch-encode a JSONL file and stream uint16 token IDs into a binary shard."""
    bin_path.parent.mkdir(parents=True, exist_ok=True)
    total_tokens = 0
    batch_texts: list[str] = []

    with (
        open(jsonl_path, "r", encoding="utf-8") as src,
        open(bin_path, "wb") as dst,
        tqdm(desc=f"Tokenizing {jsonl_path.name}", unit="doc", disable=not show_progress) as pbar,
    ):
        for line in src:
            if not line.strip():
                continue
            row = json.loads(line)
            batch_texts.append(row["text"])
            if len(batch_texts) >= batch_size:
                total_tokens += _write_encoded_batch(dst, batch_texts, tokenizer, bos_id, eos_id)
                pbar.update(len(batch_texts))
                batch_texts.clear()

        if batch_texts:
            total_tokens += _write_encoded_batch(dst, batch_texts, tokenizer, bos_id, eos_id)
            pbar.update(len(batch_texts))

    return total_tokens


def tokenize_and_pack_pretrain_dataset(
    config_path: Path | str,
    tokenizer_path: Path | str | None = None,
    show_progress: bool = True,
) -> dict[str, Any]:
    """Encode pretrain_train.jsonl and pretrain_val.jsonl into compact uint16 .bin shards."""
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    out_cfg = cfg["output"]
    dataset_dir = Path(out_cfg["dataset_dir"])
    tok_path = Path(tokenizer_path or out_cfg["tokenizer_path"])
    if not tok_path.is_file():
        raise FileNotFoundError(f"Tokenizer file not found: {tok_path}")

    tokenizer = Tokenizer.from_file(str(tok_path))
    if tokenizer.get_vocab_size() > 65535:
        raise ValueError("uint16 packing requires vocab_size <= 65535")

    bos_id = tokenizer.token_to_id("<s>")
    eos_id = tokenizer.token_to_id("</s>")
    if bos_id is None or eos_id is None:
        raise ValueError("Tokenizer must contain <s> and </s> special tokens")

    train_jsonl = dataset_dir / out_cfg["train_file"]
    val_jsonl = dataset_dir / out_cfg["val_file"]
    train_bin = dataset_dir / out_cfg.get("train_bin_file", "pretrain_train.bin")
    val_bin = dataset_dir / out_cfg.get("val_bin_file", "pretrain_val.bin")
    stats_path = dataset_dir / out_cfg["stats_file"]

    train_tokens = _pack_jsonl_to_bin(
        train_jsonl, train_bin, tokenizer, bos_id=bos_id, eos_id=eos_id, show_progress=show_progress
    )
    val_tokens = _pack_jsonl_to_bin(
        val_jsonl, val_bin, tokenizer, bos_id=bos_id, eos_id=eos_id, show_progress=show_progress
    )

    stats: dict[str, Any] = {}
    if stats_path.is_file():
        stats = json.loads(stats_path.read_text(encoding="utf-8"))

    stats.update(
        {
            "tokenizer_path": str(tok_path),
            "train_tokens": train_tokens,
            "val_tokens": val_tokens,
            "train_bin_bytes": train_bin.stat().st_size,
            "val_bin_bytes": val_bin.stat().st_size,
        }
    )
    files_dict = stats.setdefault("files", {})
    files_dict["train_bin"] = str(train_bin)
    files_dict["val_bin"] = str(val_bin)
    stats_path.write_text(json.dumps(stats, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return stats


def build_pretrain_dataset(
    config_path: Path | str,
    mode: str = "medium",
    show_progress: bool = True,
    tokenize: bool = False,
) -> dict[str, Any]:
    """Run the full Stage 1 pretrain dataset collection and optional uint16 tokenization."""
    t0 = time.monotonic()
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    if mode not in cfg["modes"]:
        raise ValueError(f"Unknown mode {mode!r}; expected one of {list(cfg['modes'].keys())}")

    out_cfg = cfg["output"]
    ds_cfg = cfg["dataset"]
    dataset_dir = Path(out_cfg["dataset_dir"])
    dataset_dir.mkdir(parents=True, exist_ok=True)

    ksp_terms_path = dataset_dir / out_cfg["ksp_terms_file"]
    physics_sample_path = dataset_dir / out_cfg["physics_sample_file"]
    train_path = dataset_dir / out_cfg["train_file"]
    val_path = dataset_dir / out_cfg["val_file"]
    stats_path = dataset_dir / out_cfg["stats_file"]

    ksp_sections = generate_ksp_terms_corpus(ksp_terms_path)

    seen_hashes: set[str] = set()
    all_docs: list[dict[str, str]] = []
    source_stats: dict[str, dict[str, int]] = {}

    for src in _build_source_configs(cfg, mode):
        docs, scanned = collect_filtered_documents(
            src,
            min_chars=int(ds_cfg["min_chars"]),
            max_chars=int(ds_cfg["max_chars"]),
            seen_hashes=seen_hashes,
            show_progress=show_progress,
        )
        all_docs.extend(docs)
        source_stats[src.key] = {
            "scanned": scanned,
            "kept": len(docs),
            "bytes": sum(len(d["text"].encode("utf-8")) for d in docs),
        }

    max_sample_bytes = int(cfg["modes"][mode]["physics_sample_max_bytes"])
    sample_bytes = 0
    with open(physics_sample_path, "w", encoding="utf-8") as f:
        for doc in all_docs:
            chunk = doc["text"] + "\n\n"
            chunk_bytes = len(chunk.encode("utf-8"))
            if sample_bytes > 0 and sample_bytes + chunk_bytes > max_sample_bytes:
                break
            f.write(chunk)
            sample_bytes += chunk_bytes

    if ds_cfg.get("include_ksp_terms_in_pretrain", True):
        repeat_key = f"ksp_terms_repeat_in_{mode}"
        repeat = int(ds_cfg.get(repeat_key, ds_cfg.get("ksp_terms_repeat_in_sample", 2)))
        for _ in range(repeat):
            for sec in ksp_sections:
                all_docs.append({"text": sec, "source": "ksp_terms"})

    rng = random.Random(int(ds_cfg["seed"]))
    rng.shuffle(all_docs)

    val_ratio = float(ds_cfg["val_ratio"])
    val_count = max(1, round(len(all_docs) * val_ratio)) if len(all_docs) > 1 else 0
    val_docs = all_docs[:val_count]
    train_docs = all_docs[val_count:]

    with open(train_path, "w", encoding="utf-8") as f:
        for doc in train_docs:
            f.write(json.dumps(doc, ensure_ascii=False) + "\n")

    with open(val_path, "w", encoding="utf-8") as f:
        for doc in val_docs:
            f.write(json.dumps(doc, ensure_ascii=False) + "\n")

    total_text_bytes = sum(s["bytes"] for s in source_stats.values())
    elapsed = round(time.monotonic() - t0, 2)
    stats: dict[str, Any] = {
        "mode": mode,
        "elapsed_seconds": elapsed,
        "total_docs": len(all_docs),
        "train_docs": len(train_docs),
        "val_docs": len(val_docs),
        "ksp_sections": len(ksp_sections),
        "total_text_bytes": total_text_bytes,
        "physics_sample_bytes": sample_bytes,
        "sources": source_stats,
        "files": {
            "ksp_terms": str(ksp_terms_path),
            "physics_sample": str(physics_sample_path),
            "train": str(train_path),
            "val": str(val_path),
        },
    }
    stats_path.write_text(json.dumps(stats, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    tok_path = Path(out_cfg["tokenizer_path"])
    if tokenize and tok_path.is_file():
        stats = tokenize_and_pack_pretrain_dataset(
            config_path, tokenizer_path=tok_path, show_progress=show_progress
        )

    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Stage 1 Pretrain dataset, KSP terms, and uint16 bins.")
    parser.add_argument(
        "--mode",
        choices=("sample", "medium", "full"),
        default="medium",
        help="Dataset size mode: 'sample' (~5MB), 'medium' (~100-150MB), or 'full' (~2-4GB).",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/stage1_pretrain.yaml"),
        help="Path to stage1_pretrain.yaml configuration file.",
    )
    parser.add_argument(
        "--tokenize",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Also encode train/val JSONL into uint16 .bin shards if tokenizer exists (default: True).",
    )
    parser.add_argument(
        "--tokenize-only",
        action="store_true",
        help="Skip downloading/building JSONL and only pack existing JSONL into uint16 .bin shards.",
    )
    args = parser.parse_args()

    if args.tokenize_only:
        stats = tokenize_and_pack_pretrain_dataset(args.config, show_progress=True)
    else:
        stats = build_pretrain_dataset(
            args.config,
            mode=args.mode,
            show_progress=True,
            tokenize=args.tokenize,
        )
    print(json.dumps(stats, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
