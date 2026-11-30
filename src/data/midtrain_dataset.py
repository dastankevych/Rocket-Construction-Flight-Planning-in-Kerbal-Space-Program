"""Stage 2 Midtrain dataset builder: KSP encyclopedia, 238-part cards, local .craft parser, [CALC] generator, and Stage 1 replay."""

from __future__ import annotations

import argparse
import json
import random
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter, defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from tokenizers import Tokenizer
from tqdm import tqdm

from demo.ksp_files import read_text
from simulator.constants import (
    ERROR_CODES,
    KERBIN_CONSTANTS,
    RETIRED_ERROR_CODES,
    SYMMETRY_TOKENS,
)
from simulator.parts import (
    KSP_PARTS_CATALOG,
    ParsedStageSummary,
    PartSpec,
    get_payload_token,
    parse_stage_tokens,
    stage_layout,
)

MVP_PART_TOKENS: tuple[str, ...] = (
    "TANK_FLT100",
    "TANK_FLT200",
    "TANK_FLT400",
    "TANK_FLT800",
    "TANK_JUMBO64",
    "ENG_TERRIER",
    "ENG_SWIVEL",
    "ENG_RELIANT",
    "ENG_SKIPPER",
    "ENG_MAINSAIL",
    "SRB_FLEA",
    "SRB_HAMMER",
    "SRB_THUMPER",
    "DECOUPLER",
    "FINS_BASIC",
    "REACTION_WHEEL",
    "NOSECONE_AERO",
    "HEATSHIELD_1M",
    "PARACHUTE_MK16",
)

EARTH_PHYSICS_FILTER: re.Pattern[str] = re.compile(
    r"(?:\b7[,.]?8\s*km/s\b|\b7[,.]?800\s*m/s\b|\b9[,.]?4\s*km/s\b|"
    r"\bkennedy space center\b|\bcape canaveral\b|\bsaturn\s*v\b|"
    r"\bfalcon\s*9\b|\bspacex\b|\bnasa\b|\bearth['\u2019]?s\s+orbit\b)",
    flags=re.IGNORECASE,
)

REPLAY_NOISE_MARKERS: tuple[str, ...] = (
    "####",
    "Share on other sites",
    "Leave a Reply",
    "Leave a comment",
    "Posted by",
    "Subscribe to",
    "printer-friendly format",
)

RADIAL_SYMMETRY_OPTIONS: tuple[str, ...] = ("SYM_X2", "SYM_X3", "SYM_X4", "SYM_X6", "SYM_X8")
SMALL_SYMMETRY_OPTIONS: tuple[str, ...] = ("SYM_X2", "SYM_X3", "SYM_X4")


def _extract_autoloc_text(raw_value: str) -> str:
    """Resolve KSP '#autoLOC_1234 //#autoLOC_1234 = English text' lines cleanly."""
    val = raw_value.strip()
    if "//" in val:
        _, comment = val.split("//", 1)
        comment = comment.strip()
        if "=" in comment:
            _, english = comment.split("=", 1)
            english = english.strip()
            if english:
                return re.sub(r"\s+", " ", english.replace("¨", " ").replace("\\n", " ")).strip()
    if val.startswith("#autoLOC_"):
        return ""
    return re.sub(r"\s+", " ", val.replace("¨", " ").replace("\\n", " ")).strip()


def _clean_wikitext_to_prose(wikitext: str) -> str:
    """Convert raw MediaWiki markup into clean plain text without templates or tables."""
    text = wikitext.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"<!--.*?-->", "", text, flags=re.DOTALL)
    text = re.sub(r"<ref[^>]*>.*?</ref>", "", text, flags=re.DOTALL | re.IGNORECASE)
    text = re.sub(r"<ref[^>]*/?>", "", text, flags=re.IGNORECASE)
    text = re.sub(r"<[^>]+>", " ", text)

    # Strip balanced {{...}} templates iteratively from innermost outward.
    for _ in range(8):
        updated = re.sub(r"\{\{[^{}]*\}\}", "", text)
        if updated == text:
            break
        text = updated

    # Strip {| ... |} tables.
    for _ in range(5):
        updated = re.sub(r"\{\|[^{}]*\|\}", "", text, flags=re.DOTALL)
        if updated == text:
            break
        text = updated

    # Strip file/category links and resolve [[target|label]] / [[target]].
    text = re.sub(r"\[\[(?:File|Image|Category):[^\]]*\]\]", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\[\[[^|\]]+\|([^\]]+)\]\]", r"\1", text)
    text = re.sub(r"\[\[([^\]]+)\]\]", r"\1", text)
    text = re.sub(r"\[https?://\S+\s+([^\]]+)\]", r"\1", text)
    text = re.sub(r"\[https?://\S+\]", "", text)
    text = re.sub(r"'{2,5}", "", text)
    text = re.sub(r"^=+\s*(.*?)\s*=+$", r"\1", text, flags=re.MULTILINE)
    text = re.sub(r"^[ \t]*[*#:;]+[ \t]*", "- ", text, flags=re.MULTILINE)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _chunk_text(title: str, body: str, max_chars: int = 4000) -> list[str]:
    """Split long clean articles into paragraph-aligned chunks <= max_chars."""
    if not body:
        return []
    paragraphs = [p.strip() for p in body.split("\n\n") if len(p.strip()) >= 60]
    chunks: list[str] = []
    cur: list[str] = []
    cur_len = len(title) + 2

    for para in paragraphs:
        if EARTH_PHYSICS_FILTER.search(para) is not None:
            continue
        if len(para) > max_chars:
            para = para[:max_chars].rsplit(" ", 1)[0].strip()
        if cur and cur_len + len(para) + 2 > max_chars:
            chunks.append(f"KSP Wiki: {title}\n\n" + "\n\n".join(cur))
            cur = [para]
            cur_len = len(title) + 2 + len(para)
        else:
            cur.append(para)
            cur_len += len(para) + 2
    if cur:
        chunks.append(f"KSP Wiki: {title}\n\n" + "\n\n".join(cur))
    return chunks


def fetch_ksp_wiki_docs(
    cache_path: Path,
    page_titles: Sequence[str],
    enabled: bool = True,
    timeout_s: float = 8.0,
    max_chunk_chars: int = 4000,
) -> list[dict[str, str]]:
    """Load cached or live KSP Wiki articles via MediaWiki revisions API, with offline fallback."""
    if cache_path.is_file() and cache_path.stat().st_size > 0:
        cached: list[dict[str, str]] = []
        with open(cache_path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    cached.append(json.loads(line))
        if cached:
            return cached

    if not enabled or not page_titles:
        return []

    docs: list[dict[str, str]] = []
    headers = {"User-Agent": "RocketDesignMidtrain/1.0 (KSP domain corpus builder)"}
    batch_size = 10

    for idx in range(0, len(page_titles), batch_size):
        batch = list(page_titles[idx : idx + batch_size])
        params = urllib.parse.urlencode(
            {
                "action": "query",
                "prop": "revisions",
                "rvprop": "content",
                "rvslots": "main",
                "format": "json",
                "redirects": "1",
                "titles": "|".join(batch),
            }
        )
        url = f"https://wiki.kerbalspaceprogram.com/api.php?{params}"
        req = urllib.request.Request(url, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                raw_bytes = resp.read()
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            print(f"[midtrain_dataset] KSP Wiki fetch skipped/partial ({type(exc).__name__}: {exc})")
            break

        try:
            payload = json.loads(raw_bytes.decode("utf-8", errors="replace"))
        except json.JSONDecodeError:
            print("[midtrain_dataset] KSP Wiki returned non-JSON response (possible challenge); skipping.")
            break

        pages = payload.get("query", {}).get("pages", {})
        for page in pages.values():
            if "missing" in page:
                continue
            title = str(page.get("title", "")).strip()
            revs = page.get("revisions", [])
            if not revs:
                continue
            raw_content = revs[0].get("slots", {}).get("main", {}).get("*", revs[0].get("*", ""))
            clean_body = _clean_wikitext_to_prose(str(raw_content))
            if len(clean_body) < 160 or EARTH_PHYSICS_FILTER.search(clean_body) is not None:
                continue
            for chunk in _chunk_text(title, clean_body, max_chars=max_chunk_chars):
                if len(chunk) >= 180:
                    docs.append({"text": chunk, "source": "ksp_wiki"})

    if docs:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        with open(cache_path, "w", encoding="utf-8") as f:
            f.writelines(json.dumps(doc, ensure_ascii=False) + "\n" for doc in docs)
    return docs


def _format_part_card(part: PartSpec) -> str:
    """Render a detailed structured KSP encyclopedia card for one part."""
    lines = [
        f"Part: {part.display_name} ({part.token}).",
        f"Category: {part.category} | Pack: {part.pack} | Bulkhead: {part.bulkhead or 'standard'}.",
        f"Role: {part.role or part.display_name}.",
        (
            f"Mass: m_wet = {part.m_wet:.4f} t, m_dry = {part.m_dry:.4f} t, "
            f"propellant = {part.fuel_mass:.4f} t ({part.propellant or 'none'}). Cost: {part.cost} funds."
        ),
    ]
    if part.thrust_vac > 0.0:
        lines.append(
            f"Thrust: {part.thrust_asl:.2f} kN (sea level) / {part.thrust_vac:.2f} kN (vacuum)."
        )
        lines.append(
            f"Specific Impulse (Isp): {part.isp_asl:.1f} s (ASL) / {part.isp_vac:.1f} s (Vac)."
        )
        lines.append(
            f"Control & Throttle: gimbal_deg = {part.gimbal_deg:.1f} deg, throttleable = {part.throttleable}."
        )
    if part.drag_area > 0.0:
        lines.append(f"Aerodynamics: reference drag_area = {part.drag_area:.2f} m^2.")
    if part.category == "srb":
        lines.append(
            "Booster note: Solid rocket booster is not throttleable and burns only its own internal SolidFuel."
        )
    elif part.category == "fuel_tank":
        lines.append(
            f"Tank compatibility: supplies {part.propellant} propellant; mass ratio = "
            f"{(part.m_wet / part.m_dry):.2f}." if part.m_dry > 0 else "Tank compatibility: structural."
        )
    return "\n".join(lines)


def _format_part_qa(part: PartSpec) -> str:
    """Render a concise engineering summary tying token name to exact key specs."""
    if part.thrust_vac > 0.0:
        return (
            f"KSP Engineering Reference — {part.token} ({part.display_name}):\n"
            f"Propellant={part.propellant}, m_wet={part.m_wet:.4f}t, m_dry={part.m_dry:.4f}t, "
            f"cost={part.cost}, thrust_asl={part.thrust_asl:.2f}kN, thrust_vac={part.thrust_vac:.2f}kN, "
            f"isp_asl={part.isp_asl:.1f}s, isp_vac={part.isp_vac:.1f}s, gimbal={part.gimbal_deg:.1f}deg, "
            f"throttleable={part.throttleable}. Best used for: {part.role}."
        )
    return (
        f"KSP Engineering Reference — {part.token} ({part.display_name}):\n"
        f"Category={part.category}, bulkhead={part.bulkhead or 'n/a'}, propellant={part.propellant or 'none'}, "
        f"m_wet={part.m_wet:.4f}t, m_dry={part.m_dry:.4f}t, cost={part.cost}. Role: {part.role}."
    )


def generate_ksp_encyclopedia_docs(repeat: int = 1) -> list[dict[str, str]]:
    """Build deterministic KSP domain guides and reference sheets for all 238 catalog parts."""
    kc = KERBIN_CONSTANTS
    guides: list[str] = [
        "\n".join(
            [
                "Kerbal Space Program Planetary Reference: Kerbin, Mun, and Minmus",
                f"Kerbin is the home planet: radius R_KERBIN_M = {kc['R_KERBIN_M']:.0f} m, GM = {kc['MU_M3_S2']:.4e} m^3/s^2, surface gravity g0 = {kc['G0']:.2f} m/s^2.",
                f"Kerbin atmosphere extends to {kc['ATM_HEIGHT_M']:.0f} m (70 km) with sea-level pressure 101.325 kPa and density {kc['RHO_0']:.3f} kg/m^3.",
                f"Circular velocity in Low Kerbin Orbit (80 km) is {kc['ORBIT_VEL_80K_MS']:.1f} m/s; equatorial surface rotation gives +{kc['ROTATION_SPEED_MS']:.2f} m/s eastward at 90 deg heading.",
                "Practical vacuum delta-v budget to Low Kerbin Orbit (75-100 km, equatorial): ~3400 m/s; polar orbit (90 deg inclination): ~3600 m/s.",
                "Mun (Kerbin's large moon): radius 200 km, surface gravity 1.63 m/s^2 (0.166 g), no atmosphere. Trans-Munar Injection ~860 m/s from LKO, Mun capture ~310 m/s, landing/ascent ~580 m/s each.",
                "Minmus (outer captured moon): radius 60 km, surface gravity 0.491 m/s^2 (0.05 g), inclination 6 deg, no atmosphere. Transfer ~930 m/s, capture ~160 m/s, landing/ascent ~180 m/s each.",
                "Duna: radius 320 km, surface gravity 2.94 m/s^2, thin atmosphere up to 50 km allowing aerocapture and parachutes.",
            ]
        ),
        (
            "KSP Launch Vehicle Sizing, TWR, and Tsiolkovsky Delta-V Guide\n"
            "Liftoff from Kerbin requires sea-level TWR_asl >= 1.2 (optimal 1.3 to 1.8). If TWR_asl < 1.0 the rocket cannot lift off the launchpad (ERR_LOW_TWR).\n"
            "Excessively high launch TWR (> 2.5) wastes mass on heavy engines and increases aerodynamic drag in the lower atmosphere below 15 km (Max-Q).\n"
            "Upper orbital stages operate in vacuum where TWR_vac between 0.3 and 0.9 is sufficient because the craft already has high horizontal velocity.\n"
            "Tsiolkovsky delta-v: dV_vac = Isp_vac * 9.81 * ln(m_wet / m_dry). Peak burnout acceleration: G_max = thrust_vac / (m_dry * 9.81).\n"
            "In KSP physics there is no structural G-force limit failure for rockets: G_max is purely diagnostic telemetry.\n"
            "Propellant matching is strict: LFO engines burn LiquidFuel+Oxidizer tanks; ENG_NERV burns LiquidFuel-only tanks; ENG_DAWN burns XenonGas with electrical power; ENG_PUFF burns MonoPropellant."
        ),
        (
            "KSP 3D Aerodynamics, Attitude Control, and Failure Modes\n"
            "Gravity Turn: start pitching 8-16 deg eastward near 500-1500 m altitude, then follow surface prograde smoothly until ~30-50 km and switch to orbital prograde.\n"
            "Launch Azimuth for target inclination inc_deg from equatorial KSC: launch_azimuth_deg = arcsin(cos(inc_deg)). Wrong heading produces ERR_INC_MISMATCH.\n"
            "Aerodynamic Stability (CoM vs CoL): place symmetric fins (FINS_BASIC SYM_X4 or SYM_X3) at the tail to keep Center of Lift behind Center of Mass. Without control or fins at steep angle of attack, the stack tumbles (ERR_AERO_FLIP).\n"
            "Roll Symmetry: a single asymmetric fin without SYM_X* induces roll torque under angle of attack and triggers ERR_ROLL_SPIN. Use SYM_X2, SYM_X3, SYM_X4, SYM_X6, or SYM_X8.\n"
            "Attitude Authority: engines with gimbal_deg > 0 (such as ENG_SWIVEL) or reaction wheels (REACTION_WHEEL) steer the vehicle. Pure non-gimbal engines like ENG_RELIANT without a reaction wheel trigger ERR_NO_CONTROL during pitch maneuvers.\n"
            "Staging & Recovery: place DECOUPLER between stages so empty lower stages are dropped cleanly. Include HEATSHIELD_1M and PARACHUTE_MK16 for Kerbin atmospheric return."
        ),
        "\n".join(
            [
                "KSP Structural Tokens, Error Codes, and Symmetry Conventions",
                f"Active error codes: {' '.join(c for c in ERROR_CODES if c not in RETIRED_ERROR_CODES)}.",
                "Symmetry modifiers " + " ".join(f"{k}={v}x" for k, v in SYMMETRY_TOKENS.items()) + " multiply wet mass, dry mass, thrust, and cost of the immediately preceding part while preserving specific impulse Isp.",
                "Stage boundaries in design sequences are marked by [STAGE_SEP], ordered top-down from payload and upper orbital stage down to the liftoff booster.",
            ]
        ),
    ]

    # Category comparison sheets across all 238 parts.
    by_cat: dict[str, list[PartSpec]] = defaultdict(list)
    for p in KSP_PARTS_CATALOG.values():
        by_cat[p.category].append(p)
    for cat, items in sorted(by_cat.items()):
        rows = [
            f"KSP Part Category Directory: {cat} ({len(items)} parts)",
        ]
        for p in items:
            if p.thrust_vac > 0.0:
                rows.append(
                    f"- {p.token} ({p.display_name}): {p.propellant}, m_wet={p.m_wet:.3f}t, "
                    f"thrust={p.thrust_asl:.1f}/{p.thrust_vac:.1f}kN, Isp={p.isp_asl:.0f}/{p.isp_vac:.0f}s, "
                    f"gimbal={p.gimbal_deg:.1f}deg, cost={p.cost}"
                )
            else:
                rows.append(
                    f"- {p.token} ({p.display_name}): bulkhead={p.bulkhead or 'n/a'}, "
                    f"m_wet={p.m_wet:.4f}t, m_dry={p.m_dry:.4f}t, cost={p.cost} — {p.role}"
                )
        guides.append("\n".join(rows))

    base_docs: list[dict[str, str]] = [{"text": g, "source": "ksp_encyclopedia"} for g in guides]
    for part in KSP_PARTS_CATALOG.values():
        base_docs.append({"text": _format_part_card(part), "source": "ksp_part_card"})
        base_docs.append({"text": _format_part_qa(part), "source": "ksp_part_card"})

    docs: list[dict[str, str]] = []
    for _ in range(max(1, repeat)):
        docs.extend(dict(d) for d in base_docs)
    return docs


def build_ksp_name_to_token_map() -> dict[str, str]:
    """Map KSP internal part names (both '_' and '.' variants) to canonical atomic tokens."""
    mapping: dict[str, str] = {}
    for part in KSP_PARTS_CATALOG.values():
        kn = part.ksp_name.strip()
        if not kn:
            continue
        variants = {kn, kn.replace("_", "."), kn.replace(".", "_")}
        for v in variants:
            mapping[v] = part.token
            mapping[v.lower()] = part.token
    return mapping


def parse_craft_file(
    craft_path: Path,
    name_map: dict[str, str],
    min_mapped_ratio: float = 0.70,
    min_mapped_parts: int = 3,
) -> dict[str, Any] | None:
    """Parse a KSP VAB .craft file into top-down stage groups and mapped atomic tokens."""
    raw = read_text(craft_path)
    ship_name = craft_path.stem
    description = ""
    craft_type = ""
    raw_parts: list[dict[str, Any]] = []

    cur: dict[str, Any] | None = None
    depth = 0
    for line in raw.splitlines():
        s = line.strip()
        if depth == 0:
            if s.startswith("ship = "):
                resolved = _extract_autoloc_text(s[7:])
                if resolved:
                    ship_name = resolved
            elif s.startswith("description = "):
                description = _extract_autoloc_text(s[14:])
            elif s.startswith("type = "):
                craft_type = s[7:].strip()

        if s == "PART":
            cur = {"sym": [], "dstg": 0, "istg": 0, "uid": "", "ksp_name": ""}
        elif s == "{":
            depth += 1
        elif s == "}":
            depth -= 1
            if depth == 0 and cur is not None:
                raw_parts.append(cur)
                cur = None
        elif depth == 1 and cur is not None and "=" in s:
            key, val = [x.strip() for x in s.split("=", 1)]
            if key == "part" and "_" in val:
                pname, uid = val.rsplit("_", 1)
                cur["ksp_name"] = pname
                cur["uid"] = uid
            elif key in ("dstg", "istg"):
                try:
                    cur[key] = int(val)
                except ValueError:
                    pass
            elif key == "sym" and "_" in val:
                cur["sym"].append(val.rsplit("_", 1)[-1])

    if not raw_parts or (craft_type and craft_type.upper() != "VAB"):
        return None

    mapped_count = 0
    by_uid: dict[str, dict[str, Any]] = {}
    for idx, p in enumerate(raw_parts):
        kn = p["ksp_name"]
        tok = name_map.get(kn) or name_map.get(kn.replace(".", "_")) or name_map.get(kn.lower())
        p["token"] = tok
        p["idx"] = idx
        if tok is not None:
            mapped_count += 1
        if p["uid"]:
            by_uid[p["uid"]] = p

    ratio = mapped_count / len(raw_parts)
    if mapped_count < min_mapped_parts or ratio < min_mapped_ratio:
        return None

    # Collapse radial symmetry partners using connected components over `sym` links.
    visited: set[str] = set()
    stage_items: dict[int, list[tuple[str, int]]] = defaultdict(list)

    for p in raw_parts:
        tok = p["token"]
        uid = p["uid"]
        if tok is None:
            continue
        if uid and uid in visited:
            continue

        group_uids: set[str] = {uid} if uid else set()
        if uid and p["sym"]:
            queue = list(p["sym"])
            while queue:
                suid = queue.pop()
                if suid in group_uids:
                    continue
                partner = by_uid.get(suid)
                if partner is not None and partner["token"] == tok and partner["dstg"] == p["dstg"]:
                    group_uids.add(suid)
                    for nxt in partner["sym"]:
                        if nxt not in group_uids:
                            queue.append(nxt)

        visited.update(group_uids)
        count = max(1, len(group_uids))
        stage_items[p["dstg"]].append((tok, count))

    stages_top_down: list[dict[str, Any]] = []
    for dstg in sorted(stage_items.keys()):
        # Aggregate identical unlinked tokens inside the same stage cleanly if count==1 repeats,
        # while preserving symmetry modifiers in {2,3,4,6,8}.
        tokens: list[str] = []
        raw_grouped = stage_items[dstg]
        # Merge duplicate standalone parts (e.g., 4x FINS without sym links or repeated batteries)
        merged: list[tuple[str, int]] = []
        idx_map: dict[str, int] = {}
        for tok, cnt in raw_grouped:
            if cnt > 1:
                merged.append((tok, cnt))
            elif tok in idx_map:
                prev_tok, prev_cnt = merged[idx_map[tok]]
                merged[idx_map[tok]] = (prev_tok, prev_cnt + 1)
            else:
                idx_map[tok] = len(merged)
                merged.append((tok, 1))

        for tok, cnt in merged:
            if cnt == 1:
                tokens.append(tok)
            elif cnt in SYMMETRY_TOKENS.values():
                sym_tok = next(k for k, v in SYMMETRY_TOKENS.items() if v == cnt)
                tokens.extend([tok, sym_tok])
            else:
                tokens.extend([tok] * cnt)

        if tokens:
            summary = parse_stage_tokens(tokens)
            stages_top_down.append({"dstg": dstg, "tokens": tokens, "summary": summary})

    if not stages_top_down:
        return None

    return {
        "ship": ship_name,
        "description": description,
        "file_name": craft_path.name,
        "total_parts": len(raw_parts),
        "mapped_parts": mapped_count,
        "mapped_ratio": round(ratio, 3),
        "stages": stages_top_down,
    }


def render_craft_doc(parsed: dict[str, Any]) -> str:
    """Format a parsed .craft rocket into a readable multi-stage KSP vehicle breakdown."""
    header = [
        f"KSP VAB Craft Blueprint: {parsed['ship']} ({parsed['file_name']})",
        f"Recognized parts: {parsed['mapped_parts']}/{parsed['total_parts']} ({parsed['mapped_ratio']*100:.0f}%), stages: {len(parsed['stages'])}.",
    ]
    if parsed["description"]:
        header.append(f"Description: {parsed['description']}")

    stage_blocks: list[str] = []
    for idx, st in enumerate(parsed["stages"], start=1):
        s: ParsedStageSummary = st["summary"]
        tok_str = " + ".join(st["tokens"])
        lines = [
            f"Stage {idx} (top-down dstg={st['dstg']}): {tok_str}",
            (
                f"Stage {idx} metrics: m_wet = {s.m_wet:.3f} t, m_dry = {s.m_dry:.3f} t, cost = {s.cost}, "
                f"thrust_asl = {s.thrust_asl:.2f} kN, thrust_vac = {s.thrust_vac:.2f} kN, Isp_vac = {s.isp_vac:.1f} s."
            ),
        ]
        stage_blocks.append("\n".join(lines))

    return "\n".join(header) + "\n" + "\n[STAGE_SEP]\n".join(stage_blocks)


def collect_local_craft_docs(
    ksp_dir: Path | str,
    min_mapped_ratio: float = 0.70,
    min_mapped_parts: int = 3,
    repeat: int = 1,
) -> list[dict[str, str]]:
    """Scan local KSP VAB ship folders (never saves/) and render mapped .craft blueprints."""
    root = Path(ksp_dir).expanduser()
    if not root.is_dir():
        return []

    craft_files: list[Path] = []
    vab_dir = root / "Ships" / "VAB"
    if vab_dir.is_dir():
        craft_files.extend(sorted(vab_dir.glob("*.craft")))
    gamedata_dir = root / "GameData"
    if gamedata_dir.is_dir():
        craft_files.extend(sorted(gamedata_dir.rglob("VAB/*.craft")))

    name_map = build_ksp_name_to_token_map()
    base_docs: list[dict[str, str]] = []
    for cf in craft_files:
        parsed = parse_craft_file(
            cf,
            name_map=name_map,
            min_mapped_ratio=min_mapped_ratio,
            min_mapped_parts=min_mapped_parts,
        )
        if parsed is None:
            continue
        base_docs.append({"text": render_craft_doc(parsed), "source": "ksp_craft"})

    docs: list[dict[str, str]] = []
    for _ in range(max(1, repeat)):
        docs.extend(dict(d) for d in base_docs)
    return docs


class _CatalogPools:
    """Indexed part pools across all 238 catalog parts for coherent rocket/satellite generation."""

    def __init__(self) -> None:
        self.lfo_tanks: list[PartSpec] = []
        self.lf_tanks: list[PartSpec] = []
        self.xenon_tanks: list[PartSpec] = []
        self.mono_tanks: list[PartSpec] = []
        self.lfo_engines: list[PartSpec] = []
        self.radial_lfo_engines: list[PartSpec] = []
        self.srbs: list[PartSpec] = []
        self.radial_srbs: list[PartSpec] = []
        self.decouplers: list[PartSpec] = []
        self.radial_decouplers: list[PartSpec] = []
        self.fins: list[PartSpec] = []
        self.reaction_wheels: list[PartSpec] = []
        self.rcs: list[PartSpec] = []
        self.nosecones: list[PartSpec] = []
        self.fairings: list[PartSpec] = []
        self.pods_and_probes: list[PartSpec] = []
        self.recovery: list[PartSpec] = []
        self.electrical: list[PartSpec] = []
        self.radial_electrical: list[PartSpec] = []
        self.antennas: list[PartSpec] = []
        self.science: list[PartSpec] = []
        self.structural: list[PartSpec] = []
        self.docking: list[PartSpec] = []
        self.service_bays: list[PartSpec] = []
        self.thermal: list[PartSpec] = []
        self.landing: list[PartSpec] = []
        self.by_bulkhead_lfo_tanks: dict[str, list[PartSpec]] = defaultdict(list)
        self.by_bulkhead_lfo_engines: dict[str, list[PartSpec]] = defaultdict(list)

        for p in KSP_PARTS_CATALOG.values():
            bulks = [b.strip() for b in p.bulkhead.split(",") if b.strip()]
            is_srf = "srf" in bulks
            if p.category == "fuel_tank":
                if p.propellant == "LFO":
                    self.lfo_tanks.append(p)
                    for b in bulks:
                        if b != "srf":
                            self.by_bulkhead_lfo_tanks[b].append(p)
                elif p.propellant == "LiquidFuel":
                    self.lf_tanks.append(p)
                elif p.propellant == "XenonGas":
                    self.xenon_tanks.append(p)
                elif p.propellant == "MonoPropellant":
                    self.mono_tanks.append(p)
            elif p.category == "liquid_engine":
                if p.propellant == "LFO":
                    self.lfo_engines.append(p)
                    if is_srf:
                        self.radial_lfo_engines.append(p)
                    for b in bulks:
                        if b != "srf":
                            self.by_bulkhead_lfo_engines[b].append(p)
            elif p.category == "srb":
                self.srbs.append(p)
                if is_srf:
                    self.radial_srbs.append(p)
            elif p.category == "decoupler":
                self.decouplers.append(p)
                if is_srf:
                    self.radial_decouplers.append(p)
            elif p.category == "aero_fin":
                self.fins.append(p)
            elif p.category == "control":
                if p.token.startswith("RCS_"):
                    self.rcs.append(p)
                else:
                    self.reaction_wheels.append(p)
            elif p.category == "aero_nosecone":
                self.nosecones.append(p)
            elif p.category == "fairing":
                self.fairings.append(p)
            elif p.category in ("probe", "command_pod"):
                self.pods_and_probes.append(p)
            elif p.category == "recovery":
                self.recovery.append(p)
            elif p.category == "electrical":
                self.electrical.append(p)
                if is_srf:
                    self.radial_electrical.append(p)
            elif p.category == "antenna":
                self.antennas.append(p)
            elif p.category == "science":
                self.science.append(p)
            elif p.category == "structural":
                self.structural.append(p)
            elif p.category == "docking":
                self.docking.append(p)
            elif p.category == "service_bay":
                self.service_bays.append(p)
            elif p.category == "thermal":
                self.thermal.append(p)
            elif p.category == "landing":
                self.landing.append(p)


def _sample_mvp_stage(
    rng: random.Random,
    *,
    top_stage: bool,
    payload_tok: str | None = None,
    prefer_booster: bool = False,
) -> list[str]:
    """Generate a valid MVP-only stage passing `stage_layout(..., top_stage=top_stage)`."""
    mvp_tanks = ("TANK_FLT100", "TANK_FLT200", "TANK_FLT400", "TANK_FLT800", "TANK_JUMBO64")
    mvp_upper_eng = ("ENG_TERRIER", "ENG_SWIVEL")
    mvp_lower_eng = ("ENG_SWIVEL", "ENG_RELIANT", "ENG_SKIPPER", "ENG_MAINSAIL")
    mvp_srbs = ("SRB_FLEA", "SRB_HAMMER", "SRB_THUMPER")

    for _ in range(30):
        tokens: list[str] = []
        if payload_tok is not None:
            tokens.append(payload_tok)
        elif top_stage:
            tenths = rng.choice([3, 5, 8, 10, 12, 15, 20, 25, 30, 40, 50, 60, 80])
            tokens.append(get_payload_token(tenths / 10.0))

        if not top_stage or rng.random() < 0.35:
            tokens.append("DECOUPLER")

        if top_stage and rng.random() < 0.35:
            tokens.append(rng.choice(("PARACHUTE_MK16", "NOSECONE_AERO")))
        if top_stage and rng.random() < 0.30:
            tokens.append("HEATSHIELD_1M")

        if rng.random() < 0.45:
            tokens.append("REACTION_WHEEL")

        use_pure_srb = (not prefer_booster and rng.random() < 0.12) or (prefer_booster and rng.random() < 0.15)
        if use_pure_srb:
            tokens.append(rng.choice(mvp_srbs))
            if rng.random() < 0.70:
                tokens.extend(["FINS_BASIC", rng.choice(("SYM_X3", "SYM_X4", "SYM_X6"))])
        else:
            tank = rng.choice(mvp_tanks[2:] if prefer_booster else mvp_tanks)
            tokens.append(tank)
            if rng.random() < 0.35:
                tokens.append(rng.choice(mvp_tanks[:4]))
            if tank == "TANK_JUMBO64":
                eng = rng.choice(("ENG_SKIPPER", "ENG_MAINSAIL"))
            elif prefer_booster:
                eng = rng.choice(mvp_lower_eng)
            else:
                eng = rng.choice(mvp_upper_eng if rng.random() < 0.7 else mvp_lower_eng)
            tokens.append(eng)

            if prefer_booster and rng.random() < 0.35:
                tokens.extend([rng.choice(mvp_srbs), rng.choice(("SYM_X2", "SYM_X3", "SYM_X4"))])
            if (prefer_booster or not top_stage) and rng.random() < 0.75:
                tokens.extend(["FINS_BASIC", rng.choice(("SYM_X2", "SYM_X3", "SYM_X4", "SYM_X6", "SYM_X8"))])
            elif top_stage and rng.random() < 0.15:
                tokens.append("FINS_BASIC")  # occasional lone fin for ERR_ROLL_SPIN contrast

        summary = parse_stage_tokens(tokens)
        try:
            stage_layout(summary.items, top_stage=top_stage)
            return tokens
        except ValueError:
            continue

    fallback = [payload_tok or "PAYLOAD_1.2T", "TANK_FLT400", "ENG_TERRIER"]
    if not top_stage:
        fallback = [payload_tok or "PAYLOAD_3.0T", "DECOUPLER", "TANK_FLT800", "ENG_SWIVEL", "FINS_BASIC", "SYM_X4"]
    return fallback


def _sample_extended_stage(
    rng: random.Random,
    pools: _CatalogPools,
    *,
    top_stage: bool,
    payload_tok: str | None = None,
    prefer_booster: bool = False,
    forced_part: PartSpec | None = None,
) -> list[str]:
    """Generate a physically coherent assembly across the full 238-part catalog."""
    tokens: list[str] = []
    if payload_tok is not None:
        tokens.append(payload_tok)
    elif forced_part is not None and forced_part.category in ("probe", "command_pod"):
        tokens.append(forced_part.token)
    elif rng.random() < 0.55:
        tenths = rng.choice([2, 4, 6, 8, 10, 12, 15, 20, 25, 35, 50, 75, 95])
        tokens.append(get_payload_token(tenths / 10.0))
    else:
        tokens.append(rng.choice(pools.pods_and_probes).token)

    if not top_stage or rng.random() < 0.30:
        tokens.append(rng.choice(pools.decouplers).token)

    # Determine propulsion family (respecting forced_part if supplied for 100% coverage).
    mode = "lfo"
    if forced_part is not None:
        if forced_part.token == "ENG_NERV" or forced_part.propellant == "LiquidFuel":
            mode = "nuclear"
        elif forced_part.token == "ENG_DAWN" or forced_part.propellant == "XenonGas":
            mode = "ion"
        elif forced_part.token == "ENG_PUFF" or forced_part.propellant == "MonoPropellant":
            mode = "monoprop"
        elif forced_part.category == "srb":
            mode = "srb"
    else:
        r = rng.random()
        if prefer_booster:
            mode = "srb" if r < 0.16 else "lfo"
        elif r < 0.08:
            mode = "nuclear"
        elif r < 0.16:
            mode = "ion"
        elif r < 0.24:
            mode = "monoprop"
        elif r < 0.36:
            mode = "srb"

    if mode == "nuclear":
        tank = (
            forced_part
            if forced_part and forced_part.category == "fuel_tank" and forced_part.propellant == "LiquidFuel"
            else rng.choice(pools.lf_tanks)
        )
        tokens.append(tank.token)
        if rng.random() < 0.45:
            tokens.append(rng.choice(pools.lf_tanks).token)
        tokens.append("ENG_NERV")
        if rng.random() < 0.5:
            tokens.append(rng.choice(pools.thermal).token)
    elif mode == "ion":
        tank = (
            forced_part
            if forced_part and forced_part.category == "fuel_tank" and forced_part.propellant == "XenonGas"
            else rng.choice(pools.xenon_tanks)
        )
        tokens.append(tank.token)
        if "srf" in tank.bulkhead and rng.random() < 0.6:
            tokens.append(rng.choice(SMALL_SYMMETRY_OPTIONS))
        tokens.append("ENG_DAWN")
        pwr = rng.choice(pools.radial_electrical or pools.electrical)
        tokens.append(pwr.token)
        if "srf" in pwr.bulkhead and rng.random() < 0.7:
            tokens.append(rng.choice(SMALL_SYMMETRY_OPTIONS))
        if rng.random() < 0.6:
            tokens.append(rng.choice(pools.antennas).token)
    elif mode == "monoprop":
        tank = (
            forced_part
            if forced_part and forced_part.category == "fuel_tank" and forced_part.propellant == "MonoPropellant"
            else rng.choice(pools.mono_tanks)
        )
        tokens.append(tank.token)
        if "srf" in tank.bulkhead and rng.random() < 0.5:
            tokens.append(rng.choice(SMALL_SYMMETRY_OPTIONS))
        tokens.append("ENG_PUFF")
        if rng.random() < 0.5:
            tokens.extend([rng.choice(pools.rcs).token, rng.choice(SMALL_SYMMETRY_OPTIONS)])
    elif mode == "srb":
        srb = forced_part if forced_part and forced_part.category == "srb" else rng.choice(pools.srbs)
        if getattr(srb, "attach_mode", "") == "radial":
            # Radial-only booster (e.g. SRB_SEPRATRON) needs a core tank/stack SRB to mount on.
            tokens.append(rng.choice(pools.lfo_tanks).token)
            tokens.append(rng.choice(pools.lfo_engines).token)
            tokens.extend([srb.token, rng.choice(SMALL_SYMMETRY_OPTIONS)])
        else:
            tokens.append(srb.token)
        if rng.random() < 0.6:
            tokens.extend([rng.choice(pools.fins).token, rng.choice(RADIAL_SYMMETRY_OPTIONS)])
    else:
        # LFO mode — pick bulkhead-matched tank + engine when possible
        if forced_part and forced_part.category == "fuel_tank" and forced_part.propellant == "LFO":
            tank = forced_part
            bulks = [b.strip() for b in tank.bulkhead.split(",") if b.strip() != "srf"]
            cand_engs = [e for b in bulks for e in pools.by_bulkhead_lfo_engines.get(b, [])]
            eng = rng.choice(cand_engs or pools.lfo_engines)
        elif forced_part and forced_part.category == "liquid_engine" and forced_part.propellant == "LFO":
            eng = forced_part
            bulks = [b.strip() for b in eng.bulkhead.split(",") if b.strip() != "srf"]
            cand_tanks = [t for b in bulks for t in pools.by_bulkhead_lfo_tanks.get(b, [])]
            tank = rng.choice(cand_tanks or pools.lfo_tanks)
        else:
            size_choice = rng.choice(("size0", "size1", "size1p5", "size2", "size3", "size4"))
            tanks_sz = pools.by_bulkhead_lfo_tanks.get(size_choice, pools.lfo_tanks)
            engs_sz = pools.by_bulkhead_lfo_engines.get(size_choice, pools.lfo_engines)
            tank = rng.choice(tanks_sz)
            eng = rng.choice(engs_sz)

        tokens.append(tank.token)
        if "srf" in tank.bulkhead and tank.m_wet < 1.0 and rng.random() < 0.25:
            tokens.append(rng.choice(SMALL_SYMMETRY_OPTIONS))
        elif rng.random() < 0.30:
            tokens.append(rng.choice(pools.lfo_tanks).token)

        tokens.append(eng.token)
        if "srf" in eng.bulkhead and eng in pools.radial_lfo_engines and rng.random() < 0.35:
            tokens.append(rng.choice(SMALL_SYMMETRY_OPTIONS))

        if (prefer_booster or not top_stage) and rng.random() < 0.35:
            srb = rng.choice(pools.radial_srbs)
            tokens.extend([srb.token, rng.choice(SMALL_SYMMETRY_OPTIONS)])
            if rng.random() < 0.5:
                tokens.append(rng.choice(pools.radial_decouplers).token)
        if (prefer_booster or not top_stage or rng.random() < 0.35):
            fin = rng.choice(pools.fins)
            if rng.random() < 0.88:
                tokens.extend([fin.token, rng.choice(RADIAL_SYMMETRY_OPTIONS)])
            else:
                tokens.append(fin.token)

    # Sprinkle optional accessories (or ensure forced_part is included cleanly)
    if forced_part is not None and forced_part.token not in tokens:
        if forced_part.category in ("aero_fin", "landing", "thermal", "electrical", "science", "antenna") or forced_part.token.startswith("RCS_"):
            tokens.append(forced_part.token)
            if "srf" in forced_part.bulkhead and rng.random() < 0.55:
                tokens.append(rng.choice(SMALL_SYMMETRY_OPTIONS))
        else:
            tokens.insert(1 if len(tokens) > 1 else 0, forced_part.token)

    optional_pools = [
        (0.30, pools.reaction_wheels, False),
        (0.25, pools.nosecones if rng.random() < 0.6 else pools.fairings, False),
        (0.20, pools.recovery, False),
        (0.25, pools.electrical, True),
        (0.20, pools.antennas, False),
        (0.20, pools.science, False),
        (0.15, pools.structural, False),
        (0.10, pools.service_bays, False),
        (0.10, pools.docking, False),
        (0.10, pools.landing, True),
        (0.10, pools.thermal, False),
        (0.10, pools.rcs, True),
    ]
    for prob, pool, allow_sym in optional_pools:
        if pool and rng.random() < prob and len(tokens) < 14:
            item = rng.choice(pool)
            if item.token not in tokens:
                tokens.append(item.token)
                if allow_sym and "srf" in item.bulkhead and rng.random() < 0.5:
                    tokens.append(rng.choice(SMALL_SYMMETRY_OPTIONS))

    # Avoid placing a non-part token adjacent to SYM_X* (already guaranteed by construction)
    # and ensure at least one fuel tank or SRB or fueled engine exists so dV/TWR are meaningful.
    return tokens


def _render_calc_stage_block(
    tokens: list[str],
    summary: ParsedStageSummary,
    template_id: int,
    joiner: str = " + ",
) -> str:
    """Format one stage's [CALC] prompt and exact analytical outputs matching Floors 5-6."""
    prompt = f"Stage assembly: {joiner.join(tokens)} [CALC]"
    if template_id == 1:
        return (
            f"{prompt} -> "
            f"m_wet={summary.m_wet:.3f}t, m_dry={summary.m_dry:.3f}t, cost={summary.cost}, "
            f"thrust_asl={summary.thrust_asl:.2f}kN, thrust_vac={summary.thrust_vac:.2f}kN, "
            f"Isp_vac={summary.isp_vac:.1f}s, TWR_asl={summary.twr_asl:.2f}, "
            f"TWR_vac={summary.twr_vac:.2f}, G_max={summary.g_max:.2f}, dV_vac={summary.dv_vac:.0f}m/s."
        )

    lines = [
        prompt,
        f"Mass summary: m_wet = {summary.m_wet:.3f} t, m_dry = {summary.m_dry:.3f} t, cost = {summary.cost}.",
        f"Thrust & Efficiency: thrust_asl = {summary.thrust_asl:.2f} kN, thrust_vac = {summary.thrust_vac:.2f} kN, Isp_vac = {summary.isp_vac:.1f} s.",
        f"Performance on Kerbin: TWR_asl = {summary.twr_asl:.2f}, TWR_vac = {summary.twr_vac:.2f}, G_max = {summary.g_max:.2f}, dV_vac = {summary.dv_vac:.0f} m/s.",
    ]
    if template_id == 2:
        # Assessment must NEVER emit extra part tokens so Floor 5 remains uncontaminated.
        if summary.thrust_vac <= 0.0:
            twr_note = "Passive stage with zero propulsion."
        elif summary.twr_asl >= 1.2:
            twr_note = f"Liftoff TWR OK (TWR_asl = {summary.twr_asl:.2f} >= 1.2)."
        elif summary.twr_asl >= 1.0:
            twr_note = f"Marginal sea-level liftoff (TWR_asl = {summary.twr_asl:.2f}); higher thrust advised."
        elif summary.twr_vac >= 0.3:
            twr_note = f"Vacuum/upper stage only (TWR_asl = {summary.twr_asl:.2f} < 1.0, TWR_vac = {summary.twr_vac:.2f})."
        else:
            twr_note = f"Low-thrust orbital/deep-space stage (TWR_vac = {summary.twr_vac:.2f})."

        if summary.max_gimbal_deg > 0.0 or summary.has_reaction_wheel:
            ctrl_note = "Attitude authority present via gimbal or reaction wheel."
        else:
            ctrl_note = "No active gimbal or dedicated reaction wheel in stage."
        lines.append(f"Assessment: {twr_note} {ctrl_note}")

    return "\n".join(lines)


def _canonical_key(stages: Sequence[Sequence[str]]) -> tuple[tuple[str, ...], ...]:
    return tuple(tuple(st) for st in stages)


def _build_coverage_seeds(rng: random.Random, pools: _CatalogPools) -> list[tuple[list[list[str]], str]]:
    """Create deterministic seed assemblies covering all 238 parts in KSP_PARTS_CATALOG."""
    seeds: list[tuple[list[list[str]], str]] = []
    for part in KSP_PARTS_CATALOG.values():
        is_mvp = part.token in MVP_PART_TOKENS
        if is_mvp:
            # Build an MVP stage containing this part
            toks = _sample_mvp_stage(rng, top_stage=True)
            if part.token not in toks:
                if part.token in ("TANK_FLT100", "TANK_FLT200", "TANK_FLT400", "TANK_FLT800", "TANK_JUMBO64"):
                    toks = ["PAYLOAD_1.2T", part.token, "ENG_SKIPPER" if part.token == "TANK_JUMBO64" else "ENG_SWIVEL"]
                elif part.token in ("ENG_TERRIER", "ENG_SWIVEL", "ENG_RELIANT", "ENG_SKIPPER", "ENG_MAINSAIL"):
                    tank = "TANK_JUMBO64" if part.token in ("ENG_SKIPPER", "ENG_MAINSAIL") else "TANK_FLT800"
                    toks = ["PAYLOAD_1.5T", tank, part.token, "FINS_BASIC", "SYM_X4"]
                elif part.token in ("SRB_FLEA", "SRB_HAMMER", "SRB_THUMPER"):
                    toks = ["PAYLOAD_0.8T", part.token, "FINS_BASIC", "SYM_X4"]
                elif part.token == "DECOUPLER":
                    toks = ["PAYLOAD_1.5T", "DECOUPLER", "TANK_FLT800", "ENG_SWIVEL", "FINS_BASIC", "SYM_X4"]
                elif part.token == "FINS_BASIC":
                    toks = ["PAYLOAD_1.0T", "TANK_FLT400", "ENG_SWIVEL", "FINS_BASIC", "SYM_X4"]
                elif part.token == "REACTION_WHEEL":
                    toks = ["PAYLOAD_1.0T", "REACTION_WHEEL", "TANK_FLT400", "ENG_RELIANT", "FINS_BASIC", "SYM_X4"]
                elif part.token in ("NOSECONE_AERO", "PARACHUTE_MK16", "HEATSHIELD_1M"):
                    toks = ["PAYLOAD_1.0T", part.token, "TANK_FLT400", "ENG_TERRIER"]
            seeds.append(([toks], "mvp_single"))
        else:
            toks = _sample_extended_stage(rng, pools, top_stage=True, forced_part=part)
            seeds.append(([toks], "extended_single"))
    return seeds


def generate_synthetic_calc_dataset(
    total_examples: int,
    holdout_eval_count: int = 1000,
    mvp_ratio: float = 0.30,
    multistage_ratio: float = 0.25,
    val_ratio: float = 0.03,
    seed: int = 1337,
) -> tuple[list[dict[str, str]], list[dict[str, str]], list[dict[str, Any]], dict[str, Any]]:
    """Generate deduplicated single/multi-stage [CALC] examples with strict holdout split."""
    rng = random.Random(seed)
    pools = _CatalogPools()
    mvp_set = set(MVP_PART_TOKENS)

    seen_keys: set[tuple[tuple[str, ...], ...]] = set()
    records: list[dict[str, Any]] = []

    def _add_record(stages: list[list[str]], category_tag: str) -> bool:
        key = _canonical_key(stages)
        if key in seen_keys:
            return False
        seen_keys.add(key)
        records.append({"stages": stages, "category": category_tag})
        return True

    # 1. Seed guaranteed coverage for all 238 parts.
    for stages, tag in _build_coverage_seeds(rng, pools):
        _add_record(stages, tag)

    # 2. Fill target_examples with stratified sampling.
    max_attempts = total_examples * 6 + 1000
    attempts = 0
    while len(records) < total_examples and attempts < max_attempts:
        attempts += 1
        is_mvp = rng.random() < mvp_ratio
        is_multi = rng.random() < multistage_ratio

        if not is_multi:
            if is_mvp:
                toks = _sample_mvp_stage(rng, top_stage=True)
                tag = "with_sym" if any(t in SYMMETRY_TOKENS for t in toks) else "mvp_single"
            else:
                toks = _sample_extended_stage(rng, pools, top_stage=True)
                tag = "with_sym" if any(t in SYMMETRY_TOKENS for t in toks) else "extended_single"
            _add_record([toks], tag)
        else:
            # Build 2-stage rocket: Stage 2 (upper <= 10.0 t) -> [STAGE_SEP] -> Stage 1 (carries PAYLOAD_X.YT)
            if is_mvp:
                s2 = _sample_mvp_stage(rng, top_stage=True)
            else:
                s2 = _sample_extended_stage(rng, pools, top_stage=True)
            s2_sum = parse_stage_tokens(s2)
            if s2_sum.m_wet < 0.1 or s2_sum.m_wet > 10.0:
                continue
            carry_payload = get_payload_token(s2_sum.m_wet)
            if is_mvp:
                s1 = _sample_mvp_stage(rng, top_stage=False, payload_tok=carry_payload, prefer_booster=True)
            else:
                s1 = _sample_extended_stage(
                    rng, pools, top_stage=False, payload_tok=carry_payload, prefer_booster=True
                )
            _add_record([s2, s1], "multistage")

    rng.shuffle(records)

    # Strict holdout split before text rendering -> zero leakage of identical assemblies.
    val_count = max(1, round(len(records) * val_ratio)) if len(records) > 20 else max(1, len(records) // 10)
    val_records = records[:val_count]
    train_records = records[val_count:]

    # Build stratified holdout eval subset from val_records (guaranteed unseen in train).
    by_tag: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in val_records:
        stages = rec["stages"]
        if len(stages) > 1:
            tag = "multistage"
        elif any(t in SYMMETRY_TOKENS for t in stages[0]):
            tag = "with_sym"
        elif all(t in mvp_set or t.startswith("PAYLOAD_") for t in stages[0]):
            tag = "mvp_single"
        else:
            tag = "extended_single"
        by_tag[tag].append({**rec, "eval_tag": tag})

    holdout_records: list[dict[str, Any]] = []
    tags_order = ["mvp_single", "extended_single", "with_sym", "multistage"]
    per_tag_quota = max(1, holdout_eval_count // len(tags_order))
    leftover: list[dict[str, Any]] = []
    for tag in tags_order:
        bucket = by_tag.get(tag, [])
        holdout_records.extend(bucket[:per_tag_quota])
        leftover.extend(bucket[per_tag_quota:])
    if len(holdout_records) < holdout_eval_count and leftover:
        holdout_records.extend(leftover[: holdout_eval_count - len(holdout_records)])
    holdout_records = holdout_records[:holdout_eval_count]

    def _render_record(rec: dict[str, Any], force_canonical: bool = False) -> tuple[str, list[dict[str, Any]]]:
        stages = rec["stages"]
        if force_canonical:
            template_id = 0
            joiner = " + "
        else:
            r_tmpl = rng.random()
            template_id = 0 if r_tmpl < 0.55 else (1 if r_tmpl < 0.80 else 2)
            joiner = " + " if rng.random() < 0.90 else " "

        blocks: list[str] = []
        stage_meta: list[dict[str, Any]] = []
        total_dv = 0.0
        for toks in stages:
            summary = parse_stage_tokens(toks)
            total_dv += summary.dv_vac
            blocks.append(_render_calc_stage_block(toks, summary, template_id=template_id, joiner=joiner))
            stage_meta.append(
                {
                    "tokens": toks,
                    "prompt": f"Stage assembly: {' + '.join(toks)} [CALC]",
                    "m_wet": summary.m_wet,
                    "m_dry": summary.m_dry,
                    "cost": summary.cost,
                    "thrust_asl": summary.thrust_asl,
                    "thrust_vac": summary.thrust_vac,
                    "isp_vac": summary.isp_vac,
                    "twr_asl": summary.twr_asl,
                    "twr_vac": summary.twr_vac,
                    "g_max": summary.g_max,
                    "dv_vac": summary.dv_vac,
                }
            )
        text = "\n[STAGE_SEP]\n".join(blocks)
        if len(stages) > 1 and not force_canonical and rng.random() < 0.5:
            text += f"\nCombined 2-stage vacuum delta-v = {total_dv:.0f} m/s."
        return text, stage_meta

    train_docs: list[dict[str, str]] = []
    part_counts: Counter[str] = Counter()
    for rec in train_records:
        txt, _ = _render_record(rec, force_canonical=False)
        train_docs.append({"text": txt, "source": "synthetic_calc"})
        for st in rec["stages"]:
            for tok in st:
                if tok in KSP_PARTS_CATALOG:
                    part_counts[tok] += 1

    val_docs: list[dict[str, str]] = []
    for rec in val_records:
        txt, _ = _render_record(rec, force_canonical=False)
        val_docs.append({"text": txt, "source": "synthetic_calc"})
        for st in rec["stages"]:
            for tok in st:
                if tok in KSP_PARTS_CATALOG:
                    part_counts[tok] += 1

    holdout_eval_rows: list[dict[str, Any]] = []
    for idx, rec in enumerate(holdout_records):
        full_txt, stage_meta = _render_record(rec, force_canonical=True)
        holdout_eval_rows.append(
            {
                "id": idx,
                "category": rec.get("eval_tag", rec["category"]),
                "stages": stage_meta,
                "reference_text": full_txt,
            }
        )

    calc_stats = {
        "total_unique_assemblies": len(records),
        "train_calc_docs": len(train_docs),
        "val_calc_docs": len(val_docs),
        "holdout_eval_count": len(holdout_eval_rows),
        "catalog_parts_covered": len(part_counts),
        "catalog_parts_total": len(KSP_PARTS_CATALOG),
        "missing_catalog_parts": sorted(set(KSP_PARTS_CATALOG.keys()) - set(part_counts.keys())),
        "holdout_breakdown": dict(Counter(r["category"] for r in holdout_eval_rows)),
    }
    return train_docs, val_docs, holdout_eval_rows, calc_stats


def is_clean_replay_text(text: str) -> bool:
    """Filter out residual Stage 1 web-blog markdown artifacts."""
    if not text or len(text) < 200:
        return False
    return not any(marker in text for marker in REPLAY_NOISE_MARKERS)


def load_clean_replay_docs(
    pretrain_jsonl: Path,
    target_tokens: int,
    tokenizer: Tokenizer,
    seed: int = 1337,
) -> tuple[list[dict[str, str]], int]:
    """Load clean Stage 1 physics/math documents up to `target_tokens` (line-by-line JSONL read)."""
    if target_tokens <= 0 or not pretrain_jsonl.is_file():
        return [], 0

    candidates: list[str] = []
    with open(pretrain_jsonl, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("source") == "ksp_terms":
                continue
            txt = str(row.get("text", ""))
            if is_clean_replay_text(txt):
                candidates.append(txt)

    rng = random.Random(seed)
    rng.shuffle(candidates)

    selected: list[dict[str, str]] = []
    accum_tokens = 0
    batch_size = 256
    for idx in range(0, len(candidates), batch_size):
        batch = candidates[idx : idx + batch_size]
        encs = tokenizer.encode_batch(batch)
        for txt, enc in zip(batch, encs, strict=True):
            n_tok = len(enc.ids) + 2  # includes <s> and </s>
            selected.append({"text": txt, "source": "stage1_replay"})
            accum_tokens += n_tok
            if accum_tokens >= target_tokens:
                return selected, accum_tokens
    return selected, accum_tokens


def _count_doc_tokens(docs: Sequence[dict[str, str]], tokenizer: Tokenizer, batch_size: int = 1024) -> int:
    """Count exact token count (including <s> and </s>) across documents."""
    total = 0
    for idx in range(0, len(docs), batch_size):
        texts = [d["text"] for d in docs[idx : idx + batch_size]]
        encs = tokenizer.encode_batch(texts)
        total += sum(len(e.ids) + 2 for e in encs)
    return total


def _pack_jsonl_to_bin(
    jsonl_path: Path,
    bin_path: Path,
    tokenizer: Tokenizer,
    bos_id: int,
    eos_id: int,
    batch_size: int = 1024,
    show_progress: bool = True,
) -> dict[str, int]:
    """Batch-encode JSONL documents wrapped in [bos_id, ...ids, eos_id] into uint16 .bin."""
    bin_path.parent.mkdir(parents=True, exist_ok=True)
    total_tokens = 0
    tokens_by_source: Counter[str] = Counter()
    batch_texts: list[str] = []
    batch_sources: list[str] = []

    def _flush(dst_file: Any) -> int:
        encs = tokenizer.encode_batch(batch_texts)
        flat: list[int] = []
        for enc, src in zip(encs, batch_sources, strict=True):
            n = len(enc.ids) + 2
            tokens_by_source[src] += n
            flat.append(bos_id)
            flat.extend(enc.ids)
            flat.append(eos_id)
        arr = np.asarray(flat, dtype=np.uint16)
        arr.tofile(dst_file)
        return int(arr.size)

    with (
        open(jsonl_path, "r", encoding="utf-8") as src_f,
        open(bin_path, "wb") as dst_f,
        tqdm(desc=f"Packing {jsonl_path.name}", unit="doc", disable=not show_progress) as pbar,
    ):
        for line in src_f:
            if not line.strip():
                continue
            row = json.loads(line)
            batch_texts.append(row["text"])
            batch_sources.append(row.get("source", "unknown"))
            if len(batch_texts) >= batch_size:
                total_tokens += _flush(dst_f)
                pbar.update(len(batch_texts))
                batch_texts.clear()
                batch_sources.clear()
        if batch_texts:
            total_tokens += _flush(dst_f)
            pbar.update(len(batch_texts))

    return {"total_tokens": total_tokens, **dict(tokens_by_source)}


def _split_docs_train_val(
    docs: Sequence[dict[str, str]], val_ratio: float, seed: int
) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    """Deterministically split a small list of documents into train and val."""
    items = list(docs)
    if not items:
        return [], []
    rng = random.Random(seed)
    rng.shuffle(items)
    if len(items) == 1:
        return items, []
    n_val = max(1, round(len(items) * val_ratio))
    return items[n_val:], items[:n_val]


def build_midtrain_dataset(
    config_path: Path | str,
    mode: str = "full",
    use_wiki_api: bool | None = None,
    tokenize: bool = True,
    show_progress: bool = True,
) -> dict[str, Any]:
    """Build Stage 2 Midtrain JSONL datasets, holdout eval set, and uint16 .bin shards."""
    t0 = time.monotonic()
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    if mode not in cfg["modes"]:
        raise ValueError(f"Unknown mode {mode!r}; expected one of {list(cfg['modes'].keys())}")

    out_cfg = cfg["output"]
    mode_cfg = cfg["modes"][mode]
    src_cfg = cfg["sources"]
    calc_cfg = cfg["calc_generator"]
    replay_cfg = cfg["replay"]
    ds_cfg = cfg["dataset"]

    seed = int(ds_cfg.get("seed", 1337))
    val_ratio = float(ds_cfg.get("val_ratio", 0.03))
    dataset_dir = Path(out_cfg["dataset_dir"])
    dataset_dir.mkdir(parents=True, exist_ok=True)

    tok_path = Path(out_cfg["tokenizer_path"])
    if not tok_path.is_file():
        raise FileNotFoundError(f"Tokenizer file not found: {tok_path}")
    tokenizer = Tokenizer.from_file(str(tok_path))
    bos_id = tokenizer.token_to_id("<s>")
    eos_id = tokenizer.token_to_id("</s>")
    if bos_id is None or eos_id is None:
        raise ValueError("Tokenizer must contain <s> and </s>")

    # Source A1: Deterministic KSP Encyclopedia + 238 Part Cards
    encyc_base = generate_ksp_encyclopedia_docs(repeat=1)
    encyc_train_base, encyc_val = _split_docs_train_val(encyc_base, val_ratio=val_ratio, seed=seed + 1)
    encyc_repeat = int(mode_cfg.get("encyclopedia_repeat", src_cfg["encyclopedia"].get("repeat", 8)))
    encyc_train: list[dict[str, str]] = []
    for _ in range(max(1, encyc_repeat)):
        encyc_train.extend(dict(d) for d in encyc_train_base)

    # Source A2: Optional KSP Wiki API
    wiki_cfg = src_cfg["wiki_api"]
    wiki_enabled = bool(wiki_cfg.get("enabled", True)) if use_wiki_api is None else use_wiki_api
    wiki_titles = list(wiki_cfg.get("page_titles", []))[: int(mode_cfg.get("max_wiki_pages", 50))]
    wiki_docs = fetch_ksp_wiki_docs(
        cache_path=dataset_dir / out_cfg.get("wiki_cache_file", "ksp_wiki_cache.jsonl"),
        page_titles=wiki_titles,
        enabled=wiki_enabled,
        timeout_s=float(wiki_cfg.get("timeout_s", 8.0)),
        max_chunk_chars=int(wiki_cfg.get("max_chunk_chars", 4000)),
    )
    wiki_train, wiki_val = _split_docs_train_val(wiki_docs, val_ratio=val_ratio, seed=seed + 2)

    # Source B: Local KSP VAB .craft parser
    craft_cfg = src_cfg["craft_parser"]
    craft_base = collect_local_craft_docs(
        ksp_dir=src_cfg["ksp_install_dir"],
        min_mapped_ratio=float(craft_cfg.get("min_mapped_ratio", 0.70)),
        min_mapped_parts=int(craft_cfg.get("min_mapped_parts", 3)),
        repeat=1,
    )
    craft_train_base, craft_val = _split_docs_train_val(craft_base, val_ratio=val_ratio, seed=seed + 3)
    craft_repeat = int(mode_cfg.get("craft_repeat", craft_cfg.get("repeat", 12)))
    craft_train: list[dict[str, str]] = []
    for _ in range(max(1, craft_repeat)):
        craft_train.extend(dict(d) for d in craft_train_base)

    # Source C: Synthetic [CALC] stage calculations with strict assembly holdout
    calc_train, calc_val, holdout_rows, calc_stats = generate_synthetic_calc_dataset(
        total_examples=int(mode_cfg["calc_examples"]),
        holdout_eval_count=int(mode_cfg["holdout_eval_count"]),
        mvp_ratio=float(calc_cfg.get("mvp_ratio", 0.30)),
        multistage_ratio=float(calc_cfg.get("multistage_ratio", 0.25)),
        val_ratio=float(calc_cfg.get("val_ratio", val_ratio)),
        seed=int(calc_cfg.get("seed", seed)),
    )

    new_ksp_train = [*encyc_train, *wiki_train, *craft_train, *calc_train]
    new_ksp_val = [*encyc_val, *wiki_val, *craft_val, *calc_val]

    # Source D: Stage 1 Data Replay tuned to target_token_ratio (default 0.30)
    replay_ratio = float(replay_cfg.get("target_token_ratio", 0.30))
    replay_src = Path(replay_cfg["source_jsonl"])
    new_train_tokens = _count_doc_tokens(new_ksp_train, tokenizer)
    target_replay_tokens = (
        round(new_train_tokens * (replay_ratio / max(1e-6, 1.0 - replay_ratio)))
        if 0.0 < replay_ratio < 0.9
        else 0
    )
    replay_train, actual_replay_tokens = load_clean_replay_docs(
        replay_src, target_tokens=target_replay_tokens, tokenizer=tokenizer, seed=seed + 4
    )

    train_docs = [*new_ksp_train, *replay_train]
    val_docs = list(new_ksp_val)

    # Deduplicate exact text only within val? No, keep intentional repeats of encyc/craft in train.
    rng = random.Random(seed)
    rng.shuffle(train_docs)
    rng.shuffle(val_docs)

    train_jsonl = dataset_dir / out_cfg["train_file"]
    val_jsonl = dataset_dir / out_cfg["val_file"]
    holdout_jsonl = dataset_dir / out_cfg["calc_holdout_file"]
    stats_path = dataset_dir / out_cfg["stats_file"]

    with open(train_jsonl, "w", encoding="utf-8") as f:
        f.writelines(json.dumps(doc, ensure_ascii=False) + "\n" for doc in train_docs)

    with open(val_jsonl, "w", encoding="utf-8") as f:
        f.writelines(json.dumps(doc, ensure_ascii=False) + "\n" for doc in val_docs)

    with open(holdout_jsonl, "w", encoding="utf-8") as f:
        f.writelines(json.dumps(row, ensure_ascii=False) + "\n" for row in holdout_rows)

    source_doc_counts = dict(Counter(d["source"] for d in train_docs))
    stats: dict[str, Any] = {
        "mode": mode,
        "elapsed_seconds": round(time.monotonic() - t0, 2),
        "train_docs": len(train_docs),
        "val_docs": len(val_docs),
        "holdout_eval_count": len(holdout_rows),
        "train_docs_by_source": source_doc_counts,
        "val_docs_by_source": dict(Counter(d["source"] for d in val_docs)),
        "new_ksp_train_tokens_est": new_train_tokens,
        "target_replay_tokens": target_replay_tokens,
        "actual_replay_tokens": actual_replay_tokens,
        "calc_stats": calc_stats,
        "craft_unique_files": len(craft_base),
        "wiki_chunks": len(wiki_docs),
        "files": {
            "train_jsonl": str(train_jsonl),
            "val_jsonl": str(val_jsonl),
            "calc_holdout": str(holdout_jsonl),
        },
    }

    if tokenize:
        train_bin = dataset_dir / out_cfg["train_bin_file"]
        val_bin = dataset_dir / out_cfg["val_bin_file"]
        train_pack_stats = _pack_jsonl_to_bin(
            train_jsonl, train_bin, tokenizer, bos_id=bos_id, eos_id=eos_id, show_progress=show_progress
        )
        val_pack_stats = _pack_jsonl_to_bin(
            val_jsonl, val_bin, tokenizer, bos_id=bos_id, eos_id=eos_id, show_progress=show_progress
        )
        total_train_tok = train_pack_stats["total_tokens"]
        replay_tok = train_pack_stats.get("stage1_replay", 0)
        stats.update(
            {
                "tokenizer_path": str(tok_path),
                "train_tokens": total_train_tok,
                "val_tokens": val_pack_stats["total_tokens"],
                "train_tokens_by_source": {k: v for k, v in train_pack_stats.items() if k != "total_tokens"},
                "actual_replay_token_ratio": round(replay_tok / max(1, total_train_tok), 4),
                "train_bin_bytes": train_bin.stat().st_size,
                "val_bin_bytes": val_bin.stat().st_size,
            }
        )
        stats["files"]["train_bin"] = str(train_bin)
        stats["files"]["val_bin"] = str(val_bin)

    stats_path.write_text(json.dumps(stats, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Stage 2 Midtrain dataset and uint16 .bin shards.")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/stage2_midtrain.yaml"),
        help="Path to stage2_midtrain.yaml",
    )
    parser.add_argument(
        "--mode",
        choices=("sample", "full"),
        default="full",
        help="Dataset size mode: 'sample' (~2k calc) or 'full' (150k calc).",
    )
    parser.add_argument(
        "--no-wiki",
        action="store_true",
        help="Disable online KSP Wiki API requests (use cache or deterministic encyclopedia only).",
    )
    parser.add_argument(
        "--tokenize",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Pack JSONL into uint16 .bin shards (default: True).",
    )
    args = parser.parse_args()

    stats = build_midtrain_dataset(
        config_path=args.config,
        mode=args.mode,
        use_wiki_api=(False if args.no_wiki else None),
        tokenize=args.tokenize,
        show_progress=True,
    )
    print(json.dumps(stats, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
