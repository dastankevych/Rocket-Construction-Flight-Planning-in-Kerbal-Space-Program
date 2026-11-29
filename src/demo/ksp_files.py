"""Read-only helpers for a local KSP install: ConfigNode parsing, part configs, craft templates."""

from __future__ import annotations

import os
import re
import sys
from pathlib import Path


def find_ksp_install() -> Path:
    """Locate a local KSP install via KSP_DIR or standard Steam paths across macOS/Windows/Linux."""
    env = os.environ.get("KSP_DIR", "").strip()
    if env:
        candidate = Path(env).expanduser()
        if (candidate / "GameData" / "Squad").is_dir():
            return candidate
    mac = (
        Path.home()
        / "Library"
        / "Application Support"
        / "Steam"
        / "steamapps"
        / "common"
        / "Kerbal Space Program"
    )
    win = Path(r"C:\Program Files (x86)\Steam\steamapps\common\Kerbal Space Program")
    linux = (
        Path.home()
        / ".local"
        / "share"
        / "Steam"
        / "steamapps"
        / "common"
        / "Kerbal Space Program"
    )
    for candidate in (mac, win, linux):
        if (candidate / "GameData" / "Squad").is_dir():
            return candidate
    if sys.platform == "darwin":
        return mac
    if sys.platform.startswith("win"):
        return win
    return linux


DEFAULT_KSP = find_ksp_install()


def parse_confignode(text: str) -> dict:
    """Minimal KSP ConfigNode parser -> {'values': [(key, value)], 'nodes': [(name, node)]}."""
    root: dict = {"values": [], "nodes": []}
    stack = [root]
    pending = None
    for raw in text.splitlines():
        line = raw.split("//", 1)[0].strip()
        while line:
            if line.startswith("{"):
                node = {"values": [], "nodes": []}
                stack[-1]["nodes"].append((pending or "", node))
                stack.append(node)
                pending, line = None, line[1:].strip()
            elif line.startswith("}"):
                if len(stack) > 1:
                    stack.pop()
                line = line[1:].strip()
            elif "=" in line and ("{" not in line or line.find("=") < line.find("{")):
                key, value = line.split("=", 1)
                value = value.strip()
                closes = value.endswith("}") and "{" not in value
                stack[-1]["values"].append((key.strip(), value[:-1].strip() if closes else value))
                line = "}" if closes else ""
            else:
                m = re.match(r"([^{}]+?)\s*(\{.*)?$", line)
                pending, line = m.group(1).strip(), (m.group(2) or "").strip()
    return root


def values(node: dict, key: str) -> list[str]:
    return [v for k, v in node["values"] if k == key]


def value(node: dict, key: str, default: str | None = None) -> str | None:
    found = values(node, key)
    return found[0] if found else default


def children(node: dict, name: str) -> list[dict]:
    return [n for nm, n in node["nodes"] if nm == name]


def floats(text: str) -> list[float]:
    return [float(x) for x in re.split(r"[,\s]+", text.strip()) if x]


def read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8-sig", errors="replace")


def part_config_roots(ksp: Path) -> list[Path]:
    """Return existing Squad and MakingHistory Parts directories inside a KSP install."""
    candidates = [
        ksp / "GameData" / "Squad" / "Parts",
        ksp / "GameData" / "SquadExpansion" / "MakingHistory" / "Parts",
    ]
    return [p for p in candidates if p.is_dir()]


def load_part_configs(ksp: Path, names: set[str]) -> dict[str, dict]:
    """PART nodes from Squad & MakingHistory Parts keyed by part `name`."""
    found: dict[str, dict] = {}
    for root in part_config_roots(ksp):
        for cfg in sorted(root.rglob("*.cfg")):
            if "@thumbs" in cfg.parts:
                continue
            text = read_text(cfg)
            if not any(n in text for n in names):
                continue
            for nm, part in parse_confignode(text)["nodes"]:
                if nm != "PART":
                    continue
                name = value(part, "name")
                cat = (value(part, "category") or "").lower()
                tech = (value(part, "TechRequired") or "").lower()
                if cat == "none" or tech == "unresearchable":
                    continue
                if name in names:
                    found[name] = part
    return found


def craft_part_blocks(ksp: Path) -> dict[str, list[str]]:
    """Raw child-node text (EVENTS/ACTIONS/PARTDATA/MODULE/RESOURCE) of PART blocks in saved
    craft files, keyed by craft part name (e.g. 'fuelTank.long'). Stock ships come first."""
    groups = [
        sorted((ksp / "Ships").rglob("*.craft")),
        sorted((ksp / "GameData" / "SquadExpansion" / "MakingHistory" / "Ships").rglob("*.craft")),
        sorted((ksp / "GameData" / "Squad" / "Missions").rglob("*.craft")),
        sorted((ksp / "GameData" / "SquadExpansion").rglob("*.craft")),
        sorted((ksp / "saves").glob("*/Ships/*/*.craft")),
    ]
    seen_paths: set[Path] = set()
    files: list[Path] = []
    for group in groups:
        for path in group:
            # Our own exports (scripts/ksp_calibration/make_test_crafts.py) are not templates:
            # the output must not depend on what was exported on this machine before.
            if path.stem.startswith(("KSPSIM_", "KSPZOO_")):
                continue
            if path not in seen_paths:
                seen_paths.add(path)
                files.append(path)
    blocks: dict[str, list[str]] = {}
    for craft in files:
        lines = read_text(craft).splitlines()
        i = 0
        while i < len(lines):
            if lines[i].strip() == "PART" and i + 1 < len(lines) and lines[i + 1].strip() == "{":
                depth, j, name, body = 1, i + 2, None, []
                while j < len(lines) and depth > 0:
                    line = lines[j]
                    stripped = line.strip()
                    if stripped == "{":
                        depth += 1
                    elif stripped == "}":
                        depth -= 1
                    if depth == 1 and stripped.startswith("part = ") and name is None:
                        name = stripped[len("part = ") :].rsplit("_", 1)[0]
                    elif depth >= 2 or (
                        depth == 1 and stripped and "=" not in stripped and stripped != "}"
                    ):
                        body.append(line)
                    elif depth == 1 and stripped == "}" and body:
                        body.append(line)  # closing brace of a child node
                    j += 1
                if name and name not in blocks:
                    blocks[name] = body
                i = j
            else:
                i += 1
    return blocks
