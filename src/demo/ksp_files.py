"""Read-only helpers for a local KSP install: ConfigNode parsing, part configs, craft templates."""

from __future__ import annotations

import re
from pathlib import Path

DEFAULT_KSP = Path(r"C:\Program Files (x86)\Steam\steamapps\common\Kerbal Space Program")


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


def load_part_configs(ksp: Path, names: set[str]) -> dict[str, dict]:
    """PART nodes from GameData/Squad/Parts keyed by part `name` (only the requested names)."""
    found: dict[str, dict] = {}
    for cfg in (ksp / "GameData" / "Squad" / "Parts").rglob("*.cfg"):
        text = read_text(cfg)
        if not any(f"= {n}" in text or f"={n}" in text for n in names):
            continue
        for nm, part in parse_confignode(text)["nodes"]:
            name = value(part, "name")
            if nm == "PART" and name in names:
                found[name] = part
    return found


def craft_part_blocks(ksp: Path) -> dict[str, list[str]]:
    """Raw child-node text (EVENTS/ACTIONS/PARTDATA/MODULE/RESOURCE) of PART blocks in saved
    craft files, keyed by craft part name (e.g. 'fuelTank.long'). Stock ships come first."""
    files = sorted((ksp / "Ships").rglob("*.craft")) + sorted(
        (ksp / "saves").glob("*/Ships/*/*.craft")
    )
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
