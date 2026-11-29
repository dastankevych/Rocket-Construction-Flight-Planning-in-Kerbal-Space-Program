"""Export a `<rocket>` (stages_top_down tokens) to a KSP 1.12 .craft file (docs/07 demo bridge).

Geometry comes from the installed game's part configs (attach nodes x rescaleFactor), module and
resource state from craft files the game itself saved (stock ships first), so the output is a
genuine 1.12.5 craft: the stack is assembled node to node from the payload down, fins and SRBs are
surface-attached in radial symmetry, and staging is set so one key press drops a spent stage and
lights the next. Payload tokens are flown as a Mk1 Command Pod (0.8 t). Templates are sanitized:
thrust limiters 100 %, gimbals unlocked, tanks full.

    from demo.craft_export import KspInstall, rocket_to_craft
    craft_text = rocket_to_craft(rocket_json, "MY_ROCKET", KspInstall(path_to_ksp))
"""

from __future__ import annotations

import hashlib
import math
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from itertools import count, pairwise
from pathlib import Path
from typing import Any

from demo.ksp_files import DEFAULT_KSP, craft_part_blocks, floats, load_part_configs, value
from simulator.parts import (
    KSP_PARTS_CATALOG,
    PAYLOAD_CATALOG,
    PAYLOAD_CORES,
    fin_phi_deg,
    get_part_spec,
    parse_stage_tokens,
    payload_build,
    stage_layout,
)

# Simulator token -> KSP part config name (GameData/Squad/Parts).
KSP_PART_NAME: dict[str, str] = {
    "TANK_FLT100": "fuelTankSmallFlat",
    "TANK_FLT200": "fuelTankSmall",
    "TANK_FLT400": "fuelTank",
    "TANK_FLT800": "fuelTank_long",
    "TANK_JUMBO64": "Rockomax64_BW",
    "ENG_TERRIER": "liquidEngine3_v2",
    "ENG_SWIVEL": "liquidEngine2_v2",
    "ENG_RELIANT": "liquidEngine_v2",
    "ENG_SKIPPER": "engineLargeSkipper_v2",
    "ENG_MAINSAIL": "liquidEngineMainsail_v2",
    "SRB_FLEA": "solidBooster_sm_v2",
    "SRB_HAMMER": "solidBooster_v2",
    "SRB_THUMPER": "solidBooster1-1",
    "DECOUPLER": "Decoupler_1",
    "FINS_BASIC": "basicFin",
    "REACTION_WHEEL": "sasModule",
    "NOSECONE_AERO": "noseCone",
    "HEATSHIELD_1M": "HeatShield1",
    "PARACHUTE_MK16": "parachuteSingle",
}
# Parts never saved in any stock craft borrow the module state of their predecessor model
# (KSP matches module data by name and leaves modules without saved data at their defaults).
TEMPLATE_FALLBACK = {"liquidEngine2.v2": "liquidEngine2", "liquidEngine.v2": "liquidEngine"}
# Basic fin on a 1.25 m tank, as placed in the stock "Kerbal 1-5": its root sits this far inside
# the tank's surface (0.625 m radius), this high above the tank's bottom node; yaw = 180 deg -
# azimuth of the fin around the tank. Wider hosts (Jumbo-64) keep the same inset.
FIN_INSET_M = 0.625 - 0.622321188
FIN_ABOVE_BOTTOM_M = 0.48277504
SANITIZE = {
    "thrustPercentage": "100",
    "gimbalLimiter": "100",
    "gimbalLock": "False",
    "authorityLimiter": "100",
}
# Modules kept out of the staging sequence (as in their part configs): the heat shield's built-in
# decoupler and fairing would drop the payload, the parachute would open during the ascent.
STAGING_OFF = {"ModuleDecouple", "ModuleJettison", "ModuleParachute"}
STAGING_OFF_PARTS = ("HEATSHIELD_1M", "PARACHUTE_MK16")
# Template nodes that belong to the craft they were copied from: a command part's VESSELNAMING
# renames the whole vessel (the RC-001S template would launch as "Ariane 5").
DROP_NODES = {"VESSELNAMING"}


def craft_name(cfg_name: str) -> str:
    return cfg_name.replace("_", ".")


def cfg_name(token: str) -> str:
    if token in PAYLOAD_CATALOG:
        return payload_build(PAYLOAD_CATALOG[token].m_wet).core
    return KSP_PART_NAME[token]


class KspInstall:
    """Part configs and craft templates of a KSP install (read-only)."""

    def __init__(self, path: Path | str = DEFAULT_KSP) -> None:
        self.path = Path(path)
        names = set(KSP_PART_NAME.values()) | set(PAYLOAD_CORES)
        self.parts = load_part_configs(self.path, names)
        missing = names - set(self.parts)
        if missing:
            raise FileNotFoundError(f"Part configs not found in {self.path}: {sorted(missing)}")
        self.templates = craft_part_blocks(self.path)

    def node(self, cfg: str, key: str) -> tuple[float, float, float] | None:
        part = self.parts[cfg]
        raw = value(part, key)
        if raw is None:
            return None
        scale = float(value(part, "rescaleFactor", "1.25"))
        x, y, z = floats(raw)[:3]
        return (x * scale, y * scale, z * scale)

    def body(
        self, cname: str, *, fill: float = 1.0, locked: bool = False, staging: bool = True
    ) -> list[str]:
        block = self.templates.get(cname) or self.templates.get(TEMPLATE_FALLBACK.get(cname, ""))
        return sanitize(block or [], fill=fill, locked=locked, staging=staging)


def _drop_nodes(lines: list[str]) -> list[str]:
    """Template lines without the DROP_NODES blocks (header line, braces and content)."""
    out: list[str] = []
    i = 0
    while i < len(lines):
        nxt = lines[i + 1].strip() if i + 1 < len(lines) else ""
        if lines[i].strip() in DROP_NODES and nxt == "{":
            depth, i = 1, i + 2
            while i < len(lines) and depth:
                stripped = lines[i].strip()
                depth += (stripped == "{") - (stripped == "}")
                i += 1
            continue
        out.append(lines[i])
        i += 1
    return out


def sanitize(
    lines: list[str], *, fill: float = 1.0, locked: bool = False, staging: bool = True
) -> list[str]:
    """Neutralize per-craft settings in template module state and set every resource that has
    mass to `fill` x maxAmount (massless ElectricCharge stays full); `locked` turns its flow off
    (payload ballast the engines must not burn). Staging is on for every module, except that with
    `staging=False` the STAGING_OFF modules stay out of the sequence."""
    out: list[str] = []
    path: list[str] = []  # enclosing node names
    module = None
    pending = ""  # a bare line before "{" names the node
    for line in _drop_nodes(lines):
        stripped = line.strip()
        indent = line[: len(line) - len(line.lstrip())]
        if stripped == "{":
            path.append(pending)
            module = None
        elif stripped == "}":
            if path:
                path.pop()
            module = None
        elif "=" in stripped:
            key, _, val = (part.strip() for part in stripped.partition("="))
            node = path[-1] if path else ""
            if key == "name" and node == "MODULE":
                module = val
            if key in SANITIZE:
                line = f"{indent}{key} = {SANITIZE[key]}"
            elif key == "stagingEnabled":
                line = f"{indent}stagingEnabled = {staging or module not in STAGING_OFF}"
            elif key == "flowState" and node == "RESOURCE":
                line = f"{indent}flowState = {not locked}"
        elif stripped:
            pending = stripped
        out.append(line)
    text = "\n".join(out)

    def amount(m: re.Match[str]) -> str:
        name = re.search(r"\bname = (\S+)", m.group(0))
        frac = 1.0 if name and name.group(1) == "ElectricCharge" else fill
        return f"{m.group(1)}{_f(frac * float(m.group(4)))}{m.group(3)}{m.group(4)}"

    text = re.sub(  # inside each RESOURCE node: amount := fill x maxAmount
        r"(RESOURCE\s*\n\s*\{[^{}]*?\bamount = )([^\n]+)([^{}]*?\bmaxAmount = )([^\n]+)",
        amount,
        text,
    )
    return text.splitlines()


@dataclass(eq=False)
class CraftPart:
    token: str
    stage_idx: int  # 0 = bottom stage (fires first)
    cid: int
    pos: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    rot: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 1.0)
    parent: CraftPart | None = None
    radial: bool = False
    top_node: tuple[str, float] | None = None
    bottom_node: tuple[str, float] | None = None
    links: list[CraftPart] = field(default_factory=list)
    attn: list[str] = field(default_factory=list)
    sym: list[CraftPart] = field(default_factory=list)
    ballast_t: float | None = None  # payload ballast tank: locked propellant, t

    @property
    def cname(self) -> str:
        return craft_name(cfg_name(self.token))

    @property
    def ref(self) -> str:
        return f"{self.cname}_{self.cid}"

    @property
    def category(self) -> str:
        return "payload" if self.token in PAYLOAD_CATALOG else get_part_spec(self.token).category

    @property
    def activatable(self) -> bool:
        return self.category in ("liquid_engine", "srb") or self.token == "DECOUPLER"

    def body(self, ksp: KspInstall) -> list[str]:
        if self.token in PAYLOAD_CATALOG:  # command part, no propellant: weighs its core mass
            return ksp.body(self.cname, fill=0.0)
        if self.ballast_t is not None:
            frac = self.ballast_t / KSP_PARTS_CATALOG[self.token].fuel_mass
            return ksp.body(self.cname, fill=frac, locked=True)
        return ksp.body(self.cname, staging=self.token not in STAGING_OFF_PARTS)


def _f(x: float) -> str:
    return f"{x:.8g}"


def _v(v) -> str:
    return ",".join(_f(c) for c in v)


def _yaw(theta_deg: float) -> tuple[float, float, float, float]:
    h = math.radians(theta_deg) / 2.0
    return (0.0, math.sin(h), 0.0, math.cos(h))


def _attn(node: tuple[str, float], neighbor: CraftPart, direction: int) -> str:
    name, y = node
    return f"\tattN = {name},{neighbor.ref}_0|{_f(y)}|0_0|{direction}|0_0|{_f(y)}|0_0|{direction}|0"


def rocket_to_craft(
    rocket: Mapping[str, Any], ship: str, ksp: KspInstall, description: str = ""
) -> str:
    """Build the .craft text for a simulator rocket (see module docstring)."""
    stages = rocket.get("stages_top_down") or rocket["rocket"]["stages_top_down"]
    n = len(stages)
    seed = int(hashlib.sha1(ship.encode()).hexdigest()[:6], 16) % 100_000
    ids = count(4_294_000_000 - seed * 100, -1)
    stack: list[CraftPart] = []  # top-down
    radial: list[tuple[int, str, int]] = []  # (stage_idx, token, count)
    hosts: dict[int, CraftPart] = {}  # stage -> the part its fins / strap-on SRBs mount on
    for i, st in enumerate(stages):
        stage_idx = n - 1 - i
        # Same placement as the simulator (simulator.parts.stage_layout); a payload becomes its
        # command part plus ballast tanks (simulator.parts.payload_build).
        layout = stage_layout(parse_stage_tokens(list(st["parts"])).items, top_stage=i == 0)
        radial += [(stage_idx, tok, cnt) for tok, cnt in layout.radial]
        for tok in layout.axial:
            part = CraftPart(tok, stage_idx, next(ids))
            stack.append(part)
            if tok in PAYLOAD_CATALOG:
                for tank, fuel in payload_build(PAYLOAD_CATALOG[tok].m_wet).ballast:
                    stack.append(CraftPart(tank, stage_idx, next(ids), ballast_t=fuel))
            elif stage_idx not in hosts and part.category in ("fuel_tank", "srb"):
                hosts[stage_idx] = part
    for p in stack:
        cfg = cfg_name(p.token)
        top = ksp.node(cfg, "node_stack_top")
        bottom = ksp.node(cfg, "node_stack_bottom")
        bottom_key = "bottom"
        if bottom is None:
            bottom, bottom_key = ksp.node(cfg, "node_stack_bottom01"), "bottom01"
        p.top_node = ("top", top[1]) if top else None
        p.bottom_node = (bottom_key, bottom[1]) if bottom else None

    # Root = payload (command part) if present; stack the rest node to node above and below it.
    root = next((i for i, p in enumerate(stack) if p.category == "payload"), 0)
    stack[root].pos = [0.0, 15.0, 0.0]
    for i in range(root + 1, len(stack)):
        upper, lower = stack[i - 1], stack[i]
        lower.pos = [0.0, upper.pos[1] + upper.bottom_node[1] - lower.top_node[1], 0.0]
        lower.parent = upper
    for i in range(root - 1, -1, -1):
        lower, upper = stack[i + 1], stack[i]
        upper.pos = [0.0, lower.pos[1] + lower.top_node[1] - upper.bottom_node[1], 0.0]
        upper.parent = lower
    for upper, lower in pairwise(stack):
        upper.attn.append(_attn(upper.bottom_node, lower, -1))
        lower.attn.append(_attn(lower.top_node, upper, 1))
    parts = list(stack)

    for stage_idx, tok, cnt in radial:  # fins / SRBs on the first tank (or SRB) of their stage
        host = hosts[stage_idx]
        attach = ksp.node(cfg_name(host.token), "node_attach")
        host_r = math.hypot(attach[0], attach[2])  # surface radius: 0.625 m, Jumbo-64 1.25 m
        srbs_here = any(s == stage_idx and get_part_spec(t).category == "srb" for s, t, _ in radial)
        bottom_y = host.pos[1] + host.bottom_node[1]
        group = []
        for k in range(cnt):
            if tok == "FINS_BASIC":
                phi = fin_phi_deg(k, cnt, srbs_here)
                r, y, yaw = host_r - FIN_INSET_M, bottom_y + FIN_ABOVE_BOTTOM_M, 180.0 - phi
            else:  # SRB: its side node sits 0.625 m off its axis; base level with the host's
                phi = 360.0 * k / cnt
                side = abs(ksp.node(cfg_name(tok), "node_attach")[2])
                base = -ksp.node(cfg_name(tok), "node_stack_bottom")[1]
                r, y, yaw = host_r + side, bottom_y + base + 0.05, 90.0 - phi
            pos = [r * math.cos(math.radians(phi)), y, r * math.sin(math.radians(phi))]
            group.append(CraftPart(tok, stage_idx, next(ids), pos, _yaw(yaw), host, True))
        for p in group:
            p.sym = [o for o in group if o is not p]
        parts.extend(group)
    for p in parts:
        if p.parent is not None:
            p.parent.links.append(p)

    staging = _staging(parts, n)
    lines = [
        f"ship = {ship}",
        "version = 1.12.5",
        f"description = {description}",
        "type = VAB",
        f"size = {_v(_size(parts))}",
        "steamPublishedFileId = 0",
        f"persistentId = {_pid(ship, 0)}",
        "rot = 0,0,0,1",
        "missionFlag = Squad/Flags/default",
        "vesselType = Ship",
        "OverrideDefault = False,False,False,False",
        "OverrideActionControl = 0,0,0,0",
        "OverrideAxisControl = 0,0,0,0",
        "OverrideGroupNames = ,,,",
    ]
    for p in _tree_order(stack[root]):
        istg, dstg, sidx, sepi = staging[p]
        rel = (
            p.pos if p.parent is None else [a - b for a, b in zip(p.pos, p.parent.pos, strict=True)]
        )
        lines += [
            "PART",
            "{",
            f"\tpart = {p.ref}",
            "\tpartName = Part",
            f"\tpersistentId = {_pid(ship, p.cid)}",
            f"\tpos = {_v(p.pos)}",
            "\tattPos = 0,0,0",
            f"\tattPos0 = {_v(rel)}",
            f"\trot = {_v(p.rot)}",
            "\tattRot = 0,0,0,1",
            f"\tattRot0 = {_v(p.rot)}",
            "\tmir = 1,1,1",
            "\tsymMethod = Radial",
            "\tautostrutMode = Off",
            "\trigidAttachment = False",
            f"\tistg = {istg}",
            "\tresPri = 0",
            f"\tdstg = {dstg}",
            f"\tsidx = {sidx}",
            f"\tsqor = {istg if sidx >= 0 else -1}",
            f"\tsepI = {sepi}",
            f"\tattm = {1 if p.radial else 0}",
            "\tsameVesselCollision = False",
            "\tmodCost = 0",
            "\tmodMass = 0",
            "\tmodSize = 0,0,0",
        ]
        lines += [f"\tlink = {c.ref}" for c in p.links]
        lines += [f"\tsym = {o.ref}" for o in p.sym]
        if p.radial:
            lines.append(f"\tsrfN = srfAttach,{p.parent.ref}")
        lines += p.attn
        lines += p.body(ksp)
        lines.append("}")
    return "\n".join(lines) + "\n"


def _staging(parts: list[CraftPart], n: int) -> dict[CraftPart, tuple[int, int, int, int]]:
    """(istg, dstg, sidx, sepI) per part. Stage j (0 = bottom) ignites at istg n-1-j; its
    decoupler fires with the next stage's engines, so one key press drops it and lights the next."""
    decoupled = {p.stage_idx for p in parts if p.token == "DECOUPLER"}
    istg = {}
    for p in parts:
        dec = n - 2 - p.stage_idx
        if p.category in ("liquid_engine", "srb"):
            istg[p] = n - 1 - p.stage_idx
        elif p.token == "DECOUPLER":
            istg[p] = dec
        else:
            istg[p] = dec if p.stage_idx in decoupled else -1
    out = {}
    seen: dict[int, int] = {}
    for p in parts:
        sidx = -1
        if p.activatable:
            sidx = seen.get(istg[p], 0)
            seen[istg[p]] = sidx + 1
        dec = n - 2 - p.stage_idx
        has_dec = p.stage_idx in decoupled
        out[p] = (istg[p], max(dec, 0) if has_dec else 0, sidx, dec if has_dec else -1)
    return out


def _tree_order(root: CraftPart) -> list[CraftPart]:
    out, todo = [], [root]
    while todo:
        p = todo.pop(0)
        out.append(p)
        todo[0:0] = p.links
    return out


def _size(parts: list[CraftPart]) -> tuple[float, float, float]:
    ys = [p.pos[1] for p in parts]
    r = max([abs(p.pos[0]) for p in parts] + [abs(p.pos[2]) for p in parts] + [0.625]) + 0.625
    return (2 * r, max(ys) - min(ys) + 2.0, 2 * r)


def _pid(ship: str, cid: int) -> int:
    return int(hashlib.sha1(f"{ship}:{cid}".encode()).hexdigest()[:8], 16)
