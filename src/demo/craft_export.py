"""Export a `<rocket>` (stages_top_down tokens) to a KSP 1.12 .craft file (docs/07 demo bridge).

Geometry comes from the installed game's part configs (attach nodes x scale x rescaleFactor),
module and resource state from craft files the game itself saved (stock ships first; parts no stock
craft carries get blocks synthesized from their config), so the output is a genuine 1.12.5 craft:
the stack is assembled node to node from the command part down, radial parts are
surface-attached in radial symmetry around their stage's host tank, and staging is set so one key
press drops a spent stage and lights the next. Payload tokens are built as
simulator.parts.payload_build says (Mk1 pod or RC-001S probe + flow-locked ballast). Templates are
sanitized: thrust limiters 100 %, gimbals unlocked, every resource that has mass filled exactly to
the catalog mass of the part.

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

from demo.ksp_files import (
    DEFAULT_KSP,
    children,
    craft_part_blocks,
    floats,
    load_part_configs,
    value,
)
from simulator.parts import (
    KSP_DRAG_CUBES,
    KSP_PARTS_CATALOG,
    PAYLOAD_CATALOG,
    PAYLOAD_CORES,
    PartSpec,
    fin_phi_deg,
    get_part_spec,
    parse_stage_tokens,
    payload_build,
    stage_layout,
)

# Simulator token -> KSP part config name (GameData/Squad/Parts, SquadExpansion/MakingHistory).
KSP_PART_NAME: dict[str, str] = {tok: spec.ksp_name for tok, spec in KSP_PARTS_CATALOG.items()}
# Resource densities, t per unit (KSP 1.12 ResourcesGeneric.cfg).
RESOURCE_DENSITY = {
    "LiquidFuel": 0.005,
    "Oxidizer": 0.005,
    "SolidFuel": 0.0075,
    "MonoPropellant": 0.004,
    "XenonGas": 0.0001,
    "Ablator": 0.001,
    "Ore": 0.01,
    "ElectricCharge": 0.0,
}
# Bottom stack node names seen in KSP 1.12.5 part configs (COUPLER_BI_1M: bottom01 / bottom02).
BOTTOM_NODE_KEYS = ("node_stack_bottom", "node_stack_bottom01", "node_stack_bottom1")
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
    # Control surfaces answer every axis: the AV-R8 template comes from a stock plane with yaw
    # and roll ignored, and on a rocket in radial symmetry an east kick is yaw for half the fins
    # (KSPZOO_KICKBACK could not turn at all in KSP before this).
    "ignorePitch": "False",
    "ignoreYaw": "False",
    "ignoreRoll": "False",
}
# Modules kept out of the staging sequence on parts exported with staging=False (as in their part
# configs or as the simulator treats them): a heat shield's built-in decoupler and fairing or a
# pod's would drop the payload, a parachute would open during the ascent, a radial decoupler would
# drop itself, a fairing would jettison, the FL-C1000's separation motor would fire.
STAGING_OFF = {
    "ModuleDecouple",
    "ModuleAnchoredDecoupler",
    "ModuleJettison",
    "ModuleParachute",
    "ModuleProceduralFairing",
    "ModuleEngines",
    "ModuleEnginesFX",
}
STAGING_OFF_CATEGORIES = ("recovery", "fairing", "service_bay", "command_pod")
STAGING_OFF_TOKENS = ("TANK_FLC1000",)
# Template nodes that belong to the craft they were copied from: a command part's VESSELNAMING
# renames the whole vessel (the RC-001S template would launch as "Ariane 5").
DROP_NODES = {"VESSELNAMING"}


def craft_name(cfg_name: str) -> str:
    return cfg_name.replace("_", ".")


def cfg_name(token: str) -> str:
    if token in PAYLOAD_CATALOG:
        return payload_build(PAYLOAD_CATALOG[token].m_wet).core
    return KSP_PART_NAME[token]


def is_axial_decoupler(spec: PartSpec) -> bool:
    return spec.category == "decoupler" and not spec.is_radial_decoupler


def _node_id(key: str) -> str:
    return key[len("node_stack_") :]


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
        self._by_cname = {craft_name(n): n for n in self.parts}

    def node(self, cfg: str, key: str) -> tuple[float, float, float] | None:
        """Attach node position in part space, m: the config's numbers x scale x rescaleFactor
        (parachuteSingle has scale = 0.1: its node sits 0.0151 m below its origin, as the stock
        "Kerbal 1" puts it on a Mk1 pod)."""
        part = self.parts[cfg]
        raw = value(part, key)
        if raw is None:
            return None
        s = float(value(part, "scale", "1.0")) * float(value(part, "rescaleFactor", "1.25"))
        x, y, z = floats(raw)[:3]
        return (x * s, y * s, z * s)

    def attach_normal(self, cfg: str) -> tuple[float, float, float] | None:
        raw = value(self.parts[cfg], "node_attach")
        if raw is None:
            return None
        f = floats(raw)
        return (f[3], f[4], f[5]) if len(f) >= 6 else None

    def stack_nodes(self, cfg: str) -> tuple[tuple[str, float] | None, tuple[str, float] | None]:
        """(top, bottom) stack nodes as (node id, y). The inflatable heat shield and the MTM name
        them the wrong way round (their 'bottom' sits above their 'top', normals agree): the higher
        node is the top."""
        top = self.node(cfg, "node_stack_top")
        top_n = ("top", top[1]) if top else None
        bottom_n = None
        for key in BOTTOM_NODE_KEYS:
            bottom = self.node(cfg, key)
            if bottom is not None:
                bottom_n = (_node_id(key), bottom[1])
                break
        if top_n and bottom_n and bottom_n[1] > top_n[1]:
            top_n, bottom_n = bottom_n, top_n
        return top_n, bottom_n

    def mass_plan(self, token: str) -> tuple[float, frozenset[str]]:
        """(fill of resources with mass, resources to empty) that make the part weigh exactly its
        catalog m_wet: full for nearly all; empty for parts the catalog takes dry (PROBE_MPO,
        PROBE_MTM); the FL-C1000 without its 4 units of separation-motor SolidFuel."""
        spec = KSP_PARTS_CATALOG[token]
        part = self.parts[spec.ksp_name]
        dry = float(value(part, "mass", "0"))
        res = {
            value(r, "name"): float(value(r, "maxAmount", value(r, "amount", "0")) or 0.0)
            * RESOURCE_DENSITY.get(value(r, "name"), 0.0)
            for r in children(part, "RESOURCE")
        }
        full = dry + sum(res.values())
        if abs(full - spec.m_wet) < 1e-6:
            return 1.0, frozenset()
        if abs(dry - spec.m_wet) < 1e-6:
            return 0.0, frozenset()
        for name, mass in res.items():
            if mass > 0.0 and abs(full - mass - spec.m_wet) < 1e-6:
                return 1.0, frozenset({name})
        raise ValueError(f"{token}: no resource fill gives the catalog mass {spec.m_wet} t")

    def body(
        self,
        cname: str,
        *,
        fill: float = 1.0,
        locked: bool = False,
        staging: bool = True,
        empty: frozenset[str] = frozenset(),
    ) -> list[str]:
        block = self.templates.get(cname) or self.templates.get(TEMPLATE_FALLBACK.get(cname, ""))
        if block:
            # Module state from the template, resources always from the part config: stock crafts
            # were saved with older capacities (rcsTankMini 80 MonoPropellant vs 20 in 1.12.5,
            # xenonTank 700 vs 720), and KSP loads the craft's maxAmount as saved.
            block = _drop_nodes(block, {"RESOURCE"}) + self._resources(cname)
        else:
            block = self._synthesize(cname, staging=staging)
        return sanitize(block, fill=fill, locked=locked, staging=staging, empty=empty)

    def _resources(self, cname: str) -> list[str]:
        """RESOURCE child blocks of a part, full, as its config defines them."""
        part = self.parts[self._by_cname[cname]]
        lines: list[str] = []
        for r in children(part, "RESOURCE"):
            amount = value(r, "maxAmount", value(r, "amount", "0"))
            lines += [
                "\tRESOURCE",
                "\t{",
                f"\t\tname = {value(r, 'name')}",
                f"\t\tamount = {amount}",
                f"\t\tmaxAmount = {amount}",
                "\t\tflowState = True",
                "\t\tisTweakable = True",
                "\t\thideFlow = False",
                "\t\tisVisible = True",
                "\t\tflowMode = Both",
                "\t}",
            ]
        return lines

    def _synthesize(self, cname: str, *, staging: bool) -> list[str]:
        """Minimal PART child blocks for a part no stock craft carries: its RESOURCE nodes (KSP
        would otherwise fill them from the config, but the mass plan must control the amounts)
        and, when staging is off, the staging modules switched off. Other modules take their
        config defaults, as KSP does for modules without saved data."""
        part = self.parts[self._by_cname[cname]]
        lines: list[str] = []
        if not staging:
            for mod in children(part, "MODULE"):
                if value(mod, "name") in STAGING_OFF:
                    lines += [
                        "\tMODULE",
                        "\t{",
                        f"\t\tname = {value(mod, 'name')}",
                        "\t\tstagingEnabled = False",
                        "\t}",
                    ]
        return lines + self._resources(cname)


def _drop_nodes(lines: list[str], names: set[str] | None = None) -> list[str]:
    """Template lines without the `names` blocks (default DROP_NODES): header, braces, content."""
    names = DROP_NODES if names is None else names
    out: list[str] = []
    i = 0
    while i < len(lines):
        nxt = lines[i + 1].strip() if i + 1 < len(lines) else ""
        if lines[i].strip() in names and nxt == "{":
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
    lines: list[str],
    *,
    fill: float = 1.0,
    locked: bool = False,
    staging: bool = True,
    empty: frozenset[str] = frozenset(),
) -> list[str]:
    """Neutralize per-craft settings in template module state and set every resource that has
    mass to `fill` x maxAmount (massless ElectricCharge stays full; `empty` ones go to 0); `locked`
    turns their flow off (payload ballast the engines must not burn). Staging is on for every
    module, except that with `staging=False` the STAGING_OFF modules stay out of the sequence."""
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
        res = name.group(1) if name else ""
        frac = 1.0 if res == "ElectricCharge" else 0.0 if res in empty else fill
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
    def spec(self) -> PartSpec:
        return get_part_spec(self.token)

    @property
    def category(self) -> str:
        return "payload" if self.token in PAYLOAD_CATALOG else self.spec.category

    @property
    def axial_decoupler(self) -> bool:
        return self.token not in PAYLOAD_CATALOG and is_axial_decoupler(self.spec)

    @property
    def activatable(self) -> bool:
        """Parts that sit in the staging sequence: engines, SRBs, stack decouplers, launch clamps
        (released with the first stage, or the rocket could never leave the pad)."""
        return (
            self.category in ("liquid_engine", "srb")
            or self.axial_decoupler
            or self.token == "LAUNCH_CLAMP"
        )

    @property
    def staging(self) -> bool:
        if self.token in PAYLOAD_CATALOG:
            return True
        spec = self.spec
        return not (
            spec.category in STAGING_OFF_CATEGORIES
            or spec.token in STAGING_OFF_TOKENS
            or spec.is_radial_decoupler
        )

    def body(self, ksp: KspInstall) -> list[str]:
        if self.token in PAYLOAD_CATALOG:  # command part, no propellant: weighs its core mass
            return ksp.body(self.cname, fill=0.0)
        if self.ballast_t is not None and KSP_PARTS_CATALOG[self.token].fuel_mass > 0.0:
            frac = self.ballast_t / KSP_PARTS_CATALOG[self.token].fuel_mass
            return ksp.body(self.cname, fill=frac, locked=True)
        fill, empty = ksp.mass_plan(self.token)
        locked = self.category == "command_pod"  # its monopropellant/ablator is fixed mass
        return ksp.body(self.cname, fill=fill, locked=locked, staging=self.staging, empty=empty)


def _f(x: float) -> str:
    return f"{x:.8g}"


def _v(v) -> str:
    return ",".join(_f(c) for c in v)


def _yaw(theta_deg: float) -> tuple[float, float, float, float]:
    h = math.radians(theta_deg) / 2.0
    return (0.0, math.sin(h), 0.0, math.cos(h))


def _arc(a: tuple[float, float, float], b: tuple[float, float, float]):
    """Unity quaternion (x, y, z, w) of the shortest rotation taking unit vector a to b (about +Y
    when they are opposite)."""
    d = max(-1.0, min(1.0, a[0] * b[0] + a[1] * b[1] + a[2] * b[2]))
    if d < -0.999999:
        return (0.0, 1.0, 0.0, 0.0)
    c = (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])
    w = 1.0 + d
    n = math.sqrt(c[0] ** 2 + c[1] ** 2 + c[2] ** 2 + w * w)
    return (c[0] / n, c[1] / n, c[2] / n, w / n)


def _attn(node: tuple[str, float], neighbor: CraftPart, direction: int) -> str:
    name, y = node
    return f"\tattN = {name},{neighbor.ref}_0|{_f(y)}|0_0|{direction}|0_0|{_f(y)}|0_0|{direction}|0"


def _cube_radius(token: str) -> float:
    cube = KSP_DRAG_CUBES[token]
    return math.sqrt(max(cube.top[0], cube.bottom[0]) / math.pi)


def _is_booster(spec: PartSpec, cnt: int) -> bool:
    """Strap-on boosters: mirrored SRBs and the FL-C1000 / Twin-Boar radial cores."""
    return cnt >= 2 and (spec.category == "srb" or spec.token in ("TANK_FLC1000", "ENG_TWINBOAR"))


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
    hosts: dict[int, CraftPart] = {}  # stage -> the part its radial parts mount on
    for i, st in enumerate(stages):
        stage_idx = n - 1 - i
        # Same placement as the simulator (simulator.parts.stage_layout); a payload becomes its
        # command part plus ballast tanks (simulator.parts.payload_build).
        layout = stage_layout(
            parse_stage_tokens(list(st["parts"])).items, top_stage=i == 0, bottom_stage=i == n - 1
        )
        radial += [(stage_idx, tok, cnt) for tok, cnt in layout.radial]
        for tok in layout.axial:
            part = CraftPart(tok, stage_idx, next(ids))
            stack.append(part)
            if tok in PAYLOAD_CATALOG:
                for tank, fuel in payload_build(PAYLOAD_CATALOG[tok].m_wet).ballast:
                    stack.append(CraftPart(tank, stage_idx, next(ids), ballast_t=fuel))
            elif stage_idx not in hosts and (
                part.category in ("fuel_tank", "srb")
                or (part.category == "liquid_engine" and part.spec.fuel_mass > 0.0)
            ):
                hosts[stage_idx] = part
    for p in stack:
        p.top_node, p.bottom_node = ksp.stack_nodes(cfg_name(p.token))
    for upper, lower in pairwise(stack):
        if upper.bottom_node is None or lower.top_node is None:
            raise ValueError(f"{upper.token} cannot stack on top of {lower.token}: no node")

    # Root = payload / command part if present; stack the rest node to node above and below it.
    root = next(
        (i for i, p in enumerate(stack) if p.category in ("payload", "command_pod", "probe")), 0
    )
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

    groups_on: dict[int, int] = {}  # stage -> radial groups already placed (spread them out)
    for stage_idx, tok, cnt in radial:
        parts += _radial_group(ksp, hosts[stage_idx], stage_idx, tok, cnt, radial, groups_on, ids)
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


def _radial_group(
    ksp: KspInstall,
    host: CraftPart,
    stage_idx: int,
    tok: str,
    cnt: int,
    radial: list[tuple[int, str, int]],
    groups_on: dict[int, int],
    ids,
) -> list[CraftPart]:
    """`cnt` copies of radial part `tok` in radial symmetry on `host`.

    Fins: at the host's bottom as in the stock "Kerbal 1-5" (fin_phi_deg, the angle the simulator
    uses for a lone fin's roll). Strap-on boosters: their side node on the host's surface, base
    level with the host's bottom. Anything else: its attach node on the host's surface half way up,
    turned so the node (or, for parts attached by their origin, the node's normal, as on the Basic
    Fin) faces the host; each further group on the same host is turned 30 deg on.
    """
    spec = get_part_spec(tok)
    cfg = cfg_name(tok)
    host_cfg = cfg_name(host.token)
    host_attach = ksp.node(host_cfg, "node_attach")
    # surface radius: 0.625 m, Jumbo-64 1.25 m; parts without a side node (Twin-Boar, toroidal
    # and adapter tanks) take it from their drag cube's widest face
    host_r = (
        math.hypot(host_attach[0], host_attach[2])
        if host_attach and math.hypot(host_attach[0], host_attach[2]) > 1e-3
        else _cube_radius(host.token)
    )
    host_len = KSP_PARTS_CATALOG[host.token].length_m or 2.0 * host_r
    bottom_y = host.pos[1] + (
        host.bottom_node[1] if host.bottom_node is not None else -0.5 * host_len
    )
    srbs_here = any(s == stage_idx and get_part_spec(t).category == "srb" for s, t, _ in radial)
    attach = ksp.node(cfg, "node_attach") or (0.0, 0.0, 0.0)
    offset = math.hypot(attach[0], attach[2])
    group: list[CraftPart] = []
    k_group = groups_on.get(stage_idx, 0)
    if spec.category != "aero_fin" and not _is_booster(spec, cnt):
        groups_on[stage_idx] = k_group + 1
    for k in range(cnt):
        if spec.category == "aero_fin":
            phi = fin_phi_deg(k, cnt, srbs_here)
            r, y, rot = host_r - FIN_INSET_M, bottom_y + FIN_ABOVE_BOTTOM_M, _yaw(180.0 - phi)
        elif _is_booster(spec, cnt):
            phi = 360.0 * k / cnt
            side = offset if offset > 1e-3 else _cube_radius(tok)
            _, own_bottom = ksp.stack_nodes(cfg)
            length = spec.length_m or 0.0
            base = -own_bottom[1] if own_bottom is not None else 0.5 * length
            r, y, rot = host_r + side, bottom_y + base + 0.05, _yaw(90.0 - phi)
        else:
            phi = 360.0 * k / cnt + 30.0 * (k_group + 1)
            inward = (-math.cos(math.radians(phi)), 0.0, -math.sin(math.radians(phi)))
            if offset > 1e-3:  # the node sits on the part's side: that side faces the host
                local = (attach[0] / offset, 0.0, attach[2] / offset)
            else:  # attached by its origin: the node normal points into the host (Basic Fin)
                nrm = ksp.attach_normal(cfg) or (1.0, 0.0, 0.0)
                mag = math.sqrt(sum(c * c for c in nrm)) or 1.0
                local = (nrm[0] / mag, nrm[1] / mag, nrm[2] / mag)
            rot = _arc(local, inward)
            r = host_r + offset
            y = host.pos[1] - attach[1]
        pos = [r * math.cos(math.radians(phi)), y, r * math.sin(math.radians(phi))]
        group.append(CraftPart(tok, stage_idx, next(ids), pos, rot, host, True))
    for p in group:
        p.sym = [o for o in group if o is not p]
    return group


def _staging(parts: list[CraftPart], n: int) -> dict[CraftPart, tuple[int, int, int, int]]:
    """(istg, dstg, sidx, sepI) per part. Stage j (0 = bottom) ignites at istg n-1-j; its
    decoupler fires with the next stage's engines, so one key press drops it and lights the next.
    Launch clamps let go with the first stage's engines."""
    decoupled = {p.stage_idx for p in parts if p.axial_decoupler}
    istg = {}
    for p in parts:
        dec = n - 2 - p.stage_idx
        if p.category in ("liquid_engine", "srb"):
            istg[p] = n - 1 - p.stage_idx
        elif p.token == "LAUNCH_CLAMP":
            istg[p] = n - 1
        elif p.axial_decoupler:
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
