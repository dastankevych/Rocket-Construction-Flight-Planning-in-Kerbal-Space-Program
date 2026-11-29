"""How closely does kerbin_sim reproduce the game? Re-simulates every craft the game has flown
(latest verdict per craft in artifacts/calibration/fleet_*.json, written by
`krpc_calibrate.py fleet`) and prints game vs simulator verdicts and the agreement count.

    python scripts/ksp_calibration/score_vs_game.py [--json]
"""

from __future__ import annotations

import glob
import json
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_fleet import FLEET, ZOO, ZOO_EXPANDED

from simulator.kerbin_sim import simulate_mission


def game_verdicts() -> dict[str, dict]:
    """Latest game result per craft name (older runs of a renamed design are superseded)."""
    latest: dict[str, dict] = {}
    files = sorted(glob.glob(str(REPO / "artifacts" / "calibration" / "fleet_*.json")), key=os.path.getmtime)
    for f in files:
        for r in json.loads(Path(f).read_text(encoding="utf-8")).get("results", []):
            latest[r["craft"]] = {"verdict": r["verdict"], "detail": r["detail"], "file": Path(f).name}
    return latest


def main() -> None:
    fleet = {**FLEET, **ZOO, **ZOO_EXPANDED}
    game = game_verdicts()
    rows = []
    for name, (_desc, rocket, plan, mission, _exp) in fleet.items():
        if name not in game:
            continue
        res = simulate_mission(mission, rocket, plan, record_telemetry=False)
        sim = "ORBIT" if res.success else str(res.error_code)
        rows.append((name, game[name]["verdict"], sim, res.error_detail or ""))
    match = sum(g == s for _, g, s, _ in rows)
    if "--json" in sys.argv:
        print(json.dumps({"match": match, "total": len(rows), "rows": rows}, indent=1))
        return
    for name, g, s, detail in rows:
        print(f"{'  ' if g == s else 'X '}{name:18s} game {g:16s} sim {s:16s} {detail[:70]}")
    print(f"\n{match}/{len(rows)} verdicts match the game")


if __name__ == "__main__":
    main()
