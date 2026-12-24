"""Train in stages of 500,000 games, check each stage on unseen teams, and stop by a fixed rule.

caffeinate -i .venv/bin/python -m selfplay.run_v5_league --seed 120000000 --games 3000000

Repeat the command to resume. Raise --games to extend a run. A stop is recorded, and going on after
one needs --after-stop; the checks made before it then no longer count. The rule (docs/v5_league_plan.md):
  worse   two checks in a row score clearly below the starting model
  flat    after 3,000,000 games, two checks in a row score under 51% against the same run
          1,500,000 games earlier
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys

from offline.league_check import check
from selfplay.train_v5_big import MODES
from selfplay.train_v5_league import ROOT
from selfplay.v5_teacher import save_json

STAGE, BACK, EARLIEST_STOP, FLAT = 500_000, 1_500_000, 3_000_000, 51.0


def verdict(checks):
    """None to go on, or why to stop. `checks` are in order of games played."""
    last = checks[-2:]
    if len(last) < 2:
        return None
    if all(c["against_start"][2] < 50 for c in last):
        return "worse"
    if last[-1]["games"] >= EARLIEST_STOP and all(
        c["against_earlier"] and c["against_earlier"]["score"][0] < FLAT for c in last
    ):
        return "flat"
    return None


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--config", default="configs/v5_league.json")
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--games", type=int, required=True)
    p.add_argument("--mode", choices=tuple(MODES), default="afk")
    p.add_argument("--after-stop", action="store_true", help="go on after a recorded stop")
    a = p.parse_args()
    if a.games % STAGE:
        raise SystemExit(f"Games must be a multiple of {STAGE}")
    folder, checks = Path(ROOT) / str(a.seed), []
    record = folder / "stops.json"
    stops = json.loads(record.read_text()) if record.exists() else []
    if stops and not stops[-1]["continued"]:
        if not a.after_stop:
            raise SystemExit(f"Stopped as {stops[-1]['why']} at {stops[-1]['games']} games")
        stops[-1]["continued"] = True
        save_json(record, stops)
    forgiven = stops[-1]["games"] if stops else 0
    train = [sys.executable, "-m", "selfplay.train_v5_league", a.config, "--seed", str(a.seed)]
    for games in range(STAGE, a.games + 1, STAGE):
        path = folder / f"check_ladder_{games}.json"
        if not path.exists():
            subprocess.run([*train, "--games", str(games), "--mode", a.mode], check=True)
            check(folder, games, 10_000, BACK, "ladder")
        c = json.loads(path.read_text())
        print(games, "start", c["against_start"], "earlier", c["against_earlier"], flush=True)
        if games <= forgiven:
            continue
        checks.append(c)
        if why := verdict(checks):
            save_json(record, [*stops, dict(games=games, why=why, continued=False)])
            print("Stopped:", why, flush=True)
            return


if __name__ == "__main__":
    main()
