"""Train in stages of 500,000 games, check each stage on unseen teams, and stop by a fixed rule.

caffeinate -i .venv/bin/python -m selfplay.run_v5_league --seed 120000000 --games 3000000

Repeat the command to resume. Raise --games to extend a run. The rule (docs/v5_league_plan.md):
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
    a = p.parse_args()
    if a.games % STAGE:
        raise SystemExit(f"Games must be a multiple of {STAGE}")
    folder, checks = Path(ROOT) / str(a.seed), []
    train = [sys.executable, "-m", "selfplay.train_v5_league", a.config, "--seed", str(a.seed)]
    for games in range(STAGE, a.games + 1, STAGE):
        path = folder / f"check_ladder_{games}.json"
        if not path.exists():
            subprocess.run([*train, "--games", str(games), "--mode", a.mode], check=True)
            check(folder, games, 10_000, BACK, "ladder")
        checks.append(json.loads(path.read_text()))
        c = checks[-1]
        print(games, "start", c["against_start"], "earlier", c["against_earlier"], flush=True)
        if why := verdict(checks):
            print("Stopped:", why, flush=True)
            return


if __name__ == "__main__":
    main()
