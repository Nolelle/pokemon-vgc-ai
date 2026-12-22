"""How do other players with teams like ours do in the bot's bad matchups? (public replays)"""

from __future__ import annotations

from collections import Counter, defaultdict
import json
from pathlib import Path
import pickle

import numpy as np

from offline import diag_rosters as dr
from offline import v5_coverage_pool as pool
from offline.v5_opening_study import TEAM
from selfplay.v5_teacher import save_json

PUBLIC = dr.OUT / "public_games.pkl"  # one row per finished replay: names, ratings, teams, winner


def base(forms):
    return frozenset(pool.base_roster(forms))


def sides():
    """Both seats of every public game except our own account's."""
    ours = {
        str(json.loads(Path(g["state_path"]).read_text())["player_username"])
        .lower()
        .replace(" ", "")
        for g in dr.load_games()[::200]
    }
    out, skipped = [], 0
    for r in pickle.loads(PUBLIC.read_bytes()):
        if {r["p1"], r["p2"]} & ours:
            skipped += 1
            continue
        for a, b, won in (("1", "2", r["w"]), ("2", "1", 1 - r["w"])):
            out.append(
                dict(
                    game=r["id"],
                    player=r["p" + a],
                    foe=r["p" + b],
                    won=won,
                    mine=base(r["f" + a]),
                    theirs=base(r["f" + b]),
                    rating=r["r" + a],
                    foe_rating=r["r" + b],
                )
            )
    print("our account's public games skipped", skipped)
    return out


def rate(rows, cap=None, draws=4000):
    """Win rate with an interval from resampling players; optionally cap games per player pair."""
    if cap:
        seen, kept = Counter(), []
        for r in rows:
            seen[r["player"]] += 1
            if seen[r["player"]] <= cap:
                kept.append(r)
        rows = kept
    if not rows:
        return None
    groups = defaultdict(list)
    for r in rows:
        groups[r["player"]].append(r["won"])
    groups = list(groups.values())
    rng = np.random.default_rng(3)
    means = [
        np.mean(sum((groups[i] for i in rng.integers(len(groups), size=len(groups))), []))
        for _ in range(draws)
    ]
    rated = [r for r in rows if r["rating"] and r["foe_rating"]]
    elo = [1 / (1 + 10 ** ((r["foe_rating"] - r["rating"]) / 400)) for r in rated]
    return dict(
        games=len(rows),
        players=len(groups),
        win=round(float(np.mean([r["won"] for r in rows])), 3),
        ci=[round(float(x), 3) for x in np.quantile(means, [0.025, 0.975])],
        rating=round(float(np.mean([r["rating"] for r in rated])), 0) if rated else None,
        foe_rating=round(float(np.mean([r["foe_rating"] for r in rated])), 0) if rated else None,
        elo_expected=round(float(np.mean(elo)), 3) if rated else None,
    )


def main():
    team = base([pool.member_species(m) for m in TEAM.read_text().strip().split("]")])
    rosters = dr.load()
    weak = [r for r in rosters if r["weak"]]
    rows = sides()
    out = {}
    for least in (6, 5, 4):
        mine = [r for r in rows if len(r["mine"] & team) >= least]
        for foe_least in (6, 5):
            versus = [
                r
                for r in mine
                if any(len(r["theirs"] & base(w["forms"])) >= foe_least for w in weak)
            ]
            rest = [
                r for r in mine if not any(len(r["theirs"] & base(w["forms"])) >= 5 for w in weak)
            ]
            out[f"share {least}+ of our team, foe matches a hard team {foe_least}+"] = dict(
                hard=rate(versus),
                hard_max3=rate(versus, 3),
                other=rate(rest),
                other_max3=rate(rest, 3),
            )
    for w in weak:
        forms = base(w["forms"])
        line = {}
        for least in (5, 4):
            line[f"like us {least}+"] = rate(
                [
                    r
                    for r in rows
                    if len(r["mine"] & team) >= least and len(r["theirs"] & forms) >= 5
                ]
            )
        line["anyone"] = rate([r for r in rows if len(r["theirs"] & forms) >= 5], 5)
        out["|".join(w["forms"])] = dict(
            bot=[w["wins"], w["games"]], accounts=w["accounts"], **line
        )
    save_json(dr.OUT / "matchups.json", out)
    for k, v in out.items():
        print(k)
        for a, b in v.items():
            print("   ", a, json.dumps(b))


if __name__ == "__main__":
    main()
