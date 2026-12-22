"""Index finished public replays: players, ratings, rosters and winner. Writes public_games.pkl."""

from __future__ import annotations

import glob
import json
import pickle

from offline import diag_rosters as dr
from offline import v5_coverage_pool as pool


def main():
    rows = []
    for path in glob.glob("data/replays/gen9championsvgc2026regmd/*.json"):
        d = json.load(open(path))
        teams, names, ratings, win, turns = {"p1": [], "p2": []}, {}, {}, None, 0
        for line in d["log"].split("\n"):
            p = line.split("|")
            if len(p) < 3:
                continue
            if p[1] == "poke":
                teams[p[2]].append(pool.species_id(p[3]))
            elif p[1] == "player" and len(p) > 3 and p[3]:
                names[p[2]] = pool.to_id(p[3])
                rated = len(p) > 5 and p[5].strip().isdigit()
                ratings[p[2]] = int(p[5]) if rated else None
            elif p[1] == "win":
                win = pool.to_id(p[2])
            elif p[1] == "turn":
                turns = int(p[2])
        if len(names) < 2 or win is None or min(map(len, teams.values())) < 6:
            continue
        rows.append(
            dict(
                id=d["id"],
                t=d["uploadtime"],
                rating=d["rating"],
                turns=turns,
                p1=names["p1"],
                p2=names["p2"],
                r1=ratings["p1"],
                r2=ratings["p2"],
                f1=tuple(sorted(teams["p1"])),
                f2=tuple(sorted(teams["p2"])),
                w=int(win == names["p1"]),
            )
        )
    (dr.OUT / "public_games.pkl").write_bytes(pickle.dumps(rows))
    print(len(rows), "games")


if __name__ == "__main__":
    main()
