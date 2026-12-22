"""Practice opponents' teams rebuilt from public ladder games, split by roster.

Rosters met in our own ranked games are split in half by a hash; the held half (and anything
sharing all six species with it) never enters the practice pool. Sets keep what those rosters
were seen using, completed from public set priors. Our own ranked games are not a source.
"""

from __future__ import annotations

from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import pickle

import pikapro

from offline import diag_rosters as dr
from offline import v5_coverage_pool as pool
from selfplay.v5_teacher import save_json

OUT = Path("runs/trial_practice")
PER_ROSTER = 12  # public games read per roster
MIN_GAMES = 2


def held(base):
    return int(hashlib.sha256("|".join(base).encode()).hexdigest(), 16) % 2 == 0


def build_team(forms, seen):
    """The best-supported complete set for each member, with distinct items."""
    out, items = {}, set()
    for s in sorted(forms, key=lambda s: -sum(seen[s]["items"].values())):
        rows = list(pool.prior_members(s, seen[s]))
        rows = [r for r in rows if r.split("|")[2] and pool.to_id(r.split("|")[2]) not in items]
        if not rows:
            return None
        best = max(rows, key=lambda r: pool.evidence_score(r, seen[s]))
        items.add(pool.to_id(best.split("|")[2]))
        out[s] = best
    team = "]".join(out[s] for s in forms)
    return None if pikapro.validate(team, pool.FORMAT_ID) else team


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    games = pickle.loads((dr.OUT / "public_games.pkl").read_bytes())
    ranked = Counter(g["forms"] for g in dr.load_games() if g["v5"])
    held_base = {b for f in ranked if held(b := pool.base_roster(f))}
    where = defaultdict(list)
    for g in games:
        for side in ("1", "2"):
            where[g["f" + side]].append((g["id"], "p" + side))
    rows, why = [], Counter()
    for forms, use in sorted(where.items()):
        met = forms in ranked
        if len(use) < MIN_GAMES and not met:
            continue
        seen = defaultdict(lambda: {"moves": Counter(), "items": Counter()})
        for tag, side in use[:PER_ROSTER]:
            log = json.loads(
                (Path("data/replays/gen9championsvgc2026regmd") / f"{tag}.json").read_text()
            )["log"]
            messages = [["", *x.split("|")[1:]] for x in log.split("\n") if x.startswith("|")]
            for s, facts in pool.public_evidence(messages, side, forms).items():
                seen[s]["moves"].update(facts["moves"])
                seen[s]["items"].update(facts["items"])
        team = build_team(forms, seen)
        if team is None:
            why["no legal team"] += 1
            continue
        rows.append(
            dict(
                forms=list(forms),
                team=team,
                games=len(use),
                held=pool.base_roster(forms) in held_base,
                met=ranked.get(forms, 0),
            )
        )
    train = [r for r in rows if not r["held"]]
    test = [r for r in rows if r["held"] and r["met"]]
    save_json(OUT / "teams.json", dict(train=train, test=test))
    print("train rosters", len(train), "from public seats", sum(r["games"] for r in train))
    print(
        "held-out rosters we met", len(test), "ranked games", sum(r["met"] for r in test), dict(why)
    )
    print(
        "ranked games against held-out rosters",
        sum(n for f, n in ranked.items() if pool.base_roster(f) in held_base),
        "of",
        sum(ranked.values()),
    )


if __name__ == "__main__":
    main()
