"""Which public-replay accounts look like people? Names, volume, reaction times and habits.

A spectator log stamps the time whenever both players have answered. After a knock-out only one side
answers, so that wait belongs to one account. People take several seconds; programs answer at once
or at a steady pace, never forfeit, and can play for days without a break. Thresholds were fixed
from these habits alone, before any model was trained. Writes runs/human_data/accounts.json.
"""

from __future__ import annotations

from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import re

import numpy as np

REPLAYS = Path("data/replays/gen9championsvgc2026regmd")
OUT = Path("runs/human_data")
OURS = {"laplacestheorems"}
HEAVY = 200  # saved games in about 12 days
FAST = 3  # seconds
DAY = 86400


def uid(name):
    return re.sub("[^a-z0-9]", "", name.lower())


def read(path):
    """One game: per side the account, rating, solo replacement waits and forfeit."""
    d = json.loads(path.read_text())
    players, waits, down = {}, {"p1": [], "p2": []}, set()
    start = last = None
    replacing = False
    for line in d["log"].split("\n"):
        x = line.split("|")
        if len(x) < 2:
            continue
        kind = x[1]
        if kind == "player" and len(x) > 3 and x[3] and x[2] not in players:
            rated = len(x) > 5 and x[5].strip().isdigit()
            players[x[2]] = (x[3], int(x[5]) if rated else None)
        elif kind == "t:":
            now = int(x[2])
            start = now if start is None else start
            sides = {s[:2] for s in down}
            if replacing and len(sides) == 1 and last is not None:
                waits[sides.pop()].append(now - last)
            last, replacing = now, False
        elif kind == "turn":
            replacing, down = False, set()
        elif kind == "upkeep":
            replacing = True
        elif kind == "faint":
            down.add(x[2][:3])
        elif kind in ("switch", "drag"):
            down.discard(x[2][:3])
    if set(players) != {"p1", "p2"} or start is None:
        return None
    quit_ = re.search(r"^\|-message\|([^\n]*) forfeited", d["log"], re.M)
    return dict(
        id=path.stem,
        time=start,
        sides={
            s: dict(account=uid(n), rating=r, waits=waits[s], forfeit=bool(quit_ and quit_[1] == n))
            for s, (n, r) in players.items()
        },
    )


def verdict(name, seats):
    """Why an account is set aside, or None when it may teach."""
    n = len(seats)
    waits = [w for s in seats for w in s["waits"]]
    fast = float(np.mean([w <= FAST for w in waits])) if waits else 0.0
    if name in OURS:
        return "ours"
    if "bot" in name:
        return "bot name"
    if n >= HEAVY:
        return "heavy"
    if len(waits) >= 3 and fast >= (0.7 if len(waits) >= 8 else 1.0):
        return "instant replies"
    times = sorted(s["time"] for s in seats)
    begin = times[0]
    for a, b in zip(times, times[1:], strict=False):
        begin = b if b - a > 5 * 3600 else begin
        if b - begin > DAY:
            return "never sleeps"
    if n >= 30 and not any(s["forfeit"] for s in seats):
        return "never forfeits"
    return None


def split(name):
    """Stable 70/10/20 split; shared name prefixes stay together (possible alternate accounts)."""
    x = int(hashlib.sha256(("human1" + name[:6]).encode()).hexdigest()[:8], 16) % 10
    return "test" if x < 2 else "dev" if x == 2 else "train"


def judge(games):
    seats = defaultdict(list)
    for g in games:
        for s in g["sides"].values():
            seats[s["account"]].append(dict(s, time=g["time"]))
    return {
        k: dict(
            games=len(v), waits=sum(len(s["waits"]) for s in v), why=verdict(k, v), split=split(k)
        )
        for k, v in seats.items()
    }


def main():
    games = [g for g in map(read, sorted(REPLAYS.glob("*.json"))) if g]
    accounts = judge(games)
    OUT.mkdir(exist_ok=True)
    (OUT / "accounts.json").write_text(json.dumps(accounts))
    (OUT / "games.json").write_text(json.dumps(games))
    print(len(games), "games", len(accounts), "accounts")
    for why in (None, *sorted({a["why"] for a in accounts.values() if a["why"]})):
        use = [a for a in accounts.values() if a["why"] == why]
        print(f"{why or 'may teach':16} accounts {len(use):5} seats {sum(a['games'] for a in use)}")
    keep = [a for a in accounts.values() if not a["why"]]
    for lo, hi in ((0, 1), (1, 3), (3, 8), (8, 1e9)):
        use = [a for a in keep if lo <= a["waits"] < hi]
        print(
            "teaching accounts with",
            lo,
            "to",
            hi,
            "timed replies:",
            len(use),
            Counter(a["split"] for a in use),
        )


if __name__ == "__main__":
    main()
