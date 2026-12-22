"""Score the second human-like opponent. Marks: "Second version" in docs/human_opponent.md.

python -m offline.human_check2 build        labels for people absent from the first data set
python -m offline.human_check2 people NAME  likeness on those people (once)
python -m offline.human_check2 play NAME    strength against V5 C, and V4 which it never met
"""

from __future__ import annotations

from collections import defaultdict
import json
from multiprocessing import get_context
import sys

import numpy as np

from offline import human_accounts as ha
from offline import human_labels as hl
from offline import human_model as hm
from offline import human_play as hp
from offline import trial_eval as te
from offline import trial_general as tg
from offline.human_accounts import OUT
from selfplay import trial_practice as tp
from selfplay.v5_teacher import save_json

ANCHOR = "human_v1"
FIRST, TOTAL = 98_600_000, 6000
MINIMUM = dict(people=150, turns=2_000, switches=400)


def build():
    """Rebuild seats of new accounts only; the first data set's files stay as they are."""
    first = json.loads((OUT / "v1_accounts.json").read_text())
    known = {name[:6] for name in first}
    games = hl.load_games()
    accounts = ha.judge(games)
    for name, a in accounts.items():
        # An account from the first data set may still sit opposite, but never provides choices.
        fresh = name[:6] not in known
        a.update(split="test", why=a["why"] if fresh else a["why"] or "known")
    folder = OUT / "fresh"
    folder.mkdir(exist_ok=True)
    hl.OUT, hl.load_games = folder, lambda: games
    hl.ha.judge = lambda _: accounts
    hl.build()


def people(name):
    path = OUT / "fresh" / "test.json"
    if path.exists():
        raise SystemExit("New people are scored once, for one model")
    data = hm.Data("fresh/labels.npz")
    turn = data.kind == 1
    near = (data.rating >= hm.RANGE[0]) & (data.rating < hm.RANGE[1])
    rows = np.flatnonzero(turn & near)
    got = dict(
        people=len(set(data.who[rows])), turns=len(rows), switches=int(data.switch[rows].sum())
    )
    print(got)
    if any(got[k] < v for k, v in MINIMUM.items()):
        raise SystemExit("Not enough new people yet; nothing was scored")
    heats = tuple(json.loads((OUT / "v5_heats.json").read_text()))
    every = np.arange(len(data.kind))
    base = hm.score(hm.load("v5", "mps"), data, every, "mps", heats)
    seen = {n: hm.score(hm.load(n, "mps"), data, every, "mps") for n in (ANCHOR, name)}
    out = dict(model=name, data=got)
    for label, key, use in (
        ("MAIN shown moves, 1400-1649", "shown", turn & near),
        ("all ratings", "shown", turn),
        ("guessed moves left in", "full", turn & near),
        ("switch or not", "switch", turn & near),
        ("replacements", "full", (data.kind == 2) & near),
        ("preview", "preview", (data.kind == 0) & near),
    ):
        old = base[key][use]
        out[label] = dict(v5=round(float(np.nanmean(old)), 4))
        for n, s in seen.items():
            mean = round(float(np.nanmean(s[key][use])), 4)
            out[label][n] = dict(mean=mean, **hm.interval(old - s[key][use], data.who[use]))
    main = out["MAIN shown moves, 1400-1649"]
    out["share of first model's gain kept"] = round(main[name]["gain"] / main[ANCHOR]["gain"], 3)
    save_json(path, out)
    print(json.dumps(out, indent=1))


def play(job):
    name, foe, block = job
    for n in (name, "v5"):
        if n not in hp._CACHE:
            hp._CACHE[n] = hm.load(n)
    if "v4" not in hp._CACHE:
        hp._CACHE["v4"] = tp.load(te.V4, "cpu")[0].requires_grad_(False)
    rows = [(t, 1.0) for t in tg.teams()]
    r, pv = tp.collect(
        hp._CACHE[name], rows, None, hp.SIZE, FIRST + block, "cpu", opponent=hp._CACHE[foe]
    )
    return name, foe, block, ((pv["target"] + 1) / 2).tolist(), hp.habits(r)


def strength(name):
    blocks = range(TOTAL // hp.SIZE)
    arms = [(n, foe) for n in (name, ANCHOR, "v5") for foe in ("v5", "v4")]
    won, seen = defaultdict(dict), defaultdict(lambda: defaultdict(int))
    with get_context("spawn").Pool(4, hp._init) as workers:
        for n, foe, k, points, h in workers.imap_unordered(
            play, [(*a, b) for b in blocks for a in arms]
        ):
            won[n, foe][k] = points
            for key, v in h.items():
                seen[n, foe][key] += v
    hp.FIRST = FIRST  # `seats` repeats the draws of these games
    drawn = np.concatenate([hp.seats(b, len(tg.teams())) for b in blocks])[:, 0]
    x = {k: np.concatenate([v[b] for b in blocks]) for k, v in won.items()}
    out = dict(games=TOTAL, teams=len(tg.teams()))
    for n, foe in arms:
        h = seen[n, foe]
        out[f"{n} against {foe}"] = dict(
            win=tg.interval(x[n, foe], drawn),
            switches=round(100 * h["switches"] / h["slots"], 1),
            protects=round(100 * h["protects"] / h["slots"], 1),
            double_switch=round(100 * h["double_switch"] / h["pairs"], 1),
            double_protect=round(100 * h["double_protect"] / h["pairs"], 1),
            turns_per_game=round(h["turns"] / TOTAL, 1),
        )
    for foe in ("v5", "v4"):
        out[f"gain over {ANCHOR} against {foe}"] = tg.interval(x[name, foe] - x[ANCHOR, foe], drawn)
    save_json(OUT / f"strength_{name}.json", out)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    {"build": build, "people": people, "play": strength}[sys.argv[1]](*sys.argv[2:])
