"""Score saved checkpoints of a league run on teams and opponents it never practised with.

Games come in pairs with the same two teams in the same seats and the models swapped, so an easy
or hard draw of teams cancels. No search is used.

python -m offline.league_check pairs A.pt B.pt [--games 20000]     A's score against B
python -m offline.league_check run runs/v5_league/SEED GAMES       one scheduled check of a run
python -m offline.league_check run ... --pool final                 the one-time confirmation

Each check also scores win forecasts on real games and how widely the policy spreads its choices.
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
from multiprocessing import get_context
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pikapro
import torch

from selfplay import v5_league_rollout as league
from selfplay.league_opponents import Shelf
from selfplay.train_v5_campaign import atomic
from selfplay.train_v5_extended import SCALES
from selfplay.train_v5_league import KEEP
from selfplay.v5_teacher import save_json
from selfplay.varied_teams import HELD_OUT, LADDER
from tools.build_ladder_team_pool import archetype_tag

# Averaging checkpoints alone gains about a point, so the starting model is averaged the same way.
FIRST = Path("runs/v5_extended/12600000/C")
START = "runs/v5_league/start_average.pt"
# None of these is in the practice league. human_v1 is the parent of one that is.
FROZEN = {
    "V4 champion": "runs/rust_v4f_sd2_phase_d_v2/policy_wave_0004.pt",
    "V5 C, other seed": "runs/v5_extended/12700000/C/latest.pt",
    "trained to beat us": "runs/trial_practice/rival_94000000/policy_40000.pt",
    "human-like": "runs/human_data/human_v1.pt",
}
REAL = Path("runs/trial_practice/real_obs.npz")  # 1,270 own ranked and 3,000 public games
SIZE, SEED, AVERAGE = 100, 130_000_000, 250_000
_STATE = {}


def teams(name):
    if name == "ladder":
        return [r["team"] for r in json.loads(LADDER.read_text())["test"]]
    rows = json.loads((HELD_OUT / f"{name}_manifest.json").read_text())
    return [(HELD_OUT / r["file"]).read_text().strip() for r in rows]


class Mirror:
    """Stands in for pikapro.Battle: every odd game reuses the previous game's teams."""

    def __init__(self, names):
        self.names, self.seen, self.pair = names, [], None

    def __call__(self, format_id, pair, **kwargs):
        if len(self.seen) % 2 == 0:
            self.pair = list(pair)
        self.seen.append([self.names[t] for t in self.pair])
        return pikapro.Battle(format_id, self.pair, **kwargs)


def _init(pool):
    torch.set_num_threads(1)
    _STATE.update(teams=teams(pool), shelf=Shelf(8))


def _play(job):
    a, b, block = job
    pool, shelf = _STATE["teams"], _STATE["shelf"]
    mirror = Mirror({t: i for i, t in enumerate(pool)})
    names = {k: v for k, v in vars(pikapro).items() if k[:2] != "__"}
    league.pikapro = SimpleNamespace(**{**names, "Battle": mirror})
    try:
        rows = [(t, 1.0) for t in pool]
        taken, pv = league.collect(
            shelf.get(a), rows, SIZE, SEED + block, "cpu", opponent=shelf.get(b)
        )
    finally:
        league.pikapro = pikapro
    # The first model sits in seat (game % 2). Keep each game with the team it played.
    points = (pv["target"].numpy() + 1) / 2
    seen = np.array(mirror.seen)
    seat = np.arange(SIZE) % 2
    own, foe = seen[np.arange(SIZE), seat], seen[np.arange(SIZE), 1 - seat]
    # The average surprise of the first model's own choices is its spread (entropy).
    spread = np.bincount(taken["game"].numpy(), -taken["old_lp"].numpy(), SIZE)
    moves = np.bincount(taken["game"].numpy(), minlength=SIZE)
    return a, b, block, np.column_stack([own, foe, points, spread, moves])


def matches(pairs, games, pool="ladder", workers=4):
    """For each (a, b), rows of a's team, b's team, a's points, spread and choices."""
    jobs = [(a, b, k) for k in range(games // SIZE) for a, b in pairs]
    out = {p: {} for p in pairs}
    with get_context("spawn").Pool(workers, _init, (pool,)) as p:
        for a, b, k, rows in p.imap_unordered(_play, jobs):
            out[a, b][k] = rows
    return {k: np.concatenate([v[i] for i in sorted(v)]) for k, v in out.items()}


def interval(rows, minus=None, draws=4000):
    """Mean in points with a 95% range that resamples whole teams on both sides."""
    y = rows[:, 2] - (0 if minus is None else minus[:, 2])
    own, foe = rows[:, 0].astype(int), rows[:, 1].astype(int)
    n = int(rows[:, :2].max()) + 1
    pick = np.random.default_rng(9).multinomial(n, np.full(n, 1 / n), size=draws)
    weight = pick[:, own] * pick[:, foe]
    total = weight.sum(1)
    means = (weight @ y)[total > 0] / total[total > 0]
    return [round(100 * float(v), 1) for v in (y.mean(), *np.quantile(means, [0.025, 0.975]))]


@torch.no_grad()
def forecasts(path):
    """Chance of winning at each saved real position, from what the player could see."""
    model, obs = Shelf().get(path), np.load(REAL)["obs"]
    parts = [
        model.value_from_context(model.encode_board(torch.from_numpy(obs[i : i + 256])).context)[0]
        for i in range(0, len(obs), 256)
    ]
    return ((torch.cat(parts) + 1) / 2).double().numpy()


def auc(p, won):
    _, tie, count = np.unique(p, return_inverse=True, return_counts=True)
    rank = (np.cumsum(count) - (count - 1) / 2)[tie]
    ones = won == 1
    n, m = ones.sum(), (~ones).sum()
    return (rank[ones].sum() - n * (n + 1) / 2) / (n * m)


def real_games(now, start, draws=1000):
    """Change in forecast error (Brier x100, lower is better) and AUC on real games."""
    data = np.load(REAL)
    source, game, _, won = data["meta"].T[:4]
    new, old, out = forecasts(now), forecasts(start), {}
    for k, name in enumerate(("ranked", "public")):
        use = source == k
        # Ranked games are grouped by opposing account, public ones by game.
        who = data["accounts"][game[use].astype(int)] if k == 0 else game[use]
        _, who = np.unique(who, return_inverse=True)
        n, o, w = new[use], old[use], won[use]
        gain = 100 * ((n - w) ** 2 - (o - w) ** 2)
        total, count = np.bincount(who, gain), np.bincount(who)
        pick = np.random.default_rng(8).integers(len(count), size=(draws, len(count)))
        ends = np.quantile(total[pick].sum(1) / count[pick].sum(1), [0.025, 0.975])
        out[name] = dict(
            brier=round(100 * float(((n - w) ** 2).mean()), 2),
            brier_change=[round(float(x), 2) for x in (gain.mean(), *ends)],
            auc=round(float(auc(n, w)), 4),
            auc_start=round(float(auc(o, w)), 4),
        )
    return out


def by_type(rows, minus, pool):
    """Score by type of team. For information only: several types have under five teams."""
    tags = np.array([archetype_tag(t) for t in teams(pool)])
    out = {}
    for tag, count in Counter(tags).most_common():
        use = tags[rows[:, 0].astype(int)] == tag
        out[tag] = dict(
            teams=count, score=interval(rows[use]), gain=interval(rows[use], minus[use])
        )
    return out


def mean_model(paths):
    states = [torch.load(p, map_location="cpu", weights_only=True)["model"] for p in paths]
    return {
        k: sum(s[k] for s in states) / len(states) if v.is_floating_point() else v
        for k, v in states[-1].items()
    }


def average(folder, games):
    """The mean of the checkpoints saved in the last stretch of play; steadier than any one."""
    path = folder / f"average_{games}.pt"
    if not path.exists():
        names = [n for n in range(games - AVERAGE + KEEP, games + 1, KEEP) if n > 0]
        model = mean_model([folder / f"policy_{n}.pt" for n in names])
        atomic(dict(arm="C", move_scale=SCALES["C"], games=games, model=model), path)
    return str(path)


def start_average():
    path = Path(START)
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        names = range(1_500_000 - AVERAGE + KEEP, 1_500_001, KEEP)
        # This campaign saved every 20,000 games, so take the nearest file at or below each.
        model = mean_model([FIRST / f"policy_{n // 20_000 * 20_000}.pt" for n in names])
        atomic(dict(arm="C", move_scale=SCALES["C"], games=1_500_000, model=model), path)


def check(folder, games, each, back, pool):
    folder = Path(folder)
    if pool == "final" and list(folder.glob("check_final_*.json")):
        raise SystemExit("The final teams are scored once per run")
    start_average()
    now, foes = average(folder, games), list(FROZEN.values())
    old = average(folder, games - back) if games - back >= AVERAGE else None
    pairs = [(now, START), *((m, f) for f in foes for m in (now, START))]
    if old:
        pairs.append((now, old))
    # The head-to-heads decide, so they get twice the games.
    twice = [p for p in pairs if p[1] in (START, old)]
    got = matches([p for p in pairs if p not in twice], each, pool)
    got |= matches(twice, 2 * each, pool)
    mine, start = (np.concatenate([got[m, f] for f in foes]) for m in (now, START))
    out = dict(
        games=games,
        pool=pool,
        against_start=interval(got[now, START]),
        against_earlier=dict(games=games - back, score=interval(got[now, old])) if old else None,
        frozen={
            k: dict(score=interval(got[now, f]), gain=interval(got[now, f], got[START, f]))
            for k, f in FROZEN.items()
        },
        frozen_gain=interval(mine, start),
        spread={
            k: round(float(r[:, 3].sum() / r[:, 4].sum()), 3)
            for k, r in (("now", mine), ("start", start))
        },
        real_games=real_games(now, START),
        by_team_type=by_type(mine, start, pool),
    )
    save_json(folder / f"check_{pool}_{games}.json", out)
    return out


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="what", required=True)
    a = sub.add_parser("pairs")
    a.add_argument("models", nargs="+", help="A1 B1 A2 B2 ...")
    a.add_argument("--games", type=int, default=20_000)
    b = sub.add_parser("run")
    b.add_argument("folder")
    b.add_argument("games", type=int)
    b.add_argument("--each", type=int, default=10_000)
    b.add_argument("--back", type=int, default=1_500_000)
    for x in (a, b):
        x.add_argument("--pool", choices=("ladder", "expanded", "final"), default="ladder")
    a = p.parse_args()
    if a.what == "run":
        print(json.dumps(check(a.folder, a.games, a.each, a.back, a.pool), indent=1))
        return
    pairs = list(zip(a.models[::2], a.models[1::2], strict=True))
    for k, rows in matches(pairs, a.games, a.pool).items():
        print(*interval(rows), *k, flush=True)


if __name__ == "__main__":
    main()
