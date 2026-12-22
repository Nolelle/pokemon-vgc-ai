"""Judge a practice trial by real games first, simulated games second.

real   forecasts on our own ranked games against rosters kept out of the practice pool, scored
       against the real results (exact player-view inputs), and on other people's public games
games  our ranked team against held-out ladder teams, each model facing the same opponents,
       teams and battle seeds
"""

from __future__ import annotations

from collections import defaultdict
import json
from multiprocessing import get_context
import os
from pathlib import Path
import pickle
import sys

import numpy as np
import pikapro
import torch

from offline import diag_public as dp
from offline import diag_public_report as pr
from offline import diag_rosters as dr
from offline import diag_skills as sk
from offline import trial_teams as tt
from offline import v5_coverage_pool as pool
from selfplay import trial_practice as tp
from selfplay.v5_teacher import save_json
from vgc.rl.context_order import ContextOrder

ROOT = tp.ROOT
CACHE = ROOT / "real_obs.npz"
V4 = Path("runs/v5_extended/12600000/A/latest.pt")
SCREEN, CONFIRM = 77_000_000, 88_000_000  # first engine seed of each evaluation
STAGES = ((1, 1), (1, 3), (2, 5), (1, 99))


def ranked_obs(g):
    bundle = json.loads(Path(g["state_path"]).read_text())
    side = int(bundle["player_side"][1]) - 1
    channel = pikapro.rl.ChannelSession(
        "championsvgc",
        observation="rich",
        masks="factored",
        team=bundle["own_packed_team"],
        username=bundle["player_username"],
    )
    history, rows, turn, last = ContextOrder(), [], 0, 0
    for m in bundle["messages"]:
        if len(m) < 2:
            continue
        if m[1] in ("win", "tie"):
            break
        line = "|" + "|".join(map(str, m[1:]))
        channel.feed_many([line])
        history.observe([line])
        if m[1] == "turn":
            turn = int(m[2])
        if m[1] == "request" and '"active"' in line and turn > last:
            last = turn
            rows.append((turn, np.array(history.encode(channel.obs, side), dtype=np.float32)))
    return rows


def public_obs(job):
    d = json.loads(
        (Path("data/replays/gen9championsvgc2026regmd") / f"{job['id']}.json").read_text()
    )
    side = "p1" if dp.seeded(job["id"]) % 2 else "p2"
    lines = d["log"].split("\n")
    name = next(
        x.split("|")[3] for x in lines if x.startswith(f"|player|{side}|") and x.split("|")[3]
    )
    won = job["w"] if side == "p1" else 1 - job["w"]
    return dp.observe(lines, side, name, None), won


def build_cache(public=3000):
    weak = sk.weak_forms()
    ranked = [g for g in dr.load_games() if g["v5"]]
    obs, meta = [], []
    for i, g in enumerate(ranked):
        base = pool.base_roster(g["forms"])
        for turn, o in ranked_obs(g):
            obs.append(o)
            meta.append((0, i, turn, g["won"], tt.held(base), g["forms"] in weak))
    ok = [
        r
        for r in map(json.loads, (dr.OUT / "public.jsonl").read_text().splitlines())
        if "skip" not in r
    ]
    keep = {r["tag"] for r in ok[:public]}
    for j, job in enumerate(
        r for r in pickle.loads((dr.OUT / "public_games.pkl").read_bytes()) if r["id"] in keep
    ):
        rows, won = public_obs(job)
        for turn, o in rows:
            obs.append(o)
            meta.append((1, 10000 + j, turn, won, 0, 0))
    accounts = [g["account"].lower() for g in ranked]
    np.savez(CACHE, obs=np.stack(obs), meta=np.array(meta, float), accounts=np.array(accounts))
    print("cached", len(obs), "positions", flush=True)


@torch.no_grad()
def forecasts(path):
    model, _ = tp.load(path, "cpu")
    obs = np.load(CACHE)["obs"]
    out = [
        model.value_from_context(model.encode_board(torch.from_numpy(obs[i : i + 256])).context)[0]
        for i in range(0, len(obs), 256)
    ]
    return ((torch.cat(out) + 1) / 2).numpy()


def compare(new, old, won, group, draws=2000):
    """AUC and Brier change with games resampled by opposing account."""
    keys = defaultdict(list)
    for i, g in enumerate(group):
        keys[g].append(i)
    keys = [np.array(v) for v in keys.values()]
    rng = np.random.default_rng(8)

    def stats(i):
        return (
            pr.auc(new[i], won[i]) - pr.auc(old[i], won[i]),
            ((new[i] - won[i]) ** 2).mean() - ((old[i] - won[i]) ** 2).mean(),
        )

    boot = np.array(
        [
            stats(np.concatenate([keys[k] for k in rng.integers(len(keys), size=len(keys))]))
            for _ in range(draws)
        ]
    )
    seen = stats(np.arange(len(won)))
    lo, hi = np.nanquantile(boot, [0.025, 0.975], axis=0)
    return dict(
        n=len(won),
        auc=round(pr.auc(new, won), 3),
        auc_before=round(pr.auc(old, won), 3),
        auc_change=[round(float(x), 3) for x in (seen[0], lo[0], hi[0])],
        brier_change=[round(float(x), 4) for x in (seen[1], lo[1], hi[1])],
    )


def real(paths):
    if not CACHE.exists():
        build_cache()
    data = np.load(CACHE)
    source, game, turn, won, is_held, weak = data["meta"].T
    accounts = data["accounts"]
    who = np.array(
        [accounts[int(g)] if s == 0 else str(int(g)) for s, g in zip(source, game, strict=True)]
    )
    old, out = forecasts(tp.PARENT), {}
    for path in paths:
        new, row = forecasts(path), {}
        for name, use in (
            ("ranked, held-out teams", (source == 0) & (is_held == 1)),
            ("ranked, all", source == 0),
            ("public", source == 1),
        ):
            for lo, hi in STAGES:
                k = use & (turn >= lo) & (turn <= hi)
                row[f"{name}, turns {lo}-{hi}"] = compare(new[k], old[k], won[k], who[k])
        first = (source == 0) & (turn == 1)
        row["turn 1 forecast, other minus hard teams"] = [
            round(float(v[first & (weak == 0)].mean() - v[first & (weak == 1)].mean()), 3)
            for v in (new, old)
        ]
        out[str(path)] = row
    return out


_CACHE = {}


def _init():
    os.nice(5)
    torch.set_num_threads(1)


def _play(job):
    path, foe, block, size, base = job
    for p in (path, foe):
        if p not in _CACHE:
            _CACHE[p] = tp.load(p, "cpu")[0].requires_grad_(False)
    teams = json.loads((ROOT / "teams.json").read_text())["test"]
    # Every held-out team counts the same, whatever its number of ranked games.
    rows = [(r["team"], 1.0) for r in teams]
    normal, _ = tp.pools_for("normal")
    _, pv = tp.collect(_CACHE[path], normal, rows, size, base + block, "cpu", opponent=_CACHE[foe])
    return path, foe, block, ((pv["target"] + 1) / 2).tolist()


def opponents(block, size, base):
    """The team index drawn for each game of a block, for grouping by opposing team."""
    teams = json.loads((ROOT / "teams.json").read_text())["test"]
    seat = tp.Seating("", [(r["team"], 1.0) for r in teams], base + block + 7)
    return np.array([seat.rng.choice(len(seat.teams), p=seat.p) for _ in range(size)])


def games(paths, foes, total=4000, size=100, base=SCREEN):
    """Win rate with our team; the same block uses the same teams and engine seeds for all models."""
    jobs = [
        (str(p), str(f), b, size, base)
        for b in range(total // size)
        for f in foes
        for p in (tp.PARENT, *paths)
    ]
    with get_context("spawn").Pool(4, _init) as workers:
        rows = workers.map(_play, jobs, chunksize=1)
    score = defaultdict(dict)
    for p, f, b, points in rows:
        score[p, f][b] = points
    return score


def contrast(score, new, old, foes, size, base, draws=4000):
    """Win-rate gain of the `new` models over the `old` ones, resampling opposing teams."""
    blocks = sorted(next(iter(score.values())))
    met = np.concatenate([opponents(b, size, base) for b in blocks])
    diff, a, c = np.zeros(len(met)), [], []
    for f in map(str, foes):
        x = np.mean([np.concatenate([score[str(p), f][b] for b in blocks]) for p in new], 0)
        y = np.mean([np.concatenate([score[str(p), f][b] for b in blocks]) for p in old], 0)
        diff += (x - y) / len(foes)
        a.append(x.mean())
        c.append(y.mean())
    sums, counts = np.bincount(met, diff), np.bincount(met)
    pick = np.random.default_rng(9).integers(len(counts), size=(draws, len(counts)))
    lo, hi = np.quantile(sums[pick].sum(1) / counts[pick].sum(1), [0.025, 0.975])
    return dict(
        games=len(met) * len(foes) * len(new),
        win=round(float(np.mean(a)), 3),
        before=round(float(np.mean(c)), 3),
        gain=[round(float(v), 3) for v in (diff.mean(), lo, hi)],
        teams=len(counts),
    )


def main():
    """real PATH... | games PATH... | confirm GAMES SEED... (own against normal, two foes)"""
    size, foes = 100, [tp.PARENT]
    if sys.argv[1] == "confirm":
        n, seeds = sys.argv[2], sys.argv[3:]
        own, normal = (
            [ROOT / f"{arm}_{s}" / f"policy_{n}.pt" for s in seeds] for arm in ("own", "normal")
        )
        foes = [tp.PARENT, V4]
        score = games([*own, *normal], foes, 6000, size, CONFIRM)
        out = {"own over normal": contrast(score, own, normal, foes, size, CONFIRM)}
        for s, a, b in zip(seeds, own, normal, strict=True):
            out[f"own over normal, seed {s}"] = contrast(score, [a], [b], foes, size, CONFIRM)
        for name, new in (("own", own), ("normal", normal)):
            out[f"{name} over parent"] = contrast(score, new, [tp.PARENT], foes, size, CONFIRM)
        for f in foes:
            out[f"own over normal against {f.parent.name}"] = contrast(
                score, own, normal, [f], size, CONFIRM
            )
        name = f"confirm_{n}_{'_'.join(seeds)}.json"
    else:
        paths = [Path(p) for p in sys.argv[2:]]
        if sys.argv[1] == "real":
            out = real(paths)
        else:
            score = games(paths, foes)
            out = {str(p): contrast(score, [p], [tp.PARENT], foes, size, SCREEN) for p in paths}
        name = f"eval_{sys.argv[1]}_{'_'.join(f'{p.parent.name}.{p.stem}' for p in paths)}.json"
    save_json(ROOT / name, out)
    for k, v in out.items():
        print(k, "" if sys.argv[1] == "real" else json.dumps(v))
        if sys.argv[1] == "real":
            for a, b in v.items():
                print("   ", a, json.dumps(b))


if __name__ == "__main__":
    main()
