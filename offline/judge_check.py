"""Would better judgement of who is winning lead to better choices? Marks: docs/forecast_check.md.

The live search scores each position it imagines with V5's forecast. Here the same search, on the
same guesses and seed, scores them with games played out from the imagined position instead, alone
or mixed with V5's forecast. Offline scoring only: this judge is far too slow for live play.

python -m offline.judge_check --positions 500 --pool ladder
"""

from __future__ import annotations

import argparse
import json
from multiprocessing import get_context
from pathlib import Path
import time
import traceback
from unittest.mock import patch

import numpy as np
import torch

from offline import four_check as fc
from offline.arena_v51 import _ChoiceRequest, _joint_choices
from offline.parts_check import draws
from selfplay.order_rollouts import _forced_pairs
from selfplay.train_v5_campaign import readiness
from vgc.rl import rust_search as search
from vgc.rl.v5_live import V5RustWorldRoot, clone_context_order

OUT = Path("runs/forecast_check/judge")
PLAYOUTS, CHUNK = 2, 1024
# Share of the way from V5's forecast to the playouts. "best" is the least-error mix for two
# playouts; "third" removes about a third of V5's squared error, the share known to be fixable.
ARMS = {"best": 0.8, "third": 0.2}


def playouts(leaves, model, count, seed):
    """Points (0, half, 1) for our side, `count` sampled finishes for each (root, battle)."""
    out = np.empty(len(leaves) * count)
    for start in range(0, len(out), CHUNK):
        ids = range(start, min(start + CHUNK, len(out)))
        rng = np.random.default_rng([seed, start])
        games = []
        for i in ids:
            root, battle = leaves[i // count]
            log = battle.log("spectator")
            history = clone_context_order(root.root_history)
            history.observe(log[root.root_log_len :])
            clone = battle.fork(seed=rng.integers(1, 65536, 4).tolist())
            games.append([root, clone, history, len(log)])
        for _ in range(1000):
            jobs = []
            for g, (root, clone, history, seen) in enumerate(games):
                if clone.over:
                    continue
                log = clone.log("spectator")
                history.observe(log[seen:])
                games[g][3] = len(log)
                for side in (0, 1):
                    kind = clone.request_kind(side)
                    if kind == "wait":
                        continue
                    rich = super(V5RustWorldRoot, root).encode_obs(clone, side)
                    obs = history.encode(history.correct_search_weather(rich), side)
                    mask, least, mapping = search._factored_mask_for_battle(
                        clone, side, clone.space, obs
                    )
                    forced = None
                    if kind == "force_switch":
                        forced = _forced_pairs(clone, side, clone.space, mask, mapping)
                        mask[: clone.space.slot_size] = False
                        mask[list(forced)] = True
                    draw = torch.from_numpy(rng.random(2))
                    jobs.append(_ChoiceRequest(g, side, obs, mask, least, mapping, forced, draw))
            if not jobs:
                break
            for g, side, wire in _joint_choices(model, jobs, games[0][1].space):
                games[g][1].submit(side, wire)
        if not all(g[1].over for g in games):
            raise ValueError("Unfinished playout")
        for i, (root, clone, *_) in zip(ids, games, strict=True):
            out[i] = 0.5 if clone.winner is None else float(clone.winner == root.our_side_idx)
    return out.reshape(len(leaves), count)


class Leaves:
    """Capture the boards one search scores, or replace their scores, in call order."""

    def __init__(self, values=None):
        self.values, self.calls, self.boards, self.obs, self.v5 = values, [], [], [], []

    def __enter__(self):
        encode, score = V5RustWorldRoot.encode_obs, search._batched_values_from_obs

        def encoded(root, clone, side):
            obs = encode(root, clone, side)
            if self.values is None:
                self.calls.append((root, clone, obs))
            return obs

        def scored(policy, obs, **kwargs):
            start = len(self.obs)
            self.obs.extend(obs)
            if self.values is not None:
                return self.values[start : start + len(obs)]
            # The boards being scored are the latest ones encoded, in the same order.
            found, at = [], len(self.calls)
            for row in obs[::-1]:
                at -= 1
                while not np.array_equal(self.calls[at][2], row):
                    at -= 1
                root, clone, _ = self.calls[at]
                if at < 0:
                    raise ValueError("Scored board was never encoded")
                found.append((root, clone.fork(seed=[1, 2, 3, 4])))
            self.boards.extend(found[::-1])
            values = score(policy, obs, **kwargs)
            self.v5.extend(values)
            return values

        self.patches = [
            patch.object(V5RustWorldRoot, "encode_obs", encoded),
            patch.object(search, "_batched_values_from_obs", scored),
        ]
        for p in self.patches:
            p.start()
        return self

    def __exit__(self, *_):
        for p in self.patches:
            p.stop()


def pick(game, side, model, seed, leaves, values):
    """The search's choice when its boards get these scores."""
    with Leaves(np.asarray(values, np.float32)) as used:
        choice = fc.choose(game, side, model, seed)
    if not np.array_equal(used.obs, leaves.obs):
        raise ValueError("The search scored different boards")
    return choice


@torch.no_grad()
def position(job):
    index, before = job
    try:
        clock = [time.time()]
        model, teams = fc._STATE["model"], fc._STATE["teams"]
        game, side, turn, pair, _ = fc.reach(index, model, teams)
        try:
            row = dict(index=index, turn=turn, teams=[int(pair[side]), int(pair[1 - side])])
            if before["teams"] != row["teams"]:
                raise ValueError("The recorded position does not match")
            seed = fc.SEED + index + 10**7
            with Leaves() as leaves:
                now = fc.choose(game, side, model, seed)
            if now != before["picks"]["guess"]:
                raise ValueError("The recorded choice did not repeat")
            v5 = np.array(leaves.v5, dtype=float)
            if pick(game, side, model, seed, leaves, v5) != now:
                raise ValueError("Unchanged scores changed the choice")
            clock.append(time.time())
            points = 2 * playouts(leaves.boards, model, PLAYOUTS, seed + 2 * 10**7) - 1
            clock.append(time.time())
            truth = points.mean(1)
            picks = {"v5": now} | {
                k: pick(game, side, model, seed, leaves, v5 + w * (truth - v5))
                for k, w in ARMS.items()
            }
            clock.append(time.time())
            distinct = set(picks.values())
            won = {
                w: fc.finish(game.battle, side, w, model, seed + 10**7)
                for w in (distinct if len(distinct) > 1 else ())
            }
            clock.append(time.time())
            gain = {k: float((won[picks[k]] - won[now]).mean()) if won else 0.0 for k in ARMS}
            first, second = (points[:, i] for i in (0, 1))
            return dict(
                row,
                picks=picks,
                gain=gain,
                leaves=len(v5),
                v5_error=float(((v5 - first) * (v5 - second)).mean() / 4),
                seconds=np.diff(clock).round(1).tolist(),
            )
        finally:
            game.close()
    except Exception:
        return dict(index=index, error=traceback.format_exc())


def report(pools):
    """Each pool, and the pools averaged with equal weight, in points per decision."""
    out = {}
    for arm in ARMS:
        got = {k: draws(rows, arm) for k, rows in pools.items()}
        got["both"] = tuple(sum(v[i] for v in got.values()) / len(got) for i in (0, 1))
        out[arm] = {
            k: dict(
                gain=round(float(mean), 2),
                range95=np.quantile(d, [0.025, 0.975]).round(2).tolist(),
                range975=np.quantile(d, [0.0125, 0.9875]).round(2).tolist(),
            )
            for k, (mean, d) in got.items()
        }
        out[arm]["changed"] = {
            k: round(float(np.mean([r["picks"][arm] != r["picks"]["v5"] for r in rows])), 3)
            for k, rows in pools.items()
        }
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--positions", type=int, default=1000)
    p.add_argument("--pools", nargs="+", default=["ladder", "sheets"])
    p.add_argument("--out", type=Path, default=OUT)
    a = p.parse_args()
    readiness()
    a.out.mkdir(parents=True, exist_ok=True)
    pools = {}
    for pool in a.pools:
        before = {
            r["index"]: r
            for r in map(json.loads, (fc.OUT / f"{pool}.jsonl").read_text().splitlines())
            if "gain" in r
        }
        path = a.out / f"{pool}.jsonl"
        rows = [json.loads(x) for x in path.read_text().splitlines()] if path.exists() else []
        have = {r["index"] for r in rows}
        span = range(a.start, a.start + a.positions)
        left = [(i, before[i]) for i in span if i in before and i not in have]
        clock = time.time()
        with get_context("spawn").Pool(4, fc._init, (pool,)) as workers, path.open("a") as f:
            for r in workers.imap_unordered(position, left):
                rows.append(r)
                f.write(json.dumps(r) + "\n")
                f.flush()
        used = pools[pool] = sorted((r for r in rows if "gain" in r), key=lambda r: r["index"])
        print(pool, "used", len(used), "of", len(rows), "in", round(time.time() - clock), "s")
        print("mean seconds by step", np.mean([r["seconds"] for r in used], 0).round(1))
        print("V5 squared error", round(float(np.mean([r["v5_error"] for r in used])), 4))
        print([r["error"][-300:] for r in rows if "error" in r][:5], flush=True)
    print(json.dumps(report(pools), indent=1))


if __name__ == "__main__":
    main()
