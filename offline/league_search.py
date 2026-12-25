"""Play two models against each other with the ladder's look-ahead search on both sides.

    python -m offline.league_search A.pt B.pt --pairs 400 --out runs/v5_league/SEED/search.jsonl

Each pair is one draw of held-out ladder teams played twice with the models swapped. Repeat the
command to resume. Turn search uses the ladder's settings and clock; team preview uses no search.
"""

from __future__ import annotations

import argparse
import json
from multiprocessing import get_context
from pathlib import Path
import time

import numpy as np
import torch

from offline import v5_full_game as full
from offline.league_check import interval, teams
from vgc.models import PolicyConfig
from vgc.rl.replica_engine import ReplicaRustWorker
from vgc.rl.rust_search import RustExactMirror
from vgc.rl.v5_live import V5LivePolicy, load_live_rust_policy

SEED = 140_000_000
_STATE = {}


class Game(full.PublicGame):
    """A game in which either seat may hold a V4 model, which reads no public history."""

    def __init__(self, models, worker, tag, sides, seed):
        super().__init__(worker, tag, sides, seed, full.BUDGET)
        self.v4 = [not isinstance(m, V5LivePolicy) for m in models]
        for i, old in enumerate(self.v4):
            if old:
                config = PolicyConfig(exact_search_total_hypotheses=full.BUDGET.worlds)
                self.mirror[i] = RustExactMirror(sides[i], config)

    def observation(self, side):
        seen, *rest = super().observation(side)
        return (self.battle.encode_rich(side) if self.v4[side] else seen, *rest)


def plain_choice(game, side, model):
    """The model's own first choice, with no look-ahead."""
    legal = [str(c) for c in game.battle.legal_choices(side)]
    if len(legal) == 1:
        return legal[0]
    if game.battle.request_kind(side) == "team_preview":
        return full.preview_choice(game, side, model)
    return full.raw_choice(game, side, model)


def _init(paths, plain):
    torch.set_num_threads(1)
    worker = ReplicaRustWorker()
    _STATE.update(
        models=[load_live_rust_policy(p, device="cpu") for p in paths],
        plain=plain,
        teams=teams("ladder"),
        worker=worker.__enter__(),
    )


def _pair(k):
    rng = np.random.default_rng([SEED, k])
    pool = _STATE["teams"]
    drawn = [int(t) for t in rng.choice(len(pool), 2, replace=False)]
    spec = dict(
        simulator_seed=rng.integers(1, 65536, 4).tolist(),
        seat_seeds=rng.integers(0, 2**31, 2).tolist(),
    )
    out = []
    for seat in range(2):  # the first model's seat
        start = time.monotonic()
        models = _STATE["models"] if seat == 0 else _STATE["models"][::-1]
        sides = [pool[t] for t in drawn]
        game = Game(models, _STATE["worker"], f"league-{k}-{seat}", sides, spec["simulator_seed"])
        clocks, count = [full.VirtualClock(), full.VirtualClock()], [0, 0]
        fallbacks = searched = 0
        try:
            while not game.battle.over:
                choices = {}
                for side in range(2):
                    if game.battle.request_kind(side) == "wait":
                        continue
                    # The first model sits in this leg's seat.
                    if "ab"[side != seat] in _STATE["plain"]:
                        choices[side] = plain_choice(game, side, models[side])
                        count[side] += 1
                        continue
                    row = full.guarded_choice(
                        game, side, models[side], False, spec, count[side], clocks[side]
                    )
                    count[side] += 1
                    searched += row["search_requested"]
                    fallbacks += row["source"] == "raw_fallback"
                    if row["error"]:
                        raise ValueError(row["error"])
                    choices[side] = row["choice"]
                if not choices or sum(count) > 2000:
                    raise ValueError("The battle did not finish")
                game.step(choices)
            winner = game.battle.winner
        finally:
            game.close()
        points = 0.5 if winner is None else float(int(winner) == seat)
        out.append(
            dict(
                pair=k,
                own=drawn[seat],
                foe=drawn[1 - seat],
                points=points,
                searched=int(searched),
                fallbacks=int(fallbacks),
                seconds=round(time.monotonic() - start, 1),
            )
        )
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("a")
    p.add_argument("b")
    p.add_argument("--pairs", type=int, default=400)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--plain", default="", help="sides that play without look-ahead: a, b or ab")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    header = dict(a=a.a, b=a.b, seed=SEED)
    if a.plain:
        header["plain"] = a.plain
    lines = [json.loads(x) for x in a.out.read_text().splitlines()] if a.out.exists() else []
    if lines and lines[0] != header:
        raise SystemExit(f"{a.out} belongs to another match")
    rows = [r for x in lines[1:] for r in x]
    done = {r["pair"] for r in rows}
    with a.out.open("a") as f, get_context("spawn").Pool(
        a.workers, _init, ((a.a, a.b), a.plain)
    ) as pool:
        if not lines:
            f.write(json.dumps(header) + "\n")
        for got in pool.imap_unordered(_pair, [k for k in range(a.pairs) if k not in done]):
            f.write(json.dumps(got) + "\n")
            f.flush()
            rows += got
    table = np.array([[r["own"], r["foe"], r["points"]] for r in rows])
    fell = sum(r["fallbacks"] for r in rows) / max(1, sum(r["searched"] for r in rows))
    mean = np.mean([r["seconds"] for r in rows])
    print(*interval(table), f"{len(rows)} games, {mean:.0f} s each, {fell:.1%} ran out of time")


if __name__ == "__main__":
    main()
