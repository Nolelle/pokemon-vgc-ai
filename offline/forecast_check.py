"""How much of V5 C's early forecast error is fixable? Marks: docs/forecast_check.md.

python -m offline.forecast_check [--positions 1000] [--pool sheets --out DIR]
"""

from __future__ import annotations

import argparse
import json
from multiprocessing import get_context
from pathlib import Path
import traceback

import numpy as np
import torch

from offline import diag_branches as branch
from offline import trial_general as tg
from offline.arena_v51 import _ChoiceRequest, _joint_choices
from offline.v5_opening_study import CHECKPOINT, request
from selfplay.order_rollouts import _forced_pairs
from selfplay.train_v5_campaign import readiness
from selfplay.v5_teacher import load_pools, save_json
from selfplay.v5_teacher_data import PublicGame, SearchBudget
from vgc.rl.context_order import ContextOrder
from vgc.rl.replica_engine import ReplicaRustWorker
from vgc.rl.v5_live import load_live_rust_policy

SEED, FINISHES, TURNS, FOLDS = 103_000_000, 96, 5, 10
OUT = Path("runs/forecast_check")
_STATE = {}


def _init(pool):
    torch.set_num_threads(1)
    _STATE["teams"] = tg.teams() if pool == "ladder" else [t for t, _ in load_pools()[1]]
    _STATE["model"] = load_live_rust_policy(CHECKPOINT, device="cpu", auto_expand_dex=False)


def act(game, model, rng):
    """Both seats sample one choice from their own view."""
    jobs = []
    for side in (0, 1):
        kind = game.battle.request_kind(side)
        if kind == "wait":
            continue
        obs, mask, minimum, mapping = game.observation(side)
        forced = None
        if kind == "force_switch":
            forced = _forced_pairs(game.battle, side, game.space, mask, mapping)
            mask[: game.space.slot_size] = False
            mask[list(forced)] = True
        draw = torch.from_numpy(rng.random(2))
        jobs.append(_ChoiceRequest(0, side, obs, mask, minimum, mapping, forced, draw))
    game.step({side: wire for _, side, wire in _joint_choices(model, jobs, game.space)})


def truth(battle, side, model, seed):
    """Finish the real position many times; each seat still sees only its own view."""
    rng = np.random.default_rng(seed)
    branches = [battle.fork(seed=s.tolist()) for s in rng.integers(1, 65536, (FINISHES, 4))]
    history = {(i, s): ContextOrder() for i in range(FINISHES) for s in (0, 1)}
    prior = {k: [] for k in history}
    for _ in range(1000):
        jobs = []
        for i, b in enumerate(branches):
            for s in (0, 1):
                if not b.over and b.request_kind(s) != "wait":
                    k = i, s
                    job, prior[k] = request(i, s, b, history[k], prior[k], rng.random(2))
                    jobs.append(job)
        if not jobs:
            break
        for i, s, wire in _joint_choices(model, jobs, battle.space):
            branches[i].submit(s, wire)
    if not all(b.over for b in branches):
        raise ValueError("Unfinished game")
    return np.array([0.5 if b.winner is None else float(b.winner == side) for b in branches])


@torch.no_grad()
def reach(index, model, teams):
    """Play sampled games until one reaches this index's turn. Returns None if none does.

    The caller closes the returned game.
    """
    rng = np.random.default_rng(SEED + index)
    target, side = index % TURNS + 1, index // TURNS % 2
    for attempt in range(50):
        pair = rng.choice(len(teams), 2, replace=False)
        game = PublicGame(
            ReplicaRustWorker(),
            f"forecast-{index}-{attempt}",
            [teams[i] for i in pair],
            rng.integers(1, 65536, 4).tolist(),
            SearchBudget(worlds=10),
        )
        rich = np.stack([game.battle.encode_rich(s) for s in (0, 1)])
        logits = model.preview_logits(model.encode_board(torch.from_numpy(rich)))
        p = logits.softmax(-1).double().numpy()
        space = game.space
        orders = [
            str(space.decode(space.joint_size + int(rng.choice(len(q), p=q / q.sum())))) for q in p
        ]
        game.step(dict(enumerate(orders)))
        while not game.battle.over and not (
            game.battle.turn == target
            and all(game.battle.request_kind(s) == "move" for s in (0, 1))
        ):
            act(game, model, rng)
        if not game.battle.over:
            return dict(
                game=game, side=side, turn=target, pair=pair, orders=orders, attempts=attempt + 1
            )
        game.close()
    return None


def guesses(game, side):
    """The boards the live bot would search, as (hypothesis, board, weight)."""
    view, mirror = game.db.battles[f"p{side + 1}"], game.mirror[side]
    memory = game.memory[side]
    return [
        (h, mirror.build(view, h, memory=memory), float(h.weight))
        for h in mirror.hypotheses(view, memory=memory, worlds=10)
    ]


@torch.no_grad()
def position(index):
    try:
        model = _STATE["model"]
        at = reach(index, model, _STATE["teams"])
        if at is None:
            return dict(index=index, error="no game reached the turn")
        game, side, pair = at["game"], at["side"], at["pair"]
        try:
            obs = game.observation(side)[0]
            worlds = [(root, w) for _, root, w in guesses(game, side)]
            seen = worlds[0][0]
            guess = seen.encode_obs(seen.battle, seen.our_side_idx)
            value, on_guess = (
                float((model.values_from_obs(o[None])[0] + 1) / 2) for o in (obs, guess)
            )
            public = branch.finish(worlds, model, model, FINISHES, SEED + index + 10**7)
            real = truth(game.battle, side, model, SEED + index + 2 * 10**7)
            return dict(
                index=index,
                turn=at["turn"],
                teams=[int(pair[side]), int(pair[1 - side])],
                value=value,
                value_on_guess=on_guess,
                worlds=len(worlds),
                public=public[:, 0].tolist(),
                truth=real.tolist(),
                attempts=at["attempts"],
            )
        finally:
            game.close()
    except Exception:
        return dict(index=index, error=traceback.format_exc())


def logit(p):
    p = np.clip(p, 0.01, 0.99)
    return np.log(p / (1 - p))


def fitted(x, y, group):
    """Out-of-fold logistic forecasts of the fraction y from the columns of x."""
    out = np.empty(len(y))
    x = np.column_stack([np.ones(len(y)), x])
    for f in range(FOLDS):
        use, w = group != f, np.zeros(x.shape[1])
        for _ in range(30):
            p = 1 / (1 + np.exp(-x[use] @ w))
            h = (x[use] * (p * (1 - p))[:, None]).T @ x[use] + 1e-3 * np.eye(len(w))
            w += np.linalg.solve(h, x[use].T @ (y[use] - p) - 1e-3 * w)
        out[~use] = 1 / (1 + np.exp(-x[~use] @ w))
    return out


def report(rows):
    turn = np.array([r["turn"] for r in rows])
    teams = np.array([r["teams"] for r in rows])
    v = np.array([r["value"] for r in rows])
    pub, real = (np.array([r[k] for r in rows]) for k in ("public", "truth"))
    halves = [(x[:, ::2].mean(1), x[:, 1::2].mean(1)) for x in (pub, real)]
    (p1, p2), (t1, t2) = halves
    fold = np.random.default_rng(SEED).permutation(len(rows)) % FOLDS
    late = np.array([[t == k for k in range(2, TURNS + 1)] for t in turn], float)
    slope = logit(v)[:, None] * late
    y, both = real.mean(1), pub.mean(1)
    tuned = fitted(np.column_stack([logit(v), late, slope]), y, fold)
    blend = fitted(np.column_stack([logit(v), logit(both), late, slope]), y, fold)
    err = dict(
        v5=(v - t1) * (v - t2),
        v5_recalibrated=(tuned - t1) * (tuned - t2),
        public_playouts=(p1 - t1) * (p2 - t2),
        blend=(blend - t1) * (blend - t2),
        constant=(y.mean() - t1) * (y.mean() - t2),
    )
    best = min(("public_playouts", "blend"), key=lambda k: err[k].mean())
    count = teams.max() + 1
    pick = np.random.default_rng(9).multinomial(count, np.full(count, 1 / count), size=4000)
    weight = (pick[:, teams[:, 0]] * pick[:, teams[:, 1]]).astype(float)

    def line(use):
        w = weight[:, use]
        out = {}
        for k, e in err.items():
            boot = w @ e[use] / w.sum(1)
            m = e[use].mean()
            out[k] = dict(
                squared=[round(float(x), 4) for x in (m, *np.quantile(boot, [0.025, 0.975]))],
                points=round(100 * float(np.sqrt(max(m, 0))), 1),
            )
        for name, k in (("fixable_share", best), ("fixed_by_recalibration", "v5_recalibrated")):
            boot = 1 - (w @ err[k][use]) / (w @ err["v5"][use])
            m = 1 - err[k][use].mean() / err["v5"][use].mean()
            out[name] = [round(100 * float(x), 1) for x in (m, *np.quantile(boot, [0.025, 0.975]))]
        return dict(positions=int(use.sum()), **out)

    everything = np.ones(len(rows), bool)
    return dict(
        best=best,
        mean=dict(v5=float(v.mean()), public=float(both.mean()), truth=float(y.mean())),
        worlds=float(np.mean([r["worlds"] for r in rows])),
        all=line(everything),
        turns={int(t): line(turn == t) for t in np.unique(turn)},
        turns_2_to_5=line(turn >= 2),
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--positions", type=int, default=1000)
    p.add_argument("--pool", choices=("ladder", "sheets"), default="ladder")
    p.add_argument("--out", type=Path, default=OUT)
    a = p.parse_args()
    readiness()
    a.out.mkdir(parents=True, exist_ok=True)
    path = a.out / "rows.jsonl"
    done = [json.loads(x) for x in path.read_text().splitlines()] if path.exists() else []
    left = sorted(set(range(a.positions)) - {r["index"] for r in done})
    with get_context("spawn").Pool(4, _init, (a.pool,)) as workers, path.open("a") as f:
        for r in workers.imap_unordered(position, left):
            done.append(r)
            f.write(json.dumps(r) + "\n")
            f.flush()
    bad = [r for r in done if "error" in r]
    rows = sorted((r for r in done if "error" not in r), key=lambda r: r["index"])
    out = dict(failed=len(bad), reasons=[r["error"][-300:] for r in bad[:3]], **report(rows))
    save_json(a.out / "report.json", out)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
