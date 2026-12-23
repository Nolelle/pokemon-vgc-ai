"""How much could better guesses about the opponent improve the bot's choices, at most?

At each position the live search runs three times from the same seed: on today's guesses, told the
real four the opponent brought, and told everything hidden. Offline scoring only: this is a ceiling
no real bot can reach. Choices that differ from today's are played out from the real position.

python -m offline.four_check --positions 2000 --pool ladder
"""

from __future__ import annotations

import argparse
import dataclasses
import json
from multiprocessing import get_context
from pathlib import Path
import traceback
from unittest.mock import patch

import numpy as np
import torch

from offline import v5_coverage_pool as pool
from offline.arena_v51 import _ChoiceRequest, _joint_choices
from offline.diag_spreads import STAT_IDS, parse_member
from offline.v5_opening_study import CHECKPOINT, request
from selfplay.order_rollouts import _forced_pairs
from selfplay.train_v5_campaign import readiness
from selfplay.v5_teacher import load_pools
from selfplay.v5_teacher_data import PublicGame, SearchBudget, map_search_result
from vgc.rl.context_order import ContextOrder
from vgc.rl.live_mirror import _base_species_id
from vgc.rl.replica_engine import ReplicaRustWorker
from vgc.rl.rust_search import select_search_action_index
from vgc.rl.v5_live import load_live_rust_policy

SEED, FINISHES, TURNS = 107_000_000, 256, 5
BUDGET = SearchBudget(worlds=10, actions=8, seeds=4)
OUT = Path("runs/forecast_check/four")
_STATE = {}


def real_details(team, order):
    """The opponent's true sets, stats and brought four, keyed as the mirror expects."""
    sets, stats, names = {}, {}, []
    for member in team.split("]"):
        f, guess = parse_member(member)
        key = _base_species_id(pool.member_species(member))
        names.append(key)
        sets[key] = dict(
            moves=[pool.to_id(m) for m in f[4].split(",")],
            item=pool.to_id(f[2]) or None,
            ability=pool.to_id(f[3]) or None,
        )
        stats[key] = ({s: int(guess.sp.get(s, 0)) for s in STAT_IDS}, guess.nature)
    # Team order, as in the guesses, so the order brought reveals nothing.
    digits = sorted(int(c) - 1 for c in [c for c in order if c.isdigit()][:4])
    return sets, stats, tuple(names[i] for i in digits)


def _init(pool):
    torch.set_num_threads(1)
    _STATE["model"] = load_live_rust_policy(CHECKPOINT, device="cpu", auto_expand_dex=False)
    if pool == "ladder":
        rows = json.loads(Path("runs/trial_practice/teams.json").read_text())["test"]
        _STATE["teams"] = [r["team"] for r in rows]
    else:
        _STATE["teams"] = [t for t, _ in load_pools()[1]]


def act(game, model, rng):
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


def reach(index, model, teams):
    rng = np.random.default_rng(SEED + index)
    target, side = index % TURNS + 1, index // TURNS % 2
    for attempt in range(50):
        pair = rng.choice(len(teams), 2, replace=False)
        game = PublicGame(
            ReplicaRustWorker(),
            f"ability-{index}-{attempt}",
            [teams[i] for i in pair],
            rng.integers(1, 65536, 4).tolist(),
            BUDGET,
        )
        rich = np.stack([game.battle.encode_rich(s) for s in (0, 1)])
        p = model.preview_logits(model.encode_board(torch.from_numpy(rich)))
        p = p.softmax(-1).double().numpy()
        space = game.space
        orders = {
            s: str(space.decode(space.joint_size + int(rng.choice(len(q), p=q / q.sum()))))
            for s, q in enumerate(p)
        }
        game.step(orders)
        while not game.battle.over and not (
            game.battle.turn == target
            and all(game.battle.request_kind(s) == "move" for s in (0, 1))
        ):
            act(game, model, rng)
        if not game.battle.over:
            return game, side, target, pair, orders
        game.close()
    raise ValueError("No game reached the turn")


def finish(battle, side, first, model, seed):
    """Play out the real position after our choice `first`; the opponent samples its own reply."""
    rng = np.random.default_rng(seed)
    branches = [battle.fork(seed=s.tolist()) for s in rng.integers(1, 65536, (FINISHES, 4))]
    streams = [np.random.default_rng(s) for s in rng.integers(0, 2**63, FINISHES)]
    history = {(i, s): ContextOrder() for i in range(FINISHES) for s in (0, 1)}
    prior = {k: [] for k in history}
    for step in range(1000):
        jobs = []
        for i, b in enumerate(branches):
            for s in (0, 1):
                if not b.over and b.request_kind(s) != "wait":
                    k = i, s
                    job, prior[k] = request(i, s, b, history[k], prior[k], streams[i].random(2))
                    jobs.append(job)
        if not jobs:
            break
        for i, s, wire in _joint_choices(model, jobs, battle.space):
            branches[i].submit(s, first if step == 0 and s == side else wire)
    if not all(b.over for b in branches):
        raise ValueError("Unfinished game")
    return np.array([0.5 if b.winner is None else float(b.winner == side) for b in branches])


def choose(game, side, model, seed):
    result, audit = game.search(side, model, np.random.default_rng(seed))
    mapped = map_search_result(game, side, result, audit)
    if mapped is None:
        return None
    wires = list(mapped)

    class Picked:
        probabilities = [mapped[w] for w in wires]

    return wires[select_search_action_index(Picked, np.random.default_rng(seed + 1))]


@torch.no_grad()
def position(index):
    try:
        model, teams = _STATE["model"], _STATE["teams"]
        game, side, turn, pair, orders = reach(index, model, teams)
        try:
            row = dict(index=index, turn=turn, teams=[int(pair[side]), int(pair[1 - side])])
            seed = SEED + index + 10**7
            sets, stats, brought = real_details(teams[pair[1 - side]], orders[1 - side])
            mirror = game.mirror[side]
            guesses = mirror.hypotheses
            known = {"four": dict(brought=brought)}
            known["all"] = dict(brought=brought, sets=sets, spreads=stats)
            now = [
                h.brought
                for h in guesses(
                    game.db.battles[f"p{side + 1}"], memory=game.memory[side], worlds=10
                )
            ]
            row["four_guessed"] = float(np.mean([set(b) == set(brought) for b in now]))
            picks = {"guess": choose(game, side, model, seed)}
            for name, real in known.items():

                def told(*args, real=real, **kwargs):
                    return [dataclasses.replace(h, **real) for h in guesses(*args, **kwargs)]

                with patch.object(mirror, "hypotheses", told):
                    picks[name] = choose(game, side, model, seed)
            if None in picks.values():
                return dict(row, skipped=True)
            won = {
                w: finish(game.battle, side, w, model, seed + 10**7)
                for w in (set(picks.values()) if len(set(picks.values())) > 1 else ())
            }
            row["picks"] = picks
            row["gain"] = {
                k: float((won[picks[k]] - won[picks["guess"]]).mean()) if won else 0.0
                for k in known
            }
            return row
        finally:
            game.close()
    except Exception:
        return dict(index=index, error=traceback.format_exc())


def interval(points, teams, draws=4000):
    """Mean in points with a 95% range that resamples whole teams on both sides."""
    count = teams.max() + 1
    pick = np.random.default_rng(9).multinomial(count, np.full(count, 1 / count), size=draws)
    weight = pick[:, teams[:, 0]] * pick[:, teams[:, 1]]
    means = weight @ points / weight.sum(1)
    return [round(100 * float(v), 2) for v in (points.mean(), *np.quantile(means, [0.025, 0.975]))]


def report(rows):
    used = [r for r in rows if "gain" in r]
    turn, teams = (np.array([r[k] for r in used]) for k in ("turn", "teams"))
    out = dict(
        positions=len(used),
        skipped=sum("skipped" in r for r in rows),
        failed=[r["error"][-400:] for r in rows if "error" in r],
        four_guessed=float(np.mean([r["four_guessed"] for r in used])),
    )
    for k in ("four", "all"):
        gain = np.array([r["gain"][k] for r in used])
        out[k] = dict(
            changed=float(np.mean([r["picks"][k] != r["picks"]["guess"] for r in used])),
            gain_per_decision=interval(gain, teams),
            turns_1_2=interval(gain[turn <= 2], teams[turn <= 2]),
            turns_3_5=interval(gain[turn > 2], teams[turn > 2]),
        )
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--positions", type=int, default=3000)
    p.add_argument("--pool", choices=("ladder", "sheets"), default="ladder")
    p.add_argument("--out", type=Path, default=OUT)
    a = p.parse_args()
    readiness()
    a.out.mkdir(parents=True, exist_ok=True)
    path = a.out / f"{a.pool}.jsonl"
    rows = [json.loads(x) for x in path.read_text().splitlines()] if path.exists() else []
    left = sorted(set(range(a.positions)) - {r["index"] for r in rows})
    with get_context("spawn").Pool(4, _init, (a.pool,)) as workers, path.open("a") as f:
        for r in workers.imap_unordered(position, left):
            rows.append(r)
            f.write(json.dumps(r) + "\n")
            f.flush()
    print(json.dumps(report(sorted(rows, key=lambda r: r["index"])), indent=1))


if __name__ == "__main__":
    main()
