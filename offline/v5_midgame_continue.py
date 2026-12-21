"""Independent, paired terminal outcomes for any number of midgame alternatives."""

import numpy as np
import torch

from offline.arena_v51 import _joint_choices
from offline.v52_continue import _check_fork
from offline.v5_opening_study import request
from vgc.rl.context_order import ContextOrder


def continue_batch(model, cases, flat_ids, seeds, action_seeds, repeats, points, replies):
    draws = np.stack(
        [np.random.default_rng(int(seed)).random((2, 1001, 2)) for seed in action_seeds]
    )
    branches, jobs, metadata = [], [], []
    histories, prefixes = {}, {}
    for i, flat in enumerate(flat_ids):
        index, repeat = divmod(flat, repeats)
        root, side, candidates = cases[index]
        if len(set(candidates)) != len(candidates):
            raise ValueError("Expected unique own candidate wires")
        # Opponent uses its own view, before observing the proposed own action.
        job, _ = request(i, 1 - side, root, ContextOrder(), [], draws[i, 1 - side, 0])
        jobs.append(job)
        for method, wire in enumerate(candidates):
            ident = len(branches)
            branch = root.fork(seed=seeds[i].tolist())
            if repeat == 0:
                _check_fork(root, branch)
            branches.append(branch)
            metadata.append((i, index, repeat, side, method, wire))
            for s in (0, 1):
                histories[ident, s], prefixes[ident, s] = ContextOrder(), []
    space = branches[0].space
    sampled = {i: wire for i, _, wire in _joint_choices(model, jobs, space)}
    for battle, (i, index, repeat, side, _, wire) in zip(branches, metadata, strict=True):
        reply = sampled[i]
        replies[index][repeat] = reply
        choices = {side: wire, 1 - side: reply}
        for s in (0, 1):
            if choices[s] not in {str(c) for c in battle.legal_choices(s)}:
                raise ValueError("Illegal midgame candidate or sampled opponent response")
        for s in (0, 1):
            battle.submit(s, choices[s])
    requests = np.zeros((len(branches), 2), dtype=int)
    for _ in range(1000):
        if all(battle.over for battle in branches):
            break
        jobs = []
        for ident, battle in enumerate(branches):
            if battle.over:
                continue
            i = metadata[ident][0]
            for side in (0, 1):
                if battle.request_kind(side) == "wait":
                    continue
                key = ident, side
                requests[key] += 1
                job, prefixes[key] = request(
                    ident,
                    side,
                    battle,
                    histories[key],
                    prefixes[key],
                    draws[i, side, requests[key]],
                )
                jobs.append(job)
        if not jobs:
            raise ValueError("Stalled midgame continuation")
        for ident, side, wire in _joint_choices(model, jobs, space):
            battle = branches[ident]
            if wire not in {str(c) for c in battle.legal_choices(side)}:
                raise ValueError("Illegal later policy action")
            battle.submit(side, wire)
    if not all(battle.over for battle in branches):
        raise ValueError("Nonterminal continuation")
    for battle, (_, index, repeat, side, method, _) in zip(branches, metadata, strict=True):
        points[index][repeat, method] = (
            0.5 if battle.winner is None else float(battle.winner == side)
        )
    return len(branches)


@torch.no_grad()
def continue_cases(model, cases, repeats, seed, batch=32):
    rng = np.random.default_rng(seed)
    total = len(cases) * repeats
    seeds = rng.integers(1, 65536, (total, 4))
    action_seeds = rng.integers(0, 2**63, total)
    points = [
        np.full((repeats, len(candidates)), -1, dtype=np.float32) for _, _, candidates in cases
    ]
    replies = [[None] * repeats for _ in cases]
    branches = 0
    for start in range(0, total, batch):
        end = min(start + batch, total)
        branches += continue_batch(
            model,
            cases,
            range(start, end),
            seeds[start:end],
            action_seeds[start:end],
            repeats,
            points,
            replies,
        )
        if end % (8 * batch) == 0 or end == total:
            print(f"midgame paired repeats {end}/{total}; {branches} distinct branches", flush=True)
    if any((p < 0).any() for p in points) or any(
        reply is None for group in replies for reply in group
    ):
        raise ValueError("Incomplete paired outcomes")
    return (
        points,
        replies,
        seeds.reshape(len(cases), repeats, 4),
        action_seeds.reshape(len(cases), repeats),
        branches,
    )
