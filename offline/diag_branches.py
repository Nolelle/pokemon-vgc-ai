"""Finish saved public positions many times with frozen policies, on paired random streams."""

from __future__ import annotations

import numpy as np
import torch

from offline.v52_continue import _check_fork
from offline.v5_public_mc import public_request, sample_choices
from vgc.models import PolicyConfig
from vgc.rl.v5_live import V5RustExactMirror

MAX_REQUESTS = 1000


def hypotheses(battle, team, memory, history, count=10):
    """Fog-safe guesses of the hidden board. Returns the open mirror and (root, weight) pairs."""
    mirror = V5RustExactMirror(
        team,
        PolicyConfig(exact_search_total_hypotheses=count),
        history_provider=lambda _tag: history,
    )
    rows = [
        (mirror.build(battle, h, memory=memory), float(h.weight))
        for h in mirror.hypotheses(battle, memory=memory, worlds=count)
    ]
    return mirror, rows


@torch.no_grad()
def finish(worlds, ours, theirs, repeats, seed, arms=(None,), replies=None):
    """Mean points per (repeat, arm).

    worlds: (root, weight) pairs. Each arm is None (the policy also picks our first action) or a
    list with one wire per world. replies, if given, holds the allowed first opposing wires per
    world. Arms share the hidden world, engine seed, first reply and action draws.
    """
    rng = np.random.default_rng(seed)
    weights = np.array([w for _, w in worlds])
    groups = rng.choice(len(worlds), size=repeats, p=weights / weights.sum())
    engine = rng.integers(1, 65536, (repeats, 4))
    draws = [
        np.random.default_rng(int(s)).random((2, MAX_REQUESTS + 1, 2))
        for s in rng.integers(0, 2**63, repeats)
    ]
    branches, roots, pair = [], [], []
    for k, g in enumerate(groups):
        root = worlds[g][0]
        reply = str(rng.choice(replies[g])) if replies else None
        for arm in arms:
            clone = root.battle.fork(seed=engine[k].tolist())
            _check_fork(root.battle, clone)
            first = {root.our_side_idx: arm[g] if arm else None, root.opp_side_idx: reply}
            for seat in (0, 1):
                if first[seat] is not None:
                    if first[seat] not in set(map(str, clone.legal_choices(seat))):
                        raise ValueError("Illegal first choice")
                    clone.submit(seat, first[seat])
            branches.append(clone)
            roots.append(root)
            pair.append(k)
    counts = np.zeros((len(branches), 2), dtype=int)
    space = branches[0].space
    for _ in range(MAX_REQUESTS):
        jobs = {0: [], 1: []}
        for i, (clone, root) in enumerate(zip(branches, roots, strict=True)):
            if clone.over:
                continue
            for seat in (0, 1):
                if clone.request_kind(seat) == "wait":
                    continue
                counts[i, seat] += 1
                job = public_request(i, root, clone, seat, draws[pair[i]][seat, counts[i, seat]])
                jobs[int(seat != root.our_side_idx)].append(job)
        if not any(jobs.values()):
            break
        if ours is theirs:
            jobs = {0: jobs[0] + jobs[1], 1: []}
        chosen = sample_choices(ours, jobs[0], space) + sample_choices(theirs, jobs[1], space)
        for i, seat, wire in chosen:
            branches[i].submit(seat, wire)
    if not all(c.over for c in branches):
        raise ValueError("Unfinished continuation")
    points = [
        0.5 if c.winner is None else float(c.winner == r.our_side_idx)
        for c, r in zip(branches, roots, strict=True)
    ]
    return np.array(points).reshape(repeats, len(arms))
