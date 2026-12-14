"""Evaluate extra matrix-search cells in bounded batches of simulated branches."""

from itertools import batched
from time import monotonic

import numpy as np

from vgc.rl import rust_search as search


def _evaluate_batch(branches, policy, space, rollout_turns, check_deadline):
    clones = []
    roots = []
    starts = []
    for _, root, own_wire, opp_wire, seed in branches:
        check_deadline()
        clone = root.battle.fork(seed=seed)
        starts.append(clone.turn)
        our_side = root.our_side_idx
        their_side = root.opp_side_idx
        if own_wire != "<wait>" and clone.request_kind(our_side) != "wait":
            clone.submit(our_side, own_wire)
        if not clone.over and opp_wire != "<wait>" and clone.request_kind(their_side) != "wait":
            clone.submit(their_side, opp_wire)
        clones.append(clone)
        roots.append(root)

    check_deadline()
    search._batch_resolve_forced_switches(clones, starts, roots, policy, space)
    values = np.zeros(len(clones), dtype=float)

    def record_terminals(indices):
        remaining = []
        for i in indices:
            if not clones[i].over:
                remaining.append(i)
            elif (winner := clones[i].winner) is not None:
                values[i] = 1.0 if winner == roots[i].our_side_idx else -1.0
        return remaining

    def advance(indices, turns):
        for _ in range(turns):
            if not indices:
                break
            check_deadline()
            search._batch_step_policy_rollout(
                [clones[i] for i in indices], [roots[i] for i in indices], policy, space
            )
            indices = record_terminals(indices)
        return indices

    def observations(indices):
        check_deadline()
        return np.stack([roots[i].encode_obs(clones[i], roots[i].our_side_idx) for i in indices])

    pending = advance(record_terminals(range(len(clones))), rollout_turns)
    if pending:
        obs = observations(pending)
        mons = obs[:, : 12 * search.RICH_MON_WIDTH].reshape(len(pending), 12, search.RICH_MON_WIDTH)
        # Mirror matrix search's extension for a living active Pokémon under Perish Song.
        perish = ((mons[:, :, 10] > 0.5) & (mons[:, :, 11] < 0.5) & (mons[:, :, 80] > 0.0)).any(
            axis=1
        )
        normal_idx = [i for i, affected in zip(pending, perish, strict=True) if not affected]
        if normal_idx:
            check_deadline()
            values[normal_idx] = search._batched_values_from_obs(policy, obs[~perish])

        extra_turns = 3 if rollout_turns == 0 else 2
        extended = advance(
            [i for i, affected in zip(pending, perish, strict=True) if affected], extra_turns
        )
        if extended:
            ext_obs = observations(extended)
            check_deadline()
            values[extended] = search._batched_values_from_obs(policy, ext_obs)

    check_deadline()
    return values


def evaluate(jobs, policy, space, seeds, *, batch_size=256, rollout_turns=1, deadline=None):
    """Return the unregularized mean value of each (world, own wire, opponent wire) job.

    The batch size limits simultaneously retained branches, including separate seeds
    for the same cell. An absolute ``time.monotonic()`` deadline is checked between
    engine and model calls. If it expires, no partial result is returned.
    """
    seeds = tuple(seeds)
    if not seeds or batch_size < 1 or rollout_turns < 0:
        raise ValueError(
            "expected at least one seed, a positive batch size, and nonnegative rollout turns"
        )

    def check_deadline():
        if deadline is not None and monotonic() >= deadline:
            raise TimeoutError("matrix cell evaluation exceeded its deadline")

    branches = (
        (i, root, own_wire, opp_wire, seed)
        for i, (root, own_wire, opp_wire) in enumerate(jobs)
        for seed in seeds
    )
    totals = []
    check_deadline()
    for batch in batched(branches, batch_size):
        values = _evaluate_batch(batch, policy, space, rollout_turns, check_deadline)
        for (i, *_), value in zip(batch, values, strict=True):
            if i == len(totals):
                totals.append(value)
            else:
                totals[i] += value
    check_deadline()
    return np.asarray(totals, dtype=float) / len(seeds)
