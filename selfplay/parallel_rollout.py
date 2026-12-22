"""Collect V5 league batches on several CPU cores while the GPU is reserved for learning.

One performance core plays about as many games per second with the network on the CPU as the
whole GPU path did, because lockstep batches are too small to fill the GPU. Each batch is cut
into a fixed number of shards with their own seeds, so the data depends on the seed and the
shard count but never on how many workers happened to run (a run may change worker count, for
example between daytime and unattended use, without changing its games).
"""

from __future__ import annotations

import multiprocessing as mp
import os
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch

SHARDS = 10

_STATE: dict = {}


def shard_sizes(count: int, shards: int = SHARDS) -> list[int]:
    """Split `count` games into even-sized shards, so learner seats stay balanced."""
    if count < 2 or count % 2:
        raise ValueError("Expected a positive, even number of battles")
    pairs, extra = divmod(count // 2, min(shards, count // 2))
    return [2 * (pairs + (i < extra)) for i in range(min(shards, count // 2))]


def _start(build, pool, learner, opponent, nice):
    torch.set_num_threads(1)
    if nice:
        os.nice(nice)
    _STATE.update(pool=pool, shared=(learner, opponent))
    # The models read the shared weights directly; the parent only writes between batches.
    models = []
    for weights in (learner, opponent):
        model = build().requires_grad_(False)
        model.load_state_dict(weights, assign=True)
        models.append(model.eval())
    _STATE["models"] = models


def _play(count, seed, league):
    from selfplay.v5_league_rollout import collect

    learner, opponent = _STATE["models"]
    rows, preview = collect(
        learner, _STATE["pool"], count, seed, "cpu", opponent=opponent if league else None
    )
    return tuple({k: v.numpy() for k, v in group.items()} for group in (rows, preview))


class ParallelCollector:
    """Worker processes that share one copy of the learner's and the opponent's weights.

    `build` must be picklable and return a CPU policy with the learner's architecture.
    """

    def __init__(self, build: Callable, pool, workers: int, *, nice: int = 0):
        if workers < 1:
            raise ValueError("Expected at least one worker")
        state = build().state_dict()
        self._weights = [
            {k: v.detach().clone().share_memory_() for k, v in state.items()} for _ in range(2)
        ]
        self._pending = 0
        self._executor = ProcessPoolExecutor(
            workers,
            mp_context=mp.get_context("spawn"),
            initializer=_start,
            initargs=(build, pool, *self._weights, nice),
        )

    def _write(self, slot: int, model) -> None:
        if self._pending:
            raise RuntimeError("Cannot change weights while games are being played")
        state = model.state_dict()
        if state.keys() != self._weights[slot].keys():
            raise ValueError("Policy architecture differs from the workers'")
        for key, value in state.items():
            self._weights[slot][key].copy_(value)

    def set_opponent(self, model) -> None:
        self._write(1, model)

    def submit(self, model, count: int, seed: int, *, league: bool):
        """Copy the learner's current weights, start the games and return a handle."""
        self._write(0, model)
        seeds = np.random.SeedSequence(seed).generate_state(SHARDS, np.uint32).tolist()
        sizes = shard_sizes(count)
        futures = [
            self._executor.submit(_play, n, s, league) for n, s in zip(sizes, seeds, strict=False)
        ]
        self._pending += 1
        return sizes, futures

    def result(self, handle) -> tuple[dict, dict]:
        sizes, futures = handle
        try:
            parts = [f.result() for f in futures]
        finally:
            self._pending -= 1
        offsets = np.cumsum([0, *sizes])
        merged = []
        for i in range(2):
            group = {}
            for key in parts[0][i]:
                arrays = [
                    p[i][key] + offset if key == "game" else p[i][key]
                    for p, offset in zip(parts, offsets, strict=False)
                ]
                group[key] = torch.from_numpy(np.concatenate(arrays))
            merged.append(group)
        return merged[0], merged[1]

    def collect(self, model, count: int, seed: int, *, league: bool) -> tuple[dict, dict]:
        return self.result(self.submit(model, count, seed, league=league))

    def close(self) -> None:
        self._executor.shutdown(cancel_futures=True)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
