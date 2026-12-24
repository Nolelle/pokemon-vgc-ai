"""Collect V5 league batches on several CPU cores while the GPU is reserved for learning.

One performance core plays about as many games per second with the network on the CPU as the
whole GPU path did, because lockstep batches are too small to fill the GPU. Each batch is cut
into a fixed number of shards with their own seeds, so the data depends on the seed and the
shard count but never on how many workers happened to run (a run may change worker count, for
example between daytime and unattended use, without changing its games). Between batches the
same processes can compute part of each gradient; see `shared_update`.
"""

from __future__ import annotations

import multiprocessing as mp
import os
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from types import SimpleNamespace

import numpy as np
import pikapro
import torch
import torch.nn.functional as F

# Bigger shards make better use of a core; five give each of the usual five workers one shard.
SHARDS = 5

_STATE: dict = {}


def shard_sizes(count: int, shards: int = SHARDS) -> list[int]:
    """Split `count` games into even-sized shards, so learner seats stay balanced."""
    if count < 2 or count % 2:
        raise ValueError("Expected a positive, even number of battles")
    pairs, extra = divmod(count // 2, min(shards, count // 2))
    return [2 * (pairs + (i < extra)) for i in range(min(shards, count // 2))]


class Seating:
    """Build battles with our team in seat (game % 2), where league learners sit.

    The other seat draws from the pool with its own generator. Battle seeds are untouched.
    """

    def __init__(self, own: str, pool, seed: int):
        teams, weights = zip(*pool, strict=True)
        self.own, self.teams = own, teams
        self.probs = np.array(weights, dtype=float) / sum(weights)
        self.rng, self.game = np.random.default_rng(seed), 0

    def __call__(self, format_id, teams, **kwargs):
        foe = self.teams[self.rng.choice(len(self.teams), p=self.probs)]
        pair = [foe, self.own] if self.game % 2 else [self.own, foe]
        self.game += 1
        return pikapro.Battle(format_id, pair, **kwargs)


class LeanEncoder(torch.nn.Module):
    """The pre-norm ReLU `nn.TransformerEncoder`, without its overhead on small CPU batches."""

    def __init__(self, encoder):
        super().__init__()
        for x in encoder.layers:
            plain = x.norm_first and x.activation is F.relu and x.self_attn.batch_first
            if not plain or x.training or encoder.norm is not None:
                raise ValueError("Unsupported transformer layer")
        self.layers = encoder.layers

    def forward(self, x):
        batch, tokens, width = x.shape
        for layer in self.layers:
            attn = layer.self_attn
            y = layer.norm1(x).view(-1, width)
            y = F.linear(y, attn.in_proj_weight, attn.in_proj_bias)
            y = y.view(batch, tokens, 3, attn.num_heads, -1).permute(2, 0, 3, 1, 4)
            y = F.scaled_dot_product_attention(*y.unbind(0)).transpose(1, 2).reshape(-1, width)
            x = x + attn.out_proj(y).view_as(x)
            y = layer.norm2(x).view(-1, width)
            x = x + layer.linear2(F.relu(layer.linear1(y))).view_as(x)
        return x


def _start(build, pool, learner, opponent, nice, own, gradients):
    torch.set_num_threads(1)
    if nice:
        os.nice(nice)
    _STATE.update(pool=pool, own=own, shared=(learner, opponent))
    # The models read the shared weights directly; the parent only writes between batches.
    models = []
    for weights in (learner, opponent):
        model = build().requires_grad_(False)
        model.load_state_dict(weights, assign=True)
        models.append(model.eval())
    _STATE["models"] = models
    # The same shared weights again, but tracking gradients, for `shared_update`.
    student = build()
    student.load_state_dict(learner, assign=True)
    _STATE.update(student=student.eval().requires_grad_(True), gradients=gradients)
    for model in (*models, student):
        model.base.board = LeanEncoder(model.base.board)


def _learn(slot, rows, preview, totals, fresh):
    """Add one share of a minibatch's gradient to its shared buffer and return its statistics."""
    from selfplay.shared_update import share_loss

    student, buffer = _STATE["student"], _STATE["gradients"][slot]
    buffer.zero_()
    offset = 0
    for p in student.parameters():
        p.grad = buffer[offset : offset + p.numel()].view_as(p)
        offset += p.numel()
    loss, stats = share_loss(student, rows, preview, totals, fresh=fresh)
    loss.backward()
    return stats.numpy()


def _play(count, seed, league):
    from selfplay import v5_league_rollout, v53_rollout

    learner, opponent = _STATE["models"]
    battles = pikapro
    if _STATE["own"] is not None:
        # The collectors stay frozen for finished campaigns, so only their simulator is swapped.
        names = {k: v for k, v in vars(pikapro).items() if not k.startswith("__")}
        seating = Seating(_STATE["own"], _STATE["pool"], seed + 7)
        battles = SimpleNamespace(**{**names, "Battle": seating})
    v5_league_rollout.pikapro = v53_rollout.pikapro = battles
    try:
        rows, preview = v5_league_rollout.collect(
            learner, _STATE["pool"], count, seed, "cpu", opponent=opponent if league else None
        )
    finally:
        v5_league_rollout.pikapro = v53_rollout.pikapro = pikapro
    return tuple({k: v.numpy() for k, v in group.items()} for group in (rows, preview))


class ParallelCollector:
    """Worker processes that share one copy of the learner's and the opponent's weights.

    `build` must be picklable and return a CPU policy with the learner's architecture. With `own`,
    that packed team fills the learner's seat, or alternating seats when both seats learn.
    """

    def __init__(self, build: Callable, pool, workers: int, *, nice: int = 0, own=None):
        if workers < 1:
            raise ValueError("Expected at least one worker")
        state = build().state_dict()
        self._weights = [
            {k: v.detach().clone().share_memory_() for k, v in state.items()} for _ in range(2)
        ]
        # One buffer per helper, flat in the order of `model.parameters()`.
        self.workers = workers
        names = [k for k, _ in build().named_parameters()]
        self._flat = torch.cat([state[k].reshape(-1) for k in names]).share_memory_()
        self.gradients = torch.zeros(workers, len(self._flat)).share_memory_()
        # The learner's weights are views of one buffer, so a step needs a single GPU transfer.
        parts = self._flat.split([state[k].numel() for k in names])
        for key, part in zip(names, parts, strict=True):
            self._weights[0][key] = part.view_as(state[key])
        self._pending = 0
        self._executor = ProcessPoolExecutor(
            workers,
            mp_context=mp.get_context("spawn"),
            initializer=_start,
            initargs=(build, pool, *self._weights, nice, own, self.gradients),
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

    def set_parameters(self, model) -> None:
        """Copy only the learner's parameters, which is all that an optimizer step changes."""
        if self._pending:
            raise RuntimeError("Cannot change weights while games are being played")
        with torch.no_grad():
            self._flat.copy_(torch.cat([p.reshape(-1) for p in model.parameters()]))

    def learn(self, slot: int, rows, preview, totals, *, fresh: bool):
        """Start one share of a minibatch on a helper; its gradient lands in `gradients[slot]`."""
        return self._executor.submit(_learn, slot, rows, preview, totals, fresh)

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
