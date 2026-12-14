"""Paired terminal continuations under the frozen V5.1 behavior policy."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch.nn.functional import pad

from offline.arena_v51 import _choose
from selfplay.order_rollouts import _forced_pairs
from vgc.rl.public_history import V5_OBS_SIZE
from vgc.rl.rust_policy import RICH_OBS_SIZE
from vgc.rl.rust_search import _choice_str_from_slots, _factored_mask_for_battle

_DRAW_CHUNK = 128


@dataclass(frozen=True)
class _Request:
    game: int
    side: int
    obs: np.ndarray
    mask: np.ndarray
    min_switches: int
    mapping: dict[int, int]
    forced: dict[int, np.ndarray] | None
    draws: np.ndarray


def _request(game, side, battle, space, draws):
    kind = battle.request_kind(side)
    if kind not in ("move", "force_switch"):
        raise ValueError(f"Unexpected continuation request {kind!r}")
    obs = battle.encode_rich(side)
    mask, min_switches, mapping = _factored_mask_for_battle(battle, side, space, obs)
    forced = None
    if kind == "force_switch":
        forced = _forced_pairs(battle, side, space, mask, mapping)
        mask[: space.slot_size] = False
        mask[list(forced)] = True
    return _Request(game, side, obs, mask, min_switches, mapping, forced, draws)


def _choose_wires(model, jobs, space, device):
    obs = torch.from_numpy(np.stack([job.obs for job in jobs])).to(device)
    # The trained order adapter can still affect tokens with its history
    # inputs zeroed. Preserve the exact behavior actor used in V5.1.
    enc = model.encode_board(pad(obs, (0, V5_OBS_SIZE - RICH_OBS_SIZE)))
    masks = np.stack([job.mask for job in jobs])
    draws = torch.from_numpy(np.stack([job.draws for job in jobs]))
    first = _choose(
        model.base.slot0_logits(enc).cpu(),
        torch.from_numpy(masks[:, : space.slot_size]),
        draws[:, 0],
    )
    min_switches = np.array([j.min_switches for j in jobs], dtype=np.uint8)
    second_masks = space.pair_mask(masks, min_switches, first.numpy())
    for i, job in enumerate(jobs):
        if job.forced is not None:
            second_masks[i] = job.forced[int(first[i])]
    second = _choose(
        model.base.slot1_logits(enc, first.to(device)).cpu(),
        torch.from_numpy(second_masks),
        draws[:, 1],
    )
    return [
        _choice_str_from_slots(a, b, space, job.mapping)
        for job, a, b in zip(jobs, first.tolist(), second.tolist(), strict=True)
    ]


def _check_fork(root, branch):
    for side in (0, 1):
        seat = f"p{side + 1}"
        if (
            branch.request_kind(side) != root.request_kind(side)
            or branch.log(seat) != root.log(seat)
            or not np.array_equal(branch.encode_rich(side), root.encode_rich(side))
        ):
            raise ValueError(f"Fork changed {seat}'s observed state before either choice")


def _continue_batch(model, cases, flat_ids, simulator_seeds, action_seeds, repeats, output, device):
    streams = [np.random.default_rng(seed) for seed in action_seeds]
    draws = np.stack([stream.random((_DRAW_CHUNK, 2, 2)) for stream in streams])
    games, roots, replies = [], [], []
    for i, flat in enumerate(flat_ids):
        case_index, repeat = divmod(flat, repeats)
        root, side, first_wire, second_wire, opponent_wire = cases[case_index]
        rng = simulator_seeds[i].tolist()
        first, second = root.fork(seed=rng), root.fork(seed=rng)
        if repeat == 0:
            _check_fork(root, first)
        if first.over or first.request_kind(side) not in ("move", "force_switch"):
            raise ValueError(f"No candidate action requested in case {case_index}")
        games.extend((first, second))
        roots.append((side, first_wire, second_wire, opponent_wire))
        if first.request_kind(1 - side) == "wait":
            if opponent_wire is not None:
                raise ValueError(f"Opponent is waiting in case {case_index}")
        elif opponent_wire is None:
            replies.append(_request(i, 1 - side, first, first.space, draws[i, 0, 1 - side]))

    space = games[0].space
    sampled = {}
    if replies:
        sampled = dict(
            zip(
                (j.game for j in replies),
                _choose_wires(model, replies, space, device),
                strict=True,
            )
        )
    for i, (side, first_wire, second_wire, opponent_wire) in enumerate(roots):
        reply = sampled.get(i, opponent_wire)
        for g, action in enumerate((first_wire, second_wire), start=2 * i):
            wires = (action, reply) if side == 0 else (reply, action)
            for s, wire in enumerate(wires):
                if wire is not None:
                    games[g].submit(s, wire)

    requests = np.zeros((len(games), 2), dtype=int)
    while not all(battle.over for battle in games):
        if requests.max() + 1 >= draws.shape[1]:
            extra = np.stack([stream.random((_DRAW_CHUNK, 2, 2)) for stream in streams])
            draws = np.concatenate((draws, extra), axis=1)
        jobs = []
        for g, battle in enumerate(games):
            if battle.over:
                continue
            for s in (0, 1):
                if battle.request_kind(s) != "wait":
                    requests[g, s] += 1
                    jobs.append(_request(g, s, battle, space, draws[g // 2, requests[g, s], s]))
        if not jobs:
            raise ValueError("Continuation stalled before a terminal outcome")
        for job, wire in zip(jobs, _choose_wires(model, jobs, space, device), strict=True):
            games[job.game].submit(job.side, wire)

    for i, flat in enumerate(flat_ids):
        case_index, repeat = divmod(flat, repeats)
        side = roots[i][0]
        for branch in (0, 1):
            winner = games[2 * i + branch].winner
            output[case_index, repeat, branch] = 0.5 if winner is None else float(winner == side)


@torch.no_grad()
def outcomes(model, cases, repeats, seed, *, batch=128):
    """Return win points in [case, paired repeat, candidate action] order.

    A case is (battle, side, first wire, second wire, opponent wire or None).
    If the opponent is acting and no wire is supplied, sample its initial
    reply once per repeat from the frozen actor. Both branches share the
    simulator seed, that reply, and subsequent draws by seat and request.
    """
    if repeats < 1 or batch < 1:
        raise ValueError("Expected positive repeat and batch counts")
    if any(side not in (0, 1) for _, side, _, _, _ in cases):
        raise ValueError("Expected evaluated side 0 or 1")
    result = np.empty((len(cases), repeats, 2), dtype=np.float32)
    rng = np.random.default_rng(seed)
    total = len(cases) * repeats
    simulator_seeds = rng.integers(1, 65536, size=(total, 4))
    action_seeds = rng.integers(0, 2**63, size=total)
    device = next(model.parameters()).device
    for start in range(0, total, batch):
        end = min(start + batch, total)
        _continue_batch(
            model,
            cases,
            range(start, end),
            simulator_seeds[start:end],
            action_seeds[start:end],
            repeats,
            result,
            device,
        )
    return result
