"""Collect learner trajectories against a frozen league policy."""

from __future__ import annotations

from collections import defaultdict

import numpy as np
import pikapro
import torch
from torch.nn.functional import pad

from selfplay import v53_rollout
from selfplay.order_rollouts import (
    _finished_labels,
    _forced_pairs,
    _projected_log,
    _Request,
    _sample,
)
from vgc.rl.context_order import ContextOrder
from vgc.rl.rust_policy import RustFactoredPolicy
from vgc.rl.rust_search import _choice_str_from_slots, _factored_mask_for_battle


def _encode(policy, obs, device):
    # Bound the number of attention shapes cached on Metal as games finish.
    padding = (-len(obs)) % 64 if device.type == "mps" else 0
    return policy.encode_board(pad(torch.from_numpy(obs).to(device), (0, 0, 0, padding)))


def _preview(policy, obs, device, generator):
    logits = policy.preview_logits(_encode(policy, obs, device))[: len(obs)]
    return _sample(logits, torch.ones_like(logits, device="cpu", dtype=torch.bool), generator)


def _actions(policy, jobs, space, device, generator, *, record):
    obs = np.stack([job.obs for job in jobs])
    size = len(jobs)
    enc = _encode(policy, obs, device)
    masks = np.stack([job.mask for job in jobs])
    m0 = torch.from_numpy(masks[:, : space.slot_size])
    a0, lp0 = _sample(policy.slot0_logits(enc)[:size], m0, generator)
    min_switches = np.array([job.min_switches for job in jobs], dtype=np.uint8)
    m1 = torch.from_numpy(space.pair_mask(masks, min_switches, a0.numpy()))
    for i, job in enumerate(jobs):
        if job.forced_pairs is not None:
            m1[i] = torch.from_numpy(job.forced_pairs[int(a0[i])])
    a1, lp1 = _sample(
        policy.slot1_logits(enc, pad(a0.to(device), (0, len(enc.context) - size)))[:size],
        m1,
        generator,
    )
    actions = torch.stack((a0, a1), 1).numpy()
    if not record:
        return actions, None
    return actions, dict(
        game=np.array([job.game for job in jobs]),
        side=np.array([job.side for job in jobs]),
        obs=obs,
        actions=actions,
        masks=torch.stack((m0, m1), 1).numpy(),
        value=policy.value_from_context(enc.context)[0][:size].cpu().numpy(),
        old_lp=(lp0 + lp1).numpy(),
    )


@torch.no_grad()
def collect(model, pool, count, seed, device, opponent=None):
    """Collect CPU training tensors with the frozen policy in alternating seats.

    Both policies use the same action masks and choose from their own views.
    Simultaneous opposing choices become labels only after action sampling.
    """
    if opponent is None:
        return v53_rollout.collect(model, pool, count, seed, device)
    if count < 1:
        raise ValueError("Expected at least one battle")
    device = torch.device(device)
    rng = np.random.default_rng(seed)
    generator = torch.Generator().manual_seed(seed)
    teams, weights = zip(*pool, strict=True)
    probs = np.array(weights, dtype=float) / sum(weights)
    games = []
    for _ in range(count):
        a, b = rng.choice(len(teams), 2, replace=False, p=probs)
        games.append(
            pikapro.Battle(
                "championsvgc",
                [teams[a], teams[b]],
                seed=rng.integers(1, 65536, 4).tolist(),
                players=["p1", "p2"],
                log=True,
            )
        )
    space = games[0].space
    game_ids = np.arange(count)
    learner_sides = game_ids % 2
    preview_obs = np.stack([b.encode_rich(s) for b, s in zip(games, learner_sides, strict=True)])
    foe_preview_obs = np.stack(
        [b.encode_rich(1 - s) for b, s in zip(games, learner_sides, strict=True)]
    )
    preview_actions, preview_lp = _preview(model, preview_obs, device, generator)
    foe_orders, _ = _preview(opponent, foe_preview_obs, device, generator)
    orders = np.empty((count, 2), dtype=np.int64)
    orders[game_ids, learner_sides] = preview_actions.numpy()
    orders[game_ids, 1 - learner_sides] = foe_orders.numpy()
    for battle, pair in zip(games, orders, strict=True):
        for side, order in enumerate(pair):
            battle.submit(side, str(space.decode(space.joint_size + int(order))))

    trackers = defaultdict(ContextOrder)
    seen = defaultdict(list)
    cutoffs = defaultdict(list)
    foe_uses_context = not isinstance(opponent, RustFactoredPolicy)
    chunks = []
    n = 0
    # Use the same safety ceiling as symmetric play, including replacements.
    for _ in range(1000):
        jobs = []
        learner_rows = []
        foe_rows = []
        for game, battle in enumerate(games):
            if battle.over:
                continue
            for side in range(2):
                kind = battle.request_kind(side)
                if kind not in {"move", "force_switch", "wait"}:
                    raise ValueError(f"Unexpected post-preview request {kind!r}")
                learner = side == learner_sides[game]
                key = (game, side)
                if learner or foe_uses_context:
                    prior = seen[key]
                    lines = _projected_log(battle, side, prior)
                    trackers[key].observe(lines[len(prior) :])
                    seen[key] = lines
                    if learner:
                        row = n + len(learner_rows) if kind == "move" else None
                        cutoffs[key].append((len(lines), row))
                if kind == "wait":
                    continue
                rich = battle.encode_rich(side)
                mask, min_switches, mapping = _factored_mask_for_battle(battle, side, space, rich)
                pairs = None
                if kind == "force_switch":
                    pairs = _forced_pairs(battle, side, space, mask, mapping)
                    mask[: space.slot_size] = False
                    mask[list(pairs)] = True
                obs = trackers[key].encode(rich, side) if learner or foe_uses_context else rich
                (learner_rows if learner else foe_rows).append(len(jobs))
                jobs.append(
                    _Request(game, side, battle.turn, obs, mask, min_switches, mapping, pairs)
                )
        if not jobs:
            break
        actions = np.empty((len(jobs), 2), dtype=np.int64)
        learner_chunk = None
        if learner_rows:
            actions[learner_rows], learner_chunk = _actions(
                model, [jobs[i] for i in learner_rows], space, device, generator, record=True
            )
        if foe_rows:
            actions[foe_rows], _ = _actions(
                opponent, [jobs[i] for i in foe_rows], space, device, generator, record=False
            )
        if learner_chunk is not None:
            learner_chunk["opponent"] = v53_rollout.opponent_targets(jobs, actions, space)[
                learner_rows
            ]
            chunks.append(learner_chunk)
            n += len(learner_rows)
        for job, action in zip(jobs, actions, strict=True):
            wire = _choice_str_from_slots(int(action[0]), int(action[1]), space, job.mapping)
            games[job.game].submit(job.side, wire)

    if not chunks or not all(b.over for b in games):
        raise ValueError("Unfinished games")
    tensors = {key: torch.from_numpy(np.concatenate([c[key] for c in chunks])) for key in chunks[0]}
    outcomes = torch.tensor(
        [0.0 if b.winner is None else 1.0 if b.winner == 0 else -1.0 for b in games]
    )
    tensors["target"] = outcomes[tensors["game"]] * (1 - 2 * tensors["side"])
    tensors["labels"] = torch.from_numpy(_finished_labels(games, seen, cutoffs, n))
    if not tensors["masks"].gather(-1, tensors["actions"].unsqueeze(-1)).all():
        raise ValueError("Invalid sampled choice")
    return tensors, dict(
        game=torch.from_numpy(game_ids),
        side=torch.from_numpy(learner_sides),
        obs=torch.from_numpy(preview_obs),
        actions=preview_actions,
        old_lp=preview_lp,
        target=outcomes * (1 - 2 * torch.from_numpy(learner_sides)),
    )
