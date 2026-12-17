"""On-policy V5.3 batches with synchronized, training-only opponent targets."""

from __future__ import annotations
from collections import defaultdict
import numpy as np
import torch
import pikapro
from selfplay.order_rollouts import (
    _forced_pairs,
    _finished_labels,
    _sample,
    _projected_log,
    _Request,
)
from vgc.rl.rust_search import _choice_str_from_slots, _factored_mask_for_battle
from vgc.rl.context_order import ContextOrder


def opponent_targets(jobs, actions, space):
    # Only simultaneous regular turns are labeled. Never align by row offset:
    # a replacement can require a choice from just one side.
    index = {(j.game, j.side): i for i, j in enumerate(jobs) if j.forced_pairs is None}
    targets = np.full((len(jobs), 2), -1, dtype=np.int64)
    for (game, side), i in index.items():
        other = index.get((game, 1 - side))
        if other is not None:
            a = actions[other]
            targets[i] = (a >= space.switch_base).astype(np.int64) + (a == space.pass_index).astype(
                np.int64
            )
    return targets


@torch.no_grad()
def collect(model, pool, count, seed, device):
    """Return CPU tensors for a fresh batch, with one local game ID for both seats.

    A move request's target spans the next resolution only, through the next
    request for either seat or the terminal log. Forced replacements have no
    order target. The model sees each seat's rich view and log prefix only.
    """
    if count < 1:
        raise ValueError("Expected at least one battle")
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
    base = model
    preview_obs = np.stack([b.encode_rich(s) for b in games for s in range(2)])
    preview = base.preview_logits(base.encode_board(torch.from_numpy(preview_obs).to(device)))
    orders, prev_lp = _sample(preview, torch.ones_like(preview.cpu(), dtype=torch.bool), generator)
    orders = orders.reshape(-1, 2)
    for battle, pair in zip(games, orders, strict=True):
        for side, order in enumerate(pair):
            battle.submit(side, str(space.decode(space.joint_size + int(order))))

    trackers = defaultdict(ContextOrder)
    seen = defaultdict(list)
    cutoffs = defaultdict(list)
    chunks = []
    n = 0
    # Replacements consume a request without advancing the turn counter.
    for _ in range(1000):
        jobs = []
        for game, battle in enumerate(games):
            if battle.over:
                continue
            for side in range(2):
                kind = battle.request_kind(side)
                if kind not in {"move", "force_switch", "wait"}:
                    raise ValueError(f"Unexpected post-preview request {kind!r}")
                key = (game, side)
                prior = seen[key]
                lines = _projected_log(battle, side, prior)
                seen[key] = lines
                row = n + len(jobs) if kind == "move" else None
                cutoffs[key].append((len(lines), row))
                tracker = trackers[key]
                tracker.observe(lines[len(prior) :])
                if kind == "wait":
                    continue
                rich = battle.encode_rich(side)
                mask, min_switches, mapping = _factored_mask_for_battle(battle, side, space, rich)
                pairs = None
                if kind == "force_switch":
                    pairs = _forced_pairs(battle, side, space, mask, mapping)
                    mask[: space.slot_size] = False
                    mask[list(pairs)] = True
                jobs.append(
                    _Request(
                        game,
                        side,
                        battle.turn,
                        tracker.encode(rich, side),
                        mask,
                        min_switches,
                        mapping,
                        pairs,
                    )
                )
        if not jobs:
            break
        obs = torch.from_numpy(np.stack([j.obs for j in jobs])).to(device)
        size = len(jobs)
        padding = (-size) % 64 if device == "mps" else 0
        enc = model.encode_board(torch.nn.functional.pad(obs, (0, 0, 0, padding)))
        value = base.value_from_context(enc.context)[0][:size].cpu().numpy()
        masks = np.stack([j.mask for j in jobs])
        m0 = torch.from_numpy(masks[:, : space.slot_size])
        a0, lp0 = _sample(base.slot0_logits(enc)[:size], m0, generator)
        min_switches = np.array([j.min_switches for j in jobs], dtype=np.uint8)
        m1 = torch.from_numpy(space.pair_mask(masks, min_switches, a0.numpy()))
        for i, job in enumerate(jobs):
            if job.forced_pairs is not None:
                m1[i] = torch.from_numpy(job.forced_pairs[int(a0[i])])
        a1, lp1 = _sample(
            base.slot1_logits(enc, torch.nn.functional.pad(a0, (0, padding)).to(device))[:size],
            m1,
            generator,
        )
        actions = torch.stack((a0, a1), 1).numpy()
        action_masks = torch.stack((m0, m1), 1).numpy()
        old_lp = (lp0 + lp1).numpy()
        chunks.append(
            dict(
                game=np.array([j.game for j in jobs]),
                side=np.array([j.side for j in jobs]),
                obs=np.stack([j.obs for j in jobs]),
                actions=actions,
                masks=action_masks,
                value=value,
                old_lp=old_lp,
                opponent=opponent_targets(jobs, actions, space),
            )
        )
        n += size
        for job, a in zip(jobs, actions, strict=True):
            wire = _choice_str_from_slots(int(a[0]), int(a[1]), space, job.mapping)
            games[job.game].submit(job.side, wire)
    if not chunks or not all(b.over for b in games):
        raise ValueError("Unfinished games")
    tensors = {k: torch.from_numpy(np.concatenate([c[k] for c in chunks])) for k in chunks[0]}
    outcomes = torch.tensor(
        [0.0 if b.winner is None else 1.0 if b.winner == 0 else -1.0 for b in games]
    )
    tensors["target"] = outcomes[tensors["game"]] * (1 - 2 * tensors["side"])
    tensors["labels"] = torch.from_numpy(_finished_labels(games, seen, cutoffs, n))
    if not tensors["masks"].gather(-1, tensors["actions"].unsqueeze(-1)).all():
        raise ValueError("Invalid sampled choice")
    return tensors, dict(
        obs=torch.from_numpy(preview_obs),
        actions=orders.flatten(),
        old_lp=prev_lp,
        target=torch.stack((outcomes, -outcomes), 1).flatten(),
    )
