"""On-policy self-play with separate pre-action observations and order targets."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

import numpy as np
import pikapro
import torch

from offline.md_order_probe import labels
from vgc.rl.public_history import PublicHistory
from vgc.rl.rust_search import _choice_str_from_slots, _factored_mask_for_battle


@dataclass
class _Request:
    game: int
    side: int
    turn: int
    obs: np.ndarray
    mask: np.ndarray
    min_switches: int
    mapping: dict[int, int]
    forced_pairs: dict[int, np.ndarray] | None


def _forced_pairs(battle, side, space, mask, mapping):
    """Condition on complete legal choices when replacement slots can pass independently."""
    legal = {str(c) for c in battle.legal_choices(side)}
    pairs = {}
    size = space.slot_size
    for first in np.flatnonzero(mask[:size]):
        seconds = np.zeros(size, dtype=bool)
        for second in np.flatnonzero(mask[size : 2 * size]):
            wire = _choice_str_from_slots(int(first), int(second), space, mapping)
            if wire in legal:
                seconds[second] = True
                legal.remove(wire)
        if seconds.any():
            pairs[int(first)] = seconds
    if legal or not pairs:
        raise ValueError(f"Cannot represent forced choices: {legal}")
    return pairs


def _projected_log(battle, side, prior):
    lines = battle.log(f"p{side + 1}")
    if lines[: len(prior)] != prior:
        raise ValueError("Battle log rewrote a prefix")
    for line in lines[len(prior) :]:
        if not line.startswith("|") or line.startswith(("|split|", "|request|")):
            raise ValueError("Expected a seat's projected event log")
        if line.startswith("|move|"):
            fields = line.split("|")
            if (
                len(fields) < 4
                or fields[2].partition(":")[0] not in {"p1a", "p1b", "p2a", "p2b"}
                or not fields[3]
            ):
                raise ValueError("Malformed move event")
    return lines


def _finished_labels(games, seen, cutoffs, row_count):
    result = np.full((row_count, 2, 2), -1, dtype=np.float32)
    for (game, side), points in cutoffs.items():
        battle = games[game]
        lines = _projected_log(battle, side, seen[game, side])
        expected = "|tie" if battle.winner is None else f"|win|p{battle.winner + 1}"
        if expected not in lines[len(seen[game, side]) :]:
            raise ValueError("Terminal event missing from the final battle suffix")
        ends = [end for end, _ in points[1:]] + [len(lines)]
        for (start, row), end in zip(points, ends, strict=True):
            if row is not None:
                for own, foe, faster in labels(lines[start:end], side):
                    result[row, own, foe] = faster
    return result


def _sample(logits, mask, generator):
    if not mask.any(dim=1).all():
        raise ValueError("Empty choice mask")
    lp = logits.cpu().masked_fill(~mask, -torch.inf).log_softmax(1)
    if not torch.isfinite(lp[mask]).all():
        raise ValueError("Invalid legal action probabilities")
    idx = torch.multinomial(lp.exp(), 1, generator=generator)
    return idx[:, 0], lp.gather(1, idx)[:, 0]


@torch.no_grad()
def rollout_order(model, pool, count, seed, device):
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
    base = model.base
    preview_obs = np.stack([b.encode_rich(s) for b in games for s in range(2)])
    preview = base.preview_logits(base.encode_board(torch.from_numpy(preview_obs).to(device)))
    orders = torch.multinomial(preview.cpu().softmax(1), 1, generator=generator).reshape(-1, 2)
    for battle, pair in zip(games, orders, strict=True):
        for side, order in enumerate(pair):
            battle.submit(side, str(space.decode(space.joint_size + int(order))))

    trackers = defaultdict(PublicHistory)
    seen = defaultdict(list)
    cutoffs = defaultdict(list)
    rows = []
    for _ in range(100):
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
                row = len(rows) + len(jobs) if kind == "move" else None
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
        enc = model.encode_board(obs)
        value = base.value_from_context(enc.context)[0].cpu().numpy()
        masks = np.stack([j.mask for j in jobs])
        m0 = torch.from_numpy(masks[:, : space.slot_size])
        a0, lp0 = _sample(base.slot0_logits(enc), m0, generator)
        min_switches = np.array([j.min_switches for j in jobs], dtype=np.uint8)
        m1 = torch.from_numpy(space.pair_mask(masks, min_switches, a0.numpy()))
        for i, job in enumerate(jobs):
            if job.forced_pairs is not None:
                m1[i] = torch.from_numpy(job.forced_pairs[int(a0[i])])
        a1, lp1 = _sample(base.slot1_logits(enc, a0.to(device)), m1, generator)
        actions = torch.stack((a0, a1), 1).numpy()
        action_masks = torch.stack((m0, m1), 1).numpy()
        old_lp = (lp0 + lp1).numpy()
        for job, a, mask, lp, v in zip(jobs, actions, action_masks, old_lp, value, strict=True):
            wire = _choice_str_from_slots(int(a[0]), int(a[1]), space, job.mapping)
            games[job.game].submit(job.side, wire)
            rows.append(
                dict(
                    game=job.game,
                    side=job.side,
                    turn=job.turn,
                    obs=job.obs,
                    masks=mask,
                    actions=a,
                    old_lp=float(lp),
                    value=float(v),
                )
            )
    if not rows or not all(b.over for b in games):
        raise ValueError("Unfinished or empty games")
    for row in rows:
        winner = games[row["game"]].winner
        row["target"] = 0 if winner is None else 1 if winner == row["side"] else -1
    tensors = {k: torch.from_numpy(np.asarray([row[k] for row in rows])) for k in rows[0]}
    tensors["labels"] = torch.from_numpy(_finished_labels(games, seen, cutoffs, len(rows)))
    return tensors
