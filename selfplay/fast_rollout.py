"""Play the batches of `v5_league_rollout` and `v53_rollout` with less repeated bookkeeping.

The games, sampled choices and training rows are exactly those of the two collectors above, which
stay as they are for the campaigns that used them. The differences:

- each step reads only the new lines of a battle's log instead of the whole log again;
- both players' positions go through `fast_policy.prepare` together, and the learner's share is
  kept for learning instead of being worked out a second time.
"""

from __future__ import annotations

from collections import defaultdict

import numpy as np
import pikapro
import torch

from offline.md_order_probe import labels
from selfplay.fast_policy import prepare
from selfplay.order_rollouts import _forced_pairs, _Request, _sample
from selfplay.v53_rollout import opponent_targets
from vgc.rl.context_order import CONTEXT_OBS_SIZE, ContextOrder
from vgc.rl.rust_policy import RustFactoredPolicy
from vgc.rl.rust_search import _choice_str_from_slots, _factored_mask_for_battle


class _Seat:
    """One player's view of one game's log."""

    def __init__(self):
        self.lines, self.events, self.tracker, self.cutoffs = [], 0, ContextOrder(), []

    def read(self, battle, side):
        new = battle.log(f"p{side + 1}", start=self.events)
        self.events = battle.event_count
        self.lines += new
        return new


def _encode(policy, x, obs):
    # Only the control arm that ignores history has no `encode`.
    return policy.encode(x) if hasattr(policy, "encode") else policy.encode_board(obs)


def _take(x, rows):
    return {k: v[rows] for k, v in x.items()}


def _preview(policy, x, obs, generator):
    logits = policy.preview_logits(_encode(policy, x, obs))
    return _sample(logits, torch.ones_like(logits, dtype=torch.bool), generator)


def _actions(policy, jobs, x, obs, space, generator):
    enc = _encode(policy, x, obs)
    masks = np.stack([job.mask for job in jobs])
    m0 = torch.from_numpy(masks[:, : space.slot_size])
    a0, lp0 = _sample(policy.slot0_logits(enc), m0, generator)
    min_switches = np.array([job.min_switches for job in jobs], dtype=np.uint8)
    m1 = torch.from_numpy(space.pair_mask(masks, min_switches, a0.numpy()))
    for i, job in enumerate(jobs):
        if job.forced_pairs is not None:
            m1[i] = torch.from_numpy(job.forced_pairs[int(a0[i])])
    a1, lp1 = _sample(policy.slot1_logits(enc, a0), m1, generator)
    return enc, torch.stack((a0, a1), 1), torch.stack((m0, m1), 1), lp0 + lp1


def _labels(games, seats, count):
    result = np.full((count, 2, 2), -1, dtype=np.float32)
    for (game, side), seat in seats.items():
        battle = games[game]
        last = seat.read(battle, side)
        if ("|tie" if battle.winner is None else f"|win|p{battle.winner + 1}") not in last:
            raise ValueError("Terminal event missing from the final battle suffix")
        ends = [end for end, _ in seat.cutoffs[1:]] + [len(seat.lines)]
        for (start, row), end in zip(seat.cutoffs, ends, strict=True):
            if row is not None:
                for own, foe, faster in labels(seat.lines[start:end], side):
                    result[row, own, foe] = faster
    return result


@torch.no_grad()
def collect(model, pool, count, seed, *, base, opponent=None, battle=pikapro.Battle):
    """Return move rows and preview rows as CPU tensors, including the output of `prepare`.

    Without an `opponent` the learner plays both seats; otherwise it sits in seat (game % 2).
    `base` is a CPU board network whose fixed tables `prepare` reads, and `battle` builds a game.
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
        seeds = rng.integers(1, 65536, 4).tolist()
        pair = [teams[a], teams[b]]
        games.append(battle("championsvgc", pair, seed=seeds, players=["p1", "p2"], log=True))
    space = games[0].space

    seat_of = [(g, s) for g in range(count) for s in range(2)]
    learns = np.array([opponent is None or s == g % 2 for g, s in seat_of])
    obs = torch.from_numpy(np.stack([games[g].encode_rich(s) for g, s in seat_of]))
    x = prepare(base, obs)
    orders = torch.empty(2 * count, dtype=torch.long)
    mine = torch.from_numpy(learns)
    kept = _take(x, mine)
    orders[mine], preview_lp = _preview(model, kept, obs[mine], generator)
    if opponent is not None:
        orders[~mine], _ = _preview(opponent, _take(x, ~mine), obs[~mine], generator)
    preview = dict(kept, obs=obs[mine], actions=orders[mine], old_lp=preview_lp)
    preview["game"], preview["side"] = torch.tensor(seat_of)[mine].unbind(1)
    for (game, side), order in zip(seat_of, orders.tolist(), strict=True):
        games[game].submit(side, str(space.decode(space.joint_size + order)))

    seats = {key: _Seat() for key, learner in zip(seat_of, learns, strict=True) if learner}
    if opponent is not None and not isinstance(opponent, RustFactoredPolicy):
        watched = defaultdict(_Seat)
    else:
        watched = None
    chunks, n = [], 0
    # The usual safety ceiling, including replacements.
    for _ in range(1000):
        jobs, own, foes = [], [], []
        for game, b in enumerate(games):
            if b.over:
                continue
            for side in range(2):
                kind = b.request_kind(side)
                if kind not in {"move", "force_switch", "wait"}:
                    raise ValueError(f"Unexpected post-preview request {kind!r}")
                key = (game, side)
                seat = seats.get(key)
                learner = seat is not None
                if not learner and watched is not None:
                    seat = watched[key]
                if seat is not None:
                    seat.tracker.observe(seat.read(b, side))
                if learner:
                    row = n + len(own) if kind == "move" else None
                    seat.cutoffs.append((len(seat.lines), row))
                if kind == "wait":
                    continue
                rich = b.encode_rich(side)
                mask, min_switches, mapping = _factored_mask_for_battle(b, side, space, rich)
                pairs = None
                if kind == "force_switch":
                    pairs = _forced_pairs(b, side, space, mask, mapping)
                    mask[: space.slot_size] = False
                    mask[list(pairs)] = True
                view = rich if seat is None else seat.tracker.encode(rich, side)
                (own if learner else foes).append(len(jobs))
                jobs.append(_Request(game, side, b.turn, view, mask, min_switches, mapping, pairs))
        if not jobs:
            break
        # A board-only opponent leaves the history columns of its rows at zero and never reads them.
        views = np.zeros((len(jobs), CONTEXT_OBS_SIZE), dtype=np.float32)
        for row, job in zip(views, jobs, strict=True):
            row[: len(job.obs)] = job.obs
        obs = torch.from_numpy(views)
        x = prepare(base, obs)
        actions = np.empty((len(jobs), 2), dtype=np.int64)
        if own:
            whole = len(own) == len(jobs)
            kept, seen = (x, obs) if whole else (_take(x, own), obs[own])
            enc, chosen, masks, lp = _actions(
                model, [jobs[i] for i in own], kept, seen, space, generator
            )
            actions[own] = chosen.numpy()
        if foes:
            seen = obs[foes] if watched is not None else obs[foes, : len(jobs[foes[0]].obs)]
            _, chosen_foes, _, _ = _actions(
                opponent, [jobs[i] for i in foes], _take(x, foes), seen, space, generator
            )
            actions[foes] = chosen_foes.numpy()
        if own:
            chunks.append(
                dict(
                    kept,
                    game=torch.tensor([jobs[i].game for i in own]),
                    side=torch.tensor([jobs[i].side for i in own]),
                    obs=obs if whole else obs[own],
                    actions=chosen,
                    masks=masks,
                    value=model.value_from_context(enc.context)[0],
                    old_lp=lp,
                    opponent=torch.from_numpy(opponent_targets(jobs, actions, space)[own]),
                )
            )
            n += len(own)
        for job, action in zip(jobs, actions.tolist(), strict=True):
            games[job.game].submit(job.side, _choice_str_from_slots(*action, space, job.mapping))

    if not chunks or not all(b.over for b in games):
        raise ValueError("Unfinished games")
    rows = {k: torch.cat([c[k] for c in chunks]) for k in chunks[0]}
    outcomes = torch.tensor(
        [0.0 if b.winner is None else 1.0 if b.winner == 0 else -1.0 for b in games]
    )
    for group in (rows, preview):
        group["target"] = outcomes[group["game"]] * (1 - 2 * group["side"])
    rows["labels"] = torch.from_numpy(_labels(games, seats, n))
    if not rows["masks"].gather(-1, rows["actions"].unsqueeze(-1)).all():
        raise ValueError("Invalid sampled choice")
    return rows, preview
