"""Optional one-turn V5 search. Supply only public reconstructions from the mirror."""

import numpy as np
import torch

from vgc.rl.replica_search import SampledWorld, search_sampled_worlds
from vgc.rl.rust_policy import RICH_OBS_SIZE
from vgc.rl.rust_search import (
    _batch_resolve_forced_switches,
    _choice_str_from_slots,
    _factored_mask_for_battle,
)


@torch.no_grad()
def rank(model, obs, mask, minimum, mapping, space):
    """Enumerate complete legal orders for a regular turn from the acting seat."""
    device = model.base.device
    first = np.flatnonzero(mask[: space.slot_size])
    if not len(first):
        raise ValueError("No legal first choice")
    masks = space.pair_mask(
        np.repeat(mask[None], len(first), axis=0),
        np.full(len(first), minimum, dtype=np.uint8),
        first,
    )
    x = torch.as_tensor(obs, device=device, dtype=torch.float32).unsqueeze(0)
    enc = model.encode_board(x.expand(len(first), -1))
    a = torch.as_tensor(first, device=device)
    l0 = model.slot0_logits(enc)[0, a].log_softmax(0)[:, None]
    legal = torch.from_numpy(masks).to(device)
    l1 = model.slot1_logits(enc, a).masked_fill(~legal, -torch.inf).log_softmax(1)
    scores = (l0 + l1).cpu().numpy()
    if not np.isfinite(scores[masks]).all():
        raise ValueError("Invalid probabilities")
    pairs = [
        (_choice_str_from_slots(int(first[i]), int(j), space, mapping), float(scores[i, j]))
        for i, j in zip(*np.nonzero(masks), strict=True)
    ]
    if not pairs:
        raise ValueError("No legal joint choices")
    return sorted(pairs, key=lambda p: -p[1])


def decide(
    model,
    obs,
    mask,
    minimum,
    mapping,
    space,
    *,
    search=False,
    public_worlds=None,
    width=8,
    repeats=4,
    seed=1,
):
    """Return one regular-turn order. Public worlds is a lazy callable of (RustWorldRoot, weight) pairs."""
    ours = rank(model, obs, mask, minimum, mapping, space)
    if not search:
        return ours[0][0]
    if public_worlds is None or repeats < 2 or not 1 <= width <= 8:
        raise ValueError("Search needs public hypotheses, at least two draws, and width 1..8")
    seeds = np.random.default_rng(seed).integers(1, 65536, (repeats, 4)).tolist()
    worlds = []
    for root, weight in public_worlds():
        sim = root.battle
        side = root.opp_side_idx
        if sim.request_kind(side) != "move" or sim.request_kind(root.our_side_idx) != "move":
            raise ValueError("Expected simultaneous move requests")
        if not {a for a, _ in ours[:width]} <= {
            str(x) for x in sim.legal_choices(root.our_side_idx)
        }:
            raise ValueError("Reconstruction disagrees with our legal choices")
        view = root.encode_obs(sim, side)
        if view.shape != (RICH_OBS_SIZE,):
            raise ValueError("Expected a projected rich observation")
        m, n, remap = _factored_mask_for_battle(sim, side, space, view)
        replies = rank(model, view, m, n, remap, space)
        worlds.append(SampledWorld(root, replies, weight))

    def matrix(root, choices, responses):
        clones = []
        for our in choices:
            for foe in responses:
                for draw in seeds:
                    c = root.battle.fork(seed=draw)
                    for s in (0, 1):
                        c.submit(s, our if s == root.our_side_idx else foe)
                    clones.append(c)
        _batch_resolve_forced_switches(
            clones, [root.battle.turn] * len(clones), root, model.base, space
        )
        pending = [root.encode_obs(c, root.our_side_idx) for c in clones if not c.over]
        values = iter(model.base.values_from_obs(np.stack(pending)) if pending else ())
        points = [
            next(values)
            if not c.over
            else 0.0
            if c.winner is None
            else 1.0
            if c.winner == root.our_side_idx
            else -1.0
            for c in clones
        ]
        return np.reshape(points, (len(choices), len(responses), repeats)).mean(2)

    def prior(ranked, choices):
        scores = dict(ranked)
        return np.exp([scores[c] for c in choices])

    result = search_sampled_worlds(
        ours,
        worlds,
        lambda ranked: [a for a, _ in ranked],
        matrix,
        action_key=str,
        max_actions=width,
        iterations=1000,
        opponent_priors=prior,
    )
    return result.actions[int(np.argmax(result.probabilities))]
