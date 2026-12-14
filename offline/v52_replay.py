"""Recover verified V5.1 decision states for an offline simulator oracle."""

from __future__ import annotations

import hashlib
import json
import operator
from collections import defaultdict

import numpy as np
import pikapro
import torch

from selfplay import v51_data as archived
from selfplay.order_rollouts import _finished_labels, _forced_pairs, _projected_log
from vgc.rl.context_order import ContextOrder
from vgc.rl.rust_search import _choice_str_from_slots, _factored_mask_for_battle

_GAME_COUNT = 64


def _initial_games(model, split, batch, device):
    if split not in archived.SCHEDULE:
        raise ValueError(f"Invalid V5.1 split {split!r}")
    first, batches = archived.SCHEDULE[split]
    if not 0 <= batch < batches:
        raise ValueError(f"Invalid V5.1 batch {batch} for {split}")
    data = archived.pools()
    spec = json.loads((archived.ROOT / "data.json").read_text())
    expected_pools = hashlib.sha256(json.dumps(data).encode()).hexdigest()
    if spec["pools"] != expected_pools or spec["schedule"] != {
        k: list(v) for k, v in archived.SCHEDULE.items()
    }:
        raise ValueError("V5.1 roster pool or seed schedule changed")
    teams, weights = zip(*data["test" if split == "dev" else "train"], strict=True)
    probs = np.array(weights) / sum(weights)
    seed = first + batch
    rng = np.random.default_rng(seed)
    generator = torch.Generator().manual_seed(seed)
    games = []
    for _ in range(_GAME_COUNT):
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

    base = model.base
    space = games[0].space
    preview = np.stack([game.encode_rich(side) for game in games for side in range(2)])
    logits = base.preview_logits(base.encode_board(torch.from_numpy(preview).to(device)))
    picks = torch.multinomial(logits.cpu().softmax(1), 1, generator=generator).reshape(-1, 2)
    for game, pair in zip(games, picks, strict=True):
        for side, option in enumerate(pair):
            game.submit(side, str(space.decode(space.joint_size + int(option))))
    return games


def _replay_choice(game, side, space, kind, rich, actions, expected_masks):
    mask, min_switches, mapping = _factored_mask_for_battle(game, side, space, rich)
    first, second = actions
    if kind == "force_switch":
        pairs = _forced_pairs(game, side, space, mask, mapping)
        mask[: space.slot_size] = False
        mask[list(pairs)] = True
        if first not in pairs:
            raise ValueError("Recorded first action has no legal forced replacement pair")
        slot1 = pairs[first]
    else:
        slot1 = space.pair_mask(
            mask[None], np.array([min_switches], dtype=np.uint8), np.asarray([first])
        )[0]
    slot0 = mask[: space.slot_size]
    if (
        not np.array_equal(expected_masks[0], slot0)
        or not np.array_equal(expected_masks[1], slot1)
        or not slot0[first]
        or not slot1[second]
    ):
        raise ValueError("Replayed masks differ or recorded action is illegal")
    return _choice_str_from_slots(first, second, space, mapping), mapping


def _verify_features(model, rows, observations, device):
    indices = list(observations)
    base = model.base
    for start in range(0, len(indices), 128):
        ids = indices[start : start + 128]
        x = torch.from_numpy(np.stack([observations[i] for i in ids])).to(device)
        enc, data = archived.features(model, x)
        a = rows["actions"][ids]
        logits = torch.stack(
            (base.slot0_logits(enc), base.slot1_logits(enc, a[:, 0].to(device))), 1
        )
        lp = logits.cpu().masked_fill(~rows["masks"][ids], -torch.inf).log_softmax(-1)
        data.update(
            logits=logits,
            value=base.value_from_context(enc.context)[0],
            old_lp=lp.gather(-1, a.unsqueeze(-1)).squeeze(-1).sum(1),
        )
        for key, actual in data.items():
            expected = rows[key][ids]
            if key in {"context", "legacy", "wind", "moves", "matchup"}:
                if not torch.equal(actual.cpu(), expected):
                    raise ValueError(f"Replayed {key} differs at selected rows {ids}")
            else:
                torch.testing.assert_close(actual.cpu(), expected, rtol=1e-4, atol=2e-4, msg=key)


@torch.no_grad()
def replay(model, split, batch, rows, indices, device="cpu"):
    """Replay one saved batch and return pre-submission states for selected rows.

    Values are `(fork, seat, switch_mapping, opponent_wire_or_None)`. The raw
    fork and recorded opposing order are private to the evaluation oracle.
    Only use the seat-projected observation and history to score a decision.
    The archive stores derived features so the observations are checked against
    those features, the actor outputs, and the complete replayed trajectory.
    """
    device = torch.device(device)
    if model.training or model.base.device.type != device.type:
        raise ValueError("Expected the frozen evaluation model on the replay inference device")
    wanted = {operator.index(i) for i in indices}
    count = len(rows["game"])
    if any(not 0 <= i < count for i in wanted):
        raise ValueError("Selected row index out of bounds")
    if not rows["masks"].gather(-1, rows["actions"].unsqueeze(-1)).all():
        raise ValueError("Archive contains an illegal action")
    ids = list(zip(rows["game"].tolist(), rows["side"].tolist(), strict=True))
    actions = rows["actions"].tolist()
    masks = rows["masks"].numpy()
    games = _initial_games(model, split, batch, device)
    space = games[0].space
    seen = defaultdict(list)
    trackers = defaultdict(ContextOrder)
    cutoffs = defaultdict(list)
    forks = {}
    observations = {}
    i = 0
    for _ in range(100):
        if all(game.over for game in games):
            break
        for g, game in enumerate(games):
            if game.over:
                continue
            orders = {}
            snapshots = {}
            for side in range(2):
                kind = game.request_kind(side)
                if kind not in ("move", "force_switch", "wait"):
                    raise ValueError(f"Unexpected replay request {kind!r}")
                key = g, side
                tracker = trackers[key]
                lines = _projected_log(game, side, seen[key])
                tracker.observe(lines[len(seen[key]) :])
                seen[key] = lines
                cutoffs[key].append((len(lines), i if kind == "move" else None))
                if kind == "wait":
                    continue
                if i >= count or ids[i] != key:
                    raise ValueError(f"Replay row {i} does not match game {g}, side {side}")
                rich = game.encode_rich(side)
                try:
                    wire, mapping = _replay_choice(
                        game, side, space, kind, rich, actions[i], masks[i]
                    )
                except ValueError as exc:
                    raise ValueError(f"Replay row {i}, game {g}, side {side}: {exc}") from exc
                orders[side] = wire
                if i in wanted:
                    observations[i] = tracker.encode(rich, side)
                    snapshots[i] = (game.fork(), side, mapping)
                i += 1
            for row, (fork, side, mapping) in snapshots.items():
                forks[row] = (fork, side, mapping, orders.get(1 - side))
            if not orders:
                raise ValueError(f"Replay game {g} is waiting in both seats")
            for side, wire in orders.items():
                game.submit(side, wire)
    if i != count or set(forks) != wanted or not all(game.over for game in games):
        raise ValueError("Replay did not consume all rows and finish every game")

    targets = torch.tensor(
        [0 if games[g].winner is None else 1 if games[g].winner == side else -1 for g, side in ids]
    )
    if not torch.equal(targets, rows["target"]):
        raise ValueError("Replayed winners differ from the archive")
    if not torch.equal(
        torch.from_numpy(_finished_labels(games, seen, cutoffs, count)), rows["labels"]
    ):
        raise ValueError("Replayed terminal and per-turn order labels differ from the archive")
    _verify_features(model, rows, observations, device)
    return forks
