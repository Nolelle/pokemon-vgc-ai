"""Seat-swapped V5.1 direct games on weighted development matchups."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

import numpy as np
import pikapro
import torch

from offline.arena_v5_direct import draw
from offline.evaluate_md_waves import CHAMP, digest
from selfplay.order_rollouts import _forced_pairs, _projected_log
from selfplay.v5_rollouts import MANIFEST, pools, readiness, roster
from vgc.rl.context_order import ContextOrder
from vgc.rl.rust_policy import load_rust_policy
from vgc.rl.rust_search import _choice_str_from_slots, _factored_mask_for_battle

_MAX_REQUESTS = 1000


@dataclass(frozen=True)
class _ChoiceRequest:
    game: int
    side: int
    obs: np.ndarray
    mask: np.ndarray
    min_switches: int
    mapping: dict[int, int]
    forced: dict[int, np.ndarray] | None
    uniform: torch.Tensor


def _choose(logits, legal, uniform):
    if logits.shape != legal.shape or not torch.isfinite(logits[legal]).all():
        raise ValueError("Invalid logits for legal actions")
    return draw(logits, legal, uniform)


def _joint_choices(player, group, space):
    obs = torch.from_numpy(np.stack([job.obs for job in group]))
    encoded = player.encode_board(obs)
    masks = np.stack([job.mask for job in group])
    uniforms = torch.stack([job.uniform for job in group])

    def choose_slot(slot, logits, mask):
        legal = torch.from_numpy(mask)
        if hasattr(player, "rerank"):
            logits = player.rerank(encoded, slot, logits, legal)
        return _choose(logits, legal, uniforms[:, slot])

    first = choose_slot(0, player.slot0_logits(encoded), masks[:, : space.slot_size])
    min_switches = np.array([job.min_switches for job in group], dtype=np.uint8)
    second_masks = space.pair_mask(masks, min_switches, first.numpy())
    for i, job in enumerate(group):
        if job.forced is not None:
            second_masks[i] = job.forced[int(first[i])]
    second = choose_slot(1, player.slot1_logits(encoded, first), second_masks)
    return [
        (job.game, job.side, _choice_str_from_slots(a, b, space, job.mapping))
        for job, a, b in zip(group, first.tolist(), second.tolist(), strict=True)
    ]


def _play_batch(players, preview, teams, matchups, seeds, draws, start):
    games = [
        pikapro.Battle(
            "championsvgc",
            [teams[a], teams[b]],
            seed=seeds[i].tolist(),
            players=["p1", "p2"],
            log=True,
        )
        for i, (a, b) in enumerate(matchups)
        for _ in range(2)
    ]
    space = games[0].space
    obs = torch.from_numpy(np.stack([b.encode_rich(s) for b in games[::2] for s in range(2)]))
    logits = preview.preview_logits(preview.encode_board(obs))
    index = _choose(
        logits, torch.ones_like(logits, dtype=torch.bool), draws[:, :, 0, 0].flatten()
    ).reshape(-1, 2)
    previews = [[str(space.decode(space.joint_size + i)) for i in row] for row in index.tolist()]
    for g, battle in enumerate(games):
        for s, wire in enumerate(previews[g // 2]):
            battle.submit(s, wire)

    tracker = defaultdict(ContextOrder)
    seen = defaultdict(list)
    requests = np.zeros((len(games), 2), dtype=int)
    forced_requests = np.zeros_like(requests)
    for _ in range(_MAX_REQUESTS):
        jobs = [[], []]
        for g, battle in enumerate(games):
            if battle.over:
                continue
            for s in range(2):
                kind = battle.request_kind(s)
                if kind == "wait":
                    continue
                if kind not in ("move", "force_switch"):
                    raise ValueError(f"Unexpected request kind {kind!r}")
                key = (g, s)
                old_log = seen[key]
                new_log = _projected_log(battle, s, old_log)
                tracker[key].observe(new_log[len(old_log) :])
                seen[key] = new_log
                requests[key] += 1
                rich = battle.encode_rich(s)
                mask, min_switches, mapping = _factored_mask_for_battle(battle, s, space, rich)
                forced = None
                if kind == "force_switch":
                    forced_requests[key] += 1
                    forced = _forced_pairs(battle, s, space, mask, mapping)
                    mask[: space.slot_size] = False
                    mask[list(forced)] = True
                jobs[(g % 2) ^ s].append(
                    _ChoiceRequest(
                        g,
                        s,
                        tracker[key].encode(rich, s),
                        mask,
                        min_switches,
                        mapping,
                        forced,
                        draws[g // 2, s, requests[key]],
                    )
                )
        if not any(jobs):
            break
        choices = [
            choice
            for player, group in zip(players, jobs, strict=True)
            if group
            for choice in _joint_choices(player, group, space)
        ]
        # Submit in the same seat order in both legs, after collecting every choice.
        for g, s, wire in sorted(choices):
            games[g].submit(s, wire)
    if not all(battle.over for battle in games):
        unfinished = [start + g // 2 for g, battle in enumerate(games) if not battle.over]
        raise ValueError(f"Unfinished paired battles: {unfinished}")

    results = []
    for i, matchup in enumerate(matchups):
        legs = slice(2 * i, 2 * i + 2)
        results.append(
            dict(
                pair=start + i,
                teams=matchup.tolist(),
                simulator_seed=seeds[i].tolist(),
                preview=previews[i],
                winners=[b.winner for b in games[legs]],
                requests=requests[legs].tolist(),
                forced_requests=forced_requests[legs].tolist(),
                public_log_sha256=[
                    sha256("\n".join(b.log("spectator")).encode()).hexdigest() for b in games[legs]
                ],
            )
        )
    return results


def _summary(results, rosters):
    wins = losses = draws = 0
    by_matchup = defaultdict(list)
    for row in results:
        points = 0.0
        for leg, winner in enumerate(row["winners"]):
            if winner is None:
                draws += 1
                points += 0.5
            elif winner == leg:
                wins += 1
                points += 1.0
            elif winner in (0, 1):
                losses += 1
            else:
                raise ValueError(f"Invalid battle winner {winner!r}")
        row["score"] = points / 2
        key = tuple(sorted(rosters[t] for t in row["teams"]))
        by_matchup[key].append(row["score"])

    n, clusters = len(results), len(by_matchup)
    score = (wins + 0.5 * draws) / (2 * n)
    interval = None
    if clusters > 1:
        # Pool pairs for the estimate, allowing repeated roster matchups to
        # share a residual in the standard error.
        squared = sum(sum(x - score for x in group) ** 2 for group in by_matchup.values())
        half_width = 1.96 * np.sqrt(squared * clusters / (clusters - 1)) / n
        interval = [max(0.0, score - float(half_width)), min(1.0, score + float(half_width))]
    return dict(
        score=score,
        approx_ci95=interval,
        wins=wins,
        losses=losses,
        draws=draws,
        pairs=n,
        games=2 * n,
        matchup_blocks=clusters,
        non_split_pairs=sum(row["score"] != 0.5 for row in results),
    )


@torch.no_grad()
def arena(players, *, pairs=256, seed=12156000, batch=32):
    """Return player 0's paired score and per-leg raw results on the development pool."""
    if len(players) != 2 or pairs < 1 or batch < 1:
        raise ValueError("Expected two players and positive pair and batch counts")
    readiness()
    teams, weights = zip(*pools()["test"], strict=True)
    rosters = [roster(team) for team in teams]
    if len(set(rosters)) < 2:
        raise ValueError("Need at least two distinct development rosters")
    weight = np.asarray(weights, dtype=float)
    probabilities = weight / weight.sum()
    rng = np.random.default_rng(seed)
    matchups = []
    for _ in range(pairs):
        a, b = rng.choice(len(teams), 2, replace=False, p=probabilities)
        while rosters[a] == rosters[b]:
            a, b = rng.choice(len(teams), 2, replace=False, p=probabilities)
        matchups.append((a, b))
    matchups = np.asarray(matchups)
    seeds = rng.integers(1, 65536, size=(pairs, 4))
    # The same draw is used by both legs for a seat's nth request and each slot.
    # Preserve the original random draws for preview and the first 100
    # requests of every matchup, independent of extra replacements.
    draws = torch.from_numpy(rng.random((pairs, 2, 101, 2)))
    preview = load_rust_policy(CHAMP).eval()
    results = []
    for start in range(0, pairs, batch):
        part = slice(start, start + batch)
        extra = torch.from_numpy(rng.random((len(matchups[part]), 2, _MAX_REQUESTS - 100, 2)))
        extended = torch.cat((draws[part], extra), dim=2)
        results.extend(
            _play_batch(players, preview, teams, matchups[part], seeds[part], extended, start)
        )
    return dict(
        seed=seed,
        batch=batch,
        **_summary(results, rosters),
        manifest=digest(MANIFEST),
        preview_checkpoint=digest(CHAMP),
        source=digest(Path(__file__)),
        results=results,
    )
