"""Batched complete games with forced picks: fast (no search) and full-search versions."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from unittest.mock import patch

import numpy as np
import pikapro
import torch

from offline import v5_coverage_pool as pool
from offline import v5_coverage_pool_games as full
from offline.arena_v5_direct import draw
from offline.v5_opening_study import request
from vgc.rl.context_order import ContextOrder
from vgc.rl.rust_search import _choice_str_from_slots


@dataclass(frozen=True)
class Spec:
    ours: str  # our packed team
    theirs: str
    pick: str  # our digits, such as "2634"
    foe: tuple[str, ...]  # opponent's four base species, ordered lead first
    seat: int  # our seat
    seed: tuple[int, ...]
    draw_seed: int
    first_moves: tuple[str, ...] | None = None  # optional forced opening move, our side


def foe_digits(packed, species):
    members = [pool.base_roster((pool.member_species(m),))[0] for m in packed.split("]")]
    return "".join(str(members.index(s) + 1) for s in species)


def wires(spec):
    ours, foe = f"team {spec.pick}", f"team {foe_digits(spec.theirs, spec.foe)}"
    return (ours, foe) if spec.seat == 0 else (foe, ours)


def teams(spec):
    return [spec.ours, spec.theirs] if spec.seat == 0 else [spec.theirs, spec.ours]


def start(spec):
    battle = pikapro.Battle(
        "championsvgc", teams(spec), seed=list(spec.seed), players=["p1", "p2"], log=True
    )
    for side, wire in enumerate(wires(spec)):
        if wire not in {str(c) for c in battle.legal_choices(side)}:
            raise ValueError(f"Illegal pick {wire}")
        battle.submit(side, wire)
    return battle


def joint_choices(model, jobs, space, greedy):
    """Autoregressive choice per row: best action where greedy, otherwise a paired draw."""
    encoded = model.encode_board(torch.from_numpy(np.stack([j.obs for j in jobs])))
    masks = np.stack([j.mask for j in jobs])
    uniforms = torch.stack([j.uniform for j in jobs])
    best = torch.tensor(greedy)

    def pick(slot, logits, legal):
        legal = torch.from_numpy(legal)
        if not legal.any(1).all():
            raise ValueError("Empty legal mask")
        top = logits.masked_fill(~legal, -torch.inf).argmax(1)
        return torch.where(best, top, draw(logits, legal, uniforms[:, slot]))

    first = pick(0, model.slot0_logits(encoded), masks[:, : space.slot_size])
    minimum = np.array([j.min_switches for j in jobs], dtype=np.uint8)
    second = space.pair_mask(masks, minimum, first.numpy())
    for i, job in enumerate(jobs):
        if job.forced is not None:
            second[i] = job.forced[int(first[i])]
    second = pick(1, model.slot1_logits(encoded, first), second)
    return [
        (j.game, j.side, _choice_str_from_slots(a, b, space, j.mapping))
        for j, a, b in zip(jobs, first.tolist(), second.tolist(), strict=True)
    ]


def first_turn_faints(lines):
    """Species names knocked out before turn two, as (seat, nickname)."""
    out = []
    for line in lines:
        if line == "|turn|2":
            break
        if line.startswith("|faint|"):
            who = line.split("|")[2]
            out.append((int(who[1]) - 1, who.split(": ", 1)[1]))
    return out


@torch.no_grad()
def play_fast(model, specs):
    """Our seat plays its best policy action, the opponent samples the same frozen policy."""
    battles = [start(s) for s in specs]
    draws = [np.random.default_rng(s.draw_seed).random((2, 400, 2)) for s in specs]
    history, prior = defaultdict(ContextOrder), defaultdict(list)
    counts = np.zeros((len(specs), 2), dtype=int)
    for _ in range(1000):
        jobs, greedy = [], []
        for g, battle in enumerate(battles):
            if battle.over:
                continue
            for side in range(2):
                if battle.request_kind(side) == "wait":
                    continue
                key = g, side
                job, prior[key] = request(
                    g, side, battle, history[key], prior[key], draws[g][side, counts[key]]
                )
                counts[key] += 1
                jobs.append(job)
                greedy.append(side == specs[g].seat)
        if not jobs:
            break
        chosen = joint_choices(model, jobs, battles[0].space, greedy)
        for g, side, wire in chosen:
            if (
                specs[g].first_moves
                and side == specs[g].seat
                and counts[g, side] == 1
                and battles[g].turn == 1
            ):
                wire = specs[g].first_moves[0]
            battles[g].submit(side, wire)
    if not all(b.over for b in battles):
        raise ValueError("Unfinished game")
    result = []
    for spec, battle in zip(specs, battles, strict=True):
        points = 0.5 if battle.winner is None else float(battle.winner == spec.seat)
        faints = first_turn_faints(battle.log("spectator"))
        result.append(
            dict(points=points, own_t1=[n for s, n in faints if s == spec.seat], turns=battle.turn)
        )
    return result


def full_spec(spec, pair):
    return dict(
        pair=pair,
        ladder_seat=spec.seat,
        style="sampled_v5",
        simulator_seed=list(spec.seed),
        seat_seeds=np.random.default_rng(spec.draw_seed).integers(0, 2**31, 2).tolist(),
    )


def play_full(worker, model, spec, tag):
    """The ranked search on our side, with both picks fixed. Returns the replayable record."""
    fixed = wires(spec)
    row = full_spec(spec, tag)

    def preview(game, side, _model):
        return fixed[side]

    digest, logs = full.base.log_digest, []

    def keep(lines):
        logs.append(list(lines))
        return digest(lines)

    with (
        patch.object(full.base, "preview_choice", preview),
        patch.object(full.base, "log_digest", keep),
    ):
        leg = full.play(worker, f"diag-{tag}", model, teams(spec), row, "original", 8)
        if leg["preview"] != list(fixed):
            raise ValueError("The forced pick was not played")
        faints = first_turn_faints(logs[-1])  # play() digests the finished spectator log last
        full.verify_leg(worker, f"diag-check-{tag}", model, teams(spec), row, leg, 8)
    points = 0.5 if leg["winner"] is None else float(leg["winner"] == spec.seat)
    return dict(
        points=points,
        turns=leg["turn"],
        own_t1=[n for s, n in faints if s == spec.seat],
        fallbacks=sum(r["guard_reason"] != "none" for g in leg["steps"] for r in g),
        log_sha256=leg["public_log_sha256"],
    )
