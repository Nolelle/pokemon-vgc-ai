"""Measure a four-action factorial under matched terminal continuations."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import pad

from offline.evaluate_md_waves import digest
from offline.v52_audit import archived, interval
from offline.v52_continue import outcomes
from offline.v52_replay import replay
from selfplay.v51_data import OLD, ROOT as DATA, SCHEDULE, load, pools, readiness, roster
from vgc.rl.public_history import V5_OBS_SIZE
from vgc.rl.rust_policy import RICH_OBS_SIZE
from vgc.rl.rust_search import _choice_str_from_slots, _factored_mask_for_battle

ROOT = Path("runs/v53_joint")
SELECTION_SEED = 12183000
CONTINUATION_SEED = 12184000
MIN_HALF_EFFECT = 0.25


def _rank(logits, legal):
    return [int(i) for i in np.argsort(-logits, kind="stable") if legal[i]]


def _rectangle(model, rows, i, state):
    battle, side, mapping, reply = state
    if battle.request_kind(side) != "move" or reply is None:
        return None
    space = battle.space
    rich = battle.encode_rich(side)
    mask, min_switches, check_mapping = _factored_mask_for_battle(battle, side, space, rich)
    if mapping != check_mapping:
        raise ValueError("Switch row map changed at the replayed decision")
    first_legal = mask[: space.slot_size].copy()
    first_legal[space.pass_index] = False
    first_rank = _rank(rows["logits"][i, 0].numpy(), first_legal)
    if len(first_rank) < 2:
        return None

    pair_masks = space.pair_mask(
        np.repeat(mask[None], len(first_rank), axis=0),
        np.full(len(first_rank), min_switches, dtype=np.uint8),
        np.asarray(first_rank),
    )
    pair_masks[:, space.pass_index] = False
    if pair_masks[0].sum() < 2:
        return None
    x = torch.from_numpy(rich[None])
    enc = model.encode_board(pad(x, (0, V5_OBS_SIZE - RICH_OBS_SIZE)))
    second = model.base.slot1_logits(enc, torch.tensor(first_rank[:1]))[0].numpy()
    second_rank = _rank(second, pair_masks[0])
    first_top, second_top = first_rank[0], second_rank[0]
    for j, first_alt in enumerate(first_rank[1:], start=1):
        if not pair_masks[j, second_top]:
            continue
        second_alt = next((b for b in second_rank[1:] if pair_masks[j, b]), None)
        if second_alt is None:
            continue
        actions = [
            [first_top, second_top],
            [first_alt, second_top],
            [first_top, second_alt],
            [first_alt, second_alt],
        ]
        wires = [_choice_str_from_slots(a, b, space, mapping) for a, b in actions]
        legal = {str(choice) for choice in battle.legal_choices(side)}
        if len(set(wires)) != 4 or not set(wires).issubset(legal):
            raise ValueError(f"Invalid joint rectangle: {wires}")
        return actions, wires
    return None


def _select(model, per_batch):
    rng = np.random.default_rng(SELECTION_SEED)
    cases, details = [], []
    counts = SCHEDULE["dev"][1]
    for k in range(counts):
        rows = archived("dev", k)
        eligible = (rows["masks"].sum(-1) >= 2).all(1)
        candidates = {}
        for g in rng.permutation(rows["game"].unique().numpy()):
            ids = np.flatnonzero((eligible & (rows["game"] == g)).numpy())
            if ids.size:
                candidates[int(g)] = rng.permutation(ids).tolist()
        selected = 0
        groups = list(candidates.items())
        for start in range(0, len(groups), 2 * per_batch):
            group = groups[start : start + 2 * per_batch]
            states = replay(model, "dev", k, rows, [i for _, ids in group for i in ids])
            for game, ids in group:
                for i in ids:
                    state = states[i]
                    options = _rectangle(model, rows, i, state)
                    if options is None:
                        continue
                    battle, side, _, reply = state
                    actions, wires = options
                    matchup = tuple(sorted(roster(t) for t in battle.teams(packed=True)))
                    matchup_id = hashlib.sha256(repr(matchup).encode()).hexdigest()
                    cases.append((battle, side, wires, reply))
                    details.append(
                        dict(
                            batch=k,
                            game=game,
                            row=i,
                            turn=battle.turn,
                            side=side,
                            matchup=matchup_id,
                            indices=actions,
                            orders=wires,
                            opponent=reply,
                            switch_cells=[
                                sum(a >= battle.space.switch_base for a in pair) for pair in actions
                            ],
                        )
                    )
                    selected += 1
                    break
                if selected == per_batch:
                    break
            if selected == per_batch:
                break
        if selected != per_batch:
            raise ValueError(f"Only {selected} eligible games in batch {k}")
        print(f"Development batch {k:02} selected {selected}", flush=True)
    return cases, details


def _summary(scores, matchups):
    base, first, second, both = scores.transpose(2, 0, 1)
    first_given = np.stack((first - base, both - second), axis=-1)
    second_given = np.stack((second - base, both - first), axis=-1)
    interaction = both - first - second + base
    halves = np.split(scores, 2, axis=1)
    means = np.stack([h.mean(1) for h in halves], axis=1)
    half_interactions = means @ np.array([1, -1, -1, 1])

    def reversal(effects):
        overall = np.prod(effects.mean(1), axis=-1) < 0
        h0, h1 = [h.mean(1) for h in np.split(effects, 2, axis=1)]
        stable = (
            (h0 * h1 > 0).all(-1)
            & (np.prod(h0, axis=-1) < 0)
            & (np.abs(h0) >= MIN_HALF_EFFECT).all(-1)
            & (np.abs(h1) >= MIN_HALF_EFFECT).all(-1)
        )
        return overall, stable

    raw_first, stable_first = reversal(first_given)
    raw_second, stable_second = reversal(second_given)
    # Choose the best unchanged or single-slot option on one half and score it
    # on the other. Selecting and scoring on the same draws rewards noise.
    best_nonjoint = means[:, :, :3].argmax(-1)
    held_out = np.take_along_axis(means[:, ::-1, :3], best_nonjoint[..., None], axis=-1).squeeze(-1)
    crossfit = (means[:, ::-1, 3] - held_out).mean(1)
    joint_only = ((means[:, :, 3] - means[:, :, 0]) >= MIN_HALF_EFFECT).all(1) & (
        means[:, :, 1:3] <= means[:, :, :1]
    ).all((1, 2))
    stable_interaction = (half_interactions.prod(1) > 0) & (
        np.abs(half_interactions) >= MIN_HALF_EFFECT
    ).all(1)
    return dict(
        positions=len(scores),
        distinct_matchups=len(set(matchups)),
        repeats=scores.shape[1],
        branches=scores.size,
        mean_score_by_action=scores.mean((0, 1)).tolist(),
        divergent_repeats=int((scores.max(2) != scores.min(2)).sum()),
        divergent_positions=int((scores.max(2) != scores.min(2)).any(1).sum()),
        raw_reversal_positions=int((raw_first | raw_second).sum()),
        split_reversal_positions=int((stable_first | stable_second).sum()),
        split_reversal_first=int(stable_first.sum()),
        split_reversal_second=int(stable_second.sum()),
        split_interaction_positions=int(stable_interaction.sum()),
        split_joint_only_positions=int(joint_only.sum()),
        double_minus_unchanged=interval((both - base).mean(1), matchups),
        double_minus_crossfit_best_nonjoint=interval(crossfit, matchups),
        mean_interaction=interval(interaction.mean(1), matchups),
        # Independent repeat halves give an estimate of squared underlying
        # interaction without the positive bias from squaring a noisy mean.
        mean_squared_interaction=interval(half_interactions.prod(1), matchups),
    )


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--per-batch", type=int, default=6, choices=range(4, 9))
    parser.add_argument("--repeats", type=int, choices=(6, 8), default=8)
    args = parser.parse_args()
    torch.set_num_threads(1)
    readiness()
    pool = pools()
    train, dev = ({roster(team) for team, _ in pool[split]} for split in ("train", "test"))
    if not train or not dev or train & dev:
        raise ValueError("Training and development roster pools overlap or are empty")
    model, model_hash = load(OLD, "C", 8192)
    cases, details = _select(model, args.per_batch)
    games = {(r["batch"], r["game"]) for r in details}
    if len(games) != len(details):
        raise ValueError("Multiple source decisions from the same development game")
    plan = dict(
        model=model_hash,
        device="cpu",
        source={
            p: digest(Path(p))
            for p in (
                "offline/v53_joint.py",
                "offline/v52_continue.py",
                "offline/v52_replay.py",
                "offline/v52_audit.py",
                "selfplay/v51_data.py",
            )
        },
        development=json.loads((DATA / "evaluation.json").read_text())["development"],
        distinct_training_rosters=len(train),
        distinct_development_rosters=len(dev),
        selection_seed=SELECTION_SEED,
        continuation_seed=CONTINUATION_SEED,
        replies="recorded",
        repeats=args.repeats,
        split_minimum_effect=MIN_HALF_EFFECT,
        order=["both_top", "first_alt", "second_alt", "both_alt"],
        positions=details,
    )
    ROOT.mkdir(exist_ok=True)
    plan_path = ROOT / "plan.json"
    raw_plan = json.dumps(plan, indent=2, allow_nan=False)
    if plan_path.exists() and plan_path.read_text() != raw_plan:
        raise ValueError("Joint experiment plan changed")
    plan_path.write_text(raw_plan)

    # Calling the paired runner twice with identical case order, replies and
    # seed reuses all of its paired repeat seeds and later policy draws.
    def run_pair(a, b):
        return outcomes(
            model,
            [(root, side, wire[a], wire[b], reply) for root, side, wire, reply in cases],
            args.repeats,
            CONTINUATION_SEED,
            batch=96,
        )

    baseline = run_pair(0, 1)
    print("Completed second-slot top continuations", flush=True)
    alternative = run_pair(2, 3)
    print("Completed second-slot alternate continuations", flush=True)
    scores = np.concatenate((baseline, alternative), axis=2)
    summary = _summary(scores, [row["matchup"] for row in details])
    report = dict(plan=digest(plan_path), summary=summary, scores=scores.tolist())
    (ROOT / "results.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
