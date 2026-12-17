"""Actual-state one-turn search and paired terminal choices for V5 C."""

import argparse
import json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch

from offline.v52_audit import interval
from offline.v52_continue import _choose_wires, _request, outcomes
from offline.v53_audit import Champion, replay
from selfplay.order_rollouts import _projected_log
from selfplay.train_v5_extended import ROOT, SEEDS, digest, save_json, settings, snapshot
from selfplay.v53_rollout import collect
from selfplay.v5_rollouts import readiness, roster
from vgc.rl.context_order import ContextOrder
from vgc.rl.rust_search import _choice_str_from_slots, _factored_mask_for_battle

OUT = Path("runs/v5c_actions")
CHECKPOINT = 1500000
WIDTH = 4


def candidate_wires(model, root, side, obs):
    """Return a sequential greedy baseline and the best other joint log probabilities."""
    space = root.space
    mask, needed, mapping = _factored_mask_for_battle(root, side, space, root.encode_rich(side))
    first = np.flatnonzero(mask[: space.slot_size])
    second_mask = space.pair_mask(
        np.repeat(mask[None], len(first), axis=0),
        np.full(len(first), needed, dtype=np.uint8),
        first,
    )
    first = first[second_mask.any(1)]
    second_mask = second_mask[second_mask.any(1)]
    if not len(first) or second_mask.sum() < WIDTH:
        return None
    enc = model.encode_board(obs.unsqueeze(0))
    first_lp = model.slot0_logits(enc)[0, first].log_softmax(-1)
    expanded = model.encode_board(obs.unsqueeze(0).expand(len(first), -1))
    second_lp = (
        model.slot1_logits(expanded, torch.from_numpy(first))
        .masked_fill(~torch.from_numpy(second_mask), -torch.inf)
        .log_softmax(-1)
    )
    joint = first_lp[:, None] + second_lp
    greedy_first = int(first_lp.argmax())
    greedy = greedy_first, int(second_lp[greedy_first].argmax())
    raw_ranks = joint.flatten().argsort(descending=True, stable=True)
    pairs = [greedy]
    for index in raw_ranks[:WIDTH]:
        pair = divmod(int(index), space.slot_size)
        if pair not in pairs:
            pairs.append(pair)
        if len(pairs) == WIDTH:
            break
    wires = [_choice_str_from_slots(int(first[a]), b, space, mapping) for a, b in pairs]
    if len(set(wires)) != WIDTH or not set(wires) <= {str(w) for w in root.legal_choices(side)}:
        raise ValueError(f"Invalid joint candidates {wires}")
    return wires, [float(joint[pair]) for pair in pairs]


def select_roots(model, champ, pool, seed, count):
    data, preview = collect(champ, pool, max(80, count * 2), seed, "cpu")
    rng = np.random.default_rng(seed + 1)
    eligible = (data["opponent"] >= 0).all(1)
    selected = {}
    for row in rng.permutation(eligible.nonzero().flatten().numpy()):
        selected.setdefault(int(data["game"][row]), int(row))
    saved = replay(pool, seed, data, preview, set(selected.values()))
    cases = []
    for row in selected.values():
        battle, side, _ = saved[row]
        if battle.request_kind(side) != "move" or battle.request_kind(1 - side) != "move":
            raise ValueError("Root must have simultaneous move requests")
        candidates = candidate_wires(model, battle, side, data["obs"][row])
        if candidates is None:
            continue
        wires, log_probs = candidates
        matchup = tuple(sorted(roster(t) for t in battle.teams(packed=True)))
        cases.append((battle, side, wires, log_probs, matchup))
        if len(cases) == count:
            return cases
    raise ValueError(f"Only {len(cases)} eligible source games")


def one_turn(model, actor, cases, repeats, seed):
    rng = np.random.default_rng(seed)
    scores = np.empty((len(cases), repeats, WIDTH), dtype=np.float32)
    requests, seeds = [], []
    for index, (root, side, *_rest) in enumerate(cases):
        for repeat in range(repeats):
            requests.append(_request(index, 1 - side, root, root.space, rng.random(2)))
            seeds.append(rng.integers(1, 65536, 4).tolist())
    replies = []
    for start in range(0, len(requests), 128):
        replies.extend(
            _choose_wires(actor, requests[start : start + 128], cases[0][0].space, "cpu")
        )
    indices, observations = [], []
    for k, (reply, seed_words) in enumerate(zip(replies, seeds, strict=True)):
        index, repeat = divmod(k, repeats)
        root, side, wires, *_ = cases[index]
        prefix = _projected_log(root, side, [])
        for choice, wire in enumerate(wires):
            branch = root.fork(seed=seed_words)
            branch.submit(side, wire)
            branch.submit(1 - side, reply)
            if branch.over:
                winner = branch.winner
                scores[index, repeat, choice] = 0.5 if winner is None else float(winner == side)
            else:
                tracker = ContextOrder()
                tracker.observe(_projected_log(branch, side, prefix))
                observations.append(tracker.encode(branch.encode_rich(side), side))
                indices.append((index, repeat, choice))
    for start in range(0, len(observations), 128):
        obs = torch.from_numpy(np.stack(observations[start : start + 128]))
        value, _ = model.value_from_context(model.encode_board(obs).context)
        for position, estimate in zip(indices[start : start + 128], value.tolist(), strict=True):
            scores[position] = (estimate + 1) / 2
    if not np.isfinite(scores).all() or not ((0 <= scores) & (scores <= 1)).all():
        raise ValueError("Invalid afterstate scores")
    return scores


def compare(rows):
    points = np.array([row["terminal"] for row in rows])
    estimates = np.array([row["value"] for row in rows])
    log_prob = np.array([row["log_prob"] for row in rows])
    group = [tuple(tuple(side) for side in row["matchup"]) for row in rows]
    picked = estimates.argmax(1)
    joint = log_prob.argmax(1)
    pos = np.arange(len(rows))
    observed = points.mean(1)
    # Terminal rollouts for best-candidate selection and scoring use disjoint repeats.
    first, second = [half.mean(1) for half in np.split(points, 2, axis=1)]
    hindsight = 0.5 * (
        second[pos, first.argmax(1)] - second[:, 0] + first[pos, second.argmax(1)] - first[:, 0]
    )
    relative_estimate = estimates[:, 1:] - estimates[:, :1]
    relative_actual = observed[:, 1:] - observed[:, :1]
    non_ties = (relative_estimate != 0) & (relative_actual != 0)
    matches = ((relative_estimate * relative_actual) > 0).sum()
    return {
        "roots": len(rows),
        "terminal_branches": points.size,
        "sequential_greedy_score": float(observed[:, 0].mean()),
        "one_turn_search": interval(observed[pos, picked] - observed[:, 0], group),
        "one_turn_search_changed": int((picked != 0).sum()),
        "joint_logprob": interval(observed[pos, joint] - observed[:, 0], group),
        "joint_logprob_changed": int((joint != 0).sum()),
        "crossfit_terminal_rerank": interval(hindsight, group),
        "expected_search_gain": float((estimates[pos, picked] - estimates[:, 0]).mean()),
        "value_preference_agreements": int(matches),
        "value_preference_comparisons": int(non_ties.sum()),
    }


@torch.no_grad()
def run(job):
    seed, count, lookahead, repeats = job
    torch.set_num_threads(1)
    readiness()
    root = ROOT / str(seed)
    config, data = settings(seed)
    if config != json.loads((root / "plan.json").read_text()):
        raise ValueError("Checkpoint configuration changed")
    dest = OUT / f"{seed}_{count}_{lookahead}_{repeats}.json"
    identity = {
        "training_seed": seed,
        "checkpoint": digest(root / "C" / f"policy_{CHECKPOINT}.pt"),
        "training_plan": digest(root / "plan.json"),
        "sources": {
            name: digest(Path(name))
            for name in (
                __file__,
                "offline/v53_audit.py",
                "offline/v52_continue.py",
            )
        },
        "roots": count,
        "search_repeats": lookahead,
        "terminal_repeats": repeats,
    }
    if dest.exists():
        saved = json.loads(dest.read_text())
        if saved["identity"] != identity:
            raise ValueError("Existing result has a different identity")
        return saved["rows"]
    model = snapshot(root, "C", CHECKPOINT, config, "cpu")
    champ = snapshot(root, "A", 0, config, "cpu")
    actor = Champion(champ).eval()
    cases = select_roots(model, champ, data["test"], seed + 91000, count)
    print(seed, "selected", count, flush=True)
    estimates = one_turn(model, actor, cases, lookahead, seed + 92000).mean(1)
    control_args = [(b, s, w[0], w[0], None) for b, s, w, *_ in cases[:4]]
    control = outcomes(actor, control_args, 2, seed + 93000, batch=32)
    np.testing.assert_array_equal(control[:, :, 0], control[:, :, 1])
    branches = []
    for choice in range(1, WIDTH):
        args = [(b, s, w[0], w[choice], None) for b, s, w, *_ in cases]
        continuations = outcomes(actor, args, repeats, seed + 94000, batch=96)
        if branches:
            np.testing.assert_array_equal(branches[0], continuations[:, :, 0])
        else:
            branches.append(continuations[:, :, 0])
        branches.append(continuations[:, :, 1])
        print(seed, "terminal alternative", choice, flush=True)
    terminal = np.stack(branches, axis=2)
    rows = [
        dict(
            turn=battle.turn,
            side=side,
            actions=wires,
            log_prob=log_prob,
            matchup=matchup,
            value=estimates[i].tolist(),
            terminal=terminal[i].tolist(),
        )
        for i, (battle, side, wires, log_prob, matchup) in enumerate(cases)
    ]
    save_json(dest, {"identity": identity, "rows": rows, "summary": compare(rows)})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--roots", type=int, default=40)
    parser.add_argument("--search-repeats", type=int, default=8)
    parser.add_argument("--terminal-repeats", type=int, default=10)
    args = parser.parse_args()
    if min(args.roots, args.search_repeats, args.terminal_repeats) < 2 or args.terminal_repeats % 2:
        parser.error("Use counts of at least two and an even terminal repeat count")
    OUT.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=2) as pool:
        panels = list(
            pool.map(
                run, [(s, args.roots, args.search_repeats, args.terminal_repeats) for s in SEEDS]
            )
        )
    report = {
        "pooled": compare([row for panel in panels for row in panel]),
        "seeds": {str(s): compare(rows) for s, rows in zip(SEEDS, panels, strict=True)},
    }
    save_json(
        OUT / f"summary_{args.roots}_{args.search_repeats}_{args.terminal_repeats}.json", report
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
