"""Paired policy-only head-to-head on disjoint development-team matchups."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pikapro
import torch

from offline.arena_md_search import load_expanded
from offline.evaluate_md_waves import CHAMP, digest
from vgc.rl import public_history
from vgc.rl.history_adapter import BASE_SIZE, HistoryAdapter
from vgc.rl.rust_policy import load_rust_policy
from vgc.rl.rust_search import _choice_str_from_slots, _factored_mask_for_battle


def draw(logits, masks, uniform):
    if not masks.any(1).all():
        raise ValueError("Missing legal action")
    cdf = logits.double().masked_fill(~masks, -torch.inf).softmax(1).cumsum(1)
    actions = (cdf <= uniform[:, None]).sum(1)
    if not masks.gather(1, actions[:, None]).all():
        raise ValueError("Illegal sample")
    return actions


@torch.no_grad()
def paired_games(base, models, teams, pairs, seed, *, previews=None):
    rng = np.random.default_rng(seed)
    seeds = rng.integers(1, 65536, size=(len(pairs), 4))
    # Same random numbers for both legs, indexed by seat and request (including preview).
    u = torch.from_numpy(rng.random((len(pairs), 2, 101, 2)))
    games = [
        pikapro.Battle(
            "championsvgc",
            [teams[a], teams[b]],
            seed=seeds[i].tolist(),
            players=["p1", "p2"],
            log=True,
        )
        for i, (a, b) in enumerate(pairs)
        for _ in range(2)
    ]
    space = games[0].space
    prev = torch.from_numpy(np.stack([b.encode_rich(s) for b in games[::2] for s in range(2)]))
    logits = base.preview_logits(base.encode_board(prev))
    orders = draw(
        logits, torch.ones_like(logits, dtype=torch.bool), u[:, :, 0, 0].flatten()
    ).reshape(-1, 2)
    for g, b in enumerate(games):
        for s in range(2):
            wire = (
                str(space.decode(space.joint_size + int(orders[g // 2, s])))
                if previews is None
                else previews[g][s]
            )
            b.submit(s, wire)
    stream = defaultdict(public_history.PublicHistory)
    offsets = defaultdict(int)
    requests = defaultdict(int)
    for _ in range(100):
        jobs = [[], []]
        for g, b in enumerate(games):
            if b.over:
                continue
            for s in range(2):
                if b.request_kind(s) == "wait":
                    continue
                log = b.log(f"p{s + 1}")
                tracker = stream[g, s]
                tracker.observe(log[offsets[g, s] :])
                offsets[g, s] = len(log)
                requests[g, s] += 1
                obs = b.encode_rich(s)
                mask, ms, mapping = _factored_mask_for_battle(b, s, space, obs)
                jobs[(g % 2) ^ s].append(
                    (g, s, tracker.encode(obs, s), mask, ms, mapping, u[g // 2, s, requests[g, s]])
                )
        if not any(jobs):
            break
        for model, group in zip(models, jobs, strict=True):
            if not group:
                continue
            x = torch.from_numpy(np.stack([j[2] for j in group]))
            masks = np.stack([j[3] for j in group])
            uniforms = torch.stack([j[-1] for j in group])
            enc = base.encode_board(x[:, :BASE_SIZE])
            if model is not None:
                enc = model(base, enc, x)
            a0 = draw(
                base.slot0_logits(enc),
                torch.from_numpy(masks[:, : space.slot_size]),
                uniforms[:, 0],
            )
            m1 = space.pair_mask(masks, np.array([j[4] for j in group], dtype=np.uint8), a0.numpy())
            a1 = draw(base.slot1_logits(enc, a0), torch.from_numpy(m1), uniforms[:, 1])
            for i, (g, s, _, _, _, mapping, _) in enumerate(group):
                games[g].submit(s, _choice_str_from_slots(int(a0[i]), int(a1[i]), space, mapping))
    if not all(g.over for g in games):
        raise ValueError("Unfinished games")
    return [
        dict(
            teams=pair, seed=seeds[i].tolist(), winners=[g.winner for g in games[2 * i : 2 * i + 2]]
        )
        for i, pair in enumerate(pairs)
    ]


def summarize(rows):
    by_pair = defaultdict(list)
    for row in rows:
        a, b = row["winners"]
        if a not in (None, 0, 1) or b not in (None, 0, 1):
            raise ValueError("Invalid winner")
        points = (0.5 if a is None else float(a == 0)) + (0.5 if b is None else float(b == 1))
        by_pair[tuple(row["teams"])].append(points / 2)
    scores = np.array([np.mean(v) for v in by_pair.values()])
    # 24 independent matchup blocks. t(23) 97.5th percentile.
    half = 2.069 * scores.std(ddof=1) / np.sqrt(len(scores))
    return dict(
        games=len(rows) * 2,
        blocks=len(scores),
        score=scores.mean(),
        approx_ci95=[scores.mean() - half, scores.mean() + half],
        non_split_pairs=sum(x != 0.5 for v in by_pair.values() for x in v),
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--a", type=Path, required=True)
    p.add_argument("--b", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seed", type=int, default=121209)
    p.add_argument("--repeats", type=int, default=64)
    args = p.parse_args()
    torch.set_num_threads(1)
    _, teams, _, manifest = load_expanded()
    order = np.random.default_rng(args.seed).permutation(len(teams)).tolist()
    pairs = list(zip(order[::2], order[1::2], strict=True))
    schema = digest(Path(public_history.__file__))
    base = load_rust_policy(CHAMP)
    models = [
        HistoryAdapter.load(path, digest(CHAMP), schema) if path else None
        for path in (args.a, args.b)
    ]
    args.out.mkdir(parents=True, exist_ok=False)
    meta = dict(
        base=digest(CHAMP),
        schema=schema,
        manifest=manifest,
        source=digest(Path(__file__)),
        a=digest(args.a),
        b=digest(args.b) if args.b else None,
        seed=args.seed,
        repeats=args.repeats,
    )
    (args.out / "settings.json").write_text(json.dumps(meta, indent=2))
    rows = []
    with (args.out / "pairs.jsonl").open("x") as f:
        for rep in range(args.repeats):
            records = paired_games(base, models, teams, pairs, args.seed + rep + 1)
            for row in records:
                print(json.dumps(row), file=f)
            f.flush()
            rows.extend(records)
    report = summarize(rows)
    (args.out / "summary.json").write_text(json.dumps(report, indent=2))
    print(report)


if __name__ == "__main__":
    main()
