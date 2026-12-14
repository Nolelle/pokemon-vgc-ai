"""Paired terminal continuations of the exact V5.1 history ablations."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
import torch

from offline.evaluate_md_waves import digest
from selfplay.v51_data import ROOT as DATA, OLD, load, readiness
from selfplay.train_v51 import SEEDS
from vgc.rl.context_head import MoveHead
from vgc.rl.rust_search import _choice_str_from_slots

ROOT = Path("runs/v52_mac")


def actor(model, seed):
    path = DATA / "fits" / f"context_{seed}.pt"
    meta = json.loads((DATA / "evaluation.json").read_text())
    if digest(path) != meta["checkpoints"][f"context{seed}"]:
        raise ValueError("Checkpoint identity changed")
    state = torch.load(path, map_location="cpu", weights_only=True)
    head = MoveHead(model.base.move_meta, "context", torch.zeros(2))
    head.load_state_dict(state["head"])
    return head.eval()


def archived(split, k):
    path = DATA / f"{split}_{k:03}.pt"
    if split == "dev":
        manifest = json.loads((DATA / "evaluation.json").read_text())["development"]
    elif split == "train":
        manifest = torch.load(DATA / "fits/context_5101.pt", map_location="cpu", weights_only=True)[
            "info"
        ]["training"]
    else:
        raise ValueError(split)
    if digest(path) != manifest[path.name]:
        raise ValueError(path)
    return torch.load(path, map_location="cpu", weights_only=True)


def changed(rows, head):
    empty = dict(
        rows, legacy=torch.zeros_like(rows["legacy"]), context=torch.zeros_like(rows["context"])
    )

    def top(x):
        return (rows["logits"] + head(x)).masked_fill(~rows["masks"], -torch.inf).argmax(-1)

    a, b = top(rows), top(empty)
    return [
        (idx, slot, int(a[idx, slot]), int(b[idx, slot]))
        for idx, slot in (a != b).nonzero().tolist()
    ]


def interval(diffs, groups):
    diff = np.asarray(diffs)
    blocks = defaultdict(float)
    for g, x in zip(groups, diff, strict=True):
        blocks[g] += float(x - diff.mean())
    n = len(blocks)
    err = (sum(x * x for x in blocks.values()) * n / (n - 1)) ** 0.5 / len(diff) if n > 1 else None
    return dict(
        n=len(diff),
        games=n,
        gain=float(diff.mean()),
        ci95=None
        if err is None
        else [float(diff.mean() - 1.96 * err), float(diff.mean() + 1.96 * err)],
        better=int((diff > 0).sum()),
        same=int((diff == 0).sum()),
        worse=int((diff < 0).sum()),
    )


def summarize(records):
    results = {}
    for seed in [*SEEDS, None]:
        points = [r for r in records if seed is None or seed in r["fits"]]
        if not points:
            continue
        groups = defaultdict(list)
        for r in points:
            groups[r["batch"], r["game"], r["row"]].append(np.asarray(r["scores"]))
        scores = np.array([np.mean(v, axis=0) for v in groups.values()])
        diffs = (scores[:, :, 0] - scores[:, :, 1]).mean(1)
        results[str(seed or "unique")] = dict(
            **interval(diffs, [(k, g) for k, g, i in groups]),
            with_history=float(scores[:, :, 0].mean()),
            erased=float(scores[:, :, 1].mean()),
        )
    return results


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="cpu", choices=["cpu", "mps"])
    p.add_argument("--repeats", default=32, type=int)
    p.add_argument("--resample", action="store_true")
    p.add_argument("--list", action="store_true")
    args = p.parse_args()
    readiness()
    torch.set_num_threads(1)
    model, sha = load(OLD, "C", 8192)
    heads = {seed: actor(model, seed) for seed in SEEDS}
    counts = defaultdict(int)
    todo = []
    details = []
    for k in range(16):
        rows = archived("dev", k)
        by_key = defaultdict(list)
        for seed, head in heads.items():
            flips = changed(rows, head)
            counts[seed] += len({r[0] for r in flips})
            for key in flips:
                by_key[key].append(seed)
        if args.list:
            print(k, len(by_key), sum(q[1] == 0 for q in by_key))
            continue
        from offline.v52_replay import replay

        states = replay(model, "dev", k, rows, sorted({q[0] for q in by_key}))
        for (i, slot, full, erased), fits in by_key.items():
            battle, side, mapping, opp = states[i]

            def wire(x):
                act = rows["actions"][i].tolist()
                act[slot] = x
                return _choice_str_from_slots(*act, battle.space, mapping)

            first, second = wire(full), wire(erased)
            legal = {str(c) for c in battle.legal_choices(side)}
            if first not in legal or second not in legal:
                raise ValueError((k, i, slot, first, second, legal))
            todo.append((battle, side, first, second, None if args.resample else opp))
            details.append(
                dict(
                    batch=k,
                    row=i,
                    game=int(rows["game"][i]),
                    side=side,
                    turn=battle.turn,
                    slot=slot,
                    fits=fits,
                    history=first,
                    erased=second,
                    opponent=opp,
                    wind=float(rows["wind"][i]),
                    moves=rows["moves"][i].tolist(),
                )
            )
    print(dict(counts), len(todo), flush=True)
    if dict(counts) != {5101: 35, 5102: 29, 5103: 37}:
        raise ValueError("Ablations did not reproduce")
    if args.list:
        return
    from offline.v52_continue import outcomes

    positions = {}
    unique = []
    for record, case in zip(details, todo, strict=True):
        key = record["batch"], record["row"]
        if key not in positions:
            positions[key] = len(unique)
            unique.append(case)
        elif case[2:4] != unique[positions[key]][2:4][::-1]:
            raise ValueError("More than two alternatives")
    scores = outcomes(
        model.to(args.device), unique, args.repeats, 12172000 if args.resample else 12171000
    )
    for record in details:
        j = positions[record["batch"], record["row"]]
        pair = scores[j] if record["history"] == unique[j][2] else scores[j, :, ::-1]
        record["scores"] = pair.tolist()
        record["gain"] = float((pair[:, 0] - pair[:, 1]).mean())
    summary = summarize(details)
    report = dict(
        summary=summary,
        base=sha,
        device=args.device,
        repeats=args.repeats,
        resampled=args.resample,
        source={
            n: digest(Path("offline") / f"v52_{n}.py") for n in ("audit", "continue", "replay")
        },
        records=details,
    )
    ROOT.mkdir(exist_ok=True)
    (ROOT / f"audit_{args.repeats}_{int(args.resample)}.json").write_text(
        json.dumps(report, indent=2, allow_nan=False)
    )
    print(summary)


if __name__ == "__main__":
    main()
