"""Build matched counterfactual targets without exposing hidden battle states to the learner."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from offline.evaluate_md_waves import digest
from offline.v52_audit import OLD, ROOT, actor, archived, load, readiness
from offline.v52_continue import outcomes
from offline.v52_replay import replay
from vgc.rl.rust_search import _choice_str_from_slots

CONFIG = {"train": (1024, 8, 12175000), "dev": (256, 16, 12176000)}
PUBLIC = ("moves", "matchup", "order", "context", "legacy", "wind")


def candidates(r, head, excluded):
    logits = (r["logits"] + head(r)).masked_fill(~r["masks"], -torch.inf)
    top, idx = logits.topk(2)
    gap = top[:, :, 0] - top[:, :, 1]
    valid = (gap <= 0.5) & (idx < 40).all(2) & r["context"][:, :, :, 0, :].ne(0).any(-1).any(-1)
    selected = []
    seen = set(excluded)
    for i, s in valid.nonzero().tolist():
        game = int(r["game"][i])
        if game in seen:
            continue
        seen.add(game)
        selected.append((i, s, *idx[i, s].tolist(), float(gap[i, s])))
    return selected


def make(model, head, split, k, exclude, limit):
    r = archived(split, k)
    selected = candidates(r, head, exclude)
    if not selected:
        return [], []
    states = replay(model, split, k, r, [x[0] for x in selected])
    cases = []
    records = []
    for i, s, a, b, gap in selected:
        battle, side, mapping, _ = states[i]
        if battle.request_kind(side) != "move":
            continue
        legal = {str(c) for c in battle.legal_choices(side)}

        def wire(x):
            pair = r["actions"][i].tolist()
            pair[s] = x
            return _choice_str_from_slots(*pair, battle.space, mapping)

        first, second = wire(a), wire(b)
        if first not in legal or second not in legal:
            # Slot zero was scored before choosing the partner's mega variant.
            continue
        cases.append((battle, side, first, second, None))
        records.append(
            dict(
                batch=k,
                game=int(r["game"][i]),
                row=i,
                slot=s,
                options=[a, b],
                gap=gap,
                **{name: r[name][i].clone() for name in PUBLIC},
            )
        )
        if len(cases) == limit:
            break
    return cases, records


def identity():
    return {
        str(path): digest(path)
        for path in (
            Path(__file__),
            Path("offline/v52_continue.py"),
            Path("offline/v52_replay.py"),
            Path("offline/v52_audit.py"),
            ROOT / "audit_32_0.json",
            Path("runs/v51_mac/data.json"),
            Path("runs/v51_mac/fits/context_5101.pt"),
        )
    }


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=["cpu", "mps"], default="mps")
    args = parser.parse_args()
    readiness()
    torch.set_num_threads(1)
    model, sha = load(OLD, "C", 8192)
    head = actor(model, 5101)
    future = load(OLD, "C", 8192)[0].to(args.device)
    skipped = json.loads((ROOT / "audit_32_0.json").read_text())["records"]
    for split, (target, repeats, seed) in CONFIG.items():
        spec = dict(
            source=identity(),
            base=sha,
            split=split,
            device=args.device,
            target=target,
            repeats=repeats,
            seed=seed,
        )
        start = 0
        records = []
        path = ROOT / f"{split}_pairs.pt"
        if path.exists():
            saved = torch.load(path, map_location="cpu", weights_only=True)
            if saved["spec"] != spec:
                raise ValueError("Pair settings changed")
            start = saved["next_batch"]
            records = saved["rows"]
        pending = []
        cases = []
        for k in range(start, 128 if split == "train" else 16):
            if len(records) == target:
                break
            excluded = {r["game"] for r in skipped if r["batch"] == k} if split == "dev" else set()
            roots, more = make(
                model, head, split, k, excluded, target - len(records) - len(pending)
            )
            pending.extend(more)
            cases.extend(roots)
            if len(cases) < 96 and len(records) + len(pending) < target:
                continue
            score = outcomes(future, cases, repeats, seed + k)
            for row, values in zip(pending, score, strict=True):
                row["scores"] = torch.from_numpy(values.copy())
            records.extend(pending)
            cases.clear()
            pending.clear()
            tmp = path.with_suffix(".tmp")
            torch.save(dict(spec=spec, rows=records, next_batch=k + 1), tmp)
            tmp.replace(path)
            print(split, len(records), k + 1, flush=True)
        if len(records) != target:
            raise ValueError(f"Insufficient {split} cases")


if __name__ == "__main__":
    main()
