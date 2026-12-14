"""Estimate terminal score differences between alternative move choices."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from offline.evaluate_md_waves import digest
from offline.v52_audit import ROOT, OLD, actor, load, readiness, interval
from selfplay.v52_pairs import CONFIG, PUBLIC, identity
from vgc.rl.context_head import MoveHead

SEEDS = (5201, 5202, 5203)
ARMS = ("masked", "context")


def examples(split, smoke=False):
    saved = torch.load(ROOT / f"{split}_pairs.pt", map_location="cpu", weights_only=True)
    spec = saved["spec"]
    n, repeats, seed = CONFIG[split]
    rows = saved["rows"]
    if (
        spec["source"] != identity()
        or spec["split"] != split
        or spec["seed"] != seed
        or (not smoke and n != len(rows))
    ):
        raise ValueError("Wrong or incomplete comparison set")
    ids = {(x["batch"], x["game"]) for x in rows}
    if len(ids) != len(rows):
        raise ValueError("Repeated game")
    if split == "dev":
        prior = json.loads((ROOT / "audit_32_0.json").read_text())["records"]
        if ids & {(x["batch"], x["game"]) for x in prior}:
            raise ValueError("Reused audited battle")
    features = {k: torch.stack([x[k] for x in rows]) for k in PUBLIC}
    options = torch.tensor([x["options"] for x in rows])
    slots = torch.tensor([x["slot"] for x in rows])
    scores = torch.stack([x["scores"] for x in rows])
    if (
        scores.shape != (len(rows), repeats, 2)
        or not torch.isin(scores, torch.tensor([0.0, 0.5, 1.0])).all()
    ):
        raise ValueError("Invalid outcome data")
    return features, options, slots, scores.mean(1)


def difference(head, r, options, slots):
    # Only public information enters the scorer. Options index the output after scoring.
    scores = head(r)[torch.arange(len(slots)), slots].gather(1, options)
    return (scores[:, 0] - scores[:, 1]).tanh()


def fit(model, previous, arm, seed, train):
    torch.manual_seed(seed)
    head = MoveHead(model.base.move_meta, arm, previous.weights)
    opt = torch.optim.AdamW(head.parameters(), lr=0.003)
    gen = torch.Generator().manual_seed(seed)
    features, options, slots, scores = train
    y = scores[:, 0] - scores[:, 1]
    for epoch in range(12):
        for i, idx in enumerate(torch.randperm(len(y), generator=gen).split(128)):
            opt.zero_grad(set_to_none=True)
            pred = difference(
                head, {k: v[idx] for k, v in features.items()}, options[idx], slots[idx]
            )
            if not epoch and not i and pred.detach().any():
                raise ValueError("Nonzero initialization")
            F.mse_loss(pred, y[idx]).backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
    return head.eval()


def save(model, previous, sha, arm, seed, train):
    path = ROOT / f"{arm}_{seed}.pt"
    spec = dict(
        seed=seed,
        arm=arm,
        base=sha,
        train=digest(ROOT / "train_pairs.pt"),
        source=digest(Path(__file__)),
        head=digest(Path("src/vgc/rl/context_head.py")),
    )
    head = fit(model, previous, arm, seed, train)
    if not path.exists():
        torch.save(dict(spec=spec, state=head.state_dict()), path)
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if saved["spec"] != spec:
        raise ValueError("Checkpoint differs")
    copy = MoveHead(model.base.move_meta, arm, previous.weights)
    copy.load_state_dict(saved["state"])
    with torch.no_grad():
        test = {k: v[:32] for k, v in train[0].items()}
        torch.testing.assert_close(head(test), copy(test), rtol=0, atol=0)
    return copy.eval()


def measure(pred, scores):
    delta = scores[:, 0] - scores[:, 1]
    chosen = pred < 0
    gain = torch.where(chosen, -delta, 0.0)
    return dict(
        **interval(gain.double().numpy(), range(len(gain))),
        flips=int(chosen.sum()),
        mse=float((pred - delta).square().mean()),
        baseline=float(scores[:, 0].mean()),
        chosen=float((scores[:, 0] + gain).mean()),
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--fit-only", action="store_true")
    args = p.parse_args()
    readiness()
    torch.set_num_threads(1)
    model, sha = load(OLD, "C", 8192)
    previous = actor(model, 5101)
    train = examples("train", args.smoke)
    if args.smoke:
        print("smoke", len(train[1]), fit(model, previous, "context", SEEDS[0], train).weights)
        return
    heads = {
        (arm, seed): save(model, previous, sha, arm, seed, train) for arm in ARMS for seed in SEEDS
    }
    if args.fit_only:
        return
    # Never use development labels to choose a head, weight or stopping point.
    x, actions, slots, scores = examples("dev")
    report = dict(
        zero=measure(torch.zeros(len(scores)), scores),
        training=digest(ROOT / "train_pairs.pt"),
        dev=digest(ROOT / "dev_pairs.pt"),
        source=digest(Path(__file__)),
    )
    with torch.no_grad():
        for arm in ARMS:
            for seed in SEEDS:
                pred = difference(heads[arm, seed], x, actions, slots)
                report[f"{arm}_{seed}"] = measure(pred, scores)
            # tanh is monotonic. The deployed model averages raw differences before tanh.
            means = torch.stack([heads[arm, s](x) for s in SEEDS]).mean(0)
            values = means[torch.arange(len(slots)), slots].gather(1, actions)
            report[arm] = measure((values[:, 0] - values[:, 1]).tanh(), scores)
    (ROOT / "evaluation.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    print({k: report[k] for k in ("zero", "masked", "context")})


if __name__ == "__main__":
    main()
