"""Fit on train only, then evaluate the locked ensemble on both development schedules."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from offline.v54_data import BASE, ROOT, SPLITS, digest, load, roster
from vgc.rl.v54 import Scorer, features

ARMS = ("joint", "additive", "erased")
SEEDS = (12193001, 12193002, 12193003)
FIT = ROOT / "fit.pt"


def identity():
    files = ["offline/v54_data.py", "offline/v54_experiment.py", "src/vgc/rl/v54.py"]
    return dict(
        files={p: digest(Path(p)) for p in files},
        base=digest(BASE),
        train=[digest(ROOT / f"{i}.pt") for i in SPLITS["train"]],
    )


def batch(split, model, pool):
    xs, ys, masked, records = [], [], [], []
    teams, weights = zip(*pool, strict=True)
    rosters = [roster(t) for t in teams]
    for i in SPLITS[split]:
        d = torch.load(ROOT / f"{i}.pt", weights_only=True)
        cfg = d["config"]
        if (cfg["split"], cfg["seed"], cfg["checkpoint"]) != (split, 12190000 + i, digest(BASE)):
            raise ValueError("Batch identity mismatch")
        if any(digest(Path(p)) != h for p, h in cfg["sources"].items()):
            raise ValueError("Data source changed")
        if len({r["game"] for r in d["rows"]}) != 128 or d["scores"].shape != (
            128,
            8 if split == "train" else 16,
            4,
        ):
            raise ValueError("Incomplete data")
        acts = torch.tensor([r["actions"] for r in d["rows"]])
        with torch.no_grad():
            xs.append(features(model, d["obs"], acts))
            masked.append(features(model, d["obs"], acts, erase_order=True))
        ys.append(d["scores"])
        rng = np.random.default_rng(cfg["seed"])
        keys = []
        for _ in range(160):
            a, b = rng.choice(len(teams), 2, replace=False, p=np.array(weights) / sum(weights))
            rng.integers(1, 65536, 4)
            keys.append(str(sorted([rosters[a], rosters[b]])))
        records.extend(dict(r, batch=i, matchup=keys[r["game"]]) for r in d["rows"])
    x = torch.cat(xs)
    z = torch.cat(masked)
    if not torch.isfinite(x).all() or not torch.isfinite(z).all():
        raise ValueError("Invalid features")
    return dict(joint=x, additive=x, erased=z), torch.cat(ys), records


def center(x):
    return x - x.mean(-1, keepdim=True)


def fit(xs, y):
    target = center(y.mean(1))
    states = {}
    for arm, x in xs.items():
        states[arm] = []
        for seed in SEEDS:
            torch.manual_seed(seed)
            rng = torch.Generator().manual_seed(seed)
            net = Scorer(x.size(-1), joint=arm != "additive")
            opt = torch.optim.AdamW(net.parameters(), lr=0.001, weight_decay=0.01)
            for _ in range(12):
                for idx in torch.randperm(len(x), generator=rng).split(64):
                    opt.zero_grad(set_to_none=True)
                    loss = (center(net(x[idx])) - target[idx]).square().mean()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(net.parameters(), 1, error_if_nonfinite=True)
                    opt.step()
            net.eval()
            with torch.no_grad():
                print(
                    arm,
                    seed,
                    "train centered error",
                    float((center(net(x)) - target).square().mean()),
                    flush=True,
                )
            states[arm].append(net.state_dict())
    return states


@torch.no_grad()
def predict(xs, states):
    predictions = {}
    for arm, x in xs.items():
        ensemble = []
        for state in states[arm]:
            net = Scorer(x.size(-1), joint=arm != "additive")
            net.load_state_dict(state)
            net.eval()
            ensemble.append(center(net(x)))
        predictions[arm] = torch.stack(ensemble).mean(0)
        if not torch.isfinite(predictions[arm]).all():
            raise ValueError("Non-finite predictions")
    return predictions


def interval(delta, keys):
    _, ids = np.unique(keys, return_inverse=True)
    values = np.asarray(delta, dtype=float)
    residual = np.bincount(ids, weights=values - values.mean())
    n = len(residual)
    half = 1.96 * np.linalg.norm(residual) * np.sqrt(n / (n - 1)) / len(values)
    return dict(
        mean=float(values.mean()),
        ci95=[float(values.mean() - half), float(values.mean() + half)],
        matchups=n,
    )


def report(pred, y, rows):
    ids = torch.arange(len(y))
    actual = y.mean(1)
    target = center(actual)
    keys = [r["matchup"] for r in rows]
    baseline = actual[:, 0]
    picks = {arm: p.argmax(1) for arm, p in pred.items()}
    chosen = {a: actual[ids, k] for a, k in picks.items()}
    first, second = y.chunk(2, dim=1)
    f, s = first.mean(1), second.mean(1)
    cross = (s[ids, f.argmax(1)] - s[:, 0] + f[ids, s.argmax(1)] - f[:, 0]) / 2
    report = dict(
        n=len(y),
        baseline=float(baseline.mean()),
        equal_mse=float(target.square().mean()),
        half_agreement=float((center(f) * center(s)).mean()),
        crossfit=interval(cross, keys),
        variable=int((y.amax(-1) != y.amin(-1)).any(1).sum()),
    )
    for arm, p in pred.items():
        delta = chosen[arm] - baseline
        error = (p - target).square().mean(1)
        report[arm] = dict(
            score=float(chosen[arm].mean()),
            gain=interval(delta, keys),
            mse=float(error.mean()),
            mse_vs_equal=interval(error - target.square().mean(1), keys),
            changed=int((picks[arm] != 0).sum()),
            first_changed=int((picks[arm] >= 2).sum()),
            better=int((delta > 0).sum()),
            worse=int((delta < 0).sum()),
        )
    for other in ("additive", "erased"):
        report["joint_vs_" + other] = interval(chosen["joint"] - chosen[other], keys)
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["fit", "evaluate"])
    args = parser.parse_args()
    torch.set_num_threads(1)
    model, _, data = load()
    if args.stage == "fit":
        xs, y, _ = batch("train", model, data["train"])
        states = fit(xs, y)
        torch.save(dict(identity=identity(), states=states, width=xs["joint"].size(-1)), FIT)
        return
    frozen = torch.load(FIT, weights_only=True)
    if frozen["identity"] != identity():
        raise ValueError("Experiment changed since fitting")
    results = dict(fit=digest(FIT), batches={})
    allrows = []
    preds = []
    scores = []
    for split in ("dev1", "dev2"):
        xs, y, rows = batch(split, model, data["test"])
        pred = predict(xs, frozen["states"])
        results["batches"][split] = [digest(ROOT / f"{i}.pt") for i in SPLITS[split]]
        results[split] = report(pred, y, rows)
        for i, r in enumerate(rows):
            r["terminal"] = y[i].mean(0).tolist()
            for a, p in pred.items():
                r[a] = int(p[i].argmax())
                r[a + "_scores"] = p[i].tolist()
        allrows.extend(rows)
        preds.append(pred)
        scores.append(y)
    results["combined"] = report(
        {a: torch.cat([p[a] for p in preds]) for a in ARMS}, torch.cat(scores), allrows
    )
    with (ROOT / "decisions.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(allrows[0]))
        writer.writeheader()
        writer.writerows(allrows)
    (ROOT / "summary.json").write_text(json.dumps(results, indent=2, allow_nan=False))
    print(json.dumps(results["combined"], indent=2))


if __name__ == "__main__":
    main()
