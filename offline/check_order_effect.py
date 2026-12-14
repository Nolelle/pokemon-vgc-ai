"""Measure dependence on public order at shared development cutoffs, without training."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from offline.evaluate_md_waves import CHAMP, digest
from selfplay.order_rollouts import rollout_order
from selfplay.train_order_policy import batch, build, probe
from selfplay.v5_rollouts import MANIFEST, pools, readiness
from vgc.rl.order_policy import prior_order


@torch.no_grad()
def run(args):
    readiness()
    torch.set_num_threads(1)
    pool = pools()["test"]
    models = {}
    results = {}
    for arm in "ABC":
        path = args.root / arm / str(args.seed) / "latest.pt"
        saved = torch.load(path, map_location="cpu", weights_only=True)
        spec = saved["spec"]
        if (
            spec["arm"] != arm
            or spec["seed"] != args.seed
            or spec["champion"] != digest(CHAMP)
            or spec["manifest"] != digest(MANIFEST)
        ):
            raise ValueError("Checkpoint identity mismatch")
        if any(digest(Path(k)) != v for k, v in spec["source"].items()):
            raise ValueError("Experiment source changed")
        if arm == "A":
            common = {k: v for k, v in spec.items() if k != "arm"}
            games = saved["history"][-1]["games"]
        if {k: v for k, v in spec.items() if k != "arm"} != common or games != saved["history"][-1][
            "games"
        ]:
            raise ValueError("Unmatched checkpoints")
        m, _ = build(arm, args.seed, args.device)
        m.load_state_dict(saved["model"])
        models[arm] = m
        del saved
        results[arm] = dict(
            checkpoint=digest(path), changed=0, absolute_value_delta=0.0, max_score_delta=0.0
        )
    actor, _ = build("A", args.seed, args.device)
    count = total = 0
    for i in range(args.batches):
        rows = rollout_order(actor, pool, 64, args.eval_seed + i, args.device)
        total += len(rows["obs"])
        idx = prior_order(rows["obs"]).ne(0).flatten(1).any(1).nonzero().flatten()
        count += len(idx)
        for part in idx.split(256):
            if not len(part):
                continue
            r = batch(rows, part, args.device)
            masked = dict(r, obs=r["obs"].clone())
            masked["obs"][:, 1208:] = 0
            legal = rows["masks"][part]
            for arm, m in models.items():
                log, v, _, _ = probe(m, r)
                other, w, _, _ = probe(m, masked)

                def pick(x):
                    return x.masked_fill(~legal, -torch.inf).argmax(-1)

                result = results[arm]
                result["changed"] += int((pick(log) != pick(other)).any(1).sum())
                result["absolute_value_delta"] += float((v.sigmoid() - w.sigmoid()).abs().sum())
                result["max_score_delta"] = max(
                    result["max_score_delta"], float((log - other).abs()[legal].max())
                )
    if count == 0 or results["A"]["max_score_delta"] or results["A"]["absolute_value_delta"]:
        raise ValueError("Missing evidence or failed control")
    for result in results.values():
        result["mean_absolute_win_probability_delta"] = result.pop("absolute_value_delta") / count
    summary = dict(
        training_games_per_arm=games,
        training_seed=args.seed,
        development_games=args.batches * 64,
        development_seed=args.eval_seed,
        decisions=total,
        prior_decisions=count,
        results=results,
        evaluator=digest(Path(__file__)),
    )
    report = json.dumps(summary, indent=2)
    (args.root / f"effect_{args.seed}_{games}_{args.eval_seed}.json").write_text(report)
    print(report)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("runs/v5_order"))
    p.add_argument("--seed", type=int, default=12131000)
    p.add_argument("--eval-seed", type=int, default=12139000)
    p.add_argument("--batches", type=int, default=16)
    p.add_argument("--device", choices=("mps", "cpu"), default="mps")
    run(p.parse_args())
