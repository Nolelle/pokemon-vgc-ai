"""Trace public order through the frozen pair projection. No parameter updates."""

import argparse
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from offline.evaluate_md_waves import digest
from offline.order_diagnosis import ROOT, development, load
from selfplay.v5_rollouts import readiness
from vgc.rl.order_policy import prior_order


@torch.no_grad()
def measure(model):
    stages = []

    # Each pair is represented in both directions. Measure the comparison contribution
    # only where the corresponding own and opponent actors are still present.
    def collect(module, args, output):
        features = args[0]
        selected = features[..., -3:-1].ne(0).any(-1)
        pairs = features[selected]
        first = module[0](pairs)
        order = F.linear(pairs[:, -3:-1], module[0].weight[:, -3:-1])
        erased = pairs.clone()
        erased[:, -3:-1] = 0
        baseline = module[0](erased)
        torch.testing.assert_close(first, baseline + order, atol=1e-5, rtol=1e-5)
        residual = output[selected]
        without = module[2](module[1](baseline))
        stages.append(
            torch.stack(
                [
                    v.double().square().sum()
                    for v in (
                        first,
                        order,
                        residual,
                        residual - without,
                        pairs[:, : model.base.width],
                    )
                ]
            )
        )

    h = model.pair_delta.register_forward_hook(collect)
    pairs = 0
    try:
        for rows in development():
            x = rows["obs"]
            pairs += int(prior_order(x).ne(0).any(-1).sum())
            # Token hook runs before the transformer. Inputs are identical in both directions
            # except for swapping the two actors and reversing the comparison sign.
            for chunk in x.split(256):
                model.encode_board(chunk)
    finally:
        h.remove()
    first, order, residual, difference, actor = torch.stack(stages).sum(0)
    return dict(
        comparisons=pairs,
        order_vs_first=float((order / first).sqrt()),
        order_vs_residual=float((difference / residual).sqrt()),
        residual_vs_actor=float((residual / actor).sqrt()),
        order_vs_actor=float((difference / actor).sqrt()),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--arm", choices=["B", "C"], required=True)
    args = p.parse_args()
    readiness()
    torch.set_num_threads(1)
    result = {}
    for games, root in [(512, ROOT / "short"), (8192, ROOT)]:
        model, sha = load(root, args.arm, games)
        result[games] = dict(checkpoint=sha, **measure(model))
    result["source"] = digest(Path(__file__))
    (ROOT / f"path_{args.arm}.json").write_text(json.dumps(result, indent=2, allow_nan=False))
    print(result)


if __name__ == "__main__":
    main()
