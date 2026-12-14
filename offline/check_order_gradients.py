"""Compare the local training signals for the explicit order channels and board."""

import json
from pathlib import Path

import torch
from torch.nn import functional as F

from offline.evaluate_md_waves import digest
from selfplay.order_rollouts import rollout_order
from selfplay.train_order_policy import batch, build, outputs, paired_loss
from selfplay.v5_rollouts import pools, readiness
from vgc.rl.order_policy import prior_order


def main():
    readiness()
    torch.set_num_threads(2)
    root = Path("runs/v5_order")
    pool = pools()["train"]
    result = {}
    for arm in "BC":
        path = root / arm / "12131000/latest.pt"
        saved = torch.load(path, map_location="cpu", weights_only=True)
        model, _ = build(arm, 12131000, "cpu")
        model.load_state_dict(saved["model"])
        rows = rollout_order(model, pool, 64, 12138000, "cpu")
        eligible = prior_order(rows["obs"]).ne(0).any(-1) & rows["labels"].ge(0)
        r = batch(rows, eligible.flatten(1).any(1), "cpu")
        enc = model.encode_board(r["obs"])
        rl = paired_loss(*outputs(model.base, enc, r), r)
        y = r["labels"]
        valid = y.ge(0)
        aux = 0.1 * F.binary_cross_entropy_with_logits(model.order_logits(enc)[valid], y[valid])
        weight = model.pair_delta[0].weight

        def signal(loss):
            grad = torch.autograd.grad(loss, weight, retain_graph=True)[0]
            return grad[:, -3:-1].flatten()

        g = signal(rl)
        record = dict(checkpoint=digest(path), decisions=len(y), policy_value_norm=float(g.norm()))
        if arm == "C":
            h = signal(aux)
            record.update(
                auxiliary_norm=float(h.norm()),
                combined_norm=float((g + h).norm()),
                cosine=float(F.cosine_similarity(g, h, dim=0)),
            )
        if not torch.isfinite(g).all() or not g.norm():
            raise ValueError("No finite learning signal")
        result[arm] = record
    text = json.dumps(result, indent=2)
    (root / "gradient_12138000.json").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
