"""Can a direct connection add useful information to C's frozen order prediction?

Fit two coefficients on old training battles only. Evaluate both the raw and
calibrated order predictions against the same fresh one-seat move comparisons.
No player or training weights are changed.
"""

from __future__ import annotations

import json
from pathlib import Path

import torch
from torch.nn import functional as F

from offline.evaluate_md_waves import CHAMP, digest
from offline.order_diagnosis import ROOT, development, load
from offline.order_readout import _ROOM, Examples, archived_training_batch, score
from selfplay import v5_rollouts
from vgc.rl.order_policy import prior_order


@torch.no_grad()
def examples(model, batches):
    parts = []
    n = 0
    for rows in batches:
        side = rows["side"]
        game = rows["game"]
        labels = rows["labels"]
        if not torch.equal(game[side == 0].unique(), torch.arange(64)):
            raise ValueError("Expected 64 games in every batch")
        eligible = (side == 0) & labels.ge(0).flatten(1).any(1)
        for idx in eligible.nonzero().flatten().split(256):
            if not len(idx):
                continue
            x = rows["obs"][idx]
            i, a, b = labels[idx].ge(0).nonzero(as_tuple=True)
            pred = model.order_logits(model.encode_board(x))[i, a, b]
            parts.append(
                (
                    pred,
                    prior_order(x)[i, a, b],
                    x[i, _ROOM].bool(),
                    labels[idx[i], a, b],
                    game[idx[i]] + n,
                )
            )
        n += 64
    logits, order, room, target, groups = (torch.cat(cols) for cols in zip(*parts, strict=True))
    return Examples({"logits": logits}, order, room, target, groups, n)


def relative_order(order, room):
    """Select current Trick Room evidence first, then the opposite condition."""
    return torch.where(room.unsqueeze(-1), order.flip(-1), order)


def design(data):
    return relative_order(data.order, data.room).double()


def fit(train, dev):
    # Freeze the existing prediction as an offset. No added bias or changes to
    # the existing output when neither bit of order evidence is present.
    x = design(train)
    offset = train.boards["logits"].double()
    y = train.target.double()
    w = torch.zeros(2, dtype=torch.float64, requires_grad=True)
    optimizer = torch.optim.LBFGS([w], line_search_fn="strong_wolfe", max_iter=50)

    def closure():
        optimizer.zero_grad()
        loss = F.binary_cross_entropy_with_logits(offset + x @ w, y)
        loss.backward()
        return loss

    optimizer.step(closure)
    with torch.no_grad():
        pred = dev.boards["logits"].double()
        shift = design(dev) @ w
        no_prior = ~dev.order.ne(0).any(1)
        if shift[no_prior].any() or not torch.isfinite(w).all():
            raise ValueError("Invalid direct-order offset")
        return w.tolist(), score(dev, {"raw": pred.sigmoid(), "direct": (pred + shift).sigmoid()})


def main():
    v5_rollouts.readiness()
    torch.set_num_threads(1)
    model, sha = load(ROOT, "C", 8192)
    folder = v5_rollouts.ROOT
    meta = json.loads((folder / "rollouts.json").read_text())
    if (meta["model"], meta["manifest"], meta["source"], meta["batch"]) != (
        digest(CHAMP),
        digest(v5_rollouts.MANIFEST),
        digest(Path(v5_rollouts.__file__)),
        64,
    ):
        raise ValueError("Archived training data mismatch")
    paths = [folder / f"train_{i:04d}.npz" for i in range(16)]
    train = examples(model, (archived_training_batch(p) for p in paths))
    dev = examples(model, development())
    weights, results = fit(train, dev)
    report = dict(
        source=digest(Path(__file__)),
        checkpoint=sha,
        archive=[digest(p) for p in paths],
        development=digest(ROOT / "dev/manifest.json"),
        train_events=len(train.target),
        train_prior=int(train.order.ne(0).any(1).sum()),
        same_and_other_room_weights=weights,
        **results,
    )
    (ROOT / "skip_probe.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    print(weights, results["prior_order"])


if __name__ == "__main__":
    main()
