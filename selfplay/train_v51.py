"""Fit clipped policy adjustments from a single matched frozen-policy collection."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
from torch.nn import functional as F

from offline.evaluate_md_waves import digest
from selfplay.v51_data import ROOT, OLD, SCHEDULE, load, readiness
from vgc.rl.context_head import ARMS, MoveHead, evidence

SEEDS = (5101, 5102, 5103)


def dataset(split, count=None):
    paths = [ROOT / f"{split}_{i:03}.pt" for i in range(count or SCHEDULE[split][1])]
    batches = []
    for i, path in enumerate(paths):
        b = torch.load(path, map_location="cpu", weights_only=True)
        if not torch.equal(b["game"].unique(), torch.arange(64)):
            raise ValueError(path)
        b["game"] += 64 * i
        batches.append(b)
    r = {k: torch.cat([b[k] for b in batches]) for k in batches[0]}
    torch.testing.assert_close(log_prob(r["logits"], r), r["old_lp"], atol=1e-5, rtol=1e-5)
    return r, {p.name: digest(p) for p in paths}


def log_prob(logits, r):
    log = logits.masked_fill(~r["masks"], -torch.inf).log_softmax(-1)
    return log.gather(-1, r["actions"].unsqueeze(-1)).squeeze(-1).sum(1)


def calibrate(r, arm):
    use = (r["labels"] >= 0) & (r["side"][:, None, None] == 0)
    x = evidence(r, arm)[..., 0, :][use].double()
    offset = r["order"][use].double()
    y = r["labels"][use].double()
    w = torch.zeros(2, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([w], line_search_fn="strong_wolfe", max_iter=50)

    def closure():
        opt.zero_grad()
        loss = F.binary_cross_entropy_with_logits(offset + x @ w, y)
        loss.backward()
        return loss

    opt.step(closure)
    if not torch.isfinite(w).all():
        raise ValueError("Invalid calibration")
    return w.detach().float()


def fit(train, meta, w, arm, seed):
    torch.manual_seed(seed)
    head = MoveHead(meta, arm, w)
    opt = torch.optim.AdamW(head.parameters(), lr=0.001)
    gen = torch.Generator().manual_seed(seed)
    advantages = train["target"] - train["value"]
    rows = len(advantages)
    for epoch in range(2):
        for i, idx in enumerate(torch.randperm(rows, generator=gen).split(1024)):
            r = {
                k: v[idx]
                for k, v in train.items()
                if k not in ("game", "side", "labels", "target", "value")
            }
            opt.zero_grad(set_to_none=True)
            delta = head(r)
            if not epoch and not i and delta.detach().any():
                raise ValueError("Initial policy changed")
            ratio = (log_prob(r["logits"] + delta, r) - r["old_lp"]).exp()
            adv = advantages[idx]
            loss = -torch.minimum(ratio * adv, ratio.clamp(0.8, 1.2) * adv).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
    return head.eval()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    readiness()
    torch.set_num_threads(2)
    model, sha = load(OLD, "C", 8192)
    meta = model.base.move_meta
    settings = json.loads((ROOT / "data.json").read_text())
    if settings["checkpoint"] != sha:
        raise ValueError("Frozen model mismatch")
    for path in [
        Path("selfplay/v51_data.py"),
        Path("src/vgc/rl/context_order.py"),
        Path("selfplay/order_rollouts.py"),
        Path("offline/order_skip_probe.py"),
        Path("src/vgc/rl/public_history.py"),
    ]:
        if settings["source"][path.name] != digest(path):
            raise ValueError(f"Collection code changed: {path}")
    train, hashes = dataset("train", 1 if args.smoke else None)
    spec = dict(
        training=hashes,
        settings=digest(ROOT / "data.json"),
        source=digest(Path(__file__)),
        head=digest(Path("src/vgc/rl/context_head.py")),
        checkpoint=sha,
    )
    for arm in ARMS:
        w = calibrate(train, arm)
        for seed in SEEDS[:1] if args.smoke else SEEDS:
            start = time.monotonic()
            path = ROOT / ("smoke" if args.smoke else "fits") / f"{arm}_{seed}.pt"
            path.parent.mkdir(exist_ok=True)
            info = dict(spec, arm=arm, seed=seed)
            if path.exists():
                if torch.load(path, map_location="cpu", weights_only=True)["info"] != info:
                    raise ValueError("Different checkpoint exists")
                continue
            head = fit(train, meta, w, arm, seed)
            tmp = path.with_suffix(".tmp")
            torch.save(dict(info=info, head=head.state_dict()), tmp)
            check = MoveHead(meta, arm, w)
            check.load_state_dict(torch.load(tmp, map_location="cpu", weights_only=True)["head"])
            r = {k: v[:64] for k, v in train.items()}
            torch.testing.assert_close(head(r), check(r), atol=0, rtol=0)
            tmp.replace(path)
            print(
                arm,
                seed,
                w.tolist(),
                len(train["game"]),
                round(time.monotonic() - start, 2),
                flush=True,
            )


if __name__ == "__main__":
    main()
