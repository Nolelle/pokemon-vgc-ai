"""PPO update that splits every minibatch between the GPU and the idle collector processes.

A minibatch loss is a sum over rows divided by whole-minibatch totals, so its gradient is the
sum of the gradients of any split of the rows. This is the update of `train_v53.update` (arm
"v53"), with the same minibatches and optimizer steps; only rounding differs, by about as much as
between the CPU and the GPU.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from vgc.rl.rust_policy import masked_log_prob_and_entropy

STEPS = 8
# Metal caches one plan per input shape, so its share is always a multiple of this many rows.
GPU_BLOCK = 64
# A preview scores 90 lineups, so on a CPU core it takes about as long as this many move rows.
PREVIEW_COST = 1.6
NAMES = ("loss", "kl", "order_ce", "opponent_ce", "entropy")


def _objective(lp, old, adv, value, y, ent):
    """Row-wise `train_v53.objective`."""
    ratio = (lp - old).exp()
    policy = -torch.minimum(adv * ratio, adv * ratio.clamp(0.8, 1.2))
    value_loss = F.binary_cross_entropy_with_logits(value, (y + 1) * 0.5, reduction="none")
    return policy + 0.5 * value_loss - 0.01 * ent


def _check(actual, expected):
    torch.testing.assert_close(actual, expected, atol=0.0003, rtol=0.0001)


def share_loss(model, q, p, totals, *, fresh):
    """Return one share's part of the minibatch loss, and of its statistics.

    `q` holds move rows and `p` preview rows; either may be None. `totals` counts the rows, order
    labels and reply labels of the whole minibatch.
    """
    rows, orders, replies = totals
    loss = 0.0
    if p is not None:
        e = model.encode_board(p["obs"])
        v, vl = model.value_from_context(e.context)
        logits = model.preview_logits(e)
        every = torch.ones_like(logits, dtype=torch.bool)
        lp, ent = masked_log_prob_and_entropy(logits, every, p["actions"])
        if fresh:
            _check(lp, p["old_lp"])
        y = p["target"]
        loss = _objective(lp, p["old_lp"], y - v.detach(), vl, y, ent).sum() / rows
        stats = torch.zeros(len(NAMES), device=y.device)
    if q is not None:
        enc = model.encode_board(q["obs"])
        v, vl = model.value_from_context(enc.context)
        a, y = q["actions"], q["target"]
        scores = torch.stack((model.slot0_logits(enc), model.slot1_logits(enc, a[:, 0])), 1)
        logs, entropy = masked_log_prob_and_entropy(scores, q["masks"], a)
        lp, entropy = logs.sum(1), entropy.sum(1)
        if fresh:
            _check(lp, q["old_lp"])
            _check(v, q["value"])
        main = _objective(lp, q["old_lp"], y - q["value"], vl, y, entropy).sum() / rows
        labels = q["labels"]
        ce = F.binary_cross_entropy_with_logits(
            model.order_logits(enc), labels.clamp_min(0), reduction="none"
        )
        order = (ce * (labels >= 0)).sum() / max(orders, 1)
        reply = F.cross_entropy(
            model.opponent_logits(enc).reshape(-1, 3),
            q["opponent"].flatten(),
            ignore_index=-1,
            reduction="sum",
        ) / max(replies, 1)
        total = main + 0.1 * order + 0.05 * reply
        loss = loss + total
        with torch.no_grad():
            logratio = lp - q["old_lp"]
            kl = (logratio.exp() - 1 - logratio).sum() / rows
            stats = torch.stack((total, kl, order, reply, entropy.sum() / rows)).detach()
    return loss, stats


def split_rows(count, preview, helpers, gpu_share):
    """Return the GPU's row count and each helper's. The first helper also gets the previews."""
    if helpers < 1:
        raise ValueError("Expected at least one helper")
    extra = round(preview * PREVIEW_COST)
    blocks = min(round((count + extra) * gpu_share / GPU_BLOCK), count // GPU_BLOCK)
    left = count - max(blocks, 0) * GPU_BLOCK
    first = max(round((left + extra) / helpers) - extra, 0) if helpers > 1 else left
    first = min(first, left)
    each, odd = divmod(left - first, max(helpers - 1, 1))
    return count - left, [first, *(each + (i < odd) for i in range(helpers - 1))]


def update(model, opt, collector, r, pv, seed, device, *, gpu_share, fresh=True):
    """Run the eight PPO steps for one batch, with `gpu_share` of the work done on `device`."""
    rng = torch.Generator().manual_seed(seed)
    n = len(r["obs"])
    order = r["labels"] >= 0
    prior = r["obs"][:, 1425:].reshape(-1, 2, 2, 3, 2)[:, :, :, 0].ne(0).any(-1)
    if not (prior & order).any() or not (r["opponent"] >= 0).any():
        raise ValueError("No usable supervision")
    indices = torch.randperm(n, generator=rng).tensor_split(STEPS)
    pidx = torch.randperm(len(pv["obs"]), generator=rng).tensor_split(STEPS)
    r = {k: t for k, t in r.items() if k not in ("game", "side")}
    pv = {k: pv[k] for k in ("obs", "actions", "old_lp", "target")}
    params = list(model.parameters())
    stats = []
    for j, (idx, pi) in enumerate(zip(indices, pidx, strict=True)):
        collector.set_parameters(model)
        check = fresh and j == 0
        totals = (len(idx), int(order[idx].sum()), int((r["opponent"][idx] >= 0).sum()))
        gpu, loads = split_rows(len(idx), len(pi), collector.workers, gpu_share)
        mine, *theirs = idx.split([gpu, *loads])
        jobs = []
        for slot, part in enumerate(theirs):
            rows = {k: t[part] for k, t in r.items()} if len(part) else None
            preview = {k: t[pi] for k, t in pv.items()} if slot == 0 else None
            if rows or preview:
                jobs.append((slot, collector.learn(slot, rows, preview, totals, fresh=check)))
        opt.zero_grad(set_to_none=True)
        step = torch.zeros(len(NAMES), device=device)
        if gpu:
            rows = {k: t[mine].to(device) for k, t in r.items()}
            loss, step = share_loss(model, rows, None, totals, fresh=check)
            loss.backward()
            if step.device.type == "mps":
                # PyTorch holds back the last commands until something waits; an event sends them.
                torch.mps.Event().record()
        helped = torch.zeros(len(NAMES))
        for _, job in jobs:
            helped += torch.from_numpy(job.result())
        grad = collector.gradients[jobs[0][0]]
        for slot, _ in jobs[1:]:
            grad += collector.gradients[slot]
        grad = grad.to(device, copy=True)
        if gpu:
            own = [torch.zeros_like(p) if p.grad is None else p.grad for p in params]
            grad += torch.cat([g.reshape(-1) for g in own])
        for p, g in zip(params, grad.split([p.numel() for p in params]), strict=True):
            p.grad = g.view_as(p)
        # A non-finite norm also reaches `stats`, which is checked once per batch.
        norm = torch.linalg.vector_norm(grad)
        grad *= (1.0 / (norm + 1e-6)).clamp(max=1.0)
        opt.step()
        stats.append(torch.cat((norm[None], step + helped.to(device))))
    out = torch.stack(stats).mean(0).cpu().tolist()
    if not all(math.isfinite(x) for x in out):
        raise ValueError("Non-finite training statistics")
    return dict(
        decisions=n,
        order_pairs=int(order.sum()),
        prior=int((prior & order).sum()),
        steps=STEPS,
        **dict(zip(("gradient", *NAMES), out, strict=True)),
    )
