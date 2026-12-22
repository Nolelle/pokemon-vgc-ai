"""Matched Mac training from the V4 champion, alternating arms at saved milestones."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import torch
from torch.nn import functional as F

from offline.evaluate_md_waves import CHAMP, digest
from selfplay.v53_rollout import collect
from selfplay.v5_rollouts import pools, roster, readiness, MANIFEST
from vgc.rl.rust_policy import load_rust_policy, masked_log_prob_and_entropy
from vgc.rl.v53 import V53

ROOT = Path("runs/v53_mac")
SEED = 12180000
BATCH = 200
TOTAL = 100000
ARMS = ("v4", "v53")


def spec(data, device):
    files = [
        "selfplay/train_v53.py",
        "selfplay/v53_rollout.py",
        "selfplay/order_rollouts.py",
        "selfplay/v5_rollouts.py",
        "offline/md_order_probe.py",
        "src/vgc/rl/v53.py",
        "src/vgc/rl/context_order.py",
        "src/vgc/rl/rust_policy.py",
        "src/vgc/rl/public_history.py",
        "src/vgc/rl/rust_search.py",
        "data/champions/mechanics_catalog.json",
    ]
    return dict(
        source={p: digest(Path(p)) for p in files},
        champion=digest(CHAMP),
        manifest=digest(MANIFEST),
        torch=str(torch.__version__),
        device=device,
        seed=SEED,
        batch=BATCH,
        total=TOTAL,
        pools=hashlib.sha256(json.dumps(data).encode()).hexdigest(),
    )


def build(arm, device):
    torch.manual_seed(SEED)
    model = V53(load_rust_policy(CHAMP), arm).to(device).eval()
    opt = torch.optim.AdamW(
        [
            dict(params=model.base.parameters(), lr=1e-5),
            dict(
                params=[p for name, p in model.named_parameters() if not name.startswith("base.")],
                lr=5e-4,
            ),
        ]
    )
    return model, opt


def objective(lp, old, adv, value, y, ent):
    ratio = (lp - old).exp()
    policy = -torch.minimum(adv * ratio, adv * ratio.clamp(0.8, 1.2))
    value_loss = F.binary_cross_entropy_with_logits(value, (y + 1) * 0.5, reduction="none")
    return (policy + 0.5 * value_loss - 0.01 * ent).mean()


def clip_gradients(parameters, max_norm):
    """`clip_grad_norm_` with one reduction over all gradients instead of one per tensor."""
    grads = [p.grad for p in parameters if p.grad is not None]
    norm = torch.linalg.vector_norm(torch.cat([g.reshape(-1) for g in grads]))
    if not torch.isfinite(norm):
        raise RuntimeError("Non-finite gradient norm")
    scale = (max_norm / (norm + 1e-6)).clamp(max=1.0)
    for g in grads:
        g.mul_(scale)
    return norm


def update(model, opt, arm, r, pv, seed, device, *, fresh=True):
    """Run the eight PPO steps for one batch.

    `fresh` says the batch was played by exactly these weights, which is then verified. Pass
    False only when collection overlapped the previous update.
    """
    rng = torch.Generator().manual_seed(seed)
    n = len(r["obs"])
    order = r["labels"] >= 0
    prior = r["obs"][:, 1425:].reshape(-1, 2, 2, 3, 2)[:, :, :, 0].ne(0).any(-1)
    if not (prior & order).any() or not (r["opponent"] >= 0).any():
        raise ValueError("No usable supervision")
    # Keep the optimizer-step budget equal even when battle lengths differ.
    indices = torch.randperm(n, generator=rng).tensor_split(8)
    pidx = torch.randperm(len(pv["obs"]), generator=rng).tensor_split(8)
    stats = []
    for j, (idx, pi) in enumerate(zip(indices, pidx, strict=True)):
        opt.zero_grad(set_to_none=True)
        p = {k: v[pi].to(device) for k, v in pv.items()}
        e = model.encode_board(p["obs"])
        v, vl = model.value_from_context(e.context)
        logits = model.preview_logits(e)
        lp, ent = masked_log_prob_and_entropy(
            logits, torch.ones_like(logits, dtype=torch.bool), p["actions"]
        )
        if j == 0 and fresh:
            torch.testing.assert_close(lp, p["old_lp"], atol=0.0003, rtol=0.0001)
        loss = objective(lp, p["old_lp"], p["target"] - v.detach(), vl, p["target"], ent)
        (loss * len(pi) / len(idx)).backward()
        q = {k: t[idx].to(device) for k, t in r.items() if k not in ("game", "side")}
        x = q["obs"]
        # Keep the expensive attention shapes bounded on MPS.
        enc = model.encode_board(F.pad(x, (0, 0, 0, (-len(idx)) % 64)))
        v, vl = model.value_from_context(enc.context)
        a = q["actions"]
        a0 = F.pad(a[:, 0], (0, len(v) - len(idx)))
        scores = torch.stack(
            (model.slot0_logits(enc)[: len(idx)], model.slot1_logits(enc, a0)[: len(idx)]), 1
        )
        logs, entropy = masked_log_prob_and_entropy(scores, q["masks"], a)
        lp = logs.sum(1)
        if j == 0 and fresh:
            torch.testing.assert_close(lp, q["old_lp"], atol=0.0003, rtol=0.0001)
            torch.testing.assert_close(v[: len(idx)], q["value"], atol=0.0003, rtol=0.0001)
        y = q["target"]
        total = objective(lp, q["old_lp"], y - q["value"], vl[: len(idx)], y, entropy.sum(1))
        order_loss = reply_loss = total.new_zeros(())
        if arm == "v53":
            labels = q["labels"]
            ok = labels >= 0
            ce = F.binary_cross_entropy_with_logits(
                model.order_logits(enc)[: len(idx)], labels.clamp_min(0), reduction="none"
            )
            order_loss = (ce * ok).sum() / ok.sum().clamp_min(1)
            opp = q["opponent"].flatten()
            reply_loss = F.cross_entropy(
                model.opponent_logits(enc)[: len(idx)].reshape(-1, 3),
                opp,
                ignore_index=-1,
                reduction="sum",
            ) / (opp >= 0).sum().clamp_min(1)
            total = total + 0.1 * order_loss + 0.05 * reply_loss
        total.backward()
        norm = clip_gradients(model.parameters(), 1.0)
        opt.step()
        with torch.no_grad():
            logratio = lp - q["old_lp"]
            stats.append(
                torch.stack(
                    [
                        norm,
                        total.detach(),
                        (logratio.exp() - 1 - logratio).mean(),
                        order_loss.detach(),
                        reply_loss.detach(),
                        entropy.sum(1).mean(),
                    ]
                )
            )
    out = torch.stack(stats).mean(0).cpu().tolist()
    if not all(math.isfinite(x) for x in out):
        raise ValueError("Non-finite training statistics")
    return dict(
        decisions=n,
        order_pairs=int(order.sum()),
        prior=int((prior & order).sum()),
        steps=len(indices),
        **dict(
            zip(("gradient", "loss", "kl", "order_ce", "opponent_ce", "entropy"), out, strict=True)
        ),
    )


def restore(path, arm, config, device):
    model, opt = build(arm, device)
    history = []
    if path.exists():
        state = torch.load(path, map_location="cpu", weights_only=True)
        if state["arm"] != arm or state["spec"] != config:
            raise ValueError("Resume identity mismatch")
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        history = state["history"]
        if any(
            row["seed"] != SEED + i or row["games"] != (i + 1) * BATCH
            for i, row in enumerate(history)
        ):
            raise ValueError("Unexpected schedule")
    return model, opt, history


@torch.no_grad()
def probe(model, x):
    enc = model.encode_board(x)
    return torch.cat(
        [
            model.slot0_logits(enc),
            model.slot1_logits(enc, torch.zeros(len(x), dtype=torch.long, device=x.device)),
            model.value_from_context(enc.context)[0][:, None],
        ],
        1,
    ).cpu()


def run(root, arm, config, pool, device, until):
    folder = root / arm
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "latest.pt"
    model, opt, history = restore(path, arm, config, device)
    for i in range(len(history), until // BATCH):
        start = time.monotonic()
        seed = SEED + i
        r, pv = collect(model, pool, BATCH, seed, device)
        collected = time.monotonic()
        if i == 0:
            x = r["obs"][:64].to(device)
            torch.testing.assert_close(
                probe(model, x), probe(model.base, x[:, :1208]), atol=0.0002, rtol=0.0001
            )
            fingerprint = hashlib.sha256(
                r["actions"].numpy().tobytes() + pv["actions"].numpy().tobytes()
            ).hexdigest()
        stats = update(model, opt, arm, r, pv, seed, device)
        stats.update(
            games=(i + 1) * BATCH,
            seed=seed,
            collect_s=collected - start,
            train_s=time.monotonic() - collected,
        )
        if i == 0:
            stats["first_actions"] = fingerprint
        history.append(stats)
        if i == 0 or (i + 1) % 10 == 0 or (i + 1) * BATCH == until:
            tmp = path.with_suffix(".tmp")
            torch.save(
                dict(
                    spec=config,
                    arm=arm,
                    history=history,
                    model=model.state_dict(),
                    optimizer=opt.state_dict(),
                ),
                tmp,
            )
            tmp.replace(path)
            if i == 0 or (i + 1) * BATCH == until:
                x = r["obs"][:32].to(device)
                baseline = probe(model, x)
                model, opt, history = restore(path, arm, config, device)
                torch.testing.assert_close(probe(model, x), baseline)
            if (i + 1) * BATCH in (10000, 50000, 100000):
                (folder / f"policy_{(i + 1) * BATCH}.pt").write_bytes(path.read_bytes())
            (folder / "metrics.json").write_text(json.dumps(history, indent=2))
        print(arm, json.dumps(stats), flush=True)
    return history


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--device", choices=["cpu", "mps"], default="mps")
    p.add_argument("--until", type=int, default=TOTAL)
    args = p.parse_args()
    if not 0 < args.until <= TOTAL or args.until % BATCH:
        p.error("Use complete 200-game batches")
    torch.set_num_threads(1)
    readiness()
    data = pools()
    if {roster(t) for t, _ in data["train"]} & {roster(t) for t, _ in data["test"]}:
        raise ValueError("Roster overlap")
    config = spec(data, args.device)
    for stop in sorted({200, *range(10000, args.until, 10000), args.until}):
        result = [run(args.root, arm, config, data["train"], args.device, stop) for arm in ARMS]
        if result[0][0]["first_actions"] != result[1][0]["first_actions"]:
            raise ValueError("Different initial behavior")
        print("matched", stop, flush=True)


if __name__ == "__main__":
    main()
