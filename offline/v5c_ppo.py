"""Compare repeat passes on identical V5 C on-policy data and honest holdout battles."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from selfplay.train_v53 import objective, update
from selfplay.train_v5_extended import ROOT, SEEDS, collect, readiness, restore, settings
from vgc.rl.rust_policy import masked_log_prob_and_entropy


def battle_outputs(model, batch):
    # Match the production trainer's batch padding and conditional second action.
    count = len(batch["obs"])
    enc = model.encode_board(F.pad(batch["obs"], (0, 0, 0, (-count) % 64)))
    value, logits = model.value_from_context(enc.context)
    first = F.pad(batch["actions"][:, 0], (0, len(value) - count))
    scores = torch.stack(
        (model.slot0_logits(enc)[:count], model.slot1_logits(enc, first)[:count]), 1
    )
    logs, entropy = masked_log_prob_and_entropy(scores, batch["masks"], batch["actions"])
    return enc, logs.sum(1), entropy.sum(1), logits[:count]


def replay_pass(model, opt, rollout, preview, seed):
    random = torch.Generator().manual_seed(seed)
    indices = torch.randperm(len(rollout["obs"]), generator=random).tensor_split(8)
    preview_indices = torch.randperm(len(preview["obs"]), generator=random).tensor_split(8)
    norms = []
    for r_idx, p_idx in zip(indices, preview_indices, strict=True):
        opt.zero_grad(set_to_none=True)
        p = {key: tensor[p_idx] for key, tensor in preview.items()}
        enc = model.encode_board(p["obs"])
        value, logits = model.value_from_context(enc.context)
        scores = model.preview_logits(enc)
        lp, entropy = masked_log_prob_and_entropy(
            scores, torch.ones_like(scores, dtype=torch.bool), p["actions"]
        )
        # Match production: refresh only the preview baseline, keep battle advantages fixed.
        loss = objective(
            lp, p["old_lp"], p["target"] - value.detach(), logits, p["target"], entropy
        )
        (loss * len(p_idx) / len(r_idx)).backward()
        batch = {key: tensor[r_idx] for key, tensor in rollout.items()}
        enc, lp, entropy, logits = battle_outputs(model, batch)
        target = batch["target"]
        loss = objective(lp, batch["old_lp"], target - batch["value"], logits, target, entropy)
        labels = batch["labels"]
        valid = labels >= 0
        order = F.binary_cross_entropy_with_logits(
            model.order_logits(enc)[: len(r_idx)], labels.clamp_min(0), reduction="none"
        )
        opponent = batch["opponent"].flatten()
        reply = F.cross_entropy(
            model.opponent_logits(enc)[: len(r_idx)].reshape(-1, 3),
            opponent,
            ignore_index=-1,
            reduction="sum",
        )
        order_loss = (order * valid).sum() / valid.sum().clamp_min(1)
        reply_loss = reply / (opponent >= 0).sum().clamp_min(1)
        (loss + 0.1 * order_loss + 0.05 * reply_loss).backward()
        norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(), max_norm=1.0, error_if_nonfinite=True
        )
        norms.append(float(norm))
        opt.step()
    return norms


@torch.no_grad()
def evaluate(model, rollout):
    chunks = []
    for idx in torch.arange(len(rollout["obs"])).split(256):
        batch = {key: value[idx] for key, value in rollout.items()}
        _, lp, entropy, logits = battle_outputs(model, batch)
        chunks.append(torch.stack((lp, entropy, logits), 1))
    lp, entropy, logits = torch.cat(chunks).unbind(1)
    log_ratio = lp - rollout["old_lp"]
    ratio = log_ratio.exp()
    advantage = rollout["target"] - rollout["value"]
    clipped = (ratio > 1.2) & (advantage > 0) | (ratio < 0.8) & (advantage < 0)
    return {
        "games": int(rollout["game"].unique().numel()),
        "decisions": len(lp),
        "advantage_sd": float(advantage.std()),
        "max_abs_log_ratio": float(log_ratio.abs().max()),
        "kl": float((ratio - 1 - log_ratio).mean()),
        "clipped_fraction": float(clipped.float().mean()),
        "outside_clip_band": float(((ratio < 0.8) | (ratio > 1.2)).float().mean()),
        "surrogate_gain": float(
            (torch.minimum(advantage * ratio, advantage * ratio.clamp(0.8, 1.2)) - advantage).mean()
        ),
        "value_bce": float(F.binary_cross_entropy_with_logits(logits, (rollout["target"] + 1) / 2)),
        "entropy": float(entropy.mean()),
    }


def trial(seed, games):
    config, data = settings(seed)
    path = ROOT / str(seed) / "C"
    model, opt, history = restore(path, "C", config, "cpu")
    if history[-1]["games"] != 1_500_000:
        raise ValueError("Requires completed C training")
    train, preview = collect(model, data["train"], games, seed + 190_000, "cpu")
    held, _ = collect(model, data["expanded"], games, seed + 191_000, "cpu")
    replay_seed = seed + 192_000
    baseline = dict(train=evaluate(model, train), held=evaluate(model, held))
    if max(row["max_abs_log_ratio"] for row in baseline.values()) > 0.001:
        raise ValueError("Rollout behavior does not match checkpoint")
    reference, reference_opt, _ = restore(path, "C", config, "cpu")
    update(reference, reference_opt, "v53", train, preview, replay_seed, "cpu")
    rows = [baseline]
    for phase in range(4):
        norms = replay_pass(model, opt, train, preview, replay_seed + phase)
        if phase == 0:
            for actual, expected in zip(model.parameters(), reference.parameters(), strict=True):
                torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-7)
        row = dict(train=evaluate(model, train), held=evaluate(model, held), preclip_norms=norms)
        rows.append(row)
        print(seed, phase + 1, row, flush=True)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--games", type=int, default=80)
    parser.add_argument("--out", type=Path, default=Path("runs/v5c_ppo/pilot.json"))
    args = parser.parse_args()
    torch.set_num_threads(1)
    readiness()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({seed: trial(seed, args.games) for seed in SEEDS}, indent=2))


if __name__ == "__main__":
    main()
