"""Matched one-policy-update experiment. Run with python -m selfplay.train_v5_adapter."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from offline.evaluate_md_waves import CHAMP, digest
from selfplay import v5_rollouts as roll
from vgc.rl import public_history
from vgc.rl.history_adapter import BASE_SIZE, HistoryAdapter
from vgc.rl.rust_policy import load_rust_policy


def encode(paths):
    for path in paths:
        with np.load(path, allow_pickle=False) as batch:
            trackers = defaultdict(public_history.PublicHistory)
            rows = []
            for g, s, obs, lines in zip(
                batch["game"], batch["side"], batch["obs"], batch["lines"], strict=True
            ):
                tracker = trackers[g, s]
                tracker.observe(lines.splitlines())
                rows.append(tracker.encode(obs, s))
            yield {
                **{k: torch.from_numpy(batch[k]) for k in batch.files if k not in ("obs", "lines")},
                "obs": torch.from_numpy(np.stack(rows)),
            }


def outputs(base, enc, r):
    a = r["actions"]
    logits = torch.stack([base.slot0_logits(enc), base.slot1_logits(enc, a[:, 0])], 1)
    lp = logits.masked_fill(~r["masks"], -torch.inf).log_softmax(-1)
    joint = lp.gather(-1, a.unsqueeze(-1)).squeeze(-1).sum(1)
    return base.value_from_context(enc.context)[1], joint


def paired_loss(logit, lp, r):
    # One on-policy batch from the same frozen actor, undiscounted terminal reward.
    advantage = r["target"].float() - r["value"].float()
    ratio = (lp - r["old_lp"].float()).exp()
    surrogate = torch.minimum(ratio * advantage, ratio.clamp(0.8, 1.2) * advantage)
    return -surrogate.mean() + F.binary_cross_entropy_with_logits(
        logit, (r["target"].float() + 1) * 0.5
    )


def check_origin(base, enc, r):
    logit, lp = outputs(base, enc, r)
    torch.testing.assert_close(lp, r["old_lp"].float(), atol=0.0001, rtol=0.0001)
    torch.testing.assert_close(
        2 * logit.sigmoid() - 1, r["value"].float(), atol=0.0001, rtol=0.0001
    )


def train(base, paired, batches, epochs):
    opts = [torch.optim.AdamW(m.parameters(), lr=0.0003) for m in paired]
    gen = torch.Generator().manual_seed(121207)
    for epoch in range(epochs):
        for k in torch.randperm(len(batches), generator=gen).tolist():
            rows = batches[k]
            for idx in torch.randperm(len(rows["obs"]), generator=gen).split(256):
                r = {name: x[idx] for name, x in rows.items()}
                enc = base.encode_board(r["obs"][:, :BASE_SIZE])
                if epoch == 0:
                    check_origin(base, enc, r)
                for model, opt in zip(paired, opts, strict=True):
                    opt.zero_grad()
                    loss = paired_loss(*outputs(base, model(base, enc, r["obs"]), r), r)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
                    opt.step()
        print("epoch", epoch + 1, flush=True)


@torch.no_grad()
def evaluate(base, paired, batches):
    games = defaultdict(list)
    for k, rows in enumerate(batches):
        for idx in torch.arange(len(rows["obs"])).split(256):
            r = {name: x[idx] for name, x in rows.items()}
            enc = base.encode_board(r["obs"][:, :BASE_SIZE])
            check_origin(base, enc, r)
            y = (1 + r["target"].float()) * 0.5
            metrics = []
            for view in (enc, *(model(base, enc, r["obs"]) for model in paired)):
                logit, lp = outputs(base, view, r)
                metrics.extend(
                    [
                        F.binary_cross_entropy_with_logits(logit, y, reduction="none"),
                        (logit.sigmoid() - y).square(),
                        r["old_lp"].float() - lp,
                    ]
                )
            for g, row in zip(r["game"].tolist(), torch.stack(metrics, 1).tolist(), strict=True):
                games[k, g].append(row)
    # Both seats of the same game stay together. Give each game equal weight.
    scores = np.stack([np.mean(rows, axis=0) for rows in games.values()]).reshape(len(games), 3, 3)
    delta = scores[:, 2, 0] - scores[:, 1, 0]
    half = 1.96 * delta.std(ddof=1) / np.sqrt(len(games))
    return dict(
        games=len(games),
        decisions=sum(map(len, games.values())),
        log_loss_history_minus_control=float(delta.mean()),
        approx_game_ci95=[delta.mean() - half, delta.mean() + half],
        models={
            name: dict(zip(("log_loss", "brier", "sampled_log_ratio_old_new"), row, strict=True))
            for name, row in zip(("champion", "control", "history"), scores.mean(0), strict=True)
        },
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=roll.ROOT)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--hidden", type=int, default=128)
    args = p.parse_args()
    roll.readiness()
    torch.set_num_threads(1)
    info = json.loads((args.data / "rollouts.json").read_text())
    if (info["model"], info["manifest"], info["source"]) != (
        digest(CHAMP),
        digest(roll.MANIFEST),
        digest(Path(roll.__file__)),
    ):
        raise ValueError("Changed checkpoint, manifest, or rollout code")
    paths = {s: [args.data / f"{s}_{i:04}.npz" for i in range(info[s])] for s in ("train", "test")}
    schema = digest(Path(public_history.__file__))
    base = load_rust_policy(CHAMP).requires_grad_(False)
    paired = []
    for history in (False, True):
        torch.manual_seed(121208)
        paired.append(HistoryAdapter(base.width, history=history, hidden=args.hidden))
    args.out.mkdir(parents=True, exist_ok=False)
    identity = dict(
        rollouts=info,
        schema=schema,
        epochs=args.epochs,
        hidden=args.hidden,
        source=digest(Path(__file__)),
        adapter=digest(Path("src/vgc/rl/history_adapter.py")),
        batches={path.name: digest(path) for ps in paths.values() for path in ps},
    )
    (args.out / "settings.json").write_text(json.dumps(identity, indent=2))
    batches = list(encode(paths["train"]))
    print("Training decisions", sum(len(b["obs"]) for b in batches), flush=True)
    train(base, paired, batches, args.epochs)
    del batches
    for name, model in zip(("control", "history"), paired, strict=True):
        model.save(args.out / f"{name}.pt", info["model"], schema)
    reloaded = [
        HistoryAdapter.load(args.out / f"{name}.pt", info["model"], schema)
        for name in ("control", "history")
    ]
    report = evaluate(base, reloaded, encode(paths["test"]))
    if schema != digest(Path(public_history.__file__)):
        raise ValueError("Public encoder changed during run")
    (args.out / "results.json").write_text(json.dumps(report, indent=2))
    print(report)


if __name__ == "__main__":
    main()
