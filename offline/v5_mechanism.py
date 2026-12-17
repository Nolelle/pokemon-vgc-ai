"""Matched public positions, projection decomposition and conditional action sensitivity."""

import json
from pathlib import Path
import torch

from selfplay.train_v5_campaign import config, digest, make, pools, readiness, snapshot
from selfplay.train_v5_history_rate import CONTROL, ROOT, LR
from selfplay.v53_rollout import collect
from vgc.rl.order_policy import _active_slots
from vgc.rl.public_history import V5_OBS_SIZE
from vgc.rl.rust_policy import RICH_OBS_SIZE

OUT = Path("runs/v5_diagnosis")
SEED = 12551000


def load(key, n):
    p = CONTROL / "meta.json"
    data = pools()
    data["train"] = json.loads(p.read_text())["train"]
    c = config(data, p, "mps")
    if key == "low":
        c.update(history_lr=LR, experiment_source=digest(Path("selfplay/train_v5_history_rate.py")))
    return snapshot(ROOT if key == "low" else CONTROL, "v4" if key == "v4" else "v5", n, c, "cpu")


def change(x, mode):
    if mode == "full":
        return x
    y = x.clone()
    h = y[:, RICH_OBS_SIZE : V5_OBS_SIZE - 1].view(len(y), 12, 18)
    if mode == "off":
        y[:, RICH_OBS_SIZE:V5_OBS_SIZE] = 0
    elif mode == "no_moves":
        h[:, :, :2] = 0
    elif mode == "moves_only":
        h[:, :, 2:] = 0
        y[:, V5_OBS_SIZE - 1] = 0
    elif mode == "no_own":
        h[:, :6] = 0
    elif mode == "no_foe":
        h[:, 6:] = 0
    elif mode == "no_attempt":
        h[:, :, 1] = 0
    elif mode == "no_eligible":
        h[:, :, 0] = 0
    elif mode == "no_context":
        y[:, V5_OBS_SIZE:] = 0
    else:
        raise ValueError(mode)
    return y


class Variant:
    def __init__(self, m, mode):
        self.m = m
        self.mode = mode
        self.slot0_logits = m.slot0_logits
        self.slot1_logits = m.slot1_logits

    def encode_board(self, x):
        return self.m.encode_board(change(x, self.mode))


def predictions(model, x, r):
    e = model.encode_board(x)
    scores = torch.stack([model.slot0_logits(e), model.slot1_logits(e, r["actions"][:, 0])], 1)
    p = scores.masked_fill(~r["masks"], -torch.inf).softmax(-1)
    v = model.value_from_context(e.context)[0]
    return p, v


def diagnostic(m, r):
    x = r["obs"]
    hist = x[:, RICH_OBS_SIZE : V5_OBS_SIZE - 1].reshape(-1, 12, 18)
    active = _active_slots(x[:, :V5_OBS_SIZE]).any(2).flatten(1)
    known = active & (hist[:, :, :2] > 0).any(2)
    eligible = known.any(1)
    both = active & (hist[:, :, :2] > 0).all(2)
    tokens = []

    def capture(t):
        tokens.append(t)
        return torch.zeros_like(t)

    m.base.encode_board(x[:, :RICH_OBS_SIZE], token_delta=capture)
    delta = m._history_delta(x, active)
    moves = m._history_delta(change(x, "moves_only"), active)
    misc = m._history_delta(change(x, "no_moves"), active)
    torch.testing.assert_close(delta, moves + misc, atol=1e-4, rtol=1e-4)
    norms = {}
    for name, t in [("original", tokens[0]), ("all", delta), ("moves", moves), ("other", misc)]:
        norms[name] = t[known].norm(dim=-1).mean().item()
    ratio = delta[known].norm(dim=-1) / tokens[0][known].norm(dim=-1)
    norms["ratio_percentiles"] = ratio.quantile(torch.tensor([0.5, 0.9, 0.99])).tolist()
    norms["exceed_board"] = (ratio > 1).float().mean().item()
    p, v = predictions(m, x, r)
    result = {}
    for mode in [
        "full",
        "off",
        "no_moves",
        "moves_only",
        "no_own",
        "no_foe",
        "no_attempt",
        "no_eligible",
        "no_context",
    ]:
        q, w = predictions(m, change(x, mode), r) if mode != "full" else (p, v)
        tv = (p - q).abs().sum(-1) / 2
        changed = (p.argmax(-1) != q.argmax(-1)).any(1)
        result[mode] = dict(
            top_change=changed[eligible].float().mean().item(),
            moved=tv[eligible].mean().item(),
            value_shift=(w - v)[eligible].abs().mean().item(),
            brier=(((w - r["target"]) / 2) ** 2)[eligible].mean().item(),
        )
    return dict(
        rows=len(x),
        eligible=int(eligible.sum()),
        both=int(both.sum()),
        duplicate=float((hist[:, :, 0] == hist[:, :, 1])[both].float().mean()),
        norms=norms,
        measures=result,
    )


@torch.no_grad()
def main():
    torch.set_num_threads(1)
    readiness()
    OUT.mkdir(exist_ok=True)
    r, _ = collect(make("v4", "cpu"), pools()["test"], 128, SEED, "cpu")
    keep = (r["opponent"] >= 0).all(-1)
    r = {k: v[keep] for k, v in r.items()}
    result = {}
    for key, n in [
        ("high", 100000),
        ("low", 100000),
        ("high", 500000),
        ("low", 500000),
        ("high", 1000000),
    ]:
        stats = diagnostic(load(key, n), r)
        result[f"{key}_{n}"] = stats
        print(key, n, stats["norms"], stats["measures"]["off"], flush=True)
    (OUT / "mechanism.json").write_text(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
