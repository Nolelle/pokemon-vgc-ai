"""Would turn-by-turn grading point V5 C's updates in a better direction? See docs/turn_credit.md.

Every move is now graded by the final result minus the value (lambda = 1). That is unbiased but
noisy. A smaller lambda grades by how the value moves over the next few decisions: less noise, but
biased by the value's own mistakes. For each lambda this measures, on V5 C's own games,

  efficiency = <mean gradient, true gradient> / (RMS batch gradient x |true gradient|)

i.e. how well one ordinary 200-game batch points along the true policy gradient. The true gradient
is estimated only from OTHER batches at lambda = 1, so its noise cannot flatter any lambda.
Gradients are scaled as AdamW would, with V5 C's saved second moments. No training, no win rates.

python -m offline.probe_credit [--batches 100]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from selfplay import train_v5_big as big
from selfplay.parallel_rollout import ParallelCollector
from selfplay.train_v5_extended import make
from selfplay.train_v5_history_rate import optimizer
from selfplay.turn_credit import advantages
from selfplay.v5_teacher import save_json
from vgc.rl.rust_policy import masked_log_prob_and_entropy

LAMBDAS = (1.0, 0.95, 0.9, 0.8, 0.6, 0.3, 0.0)
SEED, FOLDS, CHUNK = 99_000_000, 10, 1024
OUT = Path("runs/turn_credit/probe.json")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--batches", type=int, default=100)
    p.add_argument("--device", default="mps")
    a = p.parse_args()
    torch.set_num_threads(1)
    c = big.read_config("configs/v5_big.json")
    state = torch.load(c["start"], map_location="cpu", weights_only=True)
    model = make("C", a.device, big.MODEL_SEED)
    opt = optimizer(model, fused=True)
    big.restore(model, opt, state)
    params = [q for q in model.parameters()]
    lr = {id(q): g["lr"] for g in opt.param_groups for q in g["params"]}
    # Square root of AdamW's step per unit gradient, so plain dot products measure real steps.
    scale = []
    for q in params:
        s = opt.state.get(q)
        if not s:
            scale.append(torch.zeros_like(q).reshape(-1))
            continue
        v = s["exp_avg_sq"] / (1 - 0.999 ** float(s["step"]))
        scale.append((lr[id(q)] / (v.sqrt() + 1e-8)).sqrt().reshape(-1))
    scale = torch.cat(scale)
    pool = json.loads(Path(c["pool"]).read_text())["train"]
    foe = big.load_policy(None)
    n = len(LAMBDAS)
    sums = torch.zeros(FOLDS, n, len(scale))
    own = np.zeros((a.batches, n))  # g_lambda . g_1 inside one batch
    size = np.zeros((a.batches, n))
    spread, rows_seen = [], 0
    with ParallelCollector(big.build, pool, 3, nice=10) as collector:
        collector.set_opponent(foe)
        for b in range(a.batches):
            r, _ = collector.collect(model, big.BATCH, SEED + b, league=False)
            count = len(r["obs"])
            rows_seen += count
            adv = torch.stack([advantages(r, lam) for lam in LAMBDAS])
            spread.append(adv.std(1).numpy())
            grads = [torch.zeros(len(scale), device=a.device) for _ in LAMBDAS]
            for part in torch.arange(count).split(CHUNK):
                q = {k: r[k][part].to(a.device) for k in ("obs", "actions", "masks")}
                enc = model.encode_board(q["obs"])
                act = q["actions"]
                s = torch.stack((model.slot0_logits(enc), model.slot1_logits(enc, act[:, 0])), 1)
                lp = masked_log_prob_and_entropy(s, q["masks"], act)[0].sum(1)
                for i in range(n):
                    loss = (lp * adv[i, part].to(a.device)).sum() / count
                    g = torch.autograd.grad(loss, params, retain_graph=i < n - 1, allow_unused=True)
                    flat = [
                        (torch.zeros_like(q) if x is None else x).reshape(-1)
                        for x, q in zip(g, params, strict=True)
                    ]
                    grads[i] += torch.cat(flat)
            grads = [g * scale for g in grads]
            for i, g in enumerate(grads):
                own[b, i] = float(g @ grads[0])
                size[b, i] = float(g @ g)
                sums[b % FOLDS, i] += g.cpu()
            if b % 10 == 9:
                print(b + 1, "batches", flush=True)

    def measure(folds):
        use = np.isin(np.arange(a.batches) % FOLDS, folds)
        m = int(use.sum())
        s = sums[folds].sum(0)
        # Pairs of different batches only.
        dot = ((s @ s[0]).double().numpy() - own[use].sum(0)) / (m * (m - 1))
        return dot, size[use].mean(0)

    def derived(folds):
        dot, rms = measure(folds)
        eff = dot / np.sqrt(rms * max(dot[0], 1e-30))
        return np.concatenate([eff, eff / eff[0], dot / dot[0], np.sqrt(rms / rms[0])])

    every = list(range(FOLDS))
    full = derived(every)
    left = np.stack([derived([f for f in every if f != k]) for k in every])
    se = np.sqrt((FOLDS - 1) / FOLDS * ((left - left.mean(0)) ** 2).sum(0))
    out = dict(batches=a.batches, games=a.batches * big.BATCH, rows=rows_seen, lambdas={})
    names = ("efficiency", "efficiency vs 1", "progress vs 1 at equal scale", "size vs 1")
    for i, lam in enumerate(LAMBDAS):
        row = {k: [float(full[j * n + i]), float(se[j * n + i])] for j, k in enumerate(names)}
        row["advantage sd"] = float(np.mean(spread, 0)[i])
        out["lambdas"][str(lam)] = row
    save_json(OUT, out)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
