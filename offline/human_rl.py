"""Let the human-like model practise against V5 C while paying for drifting from people.

python -m offline.human_rl train NAME --weight 0.1 --games 40000 [--start human_v1]

Rollout workers play the current weights on the practice pool. Loss: clipped policy gain, value
loss, and `weight` times (KL from human_v1 on visited positions + surprise at real choices).
"""

from __future__ import annotations

import argparse
import json
import math
import time

import numpy as np
import torch
import torch.nn.functional as F

from offline import human_model as hm
from offline.human_accounts import OUT
from selfplay import trial_practice as tp
from selfplay.parallel_rollout import ParallelCollector
from selfplay.train_v5_big import build as build_v5
from selfplay.train_v5_campaign import atomic, readiness
from selfplay.v5_teacher import save_json

ANCHOR = "human_v1"
BATCH, STEPS = 400, 8
# Teaching from replays left the win forecast untrained, so its last layers catch up first.
WARM, RAMP = 10, 10
REPLAY_TURNS, REPLAY_PREVIEWS = 192, 64


def build():
    return hm.add_rating(build_v5())


def slots(model, q):
    """Masked log-probabilities of both slots, the second given the sampled first."""
    enc = model.encode_board(q["obs"])
    scores = torch.stack((model.slot0_logits(enc), model.slot1_logits(enc, q["actions"][:, 0])), 1)
    return hm.masked(scores, q["masks"]), enc


def kl(new, old):
    return (new.exp() * (new - old)).sum(-1)


def gain(lp, old, adv):
    ratio = (lp - old).exp()
    return -torch.minimum(adv * ratio, adv * ratio.clamp(0.8, 1.2)).mean()


def value_loss(model, enc, y):
    v, logit = model.value_from_context(enc.context)
    return v, F.binary_cross_entropy_with_logits(logit, (y + 1) / 2)


def warm(model, opt, rows, rng, device):
    """Fit only the win forecast's own layers to the results of these games."""
    obs, y = rows["obs"].to(device), rows["target"].to(device)
    total = []
    for _ in range(2):
        for idx in np.array_split(rng.permutation(len(obs) // 64 * 64), STEPS):
            idx = torch.from_numpy(idx[: len(idx) // 64 * 64]).to(device)
            _, loss = value_loss(model, model.encode_board(obs[idx]), y[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            total.append(loss.detach())
    return dict(value_loss=float(torch.stack(total).mean()), drift=0, preview_drift=0, people=0)


def update(model, anchor, opt, rows, preview, data, weight, rng, device):
    top = len(hm.BANDS)
    turns, starts = data.rows(0, (1, 2)), data.rows(0, (0,))
    keep = ("obs", "actions", "masks", "old_lp", "value", "target")
    parts = [torch.from_numpy(rng.permutation(len(x["obs"]))) for x in (rows, preview)]
    # Equal minibatches keep the number of shapes on Metal small.
    size = len(parts[0]) // STEPS // 64 * 64
    stats = []
    for j in range(STEPS):
        model.band = top
        q = {k: rows[k][parts[0][j * size : (j + 1) * size]].to(device) for k in keep}
        with torch.no_grad():
            goal, _ = slots(anchor, q)
        logs, enc = slots(model, q)
        lp = logs.gather(-1, q["actions"].unsqueeze(-1)).squeeze(-1).sum(1)
        if j == 0:
            torch.testing.assert_close(lp, q["old_lp"], atol=0.0005, rtol=0.0002)
        _, vl = value_loss(model, enc, q["target"])
        drift = kl(logs, goal).sum(1).mean()
        policy = gain(lp, q["old_lp"], q["target"] - q["value"])
        idx = parts[1].tensor_split(STEPS)[j]
        p = {k: preview[k][idx].to(device) for k in ("obs", "actions", "old_lp", "target")}
        enc = model.encode_board(p["obs"])
        v, pvl = value_loss(model, enc, p["target"])
        plogs = model.preview_logits(enc).float().log_softmax(-1)
        with torch.no_grad():
            pgoal = anchor.preview_logits(anchor.encode_board(p["obs"])).float().log_softmax(-1)
        plp = plogs.gather(-1, p["actions"].unsqueeze(-1)).squeeze(-1)
        pdrift = kl(plogs, pgoal).mean()
        ppolicy = gain(plp, p["old_lp"], p["target"] - v.detach())
        # Previews are one choice in about nine, and are weighted like it.
        share = len(idx) / size
        real = hm.surprise(
            model, data.batch(np.sort(rng.choice(turns, REPLAY_TURNS, False)), device)
        )
        first = hm.surprise(
            model, data.batch(np.sort(rng.choice(starts, REPLAY_PREVIEWS, False)), device)
        )
        people = (real["full_target"] + real["shown_target"]).mean() / 2
        loss = policy + 0.5 * vl + share * (ppolicy + 0.5 * pvl)
        loss = loss + weight * (drift + share * pdrift + people + share * first["preview"].mean())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        stats.append(torch.stack([x.detach() for x in (vl, drift, pdrift, people)]))
    model.band = top
    out = torch.stack(stats).mean(0).cpu().tolist()
    if not all(map(math.isfinite, out)):
        raise ValueError("Non-finite training statistics")
    return dict(zip(("value_loss", "drift", "preview_drift", "people"), out, strict=True))


def train(name, start, weight, games, seed, lr, workers, device="mps"):
    readiness()
    torch.set_num_threads(1)
    data = hm.Data("v1_labels.npz")
    model = hm.load(start, device).requires_grad_(True)
    anchor = hm.load(ANCHOR, device)
    foe = build().requires_grad_(False)
    foe.load_state_dict(tp.load(tp.PARENT, "cpu")[0].state_dict(), strict=False)
    foe.base.band_emb.weight.zero_()
    pool = json.loads((tp.CONTROL / "meta.json").read_text())["train"]
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01, fused=True)
    head = [p for k, p in model.named_parameters() if "value_head" in k]
    head_opt = torch.optim.AdamW(head, lr=1e-3, weight_decay=0.01, fused=True)
    rng, dev, history = np.random.default_rng(seed), data.rows(1), []
    near = dev[(data.rating[dev] >= hm.RANGE[0]) & (data.rating[dev] < hm.RANGE[1])]
    near = near[data.kind[near] == 1]
    with ParallelCollector(build, pool, workers, nice=5) as play:
        play.set_opponent(foe)
        for i in range(games // BATCH):
            begin = time.monotonic()
            rows, preview = play.collect(model, BATCH, seed + i, league=True)
            if i < WARM:
                stats = warm(model, head_opt, rows, rng, device)
            else:
                for g in opt.param_groups:
                    g["lr"] = lr * min(1, (i - WARM + 1) / RAMP)
                stats = update(model, anchor, opt, rows, preview, data, weight, rng, device)
            stats.update(
                games=(i + 1) * BATCH,
                score=float((preview["target"].mean() + 1) / 2),
                seconds=time.monotonic() - begin,
            )
            history.append(stats)
            if (i + 1) % 10 and (i + 1) * BATCH != games:
                continue
            seen = hm.score(model, data, near, device)
            stats["dev_shown"] = float(np.nanmean(seen["shown"][near]))
            model.band = len(hm.BANDS)
            part = history[-10:]
            mean = {
                k: round(float(np.mean([h[k] for h in part])), 4)
                for k in ("score", "drift", "preview_drift", "people", "value_loss", "seconds")
            }
            print(name, stats["games"], json.dumps(mean), round(stats["dev_shown"], 4), flush=True)
            state = dict(
                model=model.state_dict(), games=stats["games"], weight=weight, seed=seed, lr=lr
            )
            atomic(state, OUT / f"{name}.pt")
            save_json(OUT / f"{name}.json", history)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("what", choices=("train",))
    p.add_argument("name")
    p.add_argument("--start", default=ANCHOR)
    p.add_argument("--weight", type=float, required=True)
    p.add_argument("--games", type=int, default=40_000)
    p.add_argument("--seed", type=int, default=110_000_000)
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    if (OUT / f"{a.name}.pt").exists():
        raise SystemExit("That name is taken")
    train(a.name, a.start, a.weight, a.games, a.seed, a.lr, a.workers)


if __name__ == "__main__":
    main()
