"""Shared frozen-policy experience for the V5.1 offline experiment."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pikapro
import torch

from offline.evaluate_md_waves import digest
from offline.order_diagnosis import ROOT as OLD, load
from offline.order_readout import _ROOM
from offline.order_skip_probe import relative_order
from selfplay.order_rollouts import _projected_log, _forced_pairs, _sample, _finished_labels
from selfplay.v5_rollouts import pools, readiness, roster
from vgc.rl.context_order import ContextOrder
from vgc.rl.order_policy import prior_order
from vgc.rl.rust_search import _choice_str_from_slots, _factored_mask_for_battle

ROOT = Path("runs/v51_mac")
SCHEDULE = {"train": (12160000, 128), "dev": (12162000, 16)}


def features(model, x):
    # Give all three fits the same frozen board without any historical input.
    board = x[:, :1425].clone()
    board[:, 1208:] = 0
    enc = model.encode_board(board)
    old = relative_order(prior_order(x[:, :1425]), x[:, _ROOM, None, None].bool())
    context = x[:, 1425:].reshape(-1, 2, 2, 3, 2)
    return enc, dict(
        order=model.order_logits(enc),
        legacy=old,
        context=context,
        moves=torch.stack((enc.active0_mvs, enc.active1_mvs), 1),
        matchup=torch.stack((enc.active0_matchup, enc.active1_matchup), 1),
        wind=x[:, 1143],
    )


@torch.no_grad()
def collect(model, pool, seed, device):
    rng = np.random.default_rng(seed)
    gen = torch.Generator().manual_seed(seed)
    teams, weights = zip(*pool, strict=True)
    games = []
    for _ in range(64):
        a, b = rng.choice(len(teams), 2, replace=False, p=np.array(weights) / sum(weights))
        games.append(
            pikapro.Battle(
                "championsvgc",
                [teams[a], teams[b]],
                seed=rng.integers(1, 65536, 4).tolist(),
                players=["p1", "p2"],
                log=True,
            )
        )
    base = model.base
    space = games[0].space
    prev = torch.from_numpy(np.stack([b.encode_rich(s) for b in games for s in range(2)])).to(
        device
    )
    logits = base.preview_logits(base.encode_board(prev))
    picks = torch.multinomial(logits.cpu().softmax(1), 1, generator=gen).reshape(-1, 2)
    for b, pair in zip(games, picks, strict=True):
        for s, order in enumerate(pair):
            b.submit(s, str(space.decode(space.joint_size + int(order))))
    seen = defaultdict(list)
    trackers = defaultdict(ContextOrder)
    cutoffs = defaultdict(list)
    chunks = []
    n = 0
    for _ in range(100):
        jobs = []
        for g, b in enumerate(games):
            if b.over:
                continue
            for s in range(2):
                k = g, s
                kind = b.request_kind(s)
                if kind not in ("move", "force_switch", "wait"):
                    raise ValueError(kind)
                lines = _projected_log(b, s, seen[k])
                trackers[k].observe(lines[len(seen[k]) :])
                seen[k] = lines
                cutoffs[k].append((len(lines), n + len(jobs) if kind == "move" else None))
                if kind == "wait":
                    continue
                obs = b.encode_rich(s)
                mask, ms, mapping = _factored_mask_for_battle(b, s, space, obs)
                pairs = None
                if kind == "force_switch":
                    pairs = _forced_pairs(b, s, space, mask, mapping)
                    mask[: space.slot_size] = False
                    mask[list(pairs)] = True
                jobs.append((g, s, trackers[k].encode(obs, s), mask, ms, mapping, pairs))
        if not jobs:
            break
        x = torch.from_numpy(np.stack([j[2] for j in jobs])).to(device)
        enc, data = features(model, x)
        masks = np.stack([j[3] for j in jobs])
        m0 = torch.from_numpy(masks[:, : space.slot_size])
        l0 = base.slot0_logits(enc).cpu()
        a0, lp0 = _sample(l0, m0, gen)
        m1 = torch.from_numpy(
            space.pair_mask(masks, np.array([j[4] for j in jobs], dtype=np.uint8), a0.numpy())
        )
        for i, j in enumerate(jobs):
            if j[6] is not None:
                m1[i] = torch.from_numpy(j[6][int(a0[i])])
        l1 = base.slot1_logits(enc, a0.to(device)).cpu()
        a1, lp1 = _sample(l1, m1, gen)
        data.update(
            game=torch.tensor([j[0] for j in jobs]),
            side=torch.tensor([j[1] for j in jobs]),
            value=base.value_from_context(enc.context)[0],
            masks=torch.stack((m0, m1), 1),
            logits=torch.stack((l0, l1), 1),
            actions=torch.stack((a0, a1), 1),
            old_lp=lp0 + lp1,
        )
        chunks.append({k: v.cpu() for k, v in data.items()})
        n += len(jobs)
        for i, (g, s, _, _, _, mapping, _) in enumerate(jobs):
            games[g].submit(s, _choice_str_from_slots(int(a0[i]), int(a1[i]), space, mapping))
    if not all(b.over for b in games):
        raise ValueError("Unfinished battle")
    rows = {k: torch.cat([c[k] for c in chunks]) for k in chunks[0]}
    rows["labels"] = torch.from_numpy(_finished_labels(games, seen, cutoffs, n))
    rows["target"] = torch.tensor(
        [
            0.0 if games[g].winner is None else 1.0 if games[g].winner == s else -1.0
            for g, s in zip(rows["game"].tolist(), rows["side"].tolist(), strict=True)
        ]
    )
    if not rows["masks"].gather(-1, rows["actions"].unsqueeze(-1)).all():
        raise ValueError("Illegal action")
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--device", choices=["cpu", "mps"], default="mps")
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    readiness()
    torch.set_num_threads(1)
    model, sha = load(OLD, "C", 8192)
    model.to(args.device).eval()
    data = pools()
    if {roster(t) for t, _ in data["train"]} & {roster(t) for t, _ in data["test"]}:
        raise ValueError("Roster overlap")
    ROOT.mkdir(exist_ok=True)
    sources = [
        Path(__file__),
        Path("src/vgc/rl/context_order.py"),
        Path("selfplay/order_rollouts.py"),
        Path("offline/order_skip_probe.py"),
        Path("src/vgc/rl/public_history.py"),
    ]
    spec = dict(
        checkpoint=sha,
        source={p.name: digest(p) for p in sources},
        device=args.device,
        pools=hashlib.sha256(json.dumps(data).encode()).hexdigest(),
        schedule=SCHEDULE,
    )
    settings = ROOT / "data.json"
    text = json.dumps(spec, indent=2)
    if settings.exists() and settings.read_text() != text:
        raise ValueError("Data generation settings changed")
    settings.write_text(text)
    for split, (seed, count) in SCHEDULE.items():
        for i in range(count):
            path = ROOT / f"{split}_{i:03}.pt"
            if path.exists():
                continue
            start = time.monotonic()
            rows = collect(
                model, data["test" if split == "dev" else "train"], seed + i, args.device
            )
            tmp = path.with_suffix(".tmp")
            torch.save(rows, tmp)
            tmp.replace(path)
            print(
                split,
                64 * (i + 1),
                len(rows["game"]),
                round(time.monotonic() - start, 2),
                flush=True,
            )
            if args.smoke:
                return


if __name__ == "__main__":
    main()
