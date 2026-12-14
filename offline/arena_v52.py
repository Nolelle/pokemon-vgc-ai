"""Apply a V5.2 comparison only to a close pair of legal moves in the V5.1 policy."""

from __future__ import annotations

import json
from pathlib import Path

import torch

from offline.arena_v51 import arena
from offline.evaluate_md_waves import CHAMP, digest
from offline.evaluate_v51 import Player
from offline.v52_audit import ROOT, OLD, actor, load, readiness
from selfplay.train_v52 import SEEDS
from selfplay.v51_data import features
from vgc.rl.context_head import MoveHead
from vgc.rl.rust_policy import load_rust_policy


def rerank(logits, legal, estimates, evidence):
    # Swap only the two existing scores. Preserve total probability assigned
    # to the pair and leave all other scores (including switches) intact.
    top, ids = logits.masked_fill(~legal, -torch.inf).topk(2)
    values = estimates.gather(1, ids)
    eligible = (top[:, 0] - top[:, 1] <= 0.5) & (ids < 40).all(1) & evidence
    change = eligible & (values[:, 1] > values[:, 0])
    swapped = logits.scatter(1, ids, top.flip(1))
    return torch.where(change[:, None], swapped, logits), eligible, change


class Challenger(Player):
    def __init__(self, model, previous, heads):
        super().__init__(model, previous)
        self.heads = heads
        self.counts = [0, 0, 0]

    def encode_board(self, x):
        enc, r = features(self.model, x)
        estimates = torch.stack([h(r) for h in self.heads]).mean(0)
        available = r["context"][:, :, :, 0, :].ne(0).any(-1).any(-1)
        return enc, self.head(r), estimates, available

    def slot0_logits(self, pair):
        return super().slot0_logits(pair[:2])

    def slot1_logits(self, pair, a0):
        return super().slot1_logits(pair[:2], a0)

    def rerank(self, pair, slot, logits, legal):
        result, eligible, changed = rerank(logits, legal, pair[2][:, slot], pair[3][:, slot])
        self.counts[0] += len(logits)
        self.counts[1] += int(eligible.sum())
        self.counts[2] += int(changed.sum())
        return result


def challenger(model, previous, sha, arm):
    heads = []
    for seed in SEEDS:
        saved = torch.load(ROOT / f"{arm}_{seed}.pt", map_location="cpu", weights_only=True)
        spec = saved["spec"]
        if spec != dict(
            seed=seed,
            arm=arm,
            base=sha,
            train=digest(ROOT / "train_pairs.pt"),
            source=digest(Path("selfplay/train_v52.py")),
            head=digest(Path("src/vgc/rl/context_head.py")),
        ):
            raise ValueError("Different comparison head")
        head = MoveHead(model.base.move_meta, arm, previous.weights)
        head.load_state_dict(saved["state"])
        heads.append(head.eval())
    return Challenger(model, previous, heads)


@torch.no_grad()
def main():
    readiness()
    torch.set_num_threads(1)
    model, sha = load(OLD, "C", 8192)
    prev = actor(model, 5101)
    player = challenger(model, prev, sha, "context")
    rivals = dict(
        v51=Player(model, prev),
        champion=Player(load_rust_policy(CHAMP).eval()),
        masked=challenger(model, prev, sha, "masked"),
    )
    for seed in (12177000, 12178000):
        for name, rival in rivals.items():
            path = ROOT / f"arena_{name}_{seed}.json"
            spec = dict(
                source=digest(Path(__file__)),
                arena=digest(Path("offline/arena_v51.py")),
                checkpoint=sha,
                previous=digest(Path("runs/v51_mac/fits/context_5101.pt")),
                heads={
                    f"{arm}_{s}": digest(ROOT / f"{arm}_{s}.pt")
                    for arm in ("context", "masked")
                    for s in SEEDS
                },
            )
            if path.exists():
                if json.loads(path.read_text())["spec"] != spec:
                    raise ValueError(path)
                continue
            player.counts = [0, 0, 0]
            result = arena((player, rival), pairs=256, seed=seed)
            result.update(spec=spec, counts=player.counts, rival=name)
            path.write_text(json.dumps(result, allow_nan=False))
            print(
                name,
                seed,
                result["wins"],
                result["losses"],
                result["score"],
                result["approx_ci95"],
                player.counts,
                flush=True,
            )


if __name__ == "__main__":
    main()
