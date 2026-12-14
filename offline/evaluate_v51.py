"""Evaluate frozen-board V5.1 adjustments and paired direct play."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from offline.arena_v51 import arena
from offline.evaluate_md_waves import CHAMP, digest
from offline.order_readout import Examples, score_subset
from selfplay.train_v51 import dataset, SEEDS
from selfplay.v51_data import ROOT, OLD, load, features, readiness
from vgc.rl.context_head import ARMS, MoveHead, evidence
from vgc.rl.rust_policy import load_rust_policy


class Player:
    def __init__(self, model, head=None):
        self.model = model
        self.head = head

    def encode_board(self, x):
        if self.head is None:
            return self.model.encode_board(x[:, :1208]), 0
        enc, r = features(self.model, x)
        return enc, self.head(r)

    def slot0_logits(self, pair):
        enc, delta = pair
        if self.head is None:
            return self.model.slot0_logits(enc)
        return self.model.base.slot0_logits(enc) + delta[:, 0]

    def slot1_logits(self, pair, a0):
        enc, delta = pair
        if self.head is None:
            return self.model.slot1_logits(enc, a0)
        return self.model.base.slot1_logits(enc, a0) + delta[:, 1]


def evaluate(heads, r):
    valid = (r["side"][:, None, None] == 0) & (r["labels"] >= 0)
    ids = valid.nonzero()[:, 0]
    y = r["labels"][valid]
    group = Examples({}, None, None, y, r["game"][ids], 1024)
    predictions = {}
    latest = r["legacy"].ne(0).any(-1)
    current = r["context"][..., 0, :].ne(0).any(-1)
    changed = (r["legacy"] != r["context"][..., 0, :]).any(-1)
    available = (latest | current)[valid]
    results = {}
    can_change = (r["masks"].sum(-1) > 1).any(1)
    comparable = can_change & (latest | current).flatten(1).any(1)
    empty = dict(r, legacy=torch.zeros_like(r["legacy"]), context=torch.zeros_like(r["context"]))
    for (arm, seed), head in heads.items():
        if seed == SEEDS[0]:
            predictions[arm] = (r["order"] + evidence(r, arm)[..., 0, :] @ head.weights)[
                valid
            ].sigmoid()

        def logits(rows):
            return (
                rows["logits"]
                + torch.cat(
                    [
                        head({k: v[i : i + 512] for k, v in rows.items()})
                        for i in range(0, len(rows["game"]), 512)
                    ]
                )
            ).masked_fill(~rows["masks"], -torch.inf)

        a = logits(r)
        b = logits(empty)
        flips = (a.argmax(-1) != b.argmax(-1)).any(1)
        tv = (a.softmax(-1) - b.softmax(-1)).abs().sum(-1).amax(-1) / 2
        if arm == "masked" and tv.any():
            raise ValueError("Masked policy changed")
        if tv[~evidence(r, arm).ne(0).flatten(1).any(1)].any():
            raise ValueError("Influence without history")
        results[f"{arm}_{seed}"] = dict(
            choices=int(comparable.sum()),
            changed=int(flips[comparable].sum()),
            mean_tv=float(tv[comparable].mean()),
            changed_all=int(flips.sum()),
        )
    return dict(
        sensitivity=results,
        **{
            k: score_subset(group, predictions, m)
            for k, m in [
                ("available", available),
                ("none", ~available),
                ("different", changed[valid]),
                ("matched", available & ~changed[valid]),
            ]
        },
    )


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--arena", action="store_true")
    args = p.parse_args()
    readiness()
    torch.set_num_threads(1)
    model, sha = load(OLD, "C", 8192)
    heads = {}
    fingerprints = {}
    common = None
    for seed in SEEDS:
        for arm in ARMS:
            path = ROOT / "fits" / f"{arm}_{seed}.pt"
            state = torch.load(path, map_location="cpu", weights_only=True)
            info = state["info"]
            if (
                info["arm"],
                info["seed"],
                info["checkpoint"],
                info["settings"],
                info["source"],
                info["head"],
            ) != (
                arm,
                seed,
                sha,
                digest(ROOT / "data.json"),
                digest(Path("selfplay/train_v51.py")),
                digest(Path("src/vgc/rl/context_head.py")),
            ):
                raise ValueError(path)
            if common is None:
                common = info["training"]
                if len(common) != 128 or any(
                    digest(ROOT / name) != h for name, h in common.items()
                ):
                    raise ValueError("Training data mismatch")
            elif common != info["training"]:
                raise ValueError("Unmatched experience")
            head = MoveHead(model.base.move_meta, arm, torch.zeros(2))
            head.load_state_dict(state["head"])
            heads[arm, seed] = head.eval()
            fingerprints[arm + str(seed)] = digest(path)
    spec = dict(checkpoints=fingerprints, source=digest(Path(__file__)))
    if not args.arena:
        r, hashes = dataset("dev")
        report = dict(spec, development=hashes, **evaluate(heads, r))
        (ROOT / "evaluation.json").write_text(json.dumps(report, indent=2, allow_nan=False))
        print(report["sensitivity"], report["available"], flush=True)
        return
    players = {k: Player(model, h) for k, h in heads.items()}
    champ = Player(load_rust_policy(CHAMP).eval())
    program = [("context", "champion", SEEDS[0]), ("context", "latest", SEEDS[0])]
    program.extend((arm, "masked", seed) for seed in SEEDS for arm in ("context", "latest"))
    for arm, opponent, seed in program:
        path = ROOT / f"arena_{arm}_{opponent}_{seed}.json"
        if path.exists():
            saved = json.loads(path.read_text())
            if saved["spec"] != spec or saved["source"] != digest(Path("offline/arena_v51.py")):
                raise ValueError("Existing arena identity differs")
            continue
        rival = champ if opponent == "champion" else players[opponent, seed]
        out = arena((players[arm, seed], rival), pairs=256, seed=12156000 + (seed - SEEDS[0]))
        path.write_text(
            json.dumps(dict(out, spec=spec, arm=arm, opponent=opponent, fit=seed), allow_nan=False)
        )
        print(path.name, out["score"], out["approx_ci95"], flush=True)


if __name__ == "__main__":
    main()
