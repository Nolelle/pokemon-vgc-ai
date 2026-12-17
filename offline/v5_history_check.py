"""Frozen V5 campaign ablations on a separate paired development schedule."""

import argparse
import json
from pathlib import Path

import torch

from offline.arena_v51 import arena
from selfplay.train_v5_campaign import config, pools, snapshot
from vgc.rl.public_history import V5_OBS_SIZE
from vgc.rl.rust_policy import RICH_OBS_SIZE


class Masked:
    def __init__(self, model, section):
        self.model = model
        self.section = section
        self.slot0_logits = model.slot0_logits
        self.slot1_logits = model.slot1_logits

    def encode_board(self, obs):
        x = obs.clone()
        x[:, self.section] = 0
        return self.model.encode_board(x)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("runs/v5_campaign_long"))
    parser.add_argument("--games", type=int, default=100000)
    args = parser.parse_args()
    torch.set_num_threads(1)
    path = args.root / "meta.json"
    data = pools()
    data["train"] = json.loads(path.read_text())["train"]
    c = config(data, path, "mps")
    full = snapshot(args.root, "v5", args.games, c, "cpu")
    v4 = snapshot(args.root, "v4", args.games, c, "cpu")
    hidden = Masked(full, slice(RICH_OBS_SIZE, V5_OBS_SIZE))
    order_hidden = Masked(full, slice(V5_OBS_SIZE, None))
    reports = {}
    for name, a, b in [
        ("full_vs_v4", full, v4),
        ("full_vs_hidden", full, hidden),
        ("hidden_vs_v4", hidden, v4),
        ("full_vs_order_hidden", full, order_hidden),
    ]:
        result = arena([a, b], pairs=512, seed=12250000 + args.games // 1000)
        print(name, result["score"], result["approx_ci95"], flush=True)
        reports[name] = result
    (args.root / f"history_check_{args.games}.json").write_text(
        json.dumps(dict(config=c, comparisons=reports), allow_nan=False)
    )


if __name__ == "__main__":
    main()
