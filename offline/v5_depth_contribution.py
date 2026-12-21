"""Isolate the trained last two residual blocks at fixed earlier weights."""

from copy import deepcopy
import json
from pathlib import Path
from unittest.mock import patch

import torch

from offline.arena_v51 import _summary
from offline.v5_followup_report import summarize
from selfplay.v5_depth_resume import depth, setup

OUT = Path("runs/v5_depth_contribution")


def main():
    torch.set_num_threads(1)
    depth.base.readiness()
    OUT.mkdir(exist_ok=True)
    groups = []
    for seed in depth.base.SEEDS:
        _, plan, data = setup(seed)
        full, _, h = depth.load(seed, 8, plan, "cpu")
        assert len(h) == depth.N and h[-1]["games"] == 100000
        full.eval()
        control = deepcopy(full)
        norms = []
        for block in control.base.board.layers[6:]:
            for output in (block.self_attn.out_proj, block.linear2):
                norms.append(output.weight.norm().item())
                torch.nn.init.zeros_(output.weight)
                torch.nn.init.zeros_(output.bias)
        assert len(norms) == 4 and min(norms) > 0
        x = torch.randn(4, 13, 256, generator=torch.Generator().manual_seed(seed))
        for block in control.base.board.layers[6:]:
            torch.testing.assert_close(block(x), x, rtol=0, atol=0)
        path = OUT / f"{seed}.json"
        identity = dict(
            seed=seed + 4800000,
            checkpoint=depth.base.digest(depth.OUT / str(seed) / "8/latest.pt"),
            code=depth.base.digest(Path(__file__)),
            pool="expanded",
            norms=norms,
        )
        if not path.exists():
            with patch("offline.arena_v51.pools", return_value={"test": data["expanded"]}):
                r = depth.base.arena([full, control], pairs=2500, seed=identity["seed"], batch=64)
            r.pop("manifest")
            depth.base.save_json(path, dict(identity=identity, result=r))
        entry = json.loads(path.read_text())
        assert entry["identity"] == identity
        r = entry["result"]
        rosters = [depth.base.roster(t) for t, _ in data["expanded"]]
        assert len(r["results"]) == 2500 and r["seed"] == identity["seed"]
        assert all(r[k] == v for k, v in _summary(r["results"], rosters).items())
        groups.append(
            [
                (tuple(sorted(rosters[i] for i in row["teams"])), row["score"])
                for row in r["results"]
            ]
        )
        print(seed, r["score"], r["non_split_pairs"], norms, flush=True)
    print(summarize(groups))
    depth.base.save_json(OUT / "summary.json", summarize(groups))


if __name__ == "__main__":
    main()
