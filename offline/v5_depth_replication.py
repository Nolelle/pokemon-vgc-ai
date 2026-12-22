"""Repeat 8 vs 6 with fresh draws. Preserve the prior report and final team holdout."""

import json
from pathlib import Path
from unittest.mock import patch

import torch

from offline.arena_v51 import _summary
from offline.v5_followup_report import summarize
from selfplay.v5_depth_resume import setup, depth

OUT = Path("runs/v5_depth_replication")
PAIRS = 5000


def main():
    torch.set_num_threads(1)
    depth.base.readiness()
    OUT.mkdir(exist_ok=True)
    original, fresh = [], []
    seen = set()
    for seed in depth.base.SEEDS:
        _, plan, data = setup(seed)
        directory = depth.OUT / str(seed)
        players = []
        hashes = {}
        for layers in (8, 6):
            model, _, history = depth.load(seed, layers, plan, "cpu")
            assert len(history) == depth.N and history[-1]["games"] == 100000
            players.append(model.eval())
            hashes[str(layers)] = depth.base.digest(directory / str(layers) / "latest.pt")
        old = json.loads((directory / "8_vs_6.json").read_text())
        assert old["plan"] == plan and old["match"] == ["8", "6"] and old["pool"] == "expanded"
        rosters = [depth.base.roster(t) for t, _ in data["expanded"]]
        trial = seed + 4700000
        path = OUT / f"{seed}.json"
        if not path.exists():
            with patch("offline.arena_v51.pools", return_value={"test": data["expanded"]}):
                result = depth.base.arena(players, pairs=PAIRS, seed=trial, batch=64)
            result.pop("manifest")
            depth.base.save_json(
                path, dict(plan=plan, hashes=hashes, pool="expanded", result=result)
            )
        new = json.loads(path.read_text())
        assert new["plan"] == plan and new["hashes"] == hashes and new["pool"] == "expanded"
        for group, entry, count, expected in (
            (original, old, 2500, seed + 89000),
            (fresh, new, PAIRS, trial),
        ):
            r = entry["result"]
            rows = r["results"]
            assert len(rows) == count and r["seed"] == expected
            assert all(r[k] == v for k, v in _summary(rows, rosters).items())
            scores = []
            for row in rows:
                key = tuple(row["simulator_seed"])
                assert key not in seen
                seen.add(key)
                scores.append((tuple(sorted(rosters[i] for i in row["teams"])), row["score"]))
            group.append(scores)
            print(seed, expected, r["score"], r["non_split_pairs"], flush=True)
    combined = [a + b for a, b in zip(original, fresh, strict=True)]
    result = {
        k: summarize(g)
        for k, g in (("original", original), ("fresh", fresh), ("combined", combined))
    }
    depth.base.save_json(OUT / "summary.json", result)
    print(result)


if __name__ == "__main__":
    main()
