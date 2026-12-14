"""Recover illustrative first-turn event traces for the paired audit."""

import json
import numpy as np
import torch
from offline.v53_audit import ROOT, build, collect, pools, replay


def main():
    torch.set_num_threads(1)
    pool = pools()["test"]
    seed = 12185000
    folder = ROOT / f"audit_{seed}"
    rows = json.loads((folder / "plan.json").read_text())["rows"]
    r, pv = collect(build("v4", "cpu")[0], pool, 256, seed, "cpu")
    roots = replay(pool, seed, r, pv, {row["row"] for row in rows})
    seeds = np.random.default_rng(seed + 2000).integers(1, 65536, (len(rows), 32, 4))
    traces = {}
    for i, row in enumerate(rows):
        game, side, reply = roots[row["row"]]
        seat = f"p{side + 1}"
        before = game.log(seat)
        entry = {"previous": before}
        for key in ["full", "erased"]:
            branch = game.fork(seed=seeds[i, 0].tolist())
            for s in range(2):
                wire = row[key] if s == side else reply
                if wire is not None:
                    branch.submit(s, wire)
            entry[key] = branch.log(seat)[len(before) :]
        traces[row["row"]] = entry
    (folder / "traces.json").write_text(json.dumps(traces, indent=2))


if __name__ == "__main__":
    main()
