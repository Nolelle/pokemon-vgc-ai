"""Matched 4 vs 6 draws across all public move decisions, serial recorded deadlines."""

import json
from collections import defaultdict
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from offline import md_clock_trial as clock
from offline.evaluate_md_waves import CHAMP, digest

OTHER = 19102
REF = Path("runs/md_decisions.jsonl")


def summarize(streams):
    keys = None
    for stream in streams.values():
        if stream["summary"]["overruns"] or stream["summary"]["trimmed"]:
            raise ValueError("Clock affected sample budget")
        ids = [(r["tag"], r["seq"], r["turn"]) for r in stream["rows"]]
        if len(set(ids)) != len(ids) or (keys is not None and keys != ids):
            raise ValueError("Unequal replay positions")
        keys = ids
    report = {}
    for name, limit in (("all", 1000), ("opening", 3)):
        groups = defaultdict(list)
        for i, (tag, _, turn) in enumerate(keys):
            if turn <= limit:
                groups[tag].append(
                    [
                        int(
                            streams[n, 1000]["rows"][i]["preferred"]
                            != streams[n, OTHER]["rows"][i]["preferred"]
                        )
                        for n in (4, 6)
                    ]
                )
        totals = np.vstack(list(groups.values()))
        diff = np.stack([np.mean(rows, axis=0) for rows in groups.values()])
        delta = diff[:, 1] - diff[:, 0]
        half = 1.96 * delta.std(ddof=1) / np.sqrt(len(delta))
        report[name] = dict(
            games=len(groups),
            decisions=len(totals),
            four=int(totals[:, 0].sum()),
            six=int(totals[:, 1].sum()),
            only_four=int((totals[:, 0] > totals[:, 1]).sum()),
            only_six=int((totals[:, 1] > totals[:, 0]).sum()),
            game_delta=delta.mean(),
            approx_ci95=[delta.mean() - half, delta.mean() + half],
        )
    return report


def main():
    torch.set_num_threads(1)
    policy = clock.audit.load_rust_policy(CHAMP)
    original = clock.audit.search.search_public_rust
    data = {}
    for n, seed in ((4, 1000), (4, OTHER), (6, 1000), (6, OTHER)):
        path = clock.ROOT / (
            "clock_champion.json" if (n, seed) == (4, 1000) else f"clock_{n}_{seed}.json"
        )
        spec = dict(seeds=n, seed=seed, source=digest(Path(__file__)))
        if not path.exists():
            if (n, seed) == (4, 1000):
                raise ValueError("First run the serial champion trial")

            def search(*a, **kw):
                return original(*a, **(kw | dict(seeds=n, seed=seed)))

            with patch.object(clock.audit.search, "search_public_rust", search):
                trial = clock.trial(REF, policy, "champion", None)
            with path.open("x") as f:
                json.dump(dict(**trial, simulation=spec), f, indent=2)
        r = json.loads(path.read_text())
        if (
            r["audit"] != digest(REF)
            or r["runner"] != digest(Path(clock.__file__))
            or len(r["rows"]) != 591
            or r["variant"] != "champion"
            or ((n, seed) != (4, 1000) and r["simulation"] != spec)
        ):
            raise ValueError("Unmatched settings or missing results")
        data[n, seed] = r
        print(spec, r["summary"], flush=True)
    results = summarize(data)
    (clock.ROOT / "full_stability.json").write_text(json.dumps(results, indent=2))
    print(results)


if __name__ == "__main__":
    main()
