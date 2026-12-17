"""Repeat the early vs late C test on expanded rosters with fresh draws."""

from concurrent.futures import ProcessPoolExecutor
from unittest.mock import patch
from pathlib import Path
import json
import torch
from offline.v5_followup import ROOT, OUT, SEEDS, settings, arena, player, digest, save_json
from offline.v5_followup_report import summarize, roster, _summary

PAIRS = (("C100", "champ"), ("C1500", "champ"), ("C1500", "C100"))


def run(job):
    torch.set_num_threads(1)
    seed, a, b = job
    root = ROOT / str(seed)
    c, data = settings(seed)
    assert c == json.loads((root / "plan.json").read_text())
    path = OUT / f"expanded_{seed}_{a}_{b}.json"
    info = dict(
        match=[a, b],
        seed=seed,
        plan=digest(OUT / "plan.json"),
        script=digest(Path(__file__)),
        pool="expanded",
    )
    if not path.exists():
        with patch("offline.arena_v51.pools", return_value={"test": data["expanded"]}):
            r = arena([player(k, root, c) for k in (a, b)], pairs=1250, seed=seed + 81000, batch=64)
        r.pop("manifest")
        save_json(path, dict(info=info, result=r))
    entry = json.loads(path.read_text())
    assert entry["info"] == info
    r = entry["result"]
    rosters = [roster(t) for t, _ in data["expanded"]]
    rows = r["results"]
    assert len(rows) == 1250
    for k, v in _summary(rows, rosters).items():
        assert r[k] == v
    return [(tuple(sorted(rosters[i] for i in x["teams"])), x["score"]) for x in rows], [
        (x["teams"], x["preview"], x["simulator_seed"]) for x in rows
    ]


if __name__ == "__main__":
    with ProcessPoolExecutor(max_workers=3) as pool:
        results = list(pool.map(run, [(s, a, b) for s in SEEDS for a, b in PAIRS]))
    assert all(results[i][1] == results[i // 3 * 3][1] for i in range(6))
    for i, match in enumerate(PAIRS):
        print(match, summarize([results[i][0], results[i + 3][0]]))
    print(
        "gain",
        summarize(
            [
                [
                    (k, x - y)
                    for (k, x), (_, y) in zip(results[i + 1][0], results[i][0], strict=True)
                ]
                for i in (0, 3)
            ]
        ),
    )
