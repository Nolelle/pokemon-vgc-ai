"""Independent student comparison with identical team previews and seat-swapped draws."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

import torch
from offline import arena_v51 as arena
from selfplay.v5_combined_teacher import OUT, setup, mid, t

MATCHES = (("student", "parent"), ("student", "control"), ("control", "parent"))
PAIRS = 10000
SEED = 102260000


def evaluate(match, verify=False):
    torch.set_num_threads(1)
    _, plan = setup()
    training = json.loads((OUT / "training.json").read_text())
    if training["plan"] != {**plan, "labels": training["plan"]["labels"]}:
        raise ValueError("Training inputs changed")
    for path, sha in training["plan"]["labels"].items():
        if t.digest(path) != sha:
            raise ValueError("Training labels changed")
    _, pool = t.load_pools()
    paths = {"parent": mid.CHECKPOINT, "student": OUT / "student.pt", "control": OUT / "control.pt"}
    for name in ("student", "control"):
        if t.digest(paths[name]) != training["stats"][name]["sha256"]:
            raise ValueError("Checkpoint drift")
    identity = dict(
        match=list(match),
        pool=t.json_digest(pool),
        pairs=PAIRS,
        seed=SEED,
        models=[t.digest(paths[k]) for k in match],
        arena=t.digest(Path(arena.__file__)),
        preview=t.digest(arena.CHAMP),
    )
    target = OUT / ("_vs_".join(match) + ".json")
    if not verify and not target.exists():
        players = [
            t.load_live_rust_policy(paths[k], device="cpu", auto_expand_dex=False).eval()
            for k in match
        ]
        with patch.object(arena, "pools", return_value={"test": pool}):
            result = arena.arena(players, pairs=PAIRS, seed=SEED, batch=64)
        result.pop("manifest")
        t.save_json(target, dict(identity=identity, result=result))
    record = json.loads(target.read_text())
    result = record["result"]
    rows = result["results"]
    if (
        record["identity"] != identity
        or len(rows) != PAIRS
        or result["seed"] != SEED
        or any(row["pair"] != i or len(row["winners"]) != 2 for i, row in enumerate(rows))
    ):
        raise ValueError("Schedule drift")
    stats = arena._summary(rows, [t.roster(team) for team, _ in pool])
    if any(result[k] != v for k, v in stats.items()):
        raise ValueError("Invalid seat scores")
    print(match, stats, flush=True)
    return stats, [(r["teams"], r["simulator_seed"], r["preview"]) for r in rows]


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--match", type=int, choices=range(3))
    a = p.parse_args()
    if a.match is not None:
        evaluate(MATCHES[a.match])
    else:
        summary = {}
        ref = None
        for match in MATCHES:
            stats, schedule = evaluate(match, verify=True)
            if ref is not None and ref != schedule:
                raise ValueError("Mismatched draws across comparisons")
            ref = schedule
            summary["_vs_".join(match)] = stats
        t.save_json(OUT / "evaluation.json", summary)
