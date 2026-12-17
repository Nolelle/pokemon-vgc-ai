"""Seat-swapped, search-free checkpoint tournament and input interventions."""

from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
from pathlib import Path
import json
import torch
from offline.v5_mechanism import Variant
from selfplay.train_v5_extended import ROOT, SEEDS, arena, settings, snapshot, digest, save_json

OUT = Path("runs/v5_followup")
STEPS = (100, 500, 1000, 1500)
MASKS = ("no_moves", "no_context", "off", "no_partner")
MATCHES = (
    [(a + str(n), "champ") for a in "CA" for n in STEPS]
    + [("C" + str(j), "C" + str(i)) for i, j in combinations(STEPS, 2)]
    + [("C1500", mode) for mode in MASKS]
)


def player(key, root, c):
    if key == "champ":
        return snapshot(root, "A", 0, c, "cpu")
    if key in MASKS:
        m = snapshot(root, "C", 1500000, c, "cpu")
        if key == "no_partner":
            m.base._encode_slot0_action = lambda board, a: torch.zeros_like(board.context)
            return m
        return Variant(m, key)
    return snapshot(root, key[0], int(key[1:]) * 1000, c, "cpu")


def run(job):
    torch.set_num_threads(1)
    seed, a, b = job
    root = ROOT / str(seed)
    c, _ = settings(seed)
    if c != json.loads((root / "plan.json").read_text()):
        raise ValueError("Training inputs changed")
    path = OUT / f"{seed}_{a}_{b}.json"
    identity = dict(seed=seed, match=[a, b], plan=digest(OUT / "plan.json"))
    if not path.exists():
        r = arena([player(k, root, c) for k in (a, b)], pairs=1024, seed=seed + 80000, batch=64)
        save_json(path, dict(identity=identity, result=r))
    saved = json.loads(path.read_text())
    if saved["identity"] != identity:
        raise ValueError("Wrong results")
    print(seed, a, b, saved["result"]["score"], flush=True)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    plan = OUT / "plan.json"
    jobs = [[s, a, b] for a, b in MATCHES for s in SEEDS]
    files = [Path(__file__), Path("offline/v5_mechanism.py")]
    for s in SEEDS:
        root = ROOT / str(s)
        files.extend(
            [root / "plan.json", *(root / a / f"policy_{n * 1000}.pt" for a in "AC" for n in STEPS)]
        )
    spec = dict(jobs=jobs, files={str(p): digest(p) for p in files})
    if plan.exists() and json.loads(plan.read_text()) != spec:
        raise ValueError("Inputs changed")
    save_json(plan, spec)
    with ProcessPoolExecutor(max_workers=6) as pool:
        list(pool.map(run, jobs))
