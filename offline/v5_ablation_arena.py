"""Frozen interventions. Use one fixed paired schedule per panel and log every result."""

import json
import copy
from pathlib import Path
import torch

from offline.arena_v51 import arena
from offline.v5_mechanism import load, Variant, OUT
from selfplay.train_v5_campaign import digest
from selfplay.train_v5_history_rate import CONTROL, ROOT

# The first two panels localize the effect. The last uses fresh teams draws
# at a different checkpoint with no change to the interventions.
PANELS = [
    (
        "high",
        1000000,
        12552001,
        512,
        [
            ("no_moves", "full"),
            ("moves_only", "full"),
            ("no_moves", "off"),
            ("no_eligible", "full"),
            ("no_attempt", "full"),
            ("no_own", "full"),
            ("no_foe", "full"),
            ("tenth", "full"),
            ("tenth", "no_moves"),
            ("no_moves", "v4"),
            ("off", "v4"),
        ],
    ),
    (
        "low",
        500000,
        12552002,
        512,
        [("no_moves", "full"), ("no_moves", "v4"), ("off", "full"), ("no_context", "full")],
    ),
    (
        "high",
        500000,
        12552003,
        1024,
        [("no_moves", "full"), ("moves_only", "full"), ("no_moves", "v4"), ("tenth", "full")],
    ),
    ("low", 600000, 12552004, 1024, [("no_moves", "full"), ("no_moves", "v4")]),
]


def main():
    torch.set_num_threads(1)
    dest = OUT / "arena"
    dest.mkdir(exist_ok=True, parents=True)
    plan = dict(
        panels=PANELS,
        source={
            str(p): digest(p)
            for p in [Path(__file__), Path("offline/v5_mechanism.py"), Path("offline/arena_v51.py")]
        },
    )
    spec = dest / "plan.json"
    encoded = json.dumps(plan, indent=2)
    if spec.exists() and spec.read_text() != encoded:
        raise ValueError("Plan changed")
    spec.write_text(encoded)
    for key, n, seed, pairs, comparisons in PANELS:
        prefix = f"{key}_{n}"
        model = load(key, n)
        players = {"full": model, "v4": load("v4", n)}
        weak = copy.deepcopy(model)
        weak.history_proj.weight[:, : 2 * model.base.width].mul_(0.1)
        players["tenth"] = weak
        for mode in (
            "off",
            "no_moves",
            "moves_only",
            "no_eligible",
            "no_attempt",
            "no_own",
            "no_foe",
            "no_context",
        ):
            players[mode] = Variant(model, mode)
        ids = [
            digest((ROOT if key == "low" else CONTROL) / "v5" / f"policy_{n}.pt"),
            digest(CONTROL / "v4" / f"policy_{n}.pt"),
        ]
        reference = None
        for a, b in comparisons:
            path = dest / f"{prefix}_{a}_vs_{b}.json"
            if path.exists():
                r = json.loads(path.read_text())
            else:
                r = arena([players[a], players[b]], pairs=pairs, seed=seed, batch=64)
                r.update(checkpoints=ids, plan=digest(spec))
                tmp = path.with_suffix(".tmp")
                tmp.write_text(json.dumps(r, allow_nan=False))
                tmp.replace(path)
            if (r["seed"], r["pairs"], r["checkpoints"], r["plan"]) != (
                seed,
                pairs,
                ids,
                digest(spec),
            ):
                raise ValueError("Wrong dataset")
            schedule = [
                (x["pair"], x["teams"], x["preview"], x["simulator_seed"]) for x in r["results"]
            ]
            if len(schedule) != pairs or (reference is not None and reference != schedule):
                raise ValueError("Unmatched games")
            reference = schedule
            print(
                prefix,
                a,
                b,
                r["wins"],
                r["losses"],
                round(r["score"], 4),
                [round(x, 4) for x in r["approx_ci95"]],
                flush=True,
            )


if __name__ == "__main__":
    main()
