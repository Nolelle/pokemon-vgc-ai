"""Apply a frozen human-proxy model to already captured fixed-column public matrices."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from offline.v5_blend import load_results
from offline.v5_human import OUT, adjusted_prior
from offline.v5_midgame_priors import solve_saved
from offline.v5_scoring import OUT as SCORING, SEEDS, measure
from selfplay.v5_teacher import digest, save_json


def decisions(root, model):
    original = root["searches"]["incumbent"]
    base = solve_saved(root, "incumbent")
    if base["choice"] != original["choice"] or base["value"] != original["value"]:
        raise ValueError("Incumbent solver reconstruction drift")
    np.testing.assert_array_equal(base["probabilities"], original["probabilities"])
    selected = dict(raw=root["raw"], incumbent=base["choice"])
    for name, coefficients in model.items():
        # Delegate the unchanged saved-matrix solver and action mapping to the
        # previously verified scoring-only prior intervention.
        with patch(
            "offline.v5_midgame_priors.adjusted_prior",
            side_effect=lambda world, forecasts, _: adjusted_prior(world, forecasts, coefficients),
        ):
            result = solve_saved(root, "public_marginal_prior")
        selected[name] = result["choice"]
    return selected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    args = parser.parse_args()
    torch.set_num_threads(1)
    model_path = OUT / "model_nonbot.json"
    model = json.loads(model_path.read_text())["model"]
    # Freeze every decision from pre-terminal files before reading terminal results.
    for seed in args.seeds:
        roots = SCORING / str(seed) / "roots.json"
        artifact = OUT / f"matrix_choices_{seed}.json"
        sources = dict(roots=digest(roots), model=digest(model_path), source=digest(Path(__file__)))
        if artifact.exists():
            if json.loads(artifact.read_text())["sources"] != sources:
                raise ValueError("Previously frozen decisions changed")
            continue
        rows = json.loads(roots.read_text())["rows"]
        choices = []
        for i, root in enumerate(rows):
            choices.append(decisions(root, model))
            if (i + 1) % 48 == 0:
                print(seed, i + 1, flush=True)
        save_json(artifact, dict(sources=sources, choices=choices))
    rows, choices, panels = [], [], {}
    for seed in args.seeds:
        terminal = load_results(SCORING / str(seed))
        selected = json.loads((OUT / f"matrix_choices_{seed}.json").read_text())["choices"]
        # measure expects deterministic, equilibrium and every other named base.
        # Here those unused controls equal incumbent; only retain the tested methods.
        decorated = [
            dict(c, deterministic=c["incumbent"], equilibrium=c["incumbent"]) for c in selected
        ]
        panels[str(seed)] = {
            k: v
            for k, v in measure(terminal, decorated).items()
            if k in (*model, "raw", "incumbent")
        }
        rows.extend(terminal)
        choices.extend(decorated)
    result = dict(
        roots=len(rows),
        panels=panels,
        pooled={
            k: v for k, v in measure(rows, choices).items() if k in (*model, "raw", "incumbent")
        },
    )
    save_json(OUT / "matrix_summary.json", result)
    print(json.dumps(result["pooled"], indent=2))


if __name__ == "__main__":
    main()
