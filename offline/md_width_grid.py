"""Collect bounded-batch matrix snapshots for cheap same-position width comparisons."""

import argparse
import hashlib
import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

if __package__:
    from . import md_width_probe as probe, md_wide_search as wide
else:
    import md_width_probe as probe
    import md_wide_search as wide


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--simulation-seed", type=int)
    args, remaining = parser.parse_known_args()
    args.cache.mkdir(parents=True, exist_ok=True)
    original = wide.search_wide
    solver = wide.solve

    source = probe.audit.source_identity

    def identity():
        return {
            **source(),
            "grid_sha256": probe.audit.checkpoint_sha256(Path(__file__)),
            "simulation_seed": args.simulation_seed,
            "cache": str(args.cache.resolve()),
        }

    def collect(battle, *pos, **kwargs):
        cache = {}
        if args.simulation_seed is not None:
            kwargs["seed"] = args.simulation_seed

        def solve(rows, cols, mats, weights, priors, risk, iterations):
            cache.update(
                rows=rows,
                cols=cols,
                mats=mats,
                weights=weights,
                priors=priors,
                risk=risk,
                iterations=iterations,
            )
            return solver(rows, cols, mats, weights, priors, risk, iterations)

        with patch.object(wide, "solve", solve):
            result, audit = original(battle, *pos, **kwargs)
        if (
            cache
            and tuple(cache["rows"]) == result.actions
            and tuple(cache["cols"]) == result.opponent_actions
        ):
            info = audit["wide"]
            name = hashlib.sha256(f"{battle.battle_tag}/{battle.turn}".encode()).hexdigest()[:20]
            dest = args.cache / (name + ".npz")
            metadata = dict(
                tag=battle.battle_tag,
                turn=battle.turn,
                wide=info,
                **{k: cache[k] for k in ("rows", "cols", "priors", "risk", "iterations")},
            )
            with dest.with_suffix(".tmp").open("wb") as f:
                np.savez_compressed(
                    f, *cache["mats"], weights=cache["weights"], meta=json.dumps(metadata)
                )
            dest.with_suffix(".tmp").replace(dest)
            info["cache"] = name
        return result, audit

    with (
        patch.object(sys, "argv", [sys.argv[0], *remaining]),
        patch.object(wide, "search_wide", collect),
        patch.object(probe.audit, "source_identity", identity),
    ):
        return probe.main()


if __name__ == "__main__":
    raise SystemExit(main())
