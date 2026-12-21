"""Three independent, paired challengers against unchanged V5 C search."""

import argparse
from pathlib import Path
from unittest.mock import patch
from offline import v5_full_game as base

MODES = {
    "original": (False, False),
    "width": (True, False),
    "depth": (False, True),
    "combined": (True, True),
}
ROOT = Path("runs/v5_ablation")
SEED = 107260000


def settings(mode):
    wider, deeper = MODES[mode]
    return dict(
        min_prior_prob=0.0 if wider else 0.01,
        selective_blend=deeper,
        retain_blend_filter=deeper and not wider,
    )


def check(audit, mode):
    if audit.get("reviving_fallback") or audit.get("cancelled"):
        return
    expected = settings(mode)
    if (
        audit["own_prior_cutoff"] != expected["min_prior_prob"]
        or ("selective_blend" in audit) != expected["selective_blend"]
    ):
        raise ValueError("Search treatment mismatch")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=list(MODES)[1:])
    parser.add_argument("--shard", type=int, choices=range(2), default=0)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    inputs, search, verify = base.inputs, base.search_public_rust, base.verify_leg

    def plan(options):
        team, pool, info = inputs(options)
        info.update(
            challenger=args.mode, treatments={m: settings(m) for m in ("original", args.mode)}
        )
        info["sources"]["offline/v5_ablation.py"] = base.digest(__file__)
        return team, pool, info

    def run(*a, selective_blend, **kw):
        mode = args.mode if selective_blend else "original"
        result, audit = search(*a, **kw, **settings(mode))
        check(audit, mode)
        return result, audit

    def playback(worker, tag, teams, spec, leg):
        verify(worker, tag, teams, spec, leg)
        for group in leg["steps"]:
            for r in group:
                if r["search"]:
                    check(r["search"]["audit"], args.mode if r["selective"] else "original")

    with patch.multiple(base, inputs=plan, search_public_rust=run, verify_leg=playback):
        base.main(
            [
                "--out",
                str(ROOT / args.mode),
                "--pairs",
                "96",
                "--seed",
                str(SEED),
                "--shards",
                "2",
                "--shard",
                str(args.shard),
            ]
            + (["--verify"] if args.verify else [])
        )


if __name__ == "__main__":
    main()
