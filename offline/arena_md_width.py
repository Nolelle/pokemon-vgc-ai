"""Compare wider search with the champion's search on the frozen expanded pool."""

from __future__ import annotations

import argparse
import math
import os
import re
from collections import Counter
from contextlib import nullcontext
from functools import partial
from pathlib import Path
from unittest.mock import patch

if __package__:
    from . import arena_md_search as arena
else:
    import arena_md_search as arena


def play_width_leg(
    worker,
    space,
    teams,
    ladder,
    policies,
    job,
    leg,
    mode,
    variant,
    _rule,
    *,
    play_leg,
    search_wide,
    settings,
):
    from vgc.rl import rust_search

    baseline = rust_search.search_public_rust
    decisions = []

    def route(battle, team, policy, **kwargs):
        if policy is not policies[0]:
            return baseline(battle, team, policy, **kwargs)
        result, audit = search_wide(battle, team, policy, **(kwargs | settings))
        decisions.append(dict(turn=battle.turn, wide=audit.get("wide")))
        return result, audit

    def unchanged(*args, **kwargs):
        return nullcontext()

    # The paired arena captures the public search function when entering a game.
    # Its candidate hook is a no-op here because the dispatcher replaces the call.
    with patch.object(rust_search, "search_public_rust", route):
        record = play_leg(
            worker, space, teams, ladder, policies, job, leg, mode, variant, unchanged
        )
    for decision, elapsed in zip(decisions, record["candidate"], strict=True):
        decision["elapsed_s"] = elapsed
    return {**record, "wide_decisions": decisions}


def width_counts(records):
    scored = [record for record in records if "error" not in record]
    pair_sizes = Counter(record["id"] for record in scored)
    decisions = [
        decision
        for record in scored
        if pair_sizes[record["id"]] == 2
        for decision in record["wide_decisions"]
    ]
    audits = [decision["wide"] for decision in decisions if decision["wide"] is not None]
    last_width = Counter(
        str(audit["stages"][-1]["width"]) if audit.get("stages") else "baseline" for audit in audits
    )
    return dict(
        candidate_decisions=len(decisions),
        wide_audits=len(audits),
        timeouts=sum(bool(audit.get("timeout")) for audit in audits),
        changed_choices=sum(bool(audit.get("new_pick")) for audit in audits),
        last_completed_width=dict(last_width),
    )


def run(args, jobs, teams, ladder, manifest_hash):
    os.environ.setdefault("RAYON_NUM_THREADS", "1")
    if __package__:
        from . import audit_ladder_decisions, md_wide_search
    else:
        import audit_ladder_decisions
        import md_wide_search

    width_settings = dict(
        own_limit=args.own_limit,
        opp_limit=args.opp_limit,
        strategy=args.strategy,
        budget=args.budget,
    )
    if args.candidate_worlds is not None:
        width_settings["worlds"] = args.candidate_worlds
    if args.candidate_seeds is not None:
        width_settings["seeds"] = args.candidate_seeds
    original_identity = audit_ladder_decisions.source_identity
    original_summary = arena.waves.summarize

    def identity():
        return {
            **original_identity(),
            "width_experiment": {
                "settings": width_settings,
                "start": args.start,
                "code": {
                    path.name: arena.waves.digest(path)
                    for path in (
                        Path(__file__),
                        Path(md_wide_search.__file__),
                        Path(md_wide_search.__file__).with_name("md_wide_engine.py"),
                        Path(md_wide_search.__file__).with_name("md_search_variants.py"),
                    )
                },
            },
        }

    def summarize(records, mode):
        return {**original_summary(records, mode), "wide": width_counts(records)}

    play_leg = partial(
        play_width_leg,
        play_leg=arena.play_leg,
        search_wide=md_wide_search.search_wide,
        settings=width_settings,
    )
    search_settings = {**arena.waves.SEARCH, "seeds": args.seeds}
    with (
        patch.object(audit_ladder_decisions, "source_identity", identity),
        patch.object(arena, "play_leg", play_leg),
        patch.object(arena.waves, "summarize", summarize),
        patch.object(arena.waves, "SEARCH", search_settings),
    ):
        for mode in args.modes:
            arena.run(args, mode, jobs, teams, ladder, manifest_hash)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant-name", dest="variant", default="width")
    parser.add_argument("--own-limit", type=int, default=8)
    parser.add_argument("--opp-limit", type=int, default=12)
    parser.add_argument(
        "--strategy", choices=("rank", "plans", "adaptive", "threat"), default="rank"
    )
    parser.add_argument(
        "--budget",
        type=float,
        default=8.0,
        help="Candidate soft deadline in seconds, or 0 for unlimited",
    )
    parser.add_argument("--seeds", type=int, default=4, help="Search seeds for each side")
    parser.add_argument("--candidate-worlds", type=int, choices=range(1, 17))
    parser.add_argument("--candidate-seeds", type=int)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--modes", nargs="+", choices=arena.MODES, default=list(arena.MODES))
    parser.add_argument("--device", choices=("cpu", "mps"), default="cpu")
    parser.add_argument("--torch-threads", type=int, default=1)
    parser.add_argument("--seed", type=int, default=20261211)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--start", type=int, default=0, help="Zero-based pair offset")
    parser.add_argument("--limit", type=int, help="Maximum number of pairs from the offset")
    parser.add_argument("--play", action="store_true")
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", args.variant):
        parser.error("Use letters, digits, dots, underscores or hyphens for the variant name")
    if args.candidate_seeds is not None and args.candidate_seeds < 1:
        parser.error("Candidate seeds must be positive")
    if min(args.own_limit, args.opp_limit, args.start) < 0:
        parser.error("Widths and start must be nonnegative")
    if min(args.repeats, args.torch_threads, args.seeds) < 1 or (
        args.limit is not None and args.limit < 1
    ):
        parser.error("Pair counts, threads and seeds must be positive")
    if not math.isfinite(args.budget) or args.budget < 0:
        parser.error("Budget must be finite and nonnegative")
    if len(set(args.modes)) != len(args.modes):
        parser.error("Select each mode at most once")
    rows, teams, ladder, manifest_hash = arena.load_expanded()
    schedule = [
        dict(pair_index=i, **job)
        for i, job in enumerate(arena.waves.schedule(rows, args.repeats, args.seed))
    ]
    end = args.start + args.limit if args.limit is not None else None
    jobs = schedule[args.start : end]
    if not jobs:
        parser.error("Start is beyond the scheduled pairs")
    print(
        f"{args.variant}: {len(jobs) * 2 * len(args.modes)} games planned "
        f"(pair offsets {jobs[0]['pair_index']} to {jobs[-1]['pair_index']})",
        flush=True,
    )
    if args.play:
        run(args, jobs, teams, ladder, manifest_hash)


if __name__ == "__main__":
    main()
