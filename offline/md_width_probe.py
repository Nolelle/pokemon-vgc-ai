"""Replay saved ladder decisions with a wider offline search.

Accepts the standard ladder audit arguments. A seeded --sample draws games without
replacement, then draws one eligible move decision per game. The journal header
pins the sample before search begins. Reported peak resident memory is cumulative
for the process, including model loading and earlier decisions in the invocation.
"""

import argparse
import hashlib
import json
import math
import random
import resource
import sys
from dataclasses import replace
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace
from unittest.mock import patch

if __package__:
    from . import audit_ladder_decisions as audit
    from . import md_search_variants, md_wide_engine, md_wide_search
else:
    import audit_ladder_decisions as audit
    import md_search_variants
    import md_wide_engine
    import md_wide_search


def sample_decisions(games, size, seed, turns):
    eligible = {}
    for game, number in games:
        path = Path(game["state_replay_path"]).resolve()
        payload = path.read_bytes()
        bundle = json.loads(payload)
        tag = game["battle_tag"]
        if tag != bundle["battle_tag"] or tag in eligible:
            raise ValueError(f"Wrong or duplicate state replay for {tag}")
        # Only the last move request per turn has independent execution evidence.
        latest = {
            row["turn"]: sequence
            for sequence, row in enumerate(bundle["decisions"])
            if row["phase"] == "move" and (not turns or row["turn"] in turns)
        }
        if latest:
            eligible[tag] = (
                {
                    "battle_tag": tag,
                    "session": game["session_id"],
                    "game": number,
                    "state_replay_sha256": hashlib.sha256(payload).hexdigest(),
                },
                path,
                sorted(latest.items()),
            )
    if size > len(eligible):
        raise ValueError(f"--sample requested {size} games but only {len(eligible)} are eligible")

    rng = random.Random(seed)
    manifest, paths = {}, {}
    for tag in sorted(rng.sample(sorted(eligible), size)):
        entry, path, decisions = eligible[tag]
        turn, sequence = rng.choice(decisions)
        manifest[tag] = {**entry, "turn": turn, "decision_sequence": sequence}
        paths[path] = manifest[tag]
    return manifest, paths


def selected_bundle(payload, entry):
    if hashlib.sha256(payload).hexdigest() != entry["state_replay_sha256"]:
        raise ValueError(f"State replay changed for {entry['battle_tag']}")
    bundle = json.loads(payload)
    for sequence, row in enumerate(bundle["decisions"]):
        if row["phase"] == "move" and sequence != entry["decision_sequence"]:
            # Keep exact journal indices and message cutoffs for the base audit.
            row["phase"] = "probe_unselected_move"
    return bundle


def final_worlds(result, captured):
    if not captured:
        # The base audit marks requests that never entered the solver as excluded.
        return captured
    return [
        replace(world, columns=columns, probabilities=probabilities)
        for world, columns, probabilities in zip(
            captured, result.opponent_actions, result.opponent_probabilities, strict=True
        )
    ]


def peak_rss_bytes():
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak if sys.platform == "darwin" else peak * 1024


def main():
    original_identity = audit.source_identity
    original_games = audit.select_games
    original_read = audit.read_json
    original_reproduce = audit.reproduce_search
    original_analyze = audit.analyze_decision
    original_summarize = audit.summarize
    manifest, paths, limits = {}, {}, {}
    measurements = {}
    sample_size = None

    class WidthParser(argparse.ArgumentParser):
        def __init__(self, **kwargs):
            super().__init__(**(kwargs | {"description": __doc__}))
            self.add_argument("--own-limit", type=int, default=16, help="0 keeps the baseline rows")
            self.add_argument(
                "--opp-limit", type=int, default=16, help="0 keeps the baseline replies"
            )
            self.add_argument(
                "--budget", type=float, default=8.0, help="soft search seconds, 0 unlimited"
            )
            self.add_argument(
                "--strategy", choices=("rank", "plans", "adaptive", "threat"), default="rank"
            )
            self.add_argument(
                "--sample", type=int, help="predeclare one seeded move from each of N games"
            )

        def parse_args(self):
            nonlocal sample_size, manifest, paths
            args = super().parse_args()
            if min(args.own_limit, args.opp_limit) < 0:
                self.error("width limits must be nonnegative")
            if not math.isfinite(args.budget) or args.budget < 0:
                self.error("--budget must be finite and nonnegative")
            limits.update(
                {
                    key: getattr(args, key)
                    for key in ("own_limit", "opp_limit", "budget", "strategy")
                }
            )
            sample_size = args.sample
            if sample_size is not None:
                if sample_size < 1:
                    self.error("--sample must be positive")
                try:
                    manifest, paths = sample_decisions(
                        original_games(args), sample_size, args.seed, args.turn
                    )
                except (OSError, KeyError, ValueError) as exc:
                    self.error(str(exc))
            return args

    def identity():
        return {
            **original_identity(),
            "experiment": {
                "name": "matrix_width",
                "settings": limits,
                "sample_size": sample_size,
                "sample_decisions": list(manifest.values()),
                "source_sha256": {
                    file.name: audit.checkpoint_sha256(file)
                    for file in map(
                        Path,
                        (
                            __file__,
                            md_wide_search.__file__,
                            md_wide_engine.__file__,
                            md_search_variants.__file__,
                        ),
                    )
                },
            },
        }

    def select_games(args):
        for game, index in original_games(args):
            if sample_size is None or game["battle_tag"] in manifest:
                yield game, index

    def read_json(path):
        if paths and (entry := paths.get(Path(path).resolve())) is not None:
            return selected_bundle(Path(path).read_bytes(), entry)
        return original_read(path)

    def search(*args, **kwargs):
        start = perf_counter()
        result, info = md_wide_search.search_wide(*args, **kwargs, **limits)
        measurements.update(
            info["wide"],
            elapsed_ms=audit.milliseconds(start),
            process_peak_rss_bytes=peak_rss_bytes(),
        )
        return result, info

    def reproduce(*args, **kwargs):
        result, info, built, captured, elapsed = original_reproduce(*args, **kwargs)
        return result, info, built, final_worlds(result, captured), elapsed

    def analyze(*args, **kwargs):
        measurements.clear()
        row = original_analyze(*args, **kwargs)
        return {**row, "wide": dict(measurements)} if measurements else row

    def summarize(rows, threshold):
        result = original_summarize(rows, threshold)
        wide = [row["wide"] for row in rows if "wide" in row]
        result["wide"] = {
            "searches": len(wide),
            "timeouts": sum(info["timeout"] for info in wide),
            "changed_picks": sum(info["new_pick"] for info in wide),
            "process_peak_rss_bytes": max(
                (info["process_peak_rss_bytes"] for info in wide), default=None
            ),
            "timing": audit.timing_stats(info["elapsed_ms"] for info in wide),
        }
        return result

    with (
        patch.object(audit, "argparse", SimpleNamespace(ArgumentParser=WidthParser)),
        patch.object(audit, "source_identity", identity),
        patch.object(audit, "select_games", select_games),
        patch.object(audit, "read_json", read_json),
        patch.object(audit.search, "search_public_rust", search),
        patch.object(audit, "reproduce_search", reproduce),
        patch.object(audit, "analyze_decision", analyze),
        patch.object(audit, "summarize", summarize),
    ):
        return audit.main()


if __name__ == "__main__":
    raise SystemExit(main())
