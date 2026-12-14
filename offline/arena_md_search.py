"""Compare one experimental search rule with the frozen champion's normal search.

Dry run by default. All games use the frozen expanded pool and local Rust engine.
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
from unittest.mock import patch

if __package__:
    from . import evaluate_md_waves as waves
else:
    import evaluate_md_waves as waves

VARIANTS = ("a1", "a2", "a3")
MODES = ("general", "ladder")


def load_expanded():
    manifest = waves.POOL / "expanded_manifest.json"
    audit = json.loads((waves.POOL / "audit.json").read_text())
    manifest_hash = waves.digest(manifest)
    if manifest_hash != audit["pools"]["expanded"]["manifest_sha256"]:
        raise ValueError("Expanded manifest differs from the frozen pool audit")
    rows = json.loads(manifest.read_text())
    teams = []
    for row in rows:
        path = (waves.POOL / row["file"]).resolve()
        if not path.is_relative_to((waves.POOL / "expanded").resolve()):
            raise ValueError(f"Team outside the expanded pool: {path}")
        team = path.read_text().strip()
        if hashlib.sha256(team.encode()).hexdigest() != row["packed_sha256"]:
            raise ValueError(f"Frozen team changed: {path}")
        teams.append(team)
    ladder = waves.LADDER.read_text().strip()
    if len(set(teams)) != len(teams) or ladder in teams:
        raise ValueError("Duplicate team or ladder team in the expanded pool")
    return rows, teams, ladder, manifest_hash


def play_leg(worker, space, teams, ladder, policies, job, leg, mode, variant, rule):
    from vgc.rl import rust_search

    seat = job["seat"]
    sides = ("p1", "p2")[:: 1 - 2 * seat]
    team_pair = [ladder if mode == "ladder" else teams[job["partner"]], teams[job["opponent"]]]
    players = [policies[leg], policies[1 if mode == "ladder" else 1 - leg]]
    original_search = rust_search.search_public_rust

    def search(battle, team, policy, **kwargs):
        if policy is policies[0]:
            with rule(
                policy,
                kwargs["mirror"],
                actions=kwargs["actions"],
                variant=variant,
                seed=kwargs["seed"],
            ):
                return original_search(battle, team, policy, **kwargs)
        return original_search(battle, team, policy, **kwargs)

    # _play_game imports search_public_rust inside the game. Preview and action selection
    # still take their normal paths, and both players retain their own battle memory.
    with patch.object(rust_search, "search_public_rust", search):
        game = waves._play_game(
            worker,
            "md-search-arena",
            dict(zip(sides, team_pair, strict=True)),
            dict(zip(sides, players, strict=True)),
            space,
            job["seed"],
            job["rng"],
            waves.SEARCH,
        )
    result = dict(
        score=0.5 if game["winner"] is None else int(game["winner"] == seat),
        turns=game["turns"],
        preview_s=game["preview_s"],
        candidate=[],
        baseline=[],
    )
    for side, policy in zip(sides, players, strict=True):
        label = "candidate" if policy is policies[0] else "baseline"
        result[label].extend(game["by_side"][side])
    return result


def run(args, mode, jobs, teams, ladder, manifest_hash):
    os.environ.setdefault("RAYON_NUM_THREADS", "1")
    import pikapro
    import torch

    from vgc.rl.replica_engine import ReplicaRustWorker
    from vgc.rl.rust_policy import load_rust_policy

    if __package__:
        from . import audit_ladder_decisions, md_search_variants
    else:
        import audit_ladder_decisions
        import md_search_variants

    torch.set_num_threads(args.torch_threads)
    meta = dict(
        variant=args.variant,
        mode=mode,
        checkpoint=str(waves.CHAMP),
        checkpoint_sha256=waves.digest(waves.CHAMP),
        expanded_manifest_sha256=manifest_hash,
        ladder_sha256=hashlib.sha256(ladder.encode()).hexdigest(),
        schedule=jobs,
        seed=args.seed,
        repeats=args.repeats,
        limit=args.limit,
        search={**waves.SEARCH, "second_turn_branch": 1, "clock": "offline"},
        device=args.device,
        torch_threads=args.torch_threads,
        rayon_threads=os.environ["RAYON_NUM_THREADS"],
        source=audit_ladder_decisions.source_identity(),
        code={
            path.name: waves.digest(path)
            for path in (
                Path(__file__),
                Path(waves.__file__),
                Path(waves.__file__).with_name("h2h_checkpoints.py"),
                Path(md_search_variants.__file__),
            )
        },
    )
    folder = args.out / f"{args.variant}_{mode}"
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "games.jsonl").open("a+", encoding="utf-8") as log:
        fcntl.flock(log, fcntl.LOCK_EX | fcntl.LOCK_NB)
        settings = folder / "settings.json"
        log.seek(0, os.SEEK_END)
        if settings.exists():
            if json.loads(settings.read_text()) != meta:
                raise ValueError(f"Run inputs changed. Use a new output directory for {folder}")
        elif log.tell():
            raise ValueError(f"Missing settings for existing games in {folder}")
        else:
            temp_settings = settings.with_suffix(".tmp")
            temp_settings.write_text(json.dumps(meta, indent=2))
            temp_settings.replace(settings)

        log.seek(0)
        lines = log.readlines()
        if lines and not lines[-1].endswith("\n"):
            log.seek(sum(len(line.encode("utf-8")) for line in lines[:-1]))
            log.truncate()
            lines.pop()
        records = [json.loads(line) for line in lines]
        done = {(r["id"], r["leg"]) for r in records if "error" not in r}
        todo = [(i, leg) for i in range(len(jobs)) for leg in (0, 1) if (i, leg) not in done]
        if todo:
            # Separate objects identify the search rule. Their weights come from the same file.
            policies = [load_rust_policy(waves.CHAMP, args.device) for _ in range(2)]
            space = pikapro.ActionSpace("championsvgc")
            for i, leg in todo:
                job = jobs[i]
                record = dict(id=i, leg=leg, **job)
                try:
                    with ReplicaRustWorker() as worker:
                        record.update(
                            play_leg(
                                worker,
                                space,
                                teams,
                                ladder,
                                policies,
                                job,
                                leg,
                                mode,
                                args.variant,
                                md_search_variants.patch_variant,
                            )
                        )
                except Exception as exc:
                    record["error"] = repr(exc)
                audit_ladder_decisions.append_record(log, record)
                records.append(record)
                print(
                    f"{args.variant} {mode} pair {i + 1}/{len(jobs)} leg {leg + 1}",
                    record.get("error", record.get("score")),
                    flush=True,
                )
                if "error" in record:
                    break
        summary = waves.summarize(records, mode)
        (folder / "summary.json").write_text(json.dumps(summary, indent=2))
        print(folder, summary, flush=True)
        if summary["complete"] != len(jobs):
            raise SystemExit("Incomplete run. Inspect games.jsonl before resuming.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=VARIANTS, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--modes", nargs="+", choices=MODES, default=list(MODES))
    parser.add_argument("--device", choices=("cpu", "mps"), default="cpu")
    parser.add_argument("--torch-threads", type=int, default=1)
    parser.add_argument("--seed", type=int, default=20261211)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--play", action="store_true")
    args = parser.parse_args()
    if min(args.repeats, args.torch_threads) < 1 or (args.limit is not None and args.limit < 1):
        parser.error("Counts must be positive")
    if len(set(args.modes)) != len(args.modes):
        parser.error("Select each mode at most once")
    rows, teams, ladder, manifest_hash = load_expanded()
    jobs = list(waves.schedule(rows, args.repeats, args.seed))[: args.limit]
    print(f"{args.variant}: {len(jobs) * 2 * len(args.modes)} games planned", flush=True)
    if args.play:
        for mode in args.modes:
            run(args, mode, jobs, teams, ladder, manifest_hash)


if __name__ == "__main__":
    main()
