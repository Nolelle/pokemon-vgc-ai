"""Matched search comparisons. Run from the project root. No promotion or ladder access."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import statistics
from collections import defaultdict
from pathlib import Path

from vgc.evaluation import clustered_interval

if __package__:
    from .h2h_checkpoints import _play_game
else:
    from h2h_checkpoints import _play_game

POOL = Path("data/selfplay/md_evaluation_20261211")
CHAMP = Path("runs/rust_v4f_sd2_phase_d_v2/policy_wave_0004.pt")
LADDER = Path("teams/md_ladder_01.packed.txt")
SEARCH = dict(worlds=10, actions=8, seeds=4, iterations=2000, strict=True)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def schedule(rows, repeats, seed):
    rng = random.Random(seed)
    if len(rows) < 2:
        raise ValueError("Need at least two different teams")
    order = list(range(len(rows)))
    rng.shuffle(order)
    for rep in range(repeats):
        shift = 1 + rep % (len(order) - 1)
        for pos, opponent in enumerate(order):
            yield dict(
                opponent=opponent,
                partner=order[(pos + shift) % len(order)],
                partner_style=rows[order[(pos + shift) % len(order)]]["archetype"],
                archetype=rows[opponent]["archetype"],
                rep=rep,
                seat=(pos + rep) % 2,
                seed=[rng.randint(1, 60000) for _ in range(4)],
                rng=rng.randrange(2**31),
            )


def summarize(records, mode):
    pairs = defaultdict(dict)
    errors = 0
    for rec in records:
        if "error" in rec:
            errors += 1
            continue
        pair = pairs[rec["id"]]
        if rec["leg"] in pair:
            raise ValueError("Duplicate scored leg")
        pair[rec["leg"]] = rec
    complete = [(p[0], p[1]) for p in pairs.values() if len(p) == 2]
    direct = defaultdict(list)
    groups = defaultdict(list)
    for a, b in complete:
        if mode == "general":
            direct[a["archetype"]].append(a["score"])
            direct[b["partner_style"]].append(1 - b["score"])
        # Half points are represented as integers for clustered_interval.
        points = round(2 * (a["score"] + 1 - b["score"]))
        for name in ("overall", a["archetype"]) if mode == "ladder" else ("overall",):
            groups[name].append((a["opponent"], points, a["score"], b["score"]))
    stats = {}
    for name, data in groups.items():
        clusters = defaultdict(list)
        for team, points, _, _ in data:
            clusters[team].append(points)
        samples = [(sum(xs), 4 * len(xs)) for xs in clusters.values()]
        rate = sum(x[1] for x in data) / (4 * len(data))
        interval = list(clustered_interval(samples)) if len(samples) > 1 else None
        if mode == "ladder":
            interval = [2 * x - 1 for x in interval] if interval else None
            result = dict(
                candidate=statistics.mean(x[2] for x in data),
                baseline=statistics.mean(x[3] for x in data),
                difference=2 * rate - 1,
            )
        else:
            result = dict(candidate_score=rate)
        stats[name] = dict(teams=len(samples), pairs=len(data), approx_ci95=interval, **result)
    timings = {}
    for side in ("candidate", "baseline"):
        xs = sorted(x for p in complete for r in p for x in r[side])
        if xs:
            timings[side] = dict(
                decisions=len(xs),
                median_s=statistics.median(xs),
                p95_s=xs[math.ceil(0.95 * len(xs)) - 1],
                max_s=max(xs),
            )
    return dict(
        complete=len(complete),
        partial=len(pairs) - len(complete),
        error_attempts=errors,
        timing=timings,
        groups=stats,
        general_by_opposing_style={
            name: dict(games=len(scores), candidate_score=statistics.mean(scores))
            for name, scores in direct.items()
        },
    )


def run(args, texts, jobs, candidate, baseline, mode):
    import pikapro
    from vgc.rl.replica_engine import ReplicaRustWorker
    from vgc.rl.rust_policy import load_rust_policy

    folder = (
        args.out
        / f"{candidate.parent.name}_{candidate.stem}_vs_{baseline.parent.name}_{baseline.stem}_{mode}"
    )
    folder.mkdir(parents=True, exist_ok=True)
    meta = dict(
        candidate=digest(candidate),
        baseline=digest(baseline),
        mode=mode,
        schedule=jobs,
        manifest=digest(args.manifest),
        ladder=digest(LADDER),
        teams=[hashlib.sha256(t.encode()).hexdigest() for t in texts],
        search=SEARCH,
        device=args.device,
        engine=str(getattr(pikapro, "__version__", None)),
        code={
            p: digest(Path(p))
            for p in [
                "offline/h2h_checkpoints.py",
                "src/vgc/rl/rust_search.py",
                "data/usage/set_priors.json",
                __file__,
            ]
        },
    )
    path = folder / "settings.json"
    if not path.exists() and (folder / "games.jsonl").exists():
        raise ValueError("Missing settings for existing games")
    if path.exists():
        if json.loads(path.read_text()) != meta:
            raise ValueError(f"Run inputs changed. Use a new output directory for {folder}")
    else:
        path.write_text(json.dumps(meta, indent=2))
    log = folder / "games.jsonl"
    records = [json.loads(s) for s in log.read_text().splitlines()] if log.exists() else []
    done = {(r["id"], r["leg"]) for r in records if "error" not in r}
    todo = [(i, j, leg) for i, j in enumerate(jobs) for leg in range(2) if (i, leg) not in done]
    if todo:
        policies = [load_rust_policy(p, args.device) for p in (candidate, baseline)]
        space = pikapro.ActionSpace("championsvgc")
        for i, job, leg in todo:
            rec = dict(id=i, leg=leg, **job)
            seat = job["seat"]
            teams = [
                LADDER.read_text().strip() if mode == "ladder" else texts[job["partner"]],
                texts[job["opponent"]],
            ]
            players = [policies[leg], policies[1] if mode == "ladder" else policies[1 - leg]]
            sides = ("p1", "p2")[:: 1 - 2 * seat]
            try:
                with ReplicaRustWorker() as worker:
                    g = _play_game(
                        worker,
                        f"md-{i}-{leg}",
                        dict(zip(sides, teams)),
                        dict(zip(sides, players)),
                        space,
                        job["seed"],
                        job["rng"],
                        SEARCH,
                    )
                rec.update(
                    score=0.5 if g["winner"] is None else int(g["winner"] == seat),
                    turns=g["turns"],
                    preview_s=g["preview_s"],
                )
                for s, p in zip(sides, players):
                    rec.setdefault("candidate" if p is policies[0] else "baseline", []).extend(
                        g["by_side"][s]
                    )
                rec.setdefault("candidate", [])
            except Exception as exc:
                rec["error"] = repr(exc)
            with log.open("a") as f:
                print(json.dumps(rec), file=f)
            records.append(rec)
            if "error" in rec:
                print(rec, flush=True)
                break
    result = summarize(records, mode)
    (folder / "summary.json").write_text(json.dumps(result, indent=2))
    print(folder, result, flush=True)
    if result["complete"] != len(jobs):
        raise SystemExit("Incomplete run. Inspect games.jsonl before resuming.")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path, default=POOL / "expanded_manifest.json")
    p.add_argument("--candidates", nargs="+", type=Path, required=True)
    p.add_argument("--baselines", nargs="+", type=Path, default=[CHAMP])
    p.add_argument(
        "--modes", nargs="+", choices=["general", "ladder"], default=["general", "ladder"]
    )
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", default="mps")
    p.add_argument("--seed", type=int, default=20261211)
    p.add_argument("--repeats", type=int, default=1)
    p.add_argument("--limit", type=int)
    p.add_argument("--confirm-final", action="store_true")
    p.add_argument("--play", action="store_true")
    args = p.parse_args()
    if args.repeats < 1 or (args.limit is not None and args.limit < 1):
        p.error("Counts must be positive")
    if args.manifest.resolve() == (POOL / "final_manifest.json").resolve() and not (
        args.confirm_final
        and len(args.candidates) == len(args.baselines) == 1
        and args.limit is None
    ):
        p.error("Reserve final for one frozen comparison with --confirm-final")
    if args.manifest.parent.resolve() == POOL.resolve():
        audit = json.loads((POOL / "audit.json").read_text())
        split = args.manifest.stem.removesuffix("_manifest")
        if digest(args.manifest) != audit["pools"][split]["manifest_sha256"]:
            p.error("Manifest differs from the frozen pool audit")
    rows = json.loads(args.manifest.read_text())
    texts = []
    for r in rows:
        path = args.manifest.parent / r["file"]
        team = path.read_text().strip()
        if r.get("packed_sha256") and r["packed_sha256"] not in (
            digest(path),
            hashlib.sha256(team.encode()).hexdigest(),
        ):
            p.error(f"Team changed: {path}")
        texts.append(team)
    if len(set(texts)) != len(texts) or LADDER.read_text().strip() in texts:
        p.error("Duplicate team or ladder team in opponents")
    jobs = list(schedule(rows, args.repeats, args.seed))[: args.limit]
    print(
        len(jobs) * 2 * len(args.modes) * len(args.candidates) * len(args.baselines),
        "games planned",
        flush=True,
    )
    for c in args.candidates:
        for b in args.baselines:
            if digest(c) == digest(b):
                p.error("Identical checkpoints")
            if args.play:
                for mode in args.modes:
                    run(args, texts, jobs, c, b, mode)


if __name__ == "__main__":
    main()
