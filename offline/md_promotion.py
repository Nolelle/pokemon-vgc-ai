"""Check the six-draw screen and guard one reserved offline confirmation."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import math
import os
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from vgc.evaluation import clustered_interval

if __package__:
    from . import arena_md_width as width
else:
    import arena_md_width as width

arena = width.arena
waves = arena.waves
VARIANT = "six_draws"
WIDTH_SETTINGS = dict(own_limit=0, opp_limit=0, strategy="rank", budget=8.0, seeds=6)
SEARCH_SETTINGS = dict(
    worlds=10,
    actions=8,
    seeds=4,
    iterations=2000,
    strict=True,
    second_turn_branch=1,
    clock="offline",
)
SCREEN_SEEDS = {"screen": 121203, "confirm": 121204}
FINAL_SEED = 121205
TEAMS = 48
FINAL_REPEATS = 4
GATES = dict(
    candidate_p95_s_max=7.0,
    candidate_max_s_max=10.0,
    candidate_serial_recheck_above_s=8.0,
    screen_general_score_min=0.54,
    screen_ladder_gain_min=0.0,
    final_general_lower_above=0.50,
    final_ladder_gain_above=0.0,
    final_ladder_lower_above=-0.05,
)
PLAN_DIR = Path("runs/md_six_draws_promotion")
SCREEN_DIR = Path("runs/roadmap_dec12/six")
CONFIRM_DIR = Path("runs/roadmap_dec12/six_confirm")


def sha256(raw):
    return hashlib.sha256(raw).hexdigest()


def fingerprint(value):
    return sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    )


def schedule(rows, seed, repeats):
    if len(rows) != TEAMS:
        raise ValueError(f"Expected {TEAMS} frozen teams, found {len(rows)}")
    return [dict(pair_index=i, **job) for i, job in enumerate(waves.schedule(rows, repeats, seed))]


def final_schedules(rows):
    draws = schedule(rows, FINAL_SEED, FINAL_REPEATS)
    order = [job["opponent"] for job in draws[:TEAMS]]
    # Pair adjacent teams in the first shuffled order. Each team belongs to one
    # matchup block, with both team orientations and seats equally represented.
    general = []
    for rep in range(FINAL_REPEATS):
        for block in range(TEAMS // 2):
            rand = draws[rep * TEAMS + block]
            a, b = order[2 * block : 2 * block + 2]
            opponent, partner = (b, a) if rep % 2 else (a, b)
            general.append(
                dict(
                    pair_index=len(general),
                    opponent=opponent,
                    partner=partner,
                    partner_style=rows[partner]["archetype"],
                    archetype=rows[opponent]["archetype"],
                    rep=rep,
                    seat=rep // 2,
                    seed=rand["seed"],
                    rng=rand["rng"],
                )
            )
    # The two tasks are judged separately. Use a different random stream in
    # fixed-team play so even their seed draws are separate.
    return {"general": general, "ladder": schedule(rows, FINAL_SEED + 1, FINAL_REPEATS)}


def read_journal(folder, mode, jobs):
    log = folder / "games.jsonl"
    with log.open("rb") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError(f"Journal is still running: {log}") from exc
        raw_settings = (folder / "settings.json").read_bytes()
        raw_log = handle.read()
    if raw_log and not raw_log.endswith(b"\n"):
        raise ValueError(f"Unfinished final journal line in {log}")
    settings = json.loads(raw_settings)
    records = [json.loads(line) for line in raw_log.splitlines()]
    if not isinstance(settings, dict) or any(not isinstance(record, dict) for record in records):
        raise ValueError(f"Invalid journal shape in {folder}")
    if settings.get("mode") != mode or settings.get("schedule") != jobs:
        raise ValueError(f"Journal mode or schedule mismatch in {folder}")
    attempts = sum("error" in record for record in records)
    if attempts:
        raise ValueError(f"{attempts} recorded error attempts in {log}")

    indexed = {}
    for record in records:
        pair, leg = record.get("id"), record.get("leg")
        if (
            type(pair) is not int
            or type(leg) is not int
            or pair not in range(len(jobs))
            or leg not in (0, 1)
        ):
            raise ValueError(f"Unexpected pair or leg in {log}: {pair!r}/{leg!r}")
        if (pair, leg) in indexed:
            raise ValueError(f"Duplicate pair {pair} leg {leg} in {log}")
        if any(record.get(key) != value for key, value in jobs[pair].items()):
            raise ValueError(f"Schedule mismatch at pair {pair} leg {leg} in {log}")
        validate_result(record, mode, leg)
        indexed[pair, leg] = record
    count = len(indexed)
    if count != 2 * len(jobs):
        raise ValueError(f"Incomplete {mode} journal: {count}/{2 * len(jobs)} games in {log}")
    pairs = [(indexed[i, 0], indexed[i, 1]) for i in range(len(jobs))]
    return (
        settings,
        pairs,
        {"settings_sha256": sha256(raw_settings), "games_sha256": sha256(raw_log)},
    )


def finite_nonnegative(value):
    return type(value) in (int, float) and math.isfinite(value) and value >= 0


def validate_result(record, mode, leg):
    score = record.get("score")
    if not finite_nonnegative(score) or score not in (0, 0.5, 1):
        raise ValueError("Invalid result score")
    if type(record.get("turns")) is not int or record["turns"] < 1:
        raise ValueError("Missing or invalid turn count")
    candidate_expected = mode == "general" or leg == 0
    for side in ("candidate", "baseline"):
        values = record.get(side)
        expected = side == "baseline" or candidate_expected
        if (
            not isinstance(values, list)
            or bool(values) != expected
            or not all(map(finite_nonnegative, values))
        ):
            raise ValueError(f"Missing or invalid {side} timings")
    previews = record.get("preview_s")
    if (
        not isinstance(previews, dict)
        or set(previews) != {"p1", "p2"}
        or not all(map(finite_nonnegative, previews.values()))
    ):
        raise ValueError("Missing or invalid team preview timings")
    decisions = record.get("wide_decisions")
    if not isinstance(decisions, list) or len(decisions) != len(record["candidate"]):
        raise ValueError("Candidate audit count does not match timed decisions")
    for decision, elapsed in zip(decisions, record["candidate"], strict=True):
        if (
            not isinstance(decision, dict)
            or decision.get("elapsed_s") != elapsed
            or type(decision.get("turn")) is not int
            or decision["turn"] < 1
        ):
            raise ValueError("Candidate audit disagrees with recorded timing")
        audit = decision.get("wide")
        if (
            not isinstance(audit, dict)
            or audit.get("stages") != []
            or audit.get("new_pick") is not False
        ):
            raise ValueError("Candidate audit is missing or shows width expansion")
        if type(audit.get("timeout")) is not bool:
            raise ValueError("Missing candidate timeout flag")


def metadata(settings, manifest_hash, seed, repeats):
    source = settings.get("source")
    if not isinstance(source, dict) or not isinstance(source.get("width_experiment"), dict):
        raise ValueError("Missing width experiment source fingerprints")
    experiment = source["width_experiment"]
    if experiment.get("settings") != WIDTH_SETTINGS or experiment.get("start") != 0:
        raise ValueError("Journal is not the frozen six-draw candidate")
    expected = dict(
        variant=VARIANT,
        checkpoint=str(waves.CHAMP),
        expanded_manifest_sha256=manifest_hash,
        seed=seed,
        repeats=repeats,
        limit=None,
        search=SEARCH_SETTINGS,
    )
    if any(settings.get(key) != value for key, value in expected.items()):
        raise ValueError("Journal inputs differ from the required experiment")
    keys = (
        "checkpoint_sha256",
        "ladder_sha256",
        "device",
        "torch_threads",
        "rayon_threads",
        "source",
        "code",
    )
    if any(key not in settings for key in keys):
        raise ValueError("Missing execution identity in journal")
    if (
        settings["device"] not in ("cpu", "mps")
        or type(settings["torch_threads"]) is not int
        or settings["torch_threads"] < 1
    ):
        raise ValueError("Invalid journal device or thread count")
    return {key: settings[key] for key in keys}


def paired_strength(pairs, mode, final):
    if mode == "general":
        scores = [(a["score"] + 1 - b["score"]) / 2 for a, b in pairs]
        values = {"candidate_score": mean(scores)}
    else:
        scores = [(a["score"] - b["score"] + 1) / 2 for a, b in pairs]
        values = dict(
            candidate_score=mean(a["score"] for a, _ in pairs),
            baseline_score=mean(b["score"] for _, b in pairs),
            gain=2 * mean(scores) - 1,
            pair_outcomes=dict(
                Counter(
                    "gain"
                    if a["score"] > b["score"]
                    else "loss"
                    if a["score"] < b["score"]
                    else "unchanged"
                    for a, b in pairs
                )
            ),
        )
    clusters = defaultdict(list)
    by_opposing_style = defaultdict(list)
    for (a, b), score in zip(pairs, scores, strict=True):
        cluster = (
            tuple(sorted((a["partner"], a["opponent"])))
            if mode == "general" and final
            else a["opponent"]
        )
        clusters[cluster].append(round(4 * score))
        if mode == "general":
            by_opposing_style[a["archetype"]].append(a["score"])
            by_opposing_style[b["partner_style"]].append(1 - b["score"])
    # Two-sided 95% Student t critical values for 23 or 47 degrees of freedom.
    t95 = 2.069 if mode == "general" and final else 2.012
    interval = clustered_interval([(sum(xs), 4 * len(xs)) for xs in clusters.values()], z=t95)
    if mode == "ladder":
        interval = tuple(2 * x - 1 for x in interval)
    return dict(
        **values,
        pairs=len(pairs),
        clusters=len(clusters),
        approximate_ci95=list(interval),
        by_opposing_style={
            style: dict(games=len(xs), score=mean(xs)) for style, xs in by_opposing_style.items()
        },
    )


def mode_report(pairs, mode, final):
    records = [record for pair in pairs for record in pair]
    outcome = paired_strength(pairs, mode, final)
    timing = waves.summarize(records, mode)["timing"]
    candidate = timing["candidate"]
    long_decisions = [
        dict(
            id=record["id"],
            leg=record["leg"],
            turn=decision["turn"],
            elapsed_s=decision["elapsed_s"],
        )
        for record in records
        for decision in record["wide_decisions"]
        if decision["elapsed_s"] > GATES["candidate_serial_recheck_above_s"]
    ]
    timeouts = sum(
        decision["wide"]["timeout"] for record in records for decision in record["wide_decisions"]
    )
    checks = dict(
        p95=candidate["p95_s"] <= GATES["candidate_p95_s_max"],
        max=candidate["max_s"] <= GATES["candidate_max_s_max"],
        timeouts=timeouts == 0,
    )
    if final and mode == "general":
        checks["strength"] = outcome["approximate_ci95"][0] > GATES["final_general_lower_above"]
    elif final:
        checks["strength"] = (
            outcome["gain"] > GATES["final_ladder_gain_above"]
            and outcome["approximate_ci95"][0] > GATES["final_ladder_lower_above"]
        )
    elif mode == "general":
        checks["strength"] = outcome["candidate_score"] >= GATES["screen_general_score_min"]
    else:
        checks["strength"] = outcome["gain"] >= GATES["screen_ladder_gain_min"]
    return dict(
        strength=outcome,
        timing=timing,
        timeouts=timeouts,
        serial_recheck_decisions=long_decisions,
        checks=checks,
        passed=all(checks.values()),
    )


def inspect(root, manifest_hash, schedules, seeds, repeats, *, final=False):
    reports, identities, digests = {}, {}, {}
    for mode in arena.MODES:
        folder = root / f"{VARIANT}_{mode}"
        settings, pairs, digests[mode] = read_journal(folder, mode, schedules[mode])
        identities[mode] = metadata(settings, manifest_hash, seeds[mode], repeats)
        reports[mode] = mode_report(pairs, mode, final)
    if identities["general"] != identities["ladder"]:
        raise ValueError("General and ladder journals use different execution identities")
    return dict(
        passed=all(report["passed"] for report in reports.values()),
        reports=reports,
        identity=identities["general"],
        journals=digests,
    )


def screen(root, stage):
    rows, _, ladder, manifest_hash = arena.load_expanded()
    seed = SCREEN_SEEDS[stage]
    jobs = schedule(rows, seed, 1)
    result = inspect(
        root, manifest_hash, dict.fromkeys(arena.MODES, jobs), dict.fromkeys(arena.MODES, seed), 1
    )
    identity = result["identity"]
    if identity["checkpoint_sha256"] != waves.digest(waves.CHAMP) or identity[
        "ladder_sha256"
    ] != sha256(ladder.encode()):
        raise ValueError("Screen checkpoint or ladder team differs from the current reference")
    return result


def final_pool():
    manifest = waves.POOL / "final_manifest.json"
    manifest_hash = waves.digest(manifest)
    audit = json.loads((waves.POOL / "audit.json").read_text())
    if manifest_hash != audit["pools"]["final"]["manifest_sha256"]:
        raise ValueError("Reserved manifest differs from the frozen pool audit")
    rows = json.loads(manifest.read_text())
    folder = (waves.POOL / "final").resolve()
    teams = []
    for row in rows:
        path = (waves.POOL / row["file"]).resolve()
        if not path.is_relative_to(folder):
            raise ValueError(f"Team outside the reserved pool: {path}")
        team = path.read_text().strip()
        if sha256(team.encode()) != row["packed_sha256"]:
            raise ValueError(f"Frozen reserved team changed: {path}")
        teams.append(team)
    ladder = waves.LADDER.read_text().strip()
    if len(set(teams)) != TEAMS or len(teams) != TEAMS or ladder in teams:
        raise ValueError("Reserved pool does not contain 48 distinct non-ladder teams")
    return rows, teams, ladder, manifest_hash


def current_identity(identity):
    if __package__:
        from . import audit_ladder_decisions
    else:
        import audit_ladder_decisions

    offline = Path(__file__).parent
    width_code = (
        "arena_md_width.py",
        "md_wide_search.py",
        "md_wide_engine.py",
        "md_search_variants.py",
    )
    arena_code = (
        "arena_md_search.py",
        "evaluate_md_waves.py",
        "h2h_checkpoints.py",
        "md_search_variants.py",
    )
    source = audit_ladder_decisions.source_identity() | {
        "width_experiment": dict(
            settings=WIDTH_SETTINGS,
            start=0,
            code={name: waves.digest(offline / name) for name in width_code},
        )
    }
    return identity | dict(
        checkpoint_sha256=waves.digest(waves.CHAMP),
        ladder_sha256=sha256(waves.LADDER.read_text().strip().encode()),
        rayon_threads=os.environ.get("RAYON_NUM_THREADS", "1"),
        source=source,
        code={name: waves.digest(offline / name) for name in arena_code},
    )


def build_plan(screen_root, confirm_root):
    if screen_root.resolve() == confirm_root.resolve():
        raise ValueError("Use separate directories for screen and confirmation")
    screens = {}
    for name, root in (("screen", screen_root), ("confirm", confirm_root)):
        result = screen(root, name)
        if not result["passed"]:
            raise ValueError(f"The {name} did not pass all gates")
        screens[name] = result
    identity = screens["screen"]["identity"]
    if screens["confirm"]["identity"] != identity or current_identity(identity) != identity:
        raise ValueError("The screen, confirmation and current execution identities must match")
    rows, teams, ladder, manifest_hash = final_pool()
    final = final_schedules(rows)
    plan = dict(
        version=1,
        promotion_code_sha256=waves.digest(Path(__file__)),
        candidate=VARIANT,
        candidate_settings=WIDTH_SETTINGS,
        search=SEARCH_SETTINGS,
        gates=GATES,
        evidence={
            name: dict(path=str(root.resolve()), journals=screens[name]["journals"])
            for name, root in (("screen", screen_root), ("confirm", confirm_root))
        },
        identity=identity,
        final=dict(
            manifest_sha256=manifest_hash,
            schedules=final,
            seeds={"general": FINAL_SEED, "ladder": FINAL_SEED + 1},
            repeats=FINAL_REPEATS,
            planned_games={mode: 2 * len(jobs) for mode, jobs in final.items()},
        ),
    )
    return plan, teams, ladder


def freeze(root, confirm_root):
    destination = PLAN_DIR / "final_plan.json"
    if destination.exists():
        raise ValueError("A reserved plan is already frozen")
    if (PLAN_DIR / "final").exists():
        raise ValueError("Reserved run output already exists")
    plan, _, _ = build_plan(root, confirm_root)
    PLAN_DIR.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=PLAN_DIR) as staging:
        temporary = Path(staging) / destination.name
        temporary.write_text(json.dumps(plan, indent=2, sort_keys=True, allow_nan=False) + "\n")
        os.link(temporary, destination)
    return dict(
        plan=str(destination), freeze_id=fingerprint(plan), games=plan["final"]["planned_games"]
    )


def read_frozen(confirm_freeze):
    plan = json.loads((PLAN_DIR / "final_plan.json").read_text())
    if fingerprint(plan) != confirm_freeze:
        raise ValueError("The confirmation fingerprint differs from the frozen plan")
    if plan["promotion_code_sha256"] != waves.digest(Path(__file__)):
        raise ValueError("Use the promotion checker that froze this plan")
    return plan


def validate_frozen_inputs(plan):
    expected, teams, ladder = build_plan(
        *(Path(plan["evidence"][name]["path"]) for name in ("screen", "confirm"))
    )
    if plan != expected:
        raise ValueError("The current inputs differ from the frozen plan")
    return teams, ladder


def play_final(plan, teams, ladder):
    final = plan["final"]
    identity = plan["identity"]
    for mode in arena.MODES:
        args = SimpleNamespace(
            out=PLAN_DIR / "final",
            modes=[mode],
            variant=VARIANT,
            own_limit=WIDTH_SETTINGS["own_limit"],
            opp_limit=WIDTH_SETTINGS["opp_limit"],
            strategy=WIDTH_SETTINGS["strategy"],
            budget=WIDTH_SETTINGS["budget"],
            candidate_worlds=None,
            candidate_seeds=WIDTH_SETTINGS["seeds"],
            seeds=SEARCH_SETTINGS["seeds"],
            seed=final["seeds"][mode],
            repeats=FINAL_REPEATS,
            start=0,
            limit=None,
            device=identity["device"],
            torch_threads=identity["torch_threads"],
        )
        width.run(args, final["schedules"][mode], teams, ladder, final["manifest_sha256"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    report = sub.add_parser("report-screen")
    report.add_argument("--stage", choices=SCREEN_SEEDS, default="screen")
    report.add_argument("--out", type=Path)
    make = sub.add_parser("freeze-final")
    make.add_argument("--screen", type=Path, default=SCREEN_DIR)
    make.add_argument("--confirm", type=Path, default=CONFIRM_DIR)
    for command in ("play-final", "report-final"):
        sub.add_parser(command).add_argument("--confirm-freeze", required=True)
    args = parser.parse_args()
    try:
        if args.command == "report-screen":
            default = SCREEN_DIR if args.stage == "screen" else CONFIRM_DIR
            result = screen(args.out or default, args.stage)
        elif args.command == "freeze-final":
            result = freeze(args.screen, args.confirm)
        else:
            plan = read_frozen(args.confirm_freeze)
            if args.command == "play-final":
                teams, ladder = validate_frozen_inputs(plan)
                play_final(plan, teams, ladder)
            final = plan["final"]
            result = inspect(
                PLAN_DIR / "final",
                final["manifest_sha256"],
                final["schedules"],
                final["seeds"],
                final["repeats"],
                final=True,
            )
            if result["identity"] != plan["identity"]:
                raise ValueError("Reserved journals differ from the frozen execution identity")
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.exit(2, f"Promotion evidence rejected: {exc}\n")
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
