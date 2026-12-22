"""Compare coverage of publicly executed replies in the previous matched and rated campaigns."""

import argparse
from collections import Counter
import json
from pathlib import Path
from offline import v5_full_game as base, v5_reply_study as study

OUT = Path("runs/v5_ablation/replies")
OLD = Path("runs/v5_full_game")


def compress(row):
    if row["status"] != "ok":
        return dict(status=row["status"], reason=row["reason"])
    if not row["belief_hash_matches"]:
        raise ValueError("Wrong belief at replay prefix")
    used = [w for w in row["worlds"] if w["used"]]
    if not used:
        raise ValueError("No queried reply worlds")
    kinds = [x["kind"] for x in row["components"]]

    def hits(labels):
        return {
            stage: any(label[stage] for label in labels)
            for stage in ("legal", "fetched", "selected")
        }

    slots = [
        dict(kind=k, **hits([w["slots"][i] for w in used]))
        for i, k in enumerate(kinds)
        if k in ("move", "switch")
    ]
    if "unknown" not in kinds:
        slots.append(dict(kind="joint", **hits([w["joint"] for w in used])))
    return dict(status="ok", turn=row["turn"], slots=slots)


def offline(worker, model, spec, teams, leg):
    tag = f"transfer-{spec['pair']}-{leg['selective_seat']}"
    game = base.PublicGame(worker, tag, teams, spec["simulator_seed"], base.BUDGET)
    try:
        for group in leg["steps"]:
            game.step({x["side"]: x["choice"] for x in group})
        lines = game.battle.log("spectator")
        if base.log_digest(lines) != leg["public_log_sha256"]:
            raise ValueError("Previous game replay mismatch")
        records, _, labels, error = study.audit.protocol_evidence(
            dict(battle_tag=tag, player_side="p1", messages=[line.split("|") for line in lines])
        )
        turns = {r["turn"]: r for r in records.values()}
    finally:
        game.close()
    game = base.PublicGame(worker, tag + "-rank", teams, spec["simulator_seed"], base.BUDGET)
    study.bind_own_team(teams[0])
    rows = []
    try:
        for group in leg["steps"]:
            for x in group:
                if x["side"] or not x["search_requested"]:
                    continue
                if any(x[k] != v for k, v in base.snapshot(game, 0).items()):
                    raise ValueError("Prefix mismatch")
                view = game.db.battles["p1"]
                worlds, _, _ = study.capture_candidates(
                    view, teams[0], model, game.memory[0], game.history[0]
                )
                if x["turn"] not in turns:
                    rows.append(dict(status="excluded", reason=error or "no_public_label"))
                    continue
                components = study.audit.observed_components(turns[x["turn"]], labels)
                rows.append(
                    compress(
                        dict(
                            status="ok",
                            turn=x["turn"],
                            components=components,
                            worlds=study.world_rows(worlds, components),
                            belief_hash_matches=True,
                        )
                    )
                )
            game.step({x["side"]: x["choice"] for x in group})
        return rows
    finally:
        game.close()


def summarize(rows):
    result = {}
    for arm in [*sorted({game["arm"] for game in rows}), "all"]:
        group = [row for game in rows if arm in ("all", game["arm"]) for row in game["rows"]]
        report = dict(status=Counter(r["status"] for r in group))
        for kind in ("move", "switch", "joint"):
            slots = [s for r in group for s in r.get("slots", []) if s["kind"] == kind]
            report[kind] = dict(
                n=len(slots),
                **{
                    stage: sum(s[stage] for s in slots)
                    for stage in ("legal", "fetched", "selected")
                },
            )
        result[arm] = report
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", choices=("rated", "simulated", "ablation"))
    a = parser.parse_args()
    base.torch.set_num_threads(1)
    base.readiness()
    OUT.mkdir(parents=True, exist_ok=True)
    if base.digest(base.CHECKPOINT) != base.LADDER_SHA256:
        raise ValueError("Unexpected parent")
    model = base.load_parent(base.CHECKPOINT)
    results = []

    def emit(tag, arm, rows):
        results.append(dict(tag=tag, arm=arm, rows=rows))
        if len(results) % 10 == 0 or len(results) == 1:
            print(len(results), summarize(results)["all"], flush=True)
        if any(row["status"] == "error" for row in rows):
            raise ValueError([row for row in rows if row["status"] == "error"][:2])

    if a.source in ("rated", "ablation"):
        from functools import partial
        from unittest.mock import patch

        folder = "ladder-v5-search-ab" if a.source == "rated" else "ladder-v5-ablation"
        for line in (Path("runs") / folder / "ladder.jsonl").read_text().splitlines():
            r = json.loads(line)
            bundle = json.loads(Path(r["state_replay_path"]).read_text())
            trace = json.loads(Path(r["trace_path"]).read_text())
            settings = r["rust_search_settings"]
            arm = settings.get(
                "ablation", "combined" if settings["selective_blend"] else "original"
            )
            cutoff = 0.0 if arm in ("combined", "width") else 0.01
            with patch.object(
                study.search,
                "search_public_rust",
                partial(base.search_public_rust, min_prior_prob=cutoff),
            ):
                rows = study.replay_game(bundle, trace, model)
            emit(
                r["battle_tag"],
                arm,
                [compress(row) for row in rows],
            )
        assert len(results) == (200 if a.source == "rated" else 270)
    else:
        plan = json.loads((OLD / "plan.json").read_text())
        _, pool = base.load_pools()
        assert base.json_digest(pool) == plan["pool_sha256"]
        with base.ReplicaRustWorker() as worker:
            for spec in plan["schedule"]:
                row = base.load_pair(
                    base.pair_path(OLD, spec["pair"]), spec, base.json_digest(plan)
                )
                teams = [base.TEAM.read_text().strip(), pool[spec["opponent"]][0]]
                for leg in row["legs"]:
                    emit(
                        [spec["pair"], leg["selective_seat"]],
                        "original" if leg["selective_seat"] else "combined",
                        offline(worker, model, spec, teams, leg),
                    )
        assert len(results) == 192
    base.save_json(OUT / (a.source + ".json"), dict(summary=summarize(results), results=results))


if __name__ == "__main__":
    main()
