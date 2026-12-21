"""Verify matched midgame artifacts and derive outcome, ranking and coverage comparisons."""

from __future__ import annotations

import argparse
from collections import Counter
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from offline.v52_audit import interval
from offline.v5_midgame import root_schedule, raw_first
from offline.v5_midgame_search import (
    FORECAST_SOURCE,
    MODES,
    alternative_columns,
    fit_forecasts,
    forecast,
    solver_rows,
)
from offline.v5_opening_study import CHECKPOINT, TEAM, choose_opening
from selfplay.v5_rollouts import readiness, roster
from selfplay.v5_teacher import digest, json_digest, load_pools, save_json
from selfplay.v5_teacher_data import PublicGame, SearchBudget
from vgc.rl.replica_engine import ReplicaRustWorker
from vgc.rl.rust_search import _base_species_id, select_search_action_index
from vgc.rl.v5_live import load_live_rust_policy


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify(folder, replay=True):
    result = json.loads((folder / "results.json").read_text())
    before = json.loads((folder / "roots.json").read_text())
    plan = json.loads((folder / "plan.json").read_text())
    require(plan == result["plan"] == before["plan"], "Plan drift")
    for path, expected in plan["sources"].items():
        require(digest(path) == expected, f"Source drift: {path}")
    require(
        digest(CHECKPOINT) == plan["checkpoint_sha256"] and digest(TEAM) == plan["team_sha256"],
        "Frozen input drift",
    )
    require(digest(FORECAST_SOURCE) == plan["forecast_source_sha256"], "Calibration input drift")
    _, pool = load_pools()
    require(json_digest(pool) == plan["pool_sha256"], "Held-out pool drift")
    schedule = root_schedule(pool, plan["opponents"], plan["turns"], plan["seed"])
    require(schedule == plan["schedule"], "Source-game schedule drift")
    fit = fit_forecasts(plan["checkpoint_sha256"])
    require(
        fit["frozen_cutoff"] == plan["forecast"]["frozen_cutoff"]
        and fit["public_cutoff"] == plan["forecast"]["public_cutoff"],
        "Calibration cutoff drift",
    )
    np.testing.assert_array_equal(
        np.concatenate(fit["model"]), np.concatenate(plan["forecast"]["model"])
    )
    rows = result["rows"]
    repeats = plan["repeats"]
    require(len(rows) == len(schedule) == len(before["rows"]), "Missing roots")
    rng = np.random.default_rng(plan["terminal_seed"])
    seeds = rng.integers(1, 65536, (len(rows), repeats, 4)).tolist()
    actions = rng.integers(0, 2**63, (len(rows), repeats)).tolist()
    branches = 0
    for i, (row, old, spec) in enumerate(zip(rows, before["rows"], schedule, strict=True)):
        require(
            all(row[k] == v for k, v in old.items()),
            "Search choice changed after terminal outcomes",
        )
        require(all(row[k] == v for k, v in spec.items()), "Root schedule drift")
        require(row["roster"] == list(roster(pool[spec["opponent"]][0])), "Roster identity drift")
        arng = np.random.default_rng(spec["collection_seed"])
        require(
            int(arng.integers(0, 2**31, row["attempt"] + 1)[-1]) == row["game_seed"],
            "Collection attempt drift",
        )
        require(
            row["terminal_simulator_seeds"] == seeds[i]
            and row["terminal_action_seeds"] == actions[i],
            "Independent terminal seed drift",
        )
        require(
            len(row["opponent_replies"]) == repeats == len(row["opponent_reply_signatures"]),
            "Incomplete opponent samples",
        )
        candidates = row["candidates"]
        require(
            len(set(candidates)) == len(candidates) and candidates[0] == row["raw"],
            "Invalid own candidate set",
        )
        points = np.asarray(row["terminal"])
        require(
            points.shape == (repeats, len(candidates)) and np.isin(points, [0, 0.5, 1]).all(),
            "Invalid terminal outcomes",
        )
        branches += repeats * len(candidates)
        baseline = row["searches"]["incumbent"]
        forecast_slots = row["predictions"]["slots"]
        predictions = {
            mode: {int(k): v for k, v in row["predictions"][mode].items()}
            for mode in ("frozen_reserve", "public_reserve")
        }
        for slot, info in forecast_slots.items():
            for mode, key in (("frozen_reserve", "frozen"), ("public_reserve", "public")):
                cutoff = plan["forecast"][key + "_cutoff"]
                require(
                    (int(slot) in predictions[mode]) == (info[key] >= cutoff),
                    "Forecast reservation cutoff drift",
                )
        for mode in MODES:
            record = row["searches"][mode]
            require(
                record["actions"] == baseline["actions"]
                and record["mapped_actions"] == baseline["mapped_actions"],
                "Own candidates changed",
            )
            require(
                record["choice"] in candidates and len(record["worlds"]) == len(baseline["worlds"]),
                "Invalid selected action/world count",
            )
            probs = np.asarray(record["probabilities"])
            require(
                np.isfinite(probs).all() and (probs >= 0).all() and np.isclose(probs.sum(), 1.0),
                "Malformed solver strategy",
            )
            if record["fallback"]:
                require(record["choice"] == row["raw"], "Mapping fallback drift")
            else:
                mapped = {}
                for wire, p in zip(record["mapped_actions"], probs, strict=True):
                    if p > 0:
                        require(wire is not None, "Positive mass on unmapped own candidate")
                        mapped[wire] = mapped.get(wire, 0.0) + float(p)
                srng = np.random.default_rng(spec["search_seed"])
                srng.integers(0, 2**31)
                chosen = list(mapped)[
                    select_search_action_index(
                        SimpleNamespace(probabilities=list(mapped.values())), srng
                    )
                ]
                require(chosen == record["choice"], "Search choice cannot be regenerated")
            for a, b in zip(baseline["worlds"], record["worlds"], strict=True):
                for key in (
                    "ordinal",
                    "weight",
                    "obs_sha256",
                    "fetched",
                    "fetched_priors",
                    "signatures",
                ):
                    require(a[key] == b[key], "Public hypothetical worlds changed")
                want = (
                    a["columns"]
                    if mode == "incumbent"
                    else alternative_columns(a, mode, predictions)
                )
                require(
                    want == b["columns"] and len(a["columns"]) == len(b["columns"]),
                    "Reply budget or selection drift",
                )
                mat = np.asarray(b["matrix"])
                require(
                    mat.shape == (len(record["actions"]), len(b["columns"]))
                    and np.isfinite(mat).all(),
                    "Malformed captured payoff matrix",
                )
                require(
                    np.isclose(sum(b["strategy"]), 1.0) and min(b["priors"]) > 0,
                    "Malformed opponent strategy",
                )
            if record["reused"]:
                require(
                    record["worlds"] == baseline["worlds"]
                    and record["choice"] == baseline["choice"],
                    "Changed reply selection reused incumbent",
                )
            proxy = SimpleNamespace(
                actions=record["actions"],
                opponent_probabilities=[w["strategy"] for w in record["worlds"]],
            )
            derived = solver_rows(proxy, record["worlds"], record["worst_case_weight"])
            for key, value in derived.items():
                np.testing.assert_array_equal(value, record["values"][key])
    require(branches == result["distinct_terminal_branches"], "Terminal branch count drift")
    if replay:
        readiness()
        model = load_live_rust_policy(CHECKPOINT, device="cpu", auto_expand_dex=False)
        team = TEAM.read_text().strip()
        with ReplicaRustWorker() as worker:
            for i, row in enumerate(rows):
                side = row["side"]
                opponent = pool[row["opponent"]][0]
                teams = [team, opponent] if side == 0 else [opponent, team]
                game = PublicGame(
                    worker,
                    f"verify-midgame-{i}",
                    teams,
                    row["simulator_seed"],
                    SearchBudget(**plan["budget"]),
                )
                try:
                    game.step(dict(enumerate(row["preview"])))
                    for choice in row["trace"]:
                        game.step({s: w for s, w in enumerate(choice) if w is not None})
                    require(game.battle.turn == row["realized_turn"], "Replayed root turn drift")
                    require(
                        sha256(game.observation(side)[0].tobytes()).hexdigest()
                        == row["obs_sha256"],
                        "Replayed public observation drift",
                    )
                    require(
                        raw_first(game, side, model) == row["raw"], "Replayed policy choice drift"
                    )
                    require(
                        json_digest(forecast(game, side, model, fit))
                        == json_digest(row["predictions"]),
                        "Replayed public forecast drift",
                    )
                    if i % 24 == 0:
                        # The matrix capture wrapper must not perturb the actual incumbent.
                        choice, audit = choose_opening(
                            game,
                            side,
                            model,
                            row["search_seed"],
                            SearchBudget(**plan["budget"]),
                            row["raw"],
                        )
                        incumbent = row["searches"]["incumbent"]
                        require(
                            choice == incumbent["choice"]
                            and audit["candidate_actions"] == incumbent["actions"]
                            and audit["fallback"] == incumbent["fallback"]
                            and audit["value"] == incumbent["value"],
                            "Unwrapped incumbent search drift",
                        )
                        np.testing.assert_array_equal(
                            audit["candidate_probs"], incumbent["probabilities"]
                        )
                finally:
                    game.close()
    return result


def identity(sig):
    kind = sig[0]
    if kind == "move":
        return kind, sig[1], sig[3]
    if kind == "switch":
        return kind, _base_species_id(sig[1])
    return (kind,)


def reply_coverage(row, mode):
    replies = []
    for world in row["searches"][mode]["worlds"]:
        for wire in world["columns"]:
            if wire in world["signatures"]:
                replies.append(tuple(identity(sig) for sig in world["signatures"][wire]))
    joint = []
    switches = []
    for truth in row["opponent_reply_signatures"]:
        actual = tuple(identity(sig) for sig in truth)
        joint.append(actual in replies)
        for slot, sig in enumerate(actual):
            if sig[0] == "switch":
                switches.append(any(reply[slot] == sig for reply in replies))
    return joint, switches


def forecast_metrics(rows):
    probs = {k: [] for k in ("frozen", "public")}
    flags = {k: [] for k in probs}
    labels = []
    root_groups, brier_changes, nll_changes = [], [], []
    for row in rows:
        before = len(labels)
        for slot, info in row["predictions"]["slots"].items():
            for reply in row["opponent_reply_signatures"]:
                kind = reply[int(slot)][0]
                if kind not in ("move", "switch"):
                    continue
                labels.append(int(kind == "switch"))
                for mode in probs:
                    probs[mode].append(info[mode])
                    flags[mode].append(slot in row["predictions"][mode + "_reserve"])
        if len(labels) > before:
            y = np.asarray(labels[before:])
            a, b = [
                np.clip(np.asarray(probs[mode][before:]), 1e-7, 1 - 1e-7)
                for mode in ("frozen", "public")
            ]
            brier_changes.append(float(np.mean((y - b) ** 2 - (y - a) ** 2)))
            nll_changes.append(
                float(np.mean(-y * np.log(b / a) - (1 - y) * np.log((1 - b) / (1 - a))))
            )
            root_groups.append(tuple(row["roster"]))
    y = np.asarray(labels)
    result = dict(
        labels=len(y),
        switches=int(y.sum()),
        public_minus_frozen_brier=interval(np.asarray(brier_changes), root_groups),
        public_minus_frozen_nll=interval(np.asarray(nll_changes), root_groups),
    )
    for mode, values in probs.items():
        p = np.clip(np.asarray(values), 1e-7, 1 - 1e-7)
        chosen = np.asarray(flags[mode], dtype=bool)
        tp = int(np.sum(chosen & (y == 1)))
        fp = int(np.sum(chosen & (y == 0)))
        result[mode] = dict(
            mean_probability=float(p.mean()),
            brier=float(np.mean((y - p) ** 2)),
            nll=float(-np.mean(y * np.log(p) + (1 - y) * np.log1p(-p))),
            true_switches=tp,
            false_switches=fp,
        )
    return result


def rank_estimators(rows, points, mode, groups):
    """Independent terminal preference agreement for each matrix scoring rule."""
    output = {}
    for estimator in ("expected", "worst", "equilibrium"):
        ratios, block_ids, top_gain = [], [], []
        total, correct = 0, 0
        for i, (row, p) in enumerate(zip(rows, points, strict=True)):
            record = row["searches"][mode]
            score = np.asarray(record["values"][estimator])
            mapped = {
                wire: j for j, wire in enumerate(record["mapped_actions"]) if wire is not None
            }
            if not mapped:
                continue
            top = max(mapped, key=lambda w: score[mapped[w]])
            top_gain.append(p[:, row["candidates"].index(top)].mean() - p[:, 0].mean())
            outcomes = {wire: p[:, row["candidates"].index(wire)].mean() for wire in mapped}
            signs = []
            for a, b in combinations(mapped, 2):
                pred = score[mapped[a]] - score[mapped[b]]
                actual = outcomes[a] - outcomes[b]
                if pred != 0 and actual != 0:
                    signs.append(int(pred * actual > 0))
            total += len(signs)
            correct += sum(signs)
            if signs:
                ratios.append(float(np.mean(signs)))
                block_ids.append(groups[i])
        output[estimator] = dict(
            comparisons=total,
            correct=correct,
            mean_root_agreement=interval(np.asarray(ratios), block_ids) if ratios else None,
            top_gain_vs_raw=interval(
                np.asarray(top_gain),
                [
                    g
                    for row, g in zip(rows, groups, strict=True)
                    if any(w is not None for w in row["searches"][mode]["mapped_actions"])
                ],
            )
            if top_gain
            else None,
        )
    return output


def summarize(rows):
    groups = [tuple(r["roster"]) for r in rows]
    points = [np.asarray(r["terminal"]) for r in rows]
    raw = np.array([p[:, 0].mean() for p in points])
    scores = {"raw": raw}
    headroom = []
    for p in points:
        a, b = np.split(p, 2, axis=0)
        headroom.append(
            0.5
            * (
                b[:, a.mean(0).argmax()].mean()
                - b[:, 0].mean()
                + a[:, b.mean(0).argmax()].mean()
                - a[:, 0].mean()
            )
        )
    result = dict(
        roots=len(rows),
        rosters=len(set(groups)),
        repeats=len(points[0]),
        realized_turns=dict(Counter(str(row["realized_turn"]) for row in rows)),
        rejected_source_attempts=dict(
            Counter(reason for row in rows for reason in row["rejected"])
        ),
        raw=float(raw.mean()),
        crossfit_candidate_headroom=interval(np.array(headroom), groups),
        forecast=forecast_metrics(rows),
        modes={},
    )
    cover = {mode: [reply_coverage(row, mode) for row in rows] for mode in MODES}
    for mode in MODES:
        selected = []
        soft = []
        soft_groups = []
        top_row = []
        top_groups = []
        agreements = []
        agreement_groups = []
        comparisons = matches = 0
        predicted = []
        observed = []
        for i, (row, p) in enumerate(zip(rows, points, strict=True)):
            r = row["searches"][mode]
            idx = row["candidates"].index(r["choice"])
            selected.append(p[:, idx].mean())
            values = np.asarray(r["values"]["equilibrium"])
            mapped = {wire: j for j, wire in enumerate(r["mapped_actions"]) if wire is not None}
            if mapped:
                rank = max(mapped, key=lambda wire: values[mapped[wire]])
                top_row.append(p[:, row["candidates"].index(rank)].mean() - raw[i])
                top_groups.append(groups[i])
            mass = np.asarray(r["probabilities"])
            if all(w is not None or q == 0 for w, q in zip(r["mapped_actions"], mass, strict=True)):
                soft.append(
                    sum(
                        q * p[:, row["candidates"].index(w)].mean()
                        for w, q in zip(r["mapped_actions"], mass, strict=True)
                        if w is not None
                    )
                    - raw[i]
                )
                soft_groups.append(groups[i])
            agree = []
            for a, b in combinations(mapped, 2):
                v = values[mapped[a]] - values[mapped[b]]
                z = (
                    p[:, row["candidates"].index(a)].mean()
                    - p[:, row["candidates"].index(b)].mean()
                )
                if v != 0 and z != 0:
                    agree.append(float(v * z > 0))
            if agree:
                agreements.append(float(np.mean(agree)))
                agreement_groups.append(groups[i])
                comparisons += len(agree)
                matches += int(sum(agree))
            if row["raw"] in mapped and r["choice"] in mapped:
                predicted.append(
                    float((values[mapped[r["choice"]]] - values[mapped[row["raw"]]]) / 2)
                )
                observed.append(float(p[:, idx].mean() - raw[i]))
        selected = np.asarray(selected)
        scores[mode] = selected
        joint = [np.mean(x[0]) for x in cover[mode]]
        slots = [hit for _, switches in cover[mode] for hit in switches]
        result["modes"][mode] = dict(
            score=float(selected.mean()),
            gain_vs_raw=interval(selected - raw, groups),
            choice_changed_vs_raw=sum(r["searches"][mode]["choice"] != r["raw"] for r in rows),
            fallback=sum(r["searches"][mode]["fallback"] for r in rows),
            rerun=sum(not r["searches"][mode]["reused"] for r in rows),
            worlds_changed=sum(
                a["columns"] != b["columns"]
                for r in rows
                for a, b in zip(
                    r["searches"]["incumbent"]["worlds"], r["searches"][mode]["worlds"], strict=True
                )
            ),
            joint_coverage=float(np.mean(joint)),
            joint_coverage_delta=interval(
                np.array(joint) - np.array([np.mean(x[0]) for x in cover["incumbent"]]), groups
            ),
            switch_coverage=dict(covered=int(sum(slots)), labels=len(slots)),
            row_rank_agreement=dict(
                matches=matches,
                comparisons=comparisons,
                root_mean=interval(np.asarray(agreements), agreement_groups)
                if agreements
                else None,
            ),
            matrix_top_gain=interval(np.asarray(top_row), top_groups) if top_row else None,
            ranking_estimators=rank_estimators(rows, points, mode, groups),
            soft_teacher_gain=interval(np.asarray(soft), soft_groups) if soft else None,
            chosen_predicted_gain=float(np.mean(predicted)) if predicted else None,
            chosen_observed_gain=float(np.mean(observed)) if observed else None,
            chosen_comparable_roots=len(predicted),
        )
    for mode in MODES[1:]:
        result["modes"][mode]["gain_vs_incumbent"] = interval(
            scores[mode] - scores["incumbent"], groups
        )
        result["modes"][mode]["choice_changed_vs_incumbent"] = sum(
            r["searches"][mode]["choice"] != r["searches"]["incumbent"]["choice"] for r in rows
        )
        changed = np.array(
            [r["searches"][mode]["choice"] != r["searches"]["incumbent"]["choice"] for r in rows]
        )
        if changed.any():
            result["modes"][mode]["changed_only_gain_vs_incumbent"] = interval(
                (scores[mode] - scores["incumbent"])[changed],
                [g for g, yes in zip(groups, changed, strict=True) if yes],
            )
    return result


def ci_text(result, scale=100):
    if result is None:
        return "unavailable"
    ci = result["ci95"]
    if ci is None:
        return f"{scale * result['gain']:+.2f} (interval unavailable)"
    return f"{scale * result['gain']:+.2f} [{scale * ci[0]:+.2f}, {scale * ci[1]:+.2f}]"


def format_report(result, summary):
    plan = result["plan"]
    lines = [
        "# Matched V5 midgame reply interventions",
        "",
        f"{summary['roots']} regular-turn roots across {summary['rosters']} opposing development rosters, "
        f"{plan['repeats']} independent paired terminal repeats and {result['distinct_terminal_branches']:,} distinct battles. "
        "All own action sets, public worlds, fetched opponent pairs and their priors were matched. "
        f"The source games reached turns {summary['realized_turns']}; rejected source attempts were {summary['rejected_source_attempts']}.",
        "",
        "| Search | Win points | Gain vs raw policy (pp, approx. 95% CI) | Gain vs incumbent (pp, approx. 95% CI) | Choices changed vs incumbent |",
        "|---|---:|---:|---:|---:|",
        f"| Raw policy | {summary['raw']:.2%} | — | — | — |",
    ]
    for mode, row in summary["modes"].items():
        lines.append(
            f"| {mode} | {row['score']:.2%} | {ci_text(row['gain_vs_raw'])} | {ci_text(row.get('gain_vs_incumbent')) if mode != 'incumbent' else '—'} | {row.get('choice_changed_vs_incumbent', 0)} |"
        )
    lines += [
        "",
        "Intervals group all repeated roots against the same opposing roster. No human counterfactuals enter these terminal estimates.",
        "",
        "| Search | Joint reply coverage | Switch identities covered | Worlds changed vs incumbent | Roots rerun | Mapping fallbacks |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for mode, row in summary["modes"].items():
        c = row["switch_coverage"]
        lines.append(
            f"| {mode} | {row['joint_coverage']:.2%} | {c['covered']}/{c['labels']} | {row['worlds_changed']} | {row['rerun']} | {row['fallback']} |"
        )
    f = summary["forecast"]
    lines += [
        "",
        "The opponent action identities here are independently sampled, actual model replies, with move targets omitted for the coverage comparison.",
        "",
        f"The simulated opponent submitted {f['switches']} switches among {f['labels']} scorable occupied-slot replies. "
        "Human-fitted probability calibration is evaluated on these distinct opponents.",
        "",
        "| Switch forecast | Mean switch probability | Brier | Negative log likelihood | Correct switch forecasts | False positives |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for mode in ("frozen", "public"):
        row = f[mode]
        lines.append(
            f"| {mode} | {row['mean_probability']:.2%} | {row['brier']:.4f} | {row['nll']:.4f} | {row['true_switches']} | {row['false_switches']} |"
        )
    lines += [
        "",
        f"Public minus frozen root-mean Brier change {ci_text(f['public_minus_frozen_brier'], 1)}; "
        f"negative log likelihood change {ci_text(f['public_minus_frozen_nll'], 1)}. Lower is better.",
        "",
        "| Search | Equilibrium utility direction agreement (resolved pairs) | Top utility gain vs raw, pp | Soft teacher distribution gain vs raw, pp |",
        "|---|---:|---:|---:|",
    ]
    for mode, row in summary["modes"].items():
        a = row["row_rank_agreement"]
        rate = a["matches"] / a["comparisons"] if a["comparisons"] else 0
        lines.append(
            f"| {mode} | {rate:.1%} ({a['matches']}/{a['comparisons']}) | {ci_text(row['matrix_top_gain'])} | {ci_text(row['soft_teacher_gain'])} |"
        )
    lines += [
        "",
        "Direction agreement excludes tied empirical or model preferences. The outcome estimates remain noisy with twelve terminal draws. "
        "The matrix utilities include the search's own-prior regularization and are not calibrated win probabilities. "
        "The soft distribution gain averages the independent terminal outcomes using the original search action probabilities.",
        "",
        f"Cross-fitted candidate-set headroom was {ci_text(summary['crossfit_candidate_headroom'])} percentage points versus raw policy. "
        "This retrospective chooser uses half the repeats to select a candidate and the other half to test it, then swaps halves. "
        "It is evidence about candidate quality rather than a deployable action selector.",
        "",
        f"Root selection took {result['root_seconds']:.1f} seconds and terminal continuation took {result['continuation_seconds']:.1f} seconds on CPU. "
        "All pre-terminal selections, source-game replays, forecasts, matrix arithmetic and independent random draws passed verification, including sampled unwrapped incumbent reruns. "
        "The final holdout is untouched. These results apply to model-generated midgame positions and the tested public search budget, which is smaller than the resumed live budget.",
        "",
    ]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    result = verify(args.folder)
    summary = summarize(result["rows"])
    save_json(args.folder / "summary.json", summary)
    (args.folder / "report.md").write_text(format_report(result, summary))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
