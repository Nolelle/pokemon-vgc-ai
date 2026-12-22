"""Independently check a completed V5 teacher pilot and write its derived report."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from offline.v5_teacher_arena import schedule, summarize
from selfplay.v5_rollouts import roster
from selfplay.v5_teacher import digest, json_digest, load_pools
from selfplay.v5_teacher_data import agreement, game_schedule
from vgc.rl.context_order import CONTEXT_OBS_SIZE
from vgc.rl.v5_live import load_live_rust_policy


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify(out):
    plan = json.loads((out / "plan.json").read_text())
    training = json.loads((out / "training.json").read_text())
    evaluation = json.loads((out / "evaluation.json").read_text())
    require(plan == evaluation["plan"], "Evaluation plan changed")
    for path, expected in plan["sources"].items():
        require(digest(path) == expected, f"Source changed: {path}")
    require(digest(plan["checkpoint"]) == plan["checkpoint_sha256"], "Checkpoint changed")
    for name in ("teacher", "trajectory", "training"):
        suffix = ".json" if name == "training" else ".pt"
        require(
            digest(out / f"{name}{suffix}") == evaluation[f"{name}_sha256"],
            f"Artifact changed: {name}",
        )
    train, eval_pool = load_pools()
    require(json_digest(train) == plan["train_pool_sha256"], "Training pool changed")
    require(json_digest(eval_pool) == plan["eval_pool_sha256"], "Evaluation pool changed")
    data = torch.load(out / "teacher.pt", map_location="cpu", weights_only=True)
    trajectory = torch.load(out / "trajectory.pt", map_location="cpu", weights_only=True)
    require(plan == data["plan"] == trajectory["plan"], "Trajectory or dataset plan changed")
    expected = game_schedule(train, plan["train_games"], plan["seed"])
    require(
        expected == data["schedule"] == trajectory["schedule"], "Training draw schedule changed"
    )
    records, counts = data["records"], data["counts"]
    r, pv = trajectory["turns"], trajectory["preview"]
    candidates = torch.where((r["opponent"] >= 0).all(1))[0].numpy()
    rng = np.random.default_rng(plan["teacher_seed"])
    selected = set(
        rng.choice(candidates, min(plan["max_roots"], len(candidates)), replace=False).tolist()
    )
    require(counts == training["teacher"], "Teacher accounting changed")
    require(
        counts["replayed"] == len(r["obs"]) and counts["attempted"] == len(selected),
        "Replay accounting mismatch",
    )
    require(
        8 <= counts["agreed"] == len(records) <= counts["mapped"] <= counts["attempted"],
        "Teacher label accounting mismatch",
    )
    require(
        counts["mapped"] * plan["teacher_repeats"]
        <= counts["search_calls"]
        <= counts["attempted"] * plan["teacher_repeats"],
        "Teacher call accounting mismatch",
    )
    require(len(pv["obs"]) == 2 * plan["train_games"], "Preview count mismatch")
    fingerprint = hashlib.sha256(
        r["actions"].numpy().tobytes() + pv["actions"].numpy().tobytes()
    ).hexdigest()
    weight = 0.0
    seen = set()
    for rec in records:
        row = rec["row"]
        require(row in selected and row not in seen, "Teacher row was not selected for this pilot")
        seen.add(row)
        target = rec["target"]
        require(
            rec["game"] == int(r["game"][row]) and rec["side"] == int(r["side"][row]),
            "Teacher root provenance mismatch",
        )
        require(
            target["obs"].shape == (CONTEXT_OBS_SIZE,)
            and torch.equal(target["obs"], r["obs"][row]),
            "Teacher observation differs from pre-action rollout",
        )
        require(len(rec["trials"]) == plan["teacher_repeats"], "Teacher repeats mismatch")
        _, probs, expected_weight = agreement([trial["probabilities"] for trial in rec["trials"]])
        require(
            np.isclose(rec["weight"], expected_weight) and expected_weight > 0,
            "Teacher confidence mismatch",
        )
        require(
            np.allclose(target["probabilities"].numpy(), probs),
            "Soft target differs from public search trials",
        )
        require(
            np.isclose(target["value"], np.mean([trial["value"] for trial in rec["trials"]])),
            "Value target mismatch",
        )
        require(
            all(1 <= t["worlds"] <= plan["search"]["worlds"] for t in rec["trials"]),
            "Teacher search width drift",
        )
        pairs = target["pairs"]
        require(
            target["mask0"][pairs[:, 0]].all().item()
            and target["mask1"].gather(1, pairs[:, 1:]).all().item(),
            "Teacher pair is illegal",
        )
        weight += rec["weight"]
    require(
        np.isclose(weight, training["student"]["effective_weight"]),
        "Effective teacher weight mismatch",
    )
    require(
        training["student"]["decisions"] == len(records)
        and training["control"]["decisions"] == len(r["obs"]),
        "Decision counts mismatch",
    )
    for name in ("control", "student"):
        stats = training[name]
        require(
            stats["initial_actions"] == fingerprint
            and stats["steps"] == 8
            and stats["games"] == plan["train_games"],
            "Matched update evidence mismatch",
        )
        path = out / f"{name}.pt"
        require(digest(path) == evaluation["policies"][name], f"Evaluated {name} changed")
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        require(
            checkpoint["plan"] == plan and checkpoint["stats"] == stats,
            "Trained checkpoint provenance mismatch",
        )
        model = load_live_rust_policy(path, auto_expand_dex=False)
        require(
            model.layers == plan["depth"] and model.move_scale == plan["move_scale"],
            "Output model architecture drift",
        )
    result = evaluation["results"]
    rosters = [roster(t) for t, _ in eval_pool]
    require([list(r) for r in rosters] == result["rosters"], "Evaluation rosters drift")
    matchups = schedule(eval_pool, plan["eval_pairs"], plan["evaluate_seed"])
    require(result["seed"] == plan["evaluate_seed"], "Incorrect evaluation seed")
    for rows in result["rows"].values():
        require(len(rows) == len(matchups), "Missing evaluation pair")
        for row, matchup in zip(rows, matchups, strict=True):
            require(
                all(row[k] == v for k, v in matchup.items()), "Evaluation draw schedule changed"
            )
    derived = summarize(result["rows"], rosters)
    require(
        derived == {k: result[k] for k in derived},
        "Saved evaluation summary differs from raw outcomes",
    )
    return plan, training, derived


def format_report(plan, training, evaluation):
    lines = [
        "# V5 C public-search teacher pilot",
        "",
        f"Frozen {plan['depth']}-layer C parent. Both training arms start from the same rollout of "
        f"{plan['train_games']} games and take eight optimizer steps. Both are evaluated against the frozen parent "
        f"on {plan['eval_pairs']} independent seat-swapped matchup draws from the expanded development pool.",
        "",
        "| Arm | Score | Approximate 95% interval | Search requests | Search fallbacks |",
        "|---|---:|---:|---:|---:|",
    ]
    for name, cell in evaluation["cells"].items():
        ci = cell["approx_ci95"]
        bounds = "Unavailable" if ci is None else f"{ci[0]:.1%}–{ci[1]:.1%}"
        lines.append(
            f"| {name.replace('_', ' ')} | {cell['score']:.1%} | {bounds} | {cell['move_search_requests']} | {cell['search_fallbacks']} |"
        )
    lines += [
        "",
        "| Paired difference | Score change | Approximate 95% interval |",
        "|---|---:|---:|",
    ]
    for name, diff in evaluation["comparisons"].items():
        ci = diff["approx_ci95"]
        bounds = "Unavailable" if ci is None else f"{ci[0]:+.1%} to {ci[1]:+.1%}"
        lines.append(f"| {name.replace('_', ' ')} | {diff['difference']:+.1%} | {bounds} |")
    counts = training["teacher"]
    lines += [
        "",
        f"Replayed {counts['replayed']} pre-action observations exactly. Retained {counts['agreed']} of "
        f"{counts['attempted']} sampled roots after {counts['search_calls']} search calls. "
        f"The sum of reliability weights was {training['student']['effective_weight']:.1f}.",
        "",
        "| Training arm | Decisions | Rollout seconds | Replay/search seconds | Update seconds | Total seconds |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for arm in ("control", "student"):
        s = training[arm]
        c, r, u = (s[k] for k in ("collect_seconds", "replay_search_seconds", "update_seconds"))
        lines.append(
            f"| {arm} | {s['decisions']} | {c:.2f} | {r:.2f} | {u:.2f} | {c + r + u:.2f} |"
        )
    lines += [
        "",
        "The comparison matches starting weights, game count, initial trajectories and optimizer updates. "
        "Teacher search adds computation and the arms use different decision counts. The reported timings enable "
        "a later equal-time comparison. Search estimates are regularized rollout values; agreement over draws "
        "measures stability under sampled randomness. The small development pilot supplies exploratory evidence "
        "without establishing public ladder strength or promotion readiness.",
        "",
    ]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    report = format_report(*verify(args.out))
    (args.out / "report.md").write_text(report)
    print(report)


if __name__ == "__main__":
    main()
