"""Summarize saved V5 runs without starting battles or loading checkpoints."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from html import escape
import json
from math import isclose, log10, sqrt
from pathlib import Path
from statistics import mean, median, quantiles

from selfplay.v5_rollouts import MANIFEST, pools, roster

LABELS = {
    "v5_vs_v4": "Original V5 vs V4",
    "v5_vs_champion": "Original V5 vs champion",
    "v4_vs_champion": "V4 vs champion",
    "low_vs_v5_combined": "Lower rate vs original V5 (both draws)",
    "low_vs_v5": "Lower rate vs original V5 (main draw)",
    "low_vs_v5_repeat": "Lower rate vs original V5 (repeat draw)",
    "low_vs_v4": "Lower rate vs V4",
    "low_vs_champion": "Lower rate vs champion",
    "low_gain_vs_v4": "Lower rate gain against V4",
    "low_gain_vs_champion": "Lower rate gain against champion",
}
TRAINING_LABELS = {"v4": "V4", "v5": "Original V5", "low": "Lower rate V5"}
COLORS = ["#186497", "#9d3b21", "#5e42a3"]
TRAIN_FIELDS = ("kl", "gradient", "entropy", "loss", "order_ce", "opponent_ce")


def load(path):
    return json.loads(path.read_text())


def read_evals(path):
    return {d["games"]: d for d in map(load, sorted(path.glob("eval_*.json")))}


def match_key(row):
    return tuple(row[key] for key in ("pair", "teams", "simulator_seed", "preview"))


def check_draw(a, b):
    if a["seed"] != b["seed"] or any(
        match_key(x) != match_key(y) for x, y in zip(a["results"], b["results"], strict=True)
    ):
        raise ValueError("Evaluation schedules differ")


def sample(rows, rosters, reference=None):
    if reference is None:
        reference = [0.0] * len(rows)
    return [
        (tuple(sorted(rosters[i] for i in row["teams"])), row["score"] - control)
        for row, control in zip(rows, reference, strict=True)
    ]


def estimate(terms):
    """Estimate a weighted sum of means, clustering across all terms by roster matchup."""
    residuals = defaultdict(float)
    score = 0.0
    for weight, rows in terms:
        average = mean(value for _, value in rows)
        score += weight * average
        for key, value in rows:
            residuals[key] += weight * (value - average) / len(rows)
    clusters = len(residuals)
    half = 1.96 * sqrt(sum(x**2 for x in residuals.values()) * clusters / (clusters - 1))
    return dict(score=score, approx_ci95=[score - half, score + half], matchup_blocks=clusters)


def summarize_eval(original, low, rosters):
    manifest = sha256(MANIFEST.read_bytes()).hexdigest()
    values, draws = {}, defaultdict(dict)
    for n, report in sorted(original.items()):
        comparisons = report["comparisons"] | low.get(n, {}).get("comparisons", {})
        if n in low:
            differences = {
                key for key, value in low[n]["config"].items() if value != report["config"].get(key)
            }
            if differences != {"history_lr", "experiment_source"}:
                raise ValueError(f"Training configuration changed at {n}")
        reference = comparisons["v5_vs_v4"]
        block = {}
        for name, result in comparisons.items():
            if result["manifest"] != manifest:
                raise ValueError("Evaluation roster manifest changed")
            if name != "low_vs_v5_repeat":
                check_draw(reference, result)
            rows = sample(result["results"], rosters)
            check = estimate([(1, rows)])
            limits = [max(0.0, check["approx_ci95"][0]), min(1.0, check["approx_ci95"][1])]
            if (
                check["matchup_blocks"] != result["matchup_blocks"]
                or not isclose(check["score"], result["score"], abs_tol=1e-12)
                or not all(
                    isclose(a, b) for a, b in zip(limits, result["approx_ci95"], strict=True)
                )
            ):
                raise ValueError("Saved score or roster interval disagrees with its raw results")
            draws[name][n] = rows
            block[name] = {k: v for k, v in result.items() if k != "results"}
        if "low_vs_v5_repeat" in comparisons:
            main = comparisons["low_vs_v5"]
            repeat = comparisons["low_vs_v5_repeat"]
            if main["seed"] == repeat["seed"]:
                raise ValueError("Repeat uses the main evaluation seed")
            name = "low_vs_v5_combined"
            rows = draws["low_vs_v5"][n] + draws["low_vs_v5_repeat"][n]
            draws[name][n] = rows
            block[name] = estimate([(1, rows)]) | {"games": 2 * len(rows)}
        if n in low:
            for opponent in ("v4", "champion"):
                candidate = comparisons[f"low_vs_{opponent}"]["results"]
                control = comparisons[f"v5_vs_{opponent}"]["results"]
                name = f"low_gain_vs_{opponent}"
                rows = sample(candidate, rosters, [row["score"] for row in control])
                draws[name][n] = rows
                block[name] = estimate([(1, rows)]) | {"games_per_arm": 2 * len(rows)}
        values[n] = block
    return values, draws


def compare_windows(draws, early, late):
    first = [(1 / len(early), draws[n]) for n in early]
    last = [(1 / len(late), draws[n]) for n in late]
    return {
        "early_games": early,
        "late_games": late,
        "early": estimate(first),
        "late": estimate(last),
        "change": estimate(last + [(-weight, rows) for weight, rows in first]),
    }


def summarize_training(original, low):
    histories = {arm: load(original / arm / "metrics.json") for arm in ("v4", "v5")}
    histories["low"] = load(low / "v5" / "metrics.json")
    reference = histories["v5"]
    for arm, rows in histories.items():
        if rows[0]["initial"] != reference[0]["initial"]:
            raise ValueError(f"Initial actions differ in {arm}")
        keys = ("games", "seed", "kind", "snapshot", "steps")
        if any(
            a[k] != b[k] for a, b in zip(rows, reference[: len(rows)], strict=True) for k in keys
        ):
            raise ValueError(f"Training schedule differs in {arm}")
    summary = {}
    for arm, rows in histories.items():
        windows = defaultdict(list)
        kinds = defaultdict(list)
        for row in rows:
            end = 8192 if row["games"] <= 8192 else (row["games"] + 99999) // 100000 * 100000
            windows[end].append(row)
            kinds[row["kind"]].append(row)
        summary[arm] = {
            "games": rows[-1]["games"],
            "batches": len(rows),
            "updates": sum(r["steps"] for r in rows),
            "decisions": sum(r["decisions"] for r in rows),
            "first_batch": {k: rows[0][k] for k in TRAIN_FIELDS},
            "league_games": dict(sum_role_games(rows)),
            "learner_scores": {
                kind: mean(r["learner_score"] for r in group) for kind, group in kinds.items()
            },
            "windows": {
                end: {
                    "batches": len(group),
                    "median": {k: median(r[k] for r in group) for k in TRAIN_FIELDS},
                    "p95_kl": quantiles([r["kl"] for r in group], n=20)[-1],
                }
                for end, group in windows.items()
            },
        }
    return summary


def sum_role_games(rows):
    by_role = Counter()
    prior = 0
    for row in rows:
        by_role[row["kind"]] += row["games"] - prior
        prior = row["games"]
    return by_role


def chart(series, ticks, value, title, reference=None):
    """Draw a small accessible chart with tooltips and optional error bars."""
    width, height = 840, 275
    left, right, top, bottom = 62, 818, 20, 235
    low, high = ticks[0], ticks[-1]

    def sx(n):
        return left + (right - left) * n / 1_000_000

    def sy(y):
        return bottom - (bottom - top) * (y - low) / (high - low)

    svg = [f'<svg viewBox="0 0 {width} {height}" role="img" aria-label="{escape(title)}">']
    for tick in ticks:
        y = sy(tick)
        stroke = "#626779" if tick == reference else "#dfe5eb"
        svg.append(f'<path d="M{left} {y}H{right}" stroke="{stroke}"/>')
        svg.append(f'<text x="{left - 8}" y="{y + 4}" text-anchor="end">{value(tick)}</text>')
    for n in range(0, 1_000_001, 100_000):
        svg.append(f'<text x="{sx(n)}" y="254" text-anchor="middle">{n // 1000}k</text>')
    for (label, points), color in zip(series.items(), COLORS, strict=True):
        path = " ".join(f"{sx(n)},{sy(y)}" for n, (y, _) in points.items())
        svg.append(f'<polyline points="{path}" fill="none" stroke="{color}" stroke-width="2"/>')
        for n, (y, interval) in points.items():
            x = sx(n)
            if interval:
                lo, hi = sorted(map(sy, interval))
                svg.append(
                    f'<path d="M{x} {lo}V{hi} M{x - 3} {lo}h6 M{x - 3} {hi}h6" stroke="{color}"/>'
                )
            svg.append(
                f'<circle cx="{x}" cy="{sy(y)}" r="4" fill="{color}"><title>'
                f"{escape(label)}, {n:,} games, {value(y)}</title></circle>"
            )
    svg.append("</svg>")
    legend = " · ".join(
        f'<span style="color:{color}">{escape(label)}</span>'
        for label, color in zip(series, COLORS, strict=True)
    )
    return f'<h2>{escape(title)}</h2><p class="legend">{legend}</p>' + "".join(svg)


def score_text(result, fmt=lambda value: f"{value:.2%}"):
    lo, hi = result["approx_ci95"]
    return f"{fmt(result['score'])} ({fmt(lo)} to {fmt(hi)})"


def table(headers, rows):
    return (
        "<div class=table><table><thead><tr>"
        + "".join(f"<th>{escape(str(item))}</th>" for item in headers)
        + "</tr></thead><tbody>"
        + "".join(
            "<tr>" + "".join(f"<td>{escape(str(item))}</td>" for item in row) + "</tr>"
            for row in rows
        )
        + "</tbody></table></div>"
    )


def render(summary):
    evals = summary["evaluations"]
    training = summary["training"]
    change = summary["window_comparisons"]
    parts = [
        """<!DOCTYPE html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>V5 learning curves</title><style>
body {margin: auto; max-width: 1000px; padding: 28px; color: #202836; font: 16px/1.55 system-ui, sans-serif}
h2 {margin-top: 2.1rem} svg {width:100%; height:auto; font: 12px system-ui} .legend {font-weight: 650}
.table {overflow-x:auto} table {border-collapse: collapse; font-size: .87rem; font-variant-numeric: tabular-nums}
th,td {border-bottom: 1px solid #e0e5ed; padding: 7px 11px; text-align:right; white-space: nowrap}
th:first-child,td:first-child {text-align:left} th {background:#edf1f6}
</style><main><h1>V5 learning curves</h1>"""
    ]
    final = evals[max(evals)]
    last_low = next(row for _, row in reversed(list(evals.items())) if "low_vs_v5_combined" in row)
    parts.append(
        f"<p>Original V5 ended at {score_text(final['v5_vs_v4'])} against V4. Its score held near "
        "42% across the early and late windows. Lowering the history learning rate helped V5 recover "
        "much of that gap. At its final checkpoint the lower rate scored "
        f"{score_text(last_low['low_vs_v5_combined'])} against original V5 and "
        f"{score_text(last_low['low_vs_v4'])} against V4.</p>"
    )
    parts.append("""<p>Seat-swapped policy evaluations use fixed champion team preview and direct move choices with search disabled.
Error bars and table ranges show approximate 95% intervals, grouped by roster matchup.
They describe the arena sample for one training seed and are unadjusted for multiple checkpoints.
The first 8,192-game check used 128 evaluation games per comparison and appears in the tables.</p>""")
    groups = [
        (
            "Original campaign",
            ("v5_vs_v4", "v5_vs_champion", "v4_vs_champion"),
            [0.35, 0.4, 0.45, 0.5, 0.55, 0.6],
        ),
        (
            "Lower history learning rate",
            ("low_vs_v5_combined", "low_vs_v4", "low_vs_champion"),
            [0.4, 0.45, 0.5, 0.55, 0.6, 0.65],
        ),
    ]
    for title, keys, ticks in groups:
        parts.append(
            chart(
                {
                    LABELS[key]: {
                        n: (row[key]["score"], row[key]["approx_ci95"])
                        for n, row in evals.items()
                        if n >= 100000 and key in row
                    }
                    for key in keys
                },
                ticks,
                lambda x: f"{x:.0%}",
                title,
                0.5,
            )
        )
        columns = (*keys, "low_vs_v5", "low_vs_v5_repeat") if keys[0].startswith("low_") else keys
        parts.append(
            table(
                ["Training games", *(LABELS[key] for key in columns)],
                [
                    [
                        f"{n:,}",
                        *(
                            f"{score_text(row[key])}, {row[key]['games']:,} games"
                            if key in row
                            else "—"
                            for key in columns
                        ),
                    ]
                    for n, row in evals.items()
                    if any(key in row for key in columns)
                ],
            )
        )

    def points(x):
        return f"{x * 100:+.2f} pp"

    parts.append(
        "<h2>Changes across checkpoints</h2><p>Each checkpoint has equal weight within its window. "
        "Changes are in percentage points (pp). Changing seeds and the shared pool permit a comparison of "
        "the sampled periods while leaving training-seed and pool-to-pool uncertainty unmeasured.</p>"
    )
    parts.append(
        table(
            ["Comparison", "Early", "Late", "Early score", "Late score", "Change"],
            [
                [
                    LABELS[key],
                    "–".join(f"{n // 1000}k" for n in (r["early_games"][0], r["early_games"][-1])),
                    "–".join(f"{n // 1000}k" for n in (r["late_games"][0], r["late_games"][-1])),
                    score_text(r["early"]),
                    score_text(r["late"]),
                    score_text(r["change"], points),
                ]
                for key, r in change.items()
            ],
        )
    )
    parts.append(
        "<h2>Matched improvement over original V5</h2><p>Each comparison subtracts the "
        "original V5 score from the lower-rate V5 score for the same teams, simulator seed, "
        "preview and seat swap. A positive number means the lower rate improved the score "
        "against that opponent.</p>"
    )
    parts.append(
        table(
            ["Training games", LABELS["low_gain_vs_v4"], LABELS["low_gain_vs_champion"]],
            [
                [
                    f"{n:,}",
                    score_text(row["low_gain_vs_v4"], points),
                    score_text(row["low_gain_vs_champion"], points),
                ]
                for n, row in evals.items()
                if "low_gain_vs_v4" in row
            ],
        )
    )
    parts.append(
        table(
            ["Learner", "Training games", "Optimizer steps", "Decision rows"],
            [
                [
                    TRAINING_LABELS[arm],
                    f"{d['games']:,}",
                    f"{d['updates']:,}",
                    f"{d['decisions']:,}",
                ]
                for arm, d in training.items()
            ],
        )
    )
    parts.append(
        "<p>The two original arms used the same number of games and optimizer steps. "
        "The number of decision rows differed because the policies played different games "
        "from identical starting draws.</p>"
    )
    parts.append(
        chart(
            {
                TRAINING_LABELS[arm]: {
                    n: (log10(row["median"]["kl"]), None) for n, row in data["windows"].items()
                }
                for arm, data in training.items()
            },
            [-4, -3, -2, -1],
            lambda v: f"{10**v:g}",
            "Median update size by training window",
        )
    )
    parts.append(
        "<p>Update size is approximate Kullback–Leibler (KL) divergence, which estimates how far the "
        "updated move probabilities moved from their rollout values. Each point is a window median "
        "on a logarithmic scale. A smaller update can stabilize training while the arena score "
        "measures strength. First-batch KL was "
        + ", ".join(
            f"{TRAINING_LABELS[arm]} {d['first_batch']['kl']:.5f}" for arm, d in training.items()
        )
        + ".</p>"
    )
    parts.append(
        table(
            [
                "Model",
                "Through",
                "Batches",
                "Median KL",
                "95th percentile KL",
                "Gradient",
                "Entropy",
                "Loss",
                "Order loss",
                "Opponent action loss",
            ],
            [
                [
                    TRAINING_LABELS[arm],
                    f"{n:,}",
                    r["batches"],
                    f"{r['median']['kl']:.5f}",
                    f"{r['p95_kl']:.5f}",
                    *(f"{r['median'][k]:.4f}" for k in TRAIN_FIELDS[1:]),
                ]
                for arm, data in training.items()
                for n, r in data["windows"].items()
            ],
        )
    )
    parts.append("""<p>The first window covers 0–8,192 games. The next covers the remainder
to 100,000, followed by 100,000-game windows. Gradient is the norm before clipping and entropy
describes how spread out the policy's choices are. Loss includes different terms in V4 and V5.
Order and opponent action losses apply to V5.</p>
<p>Optimizer learning rates were constant. The original board used 0.00001 and new parameters
used 0.0005. In the lower-rate run the history projection alone used 0.00005.
Training seeds, batch sizes, step counts and opponent snapshot ages match over the common
period. Each learner faced its own past weights.</p></main></html>""")
    return "\n".join(parts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original", type=Path, default=Path("runs/v5_campaign_long"))
    parser.add_argument("--low", type=Path, default=Path("runs/v5_history_rate"))
    parser.add_argument("--out", type=Path, default=Path("runs/v5_diagnosis/curves"))
    args = parser.parse_args()
    rosters = [roster(team) for team, _ in pools()["test"]]
    evals, draws = summarize_eval(read_evals(args.original), read_evals(args.low), rosters)
    comparisons = {}
    for key in ("v5_vs_v4", "v5_vs_champion", "v4_vs_champion"):
        comparisons[key] = compare_windows(
            draws[key], [100000, 200000, 300000, 400000], [700000, 800000, 900000, 1000000]
        )
    for key in ("low_vs_v5_combined", "low_vs_v4", "low_vs_champion"):
        comparisons[key] = compare_windows(
            draws[key], [100000, 200000, 300000], [400000, 500000, 600000]
        )
    summary = {
        "evaluations": evals,
        "window_comparisons": comparisons,
        "training": summarize_training(args.original, args.low),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.with_suffix(".json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    args.out.with_suffix(".html").write_text(render(summary) + "\n")


if __name__ == "__main__":
    main()
