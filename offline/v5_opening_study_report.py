"""Verify and summarize a saved V5 public opening study without rerunning search."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from offline.v52_audit import interval
from offline.v5_opening_study import LEADS, METHODS, TEAM, opening_schedule, results_summary
from selfplay.v5_rollouts import roster
from selfplay.v5_teacher import digest, json_digest, load_pools
from vgc.rl.rust_search import select_search_action_index


def check(condition, message):
    if not condition:
        raise ValueError(message)


def verify(folder):
    plan = json.loads((folder / "plan.json").read_text())
    result = json.loads((folder / "results.json").read_text())
    check(plan == result["plan"], "Opening plan drift")
    check(digest(plan["checkpoint"]) == plan["checkpoint_sha256"], "Checkpoint drift")
    check(digest(TEAM) == plan["team_sha256"], "Ladder team drift")
    check(
        digest(Path("offline/v5_opening_study.py")) == plan["source_sha256"],
        "Opening study source drift",
    )
    _, pool = load_pools()
    check(json_digest(pool) == plan["pool_sha256"], "Evaluation pool drift")
    specs = opening_schedule(pool, plan["opponents"], plan["previews"], plan["seed"])
    check(specs == plan["schedule"], "Opening schedule drift")
    rows = result["rows"]
    repeats = plan["repeats"]
    check(len(rows) == len(specs), "Missing opening roots")
    check(plan["methods"] == list(METHODS), "Candidate method drift")
    rng = np.random.default_rng(plan["terminal_seed"])
    seeds = rng.integers(1, 65536, (len(rows), repeats, 4)).tolist()
    action_seeds = rng.integers(0, 2**63, (len(rows), repeats)).tolist()
    branches = 0
    for index, (row, spec) in enumerate(zip(rows, specs, strict=True)):
        check(all(row[k] == v for k, v in spec.items()), "Opening row schedule drift")
        check(
            row["opponent_roster"] == list(roster(pool[spec["opponent"]][0])),
            "Opponent roster mismatch",
        )
        check(tuple(row["our_brought"][:2]) == LEADS[row["lead"]], "Own opening leads drift")
        check(
            seeds[index] == row["terminal_simulator_seeds"]
            and action_seeds[index] == row["terminal_action_seeds"],
            "Terminal seed drift",
        )
        check(row["candidates"][:2] == row["policy_wires"][:2], "Policy ranks mismatch")
        check(
            len(row["terminal"]) == repeats
            and len(row["turn_one_faints"]) == repeats
            and len(row["opponent_replies"]) == repeats,
            "Missing independent repeats",
        )
        check(
            all(isinstance(wire, str) and wire for wire in row["opponent_replies"]),
            "Missing simultaneous opponent reply",
        )
        for method, width in ((2, 4), (3, 8)):
            audit = row["searches"][str(width)]
            if audit["fallback"]:
                check(
                    row["candidates"][method] == row["candidates"][0],
                    "Search fallback action mismatch",
                )
                continue
            check(1 <= audit["worlds"] <= plan["search_worlds"], "Search world-count drift")
            mapped = audit["mapped"]
            check(
                np.isclose(sum(mapped.values()), 1.0)
                and all(np.isfinite(p) and p > 0 for p in mapped.values()),
                "Invalid public search distribution",
            )
            choice_rng = np.random.default_rng(row["search_seed"])
            choice_rng.integers(0, 2**31)  # Same first draw handed to the public search solver.
            actions = list(mapped)
            chosen = actions[
                select_search_action_index(
                    SimpleNamespace(probabilities=list(mapped.values())), choice_rng
                )
            ]
            check(chosen == row["candidates"][method], "Public root selection cannot be reproduced")
        branches += len(set(row["candidates"])) * repeats
        points = np.asarray(row["terminal"])
        faints = np.asarray(row["turn_one_faints"])
        for a in range(len(METHODS)):
            for b in range(a):
                if row["candidates"][a] == row["candidates"][b]:
                    check(
                        np.array_equal(points[:, a], points[:, b])
                        and np.array_equal(faints[:, a], faints[:, b]),
                        "Identical candidate outcomes diverged",
                    )
    check(branches == result["distinct_terminal_branches"], "Unique branch count drift")
    for a, b in zip(rows[::2], rows[1::2], strict=True):
        check(
            a["opponent_preview"] == b["opponent_preview"]
            and a["opponent_lead"] == b["opponent_lead"],
            "Opponent preview altered across lead packages",
        )
        check(
            a["side"] == b["side"] and a["simulator_seed"] == b["simulator_seed"],
            "Lead package opening root mismatch",
        )
    derived = results_summary(rows)
    check(derived == result["summary"], "Stored summary differs from terminal outcomes")
    return result


def lead_contrasts(rows):
    """Compare lead packages on matched opposing roster and preview draws."""
    a, b = rows[::2], rows[1::2]
    p = np.asarray([r["terminal"] for r in a]).mean(1)
    q = np.asarray([r["terminal"] for r in b]).mean(1)
    groups = [tuple(row["opponent_roster"]) for row in a]
    return dict(
        package_difference={
            name: interval(p[:, i] - q[:, i], groups) for i, name in enumerate(METHODS)
        },
        differential_search_gain={
            METHODS[i]: interval((p[:, i] - p[:, 0]) - (q[:, i] - q[:, 0]), groups) for i in (2, 3)
        },
    )


def variant_metrics(rows):
    return {
        name: dict(
            roots=len(rows),
            changed=sum(row["candidates"][i] != row["candidates"][0] for row in rows),
            outside_policy_top4=sum(
                row["candidates"][i] not in row["policy_wires"] for row in rows
            ),
            selected_switch=sum("switch" in row["candidates"][i] for row in rows),
        )
        for i, name in enumerate(METHODS)
    }


def format_interval(record):
    ci = record["ci95"]
    return "unavailable" if ci is None else f"{100 * ci[0]:+.2f} to {100 * ci[1]:+.2f}"


def format_report(result):
    p, rows, s = result["plan"], result["rows"], result["summary"]
    sections = {"All openings": s["pooled"], **s["by_lead"]}
    contrasts = lead_contrasts(rows)
    lines = [
        "# V5 turn-one opening study",
        "",
        f"The original public-ladder V5 C checkpoint played its ladder team against {p['opponents']} "
        f"held-out expanded development rosters. Two lead packages, {p['previews']} opponent preview draws per roster "
        f"and {p['repeats']} independent paired terminal repeats yielded {len(rows)} opening roots and "
        f"{result['distinct_terminal_branches']:,} distinct terminal simulations. The candidate actions were frozen "
        "from the public opening before terminal sampling. Every candidate branch shared its opponent opening reply, "
        "simulator seed and later seat/request-indexed policy draws with the other candidates in that repeat. "
        "Both sides used the unchanged, stochastic V5 C network for subsequent choices.",
        "",
        f"Search settings were {p['search_worlds']} public-world hypotheses, {p['search_draws']} future-draw seeds, "
        "and a one-turn rollout beyond the matrix transition. The width comparison changes four to eight candidates "
        "at the same search settings. This is a smaller belief/randomness budget than the resumed ladder search.",
        "",
        "| Lead package | Policy | Policy second choice | Search 4 | Search 8 |",
        "|---|---:|---:|---:|---:|",
    ]
    for name, section in sections.items():
        scores = section["scores"]
        lines.append(f"| {name} | " + " | ".join(f"{scores[m]:.2%}" for m in METHODS) + " |")
    lines += [
        "",
        "Score is win points, with half a point for draws. Differences below are in percentage points. "
        "The approximate 95% intervals group all openings and both lead packages against each repeated opponent roster.",
        "",
        "| Lead package | Contrast | Change (points) | Approximate 95% interval | Openings changed |",
        "|---|---|---:|---:|---:|",
    ]
    for name, section in sections.items():
        for comparison, record in section["differences"].items():
            lines.append(
                f"| {name} | {comparison.replace('_', ' ')} | {record['gain'] * 100:+.2f} | {format_interval(record)} | {record['changed']}/{record['n']} |"
            )
    lines += [
        "",
        "| Lead package | Width | Search pick outside policy top four | Selected switch | Our T1 faint | Foe T1 faint |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for label, section in sections.items():
        panel = rows if label == "All openings" else [r for r in rows if r["lead"] == label]
        metrics = variant_metrics(panel)
        for method in ("policy", "search4", "search8"):
            m = metrics[method]
            lines.append(
                f"| {label} | {method} | {m['outside_policy_top4']}/{m['roots']} | {m['selected_switch']}/{m['roots']} | {section['first_turn_own_faint_rate'][method]:.1%} | {section['first_turn_foe_faint_rate'][method]:.1%} |"
            )
    lines += [
        "",
        "The lead packages force the named lead and use the preferred frozen-preview reserves conditional on those leads. "
        "Thus their comparison includes reserve changes. It is matched by opposing roster and opponent preview.",
        "",
        "| Method | Froslass/Sneasler package minus Salamence/Sneasler (points) | Approximate 95% interval |",
        "|---|---:|---:|",
    ]
    for method, record in contrasts["package_difference"].items():
        lines.append(f"| {method} | {record['gain'] * 100:+.2f} | {format_interval(record)} |")
    lines += [
        "",
        "| Search width | Difference in search gain between the lead packages (points) | Approximate 95% interval |",
        "|---|---:|---:|",
    ]
    for method, record in contrasts["differential_search_gain"].items():
        lines.append(f"| {method} | {record['gain'] * 100:+.2f} | {format_interval(record)} |")
    lines += [
        "",
        "An exploratory hindsight chooser picks the best candidate using one half of repeats and scores on the other half. "
        f"Its cross-fit estimated gain over the policy was {s['pooled']['crossfit_headroom']['gain'] * 100:+.2f} points "
        f"({format_interval(s['pooled']['crossfit_headroom'])}). It requires terminal outcomes unavailable to the live player and is a candidate-set diagnostic.",
        "",
        f"Public search returned {s['pooled']['search_fallbacks']['4']} fallback roots at width four and "
        f"{s['pooled']['search_fallbacks']['8']} at width eight. The study ran in {result['search_seconds']:.1f} seconds for "
        f"opening choices and {result['continuation_seconds']:.1f} seconds for terminal branches on the Mac.",
        "",
        "The rated ladder observation was 26/32 search wins and 9/33 policy wins with Froslass/Sneasler, "
        "and 10/31 search wins and 17/33 policy wins with Salamence/Sneasler. Those were different real opponents, "
        "with potentially different reserves and later choices. This offline study measures turn-one interventions "
        "against the model's responses on held-out teams. Its terminal estimates are conditional on the frozen actor, "
        "chosen checkpoint, ladder team and tested roster pool. It cannot recover the outcomes of unplayed moves against humans. "
        "The final holdout pool remains unused.",
        "",
    ]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    result = verify(args.folder)
    report = format_report(result)
    (args.folder / "report.md").write_text(report)
    print(report)


if __name__ == "__main__":
    main()
