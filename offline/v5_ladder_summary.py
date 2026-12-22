"""Summarize verified games, accounting for repeated opponents and the initial block."""

from collections import Counter, defaultdict
import json
from pathlib import Path
import re

import numpy as np

from offline.v5_ladder_analysis import summaries

ROOT = Path("runs/v5_ladder_analysis")
NAMES = {
    "arm_a_v4_search": "V4 search",
    "arm_b_v5c_policy": "V5 policy",
    "arm_c_v5c_search": "V5 search",
}


def opponent_id(g):
    return re.sub("[^a-z0-9]", "", g["opponent"].lower())


def compare(groups, a, b):
    # Resample an opponent's games together, even across different arms.
    counts = defaultdict(lambda: np.zeros((2, 2)))
    for i, arm in enumerate((a, b)):
        for g in groups[arm]:
            counts[opponent_id(g)][i] += [g["won"] is True, 1]
    cells = np.array(list(counts.values()))
    total = cells.sum(axis=0)
    rate = total[:, 0] / total[:, 1]
    rng = np.random.default_rng(18260000)
    weights = rng.multinomial(len(cells), np.full(len(cells), 1 / len(cells)), size=10000)
    draws = (weights @ cells.reshape(len(cells), 4)).reshape(-1, 2, 2)
    draws = draws[(draws[:, :, 1] > 0).all(axis=1)]
    rates = draws[:, :, 0] / draws[:, :, 1]
    low, high = np.quantile(rates[:, 0] - rates[:, 1], [0.025, 0.975])
    return (
        f"{NAMES[a]} minus {NAMES[b]} scored {(rate[0] - rate[1]) * 100:+.1f} percentage points "
        f"(approximate 95% interval {low * 100:+.1f} to {high * 100:+.1f})."
    )


def render(games):
    lines = [
        "# Rated ladder comparison",
        "",
        f"{len(games)} games against {len(set(map(opponent_id, games)))} distinct accounts. "
        "The groups share one account rating and faced different opponents. "
        "Intervals resample opponents together 10,000 times. They do not correct for matchmaking or time of day.",
        "",
    ]
    for label, sample in [("All verified games", games), ("Resumed games only", games[15:])]:
        lines.extend(
            [
                f"## {label}",
                "",
                "| Group | Wins / games | Median opponent rating | Overrides / recorded searches | Median move time | Fallbacks |",
                "|---|---:|---:|---:|---:|---:|",
            ]
        )
        groups = defaultdict(list)
        for game in sample:
            groups[game["arm"]].append(game)
        for arm, title in NAMES.items():
            if not groups[arm]:
                continue
            r = summaries(groups[arm])
            ms = r["elapsed_ms_by_phase"].get("move")
            ms = f"{ms['median']:.0f} ms" if ms else "—"
            overrides = (
                f"{r['search_overrides']}/{r['search_override_denominator']}"
                if arm != "arm_b_v5c_policy"
                else "—"
            )
            lines.append(
                f"| {title} | {r['wins']}/{r['games']} | {r['opponent_rating_median']} | {overrides} | {ms} | {r['fallbacks']} |"
            )
        lines.append("")
        a, b, c = NAMES
        for other in (b, a):
            if min(len(groups[c]), len(groups[other])) >= 10:
                lines.extend([compare(groups, c, other), ""])
    lines += [
        "## Loss diagnostics",
        "",
        "First faint counts use observed move turns. A simultaneous trade counts separately. "
        "An override means search changed the network choice. Its unplayed alternative has no observed outcome.",
        "",
    ]
    for arm, title in NAMES.items():
        group = [g for g in games if g["arm"] == arm]
        if not group:
            continue
        lines += [f"### {title}", ""]
        for win in (False, True):
            subset = [g for g in group if g["won"] == win]
            if not subset:
                continue
            first = Counter()
            for g in subset:
                for t in g["turns"]:
                    counts = t["public_counts"]
                    ours, theirs = counts.get("ours/faint", 0), counts.get("opponent/faint", 0)
                    if ours or theirs:
                        first["both" if ours and theirs else "ours" if ours else "theirs"] += 1
                        break
                else:
                    first["unknown"] += 1
            r = summaries(subset)
            msg = (
                f"In {len(subset)} {'wins' if win else 'losses'}, we lost a Pokémon first in {first['ours']}, "
                f"the opponent did in {first['theirs']}, both sides did in {first['both']} and {first['unknown']} were unobserved. "
            )
            if arm != "arm_b_v5c_policy":
                msg += f"Search changed {r['search_overrides']} of {r['search_override_denominator']} recorded move searches. "
            msg += (
                f"The estimated move list covered {r['unrevealed_move_estimated_listed']} of "
                f"{r['unrevealed_move_labels']} newly observed moves."
            )
            lines += [msg, ""]
        leads = defaultdict(list)
        for g in group:
            leads[tuple(sorted(g["leads"][g["player_side"]]["lead_order"]))].append(
                g["won"] is True
            )
        for lead, outcomes in sorted(leads.items(), key=lambda x: -len(x[1]))[:4]:
            lines.append(f"- {' + '.join(lead)} won {sum(outcomes)} of {len(outcomes)} games.")
        lines.append("")
    return "\n".join(lines)


if __name__ == "__main__":
    games = json.loads((ROOT / "report.json").read_text())["games"]
    text = render(games)
    (ROOT / "summary.md").write_text(text)
    print(text)
