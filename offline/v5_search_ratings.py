"""Read Showdown's own rating messages and compare matched 20-game time blocks."""

from __future__ import annotations

import csv
import json
import re
import statistics
from pathlib import Path

from ladder.v5_search_blocks import ACCOUNT, ARMS, BLOCK_SIZE, SCHEDULE, arm_at

ROOT = Path("runs/ladder-v5-search-ab")


def rating(row):
    state = json.loads(Path(row["state_replay_path"]).read_text())
    if state["player_username"].lower() != ACCOUNT or row["battle_tag"] != state["battle_tag"]:
        raise ValueError("Unexpected player or game")
    pattern = re.compile(
        re.escape(ACCOUNT) + r"'s rating: (\d+) &rarr; <strong>(\d+)</strong>", re.I
    )
    changes = [
        match.groups()
        for msg in state["messages"]
        if msg[:2] == ["", "raw"] and (match := pattern.match(msg[2]))
    ]
    if len(changes) != 1:
        return None, None
    return tuple(map(int, changes[0]))


def analyze(records):
    data = []
    last = None
    for i, row in enumerate(records):
        before, after = rating(row)
        gap = before - last if before is not None and last is not None else None
        data.append(
            dict(
                game=i + 1,
                tag=row["battle_tag"],
                arm=arm_at(i),
                points=1 if row["won"] else 0 if row["lost"] else 0.5,
                opponent_rating=row["opponent_rating"],
                before=before,
                after=after,
                gap=gap,
                change=after - before if after is not None else None,
            )
        )
        last = after
    if len({r["tag"] for r in data}) != len(data):
        raise ValueError("Repeated battle")
    report = dict(
        games=len(data),
        start=data[0]["before"],
        end=last,
        peak_finish=max((r["after"] for r in data if r["after"] is not None), default=None),
        missing=sum(r["after"] is None for r in data),
        gaps=sum(bool(r["gap"]) for r in data),
    )
    for arm in ARMS:
        group = [r for r in data if r["arm"] == arm]
        if not group:
            continue
        opponents = [r["opponent_rating"] for r in group if r["opponent_rating"] is not None]
        report[arm] = dict(
            score=statistics.mean(r["points"] for r in group),
            games=len(group),
            mean_opponent=statistics.mean(opponents) if opponents else None,
            observed_delta=sum(r["change"] or 0 for r in group),
        )
    width = 4 * BLOCK_SIZE
    if len(data) == len(SCHEDULE) * BLOCK_SIZE == 10 * width:
        # One independent contrast per original/selective/selective/original cycle.
        diffs = [
            sum(r["points"] * (1 if r["arm"] == "selective" else -1) for r in data[i : i + width])
            / (2 * BLOCK_SIZE)
            for i in range(0, len(data), width)
        ]
        delta = statistics.mean(diffs)
        margin = 2.262 * statistics.stdev(diffs) / len(diffs) ** 0.5  # t(9), two-sided 95%
        report.update(
            cycle_differences=diffs,
            selective_minus_original=delta,
            approx_ci95=[delta - margin, delta + margin],
        )
    return data, report


if __name__ == "__main__":
    rows, summary = analyze(
        [json.loads(line) for line in (ROOT / "ladder.jsonl").read_text().splitlines()]
    )
    with (ROOT / "ratings.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (ROOT / "ratings.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(summary)
