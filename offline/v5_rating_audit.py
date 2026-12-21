"""Reconcile Showdown's own before/after messages, keeping breaks between blocks."""

import csv
import json
from pathlib import Path
import re

ROOT = Path("runs/ladder-v5c-ab")


def records(path):
    previous = None
    seen = set()
    for number, line in enumerate(path.read_text().splitlines(), 1):
        game = json.loads(line)
        state = json.loads(Path(game["state_replay_path"]).read_text())
        tag = game["battle_tag"]
        if tag in seen or tag != state["battle_tag"]:
            raise ValueError("Battle log identity error")
        seen.add(tag)
        pattern = re.compile(
            re.escape(state["player_username"])
            + r"'s rating: (\d+) &rarr; <strong>(\d+)</strong><br />\(([+-]\d+) for (winning|losing)\)"
        )
        matches = [
            m
            for row in state["messages"]
            if len(row) > 2 and row[1] == "raw" and (m := pattern.fullmatch(row[2]))
        ]
        if len(matches) != 1:
            raise ValueError(f"Missing or ambiguous rating update in {tag}")
        before, after, delta, outcome = matches[0].groups()
        before, after, delta = map(int, (before, after, delta))
        if after - before != delta or (outcome == "winning") != game["won"]:
            raise ValueError(f"Outcome or points mismatch for {tag}")
        yield dict(
            game=number,
            tag=tag,
            time=game["timestamp"],
            arm=Path(game["trace_path"]).parts[-3],
            before=before,
            after=after,
            change=delta,
            gap=before - previous if previous is not None else 0,
            logged_rating=game["rating"],
        )
        previous = after


if __name__ == "__main__":
    rows = list(records(ROOT / "ladder.jsonl"))
    assert len(rows) == 300
    print("highest before", max(rows, key=lambda r: r["before"]))
    print("highest after", max(rows, key=lambda r: r["after"]))
    print("highest after resume", max(rows[15:], key=lambda r: r["after"]))
    print("breaks", [r for r in rows if r["gap"]])
    print("recorded change", sum(r["change"] for r in rows), "last", rows[-1]["after"])
    print("logged before", sum(r["logged_rating"] == r["before"] for r in rows))
    with (ROOT / "ratings.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
