"""Wait for the running depth campaign, then independently recompute the pooled scores."""

import fcntl
import json
from statistics import mean

from offline.arena_v51 import _summary
from offline.v5_followup_report import summarize
from selfplay.train_v5c_depth import OUT, base, setup, N, BATCH, opponent


def report():
    panels = {key: [] for key in ("8_vs_6", "8_vs_parent", "6_vs_parent")}
    speed = {d: [] for d in ("6", "8")}
    for seed in base.SEEDS:
        root = OUT / str(seed)
        _, plan, data = setup(seed)
        rosters = [base.roster(t) for t, _ in data["expanded"]]
        initial = set()
        for d in speed:
            h = json.loads((root / d / "metrics.json").read_text())
            assert len(h) == N and h[-1]["games"] == N * BATCH
            assert all(
                r["opponent"] == opponent(seed, i) and r["steps"] == 8 for i, r in enumerate(h)
            )
            initial.add(h[0]["initial"])
            speed[d].append(N * BATCH / sum(r["seconds"] for r in h))
        assert len(initial) == 1
        draw = None
        for name, groups in panels.items():
            entry = json.loads((root / f"{name}.json").read_text())
            assert (
                entry["plan"] == plan
                and entry["pool"] == "expanded"
                and entry["match"] == name.split("_vs_")
            )
            r = entry["result"]
            rows = r["results"]
            assert len(rows) == 2500 and r["seed"] == seed + 89000
            for k, v in _summary(rows, rosters).items():
                assert r[k] == v
            schedule = [(x["teams"], x["preview"], x["simulator_seed"]) for x in rows]
            assert draw is None or schedule == draw
            draw = schedule
            groups.append(
                [(tuple(sorted(rosters[i] for i in x["teams"])), x["score"]) for x in rows]
            )
    lines = [
        "# V5 C depth test",
        "",
        "Each row uses 10,000 games. Intervals group repeated roster matchups across both seeds.",
        "",
        "| Match | Seed 1 | Seed 2 | Mean | Approximate 95% interval |",
        "|---|---:|---:|---:|---:|",
    ]
    for name, groups in panels.items():
        a, b, m, low, h = summarize(groups)
        lines.append(
            f"| {name.replace('_', ' ')} | {a:.2%} | {b:.2%} | {m:.2%} | {low:.2%}–{h:.2%} |"
        )
    lines.append("")
    for d, values in speed.items():
        lines.append(
            f"- {d} layers averaged {mean(values):.1f} games per worker-second during training."
        )
    lines.append("")
    passed = all(min(summarize(panels[k])) > 0.5 for k in ("8_vs_6", "8_vs_parent"))
    lines.append(
        "Depth cleared both research checks. Repeat on fresh teams before promotion."
        if passed
        else "No confirmed depth advantage under the two research checks. Retain six layers as the baseline."
    )
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    with (OUT / "lock").open() as lock:
        fcntl.flock(lock, fcntl.LOCK_SH)
        text = report()
        (OUT / "report.md").write_text(text)
        print(text)
