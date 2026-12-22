"""Compare reply lists on the same 470 games, using later execution only as the label."""

import json
from collections import Counter
from offline.v5_coverage_prefixes import OUT, SOURCES, study, base
from ladder.run_ladder import COVERAGE_ARMS
from vgc.rl.rust_search import opponent_shortlist


def count(components, worlds, turn):
    counts = Counter()
    for i, c in enumerate(components):
        if c["kind"] in ("move", "switch"):
            key = c["kind"]
            counts[key] += 1
            counts[key + "_hit"] += any(study.audit.matches(c, p[i]) for w in worlds for p in w)
    if all(c["kind"] != "unknown" for c in components):
        hit = any(
            all(study.audit.matches(c, p[i]) for i, c in enumerate(components))
            for w in worlds
            for p in w
        )
        counts["joint"] += 1
        counts["joint_hit"] += hit
        if turn == 1:
            counts["opening"] += 1
            counts["opening_hit"] += hit
    return counts


def screen(row):
    options = {arm: [] for arm in COVERAGE_ARMS}
    for w in row["worlds"]:
        pairs = w["fetched"]
        signatures = {a: study.audit.wire_signature(a, w["moves"], w["species"]) for a, _ in pairs}
        for arm, (width, diverse) in COVERAGE_ARMS.items():
            chosen = opponent_shortlist(pairs, width, diverse, signatures=signatures)
            if arm == "reply8" and chosen != w["baseline"]:
                raise ValueError((chosen, w["baseline"]))
            options[arm].append([signatures[a] for a in chosen])
    return {arm: count(row["components"], worlds, row["turn"]) for arm, worlds in options.items()}


def main():
    reports = {}
    for source, n, baseline in zip(SOURCES, (200, 270), (905, 1084), strict=True):
        totals = {arm: Counter() for arm in COVERAGE_ARMS}
        tags = set()
        for i in range(n):
            g = json.loads((OUT / source / f"{i:03}.json").read_text())
            tags.add(g["tag"])
            for r in g["rows"]:
                for arm, counts in screen(r).items():
                    totals[arm].update(counts)
        if totals["reply8"]["joint_hit"] != baseline or len(tags) != n:
            raise ValueError("Reconstructed baseline mismatch")
        reports[source] = totals
    reports["all"] = {
        key: sum((reports[src][key] for src in SOURCES), Counter()) for key in COVERAGE_ARMS
    }
    base.save_json(OUT / "screen.json", reports)
    for arm, c in reports["all"].items():
        print(
            arm,
            *(round(100 * c[k + "_hit"] / c[k], 2) for k in ("joint", "opening", "move", "switch")),
        )


if __name__ == "__main__":
    main()
