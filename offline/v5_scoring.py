"""Score public search rows, then measure paired differences on fresh terminal draws."""

import argparse
from collections import Counter
import json
from pathlib import Path
import time

import numpy as np

from offline.v52_audit import interval
from offline.v5_midgame_report import verify
from selfplay.v5_teacher import digest, save_json

OUT = Path("runs/v5_scoring")
OLD = Path("runs/v5_midgame/full")
SEEDS = (31260000, 32260000, 33260000, 34260000)
RULES = ("expected", "equilibrium", "worst")


def features(record, raw):
    worlds = record["worlds"]
    weights = np.asarray([w["weight"] for w in worlds], dtype=float)
    weights /= weights.sum()
    means, variances = [], []
    for w in worlds:
        matrix = np.asarray(w["matrix"])
        prior = np.asarray(w["priors"])
        p = prior / prior.sum()
        means.append(matrix @ p)
        variances.append(((matrix - means[-1][:, None]) ** 2) @ p)
    avg = weights @ means
    np.testing.assert_allclose(avg, record["values"]["expected"], atol=1e-10)
    x = np.column_stack(
        [
            avg,
            record["values"]["equilibrium"],
            record["values"]["worst"],
            np.sqrt(weights @ ((np.asarray(means) - avg) ** 2)),
            np.sqrt(weights @ variances),
            record["probabilities"],
            [a == raw for a in record["mapped_actions"]],
        ]
    )
    if not np.isfinite(x).all():
        raise ValueError("Nonfinite public score")
    return x


def fit(rows):
    samples = []
    for row in rows:
        r = row["searches"]["incumbent"]
        valid = [i for i, a in enumerate(r["mapped_actions"]) if a is not None]
        if len(valid) < 2:
            continue
        x = features(r, row["raw"])[valid]
        y = np.mean(row["terminal"], axis=0)[
            [row["candidates"].index(r["mapped_actions"][i]) for i in valid]
        ]
        data = np.column_stack([x, y])
        samples.append((tuple(row["roster"]), (data - data.mean(0)) / np.sqrt(len(data))))
    models = {}
    for roster in {tuple(row["roster"]) for row in rows}:
        train = np.vstack([data for group, data in samples if group != roster])
        models[roster] = np.linalg.lstsq(train[:, :-1], train[:, -1], rcond=None)[0]
    return models


def choose(record, raw, coefficients):
    actions = record["mapped_actions"]
    valid = [i for i, a in enumerate(actions) if a is not None]
    choices = dict(raw=raw, incumbent=record["choice"])
    mass = Counter()
    for action, p in zip(actions, record["probabilities"], strict=True):
        if action is not None:
            mass[action] += p
    if not valid or record["fallback"]:
        return dict(choices, **dict.fromkeys((*RULES, "learned", "deterministic"), raw))
    choices["deterministic"] = max(mass, key=mass.get)
    for rule in RULES:
        choices[rule] = actions[max(valid, key=record["values"][rule].__getitem__)]
    prediction = features(record, raw) @ coefficients
    choices["learned"] = actions[max(valid, key=prediction.__getitem__)]
    return choices


def prepare(folder, models, old_hash):
    path = folder / "roots.json"
    roots = json.loads(path.read_text())
    choices = [
        choose(row["searches"]["incumbent"], row["raw"], models[tuple(row["roster"])])
        for row in roots["rows"]
    ]
    artifact = dict(
        roots=digest(path), training=old_hash, source=digest(Path(__file__)), choices=choices
    )
    saved = folder / "scoring_choices.json"
    if saved.exists():
        if json.loads(saved.read_text()) != artifact:
            raise ValueError("Scoring choices or inputs changed")
    else:
        save_json(saved, artifact)
    return choices


def measure(rows, choices):
    groups = [tuple(r["roster"]) for r in rows]
    scores = {name: [] for name in [*choices[0], "distribution"]}
    for row, decisions in zip(rows, choices, strict=True):
        r = row["searches"]["incumbent"]
        outcomes = dict(zip(row["candidates"], np.mean(row["terminal"], axis=0), strict=True))
        for k, a in decisions.items():
            scores[k].append(outcomes[a])
        scores["distribution"].append(
            outcomes[row["raw"]]
            if r["fallback"]
            else sum(
                p * outcomes[a]
                for a, p in zip(r["mapped_actions"], r["probabilities"], strict=True)
                if p > 0
            )
        )
    result = {}
    for name, values in scores.items():
        result[name] = dict(
            score=float(np.mean(values)),
            changed=sum(c[name] != c["incumbent"] for c in choices)
            if name != "distribution"
            else None,
            **{
                f"vs_{base}": interval(np.subtract(values, scores[base]), groups)
                for base in ("incumbent", "deterministic", "equilibrium", "distribution", "raw")
            },
        )
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--wait", action="store_true", help="freeze choices as roots arrive")
    args = parser.parse_args()
    old = verify(OLD, replay=False)
    models = fit(old["rows"])
    old_hash = digest(OLD / "results.json")
    seen = {r["game_seed"] for r in old["rows"]}
    pending = set(SEEDS)
    panels = {}
    while pending:
        for seed in sorted(pending):
            folder = OUT / str(seed)
            if args.wait and not (folder / "roots.json").exists():
                continue
            panels[seed] = prepare(folder, models, old_hash)
            pending.remove(seed)
            print("Checked decisions", seed, flush=True)
        if pending:
            time.sleep(3)
    if args.wait:
        return
    rows, choices = [], []
    summary = dict(branches=0, panels={})
    for seed in SEEDS:
        folder = OUT / str(seed)
        result = verify(folder, replay=False)
        plan = result["plan"]
        if plan["seed"] != seed or any(
            plan[k] != old["plan"][k]
            for k in (
                "repeats",
                "turns",
                "budget",
                "opponents",
                "sources",
                "checkpoint_sha256",
                "pool_sha256",
                "team_sha256",
            )
        ):
            raise ValueError("Mismatched study settings")
        for row in result["rows"]:
            if row["game_seed"] in seen:
                raise ValueError("Reused game seed")
            seen.add(row["game_seed"])
        summary["branches"] += result["distinct_terminal_branches"]
        summary["panels"][seed] = measure(result["rows"], panels[seed])
        choices.extend(panels[seed])
        rows.extend(result["rows"])
    summary["pooled"] = measure(rows, choices)
    save_json(OUT / "summary.json", summary)
    lines = [
        "# Fresh midgame scoring results",
        "",
        "| Rule | Score | Changed | Difference vs incumbent (points) | 95% interval |",
        "|---|---:|---:|---:|---:|",
    ]
    for name, info in summary["pooled"].items():
        diff = info["vs_incumbent"]
        lo, hi = diff["ci95"]
        lines.append(
            f"| {name} | {info['score']:.2%} | {info['changed']} | "
            f"{100 * diff['gain']:+.2f} | {100 * lo:+.2f} to {100 * hi:+.2f} |"
        )
    report = "\n".join(lines) + "\n"
    (OUT / "report.md").write_text(report)
    print(report)


if __name__ == "__main__":
    main()
