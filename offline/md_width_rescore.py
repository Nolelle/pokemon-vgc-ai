"""Cross-evaluate the deployed mixture on paired matrices with fresh simulator seeds."""

from pathlib import Path
import argparse
import json
from collections import defaultdict
import numpy as np

if __package__:
    from .md_wide_search import solve
else:
    from md_wide_search import solve


def deployment(p):
    # Match select_search_action_index, including tie and tail handling.
    p = np.asarray(p)
    top = int(p.argmax())
    kept = np.where(p >= 0.25, p, 0.0)
    if p[top] >= 0.60 or np.count_nonzero(kept) <= 1:
        return np.eye(1, len(p), top)[0]
    return kept / kept.sum()


def compare(train, test):
    a, b = [json.loads(str(d["meta"])) for d in (train, test)]
    for k in ("tag", "turn", "rows", "cols", "priors", "risk"):
        if a[k] != b[k]:
            raise ValueError(f"Unmatched {k}")
    weights = train["weights"]
    np.testing.assert_array_equal(weights, test["weights"])
    rows = tuple(a["rows"])
    cols = [tuple(c) for c in a["cols"]]
    w = a["wide"]
    if len(rows) != w["legal_own"] or list(map(len, cols)) != w["legal_opp"]:
        raise ValueError("Incomplete reference")
    matrices = [[d[f"arr_{i}"] for i in range(len(cols))] for d in (train, test)]

    def score(p):
        e = worst = 0.0
        for weight, c, prior, mat in zip(weights, cols, a["priors"], matrices[1], strict=True):
            probs = np.array([max(prior.get(k, 0.0), 1e-9) for k in c])
            vals = p @ mat
            e += weight * float(vals @ (probs / probs.sum()))
            worst += weight * float(vals.min())
        return np.array([e, worst, (e + worst) / 2])

    configs = {
        "base": (0, 0),
        "fill8": (8, 8),
        "opp12": (0, 12),
        "own12": (12, 0),
        "8x12": (8, 12),
        "12x8": (12, 8),
        "12x12": (12, 12),
        "16x16": (16, 16),
        "24x24": (24, 24),
        "32x32": (32, 32),
        "48x48": (48, 48),
        "own_all": (len(rows), 0),
        "opp_all": (0, max(map(len, cols))),
        "all": (len(rows), max(map(len, cols))),
    }
    out = {}
    cache = {}
    for name, (nr, nc) in configs.items():
        rs = rows[: nr or w["base_rows"]]
        cs = [c[: nc or size] for c, size in zip(cols, w["base_cols"], strict=True)]
        key = len(rs), tuple(map(len, cs))
        if key not in cache:
            mats = [m[: len(rs), : len(c)] for m, c in zip(matrices[0], cs, strict=True)]
            result = solve(rs, cs, mats, weights, a["priors"], a["risk"], a["iterations"])
            prob = np.pad(result.probabilities, (0, len(rows) - len(rs)))
            cache[key] = prob
        raw = cache[key]
        p = deployment(raw)
        if name == "base":
            if rows[int(raw.argmax())] != w["base_pick"]:
                raise ValueError("Baseline did not reproduce")
            reference = score(p)
            base = p
        for label, dist in [(name, p), (name + "_mixed", raw)]:
            out[label] = dict(
                changed=bool(dist.argmax() != base.argmax()),
                new=bool(dist.argmax() >= w["base_rows"]),
                delta=(score(dist) - reference).tolist(),
            )
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("first", type=Path)
    parser.add_argument("second", type=Path)
    args = parser.parse_args()
    groups = defaultdict(list)
    cases = {}
    left, right = [
        set(p.name for p in folder.glob("*.npz")) for folder in (args.first, args.second)
    ]
    if not left or left != right:
        raise ValueError("Need matched snapshots")
    for name in sorted(left):
        with np.load(args.first / name) as a, np.load(args.second / name) as b:
            pair = [compare(a, b), compare(b, a)]
        cases[name] = pair
        for k in pair[0]:
            groups[k].append(np.mean([r[k]["delta"] for r in pair], axis=0))
    summary = {}
    for k, group in groups.items():
        z = np.asarray(group)
        summary[k] = dict(
            mean=z.mean(axis=0).tolist(),
            positive=int((z[:, 2] > 1e-8).sum()),
            negative=int((z[:, 2] < -1e-8).sum()),
            changes=sum(r[k]["changed"] for pair in cases.values() for r in pair),
            new=sum(r[k]["new"] for pair in cases.values() for r in pair),
        )
    print(json.dumps(dict(summary=summary, cases=cases), indent=2))


if __name__ == "__main__":
    main()
