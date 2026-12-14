"""Compare choices against the same saved reply matrix. Scores are model diagnostics."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import numpy as np

if __package__:
    from .md_wide_search import solve
else:
    from md_wide_search import solve


def score(data, validation=None):
    meta = json.loads(str(data["meta"]))
    w = meta["wide"]
    rows = tuple(meta["rows"])
    cols = [tuple(c) for c in meta["cols"]]
    weights = data["weights"]
    mats = [data[f"arr_{i}"] for i in range(len(cols))]
    target = mats
    if validation is not None:
        other = json.loads(str(validation["meta"]))
        for key in ("rows", "cols", "tag", "turn", "priors", "risk"):
            if other[key] != meta[key]:
                raise ValueError(f"validation mismatch: {key}")
        np.testing.assert_array_equal(weights, validation["weights"])
        target = [validation[f"arr_{i}"] for i in range(len(cols))]

    def utility(i):
        # Score the recommended pure action, holding the opponent's full menu fixed.
        avg = worst = 0.0
        for c, p, m, weight in zip(cols, meta["priors"], target, weights, strict=True):
            probs = np.array([max(p.get(k, 0.0), 1e-9) for k in c])
            avg += weight * float(m[i] @ (probs / probs.sum()))
            worst += weight * float(m[i].min())
        return np.array([avg, worst, (avg + worst) / 2])

    original = rows.index(w["base_pick"])
    ref = utility(original)
    results = {}
    sizes = {
        "own_only": (len(rows), 0),
        "opp_only": (0, max(map(len, cols))),
        "both": (len(rows), max(map(len, cols))),
    }
    sizes.update(
        {
            str(n): (n, n)
            for n in (8, 12, 16, 24, 32, 48)
            if n <= max(len(rows), max(map(len, cols)))
        }
    )
    cache = {}
    for name, (a, b) in sizes.items():
        rs = rows[: a or w["base_rows"]]
        cs = [c[: b or k] for c, k in zip(cols, w["base_cols"], strict=True)]
        key = (len(rs), tuple(map(len, cs)))
        if key not in cache:
            sub = [m[: len(rs), : len(c)] for m, c in zip(mats, cs, strict=True)]
            choice = solve(rs, cs, sub, weights, meta["priors"], meta["risk"], meta["iterations"])
            cache[key] = int(np.argmax(choice.probabilities))
        i = cache[key]
        results[name] = dict(
            changed=i != original,
            added=i >= w["base_rows"],
            delta=(utility(i) - ref).tolist(),
            pick=rows[i],
        )
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("journal", type=Path)
    parser.add_argument("--validation", type=Path)
    args = parser.parse_args()
    folder = args.journal.with_suffix("")
    groups = defaultdict(list)
    cases = []
    with args.journal.open() as stream:
        next(stream)
        for row in map(json.loads, stream):
            if row["status"] != "ok":
                raise ValueError(row.get("reason"))
            name = row["wide"].get("cache")
            if not name:
                continue
            file = name + ".npz"
            with np.load(folder / file) as data:
                meta = json.loads(str(data["meta"]))
                if (meta["tag"], meta["turn"]) != (row["battle_tag"], row["turn"]):
                    raise ValueError("Mismatched snapshot")
                if args.validation:
                    with np.load(args.validation / file) as other:
                        result = score(data, other)
                else:
                    result = score(data)
            cases.append(dict(cache=name, game=row["game"], turn=row["turn"], results=result))
            for k, v in result.items():
                groups[k].append(v)
    summary = {}
    for k, values in groups.items():
        delta = np.array([v["delta"] for v in values])
        summary[k] = dict(
            n=len(values),
            changed=sum(v["changed"] for v in values),
            added=sum(v["added"] for v in values),
            mean=delta.mean(axis=0).tolist(),
            higher=int((delta[:, 2] > 0).sum()),
            lower=int((delta[:, 2] < 0).sum()),
        )
    print(json.dumps(dict(summary=summary, cases=cases), indent=2))


if __name__ == "__main__":
    main()
