"""Fit public move-score blends on scoring-study outcomes and test on new panels."""

import argparse
import itertools
import json
from pathlib import Path

import numpy as np

from offline.v5_scoring import OUT as TRAIN, SEEDS as TRAIN_SEEDS, choose, features, measure
from selfplay.v5_teacher import digest, save_json

OUT = Path("runs/v5_blend")
PROBE = Path("runs/v5_probe")
PROBE_SEEDS = (41260000, 42260000, 43260000, 44260000)
METHODS = (
    "raw",
    "incumbent",
    "expected",
    "equilibrium",
    "worst",
    "learned",
    "distribution",
    "deterministic",
)
EQUAL = np.ones(len(METHODS)) / len(METHODS)


def read(path):
    return json.loads(path.read_text())


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load_results(folder):
    before, result = (read(folder / f"{name}.json") for name in ("roots", "results"))
    require(before["plan"] == result["plan"], f"Plan changed: {folder}")
    require(len(before["rows"]) == len(result["rows"]), f"Incomplete outcomes: {folder}")
    for root, row in zip(before["rows"], result["rows"], strict=True):
        require(
            "terminal" not in root and all(row[k] == v for k, v in root.items()),
            "Root changed after outcomes",
        )
        outcomes = np.asarray(row["terminal"])
        require(
            outcomes.ndim == 2
            and len(outcomes) == result["plan"]["repeats"]
            and outcomes.shape[1] == len(row["candidates"])
            and np.isin(outcomes, [0, 0.5, 1]).all(),
            "Invalid terminal outcomes",
        )
    return result["rows"]


def unique_rows(rows, seen=None):
    seen = set() if seen is None else set(seen)
    unique = []
    for row in rows:
        if row["obs_sha256"] not in seen:
            unique.append(row)
            seen.add(row["obs_sha256"])
    return unique


def wire_inputs(row, coefficients):
    """One input per method and action, collapsing any duplicate mapped wires."""
    r = row["searches"]["incumbent"]
    actions = list(dict.fromkeys(a for a in r["mapped_actions"] if a is not None))
    require(set(actions) <= set(row["candidates"]), "Unmeasured mapped candidate")
    if row["raw"] not in actions:
        actions.append(row["raw"])
    require(r["choice"] in actions, "Unmeasured incumbent")
    if r["fallback"]:
        return [row["raw"]], np.zeros((1, len(METHODS)))
    pred = features(r, row["raw"]) @ coefficients
    entries = np.full((len(actions), len(METHODS)), -np.inf)
    candidates = {a: i for i, a in enumerate(actions)}
    mass = np.zeros(len(actions))
    for i, (action, p) in enumerate(zip(r["mapped_actions"], r["probabilities"], strict=True)):
        require(np.isfinite(p) and p >= 0, "Malformed solver probability")
        if action is None:
            require(p == 0, "Probability on unmapped action")
            continue
        j = candidates[action]
        entries[j, 2:6] = np.maximum(
            entries[j, 2:6], [r["values"][k][i] for k in METHODS[2:5]] + [pred[i]]
        )
        mass[j] += p
    require(np.isclose(mass.sum(), 1), "Solver probability does not sum to one")
    decisions = choose(r, row["raw"], coefficients)
    for name in ("raw", "incumbent", "deterministic"):
        entries[:, METHODS.index(name)] = [float(a == decisions[name]) for a in actions]
    entries[:, METHODS.index("distribution")] = mass
    return actions, entries


def normalize(values):
    """Average tied ranks, then scale each nonconstant method from zero to one."""
    # Rank using comparisons so missing (-inf) scores tie at the bottom.
    diff = values[:, None, :]
    other = values[None, :, :]
    ranks = (diff > other).sum(axis=1) + 0.5 * (diff == other).sum(axis=1)
    low = ranks.min(axis=0)
    span = ranks.max(axis=0) - low
    return np.divide(ranks - low, span, out=np.zeros_like(ranks), where=span > 0)


def centered(x, y):
    scale = np.sqrt(len(y))
    return (x - x.mean(axis=0)) / scale, (y - y.mean()) / scale


def outcomes(row, actions):
    empirical = np.mean(row["terminal"], axis=0)
    return np.array([empirical[row["candidates"].index(a)] for a in actions])


def fit_linear(rows):
    """The scoring study's learned within-position regression, refitted on old panels."""
    samples = []
    for row in rows:
        r = row["searches"]["incumbent"]
        valid = [i for i, a in enumerate(r["mapped_actions"]) if a is not None]
        if len(valid) < 2 or r["fallback"]:
            continue
        x = features(r, row["raw"])[valid]
        y = outcomes(row, [r["mapped_actions"][i] for i in valid])
        samples.append(centered(x, y))
    x, y = (np.concatenate(col) for col in zip(*samples, strict=True))
    return np.linalg.lstsq(x, y, rcond=None)[0]


def fit_nonnegative(x, y):
    """Exact small nonnegative ridge fit, by enumerating the eight active sets."""
    # Fixed ridge shrinks poorly identified, correlated voting methods equally.
    gram = x.T @ x / len(y) + np.eye(x.shape[1]) * 0.001
    rhs = x.T @ y / len(y)
    best, best_loss = np.zeros(len(rhs)), 0.0
    for size in range(1, len(rhs) + 1):
        for subset in itertools.combinations(range(len(rhs)), size):
            idx = np.array(subset)
            candidate = np.linalg.solve(gram[np.ix_(idx, idx)], rhs[idx])
            if (candidate < 0).any():
                continue
            loss = candidate @ gram[np.ix_(idx, idx)] @ candidate - 2 * candidate @ rhs[idx]
            if loss < best_loss:
                best_loss = loss
                best = np.zeros(len(rhs))
                best[idx] = candidate
    return best / best.sum() if best.sum() else EQUAL.copy()


def fit_blend(panels):
    """Cross-fit the learned input by holding out its entire panel before blend fitting."""
    samples = []
    seen = set()
    for held, rows in panels.items():
        # Exclude duplicated observations from the inner learned regression as well.
        excluded = {r["obs_sha256"] for r in rows}
        train = unique_rows([r for k, p in panels.items() if k != held for r in p], excluded)
        coeff = fit_linear(train)
        for row in rows:
            obs = row["obs_sha256"]
            if obs in seen:
                continue
            seen.add(obs)
            actions, inputs = wire_inputs(row, coeff)
            samples.append(centered(normalize(inputs), outcomes(row, actions)))
    x, y = (np.concatenate(col) for col in zip(*samples, strict=True))
    all_rows = unique_rows([r for panel in panels.values() for r in panel])
    return dict(linear=fit_linear(all_rows).tolist(), weights=fit_nonnegative(x, y).tolist())


def decisions(row, model):
    coefficients = np.asarray(model["linear"])
    actions, raw_inputs = wire_inputs(row, coefficients)
    inputs = normalize(raw_inputs)
    choices = choose(row["searches"]["incumbent"], row["raw"], coefficients)
    choices["equal_blend"] = actions[np.argmax(inputs @ EQUAL)]
    choices["learned_blend"] = actions[np.argmax(inputs @ model["weights"])]
    return choices


def training():
    return {seed: load_results(TRAIN / str(seed)) for seed in TRAIN_SEEDS}


def provenance():
    paths = [Path(__file__), Path("offline/v5_scoring.py")]
    paths.extend(
        TRAIN / str(seed) / f"{name}.json" for seed in TRAIN_SEEDS for name in ("roots", "results")
    )
    return {str(p): digest(p) for p in paths}


def frozen(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        require(read(path) == data, f"Frozen artifact changed: {path}")
    else:
        save_json(path, data)


def prepare_new(seeds=PROBE_SEEDS):
    """Freeze models and root-only decisions. Safe before results exist."""
    model = fit_blend(training())
    frozen(OUT / "model.json", dict(model=model, sources=provenance(), methods=list(METHODS)))
    for seed in seeds:
        root_path = PROBE / str(seed) / "roots.json"
        root_file = read(root_path)
        require(
            all("terminal" not in row for row in root_file["rows"]),
            "Outcome found in decision input",
        )
        frozen(
            OUT / f"{seed}_choices.json",
            dict(
                roots=digest(root_path),
                model=digest(OUT / "model.json"),
                choices=[decisions(r, model) for r in root_file["rows"]],
            ),
        )
    return model


def report(rows, choices, excluded):
    require(len(rows) == len(choices), "Missing decisions")
    seen, keep = set(excluded), []
    for i, row in enumerate(rows):
        if row["obs_sha256"] not in seen:
            keep.append(i)
            seen.add(row["obs_sha256"])
    return dict(
        all=measure(rows, choices),
        roots=len(rows),
        unseen_roots=len(keep),
        unseen=measure([rows[i] for i in keep], [choices[i] for i in keep]) if keep else None,
    )


def validate_old():
    """Outer leave-one-panel-out validation of the complete two-stage fit."""
    panels = training()
    summary, all_rows, all_choices = {}, [], []
    for seed, rows in panels.items():
        excluded = {r["obs_sha256"] for r in rows}
        other = {
            s: [r for r in panel if r["obs_sha256"] not in excluded]
            for s, panel in panels.items()
            if s != seed
        }
        model = fit_blend(other)
        choices = [decisions(r, model) for r in rows]
        summary[str(seed)] = dict(model=model, scores=measure(rows, choices))
        all_rows.extend(rows)
        all_choices.extend(choices)
    result = dict(panels=summary, pooled=report(all_rows, all_choices, set()))
    OUT.mkdir(parents=True, exist_ok=True)
    save_json(OUT / "old_validation.json", result)
    return result


def evaluate_new(seeds=PROBE_SEEDS):
    """Test frozen selections on completed probe results without fitting on them."""
    prepare_new(seeds)
    old = [r for p in training().values() for r in p]
    seen_games = {r["game_seed"] for r in old}
    seen_obs = {r["obs_sha256"] for r in old}
    rows, choices, panels = [], [], {}
    for seed in seeds:
        result = load_results(PROBE / str(seed))
        c = read(OUT / f"{seed}_choices.json")["choices"]
        for row in result:
            require(row["game_seed"] not in seen_games, "Reused game seed")
            seen_games.add(row["game_seed"])
        panels[str(seed)] = report(result, c, seen_obs)
        rows.extend(result)
        choices.extend(c)
    summary = dict(
        model=read(OUT / "model.json")["model"],
        panels=panels,
        pooled=report(rows, choices, seen_obs),
    )
    save_json(OUT / "summary.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("old", "prepare", "evaluate"))
    parser.add_argument("--seeds", nargs="+", type=int, default=PROBE_SEEDS)
    args = parser.parse_args()
    if args.action == "old":
        result = validate_old()["pooled"]
    elif args.action == "prepare":
        result = prepare_new(args.seeds)
    else:
        result = evaluate_new(args.seeds)["pooled"]
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
