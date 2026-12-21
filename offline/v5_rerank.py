"""Learn a public payoff action ranking on old scoring panels only."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from offline.v5_blend import load_results, fit_blend, decisions as blend_decisions, normalize
from offline.v5_scoring import OUT as TRAIN, SEEDS as TRAIN_SEEDS, features, measure
from selfplay.v5_teacher import digest, save_json

OUT = Path("runs/v5_rerank")
PROBE = Path("runs/v5_probe")
PROBE_SEEDS = (41260000, 42260000, 43260000, 44260000)
MODELS = ("rich_linear", "context_pairwise", "nonlinear_pairwise")
GATES = (0.0, 0.02, 0.05, 0.10, 0.20, 0.40)
FOLDS = 4
SEED = 20261219


def public_inputs(row):
    """All candidate and context inputs are derived from the incumbent public record."""
    r = row["searches"]["incumbent"]
    wires = r["mapped_actions"]
    ids = [i for i, a in enumerate(wires) if a is not None]
    if r["fallback"] or not ids:
        return [row["raw"]], None, None
    actions = [wires[i] for i in ids]
    if (
        len(set(actions)) != len(actions)
        or r["choice"] not in actions
        or not set(actions) <= set(row["candidates"])
    ):
        raise ValueError("Invalid incumbent candidate mapping")
    basic = features(r, row["raw"])[ids]
    worlds = r["worlds"]
    world_mass = np.array([w["weight"] for w in worlds], dtype=float)
    world_mass /= world_mass.sum()
    matrices, masses, means, worsts, bests = [], [], [], [], []
    col_rank, regrets, wins = [], [], []
    for weight, w in zip(world_mass, worlds, strict=True):
        m = np.asarray(w["matrix"])[ids]
        p = np.asarray(w["priors"], dtype=float)
        p /= p.sum()
        matrices.append(m)
        masses.append(weight * p)
        means.append(m @ p)
        worsts.append(m.min(1))
        bests.append(m.max(1))
        col_rank.append(normalize(m))
        # Relative payoff loss under each compatible world/reply.
        regrets.append(m.max(0)[None, :] - m)
        wins.append(np.isclose(m, m.max(0)[None, :], atol=1e-10))
    m = np.concatenate(matrices, axis=1)
    p = np.concatenate(masses)
    mean = np.asarray(means)
    regret = np.concatenate(regrets, axis=1)
    rank = np.concatenate(col_rank, axis=1)
    best = np.concatenate(wins, axis=1)
    weighted_std = np.sqrt(((m - basic[:, 0, None]) ** 2) @ p)
    weighted_gain = np.asarray(mean) - mean.max(1)[:, None]
    # Quantiles of each candidate's payoff over the selected scenarios and replies.
    q = []
    for values in m:
        order = np.argsort(values, kind="stable")
        cdf = np.cumsum(p[order])
        q.append(values[order[np.searchsorted(cdf, [0.1, 0.5, 0.9])]])
    q = np.array(q)
    extras = np.column_stack(
        [
            weighted_std,
            mean.min(0),
            mean.max(0),
            world_mass @ worsts,
            world_mass @ bests,
            weighted_gain.min(0),
            rank @ p,
            best @ p,
            regret.max(1),
            (regret**2) @ p,
            q,
            np.log(np.clip(basic[:, 5], 1e-9, 1)),
            [a == r["choice"] for a in actions],
            [a.count("switch ") for a in actions],
            [a.count(" mega") for a in actions],
            [a.count("pass") for a in actions],
            np.array(ids) / max(1, len(wires) - 1),
        ]
    )
    candidate = np.column_stack([basic, extras])
    relative = normalize(candidate)
    candidate = np.column_stack([candidate, relative])
    # Root summaries describe when the model ought to trust one scoring rule more.
    sorted_prob = np.sort(basic[:, 5])
    sorted_exp = np.sort(basic[:, 0])
    root_context = np.array(
        [
            np.log1p(row["realized_turn"]),
            len(actions) / 8,
            basic[:, 0].max(),
            basic[:, 0].min(),
            basic[:, 0].std(),
            sorted_exp[-1] - sorted_exp[-2] if len(actions) > 1 else 0,
            sorted_prob[-1],
            sorted_prob[-1] - sorted_prob[-2] if len(actions) > 1 else 1,
            weighted_std.mean(),
            basic[:, 3].mean(),
            basic[:, 4].mean(),
            np.mean([v["features"][1] for v in row["predictions"]["slots"].values()])
            if row["predictions"]["slots"]
            else 0,
            np.mean([v["features"][9] for v in row["predictions"]["slots"].values()])
            if row["predictions"]["slots"]
            else 0,
        ]
    )
    if not np.isfinite(candidate).all() or not np.isfinite(root_context).all():
        raise ValueError("Nonfinite ranking features")
    return actions, candidate, root_context


def make_row(row, terminal=False):
    actions, x, context = public_inputs(row)
    result = dict(
        actions=actions,
        x=x,
        context=context,
        raw=row["raw"],
        incumbent=row["searches"]["incumbent"]["choice"],
        roster=tuple(row["roster"]),
        obs=row["obs_sha256"],
        seed=row["game_seed"],
    )
    if terminal:
        y = np.asarray(row["terminal"])
        result["y"] = y[:, [row["candidates"].index(a) for a in actions]]
    return result


def transformed(row, cscale, xscale, model):
    x = (row["x"] - xscale[0]) / xscale[1]
    context = (row["context"] - cscale[0]) / cscale[1]
    # Linear rankers operate only on root-relative differences. This removes
    # between-position outcome differences while keeping score magnitude.
    if model == "rich_linear":
        return x - x.mean(0)
    if model == "context_pairwise":
        x = x - x.mean(0)
        interactions = (x[:, :7, None] * context[None, None, :]).reshape(len(x), -1)
        return np.column_stack([x, interactions])
    return np.column_stack([x, np.broadcast_to(context, (len(x), len(context)))])


def scale(values):
    a = np.asarray(values)
    std = a.std(0)
    return a.mean(0), np.where(std > 1e-7, std, 1)


def estimator(model, n):
    if model == "nonlinear_pairwise":
        return Nonlinear(n)
    return nn.Linear(n, 1, bias=False)


class Nonlinear(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.linear = nn.Linear(n, 1, bias=False)
        self.hidden = nn.Sequential(nn.Linear(n, 16), nn.Tanh(), nn.Linear(16, 1, bias=False))

    def forward(self, x):
        return self.linear(x) + self.hidden(x)


def fit_ranker(rows, model):
    rows = [r for r in rows if r["x"] is not None and len(r["actions"]) > 1]
    cscale = scale([r["context"] for r in rows])
    xscale = scale(np.concatenate([r["x"] for r in rows]))
    xlist = []
    pair_i = []
    pair_j = []
    targets = []
    weights = []
    start = 0
    for row in rows:
        x = transformed(row, cscale, xscale, model)
        i, j = np.triu_indices(len(x), 1)
        differences = row["y"][:, i] - row["y"][:, j]
        if model == "rich_linear":
            target = differences.mean(0)
        else:
            target = ((differences > 0) + 0.5 * (differences == 0)).mean(0)
        xlist.append(x)
        pair_i.extend(i + start)
        pair_j.extend(j + start)
        targets.extend(target)
        weights.extend(np.full(len(i), 1 / len(i)))
        start += len(x)
    x = torch.from_numpy(np.concatenate(xlist)).float()
    i = torch.as_tensor(pair_i)
    j = torch.as_tensor(pair_j)
    y = torch.tensor(targets, dtype=torch.float32)
    weight = torch.tensor(weights, dtype=torch.float32)
    weight /= weight.sum()
    torch.manual_seed(SEED)
    net = estimator(model, x.shape[1])
    if model != "nonlinear_pairwise":
        nn.init.zeros_(net.weight)
    optimizer = torch.optim.LBFGS(
        net.parameters(), max_iter=100, line_search_fn="strong_wolfe", tolerance_grad=1e-6
    )
    regularization = 0.02 if model == "nonlinear_pairwise" else 0.01

    def closure():
        optimizer.zero_grad()
        s = net(x).flatten()
        diff = s[i] - s[j]
        if model == "rich_linear":
            loss = (weight * (diff - y).square()).sum()
        else:
            loss = (
                weight * nn.functional.binary_cross_entropy_with_logits(diff, y, reduction="none")
            ).sum()
        loss += regularization * sum(p.square().sum() for p in net.parameters())
        loss.backward()
        return loss

    optimizer.step(closure)
    return dict(
        model=model,
        dimension=x.shape[1],
        cscale=[v.tolist() for v in cscale],
        xscale=[v.tolist() for v in xscale],
        state={k: v.detach().numpy().tolist() for k, v in net.state_dict().items()},
    )


def loaded(model):
    net = estimator(model["model"], model["dimension"])
    net.load_state_dict({k: torch.tensor(v) for k, v in model["state"].items()})
    return net.eval()


@torch.no_grad()
def predict(row, model, net):
    if row["x"] is None:
        return np.zeros(len(row["actions"]))
    x = transformed(row, np.asarray(model["cscale"]), np.asarray(model["xscale"]), model["model"])
    score = net(torch.from_numpy(x).float()).flatten().numpy()
    # Bring learned pairwise log odds to a bounded preference margin for gating.
    return score if model["model"] == "rich_linear" else score / 4


def decision(row, scores, gate):
    action = row["actions"][int(np.argmax(scores))]
    incumbent = row["incumbent"]
    if incumbent not in row["actions"]:
        return row["raw"]
    baseline = row["actions"].index(incumbent)
    return action if scores.max() - scores[baseline] > gate else incumbent


def folds(rows):
    rosters = sorted({r["roster"] for r in rows}, key=lambda v: sha256(repr(v).encode()).digest())
    return {r: i % FOLDS for i, r in enumerate(rosters)}


def search_training(rows):
    groups = folds(rows)
    predicted = {m: [None] * len(rows) for m in MODELS}
    for fold in range(FOLDS):
        held = [r for r in rows if groups[r["roster"]] == fold]
        seen = {r["obs"] for r in held}
        train = [r for r in rows if groups[r["roster"]] != fold and r["obs"] not in seen]
        for name in MODELS:
            model = fit_ranker(train, name)
            net = loaded(model)
            for i, r in enumerate(rows):
                if groups[r["roster"]] == fold:
                    predicted[name][i] = predict(r, model, net)
        print("Held-out roster fold", fold, flush=True)
    baseline = np.array([r["y"][:, r["actions"].index(r["incumbent"])].mean() for r in rows])
    from offline.v52_audit import interval

    result = []
    for name in MODELS:
        for gate in GATES:
            choices = [decision(r, p, gate) for r, p in zip(rows, predicted[name], strict=True)]
            values = np.array(
                [
                    r["y"][:, r["actions"].index(a)].mean()
                    for r, a in zip(rows, choices, strict=True)
                ]
            )
            result.append(
                dict(
                    model=name,
                    gate=gate,
                    changed=sum(a != r["incumbent"] for a, r in zip(choices, rows, strict=True)),
                    score=float(values.mean()),
                    vs_incumbent=interval(values - baseline, [r["roster"] for r in rows]),
                )
            )
    # The single confirmatory variant is selected exclusively by held-out old outcomes.
    best = max(result, key=lambda r: (r["score"], -r["changed"]))
    return best, result


def training():
    return {seed: load_results(TRAIN / str(seed)) for seed in TRAIN_SEEDS}


def unique(rows):
    seen = set()
    result = []
    for row in rows:
        if row["obs_sha256"] not in seen:
            result.append(row)
            seen.add(row["obs_sha256"])
    return result


def prepare():
    train = training()
    raw = unique([r for p in train.values() for r in p])
    rows = [make_row(r, True) for r in raw]
    best, cv = search_training(rows)
    models = {name: fit_ranker(rows, name) for name in MODELS}
    previous = fit_blend(train)
    source = {
        str(p): digest(p)
        for p in [
            Path(__file__),
            Path("offline/v5_blend.py"),
            Path("offline/v5_scoring.py"),
            *[TRAIN / str(s) / f"{k}.json" for s in TRAIN_SEEDS for k in ("roots", "results")],
        ]
    }
    artifact = dict(
        primary=dict(model=best["model"], gate=best["gate"]),
        cv=cv,
        models=models,
        previous=previous,
        sources=source,
        training_roots=len(rows),
    )
    OUT.mkdir(parents=True, exist_ok=True)
    save_json(OUT / "model.json", artifact)
    return artifact


def prepare_probe(model):
    nets = {name: loaded(m) for name, m in model["models"].items()}
    for seed in PROBE_SEEDS:
        path = PROBE / str(seed) / "roots.json"
        roots = json.loads(path.read_text())
        rows = roots["rows"]
        if any("terminal" in r for r in rows):
            raise ValueError("Outcome present in root inputs")
        all_decisions = []
        for row in rows:
            r = make_row(row)
            choices = blend_decisions(row, model["previous"])
            for name, m in model["models"].items():
                s = predict(r, m, nets[name])
                choices[name] = decision(r, s, 0)
                if name == model["primary"]["model"]:
                    choices["primary"] = decision(r, s, model["primary"]["gate"])
            all_decisions.append(choices)
        save_json(
            OUT / f"choices_{seed}.json",
            dict(
                roots_sha256=digest(path),
                model_sha256=digest(OUT / "model.json"),
                choices=all_decisions,
            ),
        )


def evaluate():
    model = json.loads((OUT / "model.json").read_text())
    for path, expected in model["sources"].items():
        if digest(path) != expected:
            raise ValueError("Frozen training/model source drift")
    old = [r for p in training().values() for r in p]
    seen_games = {r["game_seed"] for r in old}
    seen_obs = {r["obs_sha256"] for r in old}
    rows = []
    choices = []
    panels = {}
    for s in PROBE_SEEDS:
        c = json.loads((OUT / f"choices_{s}.json").read_text())
        if c["roots_sha256"] != digest(PROBE / str(s) / "roots.json") or c[
            "model_sha256"
        ] != digest(OUT / "model.json"):
            raise ValueError("Frozen decision artifact drift")
        r = load_results(PROBE / str(s))
        for row in r:
            if row["game_seed"] in seen_games:
                raise ValueError("Repeated game seed")
            seen_games.add(row["game_seed"])
        panels[str(s)] = measure(r, c["choices"])
        rows.extend(r)
        choices.extend(c["choices"])
    keep = []
    for i, r in enumerate(rows):
        if r["obs_sha256"] not in seen_obs:
            keep.append(i)
            seen_obs.add(r["obs_sha256"])
    result = dict(
        primary=model["primary"],
        panels=panels,
        pooled=measure(rows, choices),
        unseen=measure([rows[i] for i in keep], [choices[i] for i in keep]),
        unseen_count=len(keep),
    )
    save_json(OUT / "summary.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "evaluate"))
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.action == "prepare":
        if (OUT / "model.json").exists():
            raise ValueError("Model already frozen")
        model = prepare()
        prepare_probe(model)
        print(json.dumps(model["primary"], indent=2))
    else:
        print(json.dumps(evaluate(), indent=2))


if __name__ == "__main__":
    main()
