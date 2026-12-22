"""Score the saved value estimates on public games, and refit a small head on held-out players."""

from __future__ import annotations

import json

import numpy as np

from offline import diag_rosters as dr
from selfplay.v5_teacher import save_json

OUT = dr.OUT
STAGES = ((1, 1), (2, 3), (4, 5), (6, 99))


def logit(p):
    p = np.clip(p, 1e-3, 1 - 1e-3)
    return np.log(p / (1 - p))


def auc(pred, won):
    """Chance a win outranks a loss (average ranks for ties)."""
    _, inverse, counts = np.unique(pred, return_inverse=True, return_counts=True)
    rank = (np.cumsum(counts) - (counts - 1) / 2)[inverse]
    pos = won > 0.5
    n, m = pos.sum(), (~pos).sum()
    return float((rank[pos].sum() - n * (n + 1) / 2) / (n * m)) if n and m else float("nan")


def fit(x, y, w, ridge, steps=25):
    """Weighted ridge logistic regression; the first column is the intercept (unpenalised)."""
    beta, penalty = np.zeros(x.shape[1]), np.full(x.shape[1], ridge)
    penalty[0] = 1e-6
    for _ in range(steps):
        p = 1 / (1 + np.exp(-x @ beta))
        h = (x * (w * p * (1 - p))[:, None]).T @ x + np.diag(penalty)
        step = np.linalg.solve(h, x.T @ (w * (y - p)) - penalty * beta)
        beta += step
        if np.abs(step).max() < 1e-6:
            break
    return beta


def table():
    games = [
        r
        for r in map(json.loads, (OUT / "public.jsonl").read_text().splitlines())
        if "skip" not in r
    ]
    cols = dict(game=[], turn=[], value=[], health=[], balance=[], won=[], elo=[])
    contexts = []
    for i, g in enumerate(games):
        n = len(g["turns"])
        a, b = g["rating"], g["foe_rating"]
        elo = 1 / (1 + 10 ** ((b - a) / 400)) if a and b else 0.5
        for k, v in dict(
            game=[i] * n,
            turn=g["turns"],
            value=g["value"],
            health=g["health"],
            balance=g["balance"],
            won=[g["won"]] * n,
            elo=[elo] * n,
        ).items():
            cols[k] += v
        contexts.append(np.load(OUT / "public" / f"{g['tag']}.npz")["context"].astype(np.float32))
    return games, {k: np.array(v, float) for k, v in cols.items()}, np.concatenate(contexts)


def paired(d, use, a, b, games, draws=400):
    """AUC of a, b and their difference, resampling games."""
    rng = np.random.default_rng(4)
    by = {}
    for i in np.flatnonzero(use):
        by.setdefault(int(d["game"][i]), []).append(i)
    keys = [np.array(v) for v in by.values()]
    seen = [auc(x[use], d["won"][use]) for x in (a, b)]
    diff = []
    for _ in range(draws):
        i = np.concatenate([keys[k] for k in rng.integers(len(keys), size=len(keys))])
        diff.append(auc(a[i], d["won"][i]) - auc(b[i], d["won"][i]))
    return dict(
        n=int(use.sum()),
        a=round(seen[0], 3),
        b=round(seen[1], 3),
        diff=[round(float(v), 3) for v in (seen[0] - seen[1], *np.quantile(diff, [0.025, 0.975]))],
    )


def main():
    games, d, context = table()
    names = [(g["me"], g["foe"]) for g in games]
    g = d["game"].astype(int)
    bot = np.array(["bot" in a or "bot" in b for a, b in names])
    high = np.array([min(x["rating"] or 0, x["foe_rating"] or 0) >= 1400 for x in games])
    groups = dict(all=np.ones(len(games), bool), no_named_bots=~bot, both_1400=high)
    out = dict(games={k: int(v.sum()) for k, v in groups.items()})
    for name, keep in groups.items():
        for lo, hi in (*STAGES, (2, 5)):
            use = keep[g] & (d["turn"] >= lo) & (d["turn"] <= hi)
            out[f"{name} turns {lo}-{hi} value vs health"] = paired(
                d, use, d["value"], d["health"], games
            )
    for lo, hi in STAGES:
        use = (d["turn"] >= lo) & (d["turn"] <= hi)
        cells = []
        for a in np.arange(0, 1, 0.2):
            c = use & (d["value"] >= a) & (d["value"] < a + 0.2001)
            cells.append(
                [
                    round(float(d["value"][c].mean()), 2),
                    round(float(d["won"][c].mean()), 2),
                    int(c.sum()),
                ]
            )
        out[f"calibration turns {lo}-{hi} (forecast, real, n)"] = cells
        even = use & (d["balance"] == 0)
        out[f"even count turns {lo}-{hi}"] = dict(
            n=int(even.sum()),
            forecast=round(float(d["value"][even].mean()), 3),
            real=round(float(d["won"][even].mean()), 3),
            auc=round(auc(d["value"][even], d["won"][even]), 3),
        )
    # Refit heads: players are split, so no test player appears in training.
    accounts = sorted({a for pair in names for a in pair})
    keepers = d["turn"] <= 8
    preds = {k: np.full((5, len(g)), np.nan) for k in ("scalar", "context", "health")}
    for split in range(5):
        rng = np.random.default_rng(100 + split)
        held = set(rng.permutation(accounts)[: len(accounts) // 2])
        side = np.array([(a in held) + (b in held) for a, b in names])
        train, test = (side == 0)[g] & keepers, (side == 2)[g]
        per = np.bincount(g[train], minlength=len(games))
        w = 1 / per[g[train]]
        mean, std = context[train].mean(0), context[train].std(0) + 1e-3
        late = d["turn"] >= 4
        base = np.stack([np.ones(len(g)), logit(d["value"]), logit(d["value"]) * late, late], 1)
        hp = np.stack(
            [np.ones(len(g)), logit(d["health"]), logit(d["health"]) * late, d["balance"]], 1
        )
        full = np.concatenate([base, (context - mean) / std], 1)
        for k, x, ridge in (("scalar", base, 0.1), ("health", hp, 0.1), ("context", full, 300.0)):
            beta = fit(x[train], d["won"][train], w, ridge)
            preds[k][split, test] = 1 / (1 + np.exp(-x[test] @ beta))
        print(
            "split",
            split,
            "train games",
            int((side == 0).sum()),
            "test games",
            int((side == 2).sum()),
            flush=True,
        )
    seen = ~np.isnan(preds["context"]).all(0)
    p = {
        k: np.where(seen, np.nanmean(np.where(np.isnan(v), np.nan, v), 0), 0.5)
        for k, v in preds.items()
    }
    for lo, hi in (*STAGES, (2, 5)):
        use = seen & (d["turn"] >= lo) & (d["turn"] <= hi)
        row = dict(refit_vs_value=paired(d, use, p["context"], d["value"], games))
        row["brier"] = {
            k: round(float(((x[use] - d["won"][use]) ** 2).mean()), 4)
            for k, x in dict(
                value=d["value"], health_fit=p["health"], scalar=p["scalar"], context=p["context"]
            ).items()
        }
        out[f"held-out players turns {lo}-{hi}"] = row
    save_json(OUT / "public_report.json", out)
    for k, v in out.items():
        print(k, json.dumps(v))


if __name__ == "__main__":
    main()
