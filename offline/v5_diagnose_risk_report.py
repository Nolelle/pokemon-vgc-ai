"""Summarize paired sensitivity estimates. Resample games, not individual hypothetical worlds."""

import json
import numpy as np
from offline.v5_diagnose_risk import OUT, LOG, SEED, RISK, base


def estimate(values):
    if not values:
        return None
    counts = np.zeros((200, 2))
    for game, value in values:
        counts[game] += (value, 1)
    counts = counts[counts[:, 1] > 0]
    picks = np.random.default_rng(SEED).integers(len(counts), size=(10000, len(counts)))
    total, n = counts[picks].sum(axis=1).T
    return dict(
        n=len(values),
        games=len(counts),
        mean=float(counts[:, 0].sum() / len(values)),
        ci95=np.quantile(total / n, [0.025, 0.975]).tolist(),
    )


def conditional(r, a, b):
    data = r["observed"]
    if not data:
        return None
    ia, ib = [r["actions"].index(r["decisions"][k]) for k in (a, b)]
    if ia == ib:
        return 0.0
    return float(
        np.average(
            [(w["values"][ia] - w["values"][ib]) / 2 for w in data],
            weights=[w["weight"] for w in data],
        )
    )


def compare(rows, a, b):
    diff = [r for r in rows if r["decisions"][a] != r["decisions"][b]]
    all_values = [(r["game"], x) for r in rows if (x := conditional(r, a, b)) is not None]
    changed = [(r["game"], x) for r in diff if (x := conditional(r, a, b)) is not None]
    return dict(
        changes=len(diff),
        turn1_changes=sum(r["turn"] == 1 for r in diff),
        estimated_vs_observed=estimate(all_values),
        only_changed=estimate(changed),
        positive=sum(x > 0 for _, x in changed),
        negative=sum(x < 0 for _, x in changed),
        own_expected_delta=estimate(
            [(r["game"], (r["metrics"][a][0] - r["metrics"][b][0]) / 2) for r in diff]
        )
        if a.split("/")[0] == b.split("/")[0]
        else None,
    )


def summarize(rows):
    extra = {}
    for risk in RISK:
        vals = np.array([r["metrics"][f"24/{risk}"] for r in rows])
        extra[str(risk)] = dict(
            predicted_mass=float(vals[:, 3].mean()),
            adversarial_mass=float(vals[:, 2].mean()),
            effective_mass=float((risk * vals[:, 2] + (1 - risk) * vals[:, 3]).mean()),
            width_changes=compare(rows, f"24/{risk}", f"8/{risk}"),
        )
    return dict(
        n=len(rows),
        turn1=sum(r["turn"] == 1 for r in rows),
        games=len({r["game"] for r in rows}),
        extra=extra,
        treatments={
            f"{width}/{risk}": compare(rows, f"{width}/{risk}", f"{width}/0.5")
            for width in (8, 24)
            for risk in RISK
            if risk != 0.5
        },
    )


def main():
    rows = []
    identity = None
    for i, line in enumerate(LOG.read_text().splitlines()):
        game = json.loads(line)
        g = json.loads((OUT / f"game{i:03}.json").read_text())
        if identity is None:
            identity = g["identity"]
            if any(base.digest(k) != v for k, v in identity.items()):
                raise ValueError("Frozen input changed")
        if g["identity"] != identity or g["tag"] != game["battle_tag"]:
            raise ValueError("Mismatched game or source")
        for r in g["rows"]:
            if not (r["status"] == "ok" and r["game"] == i and r["belief_hash_match"]):
                raise ValueError("Invalid decision")
            rows.append(r)
    keep = [r for r in rows if r["columns_match"] and r["live_match"]]
    summary = dict(
        attempts=len(rows),
        columns_match=sum(r["columns_match"] for r in rows),
        live_match=sum(r["live_match"] for r in rows),
        matched=summarize(keep),
    )
    base.save_json(OUT / "summary.json", summary)
    print("Prefix, columns and choice matched", len(keep), "/", len(rows))


if __name__ == "__main__":
    main()
