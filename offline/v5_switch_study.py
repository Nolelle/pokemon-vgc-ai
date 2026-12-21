"""Opponent-disjoint offline switch forecasting study using saved public states."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from offline.v5_ladder_analysis import inspect_game, locate
from offline.v5_ladder_forecasts import observed_labels, predict_prefixes
from vgc.bc.replay_supervision import audit_raw_log
from vgc.damage import _type_effectiveness
from vgc.data import load_species
from vgc.replay_parse import parse_replay
from vgc.rl.v5_live import load_live_rust_policy

FEATURES = (
    "frozen_switch_log_odds",
    "hp_fraction",
    "partner_hp_fraction",
    "turn_log",
    "first_turn",
    "status_present",
    "positive_boosts",
    "negative_boosts",
    "protect_counter",
    "possible_bench",
    "revealed_alive_bench",
    "own_active_count",
    "own_mean_active_hp",
    "incoming_stab_type_pressure",
    "outgoing_stab_type_pressure",
    "own_side_conditions",
    "opposing_side_conditions",
)
RIDGE = 0.01
EPS = 1e-7


def opponent_id(name):
    return re.sub(r"[^a-z0-9]", "", name.lower())


def hp_fraction(mon):
    return float(mon["current_hp"] / mon["max_hp"]) if mon and mon["max_hp"] else 0.0


def active_members(side):
    # The slot name can lag a forme change. Resolve the current active record
    # using Champions Dex transition metadata (including non-base Mega preforms).
    active = [m for m in side["pokemon"] if m["active"]]
    members = {m["species_id"]: m for m in active}
    aliases = {}
    for mon in active:
        dex = load_species().get(mon["species_id"], {})
        for alias in (mon["base_species_id"], dex.get("changesFrom"), dex.get("battleOnly")):
            if isinstance(alias, str):
                aliases[opponent_id(alias)] = mon
    return [
        members.get(species) or aliases[species] if species else None
        for species in side["active_species"]
    ]


def type_pressure(attackers, defenders):
    mult = max(
        (
            _type_effectiveness(t.title(), defender["types"])
            for attacker in attackers
            if attacker
            for t in attacker["types"]
            for defender in defenders
            if defender
        ),
        default=1.0,
    )
    return np.log2(max(mult, 0.25))


def public_features(decision, slot, probabilities):
    """Use the frozen head plus generic mechanics from this decision snapshot."""
    state = decision["state"]
    opponent, ours = state["opponent_side"], state["our_side"]
    opp_active, own_active = active_members(opponent), active_members(ours)
    mon, partner = opp_active[slot], opp_active[1 - slot]
    if mon is None:
        raise ValueError("Occupied-slot features requested for empty slot")
    move, switch, _ = probabilities
    p_switch = np.clip(switch / max(move + switch, EPS), EPS, 1 - EPS)
    boosts = [value for _, value in mon["boosts"]]
    fainted = sum(m["fainted"] for m in opponent["pokemon"])
    known_bench = sum(
        not (m["active"] or m["fainted"]) and m["revealed"] for m in opponent["pokemon"]
    )
    features = [
        np.log(p_switch / (1 - p_switch)),
        hp_fraction(mon),
        hp_fraction(partner),
        np.log1p(decision["turn"]),
        float(mon["first_turn"]),
        float(mon["status"] is not None),
        sum(max(0, b) for b in boosts),
        sum(max(0, -b) for b in boosts),
        mon["protect_counter"],
        max(0, 4 - fainted - sum(m is not None for m in opp_active)),
        known_bench,
        sum(m is not None for m in own_active),
        sum(hp_fraction(m) for m in own_active) / max(1, sum(m is not None for m in own_active)),
        type_pressure(own_active, [mon]),
        type_pressure([mon], own_active),
        len(ours["side_conditions"]),
        len(opponent["side_conditions"]),
    ]
    return float(p_switch), [float(v) for v in features]


def build_rows(log_path, checkpoint):
    log_bytes = log_path.read_bytes()
    games = [json.loads(line) for line in log_bytes.splitlines() if line.strip()]
    hashes = {g["checkpoint_sha256"] for g in games if g.get("policy_arch") == "v5"}
    with checkpoint.open("rb") as handle:
        sha = hashlib.file_digest(handle, "sha256").hexdigest()
    if hashes != {sha}:
        raise ValueError("Expected a single matching frozen V5 checkpoint")
    model = load_live_rust_policy(checkpoint, device="cpu")
    rows = []
    for i, game in enumerate(games):
        verified = inspect_game(game, log_path)
        bundle = json.loads(locate(log_path, game["state_replay_path"]).read_text())
        decisions = [d for d in bundle["decisions"] if d["phase"] == "move"]
        # The V4 arm receives a retrospective hypothetical V5 head forecast.
        forecasts = predict_prefixes(model, bundle)
        protocol = "\n".join("|".join(m) for m in bundle["messages"])
        audit = audit_raw_log(protocol)
        parsed = parse_replay(bundle["battle_tag"], None, protocol)
        records = {
            r["turn"]: r
            for r in parsed.records
            if r["decision_kind"] == "turn" and r["player"] != bundle["player_side"]
        }
        for prediction, decision, turn in zip(forecasts, decisions, verified["turns"], strict=True):
            if prediction["turn"] != decision["turn"] or prediction["turn"] != turn["turn"]:
                raise ValueError("Turn alignment mismatch")
            if game.get("policy_arch") == "v5" and turn["clock"]["fallback_reason"] == "none":
                if prediction["history_nonzero"] != turn["rust"]["history_nonzero"]:
                    raise ValueError("History mismatch against live trace")
            for slot, (label, reason) in enumerate(observed_labels(records[turn["turn"]], audit)):
                if turn["opponent_active"][slot] is None:
                    continue
                p, features = public_features(decision, slot, prediction["probabilities"][slot])
                rows.append(
                    {
                        "battle_tag": game["battle_tag"],
                        "opponent": opponent_id(game["opponent"]),
                        "arm": verified["arm"],
                        "turn": turn["turn"],
                        "slot": slot,
                        "label": label,
                        "label_reason": reason,
                        "frozen_probability": p,
                        "features": features,
                        "observation_sha256": prediction["observation_sha256"],
                    }
                )
        if (i + 1) % 50 == 0:
            print(f"Reconstructed {i + 1}/{len(games)} games", flush=True)
    return {
        "checkpoint_sha256": sha,
        "ladder_log_sha256": hashlib.sha256(log_bytes).hexdigest(),
        "games": len(games),
        "feature_names": FEATURES,
        "rows": rows,
    }


def group_folds(groups, folds, seed):
    """Assign opponents whole to folds, balancing count without looking at labels."""
    sizes = Counter(groups)
    if len(sizes) < folds:
        raise ValueError("Too few disjoint opponents")
    rng = np.random.default_rng(seed)
    keys = list(sizes)
    rng.shuffle(keys)
    totals = np.zeros(folds, dtype=int)
    assignment = {}
    for key in sorted(keys, key=lambda k: -sizes[k]):
        fold = int(totals.argmin())
        assignment[key] = fold
        totals[fold] += sizes[key]
    return np.array([assignment[g] for g in groups])


def sigmoid(x):
    return 1 / (1 + np.exp(-np.clip(x, -50, 50)))


def fit_logistic(x, y, ridge=RIDGE):
    """Small L2 logistic regression, with intercept and train-only standardization."""
    mean, std = x.mean(axis=0), x.std(axis=0)
    std = np.where(std > 1e-8, std, 1.0)
    design = np.column_stack([np.ones(len(x)), (x - mean) / std])
    w = np.zeros(design.shape[1])
    penalty = np.diag([0.0] + [ridge] * (len(w) - 1))
    for _ in range(50):
        p = sigmoid(design @ w)
        h = (design.T * (p * (1 - p))) @ design / len(x) + penalty
        grad = design.T @ (p - y) / len(x) + penalty @ w
        step = np.linalg.solve(h, grad)
        w -= step
        if np.max(np.abs(step)) < 1e-8:
            break
    return mean, std, w


def predict_logistic(model, x):
    mean, std, w = model
    design = np.column_stack([np.ones(len(x)), (x - mean) / std])
    return sigmoid(design @ w)


def threshold(y, probability):
    """Choose max F1 on training examples; ties choose the higher threshold."""
    order = np.argsort(-probability, kind="stable")
    p, y = probability[order], y[order]
    ends = np.flatnonzero(np.r_[p[:-1] != p[1:], True])
    tp = y.cumsum()[ends]
    f1 = 2 * tp / (ends + 1 + y.sum())
    return float(p[ends[np.argmax(f1)]])


def metrics(y, p, chosen):
    p = np.clip(p, EPS, 1 - EPS)
    tp = int(np.sum(chosen & (y == 1)))
    fp = int(np.sum(chosen & (y == 0)))
    fn = int(np.sum(~chosen & (y == 1)))
    tn = int(np.sum(~chosen & (y == 0)))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    return {
        "n": len(y),
        "switches": int(y.sum()),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "accuracy": (tp + tn) / len(y),
        "precision": precision,
        "recall": recall,
        "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0,
        "nll": float(-np.mean(y * np.log(p) + (1 - y) * np.log1p(-p))),
        "brier": float(np.mean((y - p) ** 2)),
    }


def cross_fit(rows, seed):
    y = np.array([r["label"] for r in rows], dtype=int)
    x = np.array([r["features"] for r in rows])
    frozen = np.array([r["frozen_probability"] for r in rows])
    groups = np.array([r["opponent"] for r in rows])
    folds = group_folds(groups, 5, seed)
    names = ("frozen_0.5", "frozen_tuned", "logit_calibrated", "public_features", "frequency")
    probs = {name: np.zeros(len(y)) for name in names}
    chosen = {name: np.zeros(len(y), dtype=bool) for name in names}
    fold_records = []
    for k in range(5):
        train, test = folds != k, folds == k
        assert not set(groups[train]) & set(groups[test])
        train_probs = {
            "frozen_0.5": frozen[train],
            "frozen_tuned": frozen[train],
            "frequency": np.full(sum(train), y[train].mean()),
        }
        test_probs = {
            "frozen_0.5": frozen[test],
            "frozen_tuned": frozen[test],
            "frequency": np.full(sum(test), y[train].mean()),
        }
        for name, data in (("logit_calibrated", x[:, :1]), ("public_features", x)):
            model = fit_logistic(data[train], y[train])
            train_probs[name] = predict_logistic(model, data[train])
            test_probs[name] = predict_logistic(model, data[test])
        thresholds = {}
        for name in names:
            cutoff = (
                0.5
                if name in ("frozen_0.5", "frequency")
                else threshold(y[train], train_probs[name])
            )
            thresholds[name] = cutoff
            probs[name][test] = test_probs[name]
            chosen[name][test] = test_probs[name] >= cutoff
        fold_records.append(
            {
                "fold": k,
                "test_opponents": sorted(set(groups[test])),
                "n_train": int(sum(train)),
                "n_test": int(sum(test)),
                "thresholds": thresholds,
            }
        )
    return y, groups, probs, chosen, fold_records


def paired_bootstrap(y, groups, p, chosen, seed, count=1000):
    """Cluster bootstrap by opponent of paired out-of-fold predictions."""
    rng = np.random.default_rng(seed)
    keys = np.unique(groups)
    positions = [np.flatnonzero(groups == key) for key in keys]
    comparisons = {}
    for candidate, baseline in (
        ("public_features", "frozen_tuned"),
        ("logit_calibrated", "frozen_tuned"),
        ("public_features", "logit_calibrated"),
    ):
        draws = []
        for _ in range(count):
            idx = np.concatenate([positions[j] for j in rng.integers(len(keys), size=len(keys))])
            a = metrics(y[idx], p[candidate][idx], chosen[candidate][idx])
            b = metrics(y[idx], p[baseline][idx], chosen[baseline][idx])
            draws.append([a[key] - b[key] for key in ("f1", "nll", "brier")])
        comparisons[f"{candidate}_minus_{baseline}"] = {
            key: np.quantile(np.asarray(draws)[:, i], [0.025, 0.975]).tolist()
            for i, key in enumerate(("f1", "nll", "brier"))
        }
    return comparisons


def describe_frozen(rows):
    y = np.array([r["label"] for r in rows])
    p = np.array([r["frozen_probability"] for r in rows])
    x = np.array([r["features"] for r in rows])

    def group(name, values, edges):
        return {
            name: [
                {
                    "lower": lo,
                    "upper": hi,
                    "n": int(mask.sum()),
                    "switches": int(y[mask].sum()),
                    "mean_prediction": float(p[mask].mean()),
                    "observed_rate": float(y[mask].mean()),
                }
                for lo, hi in zip(edges[:-1], edges[1:], strict=True)
                if (mask := (values >= lo) & (values < hi)).any()
            ]
        }

    return {
        **group("prediction_reliability", p, [0, 0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 1.01]),
        **group("possible_bench", x[:, FEATURES.index("possible_bench")], [0, 1, 2, 3, 4]),
        **group("hp_fraction", x[:, FEATURES.index("hp_fraction")], [0, 0.25, 0.5, 0.75, 1.01]),
        **group(
            "incoming_stab_type_pressure",
            x[:, FEATURES.index("incoming_stab_type_pressure")],
            [-3, 0, 1, 3],
        ),
    }


def evaluate(rows, seed):
    labeled = [r for r in rows if r["label"] in (0, 1)]
    y, groups, probs, chosen, folds = cross_fit(labeled, seed)
    arm = np.array([r["arm"] for r in labeled])
    subsets = {
        "all": np.ones(len(y), bool),
        "actual_v5": np.array(["v5c" in a for a in arm]),
        **{a: arm == a for a in sorted(set(arm))},
    }
    summaries = {
        name: {
            method: metrics(y[mask], p[mask], chosen[method][mask]) for method, p in probs.items()
        }
        for name, mask in subsets.items()
        if mask.any()
    }
    for i, row in enumerate(labeled):
        row["out_of_fold"] = {
            name: {"p": float(probs[name][i]), "switch": bool(chosen[name][i])} for name in probs
        }
    return {
        "labeled": len(labeled),
        "masked": len(rows) - len(labeled),
        "opponents": len(set(groups)),
        "metrics": summaries,
        "diagnostics": describe_frozen(labeled),
        "folds": folds,
        "paired_cluster_bootstrap_95": paired_bootstrap(y, groups, probs, chosen, seed + 1),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ladder-log", type=Path, default=Path("runs/ladder-v5c-ab/ladder.jsonl"))
    parser.add_argument(
        "--checkpoint", type=Path, default=Path("runs/v5_extended/12600000/C/policy_1500000.pt")
    )
    parser.add_argument("--out-dir", type=Path, default=Path("runs/v5_switch_study"))
    parser.add_argument("--seed", type=int, default=20261218)
    args = parser.parse_args()
    torch.set_num_threads(1)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    data = build_rows(args.ladder_log, args.checkpoint)
    result = evaluate(data["rows"], args.seed)
    result.update(
        {
            "games": data["games"],
            "checkpoint_sha256": data["checkpoint_sha256"],
            "ladder_log_sha256": data["ladder_log_sha256"],
            "feature_names": FEATURES,
            "seed": args.seed,
            "ridge": RIDGE,
        }
    )
    (args.out_dir / "rows.json").write_text(json.dumps(data, allow_nan=False) + "\n")
    (args.out_dir / "report.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(result["metrics"], indent=2))


if __name__ == "__main__":
    main()
