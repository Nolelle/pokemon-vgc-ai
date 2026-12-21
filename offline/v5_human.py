"""Cross-fit human-proxy joint reply probabilities using frozen public search captures."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch

from offline.audit_ladder_decisions import matches
from offline.v52_audit import interval
from offline.v5_reply_study import diversity_selection
from offline.v5_switch_study import opponent_id
from selfplay.v5_teacher import digest, save_json
from vgc.rl.rust_search import _base_species_id

OUT = Path("runs/v5_human")
CAPTURE = Path("runs/v5_reply_study/rows.jsonl")
STATE = Path("runs/v5_switch_study/rows.json")
LEDGER = Path("runs/ladder-v5c-ab/ladder.jsonl")
MOVES = Path("data/champions/moves.json")
MOVE_DATA = json.loads(MOVES.read_text())
EPS = 1e-12
FEATURES = (
    "log_prior",
    "log_slot_identity_marginal",
    "log_joint_identity_multiplicity",
    "switch_count",
    "mega_count",
    "status_count",
    "physical_count",
    "base_power",
    "priority",
    "accuracy",
    "spread_count",
    "self_target_count",
    "condition_count",
    "switch_low_hp",
    "switch_partner_low_hp",
    "switch_head_log_odds",
    "switch_incoming_pressure",
    "switch_bench",
    "switch_turn",
    "status_low_hp",
    "self_target_low_hp",
    "double_switch",
    "double_status",
    "double_damage",
)
RIDGE = 0.003
FOLDS = 5


def identity(sig):
    kind = sig[0]
    if kind == "switch":
        return (kind, _base_species_id(sig[1]))
    if kind == "move":
        return (kind, sig[1], bool(sig[3]))
    return (kind,)


def signature_features(signatures, priors, public):
    """Candidate features depend only on captured public hypotheses and priors."""
    p = np.asarray(priors, dtype=np.float64)
    if (
        len(p) != len(signatures)
        or len(p) == 0
        or not np.isfinite(p).all()
        or (p < 0).any()
        or p.sum() <= 0
    ):
        raise ValueError("Invalid opponent candidate distribution")
    p /= p.sum()
    idx = [tuple(identity(s) for s in sig) for sig in signatures]
    counts = Counter(idx)
    marginal = [defaultdict(float), defaultdict(float)]
    for signature, prob in zip(idx, p, strict=True):
        for i, item in enumerate(signature):
            marginal[i][item] += prob
    rows = []
    for i, sig in enumerate(signatures):
        x = np.zeros(len(FEATURES))
        x[:3] = (
            np.log(max(p[i], EPS)),
            sum(np.log(max(marginal[j][a], EPS)) for j, a in enumerate(idx[i])),
            np.log(counts[idx[i]]),
        )
        for slot, action in enumerate(sig):
            state = public.get(slot)
            # Empty slots carry pass. State fallback for occupied but omitted slots is neutral.
            hp, partner, odds, pressure, bench, turn = (1, 1, 0, 0, 0, 0)
            if state is not None:
                odds, hp, partner, turn = state[:4]
                pressure, bench = state[13], state[9]
            if action[0] == "switch":
                x[3] += 1
                x[13:19] += [
                    1 - hp,
                    1 - partner,
                    np.clip(odds, -10, 10) / 5,
                    pressure / 2,
                    bench / 2,
                    turn / 3,
                ]
            if action[0] != "move":
                continue
            move = MOVE_DATA.get(action[1], {})
            status = move.get("category") == "Status"
            physical = move.get("category") == "Physical"
            self_target = move.get("target") == "self"
            spread = move.get("target") in ("allAdjacent", "allAdjacentFoes", "all")
            acc = move.get("accuracy", 100)
            x[4:13] += [
                bool(action[3]),
                status,
                physical,
                float(move.get("basePower", 0)) / 100,
                float(move.get("priority", 0)) / 4,
                (100 if acc is True else float(acc or 100)) / 100,
                spread,
                self_target,
                bool(move.get("sideCondition") or move.get("slotCondition")),
            ]
            x[19:21] += [status * (1 - hp), self_target * (1 - hp)]
        x[21:] = [
            x[3] == 2,
            x[5] == 2,
            sum(
                a[0] == "move"
                and MOVE_DATA.get(a[1], {}).get("category") in ("Physical", "Special")
                for a in sig
            )
            == 2,
        ]
        rows.append(x)
    return np.asarray(rows)


def probabilities(features, coefficients):
    logits = np.asarray(features) @ np.asarray(coefficients)
    exp = np.exp(logits - logits.max())
    return exp / exp.sum()


def fold_map(opponents):
    order = sorted(set(opponents), key=lambda name: sha256(f"20261219:{name}".encode()).digest())
    return {name: i % FOLDS for i, name in enumerate(order)}


def load_captures():
    ledger = {r["battle_tag"]: r for r in map(json.loads, LEDGER.read_text().splitlines())}
    state_file = json.loads(STATE.read_text())
    if state_file["ladder_log_sha256"] != digest(LEDGER):
        raise ValueError("Public feature ledger drift")
    states = {(r["battle_tag"], r["turn"], r["slot"]): r for r in state_file["rows"]}
    result = []
    for raw in map(json.loads, CAPTURE.read_text().splitlines()):
        if raw["status"] != "ok" or not raw["belief_hash_matches"]:
            continue
        components = raw["components"]
        known = [i for i, c in enumerate(components) if c["kind"] != "unknown"]
        if not known:
            continue
        opponent = opponent_id(ledger[raw["battle_tag"]]["opponent"])
        public = {}
        for i in range(len(components)):
            row = states.get((raw["battle_tag"], raw["turn"], i))
            if row is not None:
                if row["opponent"] != opponent:
                    raise ValueError("Opponent grouping drift")
                public[i] = row["features"]
        worlds = []
        for world in raw["worlds"]:
            if not world["used"]:
                continue
            sig, prior = world["fetched"], world["fetched_probabilities"]
            if not sig:
                raise ValueError("Used world lacks candidates")
            x = signature_features(sig, prior, public)
            label = np.array([all(matches(components[i], s[i]) for i in known) for s in sig])
            # Compare against the original coverage join, for complete labels.
            if len(known) == 2 and int(label.sum()) != world["joint"]["fetched"]:
                raise ValueError("Joint label reconstruction drift")
            worlds.append(
                dict(
                    x=x,
                    signature=sig,
                    selected=world["selected"],
                    label=label,
                    weight=world["weight"],
                )
            )
        weights = sum(w["weight"] for w in worlds)
        for world in worlds:
            world["weight"] /= weights
        result.append(
            dict(
                tag=raw["battle_tag"],
                turn=raw["turn"],
                opponent=opponent,
                components=components,
                known=known,
                worlds=worlds,
                supported=any(w["label"].any() for w in worlds),
            )
        )
    return result


def fit(rows, method):
    """Optimize the likelihood of observed action identities marginalizing over worlds."""
    legal = [r for r in rows if r["supported"]]
    worlds = [w for r in legal for w in r["worlds"]]
    width = max(len(w["x"]) for w in worlds)
    n_features = 1 if method == "temperature" else len(FEATURES)
    x = np.zeros((len(worlds), width, n_features))
    labels = np.zeros((len(worlds), width), dtype=bool)
    mask = np.zeros((len(worlds), width), dtype=bool)
    weights = np.zeros(len(worlds))
    root = []
    i = 0
    for j, r in enumerate(legal):
        for w in r["worlds"]:
            n = len(w["x"])
            x[i, :n] = w["x"][:, :n_features]
            labels[i, :n] = w["label"]
            mask[i, :n] = True
            weights[i] = w["weight"]
            root.append(j)
            i += 1
    xx, yy, valid, weights, root = map(torch.as_tensor, (x, labels, mask, weights, np.array(root)))
    base = torch.zeros(n_features, dtype=torch.float64)
    base[0] = 1
    theta = base.clone().requires_grad_()
    optimizer = torch.optim.LBFGS(
        [theta], max_iter=60, line_search_fn="strong_wolfe", tolerance_grad=1e-6
    )

    def closure():
        optimizer.zero_grad()
        logits = (xx @ theta).masked_fill(~valid, -torch.inf)
        q = logits.softmax(1)
        mass = torch.zeros(len(legal), dtype=theta.dtype).index_add(
            0, root, weights * (q * yy).sum(1)
        )
        loss = -mass.clamp_min(EPS).log().mean() + RIDGE * ((theta - base) ** 2).sum()
        loss.backward()
        return loss

    optimizer.step(closure)
    coeff = np.zeros(len(FEATURES))
    coeff[:n_features] = theta.detach().numpy()
    return coeff


def selected_signatures(world, q, kind):
    sig = world["signature"]
    if kind == "incumbent":
        return world["selected"]
    order = np.argsort(-q, kind="stable").tolist()
    width = len(world["selected"])
    if kind.endswith("diverse"):
        chosen = diversity_selection(order, dict(enumerate(sig)), width=width)
    else:
        chosen = order[:width]
    return [sig[i] for i in chosen]


def predict_row(row, coeff, selection):
    mass = 0.0
    joint = defaultdict(float)
    hit = False
    slot_hit = [False, False]
    world_hit = 0.0
    switch_prob = [0.0, 0.0]
    for w in row["worlds"]:
        q = probabilities(w["x"], coeff)
        weight = w["weight"]
        mass += weight * float(q[w["label"]].sum())
        for sig, p in zip(w["signature"], q, strict=True):
            joint[tuple(identity(s) for s in sig)] += weight * float(p)
            for i, s in enumerate(sig):
                if s[0] == "switch":
                    switch_prob[i] += weight * float(p)
        selected = selected_signatures(w, q, selection)
        found = any(
            all(matches(row["components"][i], s[i]) for i in row["known"]) for s in selected
        )
        hit = hit or found
        world_hit += weight * found
        for i in row["known"]:
            slot_hit[i] |= any(matches(row["components"][i], s[i]) for s in selected)
    out = dict(
        mass=mass,
        nll=-np.log(max(mass, EPS)),
        coverage=hit,
        world_coverage=world_hit,
        slot_hit=slot_hit,
        switch_prob=switch_prob,
    )
    if len(row["known"]) == 2:
        top = max(joint, key=joint.get)
        want = tuple(
            (c["kind"], _base_species_id(c["id"]))
            if c["kind"] == "switch"
            else ("move", c["id"], bool(c["mega"]))
            if c["kind"] == "move"
            else (c["kind"],)
            for c in row["components"]
        )
        out.update(
            brier=sum(p * p for p in joint.values()) + 1 - 2 * mass,
            top_confidence=joint[top],
            top_correct=top == want,
        )
    return out


def calibration(rows, predictions):
    pairs = [
        (p["top_confidence"], p["top_correct"])
        for r, p in zip(rows, predictions, strict=True)
        if len(r["known"]) == 2
    ]
    result = []
    for lo, hi in zip((0, 0.2, 0.4, 0.6, 0.8), (0.2, 0.4, 0.6, 0.8, 1.00001), strict=True):
        selected = [v for v in pairs if lo <= v[0] < hi]
        if selected:
            result.append(
                dict(
                    low=lo,
                    high=min(hi, 1),
                    n=len(selected),
                    confidence=float(np.mean([x[0] for x in selected])),
                    accuracy=float(np.mean([x[1] for x in selected])),
                )
            )
    return result


def summary(rows, predictions):
    base = predictions["incumbent"]
    complete = np.array([len(r["known"]) == 2 for r in rows])
    supported = np.array([r["supported"] for r in rows])
    groups = [r["opponent"] for r in rows]
    result = {}
    for name, p in predictions.items():
        nll = np.array([v["nll"] for v in p])
        coverage = np.array([float(v["coverage"]) for v in p])
        mass = np.array([v["world_coverage"] for v in p])
        switch_errors = []
        slots = Counter()
        for row, pred in zip(rows, p, strict=True):
            for i in row["known"]:
                kind = row["components"][i]["kind"]
                slots[(kind, "total")] += 1
                slots[(kind, "covered")] += pred["slot_hit"][i]
                if kind in ("move", "switch"):
                    switch_errors.append((pred["switch_prob"][i] - float(kind == "switch")) ** 2)
        result[name] = dict(
            nll=float(nll.mean()),
            nll_supported=float(nll[supported].mean()),
            nll_vs_incumbent=interval(nll - np.array([v["nll"] for v in base]), groups),
            full_tuple_coverage=float(coverage[complete].mean()),
            full_tuple_hits=int(coverage[complete].sum()),
            full_tuple_coverage_vs_incumbent=interval(
                (coverage - np.array([float(v["coverage"]) for v in base]))[complete],
                [g for g, k in zip(groups, complete, strict=True) if k],
            ),
            full_tuple_world_mass=float(mass[complete].mean()),
            full_tuple_brier=float(np.mean([v["brier"] for v in p if "brier" in v])),
            switch_brier=float(np.mean(switch_errors)),
            slots={
                kind: dict(n=slots[kind, "total"], hits=slots[kind, "covered"])
                for kind in ("move", "switch", "pass")
            },
            calibration=calibration(rows, p),
        )
    return dict(
        roots=len(rows),
        games=len({r["tag"] for r in rows}),
        opponents=len(set(groups)),
        full_tuples=int(complete.sum()),
        supported_roots=int(supported.sum()),
        full_supported=int((supported & complete).sum()),
        methods=result,
    )


def crossfit(rows):
    folds = fold_map([r["opponent"] for r in rows])
    models = {}
    modes = (
        "incumbent",
        "prior_top",
        "prior_diverse",
        "temperature_top",
        "joint_top",
        "joint_diverse",
    )
    predictions = {name: [None] * len(rows) for name in modes}
    base = np.eye(1, len(FEATURES))[0]
    for fold in range(FOLDS):
        train = [r for r in rows if folds[r["opponent"]] != fold]
        models[fold] = {name: fit(train, name) for name in ("temperature", "joint")}
        for i, r in enumerate(rows):
            if folds[r["opponent"]] != fold:
                continue
            for name in modes:
                coeff = models[fold].get(name.split("_")[0], base)
                predictions[name][i] = predict_row(r, coeff, name)
        print("Held-out fold", fold, flush=True)
    result = summary(rows, predictions)
    result["folds"] = folds
    result["models"] = {str(f): {k: v.tolist() for k, v in m.items()} for f, m in models.items()}
    return result, predictions


def adjusted_prior(world, slot_features, coefficients):
    """Public search adapter. Reweight fetched pairs, then restrict to existing columns."""
    fetched = world["fetched"]
    if not fetched or not all(c in fetched for c in world["columns"]):
        return list(world["priors"])
    public = {int(k): v["features"] for k, v in slot_features.items()}
    sig = [world["signatures"][c] for c in fetched]
    x = signature_features(sig, world["fetched_priors"], public)
    q = probabilities(x, coefficients)
    selected = np.array([q[fetched.index(c)] for c in world["columns"]])
    return (selected / selected.sum()).tolist()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--all-accounts", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    rows = load_captures()
    OUT.mkdir(parents=True, exist_ok=True)
    if not args.all_accounts:
        excluded = Counter(r["opponent"] for r in rows if "bot" in r["opponent"])
        rows = [r for r in rows if "bot" not in r["opponent"]]
    else:
        excluded = {}
    result, predictions = crossfit(rows)
    result["excluded_bot_named_accounts"] = dict(excluded)
    suffix = "all" if args.all_accounts else "nonbot"
    save_json(OUT / f"report_{suffix}.json", result)
    save_json(
        OUT / f"predictions_{suffix}.json",
        [
            dict(
                tag=r["tag"],
                turn=r["turn"],
                opponent=r["opponent"],
                known=r["known"],
                components=r["components"],
                methods={k: v[i] for k, v in predictions.items()},
            )
            for i, r in enumerate(rows)
        ],
    )
    model = {name: fit(rows, name).tolist() for name in ("temperature", "joint")}
    save_json(
        OUT / f"model_{suffix}.json",
        dict(
            model=model,
            features=list(FEATURES),
            sources={str(p): digest(p) for p in (CAPTURE, STATE, LEDGER, MOVES, Path(__file__))},
            training_opponents=sorted({r["opponent"] for r in rows}),
            ridge=RIDGE,
        ),
    )
    print(json.dumps(result["methods"], indent=2))


if __name__ == "__main__":
    main()
