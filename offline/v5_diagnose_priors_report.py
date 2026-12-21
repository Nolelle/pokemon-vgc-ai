"""Fit a temperature on earlier games and score the entire untouched reply-coverage panel."""

from __future__ import annotations

from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np

from offline import audit_ladder_decisions as audit
from offline.v52_audit import interval
from offline.v5_diagnose_priors import OUT, TRAIN, priors, semantic
from selfplay.v5_teacher import digest, save_json
from vgc.rl.rust_search import _base_species_id, opponent_shortlist

EPS = 1e-12
TEMPERATURES = np.linspace(0.0, 2.0, 81)  # inverse temperatures, frozen before held-out scoring
RIDGE = 0.003
WIDTHS = (8, 24)
TOP_BINS = (0.0, 0.2, 0.4, 0.6, 0.8, 1.00001)
SWITCH_BINS = (0.0, 0.05, 0.1, 0.2, 0.4, 0.6, 0.8, 1.00001)


def label(component):
    kind = component["kind"]
    if kind == "switch":
        return (kind, _base_species_id(component["id"]))
    if kind == "move":
        return (kind, component["id"], bool(component["mega"]))
    if kind == "pass":
        return (kind,)
    return None


def known_labels(components):
    return {i: value for i, c in enumerate(components) if (value := label(c)) is not None}


def identities(raw):
    return [tuple(tuple(slot) for slot in pair) for pair in raw]


def matches(pair, known):
    return all(pair[i] == want for i, want in known.items())


def distribution(probabilities, alpha):
    p = np.array(probabilities, dtype=float)
    if not len(p) or not np.isfinite(p).all() or (p <= 0).any() or not np.isclose(p.sum(), 1):
        raise ValueError("Malformed selected-column prior")
    if alpha == 1.0:
        return p
    logp = alpha * np.log(p)
    q = np.exp(logp - logp.max())
    return q / q.sum()


def previous_roots():
    """Training set already reconstructed before the latest 200 rated games."""
    rows = []
    sources = {}
    for campaign in TRAIN:
        ledger = Path("runs") / campaign / "ladder.jsonl"
        games = list(map(json.loads, ledger.read_text().splitlines()))
        sources[str(ledger)] = digest(ledger)
        for i, game in enumerate(games):
            path = Path("runs/v5_coverage") / campaign / f"{i:03}.json"
            data = json.loads(path.read_text())
            sources[str(path)] = digest(path)
            if data["tag"] != game["battle_tag"]:
                raise ValueError("Earlier capture identity changed")
            if "bot" in game["opponent"].lower():
                continue
            for row in data["rows"]:
                if row["status"] != "ok" or not row["belief_hash_matches"]:
                    raise ValueError("Unverified earlier replay")
                if not known_labels(row["components"]):
                    continue
                worlds = []
                for world in row["worlds"]:
                    pairs = dict(world["fetched"])
                    if not pairs:
                        raise ValueError("Earlier used world lacks legal fetched replies")
                    sig = {
                        w: tuple(
                            semantic(s)
                            for s in audit.wire_signature(w, world["moves"], world["species"])
                        )
                        for w in pairs
                    }
                    selected = opponent_shortlist(list(pairs.items()), 8)
                    if selected != world["baseline"]:
                        raise ValueError("Earlier baseline columns changed")
                    worlds.append(
                        dict(
                            weight=world["weight"],
                            baseline_identities=[sig[w] for w in selected],
                            baseline_probabilities=priors(selected, pairs),
                            full_fetch_identities=[sig[w] for w in pairs],
                            full_fetch_probabilities=priors(list(pairs), pairs),
                        )
                    )
                rows.append(
                    dict(tag=data["tag"], known=known_labels(row["components"]), worlds=worlds)
                )
    return rows, sources


def fit_width(rows, width):
    """Minimize observed-identity NLL on previous supported roots only."""
    prefix = "baseline_" if width == 8 else "full_fetch_"
    logp, mask, label_mask, weights, root_ids = [], [], [], [], []
    root_count = 0
    used_games = set()
    for row in rows:
        worlds = row["worlds"]
        ww = np.array([w["weight"] for w in worlds], dtype=float)
        ww /= ww.sum()
        hit = [
            np.array([matches(p, row["known"]) for p in w[prefix + "identities"]]) for w in worlds
        ]
        if not any(h.any() for h in hit):
            continue
        for w, h, weight in zip(worlds, hit, ww, strict=True):
            p = np.array(w[prefix + "probabilities"])
            n = len(p)
            logp.append(np.pad(np.log(p), (0, width - n)))
            mask.append(np.arange(width) < n)
            label_mask.append(np.pad(h, (0, width - n)))
            weights.append(weight)
            root_ids.append(root_count)
        root_count += 1
        used_games.add(row["tag"])
    if not root_count:
        raise ValueError("No earlier training roots are supported")
    logp, mask, label_mask, weights, root_ids = map(
        np.asarray, (logp, mask, label_mask, weights, root_ids)
    )
    losses = []
    for alpha in TEMPERATURES:
        z = np.where(mask, logp * alpha, -np.inf)
        q = np.exp(z - z.max(axis=1, keepdims=True))
        q /= q.sum(axis=1, keepdims=True)
        mass = np.bincount(
            root_ids, weights=weights * (q * label_mask).sum(axis=1), minlength=root_count
        )
        nll = float(-np.log(np.maximum(mass, EPS)).mean())
        losses.append(nll + RIDGE * (alpha - 1.0) ** 2)
    best = int(np.argmin(losses))
    return dict(
        alpha=float(TEMPERATURES[best]),
        supported=root_count,
        games=len(used_games),
        score=losses[best],
        grid_losses=losses,
    )


def fit():
    rows, sources = previous_roots()
    result = dict(
        sources=sources,
        training_games=len({row["tag"] for row in rows}),
        training_roots=len(rows),
        model={str(width): fit_width(rows, width) for width in WIDTHS},
        temperatures=TEMPERATURES.tolist(),
        ridge=RIDGE,
        code_sha256=digest(Path(__file__)),
    )
    save_json(OUT / "fit.json", result)
    return result


def probability_map(worlds, alpha, prefix=""):
    """Aggregate target variants to identities and marginalize the hidden worlds."""
    weight = np.array([w["weight"] for w in worlds], dtype=float)
    if not len(weight) or not np.isfinite(weight).all() or (weight < 0).any() or weight.sum() <= 0:
        raise ValueError("Invalid world weights")
    weight /= weight.sum()
    joint = defaultdict(float)
    for w, ww in zip(worlds, weight, strict=True):
        for pair, q in zip(
            identities(w[prefix + "identities"]),
            distribution(w[prefix + "probabilities"], alpha),
            strict=True,
        ):
            joint[pair] += float(ww * q)
    if not np.isclose(sum(joint.values()), 1):
        raise ValueError("Joint identity distribution is not normalized")
    return joint


def support(worlds, known, prefix=""):
    weight = np.array([w["weight"] for w in worlds], dtype=float)
    weight /= weight.sum()
    result = {}
    for name, field in (
        ("legal", "legal_identities"),
        ("fetched", "fetched_identities"),
        ("selected", prefix + "identities"),
    ):
        compatible = [any(matches(p, known) for p in identities(w[field])) for w in worlds]
        result[name] = bool(any(compatible))
        result[name + "_world_mass"] = float(weight @ compatible)
    return result


def nll(probability):
    return float(-np.log(max(float(probability), EPS)))


def score_identity(probs, want):
    """Multiclass proper scores and confidence, including a missing actual identity."""
    observed = probs.get(want, 0.0)
    top = max(probs, key=probs.get)
    return dict(
        mass=observed,
        nll=nll(observed),
        brier=sum(p * p for p in probs.values()) + 1.0 - 2.0 * observed,
        confidence=probs[top],
        correct=top == want,
    )


def predict(row, alpha, prefix=""):
    known = known_labels(row["components"])
    joint = probability_map(row["worlds"], alpha, prefix)
    observed_mass = sum(p for pair, p in joint.items() if matches(pair, known))
    out = dict(
        tag=row["tag"],
        index=row["index"],
        turn=row["turn"],
        mass=observed_mass,
        nll=nll(observed_mass),
        support=support(row["worlds"], known, prefix),
        slots=[],
    )
    if len(known) == 2:
        out["joint"] = score_identity(joint, tuple(known[i] for i in range(2)))
    for i, want in known.items():
        marginal = defaultdict(float)
        for pair, p in joint.items():
            marginal[pair[i]] += p
        slot = dict(
            kind=want[0],
            slot=i,
            **score_identity(marginal, want),
            support=support(row["worlds"], {i: want}, prefix),
        )
        if want[0] in ("move", "switch"):
            p_switch = sum(p for category, p in marginal.items() if category[0] == "switch")
            is_switch = want[0] == "switch"
            slot.update(
                switch_prob=p_switch,
                switch_label=is_switch,
                switch_nll=nll(p_switch if is_switch else 1 - p_switch),
                switch_brier=(p_switch - is_switch) ** 2,
            )
        out["slots"].append(slot)
    return out


def estimate(pairs):
    """Root/slot-weighted mean and game-clustered approximate interval."""
    if not pairs:
        return None
    tags, values = zip(*pairs, strict=True)
    result = interval(values, tags)
    return dict(n=result["n"], games=result["games"], mean=result["gain"], ci95=result["ci95"])


def confidence_bins(pairs, edges):
    result = []
    for lo, hi in zip(edges[:-1], edges[1:], strict=True):
        rows = [(tag, p, y) for tag, p, y in pairs if lo <= p < hi]
        if rows:
            result.append(
                dict(
                    low=lo,
                    high=min(hi, 1.0),
                    n=len(rows),
                    confidence=float(np.mean([p for _, p, _ in rows])),
                    rate=estimate([(tag, float(y)) for tag, _, y in rows]),
                )
            )
    return result


def coverage(rows):
    totals = Counter()
    world_mass = defaultdict(list)
    for tag, s in rows:
        totals["n"] += 1
        for stage in ("legal", "fetched", "selected"):
            totals[stage] += s[stage]
            world_mass[stage].append((tag, s[stage + "_world_mass"]))
        if s["selected"]:
            totals["covered"] += 1
        elif not s["legal"]:
            totals["no_legal_world"] += 1
        elif not s["fetched"]:
            totals["legal_but_not_fetched"] += 1
        else:
            totals["fetched_but_not_selected"] += 1
    return dict(
        counts=dict(totals), mean_world_mass={k: estimate(v) for k, v in world_mass.items()}
    )


def summarize(predictions):
    roots = [(p["tag"], p) for p in predictions]
    joint = [(p["tag"], p["joint"]) for p in predictions if "joint" in p]
    slots = [(p["tag"], slot) for p in predictions for slot in p["slots"]]
    switches = [(tag, s) for tag, s in slots if "switch_prob" in s]
    result = dict(
        nll=estimate([(tag, p["nll"]) for tag, p in roots]),
        nll_supported=estimate([(tag, p["nll"]) for tag, p in roots if p["support"]["selected"]]),
        support_coverage=coverage([(tag, p["support"]) for tag, p in roots]),
        joint_nll=estimate([(tag, p["nll"]) for tag, p in joint]),
        joint_brier=estimate([(tag, p["brier"]) for tag, p in joint]),
        joint_coverage=coverage([(p["tag"], p["support"]) for p in predictions if "joint" in p]),
        joint_bins=confidence_bins(
            [(tag, p["confidence"], p["correct"]) for tag, p in joint], TOP_BINS
        ),
        joint_bins_supported=confidence_bins(
            [
                (p["tag"], p["joint"]["confidence"], p["joint"]["correct"])
                for p in predictions
                if "joint" in p and p["support"]["selected"]
            ],
            TOP_BINS,
        ),
        slot_nll=estimate([(tag, s["nll"]) for tag, s in slots]),
        slot_brier=estimate([(tag, s["brier"]) for tag, s in slots]),
        slot_bins=confidence_bins(
            [(tag, s["confidence"], s["correct"]) for tag, s in slots], TOP_BINS
        ),
        slot_bins_supported=confidence_bins(
            [(tag, s["confidence"], s["correct"]) for tag, s in slots if s["support"]["selected"]],
            TOP_BINS,
        ),
        switch_nll=estimate([(tag, s["switch_nll"]) for tag, s in switches]),
        switch_brier=estimate([(tag, s["switch_brier"]) for tag, s in switches]),
        switch_bins=confidence_bins(
            [(tag, s["switch_prob"], s["switch_label"]) for tag, s in switches], SWITCH_BINS
        ),
        switch_count=sum(s["switch_label"] for _, s in switches),
        switch_mean_probability=estimate([(tag, s["switch_prob"]) for tag, s in switches]),
        slots={
            kind: coverage([(tag, s["support"]) for tag, s in slots if s["kind"] == kind])
            for kind in ("move", "switch", "pass")
        },
    )
    return result


def paired(raw, changed):
    delta = defaultdict(list)
    for a, b in zip(raw, changed, strict=True):
        tag = a["tag"]
        if (tag, a["index"]) != (b["tag"], b["index"]):
            raise ValueError("Paired prediction identity changed")
        delta["nll"].append((tag, b["nll"] - a["nll"]))
        if a["support"]["selected"] and b["support"]["selected"]:
            delta["nll_both_supported"].append((tag, b["nll"] - a["nll"]))
        if "joint" in a:
            delta["joint_brier"].append((tag, b["joint"]["brier"] - a["joint"]["brier"]))
        for sa, sb in zip(a["slots"], b["slots"], strict=True):
            delta["slot_brier"].append((tag, sb["brier"] - sa["brier"]))
            if "switch_brier" in sa:
                delta["switch_brier"].append((tag, sb["switch_brier"] - sa["switch_brier"]))
    return {k: estimate(v) for k, v in delta.items()}


def evaluate(rows, fit_result, *, prefix="", fixed_width=None):
    predictions = {name: [] for name in ("raw", "uniform", "calibrated")}
    for row in rows:
        width = fixed_width or int(row["arm"].removeprefix("reply"))
        alpha = fit_result["model"][str(width)]["alpha"]
        for name, coefficient in (("raw", 1.0), ("uniform", 0.0), ("calibrated", alpha)):
            predictions[name].append(predict(row, coefficient, prefix))
    return dict(
        methods={k: summarize(v) for k, v in predictions.items()},
        paired={k: paired(predictions["raw"], v) for k, v in predictions.items() if k != "raw"},
        calibrated_vs_uniform=paired(predictions["uniform"], predictions["calibrated"]),
    ), predictions


def added_support(p8, p24):
    """How much probability does the wider list assign to the identities it newly covers?"""
    result = {}
    for kind in ("joint", "move", "switch"):
        rows = defaultdict(list)
        for base, raw, calibrated in zip(p8["raw"], p24["raw"], p24["calibrated"], strict=True):
            if kind == "joint":
                if (
                    "joint" in base
                    and not base["support"]["selected"]
                    and raw["support"]["selected"]
                ):
                    rows["raw"].append((raw["tag"], raw["mass"]))
                    rows["calibrated"].append((raw["tag"], calibrated["mass"]))
            else:
                for a, b, c in zip(base["slots"], raw["slots"], calibrated["slots"], strict=True):
                    if (
                        a["kind"] == kind
                        and not a["support"]["selected"]
                        and b["support"]["selected"]
                    ):
                        rows["raw"].append((raw["tag"], b["mass"]))
                        rows["calibrated"].append((raw["tag"], c["mass"]))
        result[kind] = {
            name: dict(
                probability=estimate(values),
                median=float(np.median([v for _, v in values])),
                below_one_percent=sum(v < 0.01 for _, v in values),
            )
            for name, values in rows.items()
            if values
        }
    return result


def test_rows():
    plan = json.loads((OUT / "plan.json").read_text())
    rows, exclusions = [], Counter()
    all_tags = set()
    for i, expected in enumerate(plan["games"]):
        g = json.loads((OUT / "test" / f"{i:03}.json").read_text())
        if g["tag"] != expected["tag"] or g["arm"] != expected["arm"] or g["tag"] in all_tags:
            raise ValueError("Held-out reconstruction schedule drift")
        all_tags.add(g["tag"])
        for r in g["rows"]:
            exclusions["total"] += 1
            if r["status"] != "ok":
                exclusions[r["reason"]] += 1
                continue
            exclusions["aligned"] += 1
            if not known_labels(r["components"]):
                exclusions["no_observable_identity"] += 1
                continue
            rows.append(dict(r, arm=g["arm"], opponent=g["opponent"]))
    return rows, exclusions


def main():
    # Fit on prior captures before reading a single latest test row.
    fit_result = fit()
    rows, counts = test_rows()
    result = dict(capture_counts=dict(counts), total_games=200)
    for subset, group in (
        ("all_accounts", rows),
        ("non_bot_named", [r for r in rows if "bot" not in r["opponent"]]),
    ):
        report = {}
        for arm in ("reply8", "reply24", "combined"):
            selected = [r for r in group if arm == "combined" or r["arm"] == arm]
            report[arm], raw = evaluate(selected, fit_result)
        shadow8, p8 = evaluate(group, fit_result, prefix="baseline_", fixed_width=8)
        shadow24, p24 = evaluate(group, fit_result, prefix="full_fetch_", fixed_width=24)
        report["paired_width"] = dict(
            reply8=shadow8,
            reply24=shadow24,
            raw_prior_change=paired(p8["raw"], p24["raw"]),
            calibrated_change=paired(p8["calibrated"], p24["calibrated"]),
            added_support=added_support(p8, p24),
        )
        result[subset] = dict(
            roots=len(group), games=len({r["tag"] for r in group}), results=report
        )
    save_json(OUT / "summary.json", result)
    print(json.dumps({"fit": fit_result["model"], "capture": counts}, default=dict))


if __name__ == "__main__":
    main()
