#!/usr/bin/env python
"""Grade `data/usage/set_priors.json` item calibration against held-out Open Team Sheets."""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

from poke_env.teambuilder.teambuilder import Teambuilder

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from vgc.config import DATA_DIR  # noqa: E402
from vgc.damage import to_id  # noqa: E402
from vgc.data import load_items  # noqa: E402
from vgc.replay_parse import _resolve_species  # noqa: E402

DEFAULT_PRIORS = DATA_DIR.parent / "usage" / "set_priors.json"
DEFAULT_OTS_DIR = REPO_ROOT / "data" / "selfplay" / "md_ots_pool"


def evaluate_prior_calibration(
    priors_path: Path,
    ots_dir: Path,
    *,
    min_species_obs: int = 5,
    n_bins: int = 10,
) -> dict[str, object]:
    """Compute item Top-1/Top-3 accuracy, Brier, log-loss, ECE, and per-item bias."""
    priors = json.loads(priors_path.read_text()).get("species") or {}
    legal_items = load_items()

    species_true: dict[str, Counter[str]] = defaultdict(Counter)
    total_obs = 0
    top1_hits = 0
    top3_hits = 0
    brier_sum = 0.0
    logloss_sum = 0.0
    conf_outcomes: list[tuple[float, float]] = []

    for path in sorted(ots_dir.glob("*.packed.txt")):
        text = path.read_text().strip()
        if not text:
            continue
        for entry in Teambuilder.parse_packed_team(text):
            sp_raw = to_id(entry.species or entry.nickname)
            if not sp_raw:
                continue
            sp_id, _ = _resolve_species(sp_raw)
            true_item = to_id(entry.item)
            if not true_item or true_item not in legal_items:
                continue
            sp_entry = priors.get(sp_id) or {}
            raw_items = sp_entry.get("items") or {}
            tot_cnt = sum(max(0.0, float(v)) for v in raw_items.values())
            if tot_cnt <= 0.0:
                continue

            probs = {to_id(k): max(0.0, float(v)) / tot_cnt for k, v in raw_items.items() if to_id(k)}
            ranked = sorted(probs.items(), key=lambda r: (-r[1], r[0]))
            top1_hits += int(ranked[0][0] == true_item)
            top3_hits += int(true_item in {k for k, _ in ranked[:3]})
            p_true = probs.get(true_item, 0.0)
            brier_sum += (1.0 - p_true) ** 2 + sum(p ** 2 for k, p in probs.items() if k != true_item)
            logloss_sum += -math.log(max(p_true, 1e-6))
            for k, p in probs.items():
                conf_outcomes.append((p, 1.0 if k == true_item else 0.0))
            if true_item not in probs:
                conf_outcomes.append((0.0, 1.0))

            species_true[sp_id][true_item] += 1
            total_obs += 1

    ece = 0.0
    if conf_outcomes:
        n_pairs = len(conf_outcomes)
        for b in range(n_bins):
            lo = b / n_bins
            hi = (b + 1) / n_bins
            bucket = [
                (c, y)
                for c, y in conf_outcomes
                if (lo <= c <= hi if b == n_bins - 1 else lo <= c < hi)
            ]
            if not bucket:
                continue
            avg_c = sum(c for c, _ in bucket) / len(bucket)
            avg_y = sum(y for _, y in bucket) / len(bucket)
            ece += (len(bucket) / n_pairs) * abs(avg_c - avg_y)

    worst_biases: list[dict[str, object]] = []
    for sp_id, cnts in sorted(species_true.items()):
        n_sp = sum(cnts.values())
        if n_sp < min_species_obs:
            continue
        raw_items = (priors.get(sp_id) or {}).get("items") or {}
        tot_cnt = sum(max(0.0, float(v)) for v in raw_items.values()) or 1.0
        probs = {to_id(k): max(0.0, float(v)) / tot_cnt for k, v in raw_items.items()}
        for it in set(cnts) | set(probs):
            emp_p = cnts.get(it, 0) / float(n_sp)
            pred_p = probs.get(it, 0.0)
            bias = pred_p - emp_p
            worst_biases.append(
                {
                    "species": sp_id,
                    "n_ots": n_sp,
                    "item": it,
                    "pred_p": round(pred_p, 3),
                    "ots_p": round(emp_p, 3),
                    "abs_bias": round(abs(bias), 3),
                    "signed_bias": round(bias, 3),
                }
            )
    worst_biases.sort(key=lambda r: -float(r["abs_bias"]))
    max_abs_bias = float(worst_biases[0]["abs_bias"]) if worst_biases else 0.0

    return {
        "total_observations": total_obs,
        "species_evaluated": len(species_true),
        "top1_accuracy": round(top1_hits / max(1, total_obs), 4),
        "top3_accuracy": round(top3_hits / max(1, total_obs), 4),
        "brier_score": round(brier_sum / max(1, total_obs), 4),
        "log_loss": round(logloss_sum / max(1, total_obs), 4),
        "ece": round(ece, 4),
        "max_item_abs_bias": round(max_abs_bias, 4),
        "worst_biases": worst_biases[:8],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--priors", type=Path, default=DEFAULT_PRIORS)
    parser.add_argument("--ots-dir", type=Path, default=DEFAULT_OTS_DIR)
    parser.add_argument("--min-species-obs", type=int, default=10)
    parser.add_argument("--max-ece", type=float, default=0.10)
    parser.add_argument("--max-item-bias", type=float, default=0.25)
    args = parser.parse_args()

    report = evaluate_prior_calibration(
        args.priors, args.ots_dir, min_species_obs=args.min_species_obs
    )
    print(json.dumps(report, indent=2))
    if report["ece"] > args.max_ece:
        print(f"FAIL: ECE {report['ece']} > max_ece {args.max_ece}", file=sys.stderr)
        return 1
    if report["max_item_abs_bias"] > args.max_item_bias:
        print(
            f"FAIL: max_item_abs_bias {report['max_item_abs_bias']} > max_item_bias {args.max_item_bias}",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
