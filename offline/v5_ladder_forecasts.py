"""Frozen V5 opponent-head audit from saved player-visible request prefixes.

Predict the training classes (move, switch, pass), then join conservative replay
execution labels. No opponent private information, simulator search or new play.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pikapro.rl
import torch

from offline.v5_ladder_analysis import inspect_game, locate
from vgc.bc.replay_supervision import audit_raw_log, build_supervision
from vgc.replay_parse import parse_replay
from vgc.rl.context_order import CONTEXT_OBS_SIZE, ContextOrder
from vgc.rl.rust_policy import RICH_OBS_SIZE
from vgc.rl.v5_live import V5LivePolicy, load_live_rust_policy

CLASSES = ("move", "switch", "pass")


@torch.inference_mode()
def predict_prefixes(model, bundle):
    """Mirror LadderPlayer's exact raw protocol feed and context observation."""
    session = pikapro.rl.ChannelSession(
        "championsvgc",
        observation="rich",
        masks="factored",
        team=bundle["own_packed_team"],
        username=bundle["player_username"],
    )
    history = ContextOrder()
    offset = 0
    side_idx = {"p1": 0, "p2": 1}[bundle["player_side"]]
    results = []
    for decision in bundle["decisions"]:
        cutoff = decision["observation_cutoff"]
        if not offset <= cutoff <= len(bundle["messages"]):
            raise ValueError("Invalid observation cutoff")
        for message in bundle["messages"][offset:cutoff]:
            if len(message) > 1:
                line = "|" + "|".join(message[1:])
                session.feed_many([line])
                history.observe([line])
        offset = cutoff
        if decision["phase"] != "move":
            continue
        if not session.needs_action:
            raise ValueError("No active learner request at saved move cutoff")
        obs = np.ascontiguousarray(history.encode(session.obs, side_idx), dtype=np.float32)
        if obs.shape != (CONTEXT_OBS_SIZE,):
            raise ValueError("Incorrect observation width")
        x = torch.from_numpy(obs).unsqueeze(0).to(model.device)
        probabilities = model.model.opponent_logits(model.model.encode_board(x)).softmax(-1)[0]
        if probabilities.shape != (2, len(CLASSES)) or not torch.isfinite(probabilities).all():
            raise ValueError("Invalid opponent prediction")
        results.append(
            {
                "turn": decision["turn"],
                "decision_sequence": decision["decision_sequence"],
                "observation_cutoff": cutoff,
                "observation_sha256": hashlib.sha256(obs.tobytes()).hexdigest(),
                "history_nonzero": bool(np.any(obs[RICH_OBS_SIZE:] != 0)),
                "probabilities": probabilities.cpu().tolist(),
            }
        )
    return results


def observed_labels(record, audit):
    """Mask ambiguous submitted orders; restrict pass labels to empty slots."""
    targets = build_supervision(record, {}, audit)["targets"]
    labels = []
    for slot, member in enumerate(record["state"]["our"]["active"]):
        status = record["action_status"][f"slot{slot}"]
        if member is None and status == "no_action_required":
            label, reason = 2, "empty_slot"
        elif member is not None and targets["move"][slot] is not None:
            label, reason = 0, "observed_execution"
        elif member is not None and targets["switch_destination"][slot] is not None:
            label, reason = 1, "observed_early_switch"
        else:
            label, reason = None, status
        labels.append((label, reason))
    return labels


def game_forecasts(model, game, log_path):
    verified = inspect_game(game, log_path)
    bundle = json.loads(locate(log_path, game["state_replay_path"]).read_text())
    # Keep the forecast and hindsight labeling steps separate. Nothing beyond
    # each cutoff enters ChannelSession or ContextOrder during inference.
    forecasts = predict_prefixes(model, bundle)
    protocol = "\n".join("|".join(message) for message in bundle["messages"])
    audit = audit_raw_log(protocol)
    parsed = parse_replay(bundle["battle_tag"], None, protocol)
    if parsed.fail_reason:
        raise ValueError(parsed.fail_reason)
    records = {
        r["turn"]: r
        for r in parsed.records
        if r["decision_kind"] == "turn" and r["player"] != bundle["player_side"]
    }
    results = []
    for prediction, recorded in zip(forecasts, verified["turns"], strict=True):
        if prediction["turn"] != recorded["turn"]:
            raise ValueError("Turn alignment mismatch")
        if recorded["clock"] and recorded["clock"]["fallback_reason"] != "none":
            # No live network prediction is implied when the clock guard took over.
            continue
        if prediction["history_nonzero"] != recorded["rust"]["history_nonzero"]:
            raise ValueError("Public history presence disagrees with live trace")
        public = records[prediction["turn"]]
        for slot, (label, reason) in enumerate(observed_labels(public, audit)):
            row = {key: value for key, value in prediction.items() if key != "probabilities"}
            results.append(
                {
                    **row,
                    "battle_tag": game["battle_tag"],
                    "arm": verified["arm"],
                    "won": game["won"],
                    "slot": slot,
                    "species": recorded["opponent_active"][slot],
                    "probabilities": prediction["probabilities"][slot],
                    "label": label,
                    "label_reason": reason,
                }
            )
    return results


def score(rows):
    examples = [r for r in rows if r["label"] is not None]
    if not examples:
        return {"n": 0, "masked": len(rows)}
    confusion = np.zeros((3, 3), dtype=int)
    baseline_confusion = np.zeros_like(confusion)
    probs = []
    baseline_probs = []
    labels = []
    # The deterministic baseline is move for present slots and pass otherwise.
    # A separate Laplace-smoothed baseline estimates probabilities conditional
    # on slot presence from other battles only, excluding the evaluated battle.
    counts = Counter((r["species"] is not None, r["label"]) for r in examples)
    battle_counts = Counter(
        (r["battle_tag"], r["species"] is not None, r["label"]) for r in examples
    )
    for row in examples:
        y = row["label"]
        p = row["probabilities"]
        active = row["species"] is not None
        confusion[y, int(np.argmax(p))] += 1
        baseline_confusion[y, 0 if active else 2] += 1
        baseline = np.array(
            [1 + counts[active, c] - battle_counts[row["battle_tag"], active, c] for c in range(3)],
            dtype=float,
        )
        baseline /= baseline.sum()
        probs.append(p)
        baseline_probs.append(baseline)
        labels.append(y)
    p, b, y = np.asarray(probs), np.asarray(baseline_probs), np.asarray(labels)
    target = np.eye(3)[y]

    def losses(probabilities):
        return {
            "nll": float(-np.log(np.maximum(probabilities[np.arange(len(y)), y], 1e-12)).mean()),
            "multiclass_brier": float(np.square(probabilities - target).sum(axis=1).mean()),
        }

    return {
        "n": len(examples),
        "masked": len(rows) - len(examples),
        "label_counts": confusion.sum(axis=1).tolist(),
        "model_confusion": confusion.tolist(),
        "model_accuracy": float(confusion.trace() / len(examples)),
        "model_recall": [
            float(confusion[i, i] / n) if n else None for i, n in enumerate(confusion.sum(axis=1))
        ],
        "model_losses": losses(p),
        "move_or_pass_baseline_confusion": baseline_confusion.tolist(),
        "move_or_pass_baseline_accuracy": float(baseline_confusion.trace() / len(examples)),
        "other_battles_frequency_baseline_losses": losses(b),
    }


def run(log_path):
    rows = []
    policies = {}
    for line in log_path.read_text().splitlines():
        if not line.strip():
            continue
        game = json.loads(line)
        if game.get("policy_arch") != "v5":
            continue
        identity = game["checkpoint_sha256"]
        if identity not in policies:
            path = Path(game["checkpoint_path"])
            with path.open("rb") as handle:
                if hashlib.file_digest(handle, "sha256").hexdigest() != identity:
                    raise ValueError(f"Checkpoint mismatch: {path}")
            model = load_live_rust_policy(path, device="cpu")
            if not isinstance(model, V5LivePolicy) or not model.expects_context_obs:
                raise ValueError(f"Expected V5 history policy: {path}")
            policies[identity] = model
        rows.extend(game_forecasts(policies[identity], game, log_path))
    if not rows:
        raise ValueError("No V5 move forecasts")
    return {
        "schema": "vgc-v5-ladder-opponent-forecast-v1",
        "classes": CLASSES,
        "source_log": str(log_path),
        "checkpoints": list(policies),
        "summary": {
            "all_slots": score(rows),
            "active_slots": score([r for r in rows if r["species"] is not None]),
            "by_arm": {
                arm: score([r for r in rows if r["arm"] == arm])
                for arm in sorted({r["arm"] for r in rows})
            },
        },
        "rows": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ladder-log", type=Path, default=Path("runs/ladder-v5c-ab/ladder.jsonl"))
    parser.add_argument("--out", type=Path, default=Path("runs/v5_ladder_analysis/forecasts.json"))
    args = parser.parse_args()
    torch.set_num_threads(1)
    result = run(args.ladder_log)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(result["summary"], indent=2))


if __name__ == "__main__":
    main()
