"""Replay the same action draw on raw and calibrated forecasts at fixed width."""

import json
from collections import Counter, defaultdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from ladder.v5_calibration_blocks import ROOT, CONTROL, validate
from offline.v5_ablation_rated import inspect_record
from vgc.rl.rust_search import select_search_action_index


def analyze(records):
    counts = defaultdict(Counter)
    risks = defaultdict(list)
    for game in records:
        arm = game["rust_search_settings"]["ablation"]
        _, verification = inspect_record(game)
        c = counts[arm]
        c.update(verification)
        changed = False
        c["games"] += 1
        for t in json.loads(Path(game["trace_path"]).read_text()):
            note = t["notes"].get("rust_decision") or {}
            if note.get("mode") != "rust-search":
                continue
            validate(note, arm)
            if t["notes"]["clock"]["decision_kind"] == "forced_switch":
                continue
            audit = note["reply_audit"]
            if audit.get("effective_worst_case_weight") is not None:
                risks[arm].append(audit["effective_worst_case_weight"])
            if arm == CONTROL:
                continue
            p = audit.get("original_probabilities")
            if p is None:
                c["skipped"] += 1
                continue
            if (
                audit["original_actions"] != note["actions"]
                or len(p) != len(note["actions"])
                or not np.isclose(sum(p), 1)
                or min(p) < 0
            ):
                raise ValueError("Shadow solver mismatch")
            rng = np.random.default_rng()
            rng.bit_generator.state = note["selection_state"]
            raw = select_search_action_index(SimpleNamespace(probabilities=p), rng)
            different = raw != note["selected_index"]
            c["paired"] += 1
            c["changed"] += different
            changed |= different
        c["games_changed"] += int(changed)
    return {
        a: dict(c, mean_risk=float(np.mean(risks[a])) if risks[a] else None)
        for a, c in counts.items()
    }


if __name__ == "__main__":
    result = analyze(
        [json.loads(line) for line in (ROOT / "ladder.jsonl").read_text().splitlines()]
    )
    (ROOT / "choices.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))
