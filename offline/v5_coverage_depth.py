"""Audit saved depth-arm choices with the same original selection RNG state."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from offline import audit_ladder_decisions as audit
from vgc.rl.rust_search import select_search_action_index

LOG = Path("runs/ladder-v5-ablation/ladder.jsonl")
OUT = Path("runs/v5_coverage_depth")


def choose(actions, probabilities, state):
    rng = np.random.default_rng()
    rng.bit_generator.state = state
    index = select_search_action_index(SimpleNamespace(probabilities=probabilities), rng)
    return actions[index], index


def phase(turn, kind):
    if kind != "move":
        return kind
    if turn == 1:
        return "turn1"
    if turn <= 5:
        return "turn2-5"
    return "turn6+"


def games():
    result = [g for g in map(json.loads, LOG.read_text().splitlines())
              if g["rust_search_settings"]["ablation"] == "depth"]
    if len(result) != 90 or len({g["battle_tag"] for g in result}) != 90:
        raise ValueError("expected 90 distinct depth-arm games")
    return result


def census():
    rows = []
    for game in games():
        state = audit.read_json(Path(game["state_replay_path"]))
        traces = audit.read_json(Path(game["trace_path"]))
        records, markers, label_audit, parse_error = audit.protocol_evidence(state)
        if len(state["decisions"]) != len(traces):
            raise ValueError("state/trace length mismatch")
        latest = {d["turn"]: i for i, d in enumerate(state["decisions"]) if d["phase"] == "move"}
        for i, (d, t) in enumerate(zip(state["decisions"], traces, strict=True)):
            if d["phase"] == "team_preview":
                continue
            if audit.live_trace(traces, d)["status"] != "matched":
                raise ValueError("state/trace mismatch")
            rust = t["notes"]["rust_decision"]
            blend = rust["selective_blend"]
            if rust["ablation"] != "depth" or rust["own_prior_cutoff"] != .01:
                raise ValueError("unexpected depth treatment")
            wire, index = choose(rust["actions"], rust["probabilities"], rust["selection_state"])
            if rust["selected_index"] != index:
                raise ValueError("recorded draw inconsistent")
            valid = wire == rust["chosen_wire"]
            changed = None
            shallow = None
            if blend["applied"] and valid:
                shallow, _ = choose(blend["shallow_actions"], blend["shallow_probabilities"],
                                    rust["selection_state"])
                changed = shallow != wire
            public = records.get(markers.get(d["observation_cutoff"]))
            labelled = d["phase"] == "move" and latest[d["turn"]] == i and public is not None
            components = audit.observed_components(public, label_audit) if labelled else None
            rows.append({
                "battle_tag": game["battle_tag"], "decision_sequence": i, "won": game["won"],
                "turn": d["turn"], "phase": phase(d["turn"], d["phase"]),
                "original_phase": d["phase"], "changed": changed, "applied": blend["applied"],
                "reason": blend["reason"], "shallow_wire": shallow, "depth_wire": wire,
                "selected_wire_matched": valid, "shallow_top_changed": blend.get("shallow_top_action") != wire if blend["applied"] else None,
                "seed": rust["search_seed"], "selection_state": rust["selection_state"],
                "components": components, "normal_eligible": labelled and valid and blend["applied"],
                "parse_error": parse_error, "budget_trimmed": rust["budget_trimmed"],
            })
    if len(rows) != 821:
        raise ValueError("incomplete depth move evidence")
    return rows


def summarize(rows):
    def stats(rs):
        applied = [r for r in rs if r["applied"]]
        return {"n": len(rs), "applied": len(applied),
                "same_draw_changed": sum(r["changed"] is True for r in rs),
                "same_draw_known": sum(r["changed"] is not None for r in rs),
                "argmax_disagreement": sum(r["shallow_top_changed"] is True for r in rs),
                "games_with_change": len({r["battle_tag"] for r in rs if r["changed"] is True}),
                "fully_observed_joint": sum(r["components"] is not None and all(p["kind"] != "unknown" for p in r["components"]) for r in rs)}
    return {"overall": stats(rows), "phases": {key: stats([r for r in rows if r["phase"] == key])
                      for key in sorted({r["phase"] for r in rows})},
            "win_loss": {str(won): stats([r for r in rows if r["won"] == won]) for won in (True, False)},
            "blend_reasons": dict(Counter(r["reason"] for r in rows))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    rows = census()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "census.json").write_text(json.dumps(rows, indent=2) + "\n")
    report = summarize(rows)
    (OUT / "census_summary.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
