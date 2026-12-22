"""Counterfactual move preferences at the first regular decision of each rated game."""

import argparse
import json
from unittest.mock import patch
from pathlib import Path
import numpy as np
from offline import v5_reply_study as replay
from offline.v5_ablation import ROOT, base, check, settings

OUT = ROOT / "openings"
LOG = Path("runs/ladder-v5-search-ab/ladder.jsonl")


def compare(record, model, index):
    bundle = json.loads(Path(record["state_replay_path"]).read_text())
    trace = json.loads(Path(record["trace_path"]).read_text())
    captured = {}
    first = next(
        (i for i, d in enumerate(bundle["decisions"]) if d["phase"] == "move" and d["turn"] == 1),
        None,
    )
    if first is None:
        return dict(status="no_opening")
    seed = 107270000 + index

    def capture(battle, team, policy, memory, history, **kwargs):
        if battle.turn == 1 and not captured:
            for shallow, deep in (("original", "depth"), ("width", "combined")):
                mirror = replay.CaptureMirror(team, history)
                result, audit = base.search_public_rust(
                    battle,
                    team,
                    policy,
                    memory=memory,
                    mirror=mirror,
                    seed=seed,
                    **vars(base.BUDGET),
                    **settings(deep),
                )
                check(audit, deep)
                blend = audit["selective_blend"]
                if not blend["applied"]:
                    raise ValueError("Incomplete opening search")
                for mode, actions, probs in (
                    (shallow, blend["shallow_actions"], blend["shallow_probabilities"]),
                    (deep, result.actions, result.probabilities),
                ):
                    sigs = [
                        replay.audit.wire_signature(
                            a, audit["root_slot_moves"], audit["root_team_species"]
                        )
                        for a in actions
                    ]
                    if not np.isclose(sum(probs), 1) or len(actions) != len(probs):
                        raise ValueError("Malformed distribution")
                    captured[mode] = dict(
                        actions=sigs, top=sigs[int(np.argmax(probs))], probabilities=list(probs)
                    )
        # Replay validates state/legality before the callback. No execution labels are needed.
        return [], None, 0

    with patch.object(replay, "capture_candidates", capture):
        rows = replay.replay_game(bundle, trace, model)
    if any(r["status"] == "error" for r in rows) or len(captured) != 4:
        raise ValueError([r for r in rows if r["turn"] == 1])
    return dict(status="ok", seed=seed, arms=captured)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--shard", type=int, choices=(0, 1))
    args = p.parse_args()
    base.torch.set_num_threads(1)
    base.readiness()
    records = [json.loads(line) for line in LOG.read_text().splitlines()]
    assert len(records) == 200 and base.digest(base.CHECKPOINT) == base.LADDER_SHA256
    OUT.mkdir(exist_ok=True)
    if args.shard is not None:
        model = base.load_parent(base.CHECKPOINT)
        for i in range(args.shard, len(records), 2):
            path = OUT / f"game{i:03}.json"
            record = records[i]
            if not path.exists():
                result = compare(record, model, i)
                base.save_json(
                    path, dict(tag=record["battle_tag"], source=base.digest(__file__), **result)
                )
            print(i, flush=True)
    else:
        data = []
        for i, record in enumerate(records):
            row = json.loads((OUT / f"game{i:03}.json").read_text())
            if row["tag"] != record["battle_tag"] or row["source"] != base.digest(__file__):
                raise ValueError("Opening identity changed")
            if row["status"] == "ok":
                data.append(row["arms"])
        summary = dict(games=len(data))
        for a, b in (
            ("original", "width"),
            ("original", "depth"),
            ("original", "combined"),
            ("width", "combined"),
            ("depth", "combined"),
        ):
            summary[a + "_to_" + b] = sum(d[a]["top"] != d[b]["top"] for d in data)
        summary["width_outside_original"] = sum(
            d["width"]["top"] not in d["original"]["actions"] for d in data
        )
        summary["combined_outside_original"] = sum(
            d["combined"]["top"] not in d["original"]["actions"] for d in data
        )
        base.save_json(OUT / "summary.json", summary)
        print(summary)


if __name__ == "__main__":
    main()
