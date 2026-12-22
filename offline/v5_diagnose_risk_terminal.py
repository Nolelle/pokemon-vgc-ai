"""Forecast distinct solver choices to battle end without reusing V5's leaf values."""

import argparse
import json
import numpy as np
import torch
from offline import v5_diagnose_regret_terminal as t
from offline.v5_diagnose_risk_report import estimate, base, OUT, LOG, SEED

PAIRS = {
    "width": ("8/0.5", "24/0.5"),
    "expected8": ("8/0.5", "8/0"),
    "expected24": ("24/0.5", "24/0"),
}
FOLDER = OUT / "terminal"


def simulate(g, rows, model, i):
    state = t.audit.read_json(t.Path(g["state_replay_path"]))
    traces = t.audit.read_json(t.Path(g["trace_path"]))
    requests = {
        r["decision_sequence"]: r
        for r in rows
        if r["live_match"]
        and r["columns_match"]
        and all(c["kind"] != "unknown" for c in r["components"])
    }

    def analyze(battle, memory, history, raw, index, decision):
        r = requests[index]
        team = state["own_packed_team"]
        mirror = t.V5RustExactMirror(
            team,
            t.PolicyConfig(exact_search_total_hypotheses=10),
            history_provider=lambda tag: history,
        )
        try:
            h = next(iter(mirror.hypotheses(battle, memory=memory, worlds=10)))
            root = mirror.build(battle, h, memory=memory)
            moves, species = t.search._extract_rust_request_meta(
                root.battle.request(root.our_side_idx)
            )
            mapping = {}
            for wire in set(r["decisions"][k] for pair in PAIRS.values() for k in pair):
                order = t.search.match_pikapro_choice_to_order(
                    wire, battle, raw["legal"], slot_moves=moves, team_species=species
                )
                mapping[wire] = None if order is None else t.choice_wire_message(order)
        finally:
            mirror.close()
        results = {}
        for key, (a, b) in PAIRS.items():
            a, b = r["decisions"][a], r["decisions"][b]
            if mapping[a] is None or mapping[b] is None:
                results[key] = dict(reason="unmapped")
                continue
            if mapping[a] == mapping[b]:
                results[key] = dict(reason="same", gain=0.0)
                continue
            pair = dict(
                raw_mapped=mapping[a],
                played_mapped=mapping[b],
                raw_wire=a,
                played_wire=b,
                components=r["components"],
            )
            mirror, worlds, counts = t.compatible_roots(battle, team, memory, history, raw, pair)
            try:
                if worlds:
                    evidence = t.terminal(model, worlds, SEED + 10000 * i + index)
                    x = np.asarray(evidence["points"])
                    results[key] = dict(
                        reason="played", gain=float((x[:, 1] - x[:, 0]).mean()), **evidence
                    )
                else:
                    results[key] = dict(reason="no_compatible_world", counts=counts)
            finally:
                mirror.close()
        return dict(comparisons=results)

    out = t.census.replay(state, traces, model, requests, analyze)
    if any(r["status"] != "ok" for r in out) or len(out) != len(requests):
        raise ValueError([r.get("reason") for r in out if r["status"] != "ok"])
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(1)
    base.readiness()
    FOLDER.mkdir(exist_ok=True)
    model = base.load_parent(base.CHECKPOINT)
    results = {k: [] for k in PAIRS}
    for i, line in enumerate(LOG.read_text().splitlines()):
        path = OUT / f"game{i:03}.json"
        dest = FOLDER / path.name
        if not path.exists() and not args.verify:
            continue
        g = json.loads(line)
        data = json.loads(path.read_text())
        if data["tag"] != g["battle_tag"]:
            raise ValueError("Tag mismatch")
        sources = [base.digest(p) for p in (path, __file__, t.__file__, base.CHECKPOINT)]
        if not args.verify and not dest.exists():
            rows = simulate(g, data["rows"], model, i)
            base.save_json(dest, dict(sources=sources, rows=rows))
            print(i, flush=True)
        saved = json.loads(dest.read_text())
        if saved["sources"] != sources:
            raise ValueError("Input drift")
        for row in saved["rows"]:
            for key, obs in row["comparisons"].items():
                if obs["reason"] == "played":
                    points = np.asarray(obs["points"])
                    assert points.shape == (16, 2) and np.isin(points, [0, 0.5, 1]).all()
                    assert obs["gain"] == (points[:, 1] - points[:, 0]).mean()
                results[key].append((i, obs))
    if args.verify:
        summary = {}
        for key, records in results.items():
            summary[key] = dict(
                counts=dict(t.Counter(r["reason"] for _, r in records)),
                changed=estimate([(i, r["gain"]) for i, r in records if r["reason"] == "played"]),
                overall=estimate([(i, r["gain"]) for i, r in records if "gain" in r]),
            )
        base.save_json(FOLDER / "summary.json", summary)
        print(summary)


if __name__ == "__main__":
    main()
