"""Do the two evidence faults explain why simulated positions look too good?

Re-scores the step 3 positions twice: with the live bot's opponent guesses, and with guesses
reweighted by correctly recorded damage. The live code is not changed.
"""

from __future__ import annotations

from collections import Counter
import copy
import json
from pathlib import Path
import traceback
from unittest.mock import patch

import numpy as np

from offline import audit_ladder_decisions as audit
from offline import diag_branches as branch
from offline import diag_oracle as oracle
from offline import diag_rosters as dr
from offline import diag_skills as sk
from offline import diag_spreads as spreads
from selfplay.v5_teacher import save_json
from vgc import opponent_belief
from vgc.rl import rust_search as search


def fixed_weight(
    species, hypothesis, memory, *, status, item, ability, use_defensive_evidence=True
):
    weight = 1.0
    evidence = spreads.Evidence(
        memory.speed_observations, memory.damage_observations, memory.defensive_damage_observations
    )
    for kind, obs in evidence.singles(species):
        if spreads.explains(species, hypothesis, item, ability, kind, obs) is False:
            weight *= spreads.MISS
    return weight


def matching(worlds, battle, legal, components, wanted):
    """Guessed boards on which every wanted move and the real reply are legal."""
    out = []
    for root, weight in worlds:
        if any(root.battle.request_kind(s) != "move" for s in (0, 1)):
            continue
        names = oracle.labelled(root, battle, legal)
        if not set(wanted) <= set(names.values()):
            continue
        side = root.opp_side_idx
        moves, species = search._extract_rust_request_meta(root.battle.request(side))
        fit = [
            option
            for option in map(str, root.battle.legal_choices(side))
            if all(
                audit.matches(c, s)
                for c, s in zip(
                    components, audit.wire_signature(option, moves, species), strict=True
                )
            )
        ]
        if fit:
            out.append(((root, weight), names, fit))
    return out


def score(job):
    game, index, group = job["game"], job["index"], job["group"]
    head = dict(tag=f"{game['tag']}:{index}", account=game["account"].lower(), group=group)
    try:
        bundle = json.loads(Path(game["state_path"]).read_text())
        traces = json.loads(Path(game["trace_path"]).read_text())
        team, model = bundle["own_packed_team"], sk._MODELS["C"]
        seed = oracle.SEED + index + dr.battle_number(game["tag"]) % 10**6
        cutoff = bundle["decisions"][index]["observation_cutoff"]
        speed, damage, dealt = spreads.replay_memory(game["state_path"], cutoff)

        def analyze(battle, memory, history, raw, _i, decision):
            better = copy.copy(memory)
            better.speed_observations = speed
            better.damage_observations = damage
            better.defensive_damage_observations = dealt
            records, markers, labels, _ = audit.protocol_evidence(bundle)
            components = audit.observed_components(
                records[markers[decision["observation_cutoff"]]], labels
            )
            moves, boards = {}, {}
            for name, mem in (("live", memory), ("fixed", better)):
                rule = fixed_weight if name == "fixed" else opponent_belief._physics_evidence_weight
                with patch.object(opponent_belief, "_physics_evidence_weight", rule):
                    wire = oracle.run_search(battle, team, model, mem, history, seed)
                    mirror, worlds = branch.hypotheses(battle, team, mem, history)
                try:
                    moves[name] = oracle.labelled(worlds[0][0], battle, raw["legal"]).get(wire)
                finally:
                    mirror.close()
                boards[name] = worlds
            wanted = [decision["chosen_order_wire"], moves["live"], moves["fixed"]]
            if None in wanted:
                return dict(result="excluded")
            distinct = list(dict.fromkeys(wanted))
            out = {}
            for name, worlds in boards.items():
                use = matching(worlds, battle, raw["legal"], components, wanted)
                if not use:
                    return dict(result="excluded")
                arms = [
                    [next(w for w, v in names.items() if v == move) for _, names, _ in use]
                    for move in distinct
                ]
                points = branch.finish(
                    [w for w, _, _ in use],
                    model,
                    model,
                    oracle.REPEATS,
                    seed + 1,
                    arms=arms,
                    replies=[fit for _, _, fit in use],
                ).mean(0)
                mean = dict(zip(distinct, points.tolist(), strict=True))
                out[name] = dict(
                    zip(
                        ("played", "live_search", "fixed_search"),
                        (mean[w] for w in wanted),
                        strict=True,
                    )
                )
            return dict(
                result="ok",
                score=out,
                changed=moves["live"] != moves["fixed"],
                turn=decision["turn"],
                dealt=len(dealt),
            )

        row = sk.replay(bundle, traces, model, [index], analyze)[0]
        if row["status"] != "ok":
            return dict(head, error=row["reason"])
        return dict(head, won=game["won"], **row)
    except Exception:
        return dict(head, error=traceback.format_exc())


def main():
    kept = {
        r["tag"]
        for r in map(json.loads, (dr.OUT / "oracle.jsonl").read_text().splitlines())
        if r.get("result") == "ok"
    }
    jobs = []
    for rows in oracle.positions().values():
        jobs += [j for j in rows if f"{j['game']['tag']}:{j['index']}" in kept][: oracle.TARGET]
    done = sk.collect("evidence", score, jobs, lambda j: f"{j['game']['tag']}:{j['index']}")
    print(Counter(r.get("result") or r["error"][-200:] for r in done.values()))
    everything = [r for r in done.values() if r.get("result") == "ok"]
    out = {}
    for group in ("all", "weak", "other"):
        rows = [r for r in everything if group in ("all", r["group"])]

        def mean(f, rows=rows):
            return sk.interval(rows, lambda x: np.mean([f(r) for r in x]))

        out[group] = dict(
            positions=len(rows),
            gap_live=mean(lambda r: r["score"]["live"]["played"] - r["won"]),
            gap_fixed=mean(lambda r: r["score"]["fixed"]["played"] - r["won"]),
            optimism_removed=mean(
                lambda r: r["score"]["live"]["played"] - r["score"]["fixed"]["played"]
            ),
            move_changed=mean(lambda r: r["changed"]),
            gain_on_fixed_boards=mean(
                lambda r: r["score"]["fixed"]["fixed_search"] - r["score"]["fixed"]["live_search"]
            ),
            gain_on_live_boards=mean(
                lambda r: r["score"]["live"]["fixed_search"] - r["score"]["live"]["live_search"]
            ),
        )
    save_json(dr.OUT / "evidence.json", out)
    for k, v in out.items():
        print(k, json.dumps(v))


if __name__ == "__main__":
    main()
