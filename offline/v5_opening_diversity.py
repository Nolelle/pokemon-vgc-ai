"""Replay V5 openings with only the opponent shortlist changed, fixed at eight replies."""

import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from offline import v5_opening_study as op
from offline.v5_opening_study_report import verify
from offline.v5_reply_study import audit, diversity_selection, search

SOURCE = Path("runs/v5_opening_study/main")
OUT = Path("runs/v5_opening_diversity")


def alternate(game, side, model, seed, budget, fallback):
    mirror = game.mirror[side]
    build, rank = mirror.build, model.top_joint_actions
    pending = {}
    selected = []

    def mark(*args, **kwargs):
        root = build(*args, **kwargs)
        encode = root.encode_obs

        def observe(battle, player):
            obs = encode(battle, player)
            if battle is root.battle and player == root.opp_side_idx:
                pending[id(obs)] = (obs, root)
            return obs

        root.encode_obs = observe
        return root

    def rerank(obs, mask, minimum, space, *, limit=8):
        result = rank(obs, mask, minimum, space, limit=limit)
        hit = pending.pop(id(obs), None)
        if hit is None:
            return result
        assert hit[0] is obs and limit == 24
        root = hit[1]
        battle, opp = root.battle, root.opp_side_idx
        _, mapping = search._switch_row_maps(battle, opp, obs)
        moves, team = search._extract_rust_request_meta(battle.request(opp))
        legal = set(map(str, battle.legal_choices(opp)))
        pairs, probs, value = result
        indices = {}
        for i, pair in enumerate(pairs):
            wire = search._choice_str_from_slots(*pair, space, mapping)
            if wire in legal:
                indices.setdefault(wire, i)
        sig = {w: audit.wire_signature(w, moves, team) for w in indices}
        wires = diversity_selection(list(indices), sig)
        assert len(wires) == min(len(indices), 8) and wires
        selected.append(wires)
        idx = [indices[w] for w in wires]
        return [pairs[i] for i in idx], np.asarray(probs)[idx], value

    with patch.object(mirror, "build", mark), patch.object(model, "top_joint_actions", rerank):
        wire, info = op.choose_opening(game, side, model, seed, budget, fallback)
    assert selected and not info["fallback"]
    info["opponent_columns"] = selected
    return wire, info


def main():
    torch.set_num_threads(1)
    op.readiness()
    verify(SOURCE)
    source = json.loads((SOURCE / "results.json").read_text())
    plan = source["plan"]
    _, pool = op.load_pools()
    model = op.load_live_rust_policy(op.CHECKPOINT, device="cpu", auto_expand_dex=False)
    team = op.TEAM.read_text().strip()
    budget = op.SearchBudget(worlds=4, actions=8, seeds=2, iterations=2000, rollout_turns=1)
    assert plan["search_worlds"] == 4 and plan["search_draws"] == 2
    OUT.mkdir(exist_ok=True)
    rows, cases = [], []
    with op.ReplicaRustWorker() as worker:
        for i, spec in enumerate(plan["schedule"]):
            old = source["rows"][i]
            side = spec["side"]
            teams = [team, pool[spec["opponent"]][0]]
            if side:
                teams.reverse()
            game = op.PublicGame(worker, f"d-{i}", teams, spec["simulator_seed"], budget)
            try:
                game.step({side: old["our_preview"], 1 - side: old["opponent_preview"]})
                obs = game.observation(side)[0]
                assert op.hashlib.sha256(obs.tobytes()).hexdigest() == old["observation_sha256"]
                baseline = old["searches"]["8"]
                args = (game, side, model, spec["search_seed"], budget, old["policy_wires"][0])
                if i % 24 == 0:
                    ref, record = op.choose_opening(*args)
                    assert (
                        ref == old["candidates"][3]
                        and record["candidate_actions"] == baseline["candidate_actions"]
                    )
                root = game.battle.fork()
                wire, info = alternate(*args)
                op._check_fork(root, game.battle)
                assert info["candidate_actions"] == baseline["candidate_actions"]
                assert info["worlds"] == baseline["worlds"]
                candidates = old["candidates"][:2] + [old["candidates"][3], wire]
                cases.append((root, side, candidates))
                rows.append(dict(root=i, candidates=candidates, search=info))
            finally:
                game.close()
            if (i + 1) % 24 == 0:
                print(i + 1, flush=True)
    scores, _, replies, seeds, draws, branches = op.continue_cases(
        model, cases, plan["repeats"], plan["terminal_seed"], plan["batch"]
    )
    for i, row in enumerate(rows):
        old = source["rows"][i]
        assert replies[i] == old["opponent_replies"]
        np.testing.assert_array_equal(seeds[i], old["terminal_simulator_seeds"])
        np.testing.assert_array_equal(draws[i], old["terminal_action_seeds"])
        np.testing.assert_array_equal(scores[i, :, :3], np.asarray(old["terminal"])[:, [0, 1, 3]])
        row["terminal"] = scores[i].tolist()
    delta = (scores[:, :, 3] - scores[:, :, 2]).mean(1)
    groups = [tuple(r["opponent_roster"]) for r in source["rows"]]
    summary = dict(
        roots=len(rows),
        branches=branches,
        changed=sum(r["candidates"][2] != r["candidates"][3] for r in rows),
        baseline=float(scores[:, :, 2].mean()),
        alternative=float(scores[:, :, 3].mean()),
        difference=op.interval(delta, groups),
    )
    op.save_json(
        OUT / "result.json",
        dict(source=op.digest(SOURCE / "results.json"), summary=summary, rows=rows),
    )
    print(summary)


if __name__ == "__main__":
    main()
