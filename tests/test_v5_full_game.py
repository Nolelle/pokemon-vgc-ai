"""Critical checks for paired full-game evidence and real public search mapping."""

import json

import pytest
import torch

from offline import v5_full_game as trial
from selfplay.v5_teacher_data import SearchBudget
from vgc.rl.replica_engine import ReplicaRustWorker
from vgc.rl.rust_policy import RustFactoredPolicy
from vgc.rl.v5_campaign import CampaignPolicy
from vgc.rl.v5_live import V5LivePolicy


# Committed teams keep this check runnable in CI; the study's own pools are gitignored.
POOL = [trial.TEAM.with_name(f"md_ladder_0{i}.packed.txt") for i in (2, 3)]


def test_schedule_balanced_and_clock_grace():
    specs = trial.schedule(48, 96, 123)
    assert specs == trial.schedule(48, 96, 123)
    assert sorted(r["opponent"] for r in specs[:48]) == list(range(48))
    assert sorted(r["opponent"] for r in specs[48:]) == list(range(48))
    assert trial.decision_seeds(specs[0], 0, 1) != trial.decision_seeds(specs[0], 1, 1)
    clock = trial.VirtualClock()
    assert clock.state(0).grace_s == 90
    clock.debit(0.1)
    assert clock.state(0).grace_s == 0
    assert clock.state(0).bank_s == 420
    clock.debit(5.1)
    assert clock.state(0).bank_s == 410


def test_complete_matched_pair_and_independent_replay():
    torch.manual_seed(27)
    torch.set_num_threads(1)
    model = V5LivePolicy(
        CampaignPolicy(RustFactoredPolicy(width=32, layers=2), "v5").eval(), arm_label="C"
    )
    team = trial.TEAM.read_text().strip()
    pool = [(path.read_text().strip(), 1) for path in POOL]
    spec = trial.schedule(len(pool), 1, 98)[0]
    teams = [team, pool[spec["opponent"]][0]]
    budget = SearchBudget(worlds=2, actions=2, seeds=1, iterations=20, rollout_turns=1)
    with ReplicaRustWorker() as worker:
        legs = [trial.play(worker, f"full-test-{s}", model, teams, spec, s, budget) for s in (0, 1)]
        legs = json.loads(json.dumps(legs, allow_nan=False))
        assert legs[0]["preview"] == legs[1]["preview"]
        for side, leg in enumerate(legs):
            rows = [r for group in leg["steps"] for r in group]
            assert any(r["source"] == "search" and r["selective"] for r in rows)
            assert all(not r["error"] for r in rows)
            trial.verify_leg(worker, f"full-test-{side}", teams, spec, leg, budget)
        leg = legs[0]
        leg["steps"][0][0]["observation_sha256"] = "altered"
        with pytest.raises(ValueError, match="observation"):
            trial.verify_leg(worker, "full-test-0", teams, spec, leg, budget)
    data = [dict(**spec, legs=legs, winners=[leg["winner"] for leg in legs])]
    summary = trial.summarize(data, [trial.roster(t) for t in [team, *[t for t, _ in pool]]])
    assert summary["games"] == 2 and summary["pairs"] == 1
    assert not summary["threshold_passed"]
