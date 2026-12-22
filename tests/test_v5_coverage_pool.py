"""Critical checks for the frequency weighted roster and reply-width game comparison."""

from collections import Counter
import json

import pytest
import torch

from offline import v5_coverage_pool as pool
from offline import v5_coverage_pool_games as games
from offline import v5_full_game as base
from selfplay.v5_teacher_data import SearchBudget
from vgc.rl.rust_policy import RustFactoredPolicy
from vgc.rl.v5_campaign import CampaignPolicy
from vgc.rl.v5_live import V5LivePolicy


def test_frequency_weighted_schedule_is_balanced_and_paired():
    rows = [{"frequency": i} for i in range(1, 31)]
    specs = games.schedule(rows, 96, 230)
    assert specs == games.schedule(rows, 96, 230)
    assert Counter(r["style"] for r in specs) == {s: 32 for s in games.STYLES}
    assert Counter(r["ladder_seat"] for r in specs) == {0: 48, 1: 48}
    allocations = Counter(r["opponent"] for r in specs)
    total = sum(row["frequency"] for row in rows)
    assert all(
        abs(allocations[i] - 96 * row["frequency"] / total) < 1 for i, row in enumerate(rows)
    )


def test_public_evidence_retains_form_and_ignores_called_moves():
    forms = ("ninetalesalola", "sneasler")
    messages = [
        ["", "switch", "p2a: Fox", "Ninetales-Alola, L50", "100/100"],
        ["", "move", "p2a: Fox", "Blizzard", "p1a: foe"],
        ["", "move", "p2a: Fox", "Protect", "p2a: Fox", "[from] move: Metronome"],
        ["", "-enditem", "p2a: Fox", "Light Clay"],
    ]
    seen = pool.public_evidence(messages, "p2", forms)
    assert seen["ninetalesalola"] == {"moves": {"blizzard"}, "items": {"lightclay"}}


@pytest.mark.parametrize("style", games.STYLES)
def test_paired_play_and_independent_replay(style):
    torch.manual_seed(29)
    torch.set_num_threads(1)
    model = V5LivePolicy(
        CampaignPolicy(RustFactoredPolicy(width=32, layers=2), "v5").eval(), arm_label="C"
    )
    team = base.TEAM.read_text().strip()
    other = team.replace(
        "HyperVoice,DracoMeteor,Tailwind,Protect", "HyperVoice,DracoMeteor,Tailwind,Substitute"
    )
    spec = dict(
        pair=0,
        opponent=0,
        ladder_seat=1,
        style=style,
        simulator_seed=[1, 2, 3, 4],
        seat_seeds=[21, 98],
    )
    budget = SearchBudget(worlds=2, actions=2, seeds=1, iterations=20, rollout_turns=1)
    with base.ReplicaRustWorker() as worker:
        legs = [
            games.play(worker, f"coverage-test-{arm}", model, [other, team], spec, arm, 12, budget)
            for arm in ("original", "wider")
        ]
        legs = json.loads(json.dumps(legs, allow_nan=False))
        assert legs[0]["preview"] == legs[1]["preview"]
        assert all(leg["replies"] for leg in legs)
        for leg in legs:
            games.verify_leg(
                worker, f"coverage-test-{leg['arm']}", model, [other, team], spec, leg, 12, budget
            )
        legs[0]["steps"][0][0]["mode"] = "altered"
        with pytest.raises(ValueError, match="Treatment"):
            games.verify_leg(
                worker, "coverage-test-original", model, [other, team], spec, legs[0], 12, budget
            )
