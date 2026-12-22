from types import SimpleNamespace

import numpy as np
import pikapro

from offline.v5_ladder_forecasts import CLASSES, observed_labels, score
from selfplay.v53_rollout import opponent_targets


def test_labels_follow_training_classes_and_mask_unidentified_actions(monkeypatch):
    space = pikapro.ActionSpace("championsvgc")
    jobs = [SimpleNamespace(game=0, side=side, forced_pairs=None) for side in (0, 1)]
    actions = np.array([[0, space.switch_base], [space.pass_index, 0]])
    targets = opponent_targets(jobs, actions, space)
    assert [[CLASSES[i] for i in pair] for pair in targets] == [
        ["pass", "move"],
        ["move", "switch"],
    ]

    def partial_supervision(*args):
        return {"targets": {"move": [None, None], "switch_destination": [None, None]}}

    monkeypatch.setattr("offline.v5_ladder_forecasts.build_supervision", partial_supervision)
    record = {
        "state": {"our": {"active": [None, {"species": "heatran"}]}},
        "action_status": {"slot0": "no_action_required", "slot1": "unknown"},
    }
    assert observed_labels(record, {}) == [(2, "empty_slot"), (None, "unknown")]


def test_scores_exclude_masked_labels_and_switches_count_against_move_baseline():
    rows = [
        {"battle_tag": "a", "species": "heatran", "label": 1, "probabilities": [0.1, 0.8, 0.1]},
        {"battle_tag": "b", "species": "heatran", "label": 0, "probabilities": [0.8, 0.1, 0.1]},
        {"battle_tag": "c", "species": "heatran", "label": None, "probabilities": [0.1, 0.8, 0.1]},
    ]
    result = score(rows)
    assert result["model_accuracy"] == 1.0
    assert result["move_or_pass_baseline_accuracy"] == 0.5
    assert result["masked"] == 1
