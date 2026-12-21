import math

import pytest

from ladder import v5_calibration_blocks as blocks
from offline.v5_calibration_live import ALPHA, NLL_FLOOR, compare, paired_scores, prediction_summary


def test_joint_label_marginalizes_targets_and_worlds_before_paired_scoring():
    protect = ["move", "protect", 0, False]
    hit_one = ["move", "heatwave", 1, False]
    hit_two = ["move", "heatwave", 2, False]
    switch = ["switch", "rillaboom"]
    labels = [{"kind": "move", "id": "heatwave", "mega": False},
              {"kind": "move", "id": "protect", "mega": False}]
    worlds = [
        {"weight": 1, "selected": [[hit_one, protect], [hit_two, protect], [switch, protect]],
         "raw_prior": [.2, .3, .5], "applied_prior": [.1, .2, .7]},
        {"weight": 3, "selected": [[hit_one, protect], [switch, protect]],
         "raw_prior": [.6, .4], "applied_prior": [.8, .2]},
    ]
    scores = paired_scores(labels, worlds)
    expected_raw = .25*.5 + .75*.6
    expected_applied = .25*.3 + .75*.8
    assert scores["covered"]
    for key, expected in (("raw", expected_raw), ("applied", expected_applied)):
        assert scores[key]["probability"] == pytest.approx(expected)
        assert scores[key]["nll"] == pytest.approx(-math.log(expected))
        assert scores[key]["brier"] == pytest.approx(2*(1-expected)**2)
    report = prediction_summary([dict(scores, tag="game1", turn=1, opponent="foe")])
    assert report["nll"]["applied_minus_raw"] < 0
    assert report["brier"]["applied_minus_raw"] < 0


def test_no_cross_column_joint_match_and_missing_labels_are_masked():
    move = ["move", "protect", 0, False]
    switch = ["switch", "salamence"]
    labels = [{"kind": "move", "id": "protect", "mega": False},
              {"kind": "switch", "id": "salamence"}]
    worlds = [{"weight": 1, "selected": [[move, move], [switch, switch]],
               "raw_prior": [.75, .25], "applied_prior": [.5, .5]}]
    score = paired_scores(labels, worlds)
    assert not score["covered"]
    assert score["raw"]["nll"] == score["applied"]["nll"] == -math.log(NLL_FLOOR)
    assert score["raw"]["brier"] == pytest.approx(1.625)
    assert score["applied"]["brier"] == pytest.approx(1.5)
    assert paired_scores([labels[0], {"kind": "unknown"}], worlds) is None
    worlds[0]["applied_prior"] = [.7, .7]
    with pytest.raises(ValueError, match="normalized applied_prior"):
        paired_scores(labels, worlds)


def test_balanced_cycle_contrast_uses_familywise_interval_and_common_groups():
    rows = []
    challenger = blocks.ARMS[1]
    for i in range(2):
        for arm in blocks.ARMS:
            rows.extend(dict(arm=arm, points=int(arm == challenger), opponent=f"foe{j}",
                             roster=(f"team{j}",)) for j in range(5))
    # Incomplete trailing cycles must not enter the paired estimate.
    rows.append(dict(arm=blocks.CONTROL, points=1, opponent="other", roster=("other",)))
    result = compare(rows, challenger)
    assert result["gap"] == 1
    assert result["cycles"] == [1, 1]
    assert result["cycle_interval"] == [1, 1]
    assert result["opponent_interval"] == [1, 1]
    assert result["interval_level"] == pytest.approx(1 - ALPHA)
    assert result["interval_level"] == pytest.approx(.983333333333)
    assert result["common_opponents"]["overlap_weight"] == 10
    assert result["common_opponent_rosters"]["matched_gap"] == 1


def test_full_and_partial_campaign_summary_without_battles(monkeypatch):
    from collections import Counter
    from offline import v5_calibration_live as live

    schedule = blocks.schedule()
    records = [
        {"battle_tag": f"battle-{i}", "rust_search_settings": {"ablation": arm},
         "won": arm != blocks.CONTROL, "lost": arm == blocks.CONTROL,
         "opponent": f"foe-{i % 5}", "opponent_rating": 1500}
        for i, arm in enumerate(a for a in schedule for _ in range(5))
    ]

    def rating(game):
        idx = int(game["battle_tag"].split("-")[-1])
        return 1500 + idx, 1501 + idx

    def game_counts(game, arm):
        prediction = {"tag": game["battle_tag"], "turn": 1, "opponent": game["opponent"],
                      "covered": True, "raw": {"probability": .5, "nll": .69, "brier": .5},
                      "applied": {"probability": .6, "nll": .51, "brier": .32}}
        return Counter(decisions=1, joint=1, joint_hit=1, shadow_joint_hit=1), [prediction], [1000.]

    monkeypatch.setattr(live.ratings, "rating", rating)
    monkeypatch.setattr(live.prior, "inspect_record", lambda _: (("team",), Counter(verified=1)))
    monkeypatch.setattr(live, "game_counts", game_counts)
    partial_rows, partial = live.analyze(records[:7], schedule)
    assert len(partial_rows) == partial["games"] == 7
    assert partial["contrasts"] == {}
    assert partial["shared_peak"] == 1507
    rows, stats = live.analyze(records, schedule)
    assert len(rows) == stats["games"] == 400
    assert all(stats["arms"][arm]["games"] == 100 for arm in blocks.ARMS)
    assert all(stats["arms"][arm]["prediction"]["positions"] == 100 for arm in blocks.ARMS)
    assert set(stats["contrasts"]) == set(blocks.ARMS) - {blocks.CONTROL}
    assert all(r["n_cycles"] == 20 for r in stats["contrasts"].values())
    assert stats["gaps"] == 0 and stats["missing"] == 0
    assert stats["shared_peak"] == 1900
