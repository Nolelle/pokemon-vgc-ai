"""A replay can have many simulated worlds, but only one observed action per slot."""

import json
from collections import Counter, defaultdict

import pytest

from offline.compare_md_replies import paired_runs, record_hits


def test_count_observation_once_and_preserve_world_level_regressions():
    groups = defaultdict(Counter)
    absent = dict(legal_variants=0, searched_variants=0)
    miss = dict(legal_variants=2, searched_variants=0)
    hit = dict(legal_variants=2, searched_variants=1)
    record_hits(groups, ["move"], [(hit, miss), (miss, hit), (absent, absent)])
    record_hits(groups, ["move"], [(hit, miss), (hit, miss)])
    record_hits(groups, ["move"], [(absent, absent)])
    assert groups["move"] == Counter(
        observed=3,
        legal=2,
        baseline=2,
        trial=1,
        lost=1,
        legal_worlds=4,
        baseline_worlds=3,
        trial_worlds=1,
    )


def test_reject_changed_own_shortlist_or_seed(tmp_path):
    base, trial = tmp_path / "base", tmp_path / "trial"

    def write(path, wire, seed):
        header = dict(
            record="settings",
            settings=dict(coverage_only=False, seed=seed),
            source={} if path == base else {"experiment": {"name": "test"}},
        )
        row = dict(
            record="decision",
            status="ok",
            battle_tag="one",
            decision_sequence=1,
            raw=dict(wire="a"),
            search=dict(actions=[dict(wire=wire)]),
        )
        path.write_text(json.dumps(header) + "\n" + json.dumps(row) + "\n")

    write(base, "a", 1)
    write(trial, "a", 2)
    with pytest.raises(ValueError, match="Unmatched settings"):
        paired_runs(base, trial)
    write(trial, "b", 1)
    with pytest.raises(ValueError, match="candidates"):
        paired_runs(base, trial)
    write(trial, "a", 1)
    assert len(paired_runs(base, trial)[-1]) == 1
