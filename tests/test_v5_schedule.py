"""Guard version boundaries before a long matched campaign."""

from collections import Counter

from selfplay.train_v5_campaign import STOPS, TOTAL, opponent_at, schedule


def test_league_only_uses_saved_past_opponents_and_exact_budgets():
    available = {0}
    counts = Counter()
    previous = 0
    for i, n, b in schedule():
        assert n == previous + b
        kind, version = opponent_at(i, previous)
        counts[kind] += b
        if kind == "self":
            assert version is None
        else:
            assert version in available and version < n
            if kind == "recent":
                assert version == max(available)
            if kind == "historical" and len(available) > 2:
                assert 0 < version < max(available)
        if n in STOPS:
            available.add(n)
        previous = n
    assert previous == TOTAL == 1_000_000
    assert available == {0, *STOPS}
    for kind, share in dict(self=0.4, recent=0.3, historical=0.2, champion=0.1).items():
        assert abs(counts[kind] / TOTAL - share) < 0.001
