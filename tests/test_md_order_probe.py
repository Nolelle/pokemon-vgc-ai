"""Censoring rules for the post-cutoff order target."""

from offline.md_order_probe import labels


def test_order_target_requires_two_observed_equal_priority_moves():
    a = "|move|p1a: A|Shadow Ball|p2b: B"
    b = "|move|p2b: B|Heat Wave|p1a: A"
    assert list(labels([a, b], 0)) == [(0, 1, 1)]
    assert list(labels([a, b], 1)) == [(1, 0, 0)]
    for mid in ("|turn|3", "|switch|p2b: C|C|100/100", "|cant|p2b: B|flinch", "|upkeep"):
        assert not list(labels([a, mid, b], 0))
    assert not list(labels([a, b + "|[from] move: Sleep Talk"], 0))
    assert not list(labels([a, b.replace("Heat Wave", "Fake Out")], 0))
