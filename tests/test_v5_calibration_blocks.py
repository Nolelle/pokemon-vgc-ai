from collections import Counter
from itertools import permutations

from ladder.v5_calibration_blocks import ARMS, campaign, runner


def test_balanced_rotations_and_resume():
    with campaign():
        orders = [runner.SCHEDULE[i : i + 4] for i in range(0, len(runner.SCHEDULE), 4)]
        assert len(orders) == 20
        assert all(set(order) == set(ARMS) for order in orders)
        assert all(Counter(slot) == dict.fromkeys(ARMS, 5) for slot in zip(*orders))
        transitions = Counter(pair for order in orders for pair in zip(order, order[1:]))
        assert transitions == dict.fromkeys(permutations(ARMS, 2), 5)
        for i in range(400):
            assert runner.next_block(i) == (runner.SCHEDULE[i // 5], 5 - i % 5)
        assert runner.next_block(400) is None
