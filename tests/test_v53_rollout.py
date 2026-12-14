"""Guard simultaneous action labels against seat shifts on replacements."""

from types import SimpleNamespace

import numpy as np

from offline.check_v4_information_aliases import FOE_TEAM, OWN_TEAM, leads
from selfplay.v53_rollout import opponent_targets


def test_reply_labels_require_simultaneous_move_requests():
    space = leads(OWN_TEAM, FOE_TEAM).space
    jobs = [
        SimpleNamespace(game=g, side=s, forced_pairs=f)
        for g, s, f in [(2, 1, None), (0, 0, {}), (1, 1, None), (2, 0, None), (0, 1, {})]
    ]
    actions = np.array([[space.pass_index, 1], [0, 0], [0, 0], [1, space.switch_base + 2], [0, 0]])
    np.testing.assert_array_equal(
        opponent_targets(jobs, actions, space),
        [[0, 1], [-1, -1], [-1, -1], [2, 0], [-1, -1]],
    )
