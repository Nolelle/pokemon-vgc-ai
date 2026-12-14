"""Check that policy inputs and observed order labels stay on opposite cutoffs."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from offline.check_v4_information_aliases import FOE_TEAM, OWN_TEAM, leads
from offline.evaluate_md_waves import CHAMP
from selfplay.order_rollouts import _finished_labels, _forced_pairs, rollout_order
from selfplay.train_v5_adapter import check_origin
from vgc.rl.public_history import V5_OBS_SIZE
from vgc.rl.rust_policy import load_rust_policy


@pytest.mark.parametrize("switch_slot", [0, 1])
@pytest.mark.parametrize("can_both_pass", [False, True])
def test_forced_replacement_pairs_follow_simulator_choices(switch_slot, can_both_pass):
    space = leads(OWN_TEAM, FOE_TEAM).space
    pass_index = space.pass_index
    # Observation order differs from the simulator's request order.
    switch_rows = (space.switch_base + 4, space.switch_base + 5)
    mapping = {4: 2, 5: 3}
    expected = set()
    legal = []
    for number, row in zip((3, 4), switch_rows, strict=True):
        wire = ["pass", "pass"]
        wire[switch_slot] = f"switch {number}"
        legal.append(", ".join(wire))
        pair = [pass_index, pass_index]
        pair[switch_slot] = row
        expected.add(tuple(pair))
    if can_both_pass:
        legal.append("pass, pass")
        expected.add((pass_index, pass_index))
    battle = SimpleNamespace(legal_choices=lambda side: legal if side == switch_slot else [])
    mask = np.zeros(2 * space.slot_size + space.preview_size, dtype=bool)
    slot_mask = mask[: 2 * space.slot_size].reshape(2, space.slot_size)
    slot_mask[:, pass_index] = True
    slot_mask[switch_slot, list(switch_rows)] = True

    pairs = _forced_pairs(battle, switch_slot, space, mask, mapping)
    actual = {
        (first, second) for first, seconds in pairs.items() for second in np.flatnonzero(seconds)
    }
    assert actual == expected


def test_order_targets_stop_at_any_request_and_include_terminal():
    first = "|move|p1a: A|Shadow Ball|p2b: B"
    second = "|move|p2b: B|Heat Wave|p1a: A"
    prefix = ["|turn|1", first, second, "|turn|2", first, second, "|turn|3"]
    # The turn-one resolution paused for one seat to replace a fainted Pokémon.
    # The other seat's wait cutoff must also prevent a cross-pause comparison.
    cutoffs = {
        (0, 0): [(1, 0), (2, 2), (4, 3), (7, 5)],
        (0, 1): [(1, 1), (2, None), (4, 4), (7, 6)],
    }
    views = {(0, side): prefix for side in range(2)}
    terminal = [first, second, "|win|p1"]
    battle = SimpleNamespace(winner=0, log=lambda _: prefix + terminal)
    actual = _finished_labels([battle], views, cutoffs, 7)
    expected = np.full((7, 2, 2), -1, dtype=np.float32)
    expected[[3, 5], 0, 1] = 1
    expected[[4, 6], 1, 0] = 0
    np.testing.assert_array_equal(actual, expected)

    for bad, error in (
        (["|turn|99", *prefix[1:], *terminal], "rewrote a prefix"),
        (prefix + terminal[:-1], "Terminal event missing"),
        (prefix + ["|move|p1a: A", *terminal], "Malformed move event"),
        (prefix + ["|split|p1", *terminal], "projected event log"),
    ):
        battle.log = lambda _, lines=bad: lines
        with pytest.raises(ValueError, match=error):
            _finished_labels([battle], views, cutoffs, 7)


def test_order_rollout_uses_pre_action_inputs_and_records_legal_actor():
    if not CHAMP.exists():
        pytest.skip("Local reference checkpoint required")
    old_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        base = load_rust_policy(CHAMP).eval().requires_grad_(False)
        inputs = []

        def encode(obs):
            inputs.append(obs.clone())
            return base.encode_board(obs[:, :1208])

        model = SimpleNamespace(base=base, encode_board=encode)
        rows = rollout_order(model, [(OWN_TEAM, 1), (FOE_TEAM, 1)], 4, 121315, "cpu")
        assert rows["obs"].size(1) == V5_OBS_SIZE
        torch.testing.assert_close(rows["obs"], torch.cat(inputs), rtol=0, atol=0)
        assert not inputs[0][:, 1208:].any()
        assert rows["obs"][:, 1208:].any()
        assert rows["masks"].gather(-1, rows["actions"].unsqueeze(-1)).all()
        assert rows["labels"].ge(0).any()
        assert all(rows["side"][rows["game"] == game].unique().numel() == 2 for game in range(4))
        check_origin(base, base.encode_board(rows["obs"][:, :1208]), rows)
    finally:
        torch.set_num_threads(old_threads)
