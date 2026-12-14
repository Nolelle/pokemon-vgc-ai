"""Turn order can change immediately after a partner sets Tailwind."""

import torch

from offline.check_v4_information_aliases import FOE_TEAM, OWN_TEAM, leads
from offline.check_v5_history import _views
from vgc.rl.order_policy import prior_order


def test_public_order_and_tailwind_start_and_expiry():
    battle = leads(OWN_TEAM, FOE_TEAM)
    assert battle.request(0).pokemon[1].stats.spe < battle.request(1).pokemon[0].stats.spe
    # Whimsicott and Pelipper otherwise Protect. Brick Break cannot harm Gengar.
    for turn, remaining in enumerate((0, 3, 2, 1, 0, 0), start=1):
        before = len(battle.log("p1"))
        battle.submit(0, "move 2, move 1" if turn == 2 else "move 4, move 1")
        battle.submit(1, "move 2 2, move 4")
        moves = [
            line.split("|")[3] for line in battle.log("p1")[before:] if line.startswith("|move|")
        ]
        first = moves.index("Nasty Plot") < moves.index("Brick Break")
        assert first == (2 <= turn <= 5)
        if turn == 2:
            assert moves.index("Tailwind") < moves.index("Nasty Plot")
        obs = torch.from_numpy(_views(battle, OWN_TEAM)).unsqueeze(0)
        assert obs[0, 12 * 95 + 4] * 4 == remaining
        assert prior_order(obs)[0, 1, 0, 0] == (1 if first else -1)
