"""Guards for the diagnosis harness: no hidden information, and picks really played."""

from pathlib import Path

import numpy as np
import pytest

from offline import diag_games as dg
from offline.v5_opening_study import TEAM

ROSTERS = Path("runs/diagnosis_v1/rosters.json")
pytestmark = pytest.mark.skipif(not ROSTERS.is_file(), reason="local diagnosis artifacts absent")


def _specs():
    from offline import diag_rosters as dr

    roster = next(r for r in dr.load() if len({*map(dr.sets_of, r["versions"])}) > 1)
    ours = TEAM.read_text().strip()
    return [
        dg.Spec(ours, v, roster["pick"], tuple(roster["openings"][0]), seat, (1, 2, 3, 4), 5)
        for seat in (0, 1)
        for v in roster["versions"]
    ]


def test_hidden_opponent_details_do_not_reach_our_first_decision():
    from offline.v5_opening_study import request
    from vgc.rl.context_order import ContextOrder

    for seat in (0, 1):
        views = []
        for spec in (s for s in _specs() if s.seat == seat):
            battle = dg.start(spec)
            job, _ = request(0, seat, battle, ContextOrder(), [], np.zeros(2))
            views.append(job.obs)
        # Speed order can reveal which side moved first on entry; nothing else may differ.
        assert all(v.shape == views[0].shape for v in views)
        same = sum(np.array_equal(v, views[0]) for v in views)
        assert same == len(views)


def test_forced_pick_and_opening_are_played():
    from vgc.damage import to_id

    for spec in _specs():
        battle = dg.start(spec)
        shown = {}
        for line in battle.log("spectator"):
            part = line.split("|")
            if len(part) > 3 and part[1] == "switch":
                shown[part[2][:3]] = to_id(part[3].split(",")[0])
        mine, foe = f"p{spec.seat + 1}", f"p{2 - spec.seat}"
        names = [m.split("|")[1] or m.split("|")[0] for m in spec.ours.split("]")]
        assert [shown[mine + s] for s in "ab"] == [to_id(names[int(d) - 1]) for d in spec.pick[:2]]
        assert [dg.pool.base_roster((shown[foe + s],))[0] for s in "ab"] == list(spec.foe[:2])


def test_recorded_first_turn_reads_moves_targets_and_flinches():
    from offline.diag_games import recorded_first

    log = [
        "|turn|1",
        "|-mega|p2a: Staraptor|Staraptor|Staraptite",
        "|cant|p2a: Staraptor|flinch",
        "|move|p2b: Gholdengo|Shadow Ball|p1a: Froslass",
        "|switch|p2b: Milotic|Milotic, L50, M|100/100",
        "|turn|2",
        "|move|p2a: Staraptor|Brave Bird|p1b: Rillaboom",
    ]
    assert recorded_first([line.split("|") for line in log], "p2") == (
        (None, None, None, True),
        ("move", "shadowball", 1, False),
    )
