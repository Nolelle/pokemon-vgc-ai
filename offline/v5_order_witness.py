"""Demonstrate why observed equal-base-priority order is not a speed label."""

from offline.check_v4_information_aliases import FOE_TEAM, OWN_TEAM, leads
from offline.md_order_probe import labels
from vgc.rl.context_order import ContextOrder, CONTEXT_SHAPE
from vgc.rl.public_history import V5_OBS_SIZE
from vgc.data import load_moves


def witness():
    b = leads(
        OWN_TEAM.replace("NastyPlot", "TrickRoom"), FOE_TEAM.replace("IronHead", "SwordsDance")
    )
    visible = []
    for own, foe in [
        ("move 4, move 1", "move 3, move 4"),
        ("move 1 1, move 4", "move 3, move 4"),
        ("move 3 1, move 4", "move 3, move 4"),
    ]:
        cut = len(b.log("p1"))
        b.submit(0, own)
        b.submit(1, foe)
        log = b.log("p1")
        t = ContextOrder()
        t.observe(log)
        prior = t.encode(b.encode_rich(0), 0)[V5_OBS_SIZE:].reshape(CONTEXT_SHAPE)[0, 0, 0, 0]
        moves = [
            line
            for line in log[cut:]
            if line.startswith(("|move|p1a:", "|move|p2a:", "|-fieldstart|", "|-fieldend|"))
        ]
        visible.append(dict(moves=moves, prior=int(prior), order=list(labels(log[cut:], 0))))
    assert all(load_moves()[key]["priority"] == 0 for key in ("encore", "moonblast", "swordsdance"))
    assert visible[1]["prior"] == 1 and (0, 0, 1) in visible[1]["order"]
    assert (0, 0, 0) in visible[2]["order"]
    return visible


if __name__ == "__main__":
    for turn in witness():
        print(turn)
