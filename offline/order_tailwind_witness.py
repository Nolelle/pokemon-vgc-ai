"""Measure C's move-order predictions under two hidden spreads and a public Speed change."""

import json
from pathlib import Path

import torch

from offline.check_v4_information_aliases import FOE_TEAM, OWN_TEAM, leads
from offline.check_v5_history import _views
from offline.evaluate_md_waves import digest
from offline.order_diagnosis import ROOT, load
from selfplay.v5_rollouts import readiness
from vgc.rl.order_policy import prior_order


@torch.no_grad()
def witness(model, weights):
    fast = leads(OWN_TEAM, FOE_TEAM)
    slow = leads(OWN_TEAM, FOE_TEAM.replace("Jolly|,32,,,2,32", "Brave|,32,,,32,2"))
    records = []
    for turn in range(1, 7):
        x = torch.stack([torch.from_numpy(_views(b, OWN_TEAM)) for b in (fast, slow)])
        evidence = prior_order(x)[:, 1, 0, :]
        # No Trick Room in this fixture. These predictions precede the choice of Tailwind.
        logits = model.order_logits(model.encode_board(x))[:, 1, 0]
        shifted = logits + evidence @ weights
        outcomes = []
        for b in (fast, slow):
            start = len(b.log("p1"))
            b.submit(0, "move 2, move 1" if turn == 2 else "move 4, move 1")
            b.submit(1, "move 2 2, move 4")
            moves = [
                line.split("|")[3] for line in b.log("p1")[start:] if line.startswith("|move|")
            ]
            outcomes.append(moves.index("Nasty Plot") < moves.index("Brick Break"))
        records.append(
            dict(
                turn=turn,
                remaining=int(x[0, 1144] * 4),
                same_base=torch.equal(x[0, :1208], x[1, :1208]),
                same_extended=torch.equal(x[0], x[1]),
                prior=evidence[:, 0].tolist(),
                raw=logits.sigmoid().tolist(),
                direct=shifted.sigmoid().tolist(),
                gengar_first=outcomes,
            )
        )
    if records[1]["prior"] != [-1, 1] or records[-1]["gengar_first"] != [False, True]:
        raise ValueError(
            "Fixture lost the initial Speed difference or its post-Tailwind consequence"
        )
    return records


if __name__ == "__main__":
    readiness()
    torch.set_num_threads(1)
    model, sha = load(ROOT, "C", 8192)
    probe = json.loads((ROOT / "skip_probe.json").read_text())
    if probe["checkpoint"] != sha:
        raise ValueError("Probe mismatch")
    rows = witness(model, torch.tensor(probe["same_and_other_room_weights"]))
    report = json.dumps(dict(checkpoint=sha, source=digest(Path(__file__)), rows=rows), indent=2)
    (ROOT / "tailwind.json").write_text(report)
    for row in rows:
        print(row)
