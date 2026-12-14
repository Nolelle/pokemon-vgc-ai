"""Independent matchup draws for the preselected V5.1 fit plus a public expiry witness."""

from __future__ import annotations

import json
from pathlib import Path

import torch

from offline.arena_v51 import arena
from offline.check_v4_information_aliases import FOE_TEAM, OWN_TEAM, leads
from offline.evaluate_md_waves import CHAMP, digest
from offline.evaluate_v51 import Player
from selfplay.v51_data import ROOT, OLD, load, features, readiness
from vgc.rl.context_head import MoveHead
from vgc.rl.context_order import ContextOrder
from vgc.rl.rust_policy import load_rust_policy


class Original:
    def __init__(self, model):
        self.model = model
        self.slot0_logits = model.base.slot0_logits
        self.slot1_logits = model.base.slot1_logits

    def encode_board(self, x):
        return self.model.encode_board(x[:, :1425])


def witness(model, head):
    battles = [
        leads(OWN_TEAM, t)
        for t in (FOE_TEAM, FOE_TEAM.replace("Jolly|,32,,,2,32", "Brave|,32,,,32,2"))
    ]
    tracker = [ContextOrder(), ContextOrder()]
    seen = [0, 0]
    rows = []
    for turn in range(1, 7):
        xs = []
        for i, b in enumerate(battles):
            lines = b.log("p1")
            tracker[i].observe(lines[seen[i] :])
            seen[i] = len(lines)
            xs.append(torch.from_numpy(tracker[i].encode(b.encode_rich(0), 0)))
        x = torch.stack(xs)
        _, r = features(model, x)
        probs = []
        for scenario in range(3):
            # Conditional field estimate only. No guarantee of successful activation.
            h = x.clone()
            if scenario == 1:
                h[:, 1143:1145] = 1
            if scenario == 2:
                h[:, 1143:1145] = 0
            _, state = features(model, h)
            probs.append(
                (state["order"][:, 1, 0] + r["context"][:, 1, 0, scenario] @ head.weights)
                .sigmoid()
                .tolist()
            )
        outcomes = []
        for i, b in enumerate(battles):
            b.submit(0, "move 2, move 1" if turn == 2 else "move 4, move 1")
            b.submit(1, "move 2 2, move 4")
            moves = [
                line.split("|")[3] for line in b.log("p1")[seen[i] :] if line.startswith("|move|")
            ]
            outcomes.append(moves.index("Nasty Plot") < moves.index("Brick Break"))
        rows.append(
            dict(
                turn=turn,
                prior=r["context"][:, 1, 0, 0, 0].tolist(),
                same_old=torch.equal(x[0, :1425], x[1, :1425]),
                same_new=torch.equal(x[0], x[1]),
                current=probs[0],
                wind_active=probs[1],
                wind_removed=probs[2],
                gengar_first=outcomes,
            )
        )
    if (
        not rows[0]["same_new"]
        or not rows[-1]["same_old"]
        or rows[-1]["same_new"]
        or rows[-1]["prior"] != [-1, 1]
    ):
        raise ValueError("Invalid history recovery")
    return rows


@torch.no_grad()
def main():
    torch.set_num_threads(1)
    readiness()
    model, sha = load(OLD, "C", 8192)
    path = ROOT / "fits/context_5101.pt"
    state = torch.load(path, map_location="cpu", weights_only=True)
    if (
        state["info"]["checkpoint"] != sha
        or digest(path)
        != json.loads((ROOT / "evaluation.json").read_text())["checkpoints"]["context5101"]
    ):
        raise ValueError("Candidate mismatch")
    head = MoveHead(model.base.move_meta, "context", torch.zeros(2))
    head.load_state_dict(state["head"])
    sample = witness(model, head)
    (ROOT / "tailwind.json").write_text(json.dumps(sample, indent=2))
    print(sample[-1], flush=True)
    players = dict(
        context=Player(model, head),
        original=Original(model),
        champion=Player(load_rust_policy(CHAMP).eval()),
    )
    for a, b in (("context", "champion"), ("original", "champion"), ("context", "original")):
        result = arena((players[a], players[b]), pairs=512, seed=12157000)
        result.update(candidate=digest(path), base=sha, driver=digest(Path(__file__)))
        (ROOT / f"repeat_{a}_{b}.json").write_text(json.dumps(result, allow_nan=False))
        print(a, b, result["score"], result["approx_ci95"], flush=True)


if __name__ == "__main__":
    main()
