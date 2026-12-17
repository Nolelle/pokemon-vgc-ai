"""Resolve candidate wires into named attacks and measure Tailwind coverage."""

import json
from concurrent.futures import ProcessPoolExecutor

import torch

from offline.v5c_actions import CHECKPOINT, OUT, ROOT, SEEDS, select_roots
from selfplay.train_v5_extended import digest, save_json, settings, snapshot
from selfplay.v5_rollouts import readiness


def action_labels(wire, moves):
    labels = []
    for slot, action in enumerate(wire.split(", ")):
        words = action.split()
        if words[0] == "move":
            labels.append(moves[slot][int(words[1]) - 1]["id"])
        else:
            labels.append(action)
    return labels


@torch.no_grad()
def examples(seed):
    torch.set_num_threads(1)
    readiness()
    root = ROOT / str(seed)
    config, data = settings(seed)
    path = OUT / f"{seed}_256_8_10.json"
    saved = json.loads(path.read_text())
    if config != json.loads((root / "plan.json").read_text()) or saved["identity"][
        "checkpoint"
    ] != digest(root / "C" / f"policy_{CHECKPOINT}.pt"):
        raise ValueError("Checkpoint inputs changed")
    model = snapshot(root, "C", CHECKPOINT, config, "cpu")
    champion = snapshot(root, "A", 0, config, "cpu")
    cases = select_roots(model, champion, data["test"], seed + 91000, 256)
    matches = []
    for row, (battle, side, wires, log_prob, _matchup) in zip(saved["rows"], cases, strict=True):
        if (row["turn"], row["side"], row["actions"], row["log_prob"]) != (
            battle.turn,
            side,
            wires,
            log_prob,
        ):
            raise ValueError("Root replay drift")
        request = json.loads(battle.request_json(side))
        moves = [a["moves"] if a else [] for a in request["active"]]
        has_tailwind = any(
            m["id"] == "tailwind" and not m.get("disabled") for ls in moves for m in ls
        )
        if not has_tailwind:
            continue
        labels = [action_labels(w, moves) for w in wires]
        has_legal = any(
            "tailwind" in action_labels(str(wire), moves) for wire in battle.legal_choices(side)
        )
        if not has_legal:
            continue
        selected = max(range(len(wires)), key=row["value"].__getitem__)
        matches.append(
            dict(
                matchup=row["matchup"],
                turn=battle.turn,
                side=side,
                candidates=labels,
                terminal=[sum(x) / len(x) for x in zip(*row["terminal"], strict=True)],
                value=row["value"],
                picked=selected,
            )
        )
    return matches


if __name__ == "__main__":
    with ProcessPoolExecutor(max_workers=2) as pool:
        rows = list(pool.map(examples, SEEDS))
    save_json(OUT / "tailwind_examples.json", rows)
