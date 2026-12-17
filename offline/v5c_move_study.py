"""Replay selected roots and compare the best estimated pairs with and without a move."""

import argparse
import json
import numpy as np
import pikapro
import torch
from offline.v5c_actions import (
    OUT,
    SEEDS,
    ROOT,
    CHECKPOINT,
    Champion,
    settings,
    snapshot,
    select_roots,
    outcomes,
    one_turn,
    save_json,
    readiness,
)
from vgc.damage import to_id


@torch.no_grad()
def study(seed, move, omitted=False):
    c, data = settings(seed)
    root = ROOT / str(seed)
    champ = snapshot(root, "A", 0, c, "cpu")
    m = snapshot(root, "C", CHECKPOINT, c, "cpu")
    cases = select_roots(m, champ, data["test"], seed + 91000, 256)
    original = json.loads((OUT / f"{seed}_256_8_10.json").read_text())["rows"]
    names = pikapro.names("moves", "championsvgc")
    enc = m.encode_board(torch.from_numpy(np.stack([r.encode_rich(s) for r, s, *_ in cases]))).board
    moves = torch.stack([enc.active0_mvs, enc.active1_mvs], 1)
    branches = []
    rows = []
    for i, ((battle, side, wires, logp, _), row) in enumerate(zip(cases, original, strict=True)):
        assert wires == row["actions"] and side == row["side"] and battle.turn == row["turn"]
        np.testing.assert_allclose(logp, row["log_prob"], atol=1e-5)

        def describe(wire):
            result = []
            for slot, item in enumerate(wire.split(",")):
                parts = item.split()
                if parts[0] == "move":
                    mid = int(moves[i, slot, int(parts[1]) - 1])
                    assert 1 <= mid <= len(names)
                    result.append(names[mid - 1])
                else:
                    result.append(item.strip())
            return result

        choices = list(map(describe, wires))
        contains = [move in list(map(to_id, pair)) for pair in choices]
        if omitted:
            if any(contains):
                continue
            # Change exactly one slot in the policy choice. The partner keeps
            # its original action, target and Mega decision.
            baseline = list(map(str.strip, wires[0].split(",")))
            replacements = []
            for wire in sorted(map(str, battle.legal_choices(side))):
                parts = list(map(str.strip, wire.split(",")))
                if sum(a != b for a, b in zip(parts, baseline, strict=True)) != 1:
                    continue
                changes = describe(wire)
                if move in list(map(to_id, changes)):
                    replacements.append(wire)
            if replacements:
                wire = replacements[0]
                branches.append((battle, side, wire, wires[0], None))
                rows.append(
                    dict(
                        seed=seed,
                        index=i,
                        turn=battle.turn,
                        with_move=describe(wire),
                        without=choices[0],
                        wires=[wire, wires[0]],
                        legal_replacements=len(replacements),
                    )
                )
            continue
        if all(contains) or not any(contains):
            continue
        yes, no = [
            max((j for j, v in enumerate(contains) if v == flag), key=lambda j: row["value"][j])
            for flag in (True, False)
        ]
        branches.append((battle, side, wires[yes], wires[no], None))
        rows.append(
            dict(
                seed=seed,
                index=i,
                turn=battle.turn,
                with_move=choices[yes],
                without=choices[no],
                wires=[wires[yes], wires[no]],
                predicted=row["value"][yes] - row["value"][no],
                greedy_has_move=contains[0],
            )
        )
    if branches and omitted:
        # The scorer expects four entries. Include each pair twice to check
        # that the scorer uses the same reply and randomness across actions.
        pairs = [(battle, side, [yes, no, yes, no]) for battle, side, yes, no, _ in branches]
        estimates = one_turn(m, Champion(champ).eval(), pairs, 8, seed + 97000)
        np.testing.assert_allclose(estimates[:, :, :2], estimates[:, :, 2:], atol=1e-5)
        for row, values in zip(rows, estimates.mean(1), strict=True):
            row["predicted"] = float(values[0] - values[1])
    if branches:
        values = outcomes(
            Champion(champ).eval(),
            branches,
            32 if omitted else 64,
            seed + (96000 if omitted else 95000),
            batch=96,
        )
        for row, pair in zip(rows, values, strict=True):
            row["scores"] = pair.mean(0).tolist()
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("move")
    parser.add_argument("--omitted", action="store_true")
    args = parser.parse_args()
    move = to_id(args.move)
    torch.set_num_threads(1)
    readiness()
    rows = [r for s in SEEDS for r in study(s, move, args.omitted)]
    tag = "omitted" if args.omitted else "study"
    save_json(OUT / f"{tag}_{move}.json", rows)
    print(len(rows))
