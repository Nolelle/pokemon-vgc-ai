"""Create a readable record for every directed V5.1 move comparison."""

import csv
import json

import numpy as np
import pikapro
import torch

from offline.v52_audit import OLD, ROOT, archived, load, readiness
from offline.v52_replay import replay


def describe(record, key, request):
    slot = record["slot"]
    command = record[key].split(", ")[slot].split()
    if command[0] == "switch":
        return (
            "Switch to "
            + request["side"]["pokemon"][int(command[1]) - 1]["ident"].split(": ", 1)[-1]
        )
    if command[0] != "move":
        return " ".join(command)
    move = record["moves"][slot][int(command[1]) - 1]
    if not move:
        raise ValueError("Missing move ID")
    name = pikapro.names("moves", "championsvgc")[move - 1]
    target = {"1": "foe 1", "2": "foe 2", "-1": "own 1", "-2": "own 2"}
    return " ".join([name] + [target.get(token, token) for token in command[2:]])


def main():
    readiness()
    torch.set_num_threads(1)
    model, sha = load(OLD, "C", 8192)
    fixed, fresh = [json.loads((ROOT / f"audit_32_{i}.json").read_text()) for i in (0, 1)]
    if fixed["base"] != sha or fresh["base"] != sha:
        raise ValueError("Wrong base model")
    output = []
    for k in range(16):
        rows = [
            (a, b)
            for a, b in zip(fixed["records"], fresh["records"], strict=True)
            if a["batch"] == k
        ]
        states = replay(model, "dev", k, archived("dev", k), [a["row"] for a, _ in rows])
        for a, b in rows:
            if any(a[key] != b[key] for key in a if key not in ("scores", "gain")):
                raise ValueError("Position mismatch")
            battle, side, _, _ = states[a["row"]]
            req = json.loads(battle.request_json(side))
            mon = req["side"]["pokemon"][a["slot"]]["ident"].split(": ", 1)[-1]
            entry = dict(
                batch=k,
                game=a["game"],
                row=a["row"],
                turn=a["turn"],
                seat=side + 1,
                fits=" / ".join(map(str, a["fits"])),
                actor=mon,
                with_history=describe(a, "history", req),
                erased=describe(a, "erased", req),
                partner_action=a["history"].split(", ")[1 - a["slot"]],
            )
            for key, r in (("recorded", a), ("sampled", b)):
                first, second = np.array(r["scores"]).sum(0)
                entry[key + "_history_points_of_32"] = first
                entry[key + "_erased_points_of_32"] = second
                entry[key + "_gain_pp"] = 100 * r["gain"]
            output.append(entry)
    output.sort(key=lambda row: -abs(row["sampled_gain_pp"]))
    with (ROOT / "changed_choices.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(output[0]))
        writer.writeheader()
        writer.writerows(output)
    print(len(output), "comparisons")


if __name__ == "__main__":
    main()
