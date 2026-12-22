"""Measure imitation on the independent decision comparison, without model updates."""

import json
import numpy as np
import torch
from offline import v5_final_search as study
from offline.v52_audit import interval
from selfplay.v5_combined_teacher import OUT, setup, mid, t, data


def loss(policy, targets):
    obs = torch.from_numpy(np.stack([r["obs"] for r in targets]))
    encoded = policy.encode_board(obs)
    masks = torch.from_numpy(np.stack([r["mask0"] for r in targets]))
    first = policy.slot0_logits(encoded).masked_fill(~masks, -torch.inf).log_softmax(1)
    index = torch.arange(len(targets)).repeat_interleave(
        torch.tensor([len(r["pairs"]) for r in targets])
    )
    pairs = torch.from_numpy(np.concatenate([r["pairs"] for r in targets]))
    mask = torch.from_numpy(np.concatenate([r["mask1"] for r in targets]))
    second = (
        policy.slot1_logits(encoded.index(index), pairs[:, 0])
        .masked_fill(~mask, -torch.inf)
        .log_softmax(1)
    )
    weights = torch.from_numpy(np.concatenate([r["probabilities"] for r in targets]))
    joint = first[index, pairs[:, 0]] + second[torch.arange(len(pairs)), pairs[:, 1]]
    if not torch.isfinite(joint).all():
        raise ValueError("Illegal target")
    return torch.zeros(len(targets)).index_add(0, index, -weights * joint).tolist()


@torch.no_grad()
def main():
    setup()
    _, pool = t.load_pools()
    team = mid.TEAM.read_text().strip()
    targets = []
    rosters = []
    with mid.ReplicaRustWorker() as worker:
        for seed in study.SEEDS:
            for i in range(4):
                path = study.OUT / str(seed) / str(i) / "roots.json"
                for row in json.loads(path.read_text())["rows"]:
                    game = study.scale.replay(worker, row, pool, team)
                    try:
                        side = row["side"]
                        record = row["searches"]["10xblend"]
                        prob = record["mapped"]
                        targets.append(
                            data.joint_target(
                                game,
                                side,
                                *game.observation(side),
                                list(prob),
                                np.array(list(prob.values())),
                                record["value"],
                            )
                        )
                        rosters.append(tuple(row["roster"]))
                    finally:
                        game.close()
    if len(rosters) != 1536:
        raise ValueError("Missing positions")
    losses = {}
    for name in ("parent", "control", "student"):
        path = mid.CHECKPOINT if name == "parent" else OUT / f"{name}.pt"
        policy = t.load_live_rust_policy(path, device="cpu", auto_expand_dex=False).eval()
        losses[name] = np.array(
            [x for i in range(0, len(targets), 64) for x in loss(policy, targets[i : i + 64])]
        )
    result = dict(
        mean={k: float(v.mean()) for k, v in losses.items()},
        improvement={
            k: interval(losses[k] - losses["student"], rosters) for k in ("parent", "control")
        },
    )
    t.save_json(OUT / "transfer.json", result)
    print(result)


if __name__ == "__main__":
    main()
