"""Fixed-preview development comparison and within-model order ablation."""

import argparse
import json
from pathlib import Path

import torch

from offline.arena_v51 import arena
from offline.evaluate_md_waves import CHAMP, digest
from selfplay.train_v53 import ARMS, ROOT, build, restore, spec
from selfplay.v53_rollout import collect
from selfplay.v5_rollouts import pools, readiness
from vgc.rl.public_history import V5_OBS_SIZE


class EraseOrder:
    def __init__(self, model):
        self.model = model
        self.slot0_logits = model.slot0_logits
        self.slot1_logits = model.slot1_logits

    def encode_board(self, obs):
        x = obs.clone()
        x[:, V5_OBS_SIZE:] = 0
        return self.model.encode_board(x)


@torch.no_grad()
def diagnose(model, champion, pool):
    r, _ = collect(champion, pool, 256, 12185000, "cpu")
    obs = r["obs"]
    evidence = obs[:, V5_OBS_SIZE:].reshape(-1, 2, 2, 3, 2)
    prior = evidence[:, :, :, 0].ne(0).any(-1)
    known = evidence.flatten(1).ne(0).any(1)
    labels = r["labels"]
    valid = (labels >= 0) & (r["side"] == 0)[:, None, None]
    results = {}
    probs = []
    for name, player in [("full", model), ("erased", EraseOrder(model))]:
        e = player.encode_board(obs)
        scores = torch.stack(
            [player.slot0_logits(e), player.slot1_logits(e, r["actions"][:, 0])], 1
        )
        probs.append(scores.masked_fill(~r["masks"], -torch.inf).softmax(-1))
        predicted = model.order_logits(e)
        correct = ((predicted > 0) == labels.bool()).float()
        results[name] = {}
        for key, mask in [("prior", valid & prior), ("other", valid & ~prior)]:
            results[name][key] = dict(n=int(mask.sum()), accuracy=correct[mask].mean().item())
        reply = r["opponent"]
        ok = reply >= 0
        counts = torch.bincount(
            3 * reply[ok] + model.opponent_logits(e).argmax(-1)[ok], minlength=9
        ).reshape(3, 3)
        results[name]["reply_actual_by_predicted"] = counts.tolist()
    changed = (probs[0].argmax(-1) != probs[1].argmax(-1)).any(1)
    distance = (probs[0] - probs[1]).abs().sum(-1) / 2
    assert not changed[~known].any()
    results.update(
        rows=len(obs),
        evidence_rows=int(known.sum()),
        changed=int(changed.sum()),
        mean_slot_probability_shift=distance[known].mean().item(),
    )
    return results


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--games", type=int, choices=(10000, 50000, 100000), default=100000)
    p.add_argument("--pairs", type=int, default=1024)
    args = p.parse_args()
    torch.set_num_threads(1)
    readiness()
    data = pools()
    config = spec(data, "mps")
    folder = args.root / f"evaluation_{args.games}_{args.pairs}"
    folder.mkdir(exist_ok=True)
    players = {"champ": build("v4", "cpu")[0]}
    ids = {"champ": digest(CHAMP)}
    initial = set()
    for arm in ARMS:
        path = args.root / arm / f"policy_{args.games}.pt"
        if not path.is_file():
            raise FileNotFoundError(path)
        model, _, history = restore(path, arm, config, "cpu")
        if (
            history[-1]["games"] != args.games
            or sum(h["steps"] for h in history) != args.games // 25
        ):
            raise ValueError("Training budget mismatch")
        initial.add(history[0]["first_actions"])
        players[arm] = model
        ids[arm] = digest(path)
    if len(initial) != 1:
        raise ValueError("Initial action mismatch")
    players["erased"] = EraseOrder(players["v53"])
    report = dict(
        checkpoints=ids,
        source=digest(Path(__file__)),
        spec=config,
        diagnostic=diagnose(players["v53"], players["champ"], data["test"]),
    )
    print(report["diagnostic"], flush=True)
    seed = 12186000 + args.games
    for a, b, offset in [
        ("v53", "v4", 0),
        ("v53", "champ", 0),
        ("v4", "champ", 0),
        ("v53", "erased", 0),
        ("v53", "v4", 1),
    ]:
        key = f"{a}_vs_{b}_{offset}"
        result = arena([players[a], players[b]], pairs=args.pairs, seed=seed + offset)
        (folder / f"{key}.json").write_text(json.dumps(result))
        result.pop("results")
        report[key] = result
        print(key, result["score"], result["approx_ci95"], flush=True)
    (folder / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
