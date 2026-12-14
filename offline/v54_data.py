"""Generate common-random-number terminal targets for four complete doubles choices."""

import json
from pathlib import Path

import numpy as np
import torch

from offline.evaluate_md_waves import digest
from offline.v52_continue import outcomes
from offline.v53_audit import Champion, replay
from selfplay.train_v53 import ROOT as OLD, build, restore, spec
from selfplay.v53_rollout import collect
from selfplay.v5_rollouts import pools, readiness, roster
from vgc.rl.rust_search import _choice_str_from_slots, _factored_mask_for_battle

ROOT = Path("runs/v54_mac")
BASE = OLD / "v53/policy_100000.pt"
SPLITS = {"train": range(8), "dev1": range(8, 10), "dev2": range(10, 12)}


def load():
    readiness()
    data = pools()
    if {roster(t) for t, _ in data["train"]} & {roster(t) for t, _ in data["test"]}:
        raise ValueError("Roster overlap")
    if (
        digest(BASE)
        != json.loads((OLD / "evaluation_100000_1024/summary.json").read_text())["checkpoints"][
            "v53"
        ]
    ):
        raise ValueError("Wrong V5.3")
    model, _, _ = restore(BASE, "v53", spec(data, "mps"), "cpu")
    return model, build("v4", "cpu")[0], data


@torch.no_grad()
def select(model, champ, pool, seed):
    r, pv = collect(champ, pool, 160, seed, "cpu")
    eligible = (r["masks"].sum(-1) >= 2).all(1) & (r["opponent"] >= 0).all(1)
    ids = eligible.nonzero().flatten()
    roots = replay(pool, seed, r, pv, set(ids.tolist()))
    obs = r["obs"][ids]
    enc = model.encode_board(obs)
    first = (
        model.slot0_logits(enc)
        .masked_fill(~r["masks"][ids, 0], -torch.inf)
        .argsort(dim=1, descending=True, stable=True)[:, :2]
    )
    second = torch.stack([model.slot1_logits(enc, f) for f in first.T], 1)
    seen = set()
    rows = []
    cases = []
    for j in np.random.default_rng(seed + 100).permutation(len(ids)):
        i = int(ids[j])
        game = int(r["game"][i])
        if game in seen:
            continue
        battle, s, reply = roots[i]
        sp = battle.space
        if battle.request_kind(s) != "move" or reply is None:
            raise ValueError("Expected two simultaneous choices")
        mask, mn, mapping = _factored_mask_for_battle(battle, s, sp, battle.encode_rich(s))
        a = first[j].numpy()
        legal = sp.pair_mask(np.repeat(mask[None], 2, axis=0), np.full(2, mn, dtype=np.uint8), a)
        if min(legal.sum(1)) < 2:
            continue
        b = (
            second[j]
            .masked_fill(~torch.from_numpy(legal), -torch.inf)
            .argsort(dim=1, descending=True, stable=True)[:, :2]
        )
        actions = [[int(x), int(y)] for x, ys in zip(a, b, strict=True) for y in ys]
        wires = [_choice_str_from_slots(x, y, sp, mapping) for x, y in actions]
        if len(set(wires)) != 4 or not set(wires) <= {str(w) for w in battle.legal_choices(s)}:
            raise ValueError(f"Illegal or repeated pair {wires}")
        rows.append(dict(game=game, row=i, turn=battle.turn, side=s, actions=actions, wires=wires))
        cases.append((battle, s, wires))
        seen.add(game)
        if len(rows) == 128:
            break
    if len(rows) != 128:
        raise ValueError(f"Only {len(rows)} eligible games")
    return r["obs"][[row["row"] for row in rows]], rows, cases


def main():
    torch.set_num_threads(1)
    model, champ, data = load()
    actor = Champion(champ)
    ROOT.mkdir(exist_ok=True)
    for split, indices in SPLITS.items():
        for i in indices:
            seed = 12190000 + i
            repeats = 8 if split == "train" else 16
            path = ROOT / f"{i}.pt"
            config = dict(
                split=split,
                seed=seed,
                repeats=repeats,
                checkpoint=digest(BASE),
                sources={
                    p: digest(Path(p))
                    for p in (
                        "offline/v54_data.py",
                        "offline/v52_continue.py",
                        "offline/v53_audit.py",
                    )
                },
            )
            if path.exists():
                if torch.load(path, weights_only=True)["config"] != config:
                    raise ValueError("Incompatible data")
                continue
            obs, rows, cases = select(
                model, champ, data["train" if split == "train" else "test"], seed
            )
            print(split, i, "positions ready", flush=True)

            def run(a, b, subset):
                return outcomes(
                    actor,
                    [(root, s, w[a], w[b], None) for root, s, w in subset],
                    repeats,
                    seed + 1000,
                )

            if i == 0:
                pilot = run(0, 1, cases[:8])
                control = run(2, 0, cases[:8])
                np.testing.assert_array_equal(pilot[:, :, 0], control[:, :, 1])
            scores = np.concatenate([run(0, 1, cases), run(2, 3, cases)], axis=2)
            if not np.isin(scores, [0, 0.5, 1]).all():
                raise ValueError("Invalid scores")
            tmp = path.with_suffix(".tmp")
            torch.save(
                dict(config=config, obs=obs, rows=rows, scores=torch.from_numpy(scores)), tmp
            )
            tmp.replace(path)
            print(split, i, "saved", flush=True)


if __name__ == "__main__":
    main()
