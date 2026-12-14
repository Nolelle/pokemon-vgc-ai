"""Paired terminal audit of order-sensitive V5.3 decisions on development teams."""

import csv
import json
from pathlib import Path
from collections import defaultdict

import numpy as np
import pikapro
import torch

from offline.evaluate_v53 import EraseOrder
from offline.evaluate_md_waves import digest
from offline.v52_continue import outcomes
from offline.v52_replay import _replay_choice
from selfplay.order_rollouts import _forced_pairs, _projected_log
from selfplay.train_v53 import ROOT, build, restore, spec
from selfplay.v53_rollout import collect
from selfplay.v5_rollouts import pools, readiness
from vgc.rl.context_order import ContextOrder
from vgc.rl.public_history import V5_OBS_SIZE
from vgc.rl.rust_policy import RICH_OBS_SIZE
from vgc.rl.rust_search import _choice_str_from_slots, _factored_mask_for_battle


class Champion(torch.nn.Module):
    """Use the same rich-only champion as the original trajectory on both branches."""

    def __init__(self, champion):
        super().__init__()
        self.base = champion.base

    def encode_board(self, obs):
        return self.base.encode_board(obs[:, :RICH_OBS_SIZE])


def replay(pool, seed, r, preview, selected):
    rng = np.random.default_rng(seed)
    teams, weights = zip(*pool, strict=True)
    games = []
    for orders in preview["actions"].reshape(-1, 2):
        a, b = rng.choice(len(teams), 2, replace=False, p=np.array(weights) / sum(weights))
        game = pikapro.Battle(
            "championsvgc",
            [teams[a], teams[b]],
            seed=rng.integers(1, 65536, 4).tolist(),
            players=["p1", "p2"],
            log=True,
        )
        for side, order in enumerate(orders):
            game.submit(side, str(game.space.decode(game.space.joint_size + int(order))))
        games.append(game)
    tracks = defaultdict(ContextOrder)
    logs = defaultdict(list)
    roots = {}
    i = 0
    while not all(g.over for g in games):
        start = i
        for g, game in enumerate(games):
            if game.over:
                continue
            wires = {}
            rows = {}
            for side in (0, 1):
                kind = game.request_kind(side)
                key = g, side
                old = logs[key]
                lines = _projected_log(game, side, old)
                tracks[key].observe(lines[len(old) :])
                logs[key] = lines
                if kind == "wait":
                    continue
                rich = game.encode_rich(side)
                if (int(r["game"][i]), int(r["side"][i])) != key or not np.array_equal(
                    tracks[key].encode(rich, side), r["obs"][i].numpy()
                ):
                    raise ValueError(f"Replay drift at row {i}")
                wires[side], _ = _replay_choice(
                    game,
                    side,
                    game.space,
                    kind,
                    rich,
                    r["actions"][i].tolist(),
                    r["masks"][i].numpy(),
                )
                rows[side] = i
                i += 1
            for s, row in rows.items():
                if row in selected:
                    roots[row] = game.fork(), s, wires.get(1 - s)
            for s, w in wires.items():
                game.submit(s, w)
        if i == start:
            raise ValueError("Replay stalled")
    if i != len(r["obs"]) or set(roots) != selected:
        raise ValueError("Incomplete replay")
    return roots


def pair(game, side, first, logits):
    sp = game.space
    mask, minimum, mapping = _factored_mask_for_battle(game, side, sp, game.encode_rich(side))
    if game.request_kind(side) == "force_switch":
        legal = _forced_pairs(game, side, sp, mask, mapping)[first]
    else:
        legal = sp.pair_mask(mask[None], np.array([minimum], dtype=np.uint8), np.array([first]))[0]
    if not legal.any():
        raise ValueError("Missing legal second action")
    second = int(logits.masked_fill(~torch.from_numpy(legal), -torch.inf).argmax())
    return _choice_str_from_slots(first, second, sp, mapping)


@torch.no_grad()
def prepare(model, champ, pool, seed):
    r, pv = collect(champ, pool, 256, seed, "cpu")
    obs = r["obs"]
    tops, seconds, margins = [], [], []
    for player in (model, EraseOrder(model)):
        enc = player.encode_board(obs)
        scores = torch.stack(
            [player.slot0_logits(enc), player.slot1_logits(enc, r["actions"][:, 0])], 1
        )
        probs = scores.masked_fill(~r["masks"], -torch.inf).softmax(-1)
        top = probs.argmax(-1)
        tops.append(top)
        two = probs.topk(2, dim=-1).values
        margins.append(two[:, :, 0] - two[:, :, 1])
        seconds.append(player.slot1_logits(enc, top[:, 0]))
    changed = tops[0] != tops[1]
    ids = changed.any(1).nonzero().flatten().tolist()
    known = obs[:, V5_OBS_SIZE:].ne(0).any(1)
    if seed == 12185000 and (len(obs), int(known.sum()), len(ids)) != (4851, 2592, 143):
        raise ValueError("Original diagnostic did not reproduce")
    roots = replay(pool, seed, r, pv, set(ids))
    rows, cases = [], []
    for i in ids:
        game, s, reply = roots[i]
        first = bool(changed[i, 0])
        greedy = [
            pair(game, s, int(top[i, 0]), sec[i]) for top, sec in zip(tops, seconds, strict=True)
        ]
        wires = greedy
        if not first:
            wires = [
                _replay_choice(
                    game,
                    s,
                    game.space,
                    game.request_kind(s),
                    game.encode_rich(s),
                    [int(r["actions"][i, 0]), int(top[i, 1])],
                    r["masks"][i].numpy(),
                )[0]
                for top in tops
            ]
        if wires[0] == wires[1]:
            raise ValueError("Equivalent candidate choices")
        prior = obs[i, V5_OBS_SIZE:].reshape(2, 2, 3, 2)[:, :, 0].ne(0)
        rows.append(
            dict(
                row=i,
                game=int(r["game"][i]),
                side=s,
                turn=game.turn,
                kind=game.request_kind(s),
                slot="both" if changed[i].all() else "first" if first else "second",
                prior=bool(prior.any()),
                full=wires[0],
                erased=wires[1],
                reply=reply,
                greedy_full=greedy[0],
                greedy_erased=greedy[1],
                greedy_same=greedy[0] == greedy[1],
                margin=float(margins[0][i, int(not first)]),
            )
        )
        cases.append((game, s, *wires, reply))
    return rows, cases


def summarize(rows, values):
    diff = values[:, :, 0] - values[:, :, 1]
    means = diff.mean(1).astype(float)
    games = np.array([r["game"] for r in rows])
    groups = {}
    for label, mask in dict(
        all=np.ones(len(rows), bool),
        first=np.array([r["slot"] != "second" for r in rows]),
        second=np.array([r["slot"] == "second" for r in rows]),
        prior=np.array([r["prior"] for r in rows]),
        other=np.array([not r["prior"] for r in rows]),
        same=np.array([r["greedy_same"] for r in rows]),
        different=np.array([not r["greedy_same"] for r in rows]),
    ).items():
        d = means[mask]
        ids = games[mask]
        n = len(np.unique(ids))
        if n < 2:
            continue
        residual = np.bincount(ids, weights=d - d.mean())
        half = 1.96 * np.linalg.norm(residual) * np.sqrt(n / (n - 1)) / len(d)
        groups[label] = dict(
            rows=len(d),
            games=n,
            delta=d.mean(),
            interval=[d.mean() - half, d.mean() + half],
            better=int((d > 0).sum()),
            worse=int((d < 0).sum()),
            equal=int((d == 0).sum()),
        )
    return groups


def main():
    torch.set_num_threads(1)
    readiness()
    data = pools()
    path = ROOT / "v53/policy_100000.pt"
    if (
        digest(path)
        != json.loads((ROOT / "evaluation_100000_1024/summary.json").read_text())["checkpoints"][
            "v53"
        ]
    ):
        raise ValueError("Wrong checkpoint")
    model, _, _ = restore(path, "v53", spec(data, "mps"), "cpu")
    champ = build("v4", "cpu")[0]
    actor = Champion(champ)
    for seed in [12185000, 12185001]:
        folder = ROOT / f"audit_{seed}"
        folder.mkdir(exist_ok=True)
        rows, cases = prepare(model, champ, data["test"], seed)
        plan = dict(
            seed=seed, repeats=32, checkpoint=digest(path), source=digest(Path(__file__)), rows=rows
        )
        (folder / "plan.json").write_text(json.dumps(plan, indent=2))
        print(seed, len(rows), sum(r["greedy_same"] for r in rows), flush=True)
        controls = [(b, s, a, a, None) for b, s, a, _, _ in cases[:8]]
        check = outcomes(actor, controls, 4, seed + 3000)
        np.testing.assert_array_equal(check[:, :, 0], check[:, :, 1])
        reports = {}
        for name, group in [
            ("sampled", [(b, s, a, c, None) for b, s, a, c, _ in cases]),
            ("recorded", cases),
        ]:
            scores = outcomes(actor, group, 32, seed + 2000)
            if not np.isin(scores, [0, 0.5, 1]).all():
                raise ValueError("Invalid terminal results")
            np.save(folder / f"{name}.npy", scores)
            reports[name] = summarize(rows, scores)
            for row, points in zip(rows, scores, strict=True):
                row[name + "_full"], row[name + "_erased"] = points.mean(0).tolist()
                row[name + "_delta"] = row[name + "_full"] - row[name + "_erased"]
            print(name, reports[name]["all"], flush=True)
        (folder / "summary.json").write_text(json.dumps(reports, indent=2))
        with (folder / "choices.csv").open("w") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
