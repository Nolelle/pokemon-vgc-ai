"""Public, per-seat v4 self-play trajectories for the offline history experiment.

Run as a module. Save each visible log prefix as a delta, never reconstruct a decision
from the end-of-game log. Opposing seats have separate trackers downstream.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pikapro
import torch

from offline.evaluate_md_waves import CHAMP, digest
from vgc.action_gate import enforce_action_gate_for_cli
from vgc.battle_state_gate import enforce_battle_state_gate_for_cli
from vgc.damage import to_id
from vgc.data import canonical_species_id, load_species
from vgc.mechanics_gate import enforce_mechanics_gate_for_cli
from vgc.rl.rust_policy import load_rust_policy
from vgc.rl.rust_search import _choice_str_from_slots, _factored_mask_for_battle

MANIFEST = Path("data/selfplay/v4g_regmd_weighted_manifest.json")
ROOT = Path("runs/roadmap_dec12/v5")


def readiness():
    for gate in (
        enforce_mechanics_gate_for_cli,
        enforce_battle_state_gate_for_cli,
        enforce_action_gate_for_cli,
    ):
        gate("v5 offline self-play")


def roster(team):
    members = [
        canonical_species_id(to_id(p[1] or p[0]))
        for p in (mon.split("|") for mon in team.split("]"))
    ]
    return tuple(sorted(to_id(load_species().get(s, {}).get("baseSpecies", s)) for s in members))


def pools():
    out = {"train": [], "test": []}
    for row in json.loads(MANIFEST.read_text()):
        packed = (MANIFEST.parent / row["file"]).read_text().strip()
        key = hashlib.sha256("|".join(roster(packed)).encode()).hexdigest()
        out["test" if int(key, 16) % 8 == 0 else "train"].append((packed, row["weight"]))
    return out


def sample(logits, mask):
    if not mask.any(dim=1).all():
        raise ValueError("Empty choice mask")
    lp = logits.masked_fill(~mask, -torch.inf).log_softmax(1)
    idx = torch.multinomial(lp.exp(), 1)
    return idx[:, 0], lp.gather(1, idx)[:, 0]


@torch.no_grad()
def rollout(policy, pool, count, seed):
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    teams, weights = zip(*pool, strict=True)
    probs = np.array(weights, dtype=float) / sum(weights)
    games = []
    for _ in range(count):
        a, b = rng.choice(len(teams), 2, replace=False, p=probs)
        games.append(
            pikapro.Battle(
                "championsvgc",
                [teams[a], teams[b]],
                seed=rng.integers(1, 65536, 4).tolist(),
                players=["p1", "p2"],
                log=True,
            )
        )
    space = games[0].space
    prev = torch.from_numpy(np.stack([b.encode_rich(s) for b in games for s in range(2)]))
    preview = policy.preview_logits(policy.encode_board(prev))
    orders = torch.multinomial(preview.softmax(1), 1).reshape(-1, 2)
    for battle, pair in zip(games, orders, strict=True):
        for side, order in enumerate(pair):
            battle.submit(side, str(space.decode(space.joint_size + int(order))))
    seen = {}
    rows = []
    for _ in range(100):
        jobs = []
        for g, b in enumerate(games):
            if b.over:
                continue
            for s in range(2):
                if b.request_kind(s) == "wait":
                    continue
                obs = b.encode_rich(s)
                mask, ms, mapping = _factored_mask_for_battle(b, s, space, obs)
                lines = b.log(f"p{s + 1}")
                prior = seen.get((g, s), [])
                if lines[: len(prior)] != prior:
                    raise ValueError("Battle log rewrote a prefix")
                seen[g, s] = lines
                jobs.append((g, s, obs, mask, ms, mapping, "\n".join(lines[len(prior) :])))
        if not jobs:
            break
        enc = policy.encode_board(torch.from_numpy(np.stack([j[2] for j in jobs])))
        v = policy.value_from_context(enc.context)[0]
        masks = np.stack([j[3] for j in jobs])
        m0 = torch.from_numpy(masks[:, : space.slot_size])
        a0, lp0 = sample(policy.slot0_logits(enc), m0)
        m1 = torch.from_numpy(
            space.pair_mask(masks, np.array([j[4] for j in jobs], dtype=np.uint8), a0.numpy())
        )
        a1, lp1 = sample(policy.slot1_logits(enc, a0), m1)
        for i, (g, s, obs, _, _, mapping, lines) in enumerate(jobs):
            b = games[g]
            a = (int(a0[i]), int(a1[i]))
            wire = _choice_str_from_slots(*a, space, mapping)
            rows.append(
                dict(
                    game=g,
                    side=s,
                    turn=b.turn,
                    obs=obs,
                    lines=lines,
                    masks=np.stack((m0[i].numpy(), m1[i].numpy())),
                    actions=a,
                    old_lp=float(lp0[i] + lp1[i]),
                    value=float(v[i]),
                )
            )
            b.submit(s, wire)
    if not all(b.over for b in games):
        raise ValueError("Unfinished games")
    for r in rows:
        winner = games[r["game"]].winner
        r["target"] = 0 if winner is None else 1 if winner == r["side"] else -1
    return {k: np.asarray([r[k] for r in rows]) for k in rows[0]}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=ROOT)
    p.add_argument("--train", type=int, default=128, help="Number of batches")
    p.add_argument("--test", type=int, default=16)
    p.add_argument("--batch", type=int, default=64)
    args = p.parse_args()
    readiness()
    torch.set_num_threads(1)
    model = load_rust_policy(CHAMP)
    data = pools()
    info = dict(
        model=digest(CHAMP),
        manifest=digest(MANIFEST),
        source=digest(Path(__file__)),
        pools={
            k: hashlib.sha256(json.dumps(pool).encode()).hexdigest() for k, pool in data.items()
        },
        batch=args.batch,
        train=args.train,
        test=args.test,
    )
    args.out.mkdir(parents=True, exist_ok=True)
    meta = args.out / "rollouts.json"
    if meta.exists() and json.loads(meta.read_text()) != info:
        raise ValueError("Rollout settings changed")
    meta.write_text(json.dumps(info, indent=2))
    for label, pool in data.items():
        for n in range(getattr(args, label)):
            path = args.out / f"{label}_{n:04}.npz"
            if path.exists():
                continue
            seed = 12120000 + 2 * n + int(label == "test")
            rows = rollout(model, pool, args.batch, seed)
            tmp = path.with_suffix(".tmp.npz")
            np.savez_compressed(tmp, **rows)
            tmp.replace(path)
            print(label, n + 1, len(rows["game"]), flush=True)


if __name__ == "__main__":
    main()
