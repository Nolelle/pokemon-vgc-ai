"""Short trials: does practising with our own ranked team, against ladder teams, help?

Continues V5 C from its 1.5M checkpoint and optimizer. Arms share the update rule, league mix,
seeds and game count. Only the teams on the board differ.
  normal  both seats draw from the original practice pool
  own     our ranked team in one seat, the original pool in the other
  rival   the learner holds the other team and only ever faces a frozen model with our team
  spar    continues "own", with rivals in place of the two oldest league opponents
  stay    continues "own" unchanged (the control for spar)
  steady  "own" with 2.5 times the games behind each update, and as many fewer updates
  ladder  our ranked team in one seat, teams rebuilt from public ladder games in the other
A trial never changes the champion or any default. Resume by repeating the command.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time
from types import SimpleNamespace

import numpy as np
import pikapro
import torch

from selfplay import v5_league_rollout, v53_rollout
from selfplay.train_v5_campaign import MIX, atomic, readiness
from selfplay.train_v5_extended import make
from selfplay.train_v5_history_rate import CONTROL, optimizer
from selfplay.train_v53 import update
from selfplay.v5_teacher import save_json

ROOT = Path("runs/trial_practice")
PARENT = Path("runs/v5_extended/12600000/C/latest.pt")
OWN = Path("teams/md_ladder_01.packed.txt")
ARMS = ("normal", "own", "ladder", "rival", "spar", "stay", "steady")
OURS = ROOT / "own_92000000/latest.pt"  # the frozen own-team model rivals train against
RIVAL = ROOT / "rival_94000000/policy_40000.pt"
BATCH = 200
EVERY = 10_000


class Seating:
    """Stands in for pikapro.Battle: replaces the drawn teams with (ours, an opponent's)."""

    def __init__(self, own, rows, seed, learner=0):
        self.own, self.rng, self.count = own, np.random.default_rng(seed), learner
        self.teams = [t for t, _ in rows]
        w = np.array([w for _, w in rows], float)
        self.p = w / w.sum()

    def __call__(self, format_id, teams, **kwargs):
        # The learner sits in seat (game % 2). Our team follows it, or its opponent if learner=1.
        seat = self.count % 2
        self.count += 1
        foe = self.teams[self.rng.choice(len(self.teams), p=self.p)]
        pair = [self.own, foe] if seat == 0 else [foe, self.own]
        return pikapro.Battle(format_id, pair, **kwargs)


def shim(battle):
    names = {k: getattr(pikapro, k) for k in dir(pikapro) if not k.startswith("__")}
    return SimpleNamespace(**{**names, "Battle": battle})


def collect(model, normal, rows, count, seed, device, opponent=None, learner=0):
    """The league collector, with our team seated when rows is given."""
    if rows is None:
        return v5_league_rollout.collect(model, normal, count, seed, device, opponent=opponent)
    fake = shim(Seating(OWN.read_text().strip(), rows, seed + 7, learner))
    saved = v5_league_rollout.pikapro, v53_rollout.pikapro
    v5_league_rollout.pikapro = v53_rollout.pikapro = fake
    try:
        return v5_league_rollout.collect(model, normal, count, seed, device, opponent=opponent)
    finally:
        v5_league_rollout.pikapro, v53_rollout.pikapro = saved


def pools_for(arm):
    normal = json.loads((CONTROL / "meta.json").read_text())["train"]
    ladder = json.loads((ROOT / "teams.json").read_text())["train"]
    rows = {
        "normal": None,
        **dict.fromkeys(("own", "rival", "spar", "stay", "steady"), normal),
        # Square root keeps common teams common without letting a few dominate.
        "ladder": [(r["team"], r["games"] ** 0.5) for r in ladder],
    }[arm]
    return normal, rows


def load(path, device, seed=12600000):
    state = torch.load(path, map_location="cpu", weights_only=True)
    arm = state.get("arm")
    model = make(arm if arm in ("A", "B", "C", "D") else "C", device, seed)
    model.load_state_dict(state["model"])
    return model, state


def main():
    p = argparse.ArgumentParser()
    p.add_argument("arm", choices=ARMS)
    p.add_argument("--games", type=int, default=40_000)
    p.add_argument("--seed", type=int, default=91000000)
    p.add_argument("--device", default="mps")
    args = p.parse_args()
    torch.set_num_threads(1)
    readiness()
    folder = ROOT / f"{args.arm}_{args.seed}"
    folder.mkdir(parents=True, exist_ok=True)
    normal, rows = pools_for(args.arm)
    latest = folder / "latest.pt"
    origin = OURS if args.arm in ("spar", "stay") else PARENT
    model, state = load(latest if latest.exists() else origin, args.device)
    opt = optimizer(model)
    opt.load_state_dict(state["optimizer"])
    history = state["history"] if latest.exists() else []
    parent = load(PARENT, args.device)[0].requires_grad_(False)
    champion = make("C", args.device, 12600000).requires_grad_(False)
    recent = load(origin, args.device)[0].requires_grad_(False)
    target = load(OURS, args.device)[0].requires_grad_(False) if args.arm == "rival" else None
    if args.arm == "spar":
        champion = parent = load(RIVAL, args.device)[0].requires_grad_(False)
    size = 500 if args.arm == "steady" else BATCH  # 1,000 needs 14 GB per run
    done = len(history) * size
    if done >= EVERY:
        recent = load(folder / f"policy_{done // EVERY * EVERY}.pt", args.device)[0].requires_grad_(
            False
        )
    for i in range(len(history), args.games // size):
        start = time.monotonic()
        kind = MIX[i % len(MIX)]
        foe = {"self": None, "champion": champion, "historical": parent, "recent": recent}[kind]
        if target is not None:
            kind, foe = "target", target
        r, pv = collect(
            model,
            normal,
            rows,
            size,
            args.seed + i,
            args.device,
            opponent=foe,
            learner=int(args.arm == "rival"),
        )
        stats = update(model, opt, "v53", r, pv, args.seed + i, args.device)
        stats.update(games=(i + 1) * size, kind=kind, seconds=time.monotonic() - start)
        if kind != "self":
            stats["score"] = float((pv["target"].mean() + 1) / 2)
        history.append(stats)
        n = stats["games"]
        if n % EVERY == 0:
            state = dict(arm=args.arm, games=n, seed=args.seed, model=model.state_dict())
            atomic(state, folder / f"policy_{n}.pt")
            atomic(dict(**state, optimizer=opt.state_dict(), history=history), latest)
            save_json(folder / "metrics.json", history)
            recent = load(folder / f"policy_{n}.pt", args.device)[0].requires_grad_(False)
            pace = np.mean([h["seconds"] for h in history[-50:]])
            print(
                args.arm,
                n,
                f"{pace:.1f}s per batch",
                {
                    k: round(
                        float(np.mean([h["score"] for h in history[-50:] if h["kind"] == k])), 3
                    )
                    for k in ("champion", "historical", "recent")
                },
                flush=True,
            )


if __name__ == "__main__":
    main()
