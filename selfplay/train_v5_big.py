r"""Train V5 C from its 1.5M checkpoint, with CPU processes playing and helping the GPU learn.

    caffeinate -i .venv/bin/python -m selfplay.train_v5_big CONFIG --arm own --seed 95000000 \
        --games 500000 --mode afk

Every batch is played by the current weights. CONFIG (see configs/v5_big.json) names our team, the
frozen opponents and the repeating order in which opponents are met, so shares are counts in that
list. Reserved names: "self" (both seats learn) and "recent" (the learner's last checkpoint).
Other names map to a checkpoint path, or to null for V5 C as it was before any V5 training.

Arms with the same seed share everything except the teams on the board:
  own     our team in the learner's seat (alternating seats in self-play), the pool opposite
  normal  both seats draw from the pool
Repeat the command to resume. `--mode` may change between resumes: the games stay the same and
the learning differs only by rounding.
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

from selfplay.fast_policy import speed_up
from selfplay.flat_optimizer import Flat
from selfplay.parallel_rollout import ParallelCollector
from selfplay.shared_update import update
from selfplay.train_v5_campaign import atomic, readiness
from selfplay.train_v5_extended import make
from selfplay.train_v5_history_rate import optimizer
from selfplay.v5_teacher import save_json

ROOT = Path("runs/v5_big")
ARMS = ("own", "normal")
# (helper processes, niceness, GPU's share of learning). Measured in docs/training_speed.md.
MODES = {"daytime": (3, 10, 0.65), "afk": (5, 0, 0.55)}
BATCH = 200
EVERY = 10_000
MODEL_SEED = 12600000
RESERVED = ("self", "recent")


def build():
    return make("C", "cpu", MODEL_SEED)


def digest(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_config(path) -> dict:
    """Load a config and pin the content of every file it names."""
    c = json.loads(Path(path).read_text())
    if set(c) != {"start", "team", "pool", "opponents", "mix"}:
        raise ValueError(f"Unexpected config keys: {sorted(c)}")
    if clash := set(c["opponents"]) & set(RESERVED):
        raise ValueError(f"Reserved opponent names: {sorted(clash)}")
    if unknown := set(c["mix"]) - set(c["opponents"]) - set(RESERVED):
        raise ValueError(f"Opponents without a checkpoint: {sorted(unknown)}")
    if not c["mix"]:
        raise ValueError("The opponent mix is empty")
    files = [c["start"], c["team"], c["pool"], *filter(None, c["opponents"].values())]
    c["sha256"] = {f: digest(f) for f in files}
    return c


def load_policy(path):
    """Return a frozen CPU policy from a V5 C training checkpoint."""
    model = build()
    if path is not None:
        state = torch.load(path, map_location="cpu", weights_only=True)
        model.load_state_dict(state["model"])
    return model.requires_grad_(False)


def restore(model, opt, state) -> None:
    model.load_state_dict(state["model"])
    saved = state["optimizer"]
    # The saved groups would otherwise switch the faster fused step back off.
    groups = [{**g, "fused": True, "foreach": None} for g in saved["param_groups"]]
    opt.load_state_dict({**saved, "param_groups": groups})


def train(config, arm, seed, games, mode, device="mps", root=ROOT, every=EVERY) -> list[dict]:
    if games % every or every % BATCH:
        raise ValueError(f"Games must be a multiple of {every}")
    c = read_config(config)
    folder = Path(root) / f"{arm}_{seed}"
    folder.mkdir(parents=True, exist_ok=True)
    lock = (folder / "lock").open("w")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    identity = dict(config=c, arm=arm, seed=seed, every=every)
    latest = folder / "latest.pt"
    resuming = latest.exists()
    state = torch.load(latest if resuming else c["start"], map_location="cpu", weights_only=True)
    if resuming and any(state[k] != v for k, v in identity.items()):
        raise ValueError(f"{latest} was made with different settings")
    history = state["history"] if resuming else []
    model = speed_up(make("C", device, MODEL_SEED))
    opt = optimizer(model, fused=True)
    restore(model, opt, state)
    opt = Flat(model, opt)
    foes = {name: load_policy(path) for name, path in c["opponents"].items()}
    recent = folder / f"policy_{len(history) * BATCH}.pt" if resuming else c["start"]
    foes["recent"] = load_policy(recent)
    pool = json.loads(Path(c["pool"]).read_text())["train"]
    own = Path(c["team"]).read_text().strip() if arm == "own" else None
    workers, nice, share = MODES[mode]
    with ParallelCollector(build, pool, workers, nice=nice, own=own) as collector:
        for i in range(len(history), games // BATCH):
            start = time.monotonic()
            kind = c["mix"][i % len(c["mix"])]
            league = kind != "self"
            if league:
                collector.set_opponent(foes[kind])
            rows, preview = collector.collect(model, BATCH, seed + i, league=league)
            stats = update(model, opt, collector, rows, preview, seed + i, device, gpu_share=share)
            n = (i + 1) * BATCH
            stats.update(games=n, kind=kind, seconds=time.monotonic() - start)
            if league:
                stats["score"] = float((preview["target"].mean() + 1) / 2)
            history.append(stats)
            if n % every == 0:
                saved = dict(**identity, games=n, model=model.state_dict())
                atomic(saved, folder / f"policy_{n}.pt")
                atomic(dict(**saved, optimizer=opt.state_dict(), history=history), latest)
                save_json(folder / "metrics.json", history)
                foes["recent"] = load_policy(folder / f"policy_{n}.pt")
                part = history[-every // BATCH :]
                scores = {
                    k: round(float(np.mean([h["score"] for h in part if h["kind"] == k])), 3)
                    for k in sorted({h["kind"] for h in part} - {"self"})
                }
                pace = len(part) * BATCH / sum(h["seconds"] for h in part)
                print(arm, seed, n, f"{pace:.0f} games/s", scores, flush=True)
    return history


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("config")
    p.add_argument("--arm", choices=ARMS, required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--games", type=int, required=True)
    p.add_argument("--mode", choices=tuple(MODES), default="daytime")
    p.add_argument("--root", type=Path, default=ROOT)
    a = p.parse_args()
    torch.set_num_threads(1)
    readiness()
    train(a.config, a.arm, a.seed, a.games, a.mode, root=a.root)


if __name__ == "__main__":
    main()
