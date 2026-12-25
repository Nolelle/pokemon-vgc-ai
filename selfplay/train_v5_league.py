r"""Train V5 C for millions of games against varied opponents with varied teams.

    caffeinate -i .venv/bin/python -m selfplay.train_v5_league configs/v5_league.json \
        --seed 120000000 --games 3000000 --mode afk

Every batch has five shards of 40 games with their own opponent. A self-play shard yields twice
the training data of the others, because both seats learn. CONFIG names the opponents by
group and the repeating batch pattern. Groups:
  self    the learner plays both seats
  recent  its last saved checkpoint
  past    its own older checkpoints and its starting point
  others  differently trained models
  people  models taught from people's games
Within past, others and people, opponents that beat the learner are met more often.
Repeat the command to resume. `--games` may be raised later; `--mode` may change at any time.
"""

from __future__ import annotations

import argparse
from concurrent.futures import Future
import fcntl
import json
from pathlib import Path
import time

import numpy as np
import torch

from selfplay import parallel_rollout as pr
from selfplay.fast_policy import speed_up
from selfplay.flat_optimizer import Flat
from selfplay.league_opponents import Results, Shelf
from selfplay.metal_player import MetalPlayer
from selfplay.shared_update import update
from selfplay.train_v5_big import MODEL_SEED, MODES, build, digest, restore
from selfplay.train_v5_campaign import atomic, readiness
from selfplay.train_v5_extended import SCALES, make
from selfplay.train_v5_history_rate import optimizer
from selfplay.v5_teacher import save_json
from selfplay.varied_teams import LADDER, VariedTeams, sources

ROOT = Path("runs/v5_league")
BATCH = 200
METAL_WIDTH = 384  # from this network width, Metal playing one shard saves time
SAVE, KEEP, PAST = 10_000, 50_000, 250_000
OLDER, START_SHARE = 6, 0.25  # own past versions in play at once; the start's fixed share of them
GROUPS = ("self", "recent", "past", "others", "people")


def play_shard(model, opponent, pool, varied, count, seed):
    """Play one shard with frozen weights; `opponent` is None when both seats learn."""
    from selfplay import v5_league_rollout, v53_rollout

    battles = pr.SimpleNamespace(**{k: v for k, v in vars(pr.pikapro).items() if k[:2] != "__"})
    battles.Battle = varied.reseed(seed + 7)
    v5_league_rollout.pikapro = v53_rollout.pikapro = battles
    try:
        rows, preview = v5_league_rollout.collect(
            model, pool, count, seed, "cpu", opponent=opponent
        )
    finally:
        v5_league_rollout.pikapro = v53_rollout.pikapro = pr.pikapro
    points = float((preview["target"].sum() + count) / 2) if opponent else None
    keep = ("obs", "actions", "old_lp", "target")  # the two collectors differ in the rest
    preview = {k: preview[k] for k in keep}
    return *pr.prepared(model.base, rows, preview), points


def _play(count, seed, foe):
    state = pr._STATE
    if "shelf" not in state:
        state.update(shelf=Shelf(), varied=VariedTeams(state["pool"]))
    opponent = state["shelf"].get(foe) if foe else None
    learner = state["models"][0]
    learner.freeze_tables()
    return play_shard(learner, opponent, state["pool"], state["varied"], count, seed)


class LeagueCollector(pr.ParallelCollector):
    """The usual worker processes, with a named opponent for every shard of a batch.

    With `metal`, this process plays one self-play shard on Metal in the meantime. By default that
    depends on the network: at width 256 it gains nothing, at 384 playing takes 12% less time.
    """

    def __init__(self, build, pool, workers, *, nice=0, metal=None):
        super().__init__(build, pool, workers, nice=nice)
        self._pool, self._player, self._metal = pool, None, metal
        self._varied = VariedTeams(pool)

    def collect_league(self, model, foes, seed):
        """Play one batch; also return the learner's points per shard (None for self-play)."""
        self._write(0, model)
        seeds = np.random.SeedSequence(seed).generate_state(len(foes), np.uint32).tolist()
        sizes = [BATCH // len(foes)] * len(foes)
        metal = next(model.parameters()).device.type == "mps" and (
            model.base.width >= METAL_WIDTH if self._metal is None else self._metal
        )
        mine = foes.index(None) if metal and None in foes else None
        futures = [
            Future() if i == mine else self._executor.submit(_play, *job)
            for i, job in enumerate(zip(sizes, seeds, foes, strict=True))
        ]
        self._pending += 1
        if mine is not None:
            self._play_here(model, sizes[mine], seeds[mine], futures[mine])
        rows, preview = self.result((sizes, futures))
        return rows, preview, [f.result()[2] for f in futures]

    def _play_here(self, model, count, seed, future):
        if self._player is None or self._player.model is not model:
            self._player = MetalPlayer(model)
        model.freeze_tables()
        try:
            future.set_result(play_shard(self._player, None, self._pool, self._varied, count, seed))
        except BaseException as error:
            future.set_exception(error)
        finally:
            model.thaw_tables()


def read_config(path):
    c = json.loads(Path(path).read_text())
    if set(c) != {"start", "pool", "others", "people", "pattern"}:
        raise ValueError(f"Unexpected config keys: {sorted(c)}")
    if any(len(b) != pr.SHARDS or set(b) - set(GROUPS) for b in c["pattern"]):
        raise ValueError("Every batch in the pattern needs five known groups")
    files = [c["start"], c["pool"], str(LADDER), *c["others"], *c["people"]]
    c["sha256"] = {f: digest(f) for f in files}
    return c


def older(done):
    """At most OLDER of the learner's past checkpoints, spread evenly over the whole run."""
    every = list(range(PAST, done + 1, PAST))
    if len(every) <= OLDER:
        return every
    return [every[round(k * (len(every) - 1) / (OLDER - 1))] for k in range(OLDER)]


def choose(c, folder, i, seed, results):
    """The opponents of batch i: a path per shard, or None for self-play."""
    done, rng = i * BATCH, np.random.default_rng([seed, i])
    kept = done // KEEP * KEEP
    groups = dict(
        recent=[str(folder / f"policy_{kept}.pt") if kept else c["start"]],
        past=[str(folder / f"policy_{n}.pt") for n in older(done)],
        others=c["others"],
        people=c["people"],
    )
    foes = []
    for kind in c["pattern"][i % len(c["pattern"])]:
        if kind == "self":
            foes.append(None)
        elif kind == "past" and (rng.random() < START_SHARE or not groups["past"]):
            foes.append(c["start"])
        else:
            names = groups[kind]
            foes.append(names[rng.choice(len(names), p=results.shares(names))])
    return foes


def train(config, seed, games, mode, device="mps", root=ROOT, save=SAVE):
    if games % save or save % BATCH:
        raise ValueError(f"Games must be a multiple of {save}")
    c = read_config(config)
    folder = Path(root) / str(seed)
    folder.mkdir(parents=True, exist_ok=True)
    lock = (folder / "lock").open("w")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    identity, latest = dict(config=c, seed=seed), folder / "latest.pt"
    resuming = latest.exists()
    state = torch.load(latest if resuming else c["start"], map_location="cpu", weights_only=True)
    if resuming and any(state[k] != v for k, v in identity.items()):
        raise ValueError(f"{latest} was made with different settings")
    history = state["history"] if resuming else []
    results = Results()
    for h in history:
        for foe, points in zip(h["foes"], h["points"], strict=True):
            if foe:
                results.add(foe, BATCH // pr.SHARDS, points)
    model = speed_up(make("C", device, MODEL_SEED))
    opt = optimizer(model, fused=True)
    restore(model, opt, state)
    opt = Flat(model, opt)
    pool = sources(json.loads(Path(c["pool"]).read_text())["train"])
    workers, nice, share = MODES[mode]
    with LeagueCollector(build, pool, workers, nice=nice) as collector:
        for i in range(len(history), games // BATCH):
            start = time.monotonic()
            foes = choose(c, folder, i, seed, results)
            rows, preview, points = collector.collect_league(model, foes, seed + i)
            stats = update(model, opt, collector, rows, preview, seed + i, device, gpu_share=share)
            for foe, p in zip(foes, points, strict=True):
                if foe:
                    results.add(foe, BATCH // pr.SHARDS, p)
            n = (i + 1) * BATCH
            stats.update(games=n, foes=foes, points=points, seconds=time.monotonic() - start)
            history.append(stats)
            if n % save == 0:
                saved = dict(
                    **identity,
                    arm="C",
                    move_scale=SCALES["C"],
                    games=n,
                    model=model.state_dict(),
                )
                if n % KEEP == 0:
                    atomic(saved, folder / f"policy_{n}.pt")
                atomic(dict(**saved, optimizer=opt.state_dict(), history=history), latest)
                part = history[-save // BATCH :]
                pace = save / sum(h["seconds"] for h in part)
                scores = {
                    "/".join(Path(k).parts[-3:]): round(results.score(k), 2) for k in results.games
                }
                save_json(folder / "scores.json", dict(games=n, pace=pace, scores=scores))
                kl = float(np.mean([h["kl"] for h in part]))
                print(seed, n, f"{pace:.0f} games/s kl {kl:.5f}", flush=True)
    return history


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("config")
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--games", type=int, required=True)
    p.add_argument("--mode", choices=tuple(MODES), default="daytime")
    p.add_argument("--root", type=Path, default=ROOT)
    a = p.parse_args()
    torch.set_num_threads(1)
    readiness()
    train(a.config, a.seed, a.games, a.mode, root=a.root)


if __name__ == "__main__":
    main()
