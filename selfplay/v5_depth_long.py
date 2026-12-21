"""Matched depth extension. Isolate outputs, pin parent data and checkpoint each milestone."""

import fcntl
import hashlib
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
import time

import torch

from selfplay.v5_depth_resume import depth, setup

base = depth.base
OUT = Path("runs/v5_depth_long")
# Replicas have independent trajectory draws and new-block initialization, shared parents.
PARENTS = {12600000: 12600000, 12700000: 12700000, 21260000: 12600000, 21270000: 12700000}
STOPS = (250000, 500000)
FAST = "8fast"


def folder(seed, arm):
    return OUT / str(seed) / arm


def validate(history, seed):
    for i, row in enumerate(history):
        if (row["seed"], row["games"], row["opponent"], row["steps"]) != (
            seed + depth.PARENT_BATCHES + i,
            (i + 1) * depth.BATCH,
            depth.opponent(seed, i),
            8,
        ) or not all(math.isfinite(v) for v in row.values() if isinstance(v, float)):
            raise ValueError(f"Invalid batch {seed}/{i}")


def inputs(seed, arm):
    parent = PARENTS[seed]
    if arm not in ("6", "8", FAST) or (arm == FAST and seed != parent):
        raise ValueError("Unknown training arm")
    src, plan, data = setup(parent)
    layers = int(arm[0])
    prior = depth.OUT / str(parent) / str(layers) / "latest.pt"
    identity = dict(
        seed=seed,
        arm=arm,
        plan=plan,
        parent=parent,
        source=base.digest(Path(__file__)),
        adapter=base.digest(Path("selfplay/v5_depth_resume.py")),
        start=base.digest(prior) if seed == parent else None,
        block_rate=5e-5 if arm == FAST else (1e-5 if layers == 8 else None),
    )
    return src, identity, data


def restore(identity, device, path):
    parent, seed, arm = identity["parent"], identity["seed"], identity["arm"]
    layers = int(arm[0])
    src = base.ROOT / str(parent)
    model, opt, previous = base.restore(src / "C", "C", identity["plan"]["parent"], device)
    if len(previous) != depth.PARENT_BATCHES:
        raise ValueError("Incomplete frozen parent")
    if layers == 8:
        depth.extend(model, opt, seed + 16000)
    history = []
    if path.exists():
        state = torch.load(path, map_location="cpu", weights_only=True)
        if state["identity"] != identity:
            raise ValueError("Run inputs changed")
    elif seed == parent:
        state = torch.load(
            depth.OUT / str(parent) / str(layers) / "latest.pt",
            map_location="cpu",
            weights_only=True,
        )
        if (
            state["plan"] != identity["plan"]
            or state["depth"] != layers
            or len(state["history"]) != 500
        ):
            raise ValueError("Wrong 100k source")
    else:
        state = None
    if state is not None:
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        history = state["history"]
        validate(history, seed)
    if layers == 8:
        new_ids = {id(p) for block in model.base.board.layers[6:] for p in block.parameters()}
        if new_ids != {id(p) for p in opt.param_groups[-1]["params"]}:
            raise ValueError("Extra layers are not isolated")
        if not path.exists():
            opt.param_groups[-1]["lr"] = identity["block_rate"]
        if opt.param_groups[-1]["lr"] != identity["block_rate"]:
            raise ValueError("New-layer rate drift")
    if [g["lr"] for g in opt.param_groups[:3]] != [1e-5, 5e-4, base.LR]:
        raise ValueError("Inherited rate drift")
    return model, opt, history


def train(seed, arm, stop):
    src, identity, data = inputs(seed, arm)
    root = folder(seed, arm)
    root.mkdir(parents=True, exist_ok=True)
    latest = root / "latest.pt"
    saved = root / f"{stop}.pt"
    if saved.exists():
        _, _, h = restore(identity, "cpu", saved)
        if h[-1]["games"] != stop:
            raise ValueError("Incorrect milestone")
        return
    model, opt, h = restore(identity, "mps", latest)
    print(seed, arm, "start", len(h) * depth.BATCH, "goal", stop, flush=True)
    for i in range(len(h), stop // depth.BATCH):
        start = time.monotonic()
        rng = seed + depth.PARENT_BATCHES + i
        version = depth.opponent(seed, i)
        frozen = (
            None
            if version is None
            else base.snapshot(src, "C", version, identity["plan"]["parent"], "mps")
        )
        r, pv = base.collect(model, data["train"], depth.BATCH, rng, "mps", opponent=frozen)
        if len(pv["obs"]) != depth.BATCH * (2 if version is None else 1):
            raise ValueError("Bad episode count")
        if i == 0:
            original = base.snapshot(src, "C", base.TOTAL, identity["plan"]["parent"], "mps")
            x = r["obs"][:64].to("mps")
            torch.testing.assert_close(base.probe(model, x), base.probe(original, x))
            del original
        stats = base.update(model, opt, "v53", r, pv, rng, "mps")
        if i in (0, 500):
            stats["draw_hash"] = hashlib.sha256(
                r["actions"].numpy().tobytes() + pv["actions"].numpy().tobytes()
            ).hexdigest()
        stats.update(
            seed=rng,
            opponent=version,
            seconds=time.monotonic() - start,
            games=(i + 1) * depth.BATCH,
        )
        h.append(stats)
        if i in (0, 500) or len(h) % 20 == 0 or stats["games"] == stop:
            if shutil.disk_usage(root).free < 5 * 2**30:
                raise RuntimeError("Low disk space")
            validate(h, seed)
            base.atomic(
                dict(
                    identity=identity,
                    depth=int(arm[0]),
                    plan=identity["plan"],
                    model=model.state_dict(),
                    optimizer=opt.state_dict(),
                    history=h,
                ),
                latest,
            )
            base.save_json(root / "metrics.json", h)
            print(seed, arm, stats["games"], stats["kl"], flush=True)
    if h[-1]["games"] != stop:
        raise ValueError("Skipped milestone")
    tmp = saved.with_suffix(".tmp")
    shutil.copyfile(latest, tmp)
    tmp.replace(saved)


def main():
    torch.set_num_threads(1)
    base.readiness()
    if not torch.backends.mps.is_available():
        raise RuntimeError("Mac GPU access required")
    if len(sys.argv) == 4:
        seed, arm, stop = sys.argv[1:]
        if int(stop) not in STOPS:
            raise ValueError("Bad milestone")
        train(int(seed), arm, int(stop))
        return
    OUT.mkdir(exist_ok=True)
    with (OUT / "lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for stop in STOPS:
            batches = [[(s, "6"), (s, "8")] for s in PARENTS]
            batches.insert(2, [(s, FAST) for s in base.SEEDS])
            for jobs in batches:
                processes = [
                    subprocess.Popen(
                        [
                            sys.executable,
                            "-u",
                            "-m",
                            "selfplay.v5_depth_long",
                            str(s),
                            arm,
                            str(stop),
                        ],
                        pass_fds=(lock.fileno(),),
                    )
                    for s, arm in jobs
                ]
                if any([p.wait() for p in processes]):
                    raise RuntimeError("Worker stopped")
                for s, arm in jobs:

                    def read(a):
                        return json.loads((folder(s, a) / "metrics.json").read_text())

                    if arm == FAST:
                        if read(FAST)[500]["draw_hash"] != read("8")[500]["draw_hash"]:
                            raise ValueError("Unmatched learning-rate start")
                    elif s != PARENTS[s] and read("6")[0]["draw_hash"] != read("8")[0]["draw_hash"]:
                        raise ValueError("Unmatched replica start")
            print("Completed", stop, flush=True)


if __name__ == "__main__":
    main()
