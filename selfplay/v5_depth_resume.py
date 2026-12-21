"""Resume the frozen depth comparison across the reviewed metadata-only catalog update."""

import fcntl
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

import torch

from selfplay import train_v5c_depth as depth

CATALOG = Path("data/champions/mechanics_catalog.json")
OLD = "a458f9d8c3b5782eb1053bd1a6b317f3163ea5a1"
NEW = "71f3f3178ae50583272f9686a29c6c3a877f3e6f"


def verify_catalog(raw, expected):
    if json.loads(raw)["generated_from"]["showdown_commit"] != NEW or raw.count(NEW.encode()) != 1:
        raise ValueError("Unexpected Showdown pin")
    original = raw.replace(NEW.encode(), OLD.encode())
    if hashlib.sha256(original).hexdigest() != expected:
        raise ValueError("Catalog differs beyond the reviewed pin")


def setup(seed):
    src = depth.base.ROOT / str(seed)
    parent = json.loads((src / "plan.json").read_text())
    current, data = depth.base.settings(seed)
    raw = CATALOG.read_bytes()
    verify_catalog(raw, parent["source"][str(CATALOG)])
    expected = json.loads(json.dumps(parent))
    expected["source"][str(CATALOG)] = hashlib.sha256(raw).hexdigest()
    if current != expected:
        raise ValueError("Parent campaign drift")
    # Keep the original identity of all immutable training inputs for checkpoint loads.
    plan = dict(
        parent=parent,
        source=depth.base.digest(Path(depth.__file__)),
        latest=depth.base.digest(src / "C/latest.pt"),
        snapshots={
            str(n): depth.base.digest(src / "C" / f"policy_{n}.pt") for n in depth.base.STOPS
        },
    )
    return src, plan, data


def main():
    from offline import v5c_depth_report as report

    torch.set_num_threads(1)
    depth.base.readiness()
    if len(sys.argv) == 4:
        seed, layers, stop = map(int, sys.argv[1:])
        if stop not in (1, depth.N) or seed not in depth.base.SEEDS or layers not in depth.DEPTHS:
            raise ValueError("Unknown seed or depth")
        with patch.object(depth, "setup", setup):
            depth.train(seed, layers, stop)
        return
    if len(sys.argv) != 1:
        raise ValueError("Run without arguments")
    with (depth.OUT / "lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        evidence = dict(
            old=OLD,
            new=NEW,
            catalog=depth.base.digest(CATALOG),
            runner=depth.base.digest(Path(__file__)),
            starts={},
        )
        for seed in depth.base.SEEDS:
            _, plan, _ = setup(seed)
            for d in depth.DEPTHS:
                _, _, h = depth.load(seed, d, plan, "cpu")
                evidence["starts"][f"{seed}/{d}"] = len(h) * depth.BATCH
        print(json.dumps(evidence), flush=True)
        depth.base.save_json(depth.OUT / "resume.json", evidence)
        for seed in depth.base.SEEDS:
            root = depth.OUT / str(seed)
            root.mkdir(exist_ok=True)
            _, plan, data = setup(seed)
            for stop in (1, depth.N):
                jobs = [
                    subprocess.Popen(
                        [
                            sys.executable,
                            "-m",
                            "selfplay.v5_depth_resume",
                            str(seed),
                            str(d),
                            str(stop),
                        ],
                        pass_fds=(lock.fileno(),),
                    )
                    for d in depth.DEPTHS
                ]
                if any([j.wait() for j in jobs]):
                    raise RuntimeError("Depth worker failed")
                histories = [
                    json.loads((root / str(d) / "metrics.json").read_text()) for d in depth.DEPTHS
                ]
                if histories[0][0]["initial"] != histories[1][0]["initial"]:
                    raise ValueError("Unmatched initial actions")
            depth.evaluate(seed, plan, data)
        with patch.object(report, "setup", setup):
            text = report.report()
        (depth.OUT / "report.md").write_text(text)
        print(text, flush=True)


if __name__ == "__main__":
    main()
