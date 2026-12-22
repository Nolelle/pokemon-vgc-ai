"""Single-process CPU timing of the shortlisted searches on 48 matched positions."""

import json
import time

import numpy as np
import torch

from offline.v5_scale import OUT, decide, mid, replay, untimed, wide_search
from selfplay.v5_teacher import save_json
from vgc.clock import Budget, WorkerSlot, run_with_deadline


def timed(game, model, r, key, wide, limit=10):
    started = time.monotonic()
    slot = WorkerSlot()
    choice = r["raw"]
    ran = []
    for arm in key.split("/")[:2]:

        @torch.no_grad()
        def work(arm=arm):
            return decide(game, r["side"], model, r["search_seed"], r["raw"], arm, wide)

        left = limit - (time.monotonic() - started)
        if left <= 0:
            return dict(choice=choice, seconds=time.monotonic() - started, deadline=True, ran=ran)
        out = run_with_deadline(work, lambda: None, Budget(seconds=left), slot=slot)
        elapsed = time.monotonic() - started
        if out.error:
            raise out.error
        if out.reason == "deadline":
            # Never reuse a mutable simulator while the late worker is unwinding.
            while slot.busy():
                time.sleep(0.01)
            return dict(choice=choice, seconds=elapsed, deadline=True, ran=ran)
        if untimed(out.value) != untimed(r["searches"][arm]):
            raise ValueError("Standalone search mismatch")
        ran.append(arm)
        choice = out.value["choice"]
        if "/" not in key or out.value["confidence"] >= float(key.split("/")[2]):
            break
    return dict(choice=choice, seconds=elapsed, deadline=False, ran=ran)


def main():
    torch.set_num_threads(1)
    mid.readiness()
    _, pool = mid.load_pools()
    team = mid.TEAM.read_text().strip()
    model = mid.load_live_rust_policy(mid.CHECKPOINT, device="cpu", auto_expand_dex=False)
    wide = wide_search()
    selection = json.loads((OUT / "screen/selection.json").read_text())
    keys = ["10x4", *selection["policies"]]
    if keys != ["10x4", "10x8", "4x2/10x8/0.99"]:
        raise ValueError("Unrecognized shortlist")
    samples = []
    with mid.ReplicaRustWorker() as worker:
        for i in range(48):
            folder = OUT / "confirm" / str(i % 4)
            row = json.loads((folder / f"root{i:03}.json").read_text())
            game = replay(worker, row, pool, team)
            try:
                record = {
                    key: timed(game, model, row, key, wide)
                    for key in np.random.default_rng(i).permutation(keys).tolist()
                }
                samples.append(
                    dict(game=row["game_seed"], roster=row["roster"], measurements=record)
                )
                save_json(OUT / "timing.json", samples)
                if i % 8 == 7:
                    print(i + 1, flush=True)
            finally:
                game.close()
    for key in keys:
        data = [r["measurements"][key] for r in samples]
        print(
            key,
            np.percentile([d["seconds"] for d in data], [50, 95, 100]),
            sum(d["deadline"] for d in data),
            sum(len(d["ran"]) == 2 for d in data),
        )


if __name__ == "__main__":
    main()
