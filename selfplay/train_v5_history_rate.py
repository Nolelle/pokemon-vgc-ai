"""Matched history-only rate experiment using the unmodified V5 campaign schedule."""

import argparse
import hashlib
import json
from pathlib import Path
import time

import torch

from selfplay.train_v5_campaign import (
    SEED,
    STOPS,
    arena,
    atomic,
    collect,
    config,
    digest,
    make,
    opponent_at,
    pools,
    probe,
    readiness,
    roster,
    schedule,
    snapshot,
    update,
)

CONTROL = Path("runs/v5_campaign_long")
ROOT = Path("runs/v5_history_rate")
LR = 5e-5


def optimizer(model, *, fused=False):
    return torch.optim.AdamW(
        [
            dict(params=model.base.parameters(), lr=1e-5),
            dict(
                params=[
                    p
                    for k, p in model.named_parameters()
                    if not k.startswith(("base.", "history_proj."))
                ],
                lr=5e-4,
            ),
            dict(params=model.history_proj.parameters(), lr=LR),
        ],
        fused=fused or None,
    )


def restore(folder, arm, c, device):
    model = make(arm, device)
    opt = optimizer(model)
    history = []
    path = folder / "latest.pt"
    if path.exists():
        state = torch.load(path, map_location="cpu", weights_only=True)
        if (state["config"], state["arm"]) != (c, arm):
            raise ValueError("Wrong rate experiment")
        history = state["history"]
        if not history or history[-1]["games"] != state["games"]:
            raise ValueError("Inconsistent game count")
        for (i, n, b), row in zip(schedule(), history):
            if (row["seed"], row["games"], row["kind"], row["snapshot"], row["steps"]) != (
                SEED + i,
                n,
                *opponent_at(i, n - b),
                8,
            ):
                raise ValueError("League schedule mismatch")
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        if [g["lr"] for g in opt.param_groups] != [1e-5, 5e-4, LR]:
            raise ValueError("Wrong restored learning rates")
    return model, opt, history


def run(root, arm, c, train, device, stop):
    folder = root / arm
    folder.mkdir(parents=True, exist_ok=True)
    model, opt, h = restore(folder, arm, c, device)
    cached = None
    frozen = None
    for i, n, b in schedule():
        if n > stop:
            break
        if i < len(h):
            continue
        start = time.monotonic()
        kind, version = opponent_at(i, n - b)
        if version is not None and version != cached:
            frozen = snapshot(root, arm, version, c, device)
            cached = version
        r, pv = collect(
            model, train, b, SEED + i, device, opponent=frozen if version is not None else None
        )
        if len(pv["obs"]) != b * (2 if version is None else 1):
            raise ValueError("Wrong learner preview count")
        x = r["obs"][:32].to(device)
        if i == 0:
            torch.testing.assert_close(
                probe(model, x), probe(model.base, x[:, :1208]), rtol=1e-4, atol=2e-4
            )
        stats = update(model, opt, "v53" if arm == "v5" else "v4", r, pv, SEED + i, device)
        if i == 0:
            stats["initial"] = hashlib.sha256(
                r["actions"].numpy().tobytes() + pv["actions"].numpy().tobytes()
            ).hexdigest()
        stats.update(
            games=n,
            seed=SEED + i,
            kind=kind,
            snapshot=version,
            seconds=time.monotonic() - start,
            learner_score=float((pv["target"].mean() + 1) / 2),
        )
        h.append(stats)
        if n == stop or (i + 1) % 10 == 0:
            state = dict(arm=arm, config=c, games=n, model=model.state_dict())
            if n in STOPS:
                atomic(state, folder / f"policy_{n}.pt")
            atomic(dict(**state, optimizer=opt.state_dict(), history=h), folder / "latest.pt")
            (folder / "metrics.json").write_text(json.dumps(h))
            if n == stop:
                restored = snapshot(root, arm, n, c, device)
                torch.testing.assert_close(probe(restored, x), probe(model, x))
                del restored
        print(arm, n, kind, version, round(stats["seconds"], 2), flush=True)
    return h


def evaluate(n, c, base):
    path = ROOT / f"eval_{n}.json"
    if path.exists():
        if json.loads(path.read_text())["config"] != c:
            raise ValueError("Mismatched evaluation")
        return
    low = snapshot(ROOT, "v5", n, c, "cpu")
    normal = snapshot(CONTROL, "v5", n, base, "cpu")
    v4 = snapshot(CONTROL, "v4", n, base, "cpu")
    old = json.loads((CONTROL / f"eval_{n}.json").read_text())
    if old["config"] != base:
        raise ValueError("Different original training configuration")
    reference = old["comparisons"]["v5_vs_v4"]
    out = dict(config=c, games=n, comparisons={})
    for key, player in [("v5", normal), ("v4", v4), ("champion", make("v4", "cpu"))]:
        r = arena([low, player], pairs=reference["pairs"], seed=reference["seed"])
        for new, prior in zip(r["results"], reference["results"], strict=True):
            if any(new[k] != prior[k] for k in ("pair", "teams", "simulator_seed", "preview")):
                raise ValueError("Arena schedule differs from original")
        out["comparisons"]["low_vs_" + key] = r
        print(n, key, r["score"], r["approx_ci95"], flush=True)
    if n >= 100000:
        repeat = arena([low, normal], pairs=1024, seed=12400000 + n // 1000)
        out["comparisons"]["low_vs_v5_repeat"] = repeat
        print(n, "repeat", repeat["score"], repeat["approx_ci95"], flush=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(out, allow_nan=False))
    tmp.replace(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--until", choices=STOPS, type=int, default=100000)
    args = parser.parse_args()
    torch.set_num_threads(1)
    readiness()
    path = CONTROL / "meta.json"
    data = pools()
    data["train"] = json.loads(path.read_text())["train"]
    if {roster(t) for t, _ in data["train"]} & {roster(t) for t, _ in data["test"]}:
        raise ValueError("Roster overlap")
    base = config(data, path, "mps")
    if json.loads((CONTROL / "eval_100000.json").read_text())["config"] != base:
        raise ValueError("Original campaign inputs changed")
    original = torch.load(CONTROL / "v5/latest.pt", map_location="cpu", weights_only=True)
    if original["config"] != base or original["arm"] != "v5":
        raise ValueError("Wrong control")
    control = original["history"]
    del original
    if args.until > control[-1]["games"]:
        raise ValueError("Wait for matching original checkpoint")
    c = dict(base, history_lr=LR, experiment_source=digest(Path(__file__)))
    for stop in STOPS:
        if stop > args.until:
            break
        if (ROOT / "v5" / f"policy_{stop}.pt").exists() and (ROOT / "v5/latest.pt").exists():
            saved = torch.load(ROOT / "v5/latest.pt", weights_only=True, map_location="cpu")
            if saved["config"] != c:
                raise ValueError("Experiment identity mismatch")
            h = saved["history"] if saved["games"] >= stop else None
            del saved
        else:
            h = None
        if h is None:
            h = run(ROOT, "v5", c, data["train"], "mps", stop)
        if h[0]["initial"] != control[0]["initial"]:
            raise ValueError("Starting actions differ")
        if any(
            a[k] != b[k]
            for a, b in zip(h, control)
            for k in ("seed", "games", "kind", "snapshot", "steps")
        ):
            raise ValueError("Control schedule mismatch")
        if stop == 8192 or stop % 100000 == 0:
            evaluate(stop, c, base)
        print("matched", stop, flush=True)


if __name__ == "__main__":
    main()
