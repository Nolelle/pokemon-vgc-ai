"""Matched offline diagnostics. Never modify the training checkpoints or the live player."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from offline.evaluate_md_waves import CHAMP, digest
from selfplay.order_rollouts import rollout_order
from selfplay.train_order_policy import build, outputs, paired_loss
from selfplay.v5_rollouts import MANIFEST, pools, readiness
from vgc.rl.order_policy import prior_order

ROOT = Path("runs/v5_order_8192")
DEV = ROOT / "dev"
SEED = 12131000
DEV_SEED = 12140000


def load(root, arm, games):
    path = root / arm / str(SEED) / "latest.pt"
    saved = torch.load(path, map_location="cpu", weights_only=True)
    spec = saved["spec"]
    if (spec["arm"], spec["seed"], spec["champion"], spec["manifest"]) != (
        arm,
        SEED,
        digest(CHAMP),
        digest(MANIFEST),
    ):
        raise ValueError("Checkpoint mismatch")
    if any(digest(Path(k)) != h for k, h in spec["source"].items()):
        raise ValueError("Training code changed")
    if spec["pools"] != hashlib.sha256(json.dumps(pools()).encode()).hexdigest():
        raise ValueError("Roster contents changed")
    if [r["seed"] for r in saved["history"]] != list(range(SEED, SEED + games // 64)) or saved[
        "history"
    ][-1]["games"] != games:
        raise ValueError("Unexpected length or training schedule")
    model, _ = build(arm, SEED, "cpu")
    model.load_state_dict(saved["model"])
    return model, digest(path)


def generate():
    DEV.mkdir(exist_ok=True)
    pool = pools()["test"]
    actor, _ = build("A", SEED, "cpu")
    meta = dict(
        champion=digest(CHAMP),
        seed=DEV_SEED,
        pool=hashlib.sha256(json.dumps(pool).encode()).hexdigest(),
        source=digest(Path("selfplay/order_rollouts.py")),
        batches=[],
    )
    for i in range(16):
        rows = rollout_order(actor, pool, 64, DEV_SEED + i, "cpu")
        path = DEV / f"{i:02}.pt"
        torch.save(rows, path.with_suffix(".tmp"))
        path.with_suffix(".tmp").replace(path)
        meta["batches"].append(digest(path))
        print(i, len(rows["obs"]), flush=True)
    (DEV / "manifest.json").write_text(json.dumps(meta, indent=2))


def development():
    meta = json.loads((DEV / "manifest.json").read_text())
    if (meta["champion"], meta["seed"], len(meta["batches"])) != (digest(CHAMP), DEV_SEED, 16):
        raise ValueError("Unexpected evaluation data")
    if meta["pool"] != hashlib.sha256(json.dumps(pools()["test"]).encode()).hexdigest() or meta[
        "source"
    ] != digest(Path("selfplay/order_rollouts.py")):
        raise ValueError("Development settings changed")
    for i, h in enumerate(meta["batches"]):
        path = DEV / f"{i:02}.pt"
        if digest(path) != h:
            raise ValueError("Development batch changed")
        yield torch.load(path, map_location="cpu", weights_only=True)


def predict(model, x, a):
    # Capture exact pre-transformer tokens without modifying either forward pass.
    signals = []
    hook = model.base.board.register_forward_pre_hook(
        lambda _, inputs: signals.append(inputs[0][:, 1:])
    )
    try:
        enc = model.encode_board(x)
    finally:
        hook.remove()
    logits = torch.stack([model.base.slot0_logits(enc), model.base.slot1_logits(enc, a)], 1)
    active = torch.stack((enc.active0, enc.active1, enc.foe0, enc.foe1), 1)
    return logits, model.order_logits(enc).sigmoid(), signals[0], active


def scores(p, y):
    return dict(
        count=len(y),
        accuracy=float(((p >= 0.5) == y.bool()).float().mean()),
        brier=float(((p - y) ** 2).mean()),
    )


@torch.no_grad()
def sensitivity(model, arm):
    records = []
    for rows in development():
        for idx in torch.arange(len(rows["obs"])).split(256):
            x = rows["obs"][idx]
            prior = prior_order(x).ne(0).any(-1)
            a = rows["actions"][idx, 0]
            y = rows["labels"][idx]
            mask = rows["masks"][idx]
            masked = x.clone()
            masked[:, 1208:] = 0
            logits, p, tokens, encoded = predict(model, x, a)
            alt, q, hidden, z = predict(model, masked, a)
            # Compare the same legal choices, conditioning slot two on the same sampled first action.
            logits = logits.masked_fill(~mask, -torch.inf)
            alt = alt.masked_fill(~mask, -torch.inf)
            has = prior.flatten(1).any(1)
            choice = mask.sum(-1) > 1
            top = alt.topk(2, dim=-1).values
            gap = (top[:, :, 0] - top[:, :, 1]).amin(1)
            tv = (logits.softmax(-1) - alt.softmax(-1)).abs().sum(-1).amax(1) * 0.5
            changed = (logits.argmax(-1) != alt.argmax(-1)).any(1)
            # Restrict ratios to the two active slots on either side with a comparison.
            slots = x[:, :1140].reshape(-1, 2, 6, 95)[:, :, :, 3]
            present = torch.stack([prior.any(2), prior.any(1)], 1)
            affected = (
                ((slots[..., None] == torch.tensor([1, 2])) & present[:, :, None, :]).any(-1)
            ).flatten(1)

            def energy(t, u, sel):
                return torch.stack([((v**2).sum(-1) * sel).sum(1) for v in (t, t - u)], 1)

            records.append(
                dict(
                    has=has,
                    gap=gap,
                    choice=choice.any(1),
                    tv=tv,
                    changed=changed,
                    initial=energy(tokens, hidden, affected),
                    final=energy(encoded, z, present.flatten(1)),
                    p=p,
                    q=q,
                    y=y,
                    prior=prior,
                    seat=rows["side"][idx],
                )
            )
    data = {k: torch.cat([item[k] for item in records]) for k in records[0]}
    has = data["has"]
    if data["tv"][~has].any() or data["changed"][~has].any():
        raise ValueError("Choices changed in absence of order")
    if arm == "A" and (data["tv"].any() or (data["p"] != data["q"]).any()):
        raise ValueError("Control depended on evidence")
    result = dict(total=len(has), prior=int(has.sum()), forced=int((has & ~data["choice"]).sum()))
    for key in ["initial", "final"]:
        base, delta = data[key].double().sum(0)
        result[key + "_relative_rms"] = float((delta / base).sqrt())
    for key, subset in (
        ("all_choices", has & data["choice"]),
        ("close", has & (data["gap"] <= 0.1)),
        ("wider", has & data["choice"] & (data["gap"] > 0.1)),
    ):
        tv = data["tv"][subset]
        result[key] = dict(
            n=len(tv),
            changed=int(data["changed"][subset].sum()),
            mean_tv=float(tv.mean()),
            p95_tv=float(tv.quantile(0.95)),
            max_tv=float(tv.max()),
            median_margin=float(data["gap"][subset].median()),
        )
    if arm == "C":
        for name, subset in [("prior", data["prior"]), ("no_prior", ~data["prior"])]:
            use = subset & (data["y"] >= 0) & (data["seat"][:, None, None] == 0)
            p, q, y = [data[k][use] for k in ["p", "q", "y"]]
            result["head_" + name] = dict(
                full=scores(p, y), masked=scores(q, y), mean_abs_change=float((p - q).abs().mean())
            )
    return result


def gradients(model):
    # Reproduce the first training minibatch in each independent 64-game sample, before clipping.
    stats = []
    pool = pools()["train"]
    for seed in range(12141000, 12141008):
        rows = rollout_order(model, pool, 64, seed, "cpu")
        idx = torch.randperm(len(rows["obs"]), generator=torch.Generator().manual_seed(seed)).chunk(
            4
        )[0]
        r = {k: v[idx] for k, v in rows.items()}
        enc = model.encode_board(r["obs"])
        main = paired_loss(*outputs(model.base, enc, r), r)
        y = r["labels"]
        valid = y >= 0
        aux = 0.1 * F.binary_cross_entropy_with_logits(model.order_logits(enc)[valid], y[valid])
        weight = model.pair_delta[0].weight
        g = torch.autograd.grad(main, weight, retain_graph=True)[0][:, -3:-1].flatten()
        h = torch.autograd.grad(aux, weight)[0][:, -3:-1].flatten()
        if not torch.isfinite(g + h).all() or not g.norm():
            raise ValueError("Broken gradient path")
        stats.append(
            dict(
                seed=seed,
                n=len(idx),
                valid=int(valid.sum()),
                prior=int((prior_order(r["obs"]).ne(0).any(-1) & valid).sum()),
                rl=float(g.norm()),
                aux=float(h.norm()),
                ratio=float(h.norm() / g.norm()),
                cosine=float(F.cosine_similarity(g, h, dim=0)),
            )
        )
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["generate", "effect", "gradients"])
    parser.add_argument("--games", type=int, choices=[512, 8192], default=8192)
    parser.add_argument("--arm", choices=list("ABC"), default="C")
    args = parser.parse_args()
    readiness()
    torch.set_num_threads(1)
    if args.mode == "generate":
        generate()
        return
    root = ROOT if args.games == 8192 else ROOT / "short"
    model, checkpoint = load(root, args.arm, args.games)
    if args.mode == "gradients" and args.arm != "C":
        parser.error("Only C trains the prediction head")
    result = gradients(model) if args.mode == "gradients" else sensitivity(model, args.arm)
    report = dict(
        games=args.games,
        arm=args.arm,
        checkpoint=checkpoint,
        source=digest(Path(__file__)),
        development=digest(DEV / "manifest.json"),
        result=result,
    )
    (ROOT / f"{args.mode}_{args.arm}_{args.games}.json").write_text(
        json.dumps(report, indent=2, allow_nan=False)
    )
    print(json.dumps(result))


if __name__ == "__main__":
    main()
