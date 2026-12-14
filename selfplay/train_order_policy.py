"""Mac pilot for matched public-order PPO updates. No live policy changes."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import torch
from torch.nn import functional as F

from offline.evaluate_md_waves import CHAMP, digest
from selfplay.order_rollouts import rollout_order
from selfplay.train_v5_adapter import check_origin, outputs, paired_loss
from selfplay.v5_rollouts import MANIFEST, pools, readiness, roster
from vgc.rl.order_policy import OrderPolicy, prior_order
from vgc.rl.rust_policy import load_rust_policy


def build(arm, seed, device):
    torch.manual_seed(seed)
    model = OrderPolicy(load_rust_policy(CHAMP), arm).to(device).eval()
    return model, torch.optim.AdamW(model.parameters(), lr=2e-5)


def batch(rows, idx, device):
    return {
        k: t[idx].to(device, dtype=torch.float32 if t.is_floating_point() else t.dtype)
        for k, t in rows.items()
        if k in ("actions", "masks", "obs", "target", "labels", "value", "old_lp")
    }


@torch.no_grad()
def probe(model, r):
    enc = model.encode_board(r["obs"])
    base = model.base
    value, joint = outputs(base, enc, r)
    logits = torch.stack((base.slot0_logits(enc), base.slot1_logits(enc, r["actions"][:, 0])), 1)
    return tuple(t.cpu() for t in (logits, value, joint, model.order_logits(enc)))


def update(model, opt, arm, rows, seed, device, first):
    count = len(rows["obs"])
    if not rows["masks"].gather(-1, rows["actions"].unsqueeze(-1)).all():
        raise ValueError("Illegal rollout action")
    valid = rows["labels"] >= 0
    evidence = prior_order(rows["obs"]).ne(0).any(-1)
    if not (valid & evidence).any():
        raise ValueError("No supervised examples with prior evidence")
    # Use the same number of optimizer steps despite variable battle lengths.
    steps = 4
    indices = torch.randperm(count, generator=torch.Generator().manual_seed(seed))
    chunks = indices.chunk(steps)
    with torch.no_grad():
        for idx in chunks:
            r = batch(rows, idx, device)
            enc = model.encode_board(r["obs"])
            check_origin(model.base, enc, r)
            if first:
                check_origin(model.base, model.base.encode_board(r["obs"][:, :1208]), r)
    norms = []
    for idx in chunks:
        r = batch(rows, idx, device)
        opt.zero_grad(set_to_none=True)
        enc = model.encode_board(r["obs"])
        loss = paired_loss(*outputs(model.base, enc, r), r)
        if arm == "C":
            y = r["labels"]
            mask = y.ge(0)
            aux = F.binary_cross_entropy_with_logits(
                model.order_logits(enc), y.clamp_min(0), reduction="none"
            )
            loss = loss + 0.1 * (aux * mask).sum() / mask.sum().clamp_min(1)
        loss.backward()
        norms.append(
            float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1, error_if_nonfinite=True))
        )
        opt.step()
    return dict(
        decisions=count,
        labels=int(valid.sum()),
        with_prior=int((valid & evidence).sum()),
        gradient_norm_max=max(norms),
        steps=len(chunks),
    )


@torch.no_grad()
def effect(model, rows, device):
    diff = changed = n = 0
    idx = prior_order(rows["obs"]).ne(0).flatten(1).any(1).nonzero().flatten()
    for part in idx.split(256):
        r = batch(rows, part, device)
        logits = probe(model, r)[0]
        r["obs"][:, 1208:] = 0
        masked = probe(model, r)[0]
        legal = r["masks"].cpu()
        diff = max(diff, float((logits - masked).abs()[legal].max()))

        def pick(x):
            return x.masked_fill(~legal, -torch.inf).argmax(-1)

        changed += int((pick(logits) != pick(masked)).any(1).sum())
        n += len(part)
    return dict(max_legal_logit_change=diff, changed_choices=changed, prior_decisions=n)


def run(args):
    readiness()
    torch.set_num_threads(1)
    data = pools()
    groups = {k: {roster(t) for t, _ in teams} for k, teams in data.items()}
    if groups["train"] & groups["test"]:
        raise ValueError("Overlapping training and evaluation rosters")
    sources = [
        "selfplay/train_order_policy.py",
        "selfplay/order_rollouts.py",
        "selfplay/v5_rollouts.py",
        "selfplay/train_v5_adapter.py",
        "src/vgc/rl/order_policy.py",
        "src/vgc/rl/rust_policy.py",
        "src/vgc/rl/public_history.py",
        "offline/md_order_probe.py",
        "data/champions/mechanics_catalog.json",
    ]
    spec = dict(
        arm=args.arm,
        seed=args.seed,
        device=args.device,
        champion=digest(CHAMP),
        manifest=digest(MANIFEST),
        pools=hashlib.sha256(json.dumps(data).encode()).hexdigest(),
        roster_counts={k: len(v) for k, v in groups.items()},
        torch=str(torch.__version__),
        source={s: digest(Path(s)) for s in sources},
    )
    path = args.out / args.arm / str(args.seed)
    path.mkdir(parents=True, exist_ok=True)
    ckpt = path / "latest.pt"
    model, opt = build(args.arm, args.seed, args.device)
    history = []
    if args.resume:
        saved = torch.load(ckpt, map_location="cpu", weights_only=True)
        if saved["spec"] != spec:
            raise ValueError("Resume settings changed")
        model.load_state_dict(saved["model"])
        opt.load_state_dict(saved["optimizer"])
        history = saved["history"]
        del saved
    elif ckpt.exists():
        raise FileExistsError(ckpt)
    (path / "settings.json").write_text(json.dumps(spec, indent=2))
    for i in range(len(history), args.games // 64):
        start = time.monotonic()
        seed = args.seed + i
        rows = rollout_order(model, data["train"], 64, seed, args.device)
        collected = time.monotonic()
        stats = update(model, opt, args.arm, rows, seed, args.device, i == 0)
        trained = time.monotonic()
        if i == 0 or (i + 1) % 16 == 0:
            stats.update(effect(model, rows, args.device))
            if (stats["max_legal_logit_change"] == 0) != (args.arm == "A"):
                raise ValueError("Unexpected masked order sensitivity")
        stats.update(
            games=(i + 1) * 64, seed=seed, rollout_s=collected - start, update_s=trained - collected
        )
        history.append(stats)
        if i == 0 or (i + 1) % 16 == 0 or (i + 1) * 64 == args.games:
            tmp = ckpt.with_suffix(".tmp")
            torch.save(
                dict(
                    spec=spec, history=history, model=model.state_dict(), optimizer=opt.state_dict()
                ),
                tmp,
            )
            tmp.replace(ckpt)
            check = batch(rows, slice(0, 32), args.device)
            expected = probe(model, check)
            saved = torch.load(ckpt, map_location="cpu", weights_only=True)
            model, opt = build(args.arm, args.seed, args.device)
            model.load_state_dict(saved["model"])
            opt.load_state_dict(saved["optimizer"])
            del saved
            for x, y in zip(expected, probe(model, check), strict=True):
                torch.testing.assert_close(x, y)
            (path / "metrics.json").write_text(json.dumps(history, indent=2))
        print(args.arm, json.dumps(stats), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--arm", choices=list("ABC"), required=True)
    p.add_argument("--games", type=int, default=64)
    p.add_argument("--seed", type=int, default=12131000)
    p.add_argument("--device", choices=("cpu", "mps"), default="mps")
    p.add_argument("--out", type=Path, default=Path("runs/v5_order"))
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    if args.games <= 0 or args.games % 64:
        p.error("games must be a positive multiple of 64")
    run(args)
