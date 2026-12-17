"""Audit training logs and rescore common champion-play decisions."""

import json
import math
from statistics import mean
import torch
from offline.v5_followup import ROOT, OUT, SEEDS, STEPS, MASKS, player, settings, save_json
from offline.v5_mechanism import change
from selfplay.train_v5_extended import schedule, opponent_at, readiness
from selfplay.v53_rollout import collect


def training(root, seed, arm):
    h = json.loads((root / arm / "metrics.json").read_text())
    fields = ["kl", "gradient", "entropy", "loss", "order_ce", "opponent_ce"]
    for (i, n, b), row in zip(schedule(), h, strict=True):
        assert (row["seed"], row["games"], row["kind"], row["snapshot"], row["steps"]) == (
            seed + i,
            n,
            *opponent_at(i, n - b, seed),
            8,
        )
        assert all(math.isfinite(row[k]) for k in fields)
    windows = []
    for end in range(100000, 1500001, 100000):
        rows = [r for r in h if end - 100000 < r["games"] <= end]
        w = {k: mean(r[k] for r in rows) for k in fields}
        w.update(
            games=end,
            max_kl=max(r["kl"] for r in rows),
            champion=mean(r["learner_score"] for r in rows if r["kind"] == "champion"),
        )
        windows.append(w)
    return windows


def score(model, r, mode):
    x = r["obs"]
    if mode not in ("full", "no_partner"):
        x = change(x, mode)
    enc = model.encode_board(x)
    logits = torch.stack((model.slot0_logits(enc), model.slot1_logits(enc, r["actions"][:, 0])), 1)
    probs = logits.masked_fill(~r["masks"], -torch.inf).softmax(-1)
    order = model.order_logits(enc).sigmoid()
    value = model.value_from_context(enc.context)[0]
    return probs, order, value


@torch.no_grad()
def main():
    torch.set_num_threads(1)
    readiness()
    OUT.mkdir(exist_ok=True)
    metrics = {
        f"{seed}_{arm}": training(ROOT / str(seed), seed, arm) for seed in SEEDS for arm in "ABCD"
    }
    save_json(OUT / "training.json", metrics)
    c, data = settings(SEEDS[0])
    r, _ = collect(player("champ", ROOT / str(SEEDS[0]), c), data["test"], 256, 12861001, "cpu")
    keep = (r["opponent"] >= 0).all(-1)
    r = {k: t[keep] for k, t in r.items()}
    y = r["labels"]
    known = y >= 0
    prior = r["obs"][:, 1425:].reshape(-1, 2, 2, 3, 2)[:, :, :, 0].ne(0).any(-1) & known
    result = dict(rows=len(y), comparisons=int(known.sum()), prior=int(prior.sum()), models={})
    for seed in SEEDS:
        c, _ = settings(seed)
        root = ROOT / str(seed)
        for n in STEPS:
            model = player(f"C{n}", root, c)
            stats = {}
            for mode in ["full", *(MASKS if n == 1500 else [])]:
                m = player(mode, root, c) if mode == "no_partner" else model
                chunks = [
                    score(m, {k: t[i : i + 128] for k, t in r.items()}, mode)
                    for i in range(0, len(y), 128)
                ]
                p, o, v = [torch.cat(a) for a in zip(*chunks)]
                if mode == "full":
                    ref = p
                if mode == "no_partner":
                    torch.testing.assert_close(p[:, 0], ref[:, 0])
                stats[mode] = dict(
                    order_accuracy=float(((o >= 0.5) == y)[known].float().mean()),
                    order_error=float(((o - y) ** 2)[known].mean()),
                    prior_error=float(((o - y) ** 2)[prior].mean()),
                    value_error=float(((v - r["target"]) / 2).square().mean()),
                    changed=float((p.argmax(-1) != ref.argmax(-1)).any(1).float().mean()),
                )
            result["models"][f"{seed}_{n}"] = stats
            print(seed, n, stats["full"], flush=True)
    save_json(OUT / "decisions.json", result)


if __name__ == "__main__":
    main()
