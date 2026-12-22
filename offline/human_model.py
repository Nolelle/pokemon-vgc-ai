"""Teach a copy of V5 C to choose like people of a given rating, then test it on new people.

python -m offline.human_model train NAME --lr 1e-4 --seed 1
python -m offline.human_model dev NAME...      choose between settings on dev people
python -m offline.human_model test NAME        the one scored look at test people
"""

from __future__ import annotations

import argparse
import json
import math
import time

import numpy as np
import torch
from torch import nn

from offline.human_accounts import OUT
from selfplay import trial_practice as tp
from selfplay.train_v5_campaign import atomic, readiness
from selfplay.v5_teacher import save_json

BANDS = (1300, 1400, 1550)  # lower edges of bands 1 to 3
RANGE = (1400, 1650)
BATCH = 512
MINIMUM = dict(
    turns=35_000, people=500, range_turns=10_000, test_people=150, test_turns=2_000, switches=400
)


def add_rating(model, bands=len(BANDS) + 1):
    """A learned nudge to the board summary for the rating band in model.band."""
    base = model.base
    base.band_emb = nn.Embedding(bands, base.width).to(base.device)
    nn.init.zeros_(base.band_emb.weight)
    model.band = bands - 1

    def nudge(module, args, out):
        band = model.band
        if isinstance(band, int):
            return out + base.band_emb.weight[band]
        return out + base.band_emb(band)

    base.global_proj.register_forward_hook(nudge)
    return model


def load(name, device="cpu"):
    """A trained human-like model by name, or V5 C itself for "v5"."""
    model, _ = tp.load(tp.PARENT, device)
    if name != "v5":
        add_rating(model)
        state = torch.load(OUT / f"{name}.pt", map_location="cpu", weights_only=True)
        model.load_state_dict(state["model"])
    return model.requires_grad_(False)


class Data:
    def __init__(self, file="labels.npz"):
        z = np.load(OUT / file)
        self.obs = torch.from_numpy(z["obs"])
        m = z["meta"]
        self.game, self.who, self.rating, self.split, self.kind = m[:, :5].T
        self.switch, self.seen = m[:, 6], m[:, 7]
        self.band = torch.from_numpy(np.digitize(self.rating, BANDS))
        self.legal0, self.real = torch.from_numpy(z["legal0"]), torch.from_numpy(z["real"])
        self.preview_at = np.full(len(m), -1)
        self.preview_at[z["preview_row"]] = np.arange(len(z["preview_row"]))
        self.preview_ok = torch.from_numpy(z["preview_ok"])
        row = z["row"]
        self.start = np.searchsorted(row, np.arange(len(m)))
        self.count = np.bincount(row, minlength=len(m))
        self.pair = {
            k: torch.from_numpy(z[k]) for k in ("first", "first_exact", "legal1", "ids1", "exact1")
        }

    def rows(self, split, kinds=(0, 1, 2)):
        return np.flatnonzero((self.split == split) & np.isin(self.kind, kinds))

    def batch(self, idx, device):
        """Board rows idx of one kind class: previews, or turns and replacements."""
        out = dict(obs=self.obs[idx], band=self.band[idx])
        if self.preview_at[idx[0]] >= 0:
            out["ok"] = self.preview_ok[self.preview_at[idx]]
        else:
            n = self.count[idx]
            at = np.repeat(self.start[idx] - np.r_[0, n.cumsum()[:-1]], n) + np.arange(n.sum())
            who = np.repeat(np.arange(len(idx)), n)
            # Metal plans once per shape, so fill up with copies of the first pair that never match.
            extra = -len(at) % 512
            at, who = np.r_[at, np.full(extra, at[0])], np.r_[who, np.full(extra, who[0])]
            out.update({k: v[at] for k, v in self.pair.items()})
            for k in ("first_exact", "ids1", "exact1"):
                out[k][len(at) - extra :] = False
            out.update(at=torch.from_numpy(who))
            out.update(legal0=self.legal0[idx], real=self.real[idx])
        return {k: v.to(device) for k, v in out.items()}


def masked(logits, mask):
    return logits.float().masked_fill(~mask, -1e9).log_softmax(-1)


def pool_rows(logp, at, size):
    """Log of the summed probabilities belonging to each row."""
    top = torch.full((size,), -1e9, device=logp.device).scatter_reduce(0, at, logp.detach(), "amax")
    total = torch.zeros(size, device=logp.device).index_add(0, at, (logp - top[at]).exp())
    return total.clamp_min(1e-30).log() + top


def surprise(model, b, heat=1.0):
    """Per-row negative log-likelihoods: joint choice with and without targets or guessed moves."""
    model.band = b["band"]
    size = len(b["obs"])
    if "ok" in b:
        enc = model.encode_board(b["obs"][:, :1208])
        lp = (model.preview_logits(enc).float() / heat).log_softmax(-1)
        return dict(preview=-lp.masked_fill(~b["ok"], -1e9).logsumexp(-1))
    enc = model.encode_board(b["obs"])
    at, first = b["at"], b["first"]
    l0 = model.slot0_logits(enc) / heat
    sub = type(enc)(enc.board.index(at), None if enc.evidence is None else enc.evidence[at])
    l1 = model.slot1_logits(sub, first) / heat
    out = {}
    for name, real0, real1 in (
        ("full", True, True),
        ("shown", b["real"][:, 0], b["real"][at, 1]),
    ):
        # A label is never a guessed move; keep it legal even if the log named it oddly.
        keep0 = b["legal0"] & real0
        keep1 = (b["legal1"] & real1) | b["ids1"]
        lp0 = masked(l0, keep0 if name == "full" else keep0 | first_mask(b, size))[at, first]
        lp1 = masked(l1, keep1)
        for kind, ok0, ok1 in (
            ("", None, b["ids1"]),
            ("_target", b["first_exact"], b["exact1"]),
        ):
            joint = lp0 + lp1.masked_fill(~ok1, -1e9).logsumexp(-1)
            if ok0 is not None:
                joint = joint.masked_fill(~ok0, -1e9)
            out[name + kind] = -pool_rows(joint, at, size)
    return out


def first_mask(b, size):
    return torch.zeros_like(b["legal0"]).index_put(
        (b["at"], b["first"]), torch.tensor(True, device=b["at"].device)
    )


@torch.no_grad()
def switch_chance(model, b, heat=1.0):
    """Chance that the left slot switches."""
    model.band = b["band"]
    enc = model.encode_board(b["obs"])
    p0 = masked(model.slot0_logits(enc) / heat, b["legal0"]).exp()
    return p0[:, 40:46].sum(1)


@torch.no_grad()
def score(model, data, rows, device, heats=(1.0, 1.0, 1.0)):
    """Arrays per row for each measure (nan where it does not apply)."""
    names = ("full", "shown", "full_target", "shown_target", "preview", "switch")
    out = {k: np.full(len(data.kind), np.nan) for k in names}
    for kind in range(3):
        mine = rows[data.kind[rows] == kind]
        for i in range(0, len(mine), BATCH):
            idx = mine[i : i + BATCH]
            b = data.batch(idx, device)
            for k, v in surprise(model, b, heats[kind]).items():
                out[k][idx] = v.cpu().numpy()
            if kind == 1:
                p = switch_chance(model, b, heats[1]).cpu().numpy()
                # Slot 0's own label: every matching first choice is a switch, or none is.
                is_switch = (b["first"] >= 40) & (b["first"] < 46)
                total = torch.zeros(len(idx), device=device).index_add(
                    0, b["at"], is_switch.float()
                )
                n = torch.bincount(b["at"], minlength=len(idx))
                share = (total / n).cpu().numpy()
                sure = (share == 0) | (share == 1)
                out["switch"][idx] = np.where(sure, (p - share) ** 2, np.nan)
    return out


def fit_heats(model, data, device, limit=8000):
    """One temperature per task for the V5 baseline, on training people."""
    heats = []
    rng = np.random.default_rng(5)
    for kind, name in ((0, "preview"), (1, "shown"), (2, "full")):
        rows = data.rows(0, (kind,))
        rows = rng.permutation(rows)[:limit]
        grid = np.geomspace(0.5, 128, 33)
        cost = [np.nanmean(score(model, data, rows, device, (h, h, h))[name]) for h in grid]
        heats.append(float(grid[int(np.argmin(cost))]))
    return tuple(heats)


def train(name, lr, seed, epochs, device):
    readiness()
    torch.manual_seed(seed)
    torch.set_num_threads(2)
    data = Data()
    model, _ = tp.load(tp.PARENT, device)
    add_rating(model).requires_grad_(True).train()
    skip = ("value_head", "order_head", "order_prior", "opponent_head")
    params = [p for n, p in model.named_parameters() if not any(s in n for s in skip)]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01, fused=True)
    rng = np.random.default_rng(seed)
    turns, previews = data.rows(0, (1, 2)), data.rows(0, (0,))
    dev = data.rows(1)
    steps = math.ceil((len(turns) + len(previews)) / BATCH)
    history, best = [], math.inf
    for epoch in range(epochs + 1):
        begin, total = time.monotonic(), 0.0
        if epoch:
            model.train()
            jobs = [
                np.sort(x)
                for x in np.array_split(rng.permutation(turns), math.ceil(len(turns) / BATCH))
            ]
            jobs += [
                np.sort(x)
                for x in np.array_split(rng.permutation(previews), math.ceil(len(previews) / BATCH))
            ]
            for k, i in enumerate(rng.permutation(len(jobs))):
                now = (epoch - 1 + k / len(jobs)) / epochs
                rate = (
                    lr
                    * min(1, ((epoch - 1) * steps + k + 1) / 50)
                    * 0.5
                    * (1 + math.cos(math.pi * now))
                )
                for g in opt.param_groups:
                    g["lr"] = rate
                s = surprise(model, data.batch(jobs[i], device))
                # Half with every rebuilt move on offer, half among moves the player surely had.
                loss = (
                    s["preview"].mean()
                    if "preview" in s
                    else (s["full_target"] + s["shown_target"]).mean() / 2
                )
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                total += loss.detach()
        model.eval()
        got = score(model, data, dev, device)
        row = {k: round(float(np.nanmean(v[dev])), 4) for k, v in got.items()}
        mark = row["shown"] + row["full"]
        row.update(
            epoch=epoch,
            train=round(float(total) / max(1, steps), 4),
            seconds=round(time.monotonic() - begin, 1),
        )
        history.append(row)
        print(json.dumps(row), flush=True)
        if epoch and mark < best:
            best = mark
            atomic(
                dict(model=model.state_dict(), epoch=epoch, lr=lr, seed=seed, dev=row),
                OUT / f"{name}.pt",
            )
    save_json(OUT / f"{name}.json", history)


def interval(gain, who, draws=4000):
    ok = np.isfinite(gain)
    _, who = np.unique(who[ok], return_inverse=True)
    sums, counts = np.bincount(who, gain[ok]), np.bincount(who)
    pick = np.random.default_rng(9).integers(len(counts), size=(draws, len(counts)))
    lo, hi = np.quantile(sums[pick].sum(1) / counts[pick].sum(1), [0.025, 0.975])
    return dict(
        gain=round(float(gain[ok].mean()), 4),
        low=round(float(lo), 4),
        high=round(float(hi), 4),
        rows=int(ok.sum()),
        people=len(counts),
    )


def enough(data):
    t = data.kind == 1
    near = (data.rating >= RANGE[0]) & (data.rating < RANGE[1])
    tr, te = t & (data.split == 0), t & (data.split == 2)
    got = dict(
        turns=int(tr.sum()),
        people=len(set(data.who[tr & near])),
        range_turns=int((tr & near).sum()),
        test_people=len(set(data.who[te & near])),
        test_turns=int((te & near).sum()),
        switches=int(data.switch[te & near].sum()),
    )
    return got, all(got[k] >= v for k, v in MINIMUM.items())


def report(name, split, device):
    data = Data()
    base = load("v5", device)
    path = OUT / "v5_heats.json"
    if not path.exists():
        save_json(path, fit_heats(base, data, device))
    heats = tuple(json.loads(path.read_text()))
    rows = data.rows(split)
    old, new = score(base, data, rows, device, heats), score(load(name, device), data, rows, device)
    raw = score(base, data, rows, device)
    near = (data.rating[rows] >= RANGE[0]) & (data.rating[rows] < RANGE[1])
    turn, swap = data.kind[rows] == 1, data.kind[rows] == 2
    out = dict(model=name, split=split, heats=heats, enough=enough(data))
    for label, key, use in (
        ("MAIN shown moves, 1400-1649", "shown", turn & near),
        ("guard all ratings", "shown", turn),
        ("guard guessed moves left in", "full", turn & near),
        ("guard switch or not", "switch", turn & near),
        ("guard target", "target", turn & near),
        ("guard replacements", "full", swap & near),
        ("guard preview", "preview", (data.kind[rows] == 0) & near),
        ("all ratings, guessed moves left in", "full", turn),
        ("all ratings, switch or not", "switch", turn),
        ("all ratings, replacements", "full", swap),
        ("all ratings, preview", "preview", data.kind[rows] == 0),
    ):
        pick = rows[use]
        a, b, r = (
            (v["shown_target"] - v["shown"] if key == "target" else v[key])[pick]
            for v in (old, new, raw)
        )
        out[label] = dict(
            v5_raw=round(float(np.nanmean(r)), 4),
            v5=round(float(np.nanmean(a)), 4),
            human=round(float(np.nanmean(b)), 4),
            **interval(a - b, data.who[pick]),
        )
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("what", choices=("train", "dev", "test"))
    p.add_argument("names", nargs="+")
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--device", default="mps")
    a = p.parse_args()
    if a.what == "train":
        return train(a.names[0], a.lr, a.seed, a.epochs, a.device)
    for name in a.names:
        path = OUT / f"{a.what}_{name}.json"
        if a.what == "test" and (len(a.names) > 1 or list(OUT.glob("test_*.json"))):
            raise SystemExit("Test people are scored once, for one model")
        out = report(name, 1 if a.what == "dev" else 2, a.device)
        save_json(path, out)
        print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
