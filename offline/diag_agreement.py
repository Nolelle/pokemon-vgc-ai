"""When ordinary players act as the bot would, do they do better or worse than expected?

For each public game the rebuilt seat is shown to the bot at preview and at every turn. We record
whether the player's visible lead or action matches the bot's first choice. Actions are scored by
how the calibrated winning chance moved by the next turn (or the result). Observational: players
who agree may differ in skill, so rating enters the expectation and players are the cluster.
"""

from __future__ import annotations

from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import pickle

import numpy as np
import pikapro

from offline import diag_leak as leak
from offline import diag_public as dp
from offline import diag_rosters as dr
from offline import diag_skills as sk
from offline import v5_coverage_pool as pool
from selfplay.v5_teacher import save_json
from vgc.data import load_moves

SPACE = pikapro.ActionSpace("championsvgc")


def actions(messages, side):
    """Turn -> slot -> (kind, id) for choices that visibly executed."""
    out, turn, fainted, closed = defaultdict(dict), 0, set(), True
    for m in messages:
        if len(m) < 2:
            continue
        kind = m[1]
        if kind == "turn":
            turn, fainted, closed = int(m[2]), set(), False
        elif kind == "upkeep":
            closed = True
        elif turn and not closed and len(m) > 3 and m[2].startswith(side):
            slot = m[2][2:3]
            if slot not in ("a", "b"):
                continue
            if kind == "move" and slot not in out[turn] and not any("[from]" in x for x in m[4:]):
                out[turn][slot] = ("move", pool.to_id(m[3]))
            elif kind == "switch" and slot not in out[turn] and slot not in fainted:
                out[turn][slot] = ("switch", pool.base_roster((pool.species_id(m[3]),))[0])
            elif kind in ("drag", "cant"):
                out[turn].setdefault(slot, ("unknown", ""))
        elif kind == "faint" and m[2].startswith(side):
            fainted.add(m[2][2])
    return out


def group(action):
    kind, name = action
    if kind == "switch":
        return "switch"
    d = load_moves().get(name) or {}
    if d.get("volatileStatus") == "protect" or d.get("stallingMove"):
        return "protect"
    return "status move" if d.get("category") == "Status" else "attack"


class Watch:
    """Wraps the channel used by dp.observe to ask the bot at each request."""

    def __init__(self, model):
        self.model, self.rows, self.preview = model, {}, None

    def turn(self, channel, obs, seat, turn):
        pairs, _, _ = self.model.top_joint_actions(
            obs, channel.mask, channel.min_switches, SPACE, limit=1
        )
        wire = str(channel.choice(list(pairs[0]))).removeprefix("/choose ").split(",")
        request = seat.request()
        order = [
            pool.base_roster((dp.species_id(p["details"]),))[0] for p in request["side"]["pokemon"]
        ]
        slots = [s for s in ("a", "b") if seat.active[s]]
        parts = [w for w in wire if w.strip() != "pass"] if len(slots) == 1 else wire
        out = {}
        for i, (slot, part) in enumerate(zip(slots, parts, strict=False)):
            t = part.split()
            if t[0] == "switch":
                name = t[1]
                out[slot] = (
                    "switch",
                    order[int(name) - 1]
                    if name.isdigit()
                    else pool.base_roster((pool.to_id(name),))[0],
                )
            elif t[0] == "move":
                if t[1].isdigit() and int(t[1]) > len(request["active"][i]["moves"]):
                    continue
                moves = request["active"][i]["moves"]
                out[slot] = (
                    "move",
                    moves[int(t[1]) - 1]["id"] if t[1].isdigit() else pool.to_id(t[1]),
                )
        self.rows[turn] = out


def bot_view(lines, side, name, model):
    """Re-run the rebuilt seat, asking the bot for its preview order and each turn's action."""
    watch, made = Watch(model), {}
    real_channel, real_seat, real_order = pikapro.rl.ChannelSession, dp.Seat, dp.ContextOrder

    def channel(*a, **k):
        made["channel"] = real_channel(*a, **k)
        return made["channel"]

    def seat(*a, **k):
        made["seat"] = real_seat(*a, **k)
        return made["seat"]

    class Order(real_order):
        def encode(self, obs, index, **k):
            out = np.array(super().encode(obs, index, **k), dtype=np.float32)
            made["last"] = out
            return out

    class Rl:
        ChannelSession = staticmethod(channel)

    class Shim:
        rl = Rl

    saved = dp.pikapro, dp.Seat, dp.ContextOrder
    dp.pikapro, dp.Seat, dp.ContextOrder = Shim, seat, Order
    try:
        original = Order.observe

        def observe(self, new):
            result = original(self, new)
            for line in new:
                if line.startswith("|request|"):
                    c, s = made["channel"], made["seat"]
                    obs = Order.encode(self, c.obs, int(side[1]) - 1)
                    if '"teamPreview":true' in line:
                        i = int(
                            model.preview_logits(
                                model.encode_board(dp.torch.from_numpy(obs[None]))
                            ).argmax()
                        )
                        order = str(SPACE.decode(SPACE.joint_size + i))
                        digits = [int(x) for x in order if x.isdigit()][:4]
                        names = list(s.mons)
                        watch.preview = [names[d - 1] for d in digits]
                    else:
                        watch.turn(c, obs, s, len(watch.rows) + 1)
            return result

        Order.observe = observe
        with dp.torch.no_grad():
            rows = dp.observe(lines, side, name, model)
    finally:
        dp.pikapro, dp.Seat, dp.ContextOrder = saved
    return watch, [t for t, _ in rows]


def job(r):
    tag = r["id"]
    try:
        d = json.loads((Path("data/replays/gen9championsvgc2026regmd") / f"{tag}.json").read_text())
        side = "p1" if dp.seeded(tag) % 2 else "p2"
        lines = d["log"].split("\n")
        name = next(
            x.split("|")[3] for x in lines if x.startswith(f"|player|{side}|") and x.split("|")[3]
        )
        watch, turns = bot_view(lines, side, name, sk._MODELS["C"])
        messages = [["", *x.split("|")[1:]] for x in lines if x.startswith("|")]
        lead = dr.opening(messages, side)
        done = actions(messages, side)
        return dict(
            tag=tag,
            bot_pick=watch.preview,
            pick=lead,
            turns={
                t: {s: [done[t][s], watch.rows.get(n + 1, {}).get(s)] for s in done[t]}
                for n, t in enumerate(turns)
            },
        )
    except Exception as e:
        return dict(tag=tag, skip=f"{type(e).__name__}: {str(e)[:90]}")


def report():
    public = {
        r["tag"]: r
        for r in map(json.loads, (dr.OUT / "public.jsonl").read_text().splitlines())
        if "skip" not in r
    }
    rows = [r for r in map(json.loads, (dr.OUT / "agreement.jsonl").read_text().splitlines())]
    print(Counter(r.get("skip", "ok") for r in rows).most_common(5))

    def elo(g):
        a, b = g["rating"], g["foe_rating"]
        return 1 / (1 + 10 ** ((b - a) / 400)) if a and b else 0.5

    curve = leak.curves(
        [
            (t, v, g["won"], elo(g))
            for g in public.values()
            for t, v in zip(g["turns"], g["value"], strict=True)
        ]
    )
    leads, moves = [], []
    for r in rows:
        if "skip" in r:
            continue
        g = public[r["tag"]]
        if r["pick"]:
            same = set(r["pick"][:2]) == set(r["bot_pick"][:2])
            leads.append(
                dict(
                    account=g["me"],
                    same=same,
                    won=g["won"],
                    gain=g["won"] - elo(g),
                    hit4=len(set(r["pick"]) & set(r["bot_pick"])),
                    full=len(r["pick"]) == 4,
                )
            )
        path = dict(leak.path(curve, g["turns"], g["value"], g["won"], elo(g)))
        order = sorted(path)
        for t, slots in r["turns"].items():
            t = int(t)
            if t not in path:
                continue
            gain = path[order[order.index(t) + 1]] - path[t]
            known = [(tuple(a), tuple(b)) for a, b in slots.values() if b and a[0] != "unknown"]
            if len(known) != len(slots) or not known:
                continue
            for a, b in known:
                moves.append(
                    dict(
                        account=g["me"], turn=t, same=a == b, did=group(a), bot=group(b), gain=gain
                    )
                )
    out = {}

    def gap(name, x, key="gain"):
        yes, no = [r for r in x if r["same"]], [r for r in x if not r["same"]]
        if min(len(yes), len(no)) < 100:
            return

        def f(z):
            a = [r[key] for r in z if r["same"]]
            b = [r[key] for r in z if not r["same"]]
            return np.mean(a) - np.mean(b) if a and b else np.nan

        out[name] = dict(
            n=len(x),
            agree=round(len(yes) / len(x), 3),
            same=round(float(np.mean([r[key] for r in yes])), 4),
            different=round(float(np.mean([r[key] for r in no])), 4),
            gap=sk.interval(x, f, 600),
        )

    gap("lead pair, result beyond rating", leads)
    for lo, hi in ((1, 1), (2, 3), (4, 5), (6, 99)):
        gap(f"action turns {lo}-{hi}", [m for m in moves if lo <= m["turn"] <= hi])
    kinds = ("attack", "protect", "switch", "status move")
    for a in kinds:
        for b in kinds:
            x = [m for m in moves if m["did"] == a and m["bot"] == b and not m["same"]]
            if len(x) >= 150:
                out[f"bot wanted {b}, player chose {a}"] = dict(
                    n=len(x),
                    gain=[
                        round(v, 4)
                        for v in sk.interval(x, lambda z: np.mean([m["gain"] for m in z]), 600)
                    ],
                )
    out["share of actions"] = {
        k: [round(float(np.mean([m[w] == k for m in moves])), 3) for w in ("did", "bot")]
        for k in kinds
    }
    save_json(dr.OUT / "agreement.json", out)
    for k, v in out.items():
        print(k, json.dumps(v))


def main():
    keep = {
        r["tag"]
        for r in map(json.loads, (dr.OUT / "public.jsonl").read_text().splitlines())
        if "skip" not in r
    }
    jobs = [r for r in pickle.loads((dr.OUT / "public_games.pkl").read_bytes()) if r["id"] in keep]
    jobs.sort(key=lambda r: hashlib.sha256(r["id"].encode()).hexdigest())
    sk.init()
    with (dr.OUT / "agreement.jsonl").open("w") as f:
        for r in jobs:
            f.write(json.dumps(job(r)) + "\n")
    report()


if __name__ == "__main__":
    main()
