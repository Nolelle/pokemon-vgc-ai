"""Can the bot's value estimate call the winner of public games it did not play?

A public log hides both teams, so one random seat is rebuilt: its revealed moves and items are
kept and the rest is filled from public set priors. The same rebuilding is run on our own ranked
games, where the exact inputs are known, to measure what the filling costs.
Outcomes are attached after encoding and never reach the network.
"""

from __future__ import annotations

from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import pickle
import sys
import traceback

import numpy as np
import pikapro
import torch

from offline import diag_rosters as dr
from offline import diag_skills as sk
from offline import v5_coverage_pool as pool
from offline.v5_coverage_pool import species_id
from vgc.data import load_items, load_moves, load_natures, load_species
from vgc.mechanics_state import champions_max_pp
from vgc.rl.context_order import ContextOrder

OUT = dr.OUT
STATS = ("hp", "atk", "def", "spa", "spd", "spe")
DROP = {
    "inactive",
    "inactiveoff",
    "j",
    "l",
    "c",
    "raw",
    "html",
    "uhtml",
    "t:",
    "request",
    "n",
    "J",
    "L",
}


def seeded(tag):
    return int(hashlib.sha256(tag.encode()).hexdigest()[:12], 16)


class Seat:
    """The private half of the protocol for one side of a public log."""

    def __init__(self, side, name, members, brought):
        self.side, self.name = side, name
        self.mons = {}
        for forme, member in members.items():
            f = member.split("|")
            sp = [int(x or 0) for x in (f[6].split(",") + [""] * 6)[:6]]
            self.mons[pool.base_roster((forme,))[0]] = dict(
                forme=forme,
                sp=sp,
                nature=pool.to_id(f[5]),
                item=pool.to_id(f[2]),
                ability=pool.to_id(f[3]),
                base_ability=pool.to_id(f[3]),
                moves=[pool.to_id(m) for m in f[4].split(",") if m],
                used=Counter(),
                hp=100,
                status="",
                details=None,
                nick=None,
            )
        self.order = list(brought) + [s for s in self.mons if s not in brought]
        self.brought = list(brought)
        self.active = {"a": None, "b": None}
        self.offer_mega = False  # set by watchers; earlier studies ran without it

    def stats(self, mon, forme=None):
        base = load_species()[forme or mon["forme"]]["baseStats"]
        own = load_species()[mon["forme"]]["baseStats"]
        nature = load_natures().get(mon["nature"]) or {}
        out = {"hp": own["hp"] + 75 + mon["sp"][0]}
        for i, s in enumerate(STATS[1:], 1):
            v = base[s] + 20 + mon["sp"][i]
            if nature.get("plus") == s:
                v = v * 11 // 10
            elif nature.get("minus") == s:
                v = v * 9 // 10
            out[s] = v
        return out

    def condition(self, mon):
        if mon["hp"] <= 0:
            return "0 fnt"
        top = self.stats(mon)["hp"]
        now = min(top, max(1, round(top * mon["hp"] / 100)))
        return f"{now}/{top}" + (f" {mon['status']}" if mon["status"] else "")

    def pokemon(self, mon, active):
        forme = species_id(mon["details"]) if mon["details"] else mon["forme"]
        stats = self.stats(mon, forme if forme in load_species() else None)
        stats.pop("hp")
        return dict(
            ident=f"{self.side}: {mon['nick']}",
            details=mon["details"] or mon["preview"],
            condition=self.condition(mon),
            active=active,
            stats=stats,
            moves=mon["moves"],
            baseAbility=mon["base_ability"],
            item=mon["item"],
            pokeball="pokeball",
            ability=mon["ability"],
            commanding=False,
            reviving=False,
        )

    def request(self, preview=False):
        if preview:
            rows = [self.pokemon(m, i < 2) for i, m in enumerate(self.mons.values())]
            return {
                "teamPreview": True,
                "maxChosenTeamSize": 4,
                "side": {"name": self.name, "id": self.side, "pokemon": rows},
            }
        up = [self.active["a"], self.active["b"]]
        rest = [s for s in self.brought if s not in up]
        order = [s for s in up if s] + rest
        active = []
        for s in up:
            if s is None:
                continue
            moves = []
            for m in self.mons[s]["moves"]:
                d = load_moves()[m]
                top = pp(d)
                left = max(0, top - self.mons[s]["used"][m])
                moves.append(
                    dict(
                        move=d["name"],
                        id=m,
                        pp=left,
                        maxpp=top,
                        target=d.get("target", "normal"),
                        disabled=left == 0,
                    )
                )
            active.append({"moves": moves})
            stone = load_items().get(self.mons[s]["item"]) or {}
            users = {pool.to_id(u) for u in stone.get("itemUser") or []}
            if self.offer_mega and stone.get("megaStone") and self.mons[s]["forme"] in users:
                active[-1]["canMegaEvo"] = True
        return {
            "active": active,
            "side": {
                "name": self.name,
                "id": self.side,
                "pokemon": [self.pokemon(self.mons[s], s in up) for s in order],
            },
        }

    def line(self, p):
        """Follow one public line; returns it with this side's health in exact points."""
        kind = p[1]
        if kind == "swap":
            raise ValueError("position swap")
        if len(p) < 3 or not p[2].startswith(self.side) or kind in ("player", "teamsize", "poke"):
            return p
        slot = p[2][2] if len(p[2]) > 2 and p[2][2] in "ab" else None
        if kind in ("switch", "drag"):
            s = pool.base_roster((species_id(p[3]),))[0]
            mon = self.mons[s]
            mon.update(details=p[3], nick=p[2].split(": ", 1)[1])
            self.active[slot] = s
            return p[:4] + [self.health(mon, p[4])] + p[5:]
        mon = self.mons.get(self.active.get(slot)) if slot else None
        if mon is None:
            return p
        if kind in ("-damage", "-heal", "-sethp"):
            return p[:3] + [self.health(mon, p[3])] + p[4:]
        if kind == "faint":
            mon["hp"] = 0
        elif kind == "move" and not any(x.startswith("[from]") for x in p[4:]):
            mon["used"][pool.to_id(p[3])] += 1
        elif kind == "detailschange":
            mon["details"] = p[3]
            forme = load_species().get(species_id(p[3]))
            if forme:
                mon["ability"] = mon["base_ability"] = pool.to_id(
                    next(iter(forme["abilities"].values()))
                )
        elif kind == "-mega":
            self.offer_mega = False  # one per side and battle
        elif kind == "-status":
            mon["status"] = p[3]
        elif kind == "-curestatus":
            mon["status"] = ""
        elif kind == "-enditem":
            mon["item"] = ""
        elif kind == "-item":
            mon["item"] = pool.to_id(p[3])
        elif kind == "-ability":
            mon["ability"] = pool.to_id(p[3])
        return p

    def health(self, mon, field):
        words = field.split()
        if words[-1] == "fnt":
            mon["hp"] = 0
        else:
            now, top = words[0].rstrip("gyr").split("/")
            mon["hp"] = 100 * float(now) / float(top)
            mon["status"] = words[1] if len(words) > 1 else ""
        return self.condition(mon)


def pp(move):
    return champions_max_pp(pool.to_id(move["name"])) or int(move.get("pp") or 8)


def members_for(messages, side, forms):
    seen = pool.public_evidence(messages, side, forms)
    out, items = {}, set()
    for s in sorted(forms, key=lambda s: -len(seen[s]["items"])):
        facts = {"moves": Counter(seen[s]["moves"]), "items": Counter(seen[s]["items"])}
        rows = list(pool.prior_members(s, facts))
        rows = [r for r in rows if pool.to_id(r.split("|")[2]) not in items] or rows
        best = max(rows, key=lambda r: pool.evidence_score(r, facts))
        items.add(pool.to_id(best.split("|")[2]))
        out[s] = best
    return out


def observe(lines, side, name, model, truth=None, watch=None):
    """Value inputs at the start of every turn, from one rebuilt seat.

    watch(kind, turn, channel, obs, seat) also sees team preview and replacement requests.
    """
    messages = [["", *line.split("|")[1:]] for line in lines if line.startswith("|")]
    previews = {}
    for m in messages:
        if len(m) > 3 and m[1] == "poke" and m[2] == side:
            previews[species_id(m[3])] = m[3]
        if len(m) > 1 and (m[1] in ("replace", "-transform", "swap", "showteam")):
            raise ValueError(f"unsupported {m[1]}")
    forms = tuple(sorted(previews))
    if len(forms) != 6:
        raise ValueError("preview")
    members = truth or members_for(messages, side, forms)
    seat = Seat(side, name, members, [])
    seat.offer_mega = watch is not None
    for s, details in previews.items():
        row = load_species()[s]
        # Unnicknamed Pokemon are named after their base species (Indeedee-F is "Indeedee").
        seat.mons[pool.base_roster((s,))[0]].update(
            preview=details, nick=row.get("baseSpecies") or row["name"]
        )
    seen = []
    for m in messages:
        if len(m) > 3 and m[1] in ("switch", "drag") and m[2].startswith(side):
            s = pool.base_roster((species_id(m[3]),))[0]
            seat.mons[s]["nick"] = m[2].split(": ", 1)[1]
            if s not in seen:
                seen.append(s)
    rng = np.random.default_rng(seeded("".join(forms)))
    others = [s for s in seat.mons if s not in seen]
    seat.brought = seen + [others[i] for i in rng.permutation(len(others))][: 4 - len(seen)]
    packed = "]".join(members[s] for s in previews)
    channel = pikapro.rl.ChannelSession(
        "championsvgc", observation="rich", masks="factored", team=packed, username=name
    )
    history, rows = ContextOrder(), []

    def feed(parts):
        line = "|" + "|".join(parts[1:])
        channel.feed_many([line])
        history.observe([line])

    for m in messages:
        if len(m) < 2 or m[1] in DROP:
            continue
        if m[1] in ("win", "tie"):
            break
        feed(seat.line(m))
        if m[1] == "teampreview":
            feed(["", "request", json.dumps(seat.request(True), separators=(",", ":"))])
            if watch:
                watch("preview", 0, channel, np.array(channel.obs, dtype=np.float32), seat)
        if m[1] == "upkeep" and watch and rows:
            down = [bool(s) and seat.mons[s]["hp"] <= 0 for s in seat.active.values()]
            bench = [s for s in seat.brought if s not in seat.active.values()]
            if any(down) and sum(seat.mons[s]["hp"] > 0 for s in bench) > sum(down):
                request = {k: v for k, v in seat.request().items() if k != "active"}
                request["forceSwitch"] = down
                feed(["", "request", json.dumps(request, separators=(",", ":"))])
                obs = history.encode(channel.obs, int(side[1]) - 1)
                watch("replace", rows[-1][0], channel, np.array(obs, dtype=np.float32), seat)
        if m[1] == "turn":
            feed(["", "request", json.dumps(seat.request(), separators=(",", ":"))])
            obs = history.encode(channel.obs, int(side[1]) - 1)
            rows.append((int(m[2]), np.array(obs, dtype=np.float32)))
            if watch:
                watch("turn", int(m[2]), channel, rows[-1][1], seat)
    return rows


@torch.no_grad()
def judge(rows, model):
    obs = np.stack([o for _, o in rows])
    enc = model.encode_board(torch.from_numpy(obs).to(model.device))
    value, _ = model.value_from_context(enc.context)
    return value.cpu().numpy(), enc.context.cpu().numpy()


def health(obs):
    from vgc.rl.rust_policy import RICH_MON_WIDTH

    mons = obs[: 12 * RICH_MON_WIDTH].reshape(12, RICH_MON_WIDTH)
    own, foe = mons[:6], mons[6:]
    ours = float((own[:, 15] * (own[:, 14] > 0.5)).sum())
    seen = foe[:, 12] > 0.5
    theirs = float(foe[seen, 15].sum()) + max(0, 4 - int(seen.sum()))
    return ours / max(1e-6, ours + theirs)


def pack(tag, rows, model, extra):
    value, context = judge(rows, model)
    np.savez_compressed(OUT / "public" / f"{tag}.npz", context=context.astype(np.float16))
    return dict(
        tag=tag,
        **extra,
        turns=[t for t, _ in rows],
        value=[round(float(v + 1) / 2, 4) for v in value],
        health=[round(health(o), 4) for _, o in rows],
        balance=[sk.balance(o) for _, o in rows],
    )


def public_job(job):
    tag = job["id"]
    try:
        d = json.loads(Path(f"data/replays/gen9championsvgc2026regmd/{tag}.json").read_text())
        side = "p1" if seeded(tag) % 2 else "p2"
        me, foe = ("1", "2") if side == "p1" else ("2", "1")
        name = next(
            x.split("|")[3]
            for x in d["log"].split("\n")
            if x.startswith(f"|player|{side}|") and x.split("|")[3]
        )
        rows = observe(d["log"].split("\n"), side, name, None)
        extra = dict(
            me=job["p" + me],
            foe=job["p" + foe],
            rating=job["r" + me],
            foe_rating=job["r" + foe],
            won=job["w"] if me == "1" else 1 - job["w"],
            time=job["t"],
        )
        return pack(tag, rows, sk._MODELS["C"], extra)
    except Exception as e:
        return dict(
            tag=tag, skip=f"{type(e).__name__}: {str(e)[:80]}", trace=traceback.format_exc()[-600:]
        )


def spectator(messages, side):
    """Our own saved stream as a stranger would have seen it."""
    out, tops = [], {}
    for m in messages:
        if len(m) < 2 or m[1] == "request":
            continue
        m = list(map(str, m))
        at = {"switch": 4, "drag": 4, "-damage": 3, "-heal": 3, "-sethp": 3}.get(m[1])
        if at and m[2].startswith(side) and "/" in m[at]:
            words = m[at].split()
            now, top = map(int, words[0].split("/"))
            tops[m[2]] = top
            words[0] = f"{int(np.ceil(100 * now / top))}/100"
            m[at] = " ".join(words)
        out.append("|" + "|".join(m[1:]))
    return out


def own_job(g):
    """Exact inputs against rebuilt inputs, on a ranked game we played."""
    tag = g["tag"]
    try:
        bundle = json.loads(Path(g["state_path"]).read_text())
        side, team, name = (
            bundle["player_side"],
            bundle["own_packed_team"],
            bundle["player_username"],
        )
        channel = pikapro.rl.ChannelSession(
            "championsvgc", observation="rich", masks="factored", team=team, username=name
        )
        history, exact, turn, last = ContextOrder(), [], 0, 0
        for m in bundle["messages"]:
            if len(m) < 2:
                continue
            if m[1] in ("win", "tie"):
                break
            line = "|" + "|".join(map(str, m[1:]))
            channel.feed_many([line])
            history.observe([line])
            if m[1] == "turn":
                turn = int(m[2])
            if m[1] == "request" and '"active"' in line and turn > last:
                last = turn
                exact.append(
                    (
                        turn,
                        np.array(history.encode(channel.obs, int(side[1]) - 1), dtype=np.float32),
                    )
                )
        lines = spectator(bundle["messages"], side)
        truth = {pool.member_species(m): m for m in team.split("]")}
        out = dict(tag=tag, account=g["account"].lower(), won=g["won"])
        for label, rows in (
            ("exact", exact),
            ("true_sets", observe(lines, side, name, None, truth)),
            ("rebuilt", observe(lines, side, name, None)),
        ):
            value, _ = judge(rows, sk._MODELS["C"])
            out[label] = {
                t: round(float(v + 1) / 2, 4) for (t, _), v in zip(rows, value, strict=True)
            }
        return out
    except Exception as e:
        return dict(
            tag=tag, skip=f"{type(e).__name__}: {str(e)[:80]}", trace=traceback.format_exc()[-600:]
        )


def check(count):
    games = [g for g in dr.load_games() if g["v5"]]
    rng = np.random.default_rng(31)
    jobs = [
        {k: g[k] for k in ("tag", "account", "won", "state_path")}
        for g in (games[i] for i in rng.permutation(len(games))[:count])
    ]
    done = sk.collect("public_check", own_job, jobs, lambda j: j["tag"], chunk=4)
    print(Counter(r.get("skip", "ok") for r in done.values()).most_common(8))
    rows = [
        (r["exact"][t], r["true_sets"][t], r["rebuilt"][t], r["won"], int(t))
        for r in done.values()
        if "skip" not in r
        for t in r["exact"]
        if t in r["rebuilt"] and t in r["true_sets"]
    ]
    a = np.array(rows, float)
    for lo, hi in ((1, 1), (2, 3), (4, 5), (6, 99), (1, 99)):
        x = a[(a[:, 4] >= lo) & (a[:, 4] <= hi)]
        print(
            f"turns {lo}-{hi} n={len(x)}",
            *(
                f"{n}: r={np.corrcoef(x[:, 0], x[:, i])[0, 1]:.3f} mean gap={(x[:, i] - x[:, 0]).mean():+.3f} abs={np.abs(x[:, i] - x[:, 0]).mean():.3f} auc={sk.auc(x[:, i], x[:, 3]):.3f}"
                for n, i in (("true sets", 1), ("rebuilt", 2))
            ),
            f"exact auc={sk.auc(x[:, 0], x[:, 3]):.3f}",
        )


def run(count):
    (OUT / "public").mkdir(exist_ok=True)
    games = pickle.loads((OUT / "public_games.pkl").read_bytes())
    order = sorted(games, key=lambda r: hashlib.sha256(("s" + r["id"]).encode()).hexdigest())
    pairs, jobs = defaultdict(int), []
    for r in order:  # at most three games per pair of players
        key = tuple(sorted((r["p1"], r["p2"])))
        pairs[key] += 1
        if pairs[key] <= 3 and r["turns"] >= 2:
            jobs.append(r)
    print(len(jobs), "eligible", flush=True)
    done = sk.collect("public", public_job, jobs[:count], lambda j: j["id"], chunk=8)
    print(Counter(r.get("skip", "ok") for r in done.values()).most_common(8))


if __name__ == "__main__":
    {"check": check, "run": run}[sys.argv[1]](int(sys.argv[2]))
