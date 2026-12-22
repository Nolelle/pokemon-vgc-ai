"""Turn people's public games into choices to learn from: moves, switches, replacements, preview.

Each seat is rebuilt by diag_public.observe, so the network sees what it would see in play. A label
is the set of legal joint actions that agree with what the log shows. Hidden parts stay open: a
Pokemon knocked out before acting leaves its slot unknown, and forced or called moves are unknown.
Players are split once by account; a training seat never faces a held-out person.

    python -m offline.human_labels build | counts
"""

from __future__ import annotations

from collections import Counter, defaultdict
import hashlib
import itertools
import json
from multiprocessing import get_context
import os
from pathlib import Path
import sys

import numpy as np
import pikapro

from offline import diag_public as dp
from offline import human_accounts as ha
from offline import v5_coverage_pool as pool
from vgc.data import load_moves
from vgc.rl.rust_policy import _PROTECT_MOVES

OUT = ha.OUT
CAP = 20  # seats per account
SPACE = pikapro.ActionSpace("championsvgc")
S = SPACE.slot_size
MOVES = [""] + [pool.to_id(n) for n in pikapro.names("moves", "championsvgc")]
SPECIES = [pool.to_id(n) for n in pikapro.names("species", "championsvgc")]
ORDERS = np.array(list(itertools.permutations(range(6), 4)))
SLOTS = ("a", "b")
REDIRECT = ("followme", "ragepowder", "spotlight")
# choice number of each target variant: none, foe a, foe b, own a, own b
PLACES = {("foe", "a"): 1, ("foe", "b"): 2, ("own", "a"): 3, ("own", "b"): 4}


def row_species(obs):
    ids = obs[: 6 * 95].reshape(6, 95)[:, 0].astype(int)
    return [pool.base_roster((SPECIES[i - 1],))[0] if i > 0 else "" for i in ids]


def choices(messages, side):
    """(turn, phase) -> slot -> what the log shows that slot was told to do."""
    out, turn, phase = defaultdict(dict), 0, "turn"
    encored, mega = set(), set()
    moved = down = redirected = False
    for m in messages:
        if len(m) < 2:
            continue
        kind = m[1]
        if kind == "turn":
            turn, phase = int(m[2]), "turn"
            moved = down = redirected = False
            mega = set()
            for s in encored:
                out[turn, "turn"][s] = None
            continue
        if kind == "upkeep":
            phase = "replace"
            continue
        if not turn or len(m) < 3 or m[2][:2] not in ("p1", "p2"):
            continue
        ours, slot = m[2].startswith(side), m[2][2:3]
        if (
            kind == "-singleturn"
            and len(m) > 3
            and pool.to_id(m[3].replace("move: ", "")) in REDIRECT
        ):
            redirected = True
        if kind == "faint":
            down = True
            if ours:
                encored.discard(slot)
        if kind in ("move", "cant"):
            moved = True
        if not ours or slot not in SLOTS:
            continue
        book = out[turn, phase]
        if kind == "-mega":
            mega.add(slot)
        elif kind == "-start" and len(m) > 3 and pool.to_id(m[3].replace("move: ", "")) == "encore":
            encored.add(slot)
            book.setdefault(slot, None)
        elif kind == "-end" and len(m) > 3 and pool.to_id(m[3].replace("move: ", "")) == "encore":
            encored.discard(slot)
        elif kind == "move":
            name = pool.to_id(m[3])
            if slot in book:
                continue
            if any("[from]" in x for x in m[4:]) or name == "struggle":
                book[slot] = None
                continue
            target = None
            aim = m[4] if len(m) > 4 else ""
            single = load_moves().get(name, {}).get("target") in ("normal", "any", "adjacentFoe")
            if single and aim[2:3] in SLOTS and not (down or redirected):
                target = PLACES["own" if aim.startswith(side) else "foe", aim[2]]
            book[slot] = dict(kind="move", id=name, mega=slot in mega, target=target)
        elif kind == "switch":
            species = pool.base_roster((pool.species_id(m[3]),))[0]
            encored.discard(slot)
            if phase == "replace" or not moved:
                book.setdefault(slot, dict(kind="switch", id=species))
            else:
                book.setdefault(slot, None)
        elif kind in ("drag", "cant"):
            book.setdefault(slot, None)
            if kind == "drag":
                encored.discard(slot)
    return out


def consistent(label, slot, obs, legal, species):
    """(matching choices, matching choices with the seen target) among one slot's legal ones."""
    if label is None:
        return legal.copy(), legal.copy()
    ids = np.zeros(S, bool)
    if label["kind"] == "switch":
        for k, name in enumerate(species):
            ids[40 + k] = name == label["id"]
        return ids & legal, ids & legal
    mon = obs[: 6 * 95].reshape(6, 95)
    row = np.flatnonzero(mon[:, 3] == slot + 1)
    if len(row) != 1:
        return ids, ids
    exact = np.zeros(S, bool)
    for j, move in enumerate(mon[row[0], 4:8].astype(int)):
        if move and MOVES[move] == label["id"]:
            first = 10 * j + 5 * label["mega"]
            ids[first : first + 5] = True
            exact[first + label["target"] if label["target"] else slice(first, first + 5)] = True
    ids, exact = ids & legal, exact & legal
    return ids, exact if exact.any() else ids


def seat_rows(game, side, folder):
    d = json.loads((Path(folder) / f"{game['id']}.json").read_text())
    lines = d["log"].split("\n")
    name = next(
        x.split("|")[3] for x in lines if x.startswith(f"|player|{side}|") and x.split("|")[3]
    )
    messages = [["", *x.split("|")[1:]] for x in lines if x.startswith("|")]
    labels, rows, skip = choices(messages, side), [], Counter()
    forms = tuple(sorted(pool.species_id(m[3]) for m in messages if m[1:3] == ["poke", side]))
    shown = {
        pool.base_roster((s,))[0]: v["moves"]
        for s, v in pool.public_evidence(messages, side, forms).items()
    }
    seen, lead = [], []
    for m in messages:
        if len(m) > 3 and m[1] in ("switch", "drag") and m[2].startswith(side):
            s = pool.base_roster((pool.species_id(m[3]),))[0]
            if s not in seen:
                seen.append(s)
            if len(lead) < 2:
                lead.append(s)

    def watch(kind, turn, channel, obs, seat):
        species = row_species(obs)
        if kind == "preview":
            at = {s: i for i, s in enumerate(species)}
            if len(lead) < 2 or not set(seen) <= set(at) or len(seen) > 4:
                skip["preview"] += 1
                return
            a, b = sorted(at[s] for s in lead)
            ok = (np.sort(ORDERS[:, :2], 1) == (a, b)).all(1)
            for s in seen:
                ok &= (ORDERS == at[s]).any(1)
            rows.append(dict(kind=0, turn=0, obs=np.pad(obs, (0, 1449 - len(obs))), preview=ok))
            return
        said = labels.get((turn, kind), {})
        mask = np.asarray(channel.mask).astype(bool)[: 2 * S]
        mons = obs[: 6 * 95].reshape(6, 95)
        want, any_known = [], False
        for i in range(2):
            label = said.get(SLOTS[i])
            any_known |= label is not None
            want.append(consistent(label, i, obs, mask[i * S : (i + 1) * S], species))
        if not any_known:
            skip[kind + " unseen"] += 1
            return
        if not all(w[0].any() for w in want):
            skip[kind + " not legal"] += 1
            return
        firsts = np.flatnonzero(want[0][0])
        n = len(firsts)
        second = np.asarray(
            SPACE.pair_mask(
                np.broadcast_to(np.asarray(channel.mask)[None], (n, len(channel.mask))),
                np.full(n, channel.min_switches, np.uint8),
                firsts,
            )
        ).astype(bool)
        ids = second & want[1][0]
        if not ids.any():
            skip[kind + " not legal"] += 1
            return
        # Moves this player was seen to have; the rest of the rebuilt set is a guess.
        real = np.ones((2, S), bool)
        for i in range(2):
            for r in np.flatnonzero(mons[:, 3] == i + 1)[:1]:
                for j2, move in enumerate(mons[r, 4:8].astype(int)):
                    if MOVES[move] not in shown.get(species[r], ()):
                        real[i, 10 * j2 : 10 * j2 + 10] = False
        moves = [said.get(s) for s in SLOTS]
        rows.append(
            dict(
                kind=1 if kind == "turn" else 2,
                turn=turn,
                obs=obs,
                legal0=mask[:S],
                first=firsts,
                first_exact=want[0][1][firsts],
                legal1=second,
                ids1=ids,
                exact1=second & want[1][1],
                real=real,
                switch=sum(bool(x) and x["kind"] == "switch" for x in moves),
                seen=sum(x is not None for x in moves),
                protect=sum(
                    bool(x) and x["kind"] == "move" and x["id"] in _PROTECT_MOVES for x in moves
                ),
            )
        )

    dp.observe(lines, side, name, None, watch=watch)
    return rows, skip


def job(j):
    try:
        rows, skip = seat_rows(j["game"], j["side"], j["folder"])
        return j, rows, dict(skip)
    except Exception as e:
        return j, [], {f"seat: {type(e).__name__}: {str(e)[:40]}": 1}


def load_games():
    """All games once, with the folder they are saved in."""
    out = {}
    for folder in (ha.REPLAYS, OUT / "replays"):
        for path in sorted(folder.glob("*.json")):
            if path.stem not in out and (g := ha.read(path)):
                out[path.stem] = dict(g, folder=str(folder))
    return list(out.values())


def choose(games, accounts):
    """Capped seats of teaching accounts; people held out never face a training seat."""
    seats = defaultdict(list)
    for g in games:
        for side, foe in (("p1", "p2"), ("p2", "p1")):
            me, other = g["sides"][side], g["sides"][foe]
            a, b = accounts[me["account"]], accounts[other["account"]]
            if a["why"] or me["rating"] is None:
                continue
            if a["split"] == "train" and not b["why"] and b["split"] != "train":
                continue
            order = hashlib.sha256((g["id"] + side).encode()).hexdigest()
            seats[me["account"]].append((order, g, side, a["split"]))
    jobs = []
    for account, rows in sorted(seats.items()):
        for _, g, side, split in sorted(rows, key=lambda r: r[0])[:CAP]:
            jobs.append(
                dict(
                    game=g,
                    side=side,
                    folder=g["folder"],
                    split=split,
                    account=account,
                    rating=g["sides"][side]["rating"],
                )
            )
    return jobs


def _init():
    os.nice(10)


def build():
    games = load_games()
    accounts = ha.judge(games)
    (OUT / "accounts.json").write_text(json.dumps(accounts))
    jobs = choose(games, accounts)
    print(len(games), "games,", len(jobs), "seats", flush=True)
    names = sorted({j["account"] for j in jobs})
    number = {n: i for i, n in enumerate(names)}
    pairs, previews, lost = [], [], Counter()
    obs, meta, legal0, real = [], [], [], []
    with get_context("spawn").Pool(4, _init) as workers:
        for i, (j, got, skip) in enumerate(workers.imap(job, jobs, chunksize=16)):
            lost.update(skip)
            for r in got:
                n = len(meta)
                obs.append(r["obs"].astype(np.float32))
                meta.append(
                    (
                        i,
                        number[j["account"]],
                        j["rating"],
                        ("train", "dev", "test").index(j["split"]),
                        r["kind"],
                        r["turn"],
                        r.get("switch", 0),
                        r.get("seen", 0),
                        r.get("protect", 0),
                    )
                )
                legal0.append(r.get("legal0", np.zeros(S, bool)))
                real.append(r.get("real", np.ones((2, S), bool)))
                if r["kind"] == 0:
                    previews.append((n, r["preview"]))
                else:
                    pairs.append(
                        (
                            np.full(len(r["first"]), n),
                            r["first"],
                            r["first_exact"],
                            r["legal1"],
                            r["ids1"],
                            r["exact1"],
                        )
                    )
            if i % 2000 == 0:
                print(i, "of", len(jobs), len(meta), "rows", flush=True)
    joined = [np.concatenate([p[k] for p in pairs]) for k in range(6)]
    np.savez(
        OUT / "labels.npz",
        obs=np.stack(obs),
        meta=np.array(meta, np.int64),
        legal0=np.stack(legal0),
        real=np.stack(real),
        preview_row=np.array([p[0] for p in previews]),
        preview_ok=np.stack([p[1] for p in previews]),
        **dict(
            zip(("row", "first", "first_exact", "legal1", "ids1", "exact1"), joined, strict=True)
        ),
    )
    (OUT / "seats.json").write_text(
        json.dumps([dict(id=j["game"]["id"], side=j["side"], account=j["account"]) for j in jobs])
    )
    print(lost.most_common(25))


def counts():
    m = np.load(OUT / "labels.npz")["meta"]
    game, who, rating, split, kind, turn, switch, seen, protect = m.T
    for name, lo, hi in (
        ("all", 0, 9999),
        ("<1300", 0, 1300),
        ("1300-1399", 1300, 1400),
        ("1400-1549", 1400, 1550),
        ("1550+", 1550, 9999),
        ("V5 range 1400-1649", 1400, 1650),
    ):
        for s, label in enumerate(("train", "dev", "test")):
            k = (rating >= lo) & (rating < hi) & (split == s)
            t = k & (kind == 1)
            print(
                f"{name:20}{label:6} people {len(set(who[k])):5} games {len(set(game[k])):6} turns {t.sum():6} actions {seen[t].sum():6} switches {switch[t].sum():5} protects {protect[t].sum():5} replacements {(k & (kind == 2)).sum():5} previews {(k & (kind == 0)).sum():5}"
            )
    ids = {s: set(who[split == s]) for s in range(3)}
    print(
        "people in two splits", len(ids[0] & ids[1]) + len(ids[0] & ids[2]) + len(ids[1] & ids[2])
    )


if __name__ == "__main__":
    {"build": build, "counts": counts}[sys.argv[1]]()
