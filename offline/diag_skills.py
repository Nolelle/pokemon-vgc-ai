"""Diagnosis step 2: skill report on saved ranked positions (public information only).

Scores V4 A, V5 C and V5 C with search on positions the ranked bot reached:
opponent prediction, judging who is ahead, and finishing won games.
"""

from __future__ import annotations

from collections import Counter, defaultdict
import json
from multiprocessing import get_context
import os
from pathlib import Path
import traceback
from unittest.mock import patch

import numpy as np
import torch

from offline import audit_ladder_decisions as audit
from offline import diag_branches as branch
from offline import diag_rosters as dr
from offline import v5_diagnose_priors as pr
from offline import v5_reply_study as study
from offline import v5_diagnose_regret as census
from offline.v5_diagnose_value import public_hp_prediction
from offline.v5_opening_study import CHECKPOINT, LADDER_SHA256
from selfplay.v5_teacher import digest, save_json
from vgc.rl import rust_search as search
from vgc.rl.rust_policy import RICH_MON_WIDTH
from vgc.rl.v5_live import load_live_rust_policy

V4 = Path("runs/v5_extended/12600000/A/policy_1500000.pt")
OUT = dr.OUT
SEED = 20261223
PER_ACCOUNT = 3
FINISHES = 64
_MODELS = {}


def init():
    os.nice(5)
    torch.set_num_threads(1)
    if digest(CHECKPOINT) != LADDER_SHA256:
        raise ValueError("Ranked checkpoint changed")
    _MODELS["C"] = load_live_rust_policy(CHECKPOINT, device="cpu", auto_expand_dex=False)
    _MODELS["A"] = load_live_rust_policy(V4, device="cpu", auto_expand_dex=False)


_raw_choice = census.raw_choice


def _raw_with_obs(battle, channel, space, history, model):
    from vgc.rl.live_mirror import mirror_side

    side = 0 if mirror_side(battle) == "p1" else 1
    raw = _raw_choice(battle, channel, space, history, model)
    return dict(raw, obs=np.array(history.encode(channel.obs, side), dtype=np.float32))


def replay(*args):
    """The earlier study's checked public replay, also handing over the model's own input."""
    with patch.object(census, "raw_choice", _raw_with_obs):
        return census.replay(*args)


def sample_games(per_account=PER_ACCOUNT):
    """At most three random V5 games per opposing account."""
    groups = defaultdict(list)
    for g in dr.load_games():
        if g["v5"]:
            groups[g["account"].lower()].append(g)
    rng = np.random.default_rng(SEED)
    out = []
    for account in sorted(groups):
        rows = groups[account]
        out += [rows[i] for i in rng.permutation(len(rows))[:per_account]]
    return out


def balance(obs):
    """Our living Pokemon minus theirs, counting unseen brought opponents as alive."""
    mons = obs[: 12 * RICH_MON_WIDTH].reshape(12, RICH_MON_WIDTH)
    own, foe = mons[:6], mons[6:]
    ours = int(((own[:, 14] > 0.5) & (own[:, 15] > 0)).sum())
    seen = foe[:, 12] > 0.5
    return ours - (4 - int((seen & (foe[:, 15] <= 0)).sum()))


def prediction(worlds, components):
    """How a model's opponent forecast treats what the opponent was then seen to do."""
    known = [c["kind"] != "unknown" for c in components]
    joint = all(known)
    out = {}
    total = sum(w.weight for w in worlds)
    for name in ("list24", "list8"):
        mass, hit_mass, listed = defaultdict(float), 0.0, False
        for w in worlds:
            root, side = w.root, w.root.opp_side_idx
            if root.battle.request_kind(side) == "wait":
                continue
            moves, species = search._extract_rust_request_meta(root.battle.request(side))
            wires = list(w.fetched) if name == "list24" else list(w.selected)
            if not wires:
                continue
            p = pr.priors(wires, w.fetched)
            for wire, q in zip(wires, p, strict=True):
                sig = audit.wire_signature(wire, moves, species)
                ok = all(
                    audit.matches(c, s) for c, s, k in zip(components, sig, known, strict=True) if k
                )
                listed |= ok
                hit_mass += ok * q * w.weight / total
                mass[tuple(pr.semantic(s) for s in sig)] += q * w.weight / total
        top = max(mass, key=mass.get) if mass else None
        right = None
        if joint and top is not None:
            right = all(
                c["kind"] == t[0]
                and (
                    c["kind"] == "pass"
                    or (c["kind"] == "switch" and search._base_species_id(c["id"]) == t[1])
                    or (c["kind"] == "move" and (c["id"], c["mega"]) == t[1:])
                )
                for c, t in zip(components, top, strict=True)
            )
        out[name] = dict(
            listed=bool(listed), p_true=hit_mass, confidence=mass.get(top, 0.0), right=right
        )
    return dict(joint=joint, **out)


def score_game(job):
    game, weak = job
    try:
        bundle = json.loads(Path(game["state_path"]).read_text())
        traces = json.loads(Path(game["trace_path"]).read_text())
        records, markers, labels, _ = audit.protocol_evidence(bundle)
        decisions = bundle["decisions"]
        latest = {d["turn"]: i for i, d in enumerate(decisions) if d["phase"] == "move"}
        led = []

        def analyze(battle, memory, history, raw, i, decision):
            obs = raw["obs"]
            row = dict(
                values={
                    k: float((m.values_from_obs(obs[None])[0] + 1) / 2) for k, m in _MODELS.items()
                },
                hp=public_hp_prediction(obs),
                balance=balance(obs),
            )
            note = traces[i].get("notes", {}).get("rust_decision", {})
            if note.get("search_value") is not None:
                row["values"]["C+search"] = (float(note["search_value"]) + 1) / 2
            label = records.get(markers.get(decision["observation_cutoff"]))
            team = bundle["own_packed_team"]
            if label is not None and label["turn"] == decision["turn"]:
                components = audit.observed_components(label, labels)
                if any(c["kind"] != "unknown" for c in components):
                    row["prediction"] = {}
                    for name, model in _MODELS.items():
                        worlds, _, _ = study.capture_candidates(
                            battle, team, model, memory, history
                        )
                        used = [w for w in worlds if w.used]
                        row["prediction"][name] = prediction(used, components)
            if row["balance"] >= 2 and not led:
                led.append(i)
                mirror, worlds = branch.hypotheses(battle, team, memory, history)
                try:
                    row["finish"] = {
                        name: float(
                            branch.finish(worlds, model, _MODELS["C"], FINISHES, SEED + i).mean()
                        )
                        for name, model in _MODELS.items()
                    }
                finally:
                    mirror.close()
            return row

        rows = replay(bundle, traces, _MODELS["C"], sorted(latest.values()), analyze)
        rows = [dict(r, won=game["won"], account=game["account"].lower(), weak=weak) for r in rows]
        return dict(tag=game["tag"], rows=rows)
    except Exception:
        return dict(tag=game["tag"], error=traceback.format_exc())


def collect(name, function, jobs, key, chunk=1):
    """Resumable parallel map, one JSON line per job."""
    path = OUT / f"{name}.jsonl"
    done = {}
    if path.exists():
        done = {
            r["tag"]: r for r in map(json.loads, path.read_text().splitlines()) if "error" not in r
        }
    todo = [j for j in jobs if key(j) not in done]
    with get_context("spawn").Pool(4, init) as workers, path.open("a") as stream:
        for n, row in enumerate(workers.imap_unordered(function, todo, chunk), 1):
            done[row["tag"]] = row
            stream.write(json.dumps(row) + "\n")
            stream.flush()
            if n % 20 == 0 or n == len(todo):
                bad = sum("error" in r for r in done.values())
                print(f"{name} {len(done)}/{len(jobs)} errors {bad}", flush=True)
    return done


def weak_forms():
    return {tuple(r["forms"]) for r in dr.load() if r["weak"]}


def interval(rows, statistic, draws=2000):
    """Point estimate and 95% interval, resampling opposing accounts."""
    groups = defaultdict(list)
    for r in rows:
        groups[r["account"]].append(r)
    groups = list(groups.values())
    rng = np.random.default_rng(7)
    values = []
    for _ in range(draws):
        pick = [r for i in rng.integers(len(groups), size=len(groups)) for r in groups[i]]
        value = statistic(pick)
        if value is not None and np.isfinite(value):
            values.append(value)
    low, high = np.quantile(values, [0.025, 0.975]) if values else (np.nan, np.nan)
    return [round(float(x), 3) for x in (statistic(rows), low, high)]


def auc(pred, won):
    pred, won = np.asarray(pred), np.asarray(won, dtype=bool)
    a, b = pred[won], pred[~won]
    if not len(a) or not len(b):
        return None
    diff = a[:, None] - b[None]
    return float((diff > 0).mean() + 0.5 * (diff == 0).mean())


def summarize(done):
    rows = [r for g in done.values() for r in g["rows"] if r["status"] == "ok"]
    skipped = [r["reason"] for g in done.values() for r in g["rows"] if r["status"] != "ok"]
    out = dict(games=len(done), positions=len(rows), skipped=Counter(skipped).most_common(5))
    predicted = [r for r in rows if "prediction" in r]
    for name in ("A", "C"):
        for size in ("list24", "list8"):
            joint = [r for r in predicted if r["prediction"][name]["joint"]]

            def get(r, field, name=name, size=size):
                return r["prediction"][name][size][field]

            sure = [r for r in joint if get(r, "confidence") >= 0.8]
            out[f"predict {name} {size}"] = dict(
                positions=len(joint),
                listed=interval(joint, lambda x: np.mean([get(r, "listed") for r in x])),
                top_right=interval(joint, lambda x: np.mean([get(r, "right") for r in x])),
                p_true=interval(joint, lambda x: np.mean([get(r, "p_true") for r in x])),
                sure_share=round(len(sure) / len(joint), 3),
                right_when_sure=interval(sure, lambda x: np.mean([get(r, "right") for r in x])),
                sure_positions=len(sure),
            )
    stages = {"all": (1, 99), "turn 1": (1, 1), "turns 2-3": (2, 3), "4-5": (4, 5), "6+": (6, 99)}
    for stage, (a, b) in stages.items():
        use = [r for r in rows if a <= r["turn"] <= b and r["hp"] is not None]
        # The search value exists only where search ran, so compare all four on those positions.
        use = [r for r in use if "C+search" in r["values"]]
        ways = {k: (lambda r, k=k: r["values"][k]) for k in ("A", "C", "C+search")}
        ways["health"] = lambda r: r["hp"]
        table = dict(positions=len(use))
        for k, f in ways.items():
            table[k] = dict(
                auc=interval(
                    use, lambda x, f=f: auc([f(r) for r in x], [r["won"] for r in x]), 500
                ),
                brier=interval(
                    use, lambda x, f=f: np.mean([(f(r) - r["won"]) ** 2 for r in x]), 500
                ),
            )
        out[f"judge {stage}"] = table
    leads = [r for r in rows if "finish" in r]
    out["finish"] = dict(
        games=len(leads),
        real=interval(leads, lambda x: np.mean([r["won"] for r in x])),
        simulated_C=interval(leads, lambda x: np.mean([r["finish"]["C"] for r in x])),
        simulated_A=interval(leads, lambda x: np.mean([r["finish"]["A"] for r in x])),
        gap_real_minus_C=interval(
            leads, lambda x: np.mean([r["won"] - r["finish"]["C"] for r in x])
        ),
    )
    behind = {}
    for g in done.values():
        ok = sorted((r for r in g["rows"] if r["status"] == "ok"), key=lambda r: r["turn"])
        if ok:
            lead = any(r["balance"] >= 2 for r in ok)
            behind[g["tag"]] = (lead, ok[0]["won"], ok[0]["weak"])
    lost = [v for v in behind.values() if not v[1]]
    out["losses"] = dict(total=len(lost), had_two_up=sum(v[0] for v in lost))
    return out


def main():
    weak = weak_forms()
    jobs = [(g, g["forms"] in weak) for g in sample_games()]
    done = collect("skills", score_game, jobs, lambda j: j[0]["tag"])
    errors = [r["error"] for r in done.values() if "error" in r]
    if errors:
        print(errors[0])
        raise SystemExit(f"{len(errors)} games failed")
    out = summarize(done)
    save_json(OUT / "skills.json", out)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
