"""How far do wrong guesses about hidden details move the simulated result?

Re-scores the cheat-test positions on two sets of boards: the live bot's guesses, and boards
rebuilt with hindsight (items, moves, stats and brought four that all saved games against the
same roster revealed). Hindsight is offline scoring only and never reaches the bot's choice.

Fixed before running: hindsight closing 10+ of the 20-point gap is a main cause, 4-10 partial,
under 4 minor.
"""

from __future__ import annotations

from collections import Counter, defaultdict
import dataclasses
from functools import lru_cache
import json
from pathlib import Path
import sys
import traceback

import numpy as np

from offline import audit_ladder_decisions as audit
from offline import diag_branches as branch
from offline import diag_evidence as ev
from offline import diag_oracle as oracle
from offline import diag_rosters as dr
from offline import diag_skills as sk
from offline import diag_spreads as spreads
from offline import v5_coverage_pool as pool
from selfplay.v5_teacher import save_json
from offline.diag_spreads import STAT_IDS
from vgc.models import PolicyConfig
from vgc.rl.live_mirror import _base_species_id
from vgc.rl.v5_live import V5RustExactMirror

MAX_GAMES = 12  # games replayed per roster for the stat fit
WORLD_REPEATS = 48


def hindsight(job):
    """Five complete opposing teams consistent with everything ever seen from this roster."""
    index, forms, paths, evidence, options = job
    merged = [[], [], []]
    for path in paths:
        for total, part in zip(merged, spreads.replay_memory(path), strict=True):
            total.extend(part)
    seen = spreads.Evidence(*merged)
    rng = np.random.default_rng(index)
    out = []
    for v, team in enumerate(dr.sampled_teams(options, 5, index)):
        sets, stats = {}, {}
        for member in team.split("]"):
            f, guess = spreads.parse_member(member)
            species = pool.member_species(member)
            item, ability = pool.to_id(f[2]) or None, pool.to_id(f[3]) or None
            singles = list(seen.singles(species))
            if len(singles) > 60:
                singles = [singles[i] for i in rng.choice(len(singles), 60, replace=False)]
            pick = guess
            if singles:
                rows, score = spreads.log_weights(species, item, ability, singles)
                p = np.exp(score - score.max())
                pick = rows[int(p.argmax() if v == 0 else rng.choice(len(p), p=p / p.sum()))]
            key = _base_species_id(species)
            sets[key] = dict(
                moves=[pool.to_id(m) for m in f[4].split(",")], item=item, ability=ability
            )
            stats[key] = ({s: int(pick.sp.get(s, 0)) for s in STAT_IDS}, pick.nature)
        out.append(dict(sets=sets, spreads=stats))
    return dict(
        tag="|".join(forms), teams=out, known={k: len(v["moves"]) for k, v in evidence.items()}
    )


def safe_hindsight(job):
    try:
        return hindsight(job)
    except Exception:
        return dict(tag="|".join(job[1]), error=traceback.format_exc())


@lru_cache(1)
def teams():
    rows = map(json.loads, (dr.OUT / "hindsight.jsonl").read_text().splitlines())
    return {r["tag"]: r["teams"] for r in rows if "error" not in r}


def score(job):
    game, index, group = job["game"], job["index"], job["group"]
    head = dict(tag=f"{game['tag']}:{index}", account=game["account"].lower(), group=group)
    try:
        bundle = json.loads(Path(game["state_path"]).read_text())
        traces = json.loads(Path(game["trace_path"]).read_text())
        team, model = bundle["own_packed_team"], sk._MODELS["C"]
        seed = oracle.SEED + index + dr.battle_number(game["tag"]) % 10**6
        truth = teams()["|".join(job["forms"])]
        brought = tuple(_base_species_id(s) for s in job["opening"])

        def analyze(battle, memory, history, raw, _i, decision):
            records, markers, labels, _ = audit.protocol_evidence(bundle)
            components = audit.observed_components(
                records[markers[decision["observation_cutoff"]]], labels
            )
            played = decision["chosen_order_wire"]
            mirror = V5RustExactMirror(
                team,
                PolicyConfig(exact_search_total_hypotheses=10),
                history_provider=lambda _tag: history,
            )
            out, spread = {}, {}
            try:
                base = mirror.hypotheses(battle, memory=memory, worlds=10)
                for name in ("guess", "bring", "sets", "hindsight"):
                    # "bring" and "sets" each correct one part of the guess only.
                    rows = []
                    for n in range(len(base) if name in ("guess", "bring") else 5):
                        h = base[n % len(base)]
                        t = truth[n % 5]
                        if name in ("bring", "hindsight") and len(brought) == 4:
                            h = dataclasses.replace(h, brought=brought)
                        if name in ("sets", "hindsight"):
                            h = dataclasses.replace(
                                h,
                                sets=t["sets"],
                                spreads={k: (v[0], v[1]) for k, v in t["spreads"].items()},
                            )
                        rows.append((mirror.build(battle, h, memory=memory), float(h.weight)))
                    use = ev.matching(rows, battle, raw["legal"], components, [played])
                    if not use:
                        return dict(result="excluded", why=name)
                    arms = [
                        [next(w for w, v in names.items() if v == played) for _, names, _ in use]
                    ]
                    args = dict(replies=[fit for _, _, fit in use])
                    out[name] = float(
                        branch.finish(
                            [w for w, _, _ in use],
                            model,
                            model,
                            oracle.REPEATS,
                            seed + 1,
                            arms=arms,
                            **args,
                        ).mean()
                    )
                    if name == "guess" and len(use) > 1:
                        each = [
                            branch.finish(
                                [w],
                                model,
                                model,
                                WORLD_REPEATS,
                                seed + 2,
                                arms=[[arms[0][i]]],
                                replies=[fit],
                            ).mean()
                            for i, (w, _, fit) in enumerate(use)
                        ]
                        spread = dict(
                            low=float(min(each)), high=float(max(each)), each=list(map(float, each))
                        )
            finally:
                mirror.close()
            return dict(
                result="ok", score=out, worlds=spread, turn=decision["turn"], full=len(brought) == 4
            )

        row = sk.replay(bundle, traces, model, [index], analyze)[0]
        if row["status"] != "ok":
            return dict(head, error=row["reason"])
        return dict(head, won=game["won"], **row)
    except Exception:
        return dict(head, error=traceback.format_exc())


def main(limit=None):
    kept = {
        r["tag"]
        for r in map(json.loads, (dr.OUT / "oracle.jsonl").read_text().splitlines())
        if r.get("result") == "ok"
    }
    games = [g for g in dr.load_games()]
    by_tag = {g["tag"]: g for g in games}
    by_forms = defaultdict(list)
    for g in games:
        by_forms[g["forms"]].append(g)
    jobs = []
    for rows in oracle.positions().values():
        for j in [j for j in rows if f"{j['game']['tag']}:{j['index']}" in kept][: oracle.TARGET]:
            g = by_tag[j["game"]["tag"]]
            jobs.append(dict(j, forms=list(g["forms"]), opening=list(g["opening"] or ())))
    jobs = jobs[:limit]
    by_species = defaultdict(list)
    for source in pool.source_teams()[0]:
        for member in source.packed.split("]"):
            by_species[pool.member_species(member)].append((member, source))
    rosters = []
    for i, forms in enumerate(sorted({tuple(j["forms"]) for j in jobs})):
        evidence = defaultdict(lambda: {"moves": Counter(), "items": Counter()})
        for g in by_forms[forms]:
            for s, facts in pool.public_evidence(g["messages"], g["side"], forms).items():
                evidence[s]["moves"].update(facts["moves"])
                evidence[s]["items"].update(facts["items"])
        options = pool.ranked_options(forms, evidence, by_species)
        for s in forms:
            kept_sets = [row for row in options[s] if dr.supported(row[0], evidence[s])]
            options[s] = kept_sets or options[s]
        paths = [g["state_path"] for g in by_forms[forms][-MAX_GAMES:]]
        rosters.append((i, forms, paths, {k: dict(v) for k, v in evidence.items()}, options))
    print(len(jobs), "positions", len(rosters), "rosters", flush=True)
    sk.collect("hindsight", safe_hindsight, rosters, lambda j: "|".join(j[1]))
    done = sk.collect("hidden", score, jobs, lambda j: f"{j['game']['tag']}:{j['index']}")
    print(Counter(r.get("why") or r.get("result") or r["error"][-250:] for r in done.values()))
    everything = [r for r in done.values() if r.get("result") == "ok"]
    out = {}
    for group in ("all", "weak", "other"):
        rows = [r for r in everything if group in ("all", r["group"])]

        def mean(f, rows=rows):
            return sk.interval(rows, lambda x: np.mean([f(r) for r in x]))

        out[group] = dict(
            positions=len(rows), real=round(float(np.mean([r["won"] for r in rows])), 3)
        )
        for name in ("guess", "bring", "sets", "hindsight"):
            out[group][name] = mean(lambda r, name=name: r["score"][name])
            if name != "guess":
                out[group][f"removed_by_{name}"] = mean(
                    lambda r, name=name: r["score"]["guess"] - r["score"][name]
                )
        many = [r for r in rows if len(r["worlds"].get("each", ())) > 1]
        raw = np.array([np.var(r["worlds"]["each"], ddof=1) for r in many])
        noise = np.array(
            [
                np.mean([p * (1 - p) for p in r["worlds"]["each"]]) / (WORLD_REPEATS - 1)
                for r in many
            ]
        )
        out[group]["typical_spread_between_guesses"] = round(
            float(np.sqrt(max(0.0, (raw - noise).mean()))), 3
        )
    save_json(dr.OUT / "hidden.json", out)
    for k, v in out.items():
        print(k, json.dumps(v))


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else None)
