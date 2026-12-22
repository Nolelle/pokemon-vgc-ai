"""Diagnosis step 3: how much would knowing the opponent's real move be worth?

At saved ranked positions, four choosers pick our move:
  instinct   the raw policy
  search     the ranked search (eight replies, original forecast)
  realistic  the same search with the forecast flattened by the earlier fitted exponent
  cheat      the same search told the opponent's real move (offline only, never a real player)
Each choice is then finished many times against the real reply. Private labels reach only the
cheat arm and the scoring. The first three choices are made before labels are used.
"""

from __future__ import annotations

from collections import Counter, defaultdict
import json
from pathlib import Path
import traceback
from unittest.mock import patch

import numpy as np

from offline import audit_ladder_decisions as audit
from offline import diag_branches as branch
from offline import diag_rosters as dr
from offline import diag_skills as sk
from selfplay.v5_teacher import save_json
from vgc.actions import choice_wire_message
from vgc.models import PolicyConfig
from vgc.rl import rust_search as search
from vgc.rl.v5_live import V5RustExactMirror

OUT = dr.OUT
SEED = 20261224
REPEATS = 64
TARGET = 150  # per group
RESERVE = 260  # ordered candidates per group, since some positions cannot be matched
EXPONENT = 0.10  # fitted for eight replies in docs/v5_diagnose_priors.md
ARMS = ("instinct", "search", "realistic", "cheat")


class Known(V5RustExactMirror):
    """The same hidden-board guesses, keeping only those that allow the real reply."""

    def __init__(self, team, history, keep, replies):
        super().__init__(
            team,
            PolicyConfig(exact_search_total_hypotheses=10),
            history_provider=lambda _tag: history,
        )
        self.keep, self.allowed, self.replies = keep, replies, {}
        self.pending = self.current = None

    def hypotheses(self, battle, *, memory=None, worlds=8):
        rows = super().hypotheses(battle, memory=memory, worlds=worlds)
        return [rows[i] for i in self.keep]

    def build(self, battle, hypothesis=None, *, memory=None):
        root = super().build(battle, hypothesis, memory=memory)
        wires = self.allowed[self.keep[len(self.replies)]]
        self.replies[id(root)] = wires
        encode = root.encode_obs

        def observe(clone, side):
            obs = encode(clone, side)
            opposing = clone is root.battle and side == root.opp_side_idx
            self.pending = (obs, wires) if opposing else None
            return obs

        root.encode_obs = observe
        return root


def run_search(battle, team, model, memory, history, seed, **settings):
    mirror = settings.pop("mirror", None) or V5RustExactMirror(
        team,
        PolicyConfig(exact_search_total_hypotheses=10),
        history_provider=lambda _tag: history,
    )
    try:
        result, _ = search.search_public_rust(
            battle,
            team,
            model,
            worlds=10,
            actions=8,
            seeds=4,
            iterations=2000,
            seed=seed,
            mirror=mirror,
            memory=memory,
            **settings,
        )
    finally:
        mirror.close()
    return result.actions[int(np.argmax(result.probabilities))]


def cheat_search(battle, team, model, memory, history, seed, keep, replies):
    mirror = Known(team, history, keep, replies)
    rank = model.top_joint_actions

    def everything(obs, mask, minimum, space, *, limit=8):
        tagged, mirror.pending = mirror.pending, None
        mirror.current = tagged[1] if tagged is not None and tagged[0] is obs else None
        if mirror.current is not None:
            size = space.slot_size
            bound = int(np.count_nonzero(mask[:size])) * int(
                np.count_nonzero(mask[size : 2 * size])
            )
            limit = max(limit, bound)
        return rank(obs, mask, minimum, space, limit=limit)

    def only_real(pairs, _width, *_args, **_kwargs):
        ranked = {wire for wire, _ in pairs}
        wires = [w for w in mirror.current if w in ranked]
        if not wires:
            raise ValueError("The real reply cannot be ranked")
        return wires[:24]

    with (
        patch.object(model, "top_joint_actions", everything),
        patch.object(search, "opponent_shortlist", only_real),
    ):
        # Uniform over unseen targets, as in the scoring, with no worst-case weighting.
        return run_search(
            battle,
            team,
            model,
            memory,
            history,
            seed,
            mirror=mirror,
            opponent_actions=24,
            opponent_exponent=0.0,
            worst_case_weight=0.0,
        )


def labelled(root, battle, legal):
    """Simulator command -> the matching Showdown command, for our side of one guessed board."""
    moves, species = search._extract_rust_request_meta(root.battle.request(root.our_side_idx))
    out = {}
    for option in root.battle.legal_choices(root.our_side_idx):
        order = search.match_pikapro_choice_to_order(
            str(option), battle, legal, slot_moves=moves, team_species=species
        )
        if order is not None:
            out[str(option)] = choice_wire_message(order)
    return out


def score_position(job):
    game, index, group = job["game"], job["index"], job["group"]
    head = dict(tag=f"{game['tag']}:{index}", account=game["account"].lower(), group=group)
    try:
        bundle = json.loads(Path(game["state_path"]).read_text())
        traces = json.loads(Path(game["trace_path"]).read_text())
        team, model = bundle["own_packed_team"], sk._MODELS["C"]
        seed = SEED + index + dr.battle_number(game["tag"]) % 10**6

        def analyze(battle, memory, history, raw, _i, decision):
            chosen = dict(
                search=run_search(battle, team, model, memory, history, seed),
                realistic=run_search(
                    battle, team, model, memory, history, seed, opponent_exponent=EXPONENT
                ),
            )
            mirror, worlds = branch.hypotheses(battle, team, memory, history)
            try:
                names = [labelled(root, battle, raw["legal"]) for root, _ in worlds]
                want = dict(instinct=raw["raw_mapped"])
                want.update({k: names[0].get(w) for k, w in chosen.items()})
                want["played"] = decision["chosen_order_wire"]
                records, markers, labels, _ = audit.protocol_evidence(bundle)
                label = records[markers[decision["observation_cutoff"]]]
                components = audit.observed_components(label, labels)
                replies, keep = [], []
                for n, (root, _) in enumerate(worlds):
                    side, fit = root.opp_side_idx, []
                    both = all(root.battle.request_kind(s) == "move" for s in (0, 1))
                    if both and all(v in names[n].values() for v in want.values()):
                        moves, species = search._extract_rust_request_meta(
                            root.battle.request(side)
                        )
                        for option in map(str, root.battle.legal_choices(side)):
                            sig = audit.wire_signature(option, moves, species)
                            if all(
                                audit.matches(c, s) for c, s in zip(components, sig, strict=True)
                            ):
                                fit.append(option)
                    replies.append(fit)
                    if fit:
                        keep.append(n)
                if not keep:
                    return dict(result="excluded", why="no guessed board allows the real reply")
                cheat = cheat_search(battle, team, model, memory, history, seed, keep, replies)
                want["cheat"] = names[keep[0]].get(cheat)
                used = [n for n in keep if want["cheat"] in names[n].values()]
                if want["cheat"] is None or not used:
                    return dict(result="excluded", why="cheat move not legal in these boards")
                distinct = list(dict.fromkeys(want.values()))
                arms = [
                    [next(w for w, v in names[n].items() if v == move) for n in used]
                    for move in distinct
                ]
                points = branch.finish(
                    [worlds[n] for n in used],
                    model,
                    model,
                    REPEATS,
                    seed + 1,
                    arms=arms,
                    replies=[replies[n] for n in used],
                )
                mean = dict(zip(distinct, points.mean(0).tolist(), strict=True))
                return dict(
                    result="ok",
                    score={k: mean[v] for k, v in want.items()},
                    moves=want,
                    turn=decision["turn"],
                    share=sum(worlds[n][1] for n in used) / sum(w for _, w in worlds),
                )
            finally:
                mirror.close()

        row = sk.replay(bundle, traces, model, [index], analyze)[0]
        if row["status"] != "ok":
            return dict(head, error=row["reason"])
        return dict(head, won=game["won"], settings=game["settings"], **row)
    except Exception:
        return dict(head, error=traceback.format_exc())


def positions():
    """One random fully observed turn per game, in a fixed order per group."""
    weak = sk.weak_forms()
    rng = np.random.default_rng(SEED)
    games = [g for g in dr.load_games() if g["v5"]]
    settings = {}
    for path in dr.LOGS:
        for r in map(json.loads, Path(path).read_text().splitlines()):
            settings[r["battle_tag"]] = (r.get("rust_search_settings") or {}).get("ablation")
    out, per_account = {"weak": [], "other": []}, Counter()
    for i in rng.permutation(len(games)):
        g = games[i]
        group = "weak" if g["forms"] in weak else "other"
        account = g["account"].lower()
        if len(out[group]) >= RESERVE or (group == "other" and per_account[account] >= 3):
            continue
        bundle = json.loads(Path(g["state_path"]).read_text())
        records, markers, labels, _ = audit.protocol_evidence(bundle)
        latest = {d["turn"]: n for n, d in enumerate(bundle["decisions"]) if d["phase"] == "move"}
        ok = []
        for turn, n in latest.items():
            label = records.get(markers.get(bundle["decisions"][n]["observation_cutoff"]))
            if label is not None and label["turn"] == turn:
                if all(c["kind"] != "unknown" for c in audit.observed_components(label, labels)):
                    ok.append(n)
        if ok:
            per_account[account] += group == "other"
            keep = {k: g[k] for k in ("tag", "account", "won", "state_path", "trace_path")}
            keep["settings"] = settings[g["tag"]]
            out[group].append(dict(game=keep, index=int(rng.choice(ok)), group=group))
    return out


def summarize(rows):
    def gain(a, b):
        return sk.interval(rows, lambda x: np.mean([r["score"][a] - r["score"][b] for r in x]))

    return dict(
        positions=len(rows),
        accounts=len({r["account"] for r in rows}),
        average={
            k: round(float(np.mean([r["score"][k] for r in rows])), 3) for k in (*ARMS, "played")
        },
        real_wins=round(float(np.mean([r["won"] for r in rows])), 3),
        trust_gap=sk.interval(
            rows, lambda x: np.mean([r["score"]["played"] - r["won"] for r in x])
        ),
        cheat_over_search=gain("cheat", "search"),
        realistic_over_search=gain("realistic", "search"),
        search_over_instinct=gain("search", "instinct"),
        cheat_changes_move=round(
            float(np.mean([r["moves"]["cheat"] != r["moves"]["search"] for r in rows])), 3
        ),
        search_matches_played=round(
            float(np.mean([r["moves"]["search"] == r["moves"]["played"] for r in rows])), 3
        ),
    )


def main():
    groups = positions()
    print({k: len(v) for k, v in groups.items()}, flush=True)
    rows, limit = {}, {k: TARGET for k in groups}
    order = {k: [f"{j['game']['tag']}:{j['index']}" for j in v] for k, v in groups.items()}
    # Extend each group in its frozen order until it has enough usable positions.
    while True:
        jobs = [j for k, v in groups.items() for j in v[: limit[k]]]
        done = sk.collect(
            "oracle", score_position, jobs, lambda j: f"{j['game']['tag']}:{j['index']}"
        )
        errors = [r for r in done.values() if "error" in r]
        if errors:
            print(Counter(r["error"][-160:] for r in errors).most_common(4))
        short = False
        for k in groups:
            use = [done[t] for t in order[k][: limit[k]] if done.get(t, {}).get("result") == "ok"]
            rows[k] = use[:TARGET]
            if len(use) < TARGET and limit[k] < len(order[k]):
                limit[k] = min(len(order[k]), limit[k] + 2 * (TARGET - len(use)) + 4)
                short = True
        if not short:
            break
    everything = rows["weak"] + rows["other"]
    status = defaultdict(Counter)
    for r in done.values():
        status[r["group"]][r.get("why") or r.get("result") or "error"] += 1
    out = dict(
        status={k: dict(v) for k, v in status.items()},
        all=summarize(everything),
        **{k: summarize(v) for k, v in rows.items()},
    )
    save_json(OUT / "oracle.json", out)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
