"""Predict before a labeled switch, then inspect separate public entry evidence."""

import json
from collections import defaultdict, Counter
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from offline import audit_ladder_decisions as audit
from offline.arena_md_ability import fill_abilities
from vgc.damage import to_id
from vgc.data import load_species
from vgc.rl import live_mirror, rust_search


def predict(player, channel, battle, decision, rebuilt, *_):
    for k in ("observation_cutoff", "state_sha256", "legal_actions_sha256"):
        if decision[k] != rebuilt[k]:
            raise ValueError("Replay mismatch")
    audit.bind_own_team(player._own_packed_team)
    memory = player._memory_for(battle)
    mirror = audit.AuditMirror(player._own_packed_team, 10)
    setups = []
    for h in mirror.hypotheses(battle, memory=memory, worlds=10):
        with patch.object(rust_search, "_opponent_sets", fill_abilities):
            root = mirror.build(battle, h, memory=memory)
        req = json.loads(root.battle.request_json(root.opp_side_idx))
        actual = {
            to_id(m["details"].split(",")[0]): to_id(m["ability"]) for m in req["side"]["pokemon"]
        }
        base = live_mirror._opponent_sets(battle, mirror.config, h.spreads, h.sets, h.brought)
        setups.append(
            {
                m["species"]: [m["ability"], actual[m["species"]]]
                for m in base[:4]
                if m["species"] in actual
            }
        )
    mirror.close()
    return {"status": "ok", "setups": setups}


def label(messages, actor):
    # Restrict to immediate public entry activations. No inference from absence.
    entered = False
    for msg in messages:
        if msg[1] in {"move", "cant", "turn", "win", "tie", "faint"}:
            break
        if msg[1] in {"switch", "drag"} and msg[2].startswith(actor + ":"):
            if entered or msg[1] == "drag":
                break
            entered = to_id(msg[3].split(",")[0])
        if not entered:
            continue
        if msg[1] == "-ability" and msg[2].startswith(actor + ":") and len(msg) == 4:
            return entered, to_id(msg[3])
        if any(s.startswith("[of] " + actor + ":") for s in msg):
            for s in msg:
                if s.startswith("[from] ability: "):
                    return entered, to_id(s.split(": ", 1)[1])
    return entered, None


def main():
    args = SimpleNamespace(
        ladder_log=Path("runs/ladder.jsonl"), sessions=audit.SESSIONS, game=None, outcome="all"
    )
    selected = defaultdict(dict)
    with Path("runs/md_decisions.jsonl").open() as f:
        next(f)
        for row in map(json.loads, f):
            if any(c["kind"] == "switch" for c in row.get("observed_components") or []):
                selected[row["battle_tag"]][row["decision_sequence"]] = row
    rows = []
    for game, _ in audit.select_games(args):
        pending = selected.pop(game["battle_tag"], {})
        if not pending:
            continue
        bundle = audit.read_json(game["state_replay_path"])
        foe = "p2" if bundle["player_side"] == "p1" else "p1"
        outputs = []
        with patch.object(audit, "analyze_decision", predict):
            audit.audit_game(bundle, [], pending, None, args, outputs.append)
        if len(outputs) != len(pending):
            raise ValueError("Missing decisions")
        for r in outputs:
            if r["status"] != "ok":
                raise ValueError(r.get("reason"))
            start = bundle["decisions"][r["decision_sequence"]]["observation_cutoff"]
            for i, c in enumerate(r["observed_components"]):
                if c["kind"] != "switch":
                    continue
                form, ability = label(bundle["messages"][start:], foe + "ab"[i])
                if not form or live_mirror._base_species_id(form) != live_mirror._base_species_id(
                    c["id"]
                ):
                    raise ValueError("Switch label disagrees with public protocol")
                mega = bool(load_species()[form].get("isMega"))
                guesses = [s[form] for s in r["setups"] if form in s]
                if len(set(map(tuple, guesses))) > 1:
                    raise ValueError("Multiple ability guesses require a distribution")
                rows.append(
                    dict(
                        game=r["game"],
                        session=r["session"],
                        turn=r["turn"],
                        form=form,
                        ability=ability,
                        mega=mega,
                        setups=len(guesses),
                        guess=guesses[0] if guesses else None,
                    )
                )
    if selected:
        raise ValueError("Not all games matched")
    valid = [r for r in rows if r["ability"] and r["guess"]]
    summary = dict(
        switches=len(rows),
        already_mega=sum(r["mega"] for r in rows),
        with_exact_form_setup=sum(bool(r["guess"]) for r in rows),
        missing_untransformed=sum(not r["mega"] and not r["guess"] for r in rows),
        changed=sum(bool(r["guess"] and r["guess"][0] != r["guess"][1]) for r in rows),
        immediate_reveals=len(valid),
        baseline=sum(r["guess"][0] == r["ability"] for r in valid),
        candidate=sum(r["guess"][1] == r["ability"] for r in valid),
        forms=dict(Counter(r["form"] for r in valid)),
    )
    print(summary)
    Path("runs/roadmap_dec12/ability_audit.json").write_text(
        json.dumps(dict(summary=summary, rows=rows), indent=2)
    )


if __name__ == "__main__":
    main()
