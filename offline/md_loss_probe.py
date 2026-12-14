"""Check two surprising ladder regret cases with paired Rust and Showdown transitions."""

from __future__ import annotations

import argparse
import json
import subprocess
from contextlib import ExitStack
from dataclasses import dataclass, replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from vgc.actions import choice_wire_message, enumerate_joint_orders
from vgc.damage import to_id
from vgc.rl.live_mirror import DEFAULT_SHOWDOWN_REPO, LiveExactMirror, _base_species_id
from vgc.sets import set_priors_for

if __package__:
    from . import audit_ladder_decisions as audit
    from .md_loss_analysis import SESSIONS, locate, read_json, sha256
else:
    import audit_ladder_decisions as audit
    from md_loss_analysis import SESSIONS, locate, read_json, sha256


@dataclass(frozen=True)
class Case:
    session: str
    game: int
    turn: int
    label: str
    alternative: str | None = None
    ability_oracle: tuple[str, str] | None = None


CASES = (
    Case(SESSIONS[0], 1, 1, "protect_loss"),
    Case(SESSIONS[0], 16, 3, "terrain_loss", ability_oracle=("indeedeef", "psychicsurge")),
    Case(SESSIONS[0], 44, 1, "terrain_reply_win", ability_oracle=("indeedeef", "psychicsurge")),
    Case(
        SESSIONS[1],
        15,
        1,
        "protect_win_control",
        "/choose move protect, move fakeout 1",
    ),
)
STREAMS = ((1000, 4), (591901, 32), (287413, 32))
MATERIAL_TAGS = {
    "-damage",
    "-heal",
    "faint",
    "-boost",
    "-unboost",
    "-status",
    "-curestatus",
    "-fieldstart",
    "-fieldend",
    "-sidestart",
    "-sideend",
    "-start",
    "-end",
}
TRACE_TAGS = MATERIAL_TAGS | {"move", "switch", "-activate", "-fail", "-miss", "-crit", "cant"}


def draw_seeds(stream, draws):
    rng = np.random.default_rng(stream)
    return [tuple(map(int, rng.integers(0, 2**16, size=4))) for _ in range(draws)]


def trace(lines, tags=TRACE_TAGS):
    return [line for line in lines if line.removeprefix("|").partition("|")[0] in tags]


def suppress_nicknames(line):
    """Drop names only; slots, events, moves, and observed health are retained."""
    fields = line.split("|")
    for i in range(2, len(fields)):
        field = fields[i]
        actor, separator, _ = field.partition(": ")
        if separator and actor in {"p1", "p2", "p1a", "p1b", "p2a", "p2b"}:
            fields[i] = actor
    return tuple(fields)


def material(lines):
    return [suppress_nicknames(line) for line in trace(lines, MATERIAL_TAGS)]


def mechanics_pairs(log_pairs):
    pairs = [(a, b) for a, b in log_pairs if material(a) != material(b)]
    return {
        "paired_draws": len(log_pairs),
        "same_material": len(log_pairs) - len(pairs),
        "example": dict(zip(("played", "alternative"), map(trace, log_pairs[0]), strict=True)),
        "material_difference_example": (
            dict(zip(("played", "alternative"), map(trace, pairs[0]), strict=True))
            if pairs
            else None
        ),
    }


def paired_values(root, branches, policy):
    values = np.zeros(len(branches))
    pending = []
    for i, state in enumerate(branches):
        if not state.over:
            pending.append(i)
        elif state.winner is not None:
            values[i] = 1.0 if state.winner == root.our_side_idx else -1.0
    if pending:
        obs = np.stack([root.encode_obs(branches[i], root.our_side_idx) for i in pending])
        values[pending] = audit.search._batched_values_from_obs(policy, obs)
    return values.reshape(-1, 2)


def scores(values):
    deltas = values[:, 1] - values[:, 0]
    return {
        "played": float(values[:, 0].mean()),
        "alternative": float(values[:, 1].mean()),
        "alternative_minus_played": float(deltas.mean()),
    }


def rust_transitions(root, actions, reply, policy, space, seeds):
    branches, logs = [], []
    for seed in seeds:
        pair = []
        for action in actions:
            b = root.battle.fork(seed=seed)
            cutoff = b.event_count
            b.submit(root.our_side_idx, action)
            b.submit(root.opp_side_idx, reply)
            pair.append(b.log(perspective=f"p{root.our_side_idx + 1}", start=cutoff))
            branches.append(b)
        logs.append(pair)
    audit.search._batch_resolve_forced_switches(
        branches, [root.battle.turn] * len(branches), root, policy, space
    )
    first = paired_values(root, branches, policy)
    pending = [state for state in branches if not state.over]
    audit.search._batch_step_policy_rollout(pending, [root] * len(pending), policy, space)
    second = paired_values(root, branches, policy)
    return {"mechanics": mechanics_pairs(logs), "first": scores(first), "second": scores(second)}


def showdown_transitions(mirror, battle, hypothesis, actions, reply, seeds):
    side = mirror.side_for(battle)
    foe = "p2" if side == "p1" else "p1"
    root = mirror.build(battle, hypothesis)
    pairs = []
    try:
        for i, seed in enumerate(seeds):
            pair = []
            for j, action in enumerate(actions):
                clone = root.clone(f"loss-probe-{i}-{j}", seed=seed)
                try:
                    result = clone.step({side: action, foe: reply})
                    if result.error:
                        raise ValueError(result.error)
                    pair.append(result.lines[side])
                finally:
                    clone.close()
            pairs.append(pair)
    finally:
        root.close()
    return mechanics_pairs(pairs)


def action_wires(root, battle, requested):
    moves, species = audit.search._extract_rust_request_meta(root.battle.request(root.our_side_idx))
    legal = enumerate_joint_orders(battle)
    result = {}
    for wire in map(str, root.battle.legal_choices(root.our_side_idx)):
        order = audit.search.match_pikapro_choice_to_order(
            wire, battle, legal, slot_moves=moves, team_species=species
        )
        if order is not None:
            result.setdefault(choice_wire_message(order), wire)
    return [result[action] for action in requested]


def assumed_ability(root, species):
    req = json.loads(root.battle.request_json(root.opp_side_idx))
    return next(
        to_id(p["ability"])
        for p in req["side"]["pokemon"]
        if to_id(p["details"].split(",", 1)[0]) == species
    )


def with_ability(hypothesis, species, ability):
    species = _base_species_id(species)
    sets = hypothesis.sets or {}
    assignment = (sets.get(species) or {}) | {"ability": ability}
    return replace(hypothesis, sets=sets | {species: assignment})


def score_streams(root, actions, reply, policy, space):
    return {
        str(stream): rust_transitions(
            root, actions, reply, policy, space, draw_seeds(stream, draws)
        )
        for stream, draws in STREAMS
    }


def weighted_score_gaps(worlds, key):
    total = sum(w["weight"] for w in worlds)
    return {
        str(stream): {
            horizon: sum(
                w["weight"] * w[key][str(stream)][horizon]["alternative_minus_played"]
                for w in worlds
            )
            / total
            for horizon in ("first", "second")
        }
        for stream, _ in STREAMS
    }


def observed_ability(lines, side, components, species):
    slot = next(i for i, c in enumerate(components) if c["kind"] == "switch" and c["id"] == species)
    actor = f"{side}{'ab'[slot]}: "
    for line in lines:
        fields = line.split("|")
        if fields[1:2] == ["move"]:
            break
        if fields[1:2] == ["-fieldstart"] and any(
            field.startswith("[of] " + actor) for field in fields[3:]
        ):
            return next(
                (
                    to_id(f.removeprefix("[from] ability: "))
                    for f in fields[3:]
                    if f.startswith("[from] ability: ")
                ),
                None,
            )
    return None


def audit_position(case, bundle, trace_rows, index, prior, policy, args):
    reconstructed = audit.reproduce_search
    analyze = audit.analyze_decision
    battle_factory = audit.pikapro.Battle
    captured, result = {}, {}

    class LoggedMirror(audit.AuditMirror):
        def build(self, battle, hypothesis=None, *, memory=None):
            with patch.object(
                audit.pikapro, "Battle", lambda *a, **kw: battle_factory(*a, **(kw | {"log": True}))
            ):
                root = super().build(battle, hypothesis, memory=memory)
            captured[id(root)] = hypothesis, self.config
            return root

    def reproduce(*a, **kw):
        ret = reconstructed(*a, **kw)
        captured["worlds"] = ret[2:]
        return ret

    def probe(
        player, channel, battle, decision, rebuilt, evidence, trace_rows, policy, space, args
    ):
        row = analyze(
            player, channel, battle, decision, rebuilt, evidence, trace_rows, policy, space, args
        )
        if (
            row["status"] != "ok"
            or row["played_wire"] != prior["played_wire"]
            or row["search"]["top_wire"] != prior["search"]["top_wire"]
            or row["observed_components"] != prior["observed_components"]
            or row["replay_verification"] != prior["replay_verification"]
        ):
            raise ValueError("Reconstruction disagrees with baseline audit")
        requested = [row["played_wire"], case.alternative or row["search"]["top_wire"]]
        built, searched = captured["worlds"][:2]
        coverage, contexts = audit.coverage(built, searched, row["observed_components"])
        for status, previous in zip(coverage, prior["coverage"], strict=True):
            if (status["weight"], status["joint"]) != (previous["weight"], previous["joint"]):
                raise ValueError("Logging changes the baseline search or evidence")
        if not contexts:
            raise ValueError("No legal complete replies")
        cutoff = decision["observation_cutoff"]
        observed = []
        for message in bundle["messages"][cutoff:]:
            if message[1:2] in (["turn"], ["win"], ["tie"]):
                break
            observed.append("|".join(message))
        oracle = case.ability_oracle
        if oracle:
            foe = "p2" if bundle["player_side"] == "p1" else "p1"
            if observed_ability(observed, foe, row["observed_components"], oracle[0]) != oracle[1]:
                raise ValueError("Ability intervention needs the recorded public switch reveal")
            _, first_config = captured[id(contexts[0][1].root)]
            oracle_mirror = LoggedMirror(bundle["own_packed_team"], args.worlds)
            priors = set_priors_for(first_config)["species"][oracle[0]]["abilities"]
            result["ability_oracle"] = {
                "species": oracle[0],
                "ability": oracle[1],
                "priors": priors,
            }
        runs = []
        for world_index, world, replies, _ in contexts:
            if len(replies) != 1:
                raise ValueError(f"Expected a single legal reply for {case.label}")
            actions = action_wires(world.root, battle, requested)
            run = {
                "world": world_index,
                "weight": world.weight,
                "engine_actions": actions,
                "engine_reply": replies[0],
                "streams": score_streams(world.root, actions, replies[0], policy, space),
            }
            if oracle:
                hypothesis, _ = captured[id(world.root)]
                hypothetical = with_ability(hypothesis, *oracle)
                rebuilt_root = oracle_mirror.build(
                    battle, hypothetical, memory=player._memory_for(battle)
                )
                run["baseline_ability"] = assumed_ability(world.root, oracle[0])
                run["oracle_ability"] = assumed_ability(rebuilt_root, oracle[0])
                if run["oracle_ability"] != oracle[1]:
                    raise ValueError(
                        f"Ability did not change from {run['baseline_ability']} to {oracle[1]} "
                        f"in world {world_index}: {run['oracle_ability']}, "
                        f"{hypothetical.sets.get(_base_species_id(oracle[0]))}"
                    )
                run["oracle_streams"] = score_streams(
                    rebuilt_root, actions, replies[0], policy, space
                )
            runs.append(run)
        first_index, first_world, first_replies, _ = contexts[0]
        hypothesis, config = captured[id(first_world.root)]
        mirror = LiveExactMirror(bundle["own_packed_team"], config)
        showdown_seeds = draw_seeds(*STREAMS[0]) + draw_seeds(STREAMS[1][0], 8)
        try:
            checks = showdown_transitions(
                mirror,
                battle,
                hypothesis,
                runs[0]["engine_actions"],
                first_replies[0],
                showdown_seeds,
            )
            if oracle:
                result["oracle_showdown"] = showdown_transitions(
                    mirror,
                    battle,
                    with_ability(hypothesis, *oracle),
                    runs[0]["engine_actions"],
                    first_replies[0],
                    showdown_seeds,
                ) | {"world": first_index}
        finally:
            mirror.close()
        result.update(
            requested=requested,
            observed_reply=row["observed_components"],
            recorded_public_trace=trace(observed),
            modeled=runs,
            weighted_score_gaps=weighted_score_gaps(runs, "streams"),
            showdown=checks | {"world": first_index},
        )
        if oracle:
            result["oracle_weighted_score_gaps"] = weighted_score_gaps(runs, "oracle_streams")
        return row

    rows = []
    with ExitStack() as stack:
        for name, replacement in (
            ("AuditMirror", LoggedMirror),
            ("reproduce_search", reproduce),
            ("analyze_decision", probe),
        ):
            stack.enter_context(patch.object(audit, name, replacement))
        audit.audit_game(bundle, trace_rows, {index: dict(prior)}, policy, args, rows.append)
    if len(rows) != 1 or rows[0]["status"] != "ok":
        raise ValueError(
            f"Probe failed for {case.label}: {rows[0].get('reason') if rows else None}"
        )
    return {
        "label": case.label,
        "session": case.session,
        "game": case.game,
        "turn": case.turn,
        "battle_tag": bundle["battle_tag"],
        **result,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--case", nargs="+", choices=[c.label for c in CASES])
    args = p.parse_args()
    run = Path("runs")
    selected = [c for c in CASES if not args.case or c.label in args.case]
    settings = SimpleNamespace(
        sessions=SESSIONS,
        ladder_log=run / "ladder.jsonl",
        game=None,
        outcome="all",
        worlds=10,
        actions=8,
        seeds=4,
        seed=1000,
        iterations=2000,
        rollout_turns=1,
        coverage_only=True,
    )
    lines = (run / "md_decisions.jsonl").read_text(encoding="utf-8").splitlines()
    header = json.loads(lines[0])
    baseline = {(row["battle_tag"], row["turn"]): row for row in map(json.loads, lines[1:])}
    checkpoint = Path(audit.CHAMPION)
    if sha256(checkpoint) != header["checkpoint_sha256"]:
        raise ValueError("Checkpoint changed")
    audit.torch.set_num_threads(1)
    policy = audit.load_rust_policy(checkpoint, device="cpu")
    games = {(g["session_id"], number): g for g, number in audit.select_games(settings)}
    output = {
        "source": audit.source_identity(),
        "checkpoint_sha256": header["checkpoint_sha256"],
        "baseline_sha256": sha256(run / "md_decisions.jsonl"),
        "showdown_checkout": str(DEFAULT_SHOWDOWN_REPO),
        "showdown_commit": subprocess.check_output(
            ["git", "-C", str(DEFAULT_SHOWDOWN_REPO), "rev-parse", "HEAD"], text=True
        ).strip(),
        "probe_sha256": sha256(Path(__file__)),
        "streams": STREAMS,
        "cases": [],
    }
    for case in selected:
        game = games[case.session, case.game]
        bp = locate(game["state_replay_path"], run / "ladder", "state-replays")
        tp = locate(game["trace_path"], run / "ladder", "traces")
        bundle = read_json(bp)
        prior = baseline[bundle["battle_tag"], case.turn]
        record = audit_position(
            case, bundle, read_json(tp), prior["decision_sequence"], prior, policy, settings
        )
        output["cases"].append(record | {"bundle_sha256": sha256(bp)})
        print(case.label, "completed", flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
