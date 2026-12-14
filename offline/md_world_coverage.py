"""How often do larger hidden-team samples make the observed actions legal?

Optional A1 ranking measures shortlist width without battle rollouts. Reconstruct the same player-visible positions
as the search audit and score only after building the hypothetical teams.
"""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from unittest.mock import patch

if __package__:
    from . import audit_ladder_decisions as audit
    from . import md_search_variants as variants
    from .compare_md_replies import read_run
else:
    import audit_ladder_decisions as audit
    import md_search_variants as variants
    from compare_md_replies import read_run


def ranked_worlds(built, policy, space):
    """Score A1 once per setup. Never present synthetic column weights as solver output."""
    search = audit.search
    worlds = []
    for root, weight in built:
        side = root.opp_side_idx
        if root.battle.request_kind(side) != "move":
            raise ValueError("Expected opponent move request")
        obs = root.encode_obs(root.battle, side)
        mask, minimum, _ = search._factored_mask_for_battle(root.battle, side, space, obs)
        pairs, probs, _ = policy.top_joint_actions(
            obs, mask, minimum, space, limit=space.slot_size**2
        )
        legal = set(map(str, root.battle.legal_choices(side)))
        indices = variants._legal_indices(root, side, obs, pairs, space, legal)
        wires = list(indices)
        reps, _ = variants._plan_representatives(
            [variants.joint_plan(w) for w in wires], probs[list(indices.values())]
        )
        ordered = [wires[i] for i in variants._fill(reps, len(wires), 12)]
        if not ordered:
            raise ValueError("No ranked legal action")
        worlds.append((root, weight, ordered))
    return worlds


def inspect_position(
    player, channel, battle, decision, rebuilt, evidence, trace, policy, space, args
):
    for key in (
        "turn",
        "phase",
        "request_sequence",
        "observation_cutoff",
        "state_sha256",
        "legal_actions_sha256",
    ):
        if decision[key] != rebuilt[key]:
            raise ValueError(f"Replay mismatch: {key}")
    if any(hasattr(battle, k) for k in ("_vgc_direct_root", "_vgc_direct_side")):
        raise ValueError("Unexpected private state")
    team = player._own_packed_team
    audit.bind_own_team(team)
    memory = player._memory_for(battle)
    mirror = audit.AuditMirror(team, args.worlds)
    try:
        for hypothesis in mirror.hypotheses(battle, memory=memory, worlds=args.worlds):
            mirror.build(battle, hypothesis, memory=memory)
        ranked = ranked_worlds(mirror.built, policy, space) if policy is not None else []
        records, markers, labels, _ = evidence
        record = records[markers[decision["observation_cutoff"]]]
        if record["turn"] != decision["turn"]:
            raise ValueError("Wrong evidence turn")
        components = audit.observed_components(record, labels)
        coverage, _ = audit.coverage(mirror.built, [], components)
        result = dict(status="ok", observed_components=components, coverage=coverage)
        for width in (8, 12) if ranked else ():
            selected = [
                audit.SearchedWorld(root, weight, wires[:width], [0.0] * len(wires[:width]))
                for root, weight, wires in ranked
            ]
            result[width], _ = audit.coverage(mirror.built, selected, components)
        return result
    finally:
        mirror.close()


def availability(row, field="legal_variants"):
    for i, c in enumerate(row["observed_components"]):
        if c["kind"] in ("switch", "move"):
            yield c["kind"], any(w["slots"][i][field] for w in row["coverage"])
    if all(c["kind"] != "unknown" for c in row["observed_components"]):
        yield "joint", any(w["joint"][field] for w in row["coverage"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, default=Path("runs/md_decisions.jsonl"))
    parser.add_argument("--worlds", type=int, default=16, choices=range(1, 17))
    parser.add_argument(
        "--width-study",
        action="store_true",
        help="Rank A1 at widths 8 and 12, counting coverage only",
    )
    args = parser.parse_args()
    header, rows = read_run(args.baseline)
    if header["source"] != audit.source_identity():
        raise ValueError("Rebuild the baseline for this source")
    args.ladder_log = Path(header["ladder_log"])
    args.sessions = sorted({row["session"] for row in rows.values()})
    args.game = None
    args.outcome = "all"
    policy = None
    width_counts = defaultdict(Counter)
    if args.width_study:
        audit.torch.set_num_threads(1)
        if audit.checkpoint_sha256(Path(header["checkpoint"])) != header["checkpoint_sha256"]:
            raise ValueError("Changed policy")
        policy = audit.load_rust_policy(Path(header["checkpoint"]), device="cpu")
    counts = defaultdict(Counter)
    pending = defaultdict(dict)
    for (tag, sequence), row in rows.items():
        if row["status"] != "ok":
            raise ValueError("Incomplete baseline")
        pending[tag][sequence] = dict(battle_tag=tag, decision_sequence=sequence)
    sizes = Counter()

    def emit(row):
        base = rows[audit.decision_key(row)]
        if row["status"] != "ok" or row["observed_components"] != base["observed_components"]:
            raise ValueError(row.get("reason", "Different observations"))
        sizes[len(row["coverage"])] += 1
        if args.width_study:
            for width in (8, 12):
                for kind, hit in availability(dict(row, coverage=row[width]), "searched_variants"):
                    width_counts[kind][width] += int(hit)
        for (kind, old), (label, new) in zip(availability(base), availability(row), strict=True):
            if kind != label:
                raise ValueError("Unmatched slot")
            counts[kind].update(
                dict(
                    observed=1,
                    baseline=int(old),
                    trial=int(new),
                    gained=int(new and not old),
                    lost=int(old and not new),
                )
            )

    with patch.object(audit, "analyze_decision", inspect_position):
        for game, _ in audit.select_games(args):
            tag = game["battle_tag"]
            if tag in pending:
                bundle = audit.read_json(game["state_replay_path"])
                if bundle["battle_tag"] != tag:
                    raise ValueError("Different battle")
                audit.audit_game(bundle, [], pending.pop(tag), policy, args, emit)
    if pending or sum(sizes.values()) != len(rows):
        raise ValueError("Missing positions")
    print(
        json.dumps(
            dict(
                baseline=header["settings"]["worlds"],
                trial=args.worlds,
                sizes=sizes,
                counts=counts,
                a1_by_width=width_counts,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
