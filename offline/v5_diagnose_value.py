"""Audit the frozen V5 C value on actual pre-decision public observations and outcomes."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pikapro.rl
import torch

from offline import v5_full_game as base
from offline import v5_coverage_pool_games as games
from offline.v5_opening_study import CHECKPOINT, LADDER_SHA256, TEAM
from selfplay.v5_teacher import digest, json_digest, load_parent, save_json
from vgc.damage import to_id
from vgc.rl.context_order import CONTEXT_OBS_SIZE, ContextOrder
from vgc.rl.rust_policy import RICH_MON_WIDTH, RICH_OBS_SIZE

OUT = Path("runs/v5_diagnose_value")
RATED = Path("runs/ladder-v5-coverage/ladder.jsonl")
OFFLINE = Path("runs/v5_coverage_pool/width24")
ROSTERS = OFFLINE.parent / "rosters.json"
N_BOOTSTRAP = 2000


def public_hp_prediction(obs):
    """Crude remaining-HP signal: unknown opposing bench members assumed healthy."""
    mons = obs[: 12 * RICH_MON_WIDTH].reshape(12, RICH_MON_WIDTH)
    own, foe = mons[:6], mons[6:]
    own_brought = own[:, 14] > 0.5
    foe_revealed = foe[:, 12] > 0.5
    if own_brought.sum() != 4 or foe_revealed.sum() > 4:
        return None
    our_hp = float(own[own_brought, 15].sum())
    their_hp = float(foe[foe_revealed, 15].sum()) + 4 - int(foe_revealed.sum())
    if our_hp + their_hp <= 0:
        raise ValueError("Terminal board at decision request")
    return our_hp / (our_hp + their_hp)


def observation_record(obs):
    x = np.ascontiguousarray(obs, dtype=np.float32)
    if x.shape != (CONTEXT_OBS_SIZE,) or not np.isfinite(x).all():
        raise ValueError("Malformed V5 context observation")
    return dict(
        observation_sha256=sha256(x.tobytes()).hexdigest(),
        history_nonzero=bool(np.any(x[RICH_OBS_SIZE:] != 0)),
        public_hp_prediction=public_hp_prediction(x),
    )


@torch.no_grad()
def add_predictions(model, rows, observations):
    if len(rows) != len(observations):
        raise ValueError("Prediction rows do not align")
    for start in range(0, len(rows), 64):
        values = model.values_from_obs(np.stack(observations[start : start + 64])).astype(float)
        if not np.isfinite(values).all() or (np.abs(values) > 1).any():
            raise ValueError("V5 value outside [-1, 1]")
        for row, value in zip(rows[start : start + 64], values, strict=True):
            row["value"] = float(value)
            row["prediction"] = float((value + 1) / 2)


def annotate_turns(rows):
    regular = [row for row in rows if row["phase"] == "move"]
    seen = set()
    unique = []
    for row in regular:
        row["first_at_turn"] = row["turn"] not in seen
        if row["first_at_turn"]:
            seen.add(row["turn"])
            unique.append(row)
    for index, row in enumerate(unique):
        row["regular_requests_after"] = len(unique) - index - 1
    for row in rows:
        if "first_at_turn" not in row:
            row["first_at_turn"] = False
        if "regular_requests_after" not in row:
            row["regular_requests_after"] = None


def rated_prefixes(model, game, metadata, bundle, trace):
    """Feed only the raw message prefix available at the corresponding live cutoff."""
    session = pikapro.rl.ChannelSession(
        "championsvgc",
        observation="rich",
        masks="factored",
        team=bundle["own_packed_team"],
        username=bundle["player_username"],
    )
    history = ContextOrder()
    side = {"p1": 0, "p2": 1}[bundle["player_side"]]
    offset = 0
    rows, observations = [], []
    for decision, entry in zip(bundle["decisions"], trace, strict=True):
        cutoff = decision["observation_cutoff"]
        if not offset <= cutoff <= len(bundle["messages"]) or decision["state"]["finished"]:
            raise ValueError("Invalid or terminal observation cutoff")
        if (
            entry["battle_tag"] != game["battle_tag"]
            or entry["turn"] != decision["turn"]
            or entry["chosen_order"] != decision["chosen_order"]
        ):
            raise ValueError("Decision trace mismatch")
        for message in bundle["messages"][offset:cutoff]:
            if len(message) <= 1:
                continue
            if message[1] in ("win", "tie"):
                raise ValueError("Terminal result reached the model input")
            line = "|" + "|".join(message[1:])
            session.feed_many([line])
            history.observe([line])
        offset = cutoff
        phase = decision["phase"]
        if phase == "team_preview":
            continue
        if phase not in ("move", "forced_switch") or not session.needs_action:
            raise ValueError("No actionable live request at the saved observation cutoff")
        obs = history.encode(session.obs, side)
        record = observation_record(obs)
        note = entry.get("notes", {}).get("rust_decision", {})
        if (
            note.get("history_nonzero") is not None
            and record["history_nonzero"] != note["history_nonzero"]
        ):
            raise ValueError("History presence differs from live trace")
        rows.append(
            {
                **metadata,
                **record,
                "phase": phase,
                "turn": decision["turn"],
                "sequence": decision["decision_sequence"],
                "observation_cutoff": cutoff,
                "recorded_search_value": note.get("search_value"),
                "search_overrode": note.get("search_overrode_policy"),
            }
        )
        observations.append(np.array(obs, dtype=np.float32, copy=True))
    annotate_turns(rows)
    add_predictions(model, rows, observations)
    return rows


def rated(model, sources):
    records = list(map(json.loads, RATED.read_text().splitlines()))
    if len(records) != 200 or Counter(g["rust_search_settings"]["ablation"] for g in records) != {
        "reply8": 100,
        "reply24": 100,
    }:
        raise ValueError("Expected completed 200-game rated sample")
    sources[str(RATED)] = digest(RATED)
    rows = []
    seen = set()
    for game in records:
        tag = game["battle_tag"]
        state_path, trace_path = Path(game["state_replay_path"]), Path(game["trace_path"])
        bundle, trace = json.loads(state_path.read_text()), json.loads(trace_path.read_text())
        sources[str(state_path)] = digest(state_path)
        sources[str(trace_path)] = digest(trace_path)
        if (
            tag in seen
            or tag != bundle["battle_tag"]
            or game["checkpoint_sha256"] != LADDER_SHA256
            or game["open_team_sheets"] != "reject"
            or bundle["open_team_sheets"] != "reject"
            or bundle["own_packed_team"] != TEAM.read_text().strip()
        ):
            raise ValueError("Battle identity, checkpoint or public-information contract mismatch")
        seen.add(tag)
        terminal = [m for m in bundle["messages"] if len(m) > 1 and m[1] in ("win", "tie")]
        if len(terminal) != 1:
            raise ValueError("Missing or duplicate public outcome")
        points = (
            0.5
            if terminal[0][1] == "tie"
            else float(to_id(terminal[0][2]) == to_id(bundle["player_username"]))
        )
        if points != (0.5 if game["won"] is None else float(game["won"])):
            raise ValueError("Live terminal outcome mismatch")
        arm = "original" if game["rust_search_settings"]["ablation"] == "reply8" else "wider"
        metadata = dict(
            dataset="rated",
            arm=arm,
            game=tag,
            cluster=to_id(game["opponent"]),
            outcome=points,
            style="rated",
            opponent_rating=game.get("opponent_rating"),
        )
        rows.extend(rated_prefixes(model, game, metadata, bundle, trace))
    if len({r["game"] for r in rows}) != 200:
        raise ValueError("Rated game missing decision observations")
    return rows


def offline_leg(model, worker, team_order, spec, row, leg):
    tag = f"coverage-{spec['pair']}-{leg['arm']}"
    game = base.PublicGame(worker, tag, team_order, spec["simulator_seed"], base.BUDGET)
    rows, observations = [], []
    seat = spec["ladder_seat"]
    points = 0.5 if leg["winner"] is None else float(leg["winner"] == seat)
    metadata = dict(
        dataset="offline",
        arm=leg["arm"],
        game=tag,
        cluster="|".join(row["base_roster"]),
        outcome=points,
        style=spec["style"],
        training_roster=row["training_roster"],
    )
    try:
        for group in leg["steps"]:
            if game.battle.over:
                raise ValueError("Terminal root in offline decision record")
            for decision in group:
                side = decision["side"]
                snap = base.snapshot(game, side)
                if any(decision[k] != v for k, v in snap.items()):
                    raise ValueError("Offline public observation or legal request mismatch")
                if decision["choice"] not in {str(c) for c in game.battle.legal_choices(side)}:
                    raise ValueError("Illegal actual submitted action")
                if side != seat or decision["kind"] == "team_preview":
                    continue
                obs = game.observation(side)[0]
                record = observation_record(obs)
                if record["observation_sha256"] != decision["observation_sha256"]:
                    raise ValueError("Offline own-seat observation hash differs")
                phase = "move" if decision["kind"] == "move" else "forced_switch"
                rows.append(
                    {
                        **metadata,
                        **record,
                        "phase": phase,
                        "turn": decision["turn"],
                        "sequence": decision["sequence"],
                        "recorded_search_value": decision["search"]["value"]
                        if decision["search"]
                        else None,
                        "search_overrode": decision["choice"] != decision["raw"],
                    }
                )
                observations.append(np.array(obs, dtype=np.float32, copy=True))
            game.step({d["side"]: d["choice"] for d in group})
        if (
            not game.battle.over
            or game.battle.winner != leg["winner"]
            or base.log_digest(game.battle.log("spectator")) != leg["public_log_sha256"]
        ):
            raise ValueError("Offline game replay terminal mismatch")
        annotate_turns(rows)
        add_predictions(model, rows, observations)
        return rows
    finally:
        game.close()


def offline(model, sources):
    plan_path = OFFLINE / "plan.json"
    plan = json.loads(plan_path.read_text())
    rosters = json.loads(ROSTERS.read_text())
    for path in (plan_path, ROSTERS, OFFLINE / "summary.json"):
        sources[str(path)] = digest(path)
    if (
        plan["checkpoint_sha256"] != LADDER_SHA256
        or plan["roster_sha256"] != json_digest(rosters)
        or plan["pairs"] != 96
    ):
        raise ValueError("Wrong offline reference plan")
    result = []
    with base.ReplicaRustWorker() as worker:
        for spec in plan["schedule"]:
            path = OFFLINE / f"pair-{spec['pair']:03d}.json"
            sources[str(path)] = digest(path)
            row = json.loads(path.read_text())
            if (
                row["spec"] != spec
                or row["plan_sha256"] != json_digest(plan)
                or [leg["arm"] for leg in row["legs"]] != ["original", "wider"]
            ):
                raise ValueError("Offline pair identity mismatch")
            teams = games.team_order(TEAM.read_text().strip(), rosters[spec["opponent"]], spec)
            for leg in row["legs"]:
                result.extend(offline_leg(model, worker, teams, spec, row, leg))
    if len({r["game"] for r in result}) != 192:
        raise ValueError("Offline game missing decision observations")
    return result


def auc(predictions, outcomes, weights):
    """Weighted ROC area with half credit for ties, excluding drawn games."""
    keep = (outcomes == 0) | (outcomes == 1)
    p, y, w = predictions[keep], outcomes[keep], weights[keep]
    _, groups = np.unique(p, return_inverse=True)
    positives = np.bincount(groups, weights=w * (y == 1))
    negatives = np.bincount(groups, weights=w * (y == 0))
    denom = positives.sum() * negatives.sum()
    if denom == 0:
        return None
    return float(np.sum(positives * (np.cumsum(negatives) - 0.5 * negatives)) / denom)


def stats(predictions, outcomes, weights):
    weight = weights / weights.sum()
    p = np.clip(predictions, 1e-8, 1 - 1e-8)
    return dict(
        prediction=float(np.sum(weight * predictions)),
        outcome=float(np.sum(weight * outcomes)),
        bias=float(np.sum(weight * (predictions - outcomes))),
        brier=float(np.sum(weight * np.square(predictions - outcomes))),
        nll=float(-np.sum(weight * (outcomes * np.log(p) + (1 - outcomes) * np.log(1 - p)))),
        auc=auc(predictions, outcomes, weights),
    )


def calibration(predictions, outcomes, weights):
    bins = []
    weight = weights / weights.sum()
    for i in range(5):
        lo, hi = i / 5, (i + 1) / 5
        mask = (predictions >= lo) & ((predictions < hi) if i < 4 else (predictions <= hi))
        if mask.any():
            mass = float(weight[mask].sum())
            bins.append(
                dict(
                    lo=lo,
                    hi=hi,
                    n=int(mask.sum()),
                    weight=mass,
                    prediction=float(np.sum(weight[mask] * predictions[mask]) / mass),
                    outcome=float(np.sum(weight[mask] * outcomes[mask]) / mass),
                )
            )
    return bins


def analyze(rows, bootstrap=True):
    if not rows:
        return None
    n_per_game = Counter(r["game"] for r in rows)
    weights = np.array([1 / n_per_game[r["game"]] for r in rows])
    y = np.array([r["outcome"] for r in rows])
    p = np.array([r["prediction"] for r in rows])
    cluster_ids = {name: i for i, name in enumerate(sorted({r["cluster"] for r in rows}))}
    clusters = np.array([cluster_ids[r["cluster"]] for r in rows])
    unique_games = {r["game"]: (r["outcome"], r["cluster"]) for r in rows}
    # Leave the whole opponent/roster cluster out when estimating a prevalence baseline.
    cluster_wins = Counter()
    cluster_games = Counter()
    for outcome, cluster in unique_games.values():
        cluster_wins[cluster] += outcome
        cluster_games[cluster] += 1
    total_points = sum(outcome for outcome, _ in unique_games.values())
    prevalence = np.array(
        [
            (1 + total_points - cluster_wins[r["cluster"]])
            / (2 + len(unique_games) - cluster_games[r["cluster"]])
            for r in rows
        ]
    )
    result = dict(
        n=len(rows),
        games=len(n_per_game),
        clusters=len(cluster_ids),
        raw=stats(p, y, weights),
        chance=stats(np.full(len(rows), 0.5), y, weights),
        prevalence=stats(prevalence, y, weights),
        turn_weighted=stats(p, y, np.ones(len(rows))),
        calibration=calibration(p, y, weights),
    )
    hp_mask = np.array([r["public_hp_prediction"] is not None for r in rows])
    if hp_mask.any():
        hp = np.array(
            [r["public_hp_prediction"] for r in rows if r["public_hp_prediction"] is not None]
        )
        result["public_hp"] = dict(
            n=int(hp_mask.sum()),
            benchmark=stats(hp, y[hp_mask], weights[hp_mask]),
            raw_on_same=stats(p[hp_mask], y[hp_mask], weights[hp_mask]),
        )
    if bootstrap and len(cluster_ids) > 1:
        rng = np.random.default_rng(20261220)
        draws = rng.multinomial(
            len(cluster_ids), [1 / len(cluster_ids)] * len(cluster_ids), size=N_BOOTSTRAP
        )
        metrics = defaultdict(list)
        for counts in draws:
            w = weights * counts[clusters]
            if not w.sum():
                continue
            r = stats(p, y, w)
            for key in ("bias", "brier", "nll", "auc"):
                if r[key] is not None:
                    metrics[key].append(r[key])
            metrics["brier_minus_chance"].append(
                r["brier"] - stats(np.full(len(y), 0.5), y, w)["brier"]
            )
        result["cluster_ci95"] = {
            key: np.quantile(v, [0.025, 0.975]).tolist() for key, v in metrics.items()
        }
    return result


def report(rows):
    result = {}
    for dataset in ("rated", "offline"):
        result[dataset] = {}
        for arm in ("original", "wider", "both"):
            current = [
                r for r in rows if r["dataset"] == dataset and (arm == "both" or r["arm"] == arm)
            ]
            regular = [r for r in current if r["phase"] == "move" and r["first_at_turn"]]
            result[dataset][arm] = dict(
                all_regular=analyze(regular),
                opening=analyze([r for r in regular if r["turn"] == 1]),
                turns_2_3=analyze([r for r in regular if 2 <= r["turn"] <= 3]),
                turns_4_5=analyze([r for r in regular if 4 <= r["turn"] <= 5]),
                turns_6_plus=analyze([r for r in regular if r["turn"] >= 6]),
                before_final_two_requests=analyze(
                    [r for r in regular if r["regular_requests_after"] >= 2]
                ),
                forced_switch=analyze(
                    [r for r in current if r["phase"] == "forced_switch"], bootstrap=False
                ),
                repeated_move_requests=sum(
                    r["phase"] == "move" and not r["first_at_turn"] for r in current
                ),
            )
    return result


def run():
    torch.set_num_threads(1)
    if digest(CHECKPOINT) != LADDER_SHA256:
        raise ValueError("Frozen value checkpoint changed")
    sources = {
        str(Path(__file__).resolve()): digest(__file__),
        str(CHECKPOINT): LADDER_SHA256,
        str(TEAM): digest(TEAM),
        "src/vgc/rl/v5_live.py": digest("src/vgc/rl/v5_live.py"),
        "src/vgc/rl/context_order.py": digest("src/vgc/rl/context_order.py"),
    }
    model = load_parent(CHECKPOINT)
    rows = rated(model, sources)
    print(f"Rated prefixes: {len(rows)}", flush=True)
    rows.extend(offline(model, sources))
    print(f"All decision prefixes: {len(rows)}", flush=True)
    return rows, sources


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    rows, sources = run()
    result = report(rows)
    if args.verify:
        saved = json.loads((OUT / "rows.json").read_text())
        if len(saved) != len(rows) or any(
            a.keys() != b.keys()
            or any(a[k] != b[k] for k in a if k not in ("value", "prediction"))
            or not np.isclose(a["value"], b["value"], atol=1e-7)
            for a, b in zip(saved, rows, strict=True)
        ):
            raise ValueError("Reconstructed public observation or value prediction changed")
        manifest = json.loads((OUT / "manifest.json").read_text())
        if manifest != sources or json.loads((OUT / "summary.json").read_text()) != result:
            raise ValueError("Verification source/evaluation mismatch")
        print("Verified all value predictions and clustered statistics", flush=True)
    else:
        save_json(OUT / "rows.json", rows)
        save_json(OUT / "manifest.json", sources)
        save_json(OUT / "summary.json", result)
        print("Saved raw value trajectory calibration", flush=True)


if __name__ == "__main__":
    main()
