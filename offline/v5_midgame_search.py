"""Offline, opponent-only reply interventions through the original V5 matrix solver."""

from __future__ import annotations

from dataclasses import asdict, replace
from hashlib import sha256
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from offline.audit_ladder_decisions import wire_signature
from offline.v5_reply_study import diversity_selection
from offline.v5_switch_study import (
    active_members,
    fit_logistic,
    predict_logistic,
    public_features,
    threshold,
)
from selfplay.distill_search_rust import _build_legal_signature_index, _choice_signature
from selfplay.v5_teacher_data import map_search_result
from vgc.mechanics_state import snapshot_battle
from vgc.rl import rust_search as search

FORECAST_SOURCE = Path("runs/v5_switch_study/rows.json")
MODES = ("incumbent", "diversity", "frozen_reserve", "public_reserve")


class NoMatrix(ValueError):
    """The requested public search does not expose a regular simultaneous matrix."""


def fit_forecasts(checkpoint_sha256):
    data = json.loads(FORECAST_SOURCE.read_text())
    if data["checkpoint_sha256"] != checkpoint_sha256:
        raise ValueError("Forecast labels and frozen actor checkpoint differ")
    rows = [r for r in data["rows"] if r["label"] is not None]
    x = np.array([r["features"] for r in rows])
    y = np.array([r["label"] for r in rows])
    frozen = np.array([r["frozen_probability"] for r in rows])
    fit = fit_logistic(x, y)
    return dict(
        model=fit,
        frozen_cutoff=threshold(y, frozen),
        public_cutoff=threshold(y, predict_logistic(fit, x)),
        labels=len(rows),
        opponents=len({r["opponent"] for r in rows}),
    )


@torch.no_grad()
def forecast(game, side, model, fit):
    obs = game.observation(side)[0]
    encoded = model.model.encode_board(torch.from_numpy(obs[None]).to(model.device))
    logits = model.model.opponent_logits(encoded)[0]
    probs = logits.softmax(-1).cpu().numpy()
    view = game.db.battles[f"p{side + 1}"]
    private = {
        key: vars(view).pop(key)
        for key in ("_vgc_direct_root", "_vgc_direct_side")
        if key in vars(view)
    }
    try:
        state = asdict(snapshot_battle(view))
    finally:
        vars(view).update(private)
    result = dict(frozen_reserve={}, public_reserve={}, slots={})
    for slot, mon in enumerate(active_members(state["opponent_side"])):
        if mon is None:
            continue
        frozen, features = public_features(dict(state=state, turn=state["turn"]), slot, probs[slot])
        public = float(predict_logistic(fit["model"], np.array([features]))[0])
        result["slots"][str(slot)] = dict(frozen=frozen, public=public, features=features)
        if frozen >= fit["frozen_cutoff"]:
            result["frozen_reserve"][slot] = frozen
        if public >= fit["public_cutoff"]:
            result["public_reserve"][slot] = public
    return result


def reserve_switch(selected, fetched, signatures, predictions):
    """The single-column reserve from the coverage study, preserving actual wire targets."""
    for slot in sorted(predictions, key=predictions.get, reverse=True):
        if any(signatures[wire][slot][0] == "switch" for wire in selected):
            continue
        choice = next((wire for wire in fetched if signatures[wire][slot][0] == "switch"), None)
        if choice is not None and len(selected) > 1:
            return [*selected[:-1], choice]
    return list(selected)


def alternative_columns(world, mode, predictions):
    fetched = world["fetched"]
    selected = world["columns"]
    if not fetched:
        return selected
    signatures = world["signatures"]
    if mode == "diversity":
        proposed = diversity_selection(fetched, signatures, width=len(selected))
    else:
        proposed = reserve_switch(selected, fetched, signatures, predictions[mode])
    if len(proposed) != len(selected) or len(set(proposed)) != len(proposed):
        raise ValueError("Opponent reply budget changed")
    return proposed


def mapping_for(game, side, actions, audit):
    if "root_slot_moves" not in audit or "root_team_species" not in audit:
        return [None] * len(actions)
    legal, _, _ = _build_legal_signature_index(game.battle, side)
    mapped = []
    for wire in actions:
        sig = _choice_signature(wire, audit["root_slot_moves"], audit["root_team_species"])
        choice = legal.get(sig)
        mapped.append(str(choice) if choice is not None else None)
    return mapped


def solver_rows(result, worlds, weight):
    """Extract regularized row utilities under the search solver's returned opponent mix."""
    expected = np.zeros(len(result.actions))
    equilibrium = np.zeros(len(result.actions))
    worst = np.zeros(len(result.actions))
    total = sum(w["weight"] for w in worlds)
    for world, q in zip(worlds, result.opponent_probabilities, strict=True):
        m = np.asarray(world["matrix"])
        prior = np.asarray(world["priors"])
        p = prior / prior.sum()
        w = world["weight"] / total
        exp = m @ p
        expected += w * exp
        worst += w * m.min(1)
        equilibrium += w * (weight * (m @ np.asarray(q)) + (1 - weight) * exp)
    return dict(expected=expected.tolist(), worst=worst.tolist(), equilibrium=equilibrium.tolist())


@torch.no_grad()
def run_search(
    game, side, model, seed, fallback, baseline=None, mode="incumbent", predictions=None
):
    """Capture actual matrices and, optionally, replace only the opponent-root ranking.

    All production search branches, world construction, our priors, later rollout
    policy and solver execute unchanged. A search-local wrapper marks the root
    opponent observation by object identity, so later observations are untouched.
    """
    mirror = game.mirror[side]
    build, rank = mirror.build, model.top_joint_actions
    solve = search.search_sampled_worlds
    pending, by_root = {}, {}
    worlds, captured = [], {}
    wanted = (
        {}
        if baseline is None
        else {w["ordinal"]: alternative_columns(w, mode, predictions) for w in baseline["worlds"]}
    )
    if baseline is not None and all(
        wanted[w["ordinal"]] == w["columns"] for w in baseline["worlds"]
    ):
        return {**baseline, "reused": True, "mode": mode}

    def mark(*args, **kwargs):
        root = build(*args, **kwargs)
        index = len(worlds)
        rec = dict(ordinal=index)
        worlds.append(rec)
        by_root[id(root)] = rec
        encode = root.encode_obs

        def observe(battle, player):
            obs = encode(battle, player)
            if battle is root.battle and player == root.opp_side_idx:
                pending[id(obs)] = (obs, root, rec)
            return obs

        root.encode_obs = observe
        return root

    def rerank(obs, mask, minimum, space, *, limit=8):
        result = rank(obs, mask, minimum, space, limit=limit)
        hit = pending.pop(id(obs), None)
        if hit is None:
            return result
        if hit[0] is not obs or limit != 24:
            raise ValueError("Unexpected opponent-root rank call")
        _, root, rec = hit
        battle, opponent = root.battle, root.opp_side_idx
        _, mapping = search._switch_row_maps(battle, opponent, obs)
        moves, team = search._extract_rust_request_meta(battle.request(opponent))
        legal = set(map(str, battle.legal_choices(opponent)))
        pairs, probs, value = result
        indices = {}
        for i, pair in enumerate(pairs):
            wire = search._choice_str_from_slots(*pair, space, mapping)
            if wire in legal:
                indices.setdefault(wire, i)
        rec.update(
            obs_sha256=sha256(obs.tobytes()).hexdigest(),
            fetched=list(indices),
            fetched_priors=[float(probs[i]) for i in indices.values()],
            signatures={wire: wire_signature(wire, moves, team) for wire in indices},
        )
        if rec["ordinal"] not in wanted or not indices:
            return result
        if not set(wanted[rec["ordinal"]]) <= set(indices):
            raise ValueError("Variant fetched a different opponent shortlist")
        chosen = [indices[wire] for wire in wanted[rec["ordinal"]]]
        return [pairs[i] for i in chosen], np.asarray(probs)[chosen], value

    def intercept(public, sampled, select, evaluate, **kwargs):
        result = solve(public, sampled, select, evaluate, **kwargs)
        used = []
        for sw, columns, q in zip(
            sampled, result.opponent_actions, result.opponent_probabilities, strict=True
        ):
            rec = by_root[id(sw.state)]
            rec.setdefault("fetched", [])
            rec.setdefault("signatures", {})
            rec.setdefault("fetched_priors", [])
            rec.setdefault("obs_sha256", None)
            rec.update(
                weight=float(sw.weight),
                columns=list(columns),
                strategy=list(q),
                priors=list(
                    map(float, kwargs["opponent_priors"](sw.opponent_observation, columns))
                ),
                matrix=np.asarray(evaluate(sw.state, result.actions, columns)).tolist(),
            )
            used.append(rec)
        captured.update(
            worlds=used,
            worst_case_weight=kwargs["worst_case_weight"],
            values=solver_rows(result, used, kwargs["worst_case_weight"]),
        )
        return result

    rng = np.random.default_rng(seed)
    with (
        patch.object(mirror, "build", mark),
        patch.object(model, "top_joint_actions", rerank),
        patch.object(search, "search_sampled_worlds", intercept),
    ):
        result, audit = game.search(side, model, rng)
    mapped = map_search_result(game, side, result, audit)
    if not captured:
        raise NoMatrix("Public midgame search returned without a matrix")
    actions = mapping_for(game, side, result.actions, audit)
    if mapped is None:
        chosen = fallback
    else:
        mapped_result = replace(result, actions=tuple(mapped), probabilities=tuple(mapped.values()))
        chosen = mapped_result.actions[search.select_search_action_index(mapped_result, rng)]
    record = dict(
        mode=mode,
        reused=False,
        actions=list(result.actions),
        mapped_actions=actions,
        probabilities=list(result.probabilities),
        choice=chosen,
        value=result.value,
        fallback=mapped is None,
        **captured,
    )
    if baseline is not None:
        if (
            record["actions"] != baseline["actions"]
            or record["mapped_actions"] != baseline["mapped_actions"]
        ):
            raise ValueError("Own shortlist changed during opponent-only intervention")
        for old, new in zip(baseline["worlds"], record["worlds"], strict=True):
            # Both public world reconstruction and 24-pair ranking stay unchanged.
            for key in (
                "ordinal",
                "weight",
                "obs_sha256",
                "fetched",
                "fetched_priors",
                "signatures",
            ):
                if old[key] != new[key]:
                    raise ValueError(f"Opponent world/ranking drift: {key}")
            if new["columns"] != wanted[old["ordinal"]]:
                raise ValueError("Implemented opponent columns differ from planned intervention")
            for wire, p in zip(new["columns"], new["priors"], strict=True):
                if (
                    len(new["columns"]) > 1
                    and wire in old["fetched"]
                    and p != max(old["fetched_priors"][old["fetched"].index(wire)], 1e-9)
                ):
                    raise ValueError("Opponent action prior changed")
    return record
