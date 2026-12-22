"""Public V5 teacher labels from an exactly replayed, ordinary PPO batch."""

from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass
from hashlib import sha256
import time

import numpy as np
import torch

from selfplay.distill_search_rust import (
    _build_legal_signature_index,
    _choice_signature,
)
from selfplay.order_rollouts import _forced_pairs, _projected_log
from vgc.battle_memory import BattleMemory
from vgc.models import PolicyConfig
from vgc.rl.context_order import CONTEXT_OBS_SIZE, ContextOrder
from vgc.rl.env import DirectBattle
from vgc.rl.replica_engine import ReplicaRustWorker
from vgc.rl.rust_search import (
    _choice_str_from_slots,
    _factored_mask_for_battle,
    search_public_rust,
)
from vgc.rl.v5_live import V5LivePolicy, V5RustExactMirror


@dataclass(frozen=True)
class SearchBudget:
    worlds: int = 4
    actions: int = 4
    seeds: int = 2
    iterations: int = 2000
    rollout_turns: int = 1

    def __post_init__(self):
        if not (1 <= self.worlds <= 16 and 2 <= self.actions <= 8 and 1 <= self.seeds <= 8):
            raise ValueError("Invalid pilot search width")
        if not (1 <= self.iterations <= 10000 and 0 <= self.rollout_turns <= 1):
            raise ValueError("Invalid pilot search depth")


def game_schedule(pool, count, seed):
    """The same draw sequence as v53_rollout.collect, before any network action."""
    rng = np.random.default_rng(seed)
    weights = np.array([w for _, w in pool], dtype=float)
    probs = weights / weights.sum()
    return [
        dict(
            teams=rng.choice(len(pool), 2, replace=False, p=probs).tolist(),
            simulator_seed=rng.integers(1, 65536, 4).tolist(),
        )
        for _ in range(count)
    ]


class PublicGame:
    """A true game used only for playing/replaying and reading each seat's public view.

    Search is called with its own packed team and parsed view. Its hypothetical
    worlds are built by V5RustExactMirror, with no true battle passed to the mirror.
    """

    def __init__(self, worker, tag, teams, seed, budget):
        self.teams = teams
        self.db = DirectBattle.start(worker, tag, *teams, seed=seed, own_team_spreads=True)
        self.battle = worker._games[tag].battle
        self.space = self.battle.space
        self.history = [ContextOrder(), ContextOrder()]
        self.prior = [[], []]
        self.memory = [BattleMemory(tag, our_role=side) for side in ("p1", "p2")]
        self.mirror = [
            V5RustExactMirror(
                teams[i],
                PolicyConfig(exact_search_total_hypotheses=budget.worlds),
                history_provider=lambda _, i=i: self.history[i],
            )
            for i in range(2)
        ]
        self.budget = budget
        self.sync()

    def sync(self):
        for i, side in enumerate(("p1", "p2")):
            lines = _projected_log(self.battle, i, self.prior[i])
            self.history[i].observe(lines[len(self.prior[i]) :])
            self.prior[i] = lines
            view = self.db.battles[side]
            memory = self.memory[i]
            memory.observe_protocol(line.split("|") for line in self.db.last_lines[side])
            memory.observe_battle(view)
            view._vgc_battle_memory = memory

    def step(self, choices):
        self.db.step({f"p{i + 1}": wire for i, wire in choices.items()})
        self.sync()

    def close(self):
        self.db.close()

    def observation(self, side):
        rich = self.battle.encode_rich(side)
        obs = self.history[side].encode(rich, side)
        if obs.shape != (CONTEXT_OBS_SIZE,) or not np.isfinite(obs).all():
            raise ValueError("Invalid pre-action V5 observation")
        mask, min_switches, mapping = _factored_mask_for_battle(self.battle, side, self.space, rich)
        return obs, mask, min_switches, mapping

    def search(self, side, policy, rng):
        view = self.db.battles[f"p{side + 1}"]
        result, audit = search_public_rust(
            view,
            self.teams[side],
            policy,
            mirror=self.mirror[side],
            memory=self.memory[side],
            seed=int(rng.integers(0, 2**31)),
            worlds=self.budget.worlds,
            actions=self.budget.actions,
            seeds=self.budget.seeds,
            iterations=self.budget.iterations,
            rollout_turns=self.budget.rollout_turns,
        )
        return result, audit


def map_search_result(game, side, result, audit):
    """Map using exact own request signatures. Discard the whole result if incomplete."""
    if (
        audit.get("cancelled")
        or audit.get("reviving_fallback")
        or audit.get("budget_trimmed")
        or int(audit.get("searched", 0)) < 1
    ):
        return None
    if "root_slot_moves" not in audit or "root_team_species" not in audit:
        return None
    probs = np.asarray(result.probabilities, dtype=np.float64)
    if (
        not len(probs)
        or len(probs) != len(result.actions)
        or not np.isfinite(probs).all()
        or (probs < 0).any()
        or not np.isclose(probs.sum(), 1.0)
        or not np.isfinite(result.value)
        or not -1.0 <= result.value <= 1.0
    ):
        raise ValueError("Malformed public search result")
    legal, _, _ = _build_legal_signature_index(game.battle, side)
    mapped = defaultdict(float)
    for wire, probability in zip(result.actions, probs, strict=True):
        if probability == 0:
            continue
        signature = _choice_signature(wire, audit["root_slot_moves"], audit["root_team_species"])
        choice = legal.get(signature)
        if choice is None:
            return None
        mapped[str(choice)] += float(probability)
    return dict(mapped)


def agreement(distributions):
    """Mean soft target and common probability mass across independent search repeats."""
    all_actions = sorted(set().union(*distributions))
    probs = np.asarray([[d.get(a, 0.0) for a in all_actions] for d in distributions])
    if not np.isfinite(probs).all() or not np.allclose(probs.sum(1), 1.0):
        raise ValueError("Invalid mapped target mass")
    return all_actions, probs.mean(0), float(probs.min(0).sum())


def joint_target(game, side, obs, mask, min_switches, mapping, actions, probabilities, value):
    """Convert the full soft distribution to sparse joint pairs without dropping tail mass."""
    legal = {str(choice): choice for choice in game.battle.legal_choices(side)}
    space = game.space
    req_to_obs = {req: row for row, req in mapping.items()}

    def encode(slot):
        i = int(space.encode_slot(slot))
        if space.switch_base <= i < space.pass_index:
            return space.switch_base + req_to_obs[i - space.switch_base]
        return i

    pairs = np.asarray(
        [[encode(slot) for slot in legal[wire].actions] for wire in actions], dtype=np.int64
    )
    if pairs.shape != (len(actions), 2) or not mask[pairs[:, 0]].all():
        raise ValueError("Teacher targets outside slot-0 mask")
    masks = space.pair_mask(
        np.broadcast_to(mask[None], (len(pairs), len(mask))),
        np.full(len(pairs), min_switches, dtype=np.uint8),
        pairs[:, 0],
    )
    if not masks[np.arange(len(pairs)), pairs[:, 1]].all():
        raise ValueError("Teacher targets outside conditional slot-1 masks")
    for wire, pair in zip(actions, pairs, strict=True):
        if _choice_str_from_slots(*pair, space, mapping) != wire:
            raise ValueError("Teacher joint action did not round-trip")
    return dict(
        obs=obs.copy(),
        mask0=mask[: space.slot_size].copy(),
        mask1=masks,
        pairs=pairs,
        probabilities=probabilities.astype(np.float32),
        value=float(value),
    )


@torch.no_grad()
def label_replay(policy, pool, schedule, turns, preview, *, seed, max_roots, repeats, budget):
    """Re-execute exactly the collected choices. Label only from views before submitting them."""
    rng = np.random.default_rng(seed)
    candidates = torch.where((turns["opponent"] >= 0).all(1))[0].numpy()
    selected = set(rng.choice(candidates, min(max_roots, len(candidates)), replace=False).tolist())
    if len(selected) < 8:
        raise ValueError("Need at least eight simultaneous decision candidates")
    queues = defaultdict(deque)
    for row, (game, side) in enumerate(
        zip(turns["game"].tolist(), turns["side"].tolist(), strict=True)
    ):
        queues[game, side].append(row)
    records = []
    counts = dict(attempted=0, mapped=0, agreed=0, replayed=0, search_calls=0, search_seconds=0.0)
    with ReplicaRustWorker() as worker:
        for index, spec in enumerate(schedule):
            teams = [pool[i][0] for i in spec["teams"]]
            game = PublicGame(worker, f"teacher-{index}", teams, spec["simulator_seed"], budget)
            try:
                previews = {}
                for side in range(2):
                    np.testing.assert_array_equal(
                        game.battle.encode_rich(side), preview["obs"][2 * index + side].numpy()
                    )
                    order = int(preview["actions"][2 * index + side])
                    previews[side] = str(game.space.decode(game.space.joint_size + order))
                game.step(previews)
                for _ in range(1000):
                    if game.battle.over:
                        break
                    choices = {}
                    for side in range(2):
                        kind = game.battle.request_kind(side)
                        if kind == "wait":
                            continue
                        row = queues[index, side].popleft()
                        obs, mask, min_switches, mapping = game.observation(side)
                        np.testing.assert_array_equal(obs, turns["obs"][row].numpy())
                        counts["replayed"] += 1
                        action = turns["actions"][row].tolist()
                        wire = _choice_str_from_slots(*action, game.space, mapping)
                        legal = {str(c) for c in game.battle.legal_choices(side)}
                        if wire not in legal:
                            raise ValueError("PPO replay action is illegal")
                        choices[side] = wire
                        if row not in selected:
                            continue
                        counts["attempted"] += 1
                        if kind != "move" or len(legal) < 2:
                            continue
                        distributions, values, trials = [], [], []
                        for _ in range(repeats):
                            start = time.monotonic()
                            result, audit = game.search(side, policy, rng)
                            counts["search_seconds"] += time.monotonic() - start
                            counts["search_calls"] += 1
                            distribution = map_search_result(game, side, result, audit)
                            if distribution is None:
                                break
                            distributions.append(distribution)
                            values.append(result.value)
                            trials.append(
                                dict(
                                    probabilities=distribution,
                                    value=result.value,
                                    worlds=audit["searched"],
                                    exploitability=result.exploitability,
                                )
                            )
                        if len(distributions) != repeats:
                            continue
                        counts["mapped"] += 1
                        actions, probabilities, weight = agreement(distributions)
                        if weight <= 0:
                            continue
                        target = joint_target(
                            game,
                            side,
                            obs,
                            mask,
                            min_switches,
                            mapping,
                            actions,
                            probabilities,
                            float(np.mean(values)),
                        )
                        counts["agreed"] += 1
                        records.append(
                            dict(
                                target=target,
                                weight=weight,
                                row=row,
                                game=index,
                                side=side,
                                turn=int(game.battle.turn),
                                log_sha256=sha256("\n".join(game.prior[side]).encode()).hexdigest(),
                                trials=trials,
                            )
                        )
                    if not choices:
                        raise ValueError("Replay has no actionable requests")
                    game.step(choices)
                if not game.battle.over or any(queues[index, s] for s in range(2)):
                    raise ValueError("PPO replay ended without consuming the complete trajectory")
                z = 0.0 if game.battle.winner is None else 1.0 if game.battle.winner == 0 else -1.0
                if float(preview["target"][2 * index]) != z:
                    raise ValueError("Replay outcome diverged")
            finally:
                game.close()
            print(
                f"teacher replay {index + 1}/{len(schedule)} roots={counts['agreed']}", flush=True
            )
    if counts["replayed"] != len(turns["obs"]) or counts["attempted"] != len(selected):
        raise ValueError("Replay accounting mismatch")
    if len(records) < 8:
        raise ValueError(f"Too few agreed teacher roots: {counts}")
    return records, counts


@torch.no_grad()
def raw_choice(game, side, policy):
    """Choose the highest-probability legal joint pair, like live policy-only play."""
    obs, mask, min_switches, mapping = game.observation(side)
    space = game.space
    legal = {str(c) for c in game.battle.legal_choices(side)}
    if game.battle.request_kind(side) != "force_switch":
        pairs, _, _ = policy.top_joint_actions(obs, mask, min_switches, space, limit=24)
        for pair in pairs:
            choice = _choice_str_from_slots(*pair, space, mapping)
            if choice in legal:
                return choice
        raise ValueError("No legal joint choice from policy")
    # The simulator's replacement pair constraints can differ from ordinary
    # pair_mask. Use complete legal choices to constrain both slots.
    forced = _forced_pairs(game.battle, side, space, mask, mapping)
    enc = policy.encode_board(torch.from_numpy(obs[None]).to(policy.device))
    first = np.asarray(sorted(forced), dtype=np.int64)
    first_mask = torch.zeros(space.slot_size, device=policy.device, dtype=torch.bool)
    first_index = torch.from_numpy(first).to(policy.device)
    first_mask[first_index] = True
    log0 = policy.slot0_logits(enc)[0].masked_fill(~first_mask, -torch.inf).log_softmax(0)
    second_mask = torch.from_numpy(np.stack([forced[i] for i in first])).to(policy.device)
    log1 = (
        policy.slot1_logits(enc.expand_batch(len(first)), first_index)
        .masked_fill(~second_mask, -torch.inf)
        .log_softmax(1)
    )
    scores = log0[first_index, None] + log1
    best = int(scores.flatten().argmax())
    choice = _choice_str_from_slots(
        int(first[best // space.slot_size]), best % space.slot_size, space, mapping
    )
    if choice not in legal:
        raise ValueError("Policy produced an illegal replacement choice")
    return choice


@torch.no_grad()
def choose_preview(game, side, policy: V5LivePolicy, rng):
    obs = torch.from_numpy(game.battle.encode_rich(side)[None]).to(policy.device)
    logits = policy.preview_logits(policy.encode_board(obs))[0]
    probs = logits.cpu().softmax(-1).numpy().astype(float)
    index = int(rng.choice(len(probs), p=probs / probs.sum()))
    return str(game.space.decode(game.space.joint_size + index))
