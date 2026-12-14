"""Offline alternatives for choosing opponent replies in the matrix search."""

from collections import Counter
from contextlib import ExitStack, contextmanager
from unittest.mock import patch

import numpy as np

from vgc.rl import rust_search as search

VARIANTS = ("a1", "a2", "a3")


def joint_plan(wire):
    """Represent both actions, preserving switches and Mega Evolution but collapsing targets."""
    plan = []
    for slot, part in enumerate(wire.removeprefix("/choose ").split(",")):
        action = search._parse_pikapro_slot(part, slot, [], [])
        plan.append((action[0], action[1], action[3]) if action[0] == "move" else action)
    return tuple(plan + [("pass",)] * (2 - len(plan)))


def _plan_representatives(plans, probs):
    mass = Counter()
    first = {}
    for idx, (plan, prob) in enumerate(zip(plans, probs, strict=True)):
        mass[plan] += float(prob)
        first.setdefault(plan, idx)
    return sorted(first.values(), key=lambda idx: (-mass[plans[idx]], idx)), mass


def _fill(selected, size, width):
    return list(dict.fromkeys((*selected, *range(size))))[:width]


def _expected_coverage(plans, probs, width):
    _, joint_mass = _plan_representatives(plans, probs)
    slot_masses = (Counter(), Counter())
    for plan, prob in zip(plans, probs, strict=True):
        for slot, action in enumerate(plan):
            slot_masses[slot][action] += float(prob)

    selected = []
    open_indices = set(range(len(plans)))
    covered_plans = set()
    covered_slots = (set(), set())

    def gain(idx):
        plan = plans[idx]
        # Each of the three feature levels contributes one unit of total prior mass.
        return (
            float(probs[idx])
            + (joint_mass[plan] if plan not in covered_plans else 0.0)
            + 0.5
            * sum(
                slot_masses[slot][action]
                for slot, action in enumerate(plan)
                if action not in covered_slots[slot]
            )
        )

    for _ in range(width):
        idx = max(open_indices, key=lambda i: (gain(i), -i))
        selected.append(idx)
        open_indices.remove(idx)
        covered_plans.add(plans[idx])
        for slot, action in enumerate(plans[idx]):
            covered_slots[slot].add(action)
    return selected


def choose_replies(wires, probs, actions, variant, threat_values=None):
    """Return indices into unique legal wires supplied in decreasing prior order."""
    if variant not in VARIANTS or not 1 <= actions <= 8:
        raise ValueError("expected variant a1/a2/a3 and actions in 1..8")
    width = min(actions, len(wires))
    if width == 0:
        return []

    plans = [joint_plan(wire) for wire in wires]
    if variant == "a2":
        return _expected_coverage(plans, probs, width)

    representatives, mass = _plan_representatives(plans, probs)
    if variant == "a1" or threat_values is None:
        return _fill(representatives, len(wires), width)

    anchors = list(range(min(2, width)))
    remaining = width - len(anchors)
    if remaining == 0 or len(wires) == width:
        return _fill(anchors, len(wires), width)
    anchored_plans = {plans[idx] for idx in anchors}
    screen = [idx for idx in representatives if plans[idx] not in anchored_plans][: 2 * width]
    if not screen:
        return _fill(anchors, len(wires), width)

    values = threat_values([wires[idx] for idx in screen])
    if len(values) != len(screen):
        raise ValueError("expected one shallow value per screened reply")
    largest_mass = mass[plans[representatives[0]]]

    def score(entry):
        idx, value = entry
        # Network value is from our side on [-1, 1]. Compare relative plan mass
        # and harm on [0, 1], keeping the two high-prior wires independently.
        probability = mass[plans[idx]] / largest_mass if largest_mass > 0 else 0.0
        harm = (1.0 - float(np.clip(value, -1.0, 1.0))) / 2.0
        return -(probability + harm), idx

    best = sorted(zip(screen, values, strict=True), key=score)[:remaining]
    return _fill((*anchors, *(idx for idx, _ in best)), len(wires), width)


def _one_turn_values(root, own_wire, reply_wires, policy, space, seed):
    clones = []
    starts = []
    for reply in reply_wires:
        clone = root.battle.fork(seed=seed)
        starts.append(clone.turn)
        if own_wire != "<wait>":
            clone.submit(root.our_side_idx, own_wire)
        if not clone.over and clone.request_kind(root.opp_side_idx) != "wait":
            clone.submit(root.opp_side_idx, reply)
        clones.append(clone)

    search._batch_resolve_forced_switches(clones, starts, root, policy, space)
    values = np.empty(len(clones), dtype=float)
    leaves = []
    pending = []
    for i, clone in enumerate(clones):
        if not clone.over:
            leaves.append(root.encode_obs(clone, root.our_side_idx))
            pending.append(i)
        else:
            values[i] = (
                0.0
                if clone.winner is None
                else (1.0 if clone.winner == root.our_side_idx else -1.0)
            )
    if leaves:
        values[pending] = search._batched_values_from_obs(policy, np.stack(leaves))
    return values


def _legal_indices(root, side, obs, pairs, space, legal):
    _, obs_to_req = search._switch_row_maps(root.battle, side, obs)
    indices = {}
    for i, (a0, a1) in enumerate(pairs):
        wire = search._choice_str_from_slots(a0, a1, space, obs_to_req)
        if wire in legal:
            indices.setdefault(wire, i)
    return indices


@contextmanager
def patch_variant(policy, mirror, *, actions, variant, seed=1):
    """Change only the root opponent move shortlist for the supplied mirror and policy."""
    if variant not in VARIANTS or not 1 <= actions <= 8:
        raise ValueError("expected variant a1/a2/a3 and actions in 1..8")

    original_build = mirror.build
    original_rank = policy.top_joint_actions
    roots = []
    own_wire = None
    tagged = None
    screen_seed = tuple(
        map(int, np.random.SeedSequence(seed).spawn(1)[0].generate_state(4) % (2**16))
    )

    with ExitStack() as stack:

        def build(*args, **kwargs):
            root = original_build(*args, **kwargs)
            roots.append(root)
            original_encode = root.encode_obs

            def encode(battle, side):
                nonlocal tagged
                obs = original_encode(battle, side)
                tagged = None
                if battle is root.battle and battle.request_kind(side) == "move":
                    if side == root.opp_side_idx and side != root.our_side_idx:
                        tagged = (obs, root, side, False)
                    elif variant == "a3" and root is roots[0] and side == root.our_side_idx:
                        tagged = (obs, root, side, True)
                return obs

            stack.enter_context(patch.object(root, "encode_obs", new=encode))
            return root

        def rank(obs, mask, min_switches, space, *, limit=8):
            nonlocal tagged, own_wire
            pending, tagged = tagged, None
            if pending is None or pending[0] is not obs:
                return original_rank(obs, mask, min_switches, space, limit=limit)
            if limit != max(actions * 3, 24):
                raise RuntimeError("root ranking call no longer matches matrix search")

            _, root, side, ours = pending
            if ours:
                ranked = original_rank(obs, mask, min_switches, space, limit=limit)
                own_legal = [
                    {str(c) for c in r.battle.legal_choices(r.our_side_idx)}
                    for r in roots
                    if r.battle.request_kind(r.our_side_idx) != "wait"
                ]
                candidates = _legal_indices(root, side, obs, ranked[0], space, own_legal[0])
                own_wire = next(
                    (wire for wire in candidates if all(wire in legal for legal in own_legal)),
                    next(iter(candidates), None),
                )
                return ranked

            s = space.slot_size
            pair_bound = int(np.count_nonzero(mask[:s])) * int(np.count_nonzero(mask[s : 2 * s]))
            pairs, probs, value = original_rank(
                obs, mask, min_switches, space, limit=max(limit, pair_bound)
            )
            legal = {str(choice) for choice in root.battle.legal_choices(side)}
            candidates = _legal_indices(root, side, obs, pairs, space, legal)
            indices = np.asarray(tuple(candidates.values()), dtype=int)
            screen = None
            if variant == "a3" and own_wire is not None:
                our_side = root.our_side_idx
                waiting = root.battle.request_kind(our_side) == "wait"
                if waiting or own_wire in {str(c) for c in root.battle.legal_choices(our_side)}:

                    def screen(wires):
                        return _one_turn_values(
                            root,
                            "<wait>" if waiting else own_wire,
                            wires,
                            policy,
                            space,
                            screen_seed,
                        )

            chosen = indices[
                choose_replies(tuple(candidates), probs[indices], actions, variant, screen)
            ]
            return [pairs[i] for i in chosen], probs[chosen], value

        stack.enter_context(patch.object(mirror, "build", new=build))
        stack.enter_context(patch.object(policy, "top_joint_actions", new=rank))
        yield
