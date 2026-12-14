"""Offline challenger for the matrix search's opponent reply shortlist."""

from collections.abc import Sequence
from contextlib import ExitStack, contextmanager
from unittest.mock import patch

import numpy as np

from vgc.rl import rust_search as search


def select_move_coverage(choices: Sequence[str], limit: int) -> tuple[int, ...]:
    """Keep the two strongest joint choices and maximize move coverage in the remaining slots.

    Choices must be unique and ordered by descending prior probability. A move covers
    one feature, identified by the acting slot and move. Targets and Mega Evolution
    flags remain in the actual replies. Among equally broad shortlists, prefer the
    earliest choices in the supplied ranking.
    """
    if limit < 0:
        raise ValueError("limit must be nonnegative")
    width = min(limit, len(choices))
    keep = min(2, width)
    anchors = tuple(range(keep))
    if width <= 2 or width == len(choices):
        return tuple(range(width))

    move_bits = {}
    masks = []
    for wire in choices:
        mask = 0
        parts = wire.removeprefix("/choose ").split(",")
        for slot, part in enumerate(parts):
            action = search._parse_pikapro_slot(part, slot, [], [])
            if action[0] == "move":
                key = (slot, action[1])
                mask |= move_bits.setdefault(key, 1 << len(move_bits))
        masks.append(mask)

    anchor_mask = masks[0] | masks[1]
    representatives = {}
    for idx, mask in enumerate(masks[keep:], start=keep):
        uncovered = mask & ~anchor_mask
        if uncovered:
            representatives.setdefault(uncovered, idx)

    # At most eight distinct move features in a doubles position. Track the best-ranked
    # combination for each reachable union of uncovered moves and number of replies used.
    remaining = width - keep
    best = [dict() for _ in range(remaining + 1)]
    best[0][0] = ()
    for mask, idx in representatives.items():
        for size in range(remaining - 1, -1, -1):
            for covered, ranks in best[size].items():
                combined = covered | mask
                if combined == covered:
                    continue
                candidate = (*ranks, idx)
                previous = best[size + 1].get(combined)
                if previous is None or candidate < previous:
                    best[size + 1][combined] = candidate

    def filled(ranks):
        selected = set((*anchors, *ranks))
        for idx in range(keep, len(choices)):
            if len(selected) == width:
                break
            selected.add(idx)
        return tuple(sorted(selected))

    return min(
        (-covered.bit_count(), filled(ranks))
        for by_coverage in best
        for covered, ranks in by_coverage.items()
    )[1]


@contextmanager
def patch_opponent_reply_selector(policy, mirror, *, actions: int):
    """Replace reply selection for public matrix searches using this policy and mirror.

    The mirror tags an observation only when the opponent is choosing a move at the
    root. The policy wrapper consumes the tag by object identity on its next ranking
    call. Owned instances and built roots are restored when the offline search exits.
    """
    if not 1 <= actions <= 8:
        raise ValueError("actions must be in 1..8")

    original_build = mirror.build
    original_rank = policy.top_joint_actions
    pending = None

    with ExitStack() as stack:

        def build(*args, **kwargs):
            root = original_build(*args, **kwargs)
            original_encode = root.encode_obs

            def encode(battle, side):
                nonlocal pending
                obs = original_encode(battle, side)
                pending = None
                if (
                    battle is root.battle
                    and side == root.opp_side_idx
                    and side != root.our_side_idx
                    and battle.request_kind(side) == "move"
                ):
                    pending = (obs, battle, side)
                return obs

            stack.enter_context(patch.object(root, "encode_obs", new=encode))
            return root

        def rank(obs, mask, min_switches, space, *, limit=8):
            nonlocal pending
            tagged, pending = pending, None
            if tagged is None or tagged[0] is not obs:
                return original_rank(obs, mask, min_switches, space, limit=limit)
            if limit != max(actions * 3, 24):
                raise RuntimeError("opponent root ranking call no longer matches matrix search")

            _, battle, side = tagged
            slot_size = space.slot_size
            pair_bound = int(np.count_nonzero(mask[:slot_size])) * int(
                np.count_nonzero(mask[slot_size : 2 * slot_size])
            )
            pairs, probs, value = original_rank(
                obs, mask, min_switches, space, limit=max(limit, pair_bound)
            )
            _, obs_to_req = search._switch_row_maps(battle, side, obs)
            legal = {str(choice) for choice in battle.legal_choices(side)}
            choices = {}
            for idx, (a0, a1) in enumerate(pairs):
                wire = search._choice_str_from_slots(a0, a1, space, obs_to_req)
                if wire in legal:
                    choices.setdefault(wire, idx)

            indices = tuple(choices.values())
            chosen = [indices[i] for i in select_move_coverage(tuple(choices), actions)]
            # Keep the original probability ratios. The matrix solver normalizes across
            # the selected replies. Empty selections retain the incumbent's fallback.
            return [pairs[i] for i in chosen], probs[chosen], value

        stack.enter_context(patch.object(mirror, "build", new=build))
        stack.enter_context(patch.object(policy, "top_joint_actions", new=rank))
        yield
