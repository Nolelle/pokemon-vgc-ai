"""Infer opponents' hidden Stat Points from damage and turn order seen in saved games.

Uses the bot's own evidence rule (vgc.opponent_belief) over a wider set of candidate
spreads, and pools the earlier half of a roster's games. The later half is only scored.
"""

from __future__ import annotations

import asyncio
from collections import defaultdict
from dataclasses import replace
from functools import lru_cache
import json
from multiprocessing import get_context
import os

import numpy as np

from offline import diag_rosters as dr
from selfplay.v5_teacher import json_digest, save_json
from vgc.battle_state_replay import _replay_player
from vgc.opponent_belief import SpreadHypothesis, _physics_evidence_weight
from vgc.damage import FieldState, PokemonState, damage_range
from vgc.data import load_species
from vgc.sets import load_usage_spreads
from vgc.stats import STAT_IDS
from vgc.team_scope import bind_own_team

NATURES = {"atk": ("adamant", "jolly", "brave"), "spa": ("modest", "timid", "quiet")}
KO = 10.0  # added to damage_fraction to mark a knockout (real fractions are at most 1)
MISS = 0.05  # same penalty as the live evidence rule
BULKY = ("bold", "calm", "impish", "careful")


class Evidence:
    """The three observation lists read by the bot's evidence rule."""

    def __init__(self, speed=(), damage=(), defensive=()):
        self.speed_observations = list(speed)
        self.damage_observations = list(damage)
        self.defensive_damage_observations = list(defensive)

    def singles(self, species):
        for name in vars(self):
            for obs in getattr(self, name):
                if obs.opponent_species == species:
                    yield name, obs


def corrected(memory):
    """Offline-only repair of two evidence faults in the live memory (left unchanged there).

    BattleMemory overwrites the opponent's HP before measuring our hit, so every hit we land
    reads as zero damage and is dropped. A knockout is stored as exact damage although it only
    gives a lower bound; it is marked here so the fit can treat it as one.
    """
    outer, inner = memory._observe_damage, memory._observe_defensive_damage
    before = {}

    def observe(message):
        role = str(message[2])[:2]
        key = role, memory._species_for_ident(message[2])
        before[key] = memory._protocol_hp.get(key)
        n, m = len(memory._damage_buffer), len(memory._defensive_buffer)
        outer(message)
        knockout = memory._hp_fraction(message[3]) == 0
        for rows in (memory._damage_buffer[n:], memory._defensive_buffer[m:]):
            for obs in rows:
                if knockout:
                    object.__setattr__(obs, "damage_fraction", obs.damage_fraction + KO)

    def defensive(message, attacker, move_id, role):
        key = role, memory._species_for_ident(message[2])
        if before.get(key) is None:
            memory._protocol_hp.pop(key, None)
        else:
            memory._protocol_hp[key] = before[key]
        n = len(memory._defensive_buffer)
        inner(message, attacker, move_id, role)
        mega = memory.mega_forme(memory.our_role, attacker)
        for obs in memory._defensive_buffer[n:]:
            if mega and obs.attacker_state.species_id != mega:
                ability = dr.pool.to_id(next(iter(load_species()[mega]["abilities"].values())))
                state = replace(obs.attacker_state, species_id=mega, ability=ability)
                object.__setattr__(obs, "attacker_state", state)

    memory._observe_damage, memory._observe_defensive_damage = observe, defensive
    return memory


def explains(species, hypothesis, item, ability, kind, obs):
    """Whether a spread is consistent with one observation (None: not computable)."""
    if kind == "speed_observations":
        one = Evidence(speed=[obs])
        return (
            _physics_evidence_weight(
                species, hypothesis, one, status=None, item=item, ability=ability
            )
            == 1
        )
    if obs.crit:
        return None
    ours = kind == "defensive_damage_observations"
    theirs = PokemonState(
        species_id=obs.opponent_forme or species,
        sp_spread=hypothesis.sp,
        nature=hypothesis.nature,
        item=obs.item or item,
        ability=obs.ability or ability,
        boosts=dict(obs.boosts) if ours else {},
        status=obs.status if ours else None,
    )
    if ours and obs.hp_fraction_before < 1:
        theirs.current_hp = round(theirs.max_hp() * obs.hp_fraction_before)
    pair = (obs.attacker_state, theirs) if ours else (theirs, obs.target_state)
    field = FieldState(
        weather=obs.weather,
        terrain=obs.terrain,
        screens=obs.screens,
        is_doubles=True,
        num_targets=obs.num_targets,
    )
    result = damage_range(*pair, obs.move_id, field)
    if not result.breakdown.get("move_supported", False):
        return None
    knockout = obs.damage_fraction >= KO
    seen = 100 * (obs.damage_fraction - KO * knockout)
    if result.max_percent + 2 < seen:
        return False
    return knockout or result.min_percent - 2 <= seen


def replay_memory(state_path, cutoff=None):
    """Feed only the saved player-visible messages through the live parser and memory."""
    bundle = json.loads(open(state_path).read())
    keys = (
        "schema",
        "own_packed_team",
        "battle_tag",
        "player_username",
        "open_team_sheets",
        "policy_config",
    )
    payload = {k: bundle[k] for k in keys}
    payload["decisions"] = [
        {"chosen_order": d["chosen_order"]} if d["phase"] == "team_preview" else {}
        for d in bundle["decisions"]
    ]
    player, tag = _replay_player(payload)
    player.config = replace(player.config, capture_unknown_species=False)
    player._guarded = lambda battle, kind, decide, fallback: decide()
    player.decide = player.choose_random_move
    bind_own_team(bundle["own_packed_team"])

    corrected(player._memory_for_tag(tag))

    async def run():
        for message in bundle["messages"][:cutoff]:
            if len(message) > 1 and message[1] in ("win", "tie"):
                break
            await player._handle_battle_message([[f">{tag}"], [str(p) for p in message]])

    asyncio.run(run())
    memory = player._memory_for(player._battles[tag])
    return (
        memory.speed_observations,
        memory.damage_observations,
        memory.defensive_damage_observations,
    )


@lru_cache(None)
def candidates(species):
    """Usage spreads (half the prior) plus a coarse legal grid (the other half)."""
    usage = load_usage_spreads().get(species) or []
    total = sum(r["weight"] for r in usage) or 1.0
    rows = [
        SpreadHypothesis(dict(r["sp"]), str(r["nature"]), 0.5 * r["weight"] / total) for r in usage
    ]
    grid = []
    for attack in ("atk", "spa"):
        for hp in (2, 16, 32):
            for power in (0, 16, 32):
                for speed in (0, 12, 22, 32):
                    left = 66 - hp - power - speed
                    if left < 0:
                        continue
                    for share in (0.0, 0.5, 1.0):
                        d = min(32, round(left * share))
                        sp = dict.fromkeys(STAT_IDS, 0)
                        sp.update({"hp": hp, attack: power, "spe": speed, "def": d})
                        sp["spd"] = min(32, left - d)
                        for nature in NATURES[attack] + BULKY:
                            grid.append((sp, nature))
    return rows + [SpreadHypothesis(sp, n, 0.5 / len(grid)) for sp, n in grid]


def log_weights(species, item, ability, evidence):
    rows = candidates(species)
    score = np.log([max(h.probability, 1e-12) for h in rows])
    for i, h in enumerate(rows):
        for kind, obs in evidence:
            if explains(species, h, item, ability, kind, obs) is False:
                score[i] += np.log(MISS)
    return rows, score


def mismatch(species, item, ability, hypothesis, evidence):
    """Share of computable observations the hypothesis cannot explain, by kind."""
    seen = defaultdict(list)
    for kind, obs in evidence:
        ok = explains(species, hypothesis, item, ability, kind, obs)
        if ok is not None:
            seen[kind].append(not ok)
    return {k: (int(np.sum(v)), len(v)) for k, v in seen.items()}


def parse_member(member):
    f = member.split("|")
    values = [int(x or 0) for x in f[6].split(",")]
    values += [0] * (6 - len(values))
    return f, SpreadHypothesis(dict(zip(STAT_IDS, values, strict=True)), f[5].lower(), 1.0)


def with_spread(member, h):
    f = member.split("|")
    f[5] = h.nature
    f[6] = ",".join(str(h.sp.get(s, 0) or "") for s in STAT_IDS)
    return "|".join(f)


def _init():
    os.nice(5)


def _roster(job):
    index, roster, early_paths, late_paths, limit = job
    halves = []
    for paths in (early_paths, late_paths):
        merged = [[], [], []]
        for path in paths:
            for total, part in zip(merged, replay_memory(path), strict=True):
                total.extend(part)
        halves.append(Evidence(*merged))
    rng = np.random.default_rng(index)
    fitted, checks, cache = [], [], {}
    for v, team in enumerate(roster["versions"]):
        members = []
        for member in team.split("]"):
            f, guess = parse_member(member)
            species = dr.pool.member_species(member)
            item, ability = dr.pool.to_id(f[2]) or None, dr.pool.to_id(f[3]) or None
            key = species, item, ability
            if key not in cache:
                early = list(halves[0].singles(species))
                if len(early) > limit:
                    early = [early[i] for i in rng.choice(len(early), limit, replace=False)]
                late = list(halves[1].singles(species))
                late = [late[i] for i in rng.permutation(len(late))[:limit]]
                rows, score = log_weights(species, item, ability, early)
                p = np.exp(score - score.max())
                cache[key] = rows, p / p.sum(), len(early), late
            rows, p, used, late = cache[key]
            pick = (
                guess if not used else rows[int(p.argmax() if v == 0 else rng.choice(len(p), p=p))]
            )
            members.append(with_spread(member, pick))
            checks.append(
                dict(
                    roster=index,
                    version=v,
                    species=species,
                    early=used,
                    late=len(late),
                    before=mismatch(species, item, ability, guess, late),
                    after=mismatch(species, item, ability, pick, late),
                    spread=pick.sp,
                    nature=pick.nature,
                )
            )
        fitted.append("]".join(members))
    return index, fitted, checks


def build(limit=80):
    rosters, groups = dr.load(), dr.frequent()
    jobs = []
    for i, r in enumerate(rosters):
        games = groups[tuple(r["forms"])]
        half = len(games) // 2
        jobs.append(
            (
                i,
                r,
                [g["state_path"] for g in games[:half]],
                [g["state_path"] for g in games[half:]],
                limit,
            )
        )
    checks = []
    with get_context("spawn").Pool(4, _init) as workers:
        for i, fitted, rows in workers.imap_unordered(_roster, jobs):
            verdicts = dr.showdown_legality(fitted)
            if verdicts != [True] * len(fitted):
                raise ValueError(f"Inferred team is not legal: roster {i} {verdicts}")
            rosters[i]["guessed_versions"], rosters[i]["versions"] = rosters[i]["versions"], fitted
            checks += rows
            print("roster", i, "done", flush=True)
    summary = {}
    for when in ("before", "after"):
        total = defaultdict(lambda: np.zeros(2, int))
        for c in checks:
            for kind, counts in c[when].items():
                total[kind] += counts
        summary[when] = {
            k: dict(unexplained=round(float(v[0] / v[1]), 3), n=int(v[1])) for k, v in total.items()
        }
    save_json(
        dr.OUT / "rosters_fitted.json",
        dict(rosters=rosters, checks=checks, summary=summary, rosters_sha256=json_digest(rosters)),
    )
    print(summary)
    worst = defaultdict(list)
    for c in checks:
        if c["species"] == "gholdengo" and "sinistcha" in rosters[c["roster"]]["forms"]:
            worst[c["roster"]].append((c["spread"], c["nature"], c["before"], c["after"]))
    for rows in worst.values():
        for row in rows:
            print("gholdengo", row)


if __name__ == "__main__":
    build()
