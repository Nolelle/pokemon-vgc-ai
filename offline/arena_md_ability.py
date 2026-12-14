"""Measure an empirical legal ability fallback for unknown, unsampled opponent sets."""

from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

from offline import arena_md_search as arena
from offline import audit_ladder_decisions as audit
from vgc.damage import to_id
from vgc.data import canonical_species_id, load_species
from vgc.models import PolicyConfig
from vgc.rl import ability_fallback, live_mirror, rust_search
from vgc.sets import set_priors_for


def fill_abilities(battle, config, spreads=None, set_assignments=None, brought=None, *, stats=None):
    rows = live_mirror._opponent_sets(battle, config, spreads, set_assignments, brought)
    if not config.use_set_priors:
        return rows
    known = live_mirror._known_opponent_by_species(battle)
    preview = {
        live_mirror._base_species_id(to_id(m.species)): m for m in battle.teampreview_opponent_team
    }
    priors = set_priors_for(config)
    for row in rows:
        form = row["species"]
        key = live_mirror._base_species_id(form)
        mon = known.get(key) or preview.get(key)
        if (
            mon is None
            or to_id(getattr(mon, "ability", None))
            or to_id((set_assignments or {}).get(key, {}).get("ability"))
        ):
            continue
        inferred = ability_fallback.modal_ability(form, priors)
        if inferred and inferred != row["ability"]:
            if stats is not None:
                stats["changed_sets"] += 1
            row["ability"] = inferred
    return rows


def accuracy(teams):
    priors = set_priors_for(PolicyConfig())
    counts = dict(
        total=0, default_correct=0, modal_correct=0, changed=0, improved=0, worsened=0, unknown=0
    )
    for team in teams:
        for mon in team.split("]"):
            name, form, _, ability, *_ = mon.split("|")
            sp = canonical_species_id(to_id(form or name))
            legal = [to_id(a) for a in load_species()[sp]["abilities"].values()]
            actual = to_id(ability)
            if actual not in legal:
                counts["unknown"] += 1
                continue
            old = legal[0]
            new = ability_fallback.modal_ability(sp, priors) or old
            counts["total"] += 1
            counts["default_correct"] += int(old == actual)
            counts["modal_correct"] += int(new == actual)
            counts["changed"] += int(new != old)
            counts["improved"] += int(old != actual == new)
            counts["worsened"] += int(old == actual != new)
    return counts


def main():
    identity = audit.source_identity
    original = arena.play_leg

    def source():
        return {
            **identity(),
            "ability": {
                "runner": arena.waves.digest(Path(__file__)),
                "fallback": arena.waves.digest(Path(ability_fallback.__file__)),
                "priors": arena.waves.digest(Path("data/usage") / PolicyConfig().set_priors_file),
            },
        }

    def play(worker, space, teams, ladder, policies, job, leg, mode, variant, _rule):
        stats = {"changed_sets": 0}

        @contextmanager
        def rule(*args, **kwargs):
            def replace(*a, **kw):
                return fill_abilities(*a, **kw, stats=stats)

            with patch.object(rust_search, "_opponent_sets", replace):
                yield

        row = original(worker, space, teams, ladder, policies, job, leg, mode, variant, rule)
        return {**row, **stats}

    print(accuracy(arena.load_expanded()[1]))
    with (
        patch.object(arena, "VARIANTS", ("ability",)),
        patch.object(arena, "play_leg", play),
        patch.object(audit, "source_identity", source),
    ):
        arena.main()


if __name__ == "__main__":
    main()
