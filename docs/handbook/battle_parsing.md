# Battle parsing audits and the @pkmn/client trial

> Moved word for word from `CLAUDE.md` on 2026-12-21, so "above"/"below" and "see CLAUDE.md" may point
> to another file in [this folder](README.md). Dated numbers were true when written. Where this
> disagrees with `CLAUDE.md`, `CLAUDE.md` wins.

## Battle parsing audit (2026-10-09): what the bot READS now matches Showdown

The bot reads Showdown through poke-env 0.15, and poke-env gets real state wrong. Found from
ladder game 2695881082 (`-copyboost` applied backwards: a +evasion Slowbro looked unboosted),
then audited systematically with `offline/audit_battle_parsing.py`: it plays seeded local
battles (synthetic mechanics-heavy teams + the team pools, random/maxpower/heuristic/
vgc_myopic players) and after EVERY step compares each side's bot-visible state
(`snapshot_battle` on both perspectives, with a `BattleMemory`) against the worker's `dump`
of Showdown's own state: forme, types, HP (exact own / percent foe), status + counters,
all 7 boosts, item, ability, volatiles, Protect counter, weather/terrain/Trick Room and side
conditions with remaining durations, charge state, revealed foe moves. Mismatches are grouped
by field and attributed to the protocol messages that touched the Pokemon.

- **Run it**: `.venv/bin/python offline/audit_battle_parsing.py --battles 2400 --workers 8`
  (~50 s on 8 cores, 85k perspective-compares). `--disable-fixes all` replays the same seeds
  with every repair off (the before arm); `--trace-index N` prints one battle step by step;
  `--fail-on-unexplained` exits 1 on a group that is neither a documented limitation nor
  legitimately hidden. `tests/test_battle_parsing_audit.py` (integration) runs 40 seeded
  battles and requires no unexplained group, and requires the repair-free arm to have some.
- **Result (seed 99, 2400 battles)**: 11,186 mismatch episodes with repairs off, 153 with them
  on; 0 unexplained, 88 in documented limitations, 65 legitimately hidden (a foe's
  Damp Rock / Light Clay / Terrain Extender).
- **Repairs live in `vgc.poke_env_compat`** (method patches on poke-env + stateful message
  hooks; names in `ALL_FIXES`, switchable via `VGC_DISABLE_COMPAT_FIXES` or
  `set_disabled_fixes`), plus three fixes in our own layers: `vgc.mechanics_state` (layered
  side conditions reported a START TURN as their layer count because the condition clock
  overwrote it, so the exact mirror got up to 14 layers of Toxic Spikes; poke-env marker
  effects such as `typechange`/`futuresight`/`whirlpool` reached Showdown as bogus volatiles;
  a foe's consumed item read as "unknown", so the mirror kept its guessed Focus Sash/Sitrus),
  `vgc.condition_clock` (Light Clay screens last 8 turns) and `vgc.battle_memory` (a Worry
  Seed / Trace result was recorded as the foe's base ability).
- **Biggest defects found**: `-copyboost` reversed (Psych Up, Costar); single-turn effects
  (Endure, Helping Hand, Destiny Bond) and activation markers (Struggle, Quick Claw) never
  ended, and `vgc.rl.live_mirror` writes every poke-env effect into Showdown's `volatiles`,
  so a stale Endure/Protect/Helping Hand was live in the exact search; Baton Pass dropped
  the passed boosts; 16 Champions Megas have a different ability than poke-env's vanilla
  dex (Garchomp-Mega-Z Levitate, Golisopod-Mega Tough Claws, ...) so they were mis-modelled
  or not recognised; Palafin-Hero / Mimikyu-Busted / Aegislash-Blade kept the base species;
  Flash Fire boost "used up" by the first Fire move; Regenerator healed twice; a foe's
  ability revealed by `[from] ability:` lines (Drought, Grassy Surge, Frisk, Water Absorb...)
  was never stored; Worry Seed / Simple Beam / Entrainment made the new ability permanent;
  a skipped charge (Power Herb, Solar Beam in sun, Electro Shot in rain) left the foe
  "preparing"; the toxic/sleep counters were off after replacements, Rest, Snore/Sleep Talk
  and recharge; Illusion dropped the disguise's boosts; own preview-only Pokemon stayed
  `active`.
- **Known limitations** are listed with reasons in the exemption registry
  (`offline/audit_exemptions.py`; there is no `KNOWN_LIMITATIONS` table): a third
  type from Trick-or-Treat / Forest's Curse, ally Skill Swap residue, Fairy Lock, Rest while
  yawned, Imposter listing Transform, a few Illusion paths.
- **Trace attribution**: `VgcPlayer._record_final_choice` (tracing only) re-scores the order
  actually sent and overwrites `chosen_breakdown` / `chosen_breakdown_order`; the evaluator's
  own ranking stays in `top_candidates` labelled as such. Before, the note held whichever
  ranking ran last (ladder game 2695880700 turn 8 explained Trick while a double Protect was
  played).
- Not a strength claim: nothing here was A/B'd for win rate. These are correctness fixes held
  by regression tests (`tests/test_poke_env_repairs.py`, 44 cases, most also assert the bug
  reappears with the repair off).

### Parsing audit, second pass (2026-10-10): the audit itself was made trustworthy

A Codex review found blind spots in the first version; all were closed:

- **Slots by exact position.** Active Pokemon are compared per slot (a left/right swap is a
  defect), not as an unordered set of names.
- **Illusion handled precisely.** The foe side is no longer skipped. While a disguise holds, the
  audit compares what that client is shown (disguise name/species/types over the holder's real
  HP, status, boosts, volatiles); only the deceptive identity (true name, item, ability, moves)
  is exempt. After the break the true Pokemon is compared normally.
- **No category exemptions.** `offline/audit_exemptions.py` holds predicates evaluated on the
  specific finding (a named move/ability/protocol event in that Pokemon's history, a state of the
  dump), each with a one-line reason and a unit test that near-misses are NOT exempt
  (`tests/test_battle_parsing_audit.py`). Anything else is unexplained.
- **Independent reveals.** `offline/audit_protocol.py` re-derives which abilities/items/moves a
  client was shown from the raw lines and shares no code with `poke_env_compat`/`BattleMemory`
  (the Showdown dump arbitrates ambiguous `[of]` holders). New checks: `*_shown_but_unknown`,
  `*_known_but_unrevealed` (an information leak), per exact slot.
- **Coverage.** `--coverage-report` lists which legal moves/abilities/items/volatiles/side and
  field conditions/protocol tags were exercised; `--scenarios` adds 259 generated battles
  (`offline/audit_scenarios.py`: every legal move selected, every ability and item on an active
  Pokemon, Mega stones on their own species). The Mega-stone gap in `TeamBuilder` (it read the
  null `megaEvolves`; the Champions export keeps the species in `itemUser`) is fixed.
  Seed 99, 2400 random battles: moves 91.7% -> 99.6%, abilities present 94.1% -> 99.5%,
  items present 61.4% -> 100%, items triggered 59.6% -> 88.6%. Not exercised: Trace as an
  active ability in scenarios, Milk Drink / Shed Tail selection, hidden-information-only
  messages (`-terastallize`, `-zpower`, `-candynamax`, ... do not exist in this format).
- **Run it** (2 minutes): `.venv/bin/python offline/audit_battle_parsing.py --battles 2400
  --workers 10 --seed 99 --scenarios --coverage-report --fail-on-unexplained`; seeds 99,
  20261009, 777 all report 0 unexplained, 0 errors. The integration test
  `tests/test_battle_parsing_audit.py` runs 40 seeded battles plus a slice of the scenarios.
- **Real defects the stricter audit exposed and repaired** (`vgc.poke_env_compat`, each in
  `ALL_FIXES` with a regression test in `tests/test_poke_env_repairs_pass2.py`): a broken foe
  Illusion left its HP/moves/item on the disguise; our own Zoroark's boosts and one-turn
  effects were filed on its disguise; item reveals via `[from] item:`/`-activate item:`,
  Mega stones and Trick were ignored; `-block`, Trace and Role Play `[of]` ability reveals;
  Trick-or-Treat third type; Castform-type reset; Transform copied species (not current) types;
  Gastro Acid forgot a swapped ability; Gravity left Fly "preparing"; Lock-On/Fairy Lock
  durations; Meganium/Yanmega were read as Mega formes (`"mega" in species_id`); Magic Room /
  Klutz extenders; Receiver/Power of Alchemy memory; `adjacentAllyOrSelf` (Milk Drink) sent
  without a target (`vgc.actions._fill_self_targets`).
- **Remaining exemptions** are listed with reasons in `offline/audit_exemptions.py`. Open
  follow-ups: Mega recognition for Trace Megas (recorded from `detailschange`), the stall
  counter after a CALLED Protect (Copycat/Instruct/Sleep Talk), a transformed Pokemon's revealed
  ability read back as unknown, Rest sleep counter off by one.
- **Re-run on main after PR #41 (2026-10-12): not 0.** Seed 99 x 2400 shows 5 unexplained
  groups / 7 episodes (seeds 20261009, 20261010: 5 / 5-6): a sleep counter after Confuse Ray,
  atk/spa boosts around Protect + Taunt, a Light Screen duration after `-fail`, one foe HP
  percent near Quick Claw. Small and open; triage before the next `--fail-on-unexplained` run.

### @pkmn/client shadow trial (2026-10-12): keep poke-env as the reader

Owner asked whether `@pkmn/client` (pkmn/ps) should replace poke-env for READING battles.
Measured offline with the parsing audit grading three readers on identical battles
(2400 battles x 3 seeds), unexplained mismatch episodes per seed:
raw poke-env (`--disable-fixes all`) ~15,400; `@pkmn/client` 741-844; repaired poke-env 5-7.
**Decision: keep repaired poke-env; do not migrate.** pkmn natively avoids ~22 of 57
poke-env repairs (-copyboost, Champions Mega abilities, single-turn effects, counters, Baton
Pass, Regenerator, ...) but has ~13 defects of its own -- worst: a Pokemon returning to an
empty slot is rebuilt blank (forgets item/ability/moves; `lastPokemon` check in the client
source, confirmed by Codex), in ~5% of battles -- and does not track the Protect counter or
charge state. It is also only a reader: login/connection, legal orders, team preview and OTS
handling would all need rebuilding. Latency ~1 ms/decision, 0 crashes; speed was not the issue.
Codex's fairness review: the ordering holds, but pkmn's counts are inflated somewhat (reveal
tracker ignores `cant`/Poltergeist reveals, blanket Illusion/Transform triage, extender
duration ranges collapsed to the lower bound). Not fixed: a ~100x gap does not change the call.

- Code is on the unmerged reference branch `claude/pkmn-shadow-trial` (`tools/pkmn_reader/`,
  `offline/pkmn_shadow.py`, audit `--reader both`, 13 client-defect repros). Reopen only if
  poke-env becomes unmaintainable or pkmn fixes the returning-Pokemon defect.
- **M-C data for any `@pkmn/*` tool**: never use its published dex/mods (M-B era: wrong Mega
  Z abilities, Meteor Assault 150). Build `@pkmn/data` `Generations` from OUR pinned Showdown,
  `Dex.mod('champions')`, wrapped in a Proxy whose `forGen(9)` returns the mod --
  `new Generations(dex).get(9)` silently calls `forGen(9)` and drops the mod. Our sim Dex
  objects also lack `kind`, which the client needs to record `[from] ability:/item:` reveals.
