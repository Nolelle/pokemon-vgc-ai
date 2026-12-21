# Mechanics correctness passes and the repeat-Protect rule

> Moved word for word from `CLAUDE.md` on 2026-12-21, so "above"/"below" and "see CLAUDE.md" may point
> to another file in [this folder](README.md). Dated numbers were true when written. Where this
> disagrees with `CLAUDE.md`, `CLAUDE.md` wins.

## Mechanics correctness pass (2026-10-09): what the bot simulates now matches the game

The 50-game ladder review and a Codex audit found that the bot's internal model of the battle
was wrong in ways no tuning could fix. All fixed on `claude/mechanics-correctness`, each
behaviour change behind a `PolicyConfig` knob (default True, False = legacy control):

- **Live exact mirror** (`tools/sim_worker.mjs`, `vgc.mechanics_state`, `vgc.rl.live_mirror`):
  opponents could never Mega Evolve (`exact_mirror_opponent_mega`); opponent HP was copied
  from the public PERCENT as absolute HP, so every foe was simulated at ~half its real bulk
  (`exact_mirror_hp_scale`); hidden item guesses were blanked (`exact_mirror_keep_hidden_items`);
  post-Mega stats stayed base-forme (`exact_mirror_mega_stats`); Fake Out reuse, Choice lock,
  toxic stage, Disable move and per-stint Unburden (`exact_mirror_restore_state`); sleep and
  confusion timers enumerated and weighted (`exact_judge_exact_timers`); Mega/non-Mega reply
  twins collapsed (`exact_search_dedupe_mega_replies`). Still open: Substitute HP is reset to
  1/4 max HP on every rebuild.
- **Repeat Protect** is exact: both forced stall outcomes, weighted by the true odds
  (`exact_search_exact_stall_odds`); the fast evaluator scales Protect's bonuses by those odds
  too (`protect_bonuses_scale_with_odds`).
- **Fast search/evaluator**: one canonical weather table `vgc.weather_abilities`
  (`weather_abilities_complete`; sand/snow Megas were invisible), weather accuracy, signed
  Mega weather, single-stone Mega timing, Psychic Terrain vs priority attacks and status,
  Unburden speed, spread recount, move accuracy with alive-probability KO accounting
  (`model_move_accuracy`; no fractional-HP double counting), first-turn-only moves.
- **`vgc.damage`** (ground-truth tested, no knob): sand/snow defence boosts, Body Press /
  Foul Play / Psyshock stats, -ate abilities, Liquid Voice.
- **Evidence** (all 18 knobs on vs off, both arms exact judge, owner teams):
  train 226 teams **1945/3616 = 53.8% [0.521, 0.554]**; holdout 88 teams **760/1408 =
  54.0% [0.520, 0.559]**. Both PASS, every archetype >= 52%. Damage fixes are in both arms.
  Judge measurements before this branch simulated half-bulk, itemless, never-Mega opponents.

### Follow-up (2026-10-09): fast-search forecast locks/accuracy, worker slot, preview leads

- **Forecast move locks** (`forecast_respects_locks`): projected turns (turn 2+) offered every
  learned move, so a Choice Scarf Indeedee locked into Protect was forecast to cast Expanding
  Force (ladder 2695880700 T10: forecast opp_hp_lost 104% / 2 foe faints; with locks + accuracy 8% / 0.14).
  `search._projected_move_locks` records, per resolved exchange, which moves each slot may still
  use: Choice item + this turn's move (ours from the item; the foe's only when its Choice item is
  publicly known, pinned to the move it already used since switching in), foe Encore, our
  request's `disabled` flags (Encore/Disable/no PP), Torment no-repeat. A switching slot carries
  nothing. Taunt is ignored (forecast uses attacks only). Disable/Encore are assumed to last the
  2 projected turns (the request does not say how long is left).
- **Forecast accuracy** (`forecast_move_accuracy`): projected attacks use `hit_probability` for
  move choice and damage, and continue the exchange's alive-probability bookkeeping
  (`ExchangeResult.our_alive/opp_alive`; post-exchange `current_hp` is expected HP, so the forecast
  divides it back to HP-given-alive). Faints, plan progress and `trapped_slots` are expected counts.
- **Worker slot** (`WorkerSlot.owner/cancel`, `VgcPlayer._worker_slot(battle)`): a still-running
  decision worker whose battle is over (opponent left during preview, slow LLM call) is cancelled
  and replaced by a fresh slot, so the next battle's preview/first turn no longer falls back with
  `previous-worker-busy`. A live battle's worker still blocks (one worker per player at a time).
- **Preview leads always Tyranitar + Excadrill (psyspam_sand): not a bug.** For a fixed four,
  `exchange_score` ignores who leads (it averages all four picks) except via the lead-weather
  matrix, so lead choice is decided by `speed_score` = mean lead Speed (opponent-independent;
  `opp_avg_speed` is a constant) x 0.3. Sand Rush doubling under a Tyranitar lead adds ~+20 pts
  against a median 30-pt gap to the next lead pair (100 ladder previews: 100/100 same leads;
  Sand Rush doubling off flips 80/100, speed weight 0 flips 52/100). No wrong sign/double count;
  fixing it needs a lead-specific matchup term (a new feature + A/B), not a knob.

## Bug-fix round 2 A/Bs (2026-10-10)

Owner teams vs the 226 train teams, both arms exact judge, 1808 games each:
`forecast_respects_locks` + `forecast_move_accuracy` 49.7% [0.480, 0.514] (null, kept on as
correctness fixes); `exact_judge_passive_lookahead` (samples 1) 50.0% [0.482, 0.518] (null,
stays off). The poke-env parsing repairs apply to both arms (process-wide), so they are
validated by `offline/audit_battle_parsing.py`, not by these A/Bs. The ladder stalling
pattern (repeated double Protect in losing positions) is still open: the one-turn exact
value prefers surviving a turn; offline bot-vs-bot games rarely produce those positions.

## Repeat-Protect rule (2026-10-10): `forbid_repeat_protect`, ships ON

Ladder losses averaged 1.9 back-to-back Protects per game vs 0.05 in wins (two 50-game
sessions). A repeat Protect succeeds 1/3, then 1/9, and the exact judge's one-turn value ranks
"survive this turn" above trading. The owner asked for a plain rule instead of more value
tuning: an active Pokemon of ours that Protected last turn (poke-env `protect_counter >= 1`; a
failed Protect resets it to 0, so only a successful one counts) may not use a stall-rolling
move again (`vgc.evaluator.STALL_ROLL_MOVES` = Showdown's stalling moves: Protect, Detect,
Spiky Shield, King's Shield, Baneful Bunker, Burning Bulwark, Silk Trap, Obstruct, Endure, Max
Guard; Wide/Quick Guard, Mat Block do not roll). Two exceptions keep it: (a) **forced** --
every legal option for the slot is such a move (Encore, Choice lock); (b) **partner KO** --
the partner's action in the same joint order KOs (evaluator `ko_slots`, hit chance and foe
Protect odds beyond 50%, and `resolves_before` the foe's best move) every foe whose best known
move does at least `protect_low_threat_floor` to the protecting slot. If the filter would
empty the list, the unfiltered list is used.

- **Where**: `vgc.evaluator.apply_repeat_protect_rule`, called from `score_joint_orders` (the
  one source of candidates for the fast search, the exact judge's judged set -- which is a
  subset of the fast search's list -- and `VgcPlayer._cheap_order`, the clock guard's
  fallback). Callers that score the OPPONENT's view pass `repeat_protect_rule=False`
  (`rl.exact_search` replies, `rl.mechanics_oracle` continuation), and
  `search_joint_orders_exact` skips it when the caller supplied a `candidate_selector` (the
  set was fixed upstream; the mirror must not re-filter it with its own view). Known gap:
  the neural hybrid path (`rl.search_guidance`, no compatible M-C checkpoint) hands its own
  selector to the mirror and so is not filtered. Trace note `repeat_protect_rule` when it
  removed orders; kept exceptions are tagged `breakdown["repeat_protect_exception"]`.
- **Measured by replay, not a pool A/B** (self-play rarely makes these positions): see
  `offline/replay_repeat_protect_rule.py` (both ladder sessions, 100 games, 737 move
  decisions, live path = fast search + judge, rule off vs on, same mirror). Numbers in
  `.agents/worklog.md`.
- Tests: `tests/test_repeat_protect_rule.py` (filter, forced, partner KO, fallback, knob).
