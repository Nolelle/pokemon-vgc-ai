# Exact judge: results, value terms and measured payoffs

> Moved word for word from `CLAUDE.md` on 2026-12-21, so "above"/"below" and "see CLAUDE.md" may point
> to another file in [this folder](README.md). Dated numbers were true when written. Where this
> disagrees with `CLAUDE.md`, `CLAUDE.md` wins.

## Live exact judge and hidden-set preview: current M-C standing (2026-10-08)

- **Exact judge** (`PolicyConfig.exact_judge_live`, ladder `--exact-judge`): the public
  exact search re-ranks the fast search's top candidates. After the repeat-Protect mirror
  fix (the mirror's stall counter had made back-to-back Protect always succeed in every
  exact branch), owner teams vs the 88-team `mc_sheet_pool_v2` HOLDOUT measured
  **821/1408 = 58.3%, cluster-robust [0.550, 0.617]** vs fast search (seed 20261008).
  Every judge number recorded before 2026-10-08 carries the Protect bug; this one does not.
- **Hidden opponent sets at preview** (`infer_hidden_opponent_sets`, ships True): on the
  current M-C priors the pool160 mirror A/B is **52.4% [0.484, 0.564]**, not significant,
  and strongly bimodal (team-effect SD 0.248; 38 teams >= 70%, 30 <= 30%). The earlier
  55-56% predates the M-C set-priors/spreads refresh. Treat it as unproven, not as a win.

## Rung 3a (signed effect term): the exact search's value function had a sign error

`vgc.rl.exact_search._side_position` scored volatiles and side conditions with
`len(...)`, so it could not tell a benefit from an injury. Every active effect was worth
+`exact_search_effect_weight` (12.0) whatever it did:

    our own Leech Seed  +12      our own Substitute  +12
    Stealth Rock, our side  +12  Tailwind, our side  +12

Because `_position_value` is `our_side - opponent_side`, that ran backwards in BOTH
directions at once -- the search read walking into a Leech Seed as good for us, and read
landing a Taunt on the opponent as bad for us -- at roughly 12% of a Pokemon's HP per
effect, which is larger than the gap between many candidate moves. It also paid full
weight for one-shot ability-activation markers (`aftermath`, `dancer`, `ironbarbs`,
`quickdraw`) that are not position advantages at all; those dominate poke-env's
224-member `Effect` vocabulary.

**This was invisible until 2026-09-01.** The public-mirror exact search was a no-op from
33d3a0e to a30bec3 (see the previous section), so `_position_value` deltas were a constant
and no wrong sign inside it could move a decision. Fixing the queue bug is what armed this
one. `vgc/search.py`'s Phase 2c search is NOT affected -- it names Tailwind and the other
side conditions explicitly rather than counting them.

`vgc.position_effects` fixes the sign and nothing else. `exact_search_effect_weight` keeps
its frozen value; this is not a calibration change and no new weight was added.

- **The sign is derived, not hand-listed.** A volatile or side condition applied by a
  FOE-targeting move hurts its holder; one applied by a SELF/ALLY-targeting move helps.
  `tools/export_champions_data.mjs` now exports `volatileStatus`, `selfVolatileStatus`,
  `secondaryVolatileStatuses`, `sideCondition` and `slotCondition` alongside `target` so
  the map regenerates with the data instead of going stale.
- **The rule cross-checks against something written independently.** Derived
  "harmful to the side holding it" reproduces `mechanics_state._LAYERED_SIDE_CONDITIONS`
  (spikes/toxicspikes/stealthrock/stickyweb) exactly, from move targets alone. That
  assertion is a gate test, so a bad derivation cannot land quietly.
- **Restricting to LEGAL moves is what makes the derivation complete.** Octolock,
  Telekinesis, Embargo, Nightmare, Tar Shot, Glaive Rush, Obstruct, Burning Bulwark, Silk
  Trap, Mist, Lucky Chant, Crafty Shield and Mat Block are all `isNonstandard: "Past"` in
  this mod -- a vanilla-gen9 derivation would sign a dozen volatiles that can never occur.
- **Unsignable effects score 0, not +12.** This is deliberate and is itself part of the
  fix. Two small tables cover what the rule cannot see: `_SUPPLEMENT` for effects no legal
  move applies (perish counters, `trapped`, `slowstart`, the Protosynthesis/Quark Drive
  families) and `_OVERRIDES` for the handful the rule mis-signs because they are engine
  bookkeeping (`sparklingaria` marks targets for burn-curing) or genuinely two-sided
  (`lockedmove`, `uproar`, `roost`). Every entry is +1/-1/0 -- there are no magnitudes in
  that module, so it cannot become a tuning surface.
- `PolicyConfig.exact_search_signed_effects` ships **True**. False is the exact
  pre-3a behavior, kept only as the legacy control for same-session A/Bs -- the same
  pattern as `search_respect_our_protect_odds`.
- Gate family `exact_branch_effect_polarity` (`tests/test_position_effects.py`, 32 tests)
  is in the mechanics gate. `policy_approximations.exact_branch_position_value` still
  stands: the weights remain hand-chosen and uncalibrated, which is later work. Only the
  sign is fixed.
- **An effect already on the board cannot change the ranking, and this is general.**
  `search_joint_orders_exact` scores every branch as `_position_value(after) - before`
  with the SAME `before` for every candidate, so any term that is identical across
  branches cancels out of the comparison entirely. A pre-existing Leech Seed is invisible
  to the ranking; only an effect GAINED OR LOST inside the searched turn moves it. This
  is not specific to the effect term -- it is how the whole exact value function behaves,
  and it is the reason a diagnostic that counts effects at the ROOT measures the one case
  that provably cannot matter. The first version of the script did exactly that and
  returned a meaningless 0/110.
- `offline/measure_effect_polarity_impact.py` therefore keys off
  `exchange_values_differ`: did signing the term move any SEARCHED candidate's exchange
  value at all? Root effect counts are still reported, but only as context. Rates are
  clustered by our own team file.
- **Measured impact, 2026-09-02** (`runs/eval/effect_polarity_impact.json`, 110
  decisions / 43 teams, `archetype_pool_150`, diagnostic width): signing moved a searched
  candidate's exchange value on **7/110** decisions, with a largest shift of **12.00**
  points -- exactly `exact_search_effect_weight`, which is the confirmation that the
  mechanism is live and that one effect flip costs exactly one weight. The top pick
  changed on **0/110**.
- **Do not spend a pool A/B on this.** With 0/110 decision changes a win-rate gate is a
  null by construction and would only buy a wide confidence interval around zero. 3a is a
  correctness fix held by a gate test, not a strength claim, and that is the whole of its
  claim. Two real caveats before anyone reads 0/110 as "the effect term does not matter":
  the pool is offence-heavy (only `triple_setup_balance` sets much up), and the diagnostic
  budget is far narrower than production (`search_our_candidates=4`,
  `exact_search_future_samples=1`, one spread hypothesis), so it explores far fewer
  branches in which an effect could appear or disappear. A targeted board that actually
  creates hazards/screens/Leech Seed would measure this properly; the pool cannot.

## Exact judge: seat bug, bookkeeping fixes, and a harness that can measure it (2026-10-05)

- **The public mirror searched a stale board whenever we were p2.** `LiveExactMirror`
  always seated us as mirror p1, so a p2 observation could not become the decision view and
  the search read a template parser the public patch never updated: ~30% of p2 decisions
  had the wrong active Pokemon and ~24% the wrong weather. Exact-vs-exact A/A went
  906/1440 = 62.9% for p1. `vgc.rl.live_mirror.mirror_side` now seats us in the
  observation's own seat; every caller searches that side. After the fix the same A/A gave
  p1 48.8% vs p2 48.6% (2880 games). **Treat p2-seat exact output before this fix as
  suspect**: about half of the first M-C student's teacher labels (`runs/mcv2`), p2 hybrid
  ladder decisions, and p2 graded/reviewed positions. Test: `tests/test_live_mirror_seat.py`.
- **Account names.** Mirror battles used simulator names `p1`/`p2` while branch parsers
  copy the observation's real account name, so on any named account a won branch read as
  lost (-10,000). The mirror now starts Showdown under the observation's names. The
  offline harness (names `p1`/`p2`) never hit this; ladder/hybrid and recorded ladder
  positions did.
- **Scorecard bookkeeping** (`PolicyConfig.exact_search_consistent_accounting`, ships
  True; False = legacy control): unseen opponent reserves count toward the public bring
  size so a first reveal is not a -100 swing; fainted Pokemon score 0 (poke-env keeps
  their boosts/volatiles); draws score 0; `combine_belief_rankings` averages
  `exchange_value`/`myopic_score` instead of copying the modal belief's.
  Test: `tests/test_exact_judge_accounting.py`.
- **Measuring the exact judge.** `evaluate_own_spread_pool.py` built only the fast-search
  `vgc` player, so exact-only knobs were a null there by construction. `--player vgc_exact`
  (`vgc.rl.exact_player.ExactSearchPlayer`) makes every move with the public exact search;
  `--both FIELD=VALUE` sets a shared width; the report counts per-arm fallbacks to the fast
  search and warns above 5%. Narrow width (`search_our_candidates=4`,
  `exact_search_future_samples=1`, `search_opp_candidates=4`) plays 2880 games in ~25 min
  on 10 workers (~0.3 s/decision). Results at narrow width are not production-width claims.
- **Follow-up results (2026-10-05, branch claude/exact-judge-field-horizon; narrow width,
  `--player vgc_exact`, cluster-robust CIs).**
  - KO term (`exact_search_alive_weight` 90 vs 0), 160-team pool: 52.5% [0.501, 0.550]. Ships at 90.
  - **Drop the myopic blend** (`search_myopic_weight` 0 vs 1): M-C train 226 teams 53.5%
    [0.501, 0.569]; archetype 160 pool 53.7% [0.508, 0.567]; M-C holdout 88 teams 51.6%
    [0.467, 0.566] (underpowered, floor +4.1). The myopic score double-counts damage
    (uncapped at remaining HP) on top of the exact value. Shipped as the exact-only knob
    `exact_search_myopic_weight = 0.0` (1.0 = legacy); the fast search keeps
    `search_myopic_weight`. The live `vgc.exact_judge` already ranks by pure
    `exchange_value`.
  - Field-control leaf (`vgc.field_control`, off): 50.2% (pool160), 49.3% x3 weights,
    48.8% x3 on M-C train, 50.2% x3 with myopic 0. No effect. Diagnostic
    (`offline/diagnose_setup_ranking.py`): setup moves are searched when legal (51/54) but
    lose by a median ~200 pts (myopic ~86, one-turn exchange ~74); the field term's median
    contribution is 0. Weather start turns are overwritten by poke-env every upkeep, so
    weather duration is a guess.
  - Multi-turn continuation: N=1 greedy 49.4% (pool160), N=2 greedy 47.8% (M-C train);
    with myopic weight 0 on both arms, N=1 greedy 47.4%, N=1 fast-search continuation
    49.9% [0.468, 0.530]. Four nulls: a fixed continuation policy does not help; do not
    raise N without a smarter continuation (e.g. a small search per continuation turn). Latency (narrow): N=1 p99 ~4 s, N=2 ~7 s, N=3 ~8 s myopic; production width
    N=1 p99 ~42 s (does not fit the 12 s clock cap).
- **Condition durations were wrong in every exact branch** (fixed 2026-10-05, owner's
  hunch, confirmed independently by Codex). poke-env restamps weather on every
  `[upkeep]` line, and switch-in setters (Drought, Surge abilities) were charged a turn
  Showdown never charges, so the mirror rebuilt weather wrong 56/72 and terrain 108/134
  times (Trick Room/Tailwind were right). `vgc.condition_clock` counts Showdown's
  `|upkeep|` ticks since each start line (both ingest paths, copied into mirror views);
  known extenders on the setter (always for our side) count 8 turns from the start.
  Re-verified 266/266 vs the live simulator; hidden opponent extenders still read 5 until
  outlived (Smogon M-C: Pelipper Damp Rock 7%, other setters ~0%). Re-run with correct
  timers on M-C train: field leaf x1 50.1%, x3 49.7% (still null); N=1 fast-search
  continuation **46.3% [0.431, 0.495] -- worse**. Suspect: one random sample per branch
  makes an extra simulated turn mostly dice noise -- REJECTED: N=1 with 4 samples on both
  arms 47.3% [0.438, 0.508]. The fixed continuation policy is the prime suspect.
- **Why the extra turn hurts, and the fixes tried (2026-10-06, M-C train, N=1, narrow).**
  Flip diagnostic (10 games, 130 decisions): N=1 changed the pick in 56 (43%), chose
  setup ~2x as often, and 20/56 flips were decided by a +-10,000 game end inside the
  continuation. Fixes, each vs N=0: continuation weight 0.25 47.8%, 0.5 50.4%;
  `exact_search_continuation_board_terminals` 47.8%; `exact_search_continuation_mode=search`
  (2 of our x 2 opponent options, worst/expectation blend, ~1.6x slower, p99 ~5 s narrow)
  47.8%; search + board terminals **50.1% [0.469, 0.533]** -- removes the harm, adds no
  edge. All knobs ship off. Do not keep tuning continuation at narrow width; the next
  hypothesis needs a different lever (wider first-turn search, or deeper search used only
  offline for teacher labels where the 12 s cap does not apply).
- **Team-plan value, engine-measured (2026-10-06, owner's insight).** Setters are worth what
  they enable (rain -> one-turn Electro Shot; Psychic Terrain -> Expanding Force). Those
  effects live in Showdown callbacks, not move data, so `vgc.plan_value` measures each set's
  per-turn damage gain under all 25 weather x terrain states with the engine
  (`tools/plan_value_probe.mjs`, cache `data/usage/plan_value_cache.json`, owner + 314 pool
  teams). Examples: Archaludon rain +41%HP/turn, Expanding Force users in Psychic Terrain
  +30..49 (one foe) / +53..78 (two foes). Wired into `field_control` behind
  `exact_search_field_measured_plan` (off). Owner teams vs M-C train (asymmetric, 5424
  games, field control + measured plan + fit 0.5 vs off): **51.0% [0.498, 0.522]**;
  terrain_pulse_blastoise 54.6% [0.517, 0.576] (post hoc, survives a 6-way Holm), others
  47.7-51.3%. Needs a pre-registered confirmation (holdout opponents) before shipping.
  Also: live exact judge (fast top-6 + exact re-rank) with the KO term 52.7% [0.498, 0.557];
  fast-search `search_condition_expiry` 50.4% (correctness, off). The fast search never
  models weather/terrain-setting moves or switch-in setters as actions, so the live judge
  can only consider them if the fast search ranks them top-6 anyway.
- **Review fixes and clean reruns (2026-10-07).** Codex found the plan/speed registries were
  process-wide (both A/B arms in one process read each other's sets); fixed by
  `vgc.team_scope` (per-team tables, bound per decision), plus seven smaller fixes (Mega vs
  switch-in weather order, overlapping speed controls, Trick Room double count, accuracy/
  multi-hit branching in the speed probe, separate base/Mega measurements, setter execution
  order, errored cache cells). Clean results: pre-registered holdout confirmation
  (terrain_pulse_blastoise) **52.4% [0.499, 0.549] = FAIL** (docs/archive/prereg/); measured
  Tailwind/Trick Room payoff on top of plan value, owner teams vs train: 49.9% [0.489, 0.510]
  (psyspam_sand 46.9% [0.446, 0.492]); live judge with fast-search setter modelling: 50.5%
  [0.494, 0.516]. All stay off.
- **Still open** (see the 2026-10-05 review): no KO/faint term in `_position_value`
  (violates docs/archive/search_contract.md section 4), Trick Room/weather/terrain score 0, flat
  boost/status weights, one-turn horizon (the fast search's 2-turn forecast was worth
  +7.6 pts), myopic blend double-counts damage.

## Judge stalling and reply diversity (2026-10-09): built, measured offline, both OFF

Ladder session 20261010T003212Z (50 games, correctness pass): losses averaged 1.9 back-to-back
Protects vs 0.05 in wins. Codex verified the Protect mechanics are right; the cause is the
one-turn horizon of `_position_value`. Two knobs, both default False, measured offline by
replaying all 50 `state-replays` bundles through the live judge (`offline/replay_judge_positions.py`:
fast search under the bundle's own config, then the judge once per arm on the same public mirror and
random key; 370 decisions, 321 judged):

- **Passive look-ahead** (`exact_judge_passive_lookahead`, mapped to `exact_search_passive_lookahead`).
  When the judged set holds a passive order (every acting slot Protect-family,
  `vgc.rl.exact_search.is_passive_order`) AND a non-passive one, the judge keeps every passive
  order plus the fast search's best `exact_judge_passive_lookahead_alternatives` (2) non-passive
  ones, and values ALL of them one turn deeper with the existing `continuation_mode="search"`
  machinery (our top 2 x their top 2 on the next turn). It fires on 101/321 judged decisions.
  `..._samples` (0 = judge default of 2) and `exact_search_passive_lookahead_board_terminals`
  are the other levers.
- **Diverse replies** (`exact_search_diverse_replies`): top reply, then a plausible Protect and
  switch reply, then farthest-first by move plan (`exact_search_diverse_reply_min_weight_ratio`
  = plausibility floor on the softmax weight). Weights unchanged.

Pick changes vs the live judge (idle timings: base p50 0.54 s / p99 1.1 s):

| group (n) | look-ahead changed | passive->active / active->passive | repeat Protect picks |
|---|---|---|---|
| all judged (321) | 52 (16%) | 18 / 10 | 34 -> 29 |
| losses, repeat-Protect (37) | 18 (49%) | 10 / 2 | 28 -> 24 |
| game 2695880700 T7-11 (5) | 3 | 2 / 0 | 3 -> 3 |
| wins, Protect in pick (31) | 7 (23%) | 2 / 1 | 1 -> 1 |
| wins, Protect vs foe Tailwind/TR (8) | 2 (25%) | 0 / 0 | 0 -> 0 |

Verdict: look-ahead moves picks (half the loss repeat-Protect decisions) but only trims repeat
Protects by ~15% net, and 17 of the 28 loss repeat-Protect picks are lone-Pokemon endgames where every line
scores about -10,000 anyway. Game 17 T8-T11 are such lost positions: look-ahead breaks the
double Protect in 3 of 5, but the values there are dice on whether a +-10,000 ending lands in
the 2 sampled futures (1 vs 2 samples agree on only 303/321 picks). Board-terminal scoring
(`..._board_terminals`) made repeat Protects go UP (34 -> 36). No ground truth says the changed
picks are better; it needs the pool A/B (use `exact_judge_passive_lookahead_samples=1`, which
fits the 3 s cap: p99 1.7 s, 1/321 timeouts; the default 2 samples gave p99 3.0 s and 7/321
timeouts, p90 1.8 s). Diverse replies: agreement with a 16-reply judge 276/321 = 86.0% (4 replies)
vs 278/321 = 86.6% (diverse 4), mean regret under the 16-reply values 4.77 vs 4.49; no real gain,
no extra latency. Both stay off until an A/B says otherwise.

## Measured plan value (2026-10-06): what weather/terrain ENABLE, measured by the engine

Weather/terrain are worth what they enable for a set (rain: Electro Shot fires in one turn;
sun: Solar Beam; rain/snow: Thunder/Blizzard never miss; Psychic Terrain: Expanding Force
hits both foes at 1.5x; Terrain Pulse/Weather Ball change type). None of that is in
`moves.json`, so `vgc.field_control`'s old fit term valued it at ~0. `vgc.plan_value` +
`tools/plan_value_probe.mjs` measure it: one set vs type-neutral reference foes (one, two,
airborne), 25 weather x terrain conditions, two turns repeating each damaging move, luck
removed (mean roll, no crits/secondaries, accuracy forced but weighted by the engine's own
value), foe HP scaled x10 so big hits are not clipped, Mega Evolve before the condition is
applied. Cache: `data/usage/plan_value_cache.json` (key = canonical set + probe version +
Showdown pin), built by `tools/build_plan_value_cache.py` (owner teams + `mc_sheet_pool_v2`);
eyeball with `offline/plan_value_sanity.py`. `PolicyConfig.exact_search_field_measured_plan`
(OFF) uses it for OUR side only in `field_control` (opponent keeps the estimate); sets
missing from the cache fall back and are counted in `plan_value.FALLBACKS`. Not yet A/B'd:
set `exact_search_field_fit_weight` ~0.5 for the experiment. Checklist test:
`tests/test_plan_value.py` (integration).

## Measured speed payoff (2026-10-06): what Tailwind / Trick Room are worth to a SET

`field_control`'s generic S_t ("fraction of pairings we move first") cannot tell that Tailwind
is worth a lot to a mid-speed hard hitter and nothing to a Pokemon that already outspeeds the
field, or that Trick Room is the plan for a slow bulky attacker and a cost for a fast one.
`vgc.speed_payoff` + `tools/speed_payoff_probe.mjs` measure it with the engine: one subject
set vs each of 12 real M-C reference sets (the most-used species' top item/ability/spread/moves
from the Smogon chaos file, real HP), 1v1 duels (second slot fainted), 2 turns, each side
using its single strongest damaging move into the other in every scenario (bare, our
Tailwind, foe Tailwind, Trick Room), luck removed like plan_value (mean roll, no crits,
accuracy-weighted; recoil/Life Orb count as HP lost). Payoff = (net %HP dealt minus taken
under the condition - bare) / 2, usage-weighted over the panel. It is NONZERO only where
who-moves-first changes a KO or an attack that lands (the metric's point; a pairing with no KO
in two turns scores 0). Cache `data/usage/speed_payoff_cache.json` (owner teams + the 314
`mc_sheet_pool_v2` teams + the 70 most-used usage sets for OPPONENT species), built by
`tools/build_speed_payoff_cache.py`; eyeball with `offline/speed_payoff_sanity.py`.
`PolicyConfig.exact_search_field_measured_speed` (OFF) removes Tailwind/Trick Room from S_t
when every Pokemon it needs is cached and adds the payoff to the fit term (so fit weight ~0.5
applies). Every payoff is a NET duel number, so ours and the foe's are two views of one
exchange and are AVERAGED, never summed: Trick Room = (ours.tr - theirs.tr) / 2, our Tailwind =
(ours.tw - theirs.tw_against) / 2, their Tailwind = (ours.tw_against - theirs.tw) / 2. The
probe measured ONE control on a bare field, so the measured value is used only on turns where
exactly one of {our Tailwind, their Tailwind, Trick Room} is up; overlaps (two Tailwinds cancel,
Tailwind inside Trick Room slows the Tailwind side) are left to the generic S_t, which orders
every combination exactly. Probe luck is branched, not forced (a miss can leave the foe
standing), and a stone holder is measured as base form and Mega form, registered under each
species id. Entries with probe errors are never cached. Not yet A/B'd. Tests:
`tests/test_speed_payoff.py` (integration), `tests/test_field_control.py`.
