# pokemon-vgc-ai

Pokemon Showdown VGC bot for `gen9championsvgc2026regmd` -- "[Gen 9 Champions] VGC 2026
Reg M-D": doubles, bring-6-pick-4, level 50, Megas allowed. The format offers mutual-
consent Open Team Sheets, but this bot rejects them and assumes no opponent sheet on the
best-of-one ladder. Backed by the local Showdown checkout's `champions` mod (see
`config/formats.ts` in that repo), not vanilla gen9.

## Current State & Active Direction (2026-12-05)

See [`docs/rust_rl_and_search.md`](docs/rust_rl_and_search.md) and [`README.md`](README.md)
for the current playing/training stack (historical audits and pre-Rust plans now live in
[`docs/archive/`](docs/archive/README.md)):

- **Active playing stack (`--policy-mode rust-search`):** Rust `pikapro 0.3.0` vectorized
  self-play RL (`selfplay/train_rust_vec.py`, `src/vgc/rl/rust_policy.py` `policy_version=4`
  equivariant Transformer over the **95-col / 1,208-float** rich observation) paired with
  Team Preview Rust lookahead (`search_teampreview_rust`) and 2-turn regularized live
  lookahead search (`src/vgc/rl/rust_search.py`, default `"matrix"` mode with root noise
  pruning, uncapped `3×3×3` world axes, cross-world MPS GPU batching; experimental
  `"mcts"` and `"hybrid"` modes in `src/vgc/rl/rust_mcts.py`). Includes
  `load_rust_policy(..., auto_expand_dex=True)` / `expand_dex_embeddings` to warm-start
  `0.2.0` `v4c` checkpoints (`abilities: 318 -> 319` for `Special Order`), Reg M-D
  physics/damage support (`Choice Band`/`Choice Specs`/`Assault Vest`/`Toxic Boost`/
  `Dragon Energy`/`Crush Grip`/`Flash Fire`), and Commander `commanded`/`commanding`
  volatile tracking.
- **Current promoted main checkpoint (`v4c`, 5M warm-started PPO after 15M `v4b`):**
  `runs/rust_v4c_m256_l6_5m/policy_5000000.pt` (`256×6`, `policy_version=4`, `ffn_mult=3`,
  **6.42M params**, lossless `upgrade_v3_to_v4` warm-start from `v4b` `policy_15000009.pt`,
  adds fog-safe `Unburden`/`Flash Fire`/`Imprison`/`Taunt`/`Encore`/`Disable`/`Throat Chop`
  countdowns + pre-computed `2x` Speed/Post-Mega Speed, Combat Physics, 48-class move
  rulebook, and Move Matchup 4x/0x/STAB cues). Beat `v4b (15M)` across every offline test:
  **51.37% (+9.5 Elo)** over 1,024 unseen holdout games, **51.37% (+9.5 Elo)** over 1,024
  High-Elo Meta `w>=3` games, **50.59% (+4.1 Elo)** over 512 `mc_ladder_01` mirrors,
  **36.0/48 (75.0%)** on the `mc_ladder_01` live-search Team Gauntlet (up from `v4b`'s
  `31.0/48` / `64.6%`), and **19.0/32 (59.38%, ~+66 Elo)** in direct `v4c + search` vs
  `v4b + search` on unseen holdout pairs (`turn_p50=0.252s`).
- **Live public Reg M-C ladder baselines (prior to M-D rollout):**
  - **`v4c` (`policy_5000000.pt`, 60 games across 2 sessions):** **42–18 (70.0%)**,
    **peak 1573 Elo** (`59/60` games with `0` fallbacks, `0` crashes, median preview
    `644ms`, normal/critical turn `1232ms`).
  - **`v3c`:** all-time live peak **1593 Elo**; **`v4b`:** **30–30 (50.0%, peak 1501)**
    + **16–14 (53.3%, peak 1493, 14–4 vs non-Archaludon)** prior to PR #60's
    weather-preview-guard removal.
- **Refreshed Reg M-D opponent set priors & pools (2026-12-05):** `data/usage/set_priors.json`
  rebuilt with `tools/build_set_priors.py --fallback-priors data/usage/set_priors_regmc.json`
  across **289** species from **1,797** rated (`>=1200`) Reg M-D replays (`2026-12-02`–
  `2026-12-06`) + **39** validated Reg M-D OTS teams + **106** Reg M-C fallback species
  (`set_priors_regmc.json` backup holds 61,184 Reg M-C replays; `data/usage/spreads.json`
  uses Smogon `2026-11` `1760` chaos stats). Built Reg M-D pools:
  `data/selfplay/v4d_regmd_weighted_manifest.json` (`973` teams, total weight `1,433`:
  `30` M-D OTS @ w=8, `250` M-D synth @ w=2, `693` M-C meta @ w=1; `0` overlap with `9`-team
  `data/selfplay/md_holdout_manifest.json`) and ladder rosters
  `teams/md_ladder_01.packed.txt` / `teams/md_ladder_02.packed.txt`.
- **Next milestone (`Reg M-D Rollout, v4d & Phase D`):** Stamp local Reg M-D readiness
  gates (outside sandbox proxy), run `--local-smoke` + 12-game Day-0 `v4c` Reg M-D ladder
  probe, launch `v4d` warm-start training on `expand_dex_embeddings(v4c)` using
  `v4d_regmd_weighted_manifest.json`, and proceed to Phase D AlphaZero-style search-to-policy
  distillation toward 1700+ live Reg M-D Elo.
- **Note on `.venv` and `pikapro-engine`:** patched `pikapro 0.3.0` is built from permanent
  sibling checkout `/Users/edmundyu/code/projects/pikapro-engine` (`v0.3.0-vgc-patched` @
  `eacb6751` + [`patches/pikapro/0001-rich-encoder-and-patch-public.patch`](patches/pikapro/0001-rich-encoder-and-patch-public.patch) +
  [`0002-transform-last-resort-transient-formes.patch`](patches/pikapro/0002-transform-last-resort-transient-formes.patch) +
  [`0003-champions-commanding-targets.patch`](patches/pikapro/0003-champions-commanding-targets.patch))
  and installed in `.venv` (`95`-col rich encoder, `ITEM_LOST_THIS_STINT`, `flash_fire`/
  `imprison`/`commanded`/`commanding`/`used_moves`/`forme_transient`/`transform_into` in
  `patch_public`, Showdown `412331b93` Flash Fire, `239efba02` Order Up Commander, and
  `7aa073fb2` Commander spread-target exclusion). Avoid overwriting `.venv` with `uv sync`
  without reinstalling `/Users/edmundyu/code/projects/pikapro-engine/crates/pikapro-py`.

## Regulation M-D (2026-12-02 – present)

Live format id is `vgc.config.FORMAT_ID` (`gen9championsvgc2026regmd`). Champions v1.3.0
data was exported from Showdown `7aa073fb2e466ad984fa24619312f87e42543a46`: **422** legal
species/formes (**319** base species), **178** items, **520** moves, **234** abilities.
As of 2026-12-05, `data/replays/gen9championsvgc2026regmd/` holds **1,797** rated (`>=1200`)
M-D replays plus **39** validated OTS teams (`data/selfplay/md_ots_pool/`) and **250**
synthesized M-D teams (`data/selfplay/md_synth_pool/`). Smogon `2026-12` Reg M-D `1760`
chaos stats are not available until Jan 2027; usage/prior tools prefer
`gen9championsvgc2026regmd-1760.json` when present and fall back cleanly to
`gen9championsvgc2026regmc-1760.json`.

## Regulation M-C (2026-09-09 – 2026-12-02, historical)

Historical format id: `gen9championsvgc2026regmc` (superseded by Reg M-D on 2026-12-02).
Champions data was re-exported on 2026-09-09 from Showdown `efe494857`: **390** legal
species/formes, **166** items, **509** moves, **222** abilities. Readiness gates passed after that
export. M-C ranked ran 2026-09-09 through 2026-12-02.

M-C replay corpus (2026-10-01): the public listing held ~65k M-C replays (~3k/day).
`data/replays/gen9championsvgc2026regmc/` has 20,215: every public game rated >=1200
since launch, plus the 468 launch-day files (some 1100-1199). Downloaded with
`--min-rating 1200 --max-pages 1400 --exclude-player laplacestheorems` (our own account).
Ladder bots are NOT excluded by name: the per-game rating filter is the quality gate.
Strong bots stay (`Scorecard-Pokemon`, `SC-SME`, `SC-Control`, median game rating
1264-1301); the weak one (`pcrlbot12d159c39a`, median 1079) is mostly filtered out.
A full backfill needs ~1300 listing pages; the default `--max-pages 100` reaches back only
~1.5 days. Parsed to `data/bc/decisions_regmc.jsonl` (389,762 decision records, all
`format_id`-stamped). Keep the M-B tree (`data/replays/gen9championsvgc2026regmb/`, 2939
replays) as history. `data/usage/set_priors.json` is M-C (`corpus_size: 20215`, built at
`--min-rating 1200` from 19,818 games). Real-team pool: `data/selfplay/mc_sheet_pool_v2/`
(314 teams, M-C spreads), split by `tools/split_team_pool.py` into
`train_manifest.json` (226) and `holdout_manifest.json` (88), grouped by six-species set
so near-copies never straddle the split. The M-C priors A/B numbers below were measured on
the earlier 14,445-replay notes and the M-B-spread `mc_sheet_pool`. `data/usage/spreads.json` is M-C since 2026-10-01: built
from Smogon's 2026-09 chaos stats (`gen9championsvgc2026regmc-1760.json`, 1.63M battles);
`spreads_regmb.json` is the M-B control (`PolicyConfig.usage_spreads_file`). Mix formats in training only with an explicit
`format_id` on every dataset. `tools/parse_replays.py` stamps `format_id` on every record
(replay's `formatid`, cross-checked against the directory name) and aborts without writing
if either is missing/disagrees or a tree spans two formats; `vgc.bc.dataset.check_format_mix`
refuses to combine any unlabelled dataset with another. Decision files parsed before
2026-09-29 are unlabelled -- re-parse them before mixing.

July–August gate numbers, the hybrid guided-search PASS, and the pure-RL 100k closeout
are **M-B-era** measurements. Re-run before treating them as current M-C strength.

Phase 1 scaffold: project skeleton, data export, poke-env baselines, eval harness.

Phase 2a added the damage/mechanics engine (`vgc.stats`, `vgc.damage`, `vgc.sets`) that
Phase 2b's evaluator builds on -- see "Damage/mechanics engine (Phase 2a)" below.

Phase 2b added the real heuristic decision layer: `vgc.evaluator.score_joint_orders`
(in-battle move/switch scoring) and `vgc.team_preview.build_team_order` (4-of-6 pick +
lead order), both wired into `VgcPlayer.decide()`/`decide_teampreview()` and registered
as the "vgc" baseline -- see "Heuristic evaluator / team preview (Phase 2b)" below.

## Champions-mod quirks (read this before writing any game-data code)

This is the single most important thing to know about this repo. The champions mod
diverges from vanilla gen9 in ways that will silently produce illegal or wrong output if
you assume vanilla data:

- **Stat Points, not EVs.** Max 32/stat, 66 total across all six stats -- not the
  vanilla 252/510 EV system. Team files in `teams/` already reflect this.
- **178 legal items in Reg M-D** (see `data/champions/items.json`, already filtered to
  `isNonstandard == null`; up from 166 in Reg M-C): **Choice Band, Choice Specs, Choice
  Scarf, Assault Vest, and Rocky Helmet are all legal in Reg M-D**, while Heavy-Duty
  Boots and Eviolite remain illegal. Don't assume any vanilla-VGC item list.
- **Custom mega roster** with mod-specific stats/abilities (`data/champions/species.json`,
  `isMega` + `requiredItem`). Always resolve megas from the exported data, never from
  memory of vanilla mega mechanics.
- **Learnsets differ from vanilla gen9** -- e.g. Chilling Water replaces Scald for at
  least some species (see `tests/test_data_export.py`). Check
  `data/champions/learnsets.json`, don't assume a move is learnable because it is in
  vanilla gen9.
- **Many real-VGC staples are `Illegal` in this mod.** Always validate a team with the
  showdown repo's `validate-team` CLI (below) before trusting it's legal.
- **ALL game data must come from `data/champions/*.json`** (regenerated by
  `tools/export_champions_data.py` from the showdown repo's `champions` mod), never from
  vanilla-gen9 training-data assumptions.

## Damage/mechanics engine (Phase 2a)

`src/vgc/stats.py`, `src/vgc/damage.py`, and `src/vgc/sets.py` implement Gen-9-mechanics
damage calculation on top of the Champions-mod data. Read `vgc/stats.py`'s and
`vgc/damage.py`'s module docstrings for the full derivation/pipeline -- summary:

- **Stat Points, not vanilla EVs** (see the quirks list above): max 32/stat, 66 total,
  **IVs fixed at 31** (`useStatPoints` requires all-31 IVs -- `sim/team-validator.ts`),
  level fixed at 50 (`Adjust Level = 50`, no `Level Clause Mod` in this format's
  ruleset). The stat formula (`data/mods/champions/scripts.ts::statModify`, confirmed
  empirically against the built sim -- see `tests/test_stats_ground_truth.py`) is
  **linear**, not the vanilla `floor(EV/4)` step function:
  `HP = base + SP + 75`, other stats = `nature(base + SP + 20)`. Every Stat Point is
  worth exactly +1 to the raw stat; this is deliberately designed so SP=32 lands on the
  same number as 252 EVs at level 50 (SP=0 and SP=32 both match the vanilla endpoints
  exactly), just linear in between instead of stepped. `vgc.stats.calculate_stats` is
  the only place this formula should live -- don't reimplement it.
- `vgc.damage.damage_range(attacker, defender, move_id, field)` is the main entry
  point; `PokemonState`/`FieldState` are the small mutable dataclasses it takes,
  `DamageResult` (with a `breakdown` trace dict) is what it returns. No crit roll and no
  Terastallization/Stellar-type mechanics in v1 (out of scope for Phase 2a -- see
  `vgc/damage.py`'s module docstring).
- `vgc.sets.opponent_state(pokemon)` turns a poke-env opponent `Pokemon` (species/item/
  ability/moves known via Open Team Sheets, Stat Points/nature NOT known) into a
  `PokemonState`, using `vgc.sets.load_usage_spreads` (reads `data/usage/spreads.json`,
  generated by `tools/build_usage_spreads.py` -- see "Heuristic evaluator / team preview
  (Phase 2b)" below; gracefully returns `{}` if that file is ever missing/regenerated
  away) or `vgc.stats.default_opponent_spread`/`default_opponent_nature` as the fallback
  for the hidden spread.
- **Ground truth**: `tools/sim_probe.mjs` drives the local Showdown checkout's built
  `dist/sim` `BattleStream` directly (no websocket server) to run scripted battles and
  report actual `|-damage|`/stat values. `tests/test_damage_ground_truth.py` and
  `tests/test_stats_ground_truth.py` (both `integration`-marked) assert our calculator
  against it -- run with `.venv/bin/python -m pytest -m integration` (needs `node`, no
  local server). `tests/sim_harness.py` has the shared driver code and documents a
  useful fact discovered while building this: `[Gen 9 Champions] (Doubles) Custom
  Game`'s ruleset doesn't validate move/item/ability legality at all, so ground-truth
  cases freely mix whatever isolates one mechanic onto a convenient species.

## Heuristic evaluator / team preview (Phase 2b)

`src/vgc/evaluator.py` and `src/vgc/team_preview.py` are the real decision layer built on
Phase 2a's damage engine. Read `vgc/evaluator.py`'s module docstring for the full design
(offense/speed/Protect/status-move/switch/mega scoring) -- summary:

- `vgc.evaluator.score_joint_orders(battle, config) -> list[ScoredOrder]` scores every
  legal joint order from `vgc.actions.enumerate_joint_orders` for the CURRENT turn (a
  myopic 1-turn evaluator -- no multi-ply search). Every weight lives on `PolicyConfig`
  (`vgc/models.py`), individually commented -- there should never be a bare numeric
  literal standing in for a strategic judgment call in `evaluator.py`/`team_preview.py`.
  Pure, unit-tested building blocks (`effective_speed`, `resolves_before`,
  `guaranteed_ko`, `likely_ko`, `mega_species_id`) live at module level for direct
  testing against hand-built `PokemonState`s (see `tests/test_evaluator.py`).
- `vgc.team_preview.build_team_order(battle, config) -> str` scores all `C(6,4)` picks x
  `C(4,2)` lead pairs (90 candidates) against the opponent's previewed 6 and returns the
  `"/team XXXX"` order string (leads first, matching poke-env's own
  `Player.random_teampreview` wire format).
- **Our own team's Stat Points/nature are read directly from poke-env**
  (`Pokemon.evs`/`Pokemon.nature`, populated from the Teambuilder team we supplied) --
  NOT estimated the way `vgc.sets.opponent_state` estimates the opponent's hidden spread.
  Only fall back to `vgc.stats.default_opponent_spread`/`default_opponent_nature` if
  poke-env didn't populate them (shouldn't happen for our own team; see
  `vgc.evaluator._our_pokemon_state`).
- `vgc.sets.normalize_item`/`normalize_status` were promoted from module-private to
  public (small, backward-compatible change -- old `_`-prefixed names still work as
  aliases) so `vgc.evaluator` can reuse the same normalization for our own side instead
  of duplicating it; this was the only `sets.py` contract change Phase 2b needed
  (`load_usage_spreads`'s schema was already exactly what `tools/build_usage_spreads.py`
  produces -- no change needed there).
- `data/usage/spreads.json` (consumed by `vgc.sets.load_usage_spreads`) is generated by
  `tools/build_usage_spreads.py` from a downloaded Smogon chaos-stats file (not
  auto-scraped). Since 2026-10-01 it is the **M-C** dump
  (`data/usage/gen9championsvgc2026regmc-1760.json`, Smogon 2026-09); the M-B build is
  `spreads_regmb.json`. Per id-normalized species, keeps the top 3 Stat Point spreads by
  usage share.
- **`VGC_TRACE=1`** (see `vgc/decision_trace.py`) makes `score_joint_orders` and
  `build_team_order` record their top-K candidates/scores (`PolicyConfig.trace_top_k`)
  and the team-preview choice's score breakdown onto the current `DecisionTrace`,
  readable via `vgc.decision_trace.get_last_trace()` after a `choose_move`/`teampreview`
  call -- the fastest way to see WHY the bot picked what it picked for a given turn.
- Known v1 scope gaps (see individual docstrings for the reasoning, not oversights):
  no multi-ply search (each turn scored independently); opponent's response move for the
  speed/threat discount is their single best KNOWN move, not a full opponent-side
  search; Parting Shot's stat-drop value is a flat proxy (its `-1 Atk/-1 SpA` isn't in
  the exported move data to compute exactly). `vgc.damage._variable_base_power` now
  computes real base power for Weather Ball (type + BP by weather), Water Spout/
  Eruption (BP by attacker HP fraction), Electro Ball/Gyro Ball (BP by a Speed ratio),
  and Grass Knot/Low Kick/Heavy Slam/Heat Crash (BP by species weightkg) -- Charizard-Y's
  Weather Ball is no longer a blind spot (confirmed: it now outranks Heat Wave in sun
  against a neutral target, both single-target and doubles-spread). Everything else with
  a `basePowerCallback` (Flail/Reversal, Return/Frustration, Punishment, Stored Power,
  Natural Gift, Present, etc.) still isn't computable from `PokemonState`/`FieldState`
  alone and still short-circuits with `breakdown["move_supported"] = False`.

## Hidden opponent sets at preview (2026-09-30)

On the ladder a previewed opponent mon has `moves == {}`, usually `ability is None`, and
`item == "unknown_item"` (poke-env fills `ability` only for single-ability species). Until
2026-09-30 `build_team_order` read those raw mons, so every opponent looked moveless (zero
damage onto us in the matchup matrix, no threats in the gameplan) and planless
(`opponent_engines` empty in **46/46** M-C ladder games). Offline OTS gates never showed
it; the direct env and the pool harness are fogged, like the ladder.

- `vgc.sets.opponent_signal_team` is the fix: moves from `opponent_move_ids` (revealed,
  then set priors), ability revealed, else the only legal one, else a weather setter's
  weather ability (including the Mega form of the revealed stone, or of the corpus's
  usual stone when none is revealed), else a speed abuser when a teammate sets that
  weather. The guess feeds plan/role detection only, never a damage `PokemonState`.
- `vgc.evaluator.build_context` uses it in battle too, through
  `_with_revealed_sets`: poke-env writes reveals and faints only onto
  `battle.opponent_team`, never onto `teampreview_opponent_team`.
- `PolicyConfig.infer_hidden_opponent_sets` ships True; False is the legacy control.
- Evidence: 160-team pool A/B, new vs legacy, two seeds: 3234/5760 = 56.1%
  [0.516, 0.607] (pre-review code) and 3176/5760 = 55.1% [0.508, 0.594] (final code),
  cluster-robust. Replay backtest, 936 M-C sides: 399/661 observed engines predicted
  at preview (60.4%) vs 0 before; Trick Room 86%, Tailwind 76%.
- Known gaps: weather engines need a guessed speed abuser, so setter-only weather teams
  (Torkoal, Pelipper, snow) are missed even though the setter is guessed 96-100% of the
  time; the top-4 prior fill drops a 5th-ranked plan move (Sinistcha's Trick Room). Both
  are definition/threshold changes that need their own A/B.

## OTS reliability, final Phase 2b gates, and ladder runner

- `VgcPlayer._handle_battle_message` contains a narrow poke-env 0.15 compatibility shim
  for the Open Team Sheets accept/reject race: if rejection arrives before the team-
  preview request, the bot remembers it and resumes exactly once when the request is
  parsed. `tests/integration/test_local_battles.py::test_ots_accept_reject_race_completes`
  is the regression test.
- Offline evaluation makes both players' OTS choice explicit (`--open-team-sheets` by
  default, or `--no-open-team-sheets` for both to reject) and uses unique guest accounts
  so concurrent/stale local sessions do not collide.
- Team preview evaluates revealed Mega stones as their actual Mega forms and models
  lead-set weather plus Chlorophyll/Swift Swim/Sand Rush/Slush Rush. This fixed the
  meta1 preview's earlier failure to bring Charizard-Y; it now selects the intended sun
  mode rather than always excluding the team's main attacker.
- **M-B-era** clean gates on 2026-07-15, meta1 mirror and both players accepting OTS:
  `runs/eval/final_vgc_vs_random_gate.json` = 99/100, Wilson low 0.946 (>0.90);
  `runs/eval/final_vgc_vs_heuristic_gate.json` = 225/300, 75.0%, Wilson low 0.698
  (>0.65). Historical for the previous regulation; `runs/` is gitignored, so rerun on
  M-C before claiming these are current.
- `ladder/run_ladder.py` is the Phase 3 session runner. It saves HTML replays, per-battle
  decision traces, and append-only `runs/ladder.jsonl` outcomes; runs one public ladder
  game at a time; and recreates the client after a timeout/network failure. Credentials
  come from `VGC_SHOWDOWN_USERNAME` + `VGC_SHOWDOWN_PASSWORD` or the gitignored
  `.showdown-credentials.json`. Always run `--local-smoke` first.
- `vgc.node.find_node` selects Node 22 even when an older Node is first on PATH. Override
  discovery with `VGC_NODE` if necessary.
- **On the public ladder, OTS essentially never triggers** (opponents must explicitly
  `/acceptopenteamsheets`; ~0.2% of the 2939 **M-B** public replays contain a showteam).
  Opponent info in real games comes from in-battle reveals plus corpus-derived set
  priors (`data/usage/set_priors.json`, `vgc.sets.opponent_move_ids`). That priors file
  was rebuilt from the M-C corpus on 2026-10-01 (19,818 games rated >=1200). Offline gates run mutual-OTS-accept, so
  the priors fill is a no-op there (verified 74/100 vs 74/100 same-session) -- don't
  expect gate results to reflect priors quality.
- **Gate methodology: cross-session variance is +/-4-6 win-rate points** on the n=100-300
  heuristic gate (same code measured 74-82% across sessions on 2026-07-16). Win-rate
  DELTAS are only meaningful from a same-session A/B (two configs against the same
  freshly-started server, interleaved or back-to-back); a single cross-session run only
  supports pass/fail against the absolute Wilson-low threshold.

## Multi-team gates: cluster by team, and check your power first

`offline/evaluate_own_spread_pool.py` plays a change against MANY teams
(`data/selfplay/archetype_pool*/manifest.json`, built by `tools/build_archetype_pool.py`).
Four rules learned the hard way on 2026-08-11/12, all now enforced in code:

- **Never tune on one team and confirm on the same team.** A held-out SEED is not a
  held-out TEAM. `protect_threat_weight=0.6` read 61.0% on `teams/phase2_mirror` (n=500,
  fresh seed) and 50.7% on the 58-team pool -- a 10-point overfit. The screen that picked
  it also had a 7.7-point SE on differences between candidates that spanned 7.5 points,
  i.e. it was choosing between four indistinguishable options.
- **Pool win rates need a cluster-robust interval, not Wilson.** Games are clustered in
  teams and teams genuinely differ, which inflated the variance 1.76x on the real gate
  and made the reported `[0.476, 0.537]` really `[0.466, 0.547]`. Use
  `vgc.evaluation.clustered_interval` / `variance_components`; `wilson_interval` is only
  correct for a single fixed matchup.
- **Check the pool's power floor BEFORE running.** Between-team variance divides by the
  number of TEAMS, so a pool of K teams has an irreducible SE floor of `sqrt(tau^2 / K)`
  that more games per team cannot lower. The 58-team pool could never certify an edge
  below ~+2.8 points at any game count. The 160-team pool
  (`data/selfplay/archetype_pool_150/`, 25 variants/archetype, 0 validation failures)
  ran the same A/B at 1426/2880 = 49.5%, cluster-robust CI [0.470, 0.520], floor +1.8pts
  -- still a wash, now tight enough that a real +3pt edge would have cleared. Use this
  pool for anything that needs to resolve below ~+3 points. The gate prints both numbers.
- **Subgroup checks need a family-wise correction.** Six uncorrected per-archetype 95%
  checks trip on noise ~14% of runs. `gardevoir_maushold` was flagged at 40.7%, a policy
  change was built to chase it, and it measured 54.9% on the next seed. The guardrail is
  now a one-sided cluster-robust test per archetype, Holm-corrected.

**Before running a pool A/B, ask whether self-play can even produce the situation.** The pool
harness plays our bot against copies of itself on fixed teams. That measures well:
whole-game mechanics and judgement changes that come up in most games (the 2026-10-09
correctness pass: 53.8%/54.0%), and anything both seats meet often. It measures badly:
behaviour that only shows up against HUMAN play or in specific positions (stalling with
repeated Protect in lost positions, opponent setup like Psych Up/Minimize, rare mechanics).
A null there means "self-play cannot see it", not "it does not matter". For those, first
count how often the target situation occurs in the pool (e.g. repeat-Protect decisions per
game from traces) — if it is rare, skip the pool A/B and test on recorded ladder positions
(`offline/replay_judge_positions.py`, `offline/review_lost_decisions.py`) or a ladder
session instead. Pure correctness fixes verified another way (ground-truth tests, the
parsing audit) do not need a win-rate A/B at all. Examples of wasted runs: passive
look-ahead 50.0% and forecast locks 49.7% (2026-10-10), both behaviours rare in self-play.

**Run `--null-test` (A/A: both arms identical) whenever the harness changes.** It must
return 50%. This is what retired the phantom "accurate own spreads cost 10 points"
result: that 200/500 = 40.0% run predates commit `e8417bd`, before which `DirectBattle`
enriched both sides globally and `PolicyConfig.use_own_team_spreads` had no per-agent
effect in the direct env at all, so the two seats had identical self-knowledge. The
post-fix rerun of the same comparison gave 51.8%, and the A/A null test gives 537/1044 =
51.4%, CI [0.483, 0.546]. The A/A run also has team-effect SD 0.029 (consistent with
zero) against the A/B gate's 0.106 (above the 99th percentile of the null), which is how
we know the +/-10-point team-to-team spread under A/B is a real property of the policy
change rather than noise. The 160-team confirmation measured the same spread (tau 0.114)
around a 49.5% mean, so the heterogeneity is real and the overall edge is not. A 160-team
A/A (seed 20260903, n=2880) came back 1434/2880 = 49.8%, cluster-robust CI [0.481, 0.515],
team-effect SD 0.000 -- 50% inside, no seat bias.

## Counterfactual Q / search integration: closed, do not resume without a new hypothesis

Learned Q(o, a, b) was evaluated against the engineered search evaluator on a powered,
team-separated test set (768 roots, 192 teams, 424 matchups --
`data/selfplay/counterfactual_q_powered_validation_pool`, declared in
`data/meta/counterfactual_q_powered_validation_split.json`). **No variant showed a
reproducible advantage.** Nine configurations -- frozen backbone, and trainable backbone
at lr 1e-5 and 1e-4, three seeds each -- gave `search - model` differences scattered
around zero (+0.0085, -0.0046, +0.0068, -0.0098, -0.0055, +0.0042, +0.0072, +0.0049,
-0.0150); none significant, none surviving Holm. Unfreezing the shared encoder tested and
**rejected** the last live hypothesis (that features fitted for policy/value lacked what Q
needs): it widened the train-validation gap from 0.032 to 0.053-0.056 and did not
generalize better. Opponent-response weighting was closed separately -- noise-corrected
headroom +0.0011 +/- 0.0013 over the collected top-two responses, with 92.3% of roots
having exactly zero at any weight.

Consequences, in order of how much time they save:

- **Do not add learned Q, an opponent-response model, or learned-value blending to the
  playing agent** on current evidence. Engineered search stays the reasoning engine. This
  is a measured dead end, not an unexplored one -- reopening it needs a materially
  different hypothesis, not another seed or another learning rate.
- **This says nothing about the RL policy work**, which measured a large reproducible
  win and is unaffected. "Can the RL policy approach or beat engineered search?" is still
  the open benchmark; "can learned Q improve search?" is not.
- **The earlier "best run" was an artifact of an underpowered test set**, and this is the
  reusable lesson: 120 roots drawn from only 24 teams had a cluster-robust SE floor of
  0.035 against a ~0.015 effect, so it ranked seeds by noise. Cluster by team and check
  the power floor BEFORE running -- same rule as the multi-team gates above.
  `vgc.evaluation.clustered_mean` is the continuous-value counterpart of
  `clustered_interval`/`variance_components` for per-position quantities like regret;
  `offline/evaluate_q_vs_search_powered.py` is the worked example.

## Exact Showdown mechanics: the gate, and what it does not cover

Every predicted turn in a gated decision path is now executed by the official local
Showdown engine, not by Python re-implementations. `offline/check_mechanics_readiness.py`
prints the gate; it must say `verdict: PASS` or training and ladder play refuse to run
(`vgc.mechanics_gate`, fail-closed, catalogue-hash pinned). Full write-up:
`docs/champions_mechanics_catalog.md`.

- `vgc.rl.exact_search.search_joint_orders_exact` ranks orders by cloning the real battle
  and playing each candidate/response through Showdown. `vgc.rl.mechanics_oracle` does
  the cloning; `tools/sim_worker.mjs` gained `dump` and `patchPublic` for it.
- `vgc.rl.live_mirror.LiveExactMirror` rebuilds a *public* observation into a real local
  Showdown battle so live play searches exactly too. `vgc.rl.hidden_state` turns the
  privately rolled Champions sleep (`sample([2, 3, 3])`) and confusion (`random(2, 6)`)
  durations into weighted legal branches, combined by
  `vgc.rl.exact_search.combine_belief_rankings` -- never assumed.
- `vgc.rl.mechanics_encoding` feeds the model the whole `vgc.mechanics_state` snapshot as
  byte tokens: no hashing, no fixed vocabulary, no truncation, so a newly exposed field
  reaches the network automatically. Every training entry point hardcodes
  `use_mechanics_features=True`.
- **The approximate Python and private-information teachers are gone, not merely
  unused.** `vgc.rl.distill` now builds every teaching root through `LiveExactMirror`,
  using the same public-information boundary as real play, and will not mint a label
  without an exact Showdown branch. `vgc.rl.demonstrations` accepts only
  `public_mirror_exact_showdown_teacher_v2`; its v3 dataset format intentionally blocks
  older private-root files from new training.
  `tests/test_exact_mechanics_contract.py` asserts `resolve_exchange`/`search_joint_orders`
  are unreachable from the exact modules.
- **Hidden opponent spreads are a distribution, and it is not a confident one.**
  `vgc.sets.opponent_spread_hypotheses` returns the weighted Stat Point/nature beliefs
  behind `opponent_state`'s single point estimate (median confidence in the most popular
  spread across the 275-species **M-B usage** corpus is 52.4%; no species reaches
  certainty). That figure is M-B; spreads were rebuilt for M-C on 2026-10-01
  (M-C median top-build share 0.25).
  `PolicyConfig.exact_search_spread_hypotheses` makes `vgc.rl.live_mirror` build real
  Showdown roots for multiple beliefs -- verified reaching the engine as genuinely different stats
  (`tests/test_exact_search.py::test_hidden_spread_beliefs_reach_showdown_as_different_opponent_stats`
  shows three near-equally-likely Charizards at Speed 144/152/167). Part B now requires
  two spread, coherent set, and brought-four inputs at the source, then searches two
  decision-diverse representatives of their joint distribution. Audit metadata preserves
  the original branch counts and assigns the full probability mass to those
  representatives. Spreads rebuild the root (Stat Points are baked into the starting
  team); timers re-patch it, which is why `LiveExactMirror.hypotheses` is ordered
  spread-major.
- **Those beliefs are a posterior, not a fixed prior.** `vgc.opponent_belief.
  build_opponent_beliefs` reweights the corpus spreads by what the battle has shown --
  `BattleMemory.speed_observations` (who moved first, at what effective Speed, weather/
  Tailwind/Trick-Room aware) and `damage_observations` (observed % vs `damage_range`) --
  keeping a contradicted hypothesis at 5% rather than deleting it, because speed ties and
  crits make one observation noisy. `LiveExactMirror.hypotheses(battle, memory)` consumes
  it; omitting `memory` gives the pre-battle prior. One Speed observation typically moves
  Charizard from a three-way 34/34/33 split to 91/4/4. **Note the shipped ladder search
  (`vgc.search`) and `vgc.evaluator` still use `vgc.sets.opponent_state`'s point estimate
  -- `build_opponent_beliefs` reaches only the neural network's input features
  (`vgc.rl.encoding`) and now the mirror.**
- **The teacher's opponent-information leak was measured and then removed.** On
  2026-08-28, `offline/measure_opponent_information_leak.py` compared 34 real
  checkpoints across `data/selfplay/archetype_pool_150` with identical reduced search
  width on both roots. The search's top pick agreed only 28/34 = 82.4% of the time between the
  true root and the reconstruction (Wilson low 66.5%) -- roughly 1 in 6 disagreed, and the
  disagreements are substantive (Protect+switch vs attack, a Weather Ball/Hurricane
  speed-order flip), not tie-break noise. This is frequent enough that the leak is a real
  problem, not an academic one -- the old teacher advised moves the deployed agent could
  not justify from what it actually saw roughly one turn in six. As of 2026-08-30,
  `TeacherRecordingPlayer` and PPO's optional teacher anchor both use the public mirror;
  `docs/data_requirements.md` defines the saved contract and
  `offline/audit_training_data.py` enforces it.
  **The live_mirror path also costs ~9.6x the search time** at the same reduced width
  (0.10s peek vs 0.99s guess median); at full production search width a single probe
  showed 2.0s vs 28.0s. Rerouting training through `live_mirror` is now justified by the
  disagreement rate, but the ~10x per-decision cost still needs budgeting before a large
  collection.
  Results: `runs/eval/opponent_information_leak.json`. A handful of checkpoints with
  transient `patch_public_state` failures were skipped rather than counted in that old
  diagnostic. The fail-closed collector exposed three direct-offline mirror defects: a
  private simulator root containing a non-copyable thread lock, poke-env's `null` active
  slot after a faint, and a rebuilt bring-four omitting an already revealed Pokemon.
  `DirectBattle.patch_public_state`, `tools/sim_worker.mjs`, and `vgc.rl.live_mirror` now
  handle those cases. The real-Showdown forced-switch/exhausted-bench integration contract
  and a two-game/14-decision smoke collection both pass; high-volume reliability is still
  unclaimed.
- **The gate promises exact transitions, not good judgement.** The final rank still blends
  `vgc.evaluator`'s myopic heuristic score (`search_myopic_weight`, deliberately left at
  1.0 -- zeroing it changes frozen gate-tuned weights and needs a same-session A/B), the
  shortlist is a compute budget, and `_position_value` is a hand-weighted value function.
  All three are listed in `data/champions/mechanics_coverage.json` under
  `policy_approximations`; hidden opponent spreads/nature/bring are under
  `information_uncertainty`. Do not let "mechanics are exact" drift into "the search is
  optimal" -- they are different claims and the file keeps them apart.
- **The public-mirror exact search was a no-op from 33d3a0e (2026-08-28) to a30bec3
  (2026-09-01).** `handlePatchPublic` replaced Showdown's `BattleQueue` with `[]`; the
  next `go()` threw inside the stream, the worker drains swallowed it, and every `choose`
  on a `LiveExactMirror` root returned no lines and an unchanged state. `exchange_value`
  was therefore identical for every candidate and the ranking was the myopic evaluator
  plus a constant -- on 16/16 diagnostic and 4/4 production-width decisions. Nothing
  caught it because every test checked stats and structure, not that a branch MOVED.
  Treat any live_mirror result from that window (ladder hybrid sessions, the leak
  measurement's "guess" side, post-08-30 teacher labels) as myopic-evaluator output.
  `tests/test_live_mirror_branches.py` (in both gates, family
  `live_mirror_branch_execution`) now asserts branches emit protocol, diverge, and give
  non-constant exact values; `DirectBattle._apply` raises on a silent no-op step. Two
  further mirror defects fell out of the same run and are fixed in 7590c4f: a stale
  poke-env `preparing` flag after a charge-skipped Solar Beam was materialised as a real
  two-turn lock (snapshot now trusts the request, not the flag), and the non-perspective
  clone base was a blank turn-1 parser (no Trick Room/weather/HP), which both KeyError'd
  on `-fieldend` and fed opponent-response scoring a wrong board. Open: 2/140 recall-gate
  decisions still skip with `Can't switch: trapped` on a mirror root. Likely cause (not
  re-measured): Showdown's hidden-trap flow. A side told only `maybeTrapped` (e.g. vs
  Mega Gengar's Shadow Tag) may try a switch; Showdown answers `[Unavailable choice]`
  plus an updated `trapped` request. Since 2026-10-01 `DirectBattle` retries that in a
  live game (as poke-env does on the ladder), while `evaluate_exact_branches` still
  raises `InvalidChoice` rather than score an unresolved turn. `[Invalid choice]`, and a
  switch tried while already known trapped, stay fatal. Clones copy `_waiting` from the
  source in both modes. Test: `test_rl_env.py::test_hidden_trap_rejection_*`.

## Search opponent model: bench, self-sleep, no-prior species (2026-09-29)

Found from ladder game 2678505187 turn 5 (the bot put its own Incineroar to sleep while a
full-HP Rillaboom was about to KO its 1-HP Venusaur). `vgc.search` changes, each with a
`PolicyConfig` legacy control:

- `search_public_bench_filter` (ON): opponent switch-ins come from `_opp_switch_pool`,
  not raw `teampreview_opponent_team`. Preview copies never get `fainted=True`, and
  preview shows six of a bring-four, so the old list offered switches into fainted and
  unbrought Pokemon. poke-env keeps the base species name after Mega Evolution
  (`store_species=False`), so set-prior lookups survive a Mega.
- Self-sleep: the search credited a sleep move on OUR ally as a gain (+25 x accuracy,
  the same kind of sign error as Rung 3a). Fixed on main by 701a66c
  (`vgc.principles.harms_ally_target`, `ally_harmful_status_penalty`), which scores it
  as a cost. This branch's narrower `search_sleep_credit_foes_only` was dropped on merge.
- `set_prior_learnset_fallback` (**OFF**): best legal STAB attacks from the learnset for
  species with no usable prior. The old M-B `set_priors.json` left ~22% of M-C preview
  slots with no prior moves (Rillaboom, Salamence, Indeedee-F, Golisopod), and they read
  as harmless until they revealed moves. The M-C rebuild (2026-09-30) covers 99.9% of
  preview slots, so this fallback now matters only for rare species. A "best move of every type" version was
  measured and is dangerous: foes got perfect four-type coverage and the bot Protected
  ~4.7x as often (5.5% on mc_ladder_04). STAB-only was 50.6% overall but -29..+19 points
  per team. Six teams cannot settle it.

Same-session A/Bs (`runs/eval/opp_model_fixes_*`): search fixes on the 160-team pool
1424/2880 = 49.4%, cluster-robust [0.474, 0.515] (a wash; the pool has zero no-prior
species, so the fallback cannot be tested there). On the six `teams/mc_ladder_*` teams
(`data/selfplay/mc_ladder_pool/manifest.json`, gitignored), search-only was 50.9%, and
the A/A was 50.2%. These are correctness fixes, not strength claims. Testing the fallback
needs a pool with many teams that use no-prior species.

Status-utility scoring (2026-09-30): `vgc.evaluator`'s Taunt/Encore, Will-O-Wisp and
Wide Guard values read the foe's moves revealed-only, so they score ~0 early on the
ladder. `PolicyConfig.status_utility_uses_set_priors` routes them through
`opponent_move_ids` instead. **OFF**: 160-team pool A/B 2862/5760 = 49.7%, cluster-robust
[0.484, 0.509]. Only 57/160 pool teams carry those moves (no Taunt), so the pool is weak
for this; the post-hoc 57-team subgroup (51.6%) was within the noise of the 103
unaffected teams (48.6%). Result: `runs/eval/status_utility_priors_pool160.json`.

M-C set priors (2026-10-01): `PolicyConfig.set_priors_file` picks the data/usage/ file
every bot-side prior load reads (`vgc.sets.set_priors_for`). The default is the M-C
build `set_priors.json`; `set_priors_regmb.json` is the M-B legacy control. The M-C
build covers 99.9% of M-C preview slots vs 77.5% for M-B. Same-session A/Bs (new vs
old):

- 160-team archetype pool: 2794/5760 = 48.5%, cluster-robust [0.455, 0.515], tau
  0.177. That pool has no species missing from the M-B file, so it tests move
  frequencies only.
- 298 real M-C team sheets (`data/selfplay/mc_sheet_pool`, built by
  `tools/build_ladder_team_pool.py`): 2782/5364 = 51.9%, [0.490, 0.547], tau 0.229;
  A/A 48.9% [0.473, 0.504]. Post hoc by species missing from M-B notes: 0 -> 50.1%
  (40 teams), 1 -> 51.8% (142), 2+ -> 52.6% (116), all overlapping.

Neither pool shows a significant edge; per-team effects are large both ways. Kept on
M-C as a current-format data refresh, not a strength claim.

Real-team pool: `tools/build_ladder_team_pool.py` takes the latest `|showteam|` sheet
per player from the replay corpus (298 at >=1200 on 2026-09-30, all passing
`validate-team`). Sheets hide Stat Points, so spreads come from the M-B `spreads.json`
(nature-matched where possible); some sets carry an M-B spread that does not fit their
nature. Unlike the archetype pools, it includes Mega Gengar (13 teams) and Round
users, which exposed two `DirectBattle` crashes (hidden trap, above; Round chain,
`vgc.poke_env_compat`). poke-env 0.15 KeyErrors on `|move|X|Round|Y|[from] move: Round`
for an opponent that has not shown Round (33/14,445 M-C replays);
`normalize_for_poke_env` drops the tag in `DirectBattle` and `VgcPlayer`.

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

## Calculator-vs-engine sweep (2026-10-11): the fast maths now matches Showdown entry by entry

`offline/sweep_calculator_vs_engine.py` (library `vgc.calc_sweep`, `vgc.calc_sweep_cases`, engine
probe `tools/calc_probe.mjs`) builds controlled doubles turns for EVERY legal move, ability and
item, runs them in the built Showdown sim and compares `vgc.damage.damage_range` (all 16 rolls,
crits off), `vgc.accuracy.hit_probability`, and Speed/priority order (`field_effective_speed`,
`resolves_before`, `priority_rules.action_priority`) with the engine. Each (category, entry) is
EXACT / APPROXIMATE / UNSUPPORTED-SAFE / WRONG; abilities and items are judged on their own effect
by a control twin (same scenario without them), so baseline inexactness is not blamed on them.
Result: `data/champions/calculator_coverage.json` (per entry, usage-weighted tables), reasons for
everything not exact in `docs/calculator_coverage.md`.

- **Full run (~12 min on 10 workers, ~790k scenarios):**
  `.venv/bin/python offline/sweep_calculator_vs_engine.py --profile full --workers 10 --output data/champions/calculator_coverage.json --markdown docs/calculator_coverage.md`.
  `--profile quick` and `--families moves,abilities,items,mega,order,accuracy,stats` / `--only a,b`
  narrow it. Re-run it after any change to `damage.py`, `accuracy.py`, speed/priority maths, or a
  Showdown sync, and commit the new coverage file.
- **Standing check:** `tests/test_calculator_sweep.py` (integration) re-runs a fixed 1/25
  thinning (<3 min) and fails if an entry recorded EXACT stops matching, plus a full run of the
  entries the sweep found WRONG and that were fixed.
- **What was wrong (before -> after, see the report in the PR/worklog for the tables):**
  `damage.py` floored every modifier instead of using the engine's 4096ths `chainModify`/`modify`
  (+-1 on spread, screens, weather, items); Huge Power doubled special attacks; Tough Claws, Sheer
  Force, Iron Fist, Sharpness, Mega Launcher, Strong Jaw, Fairy/Dark Aura, Reckless, Punk Rock,
  Fluffy, Thick Fat (now on the attack stat), Heatproof, Fur Coat, Unaware, Protean/Libero,
  Mold Breaker, Sap Sipper/Soundproof/Bulletproof/Dry Skin/Earth Eater/Motor Drive/Eelevate
  immunities, Armor Tail/Queenly Majesty priority blocks, Lightning Rod/Storm Drain redirection,
  Friend Guard, resist berries, terrain seeds, cure berries, Air Balloon/Iron Ball, Black Belt and
  Spell Tag were missing; Electro Shot/Meteor Beam ignored their +1 Sp. Atk; Grassy Terrain's
  Earthquake halving, Terrain Pulse, Rising Voltage, Expanding Force, Solar Beam in weather,
  Knock Off, Acrobatics, Hex/Venoshock/Facade/Brine, Flail/Reversal/Hard Press/Stored Power,
  Freeze-Dry, Flying Press, always-crit moves, screen breakers, Shell Side Arm and fixed-damage
  moves (Seismic Toss, Super Fang, OHKO) were wrong or `move_supported=False`. Turn order ignored
  Prankster/Gale Wings/Triage/Grassy Glide/Stall priority and Quick Feet/Surge Surfer/Iron Ball
  speed. `hit_probability` mishandled OHKO moves, Mega Sol, Cloud Nine, Illuminate.
- **Knobs (default True, False = legacy):** `PolicyConfig.effective_move_priority`,
  `PolicyConfig.partner_abilities_in_damage` (the partners' abilities reach `damage_range` through
  `FieldState.attacker_ally_ability/defender_ally_ability`). The exact rounding, ability/item/move
  tables and exact Speed chain are corrections inside the calculators (no knob), guarded by the sweep.
- **Not fixed (documented in `docs/calculator_coverage.md`):** moves needing turn history (Payback,
  Avalanche, Stomping Tantrum), random branches (Fickle Beam), Rivalry (gender), Analytic, Mimicry,
  form-change abilities, crit-only abilities, Imposter, accuracy of charge-move first turns.
  A change in outcome: `test_predicted_rain_engine_opponent_shifts_our_own_bring_four` no longer
  sees a marginal Torkoal/Sylveon flip once damage is exact (weakened to the Sylveon assertion).
  No pool A/B was run: these are correctness fixes held by the sweep, not strength claims.

## Rung 2 (belief-aware shortlist): built, gated, not enabled

`vgc.belief_scoring` scores joint orders as a probability-weighted mixture over the
opponent's posterior Stat Point spreads (`joint_spread_hypotheses` +
`score_joint_orders_under_beliefs`), and `belief_ordered_candidates` re-sorts the myopic
list by that mixture before top-K selection in both `vgc.search` and
`vgc.rl.exact_search` (same objects, scores untouched, opponent-response enumeration
untouched). `PolicyConfig.shortlist_belief_hypotheses` controls it and **ships at 1**
(identity). Evidence, 2026-09-01:

- `offline/evaluate_belief_shortlist_recall.py` (derived gate: does the winner of a
  wide exact search on the public mirror survive into K=10?) -- 138 decisions / 46
  teams: point estimate 0.971, mixture 0.978, paired diff +0.007 [-0.007, +0.022],
  `verdict: PASS` (pre-registered non-inferiority, margin 0.02). Winner was myopic rank
  1 in only 82/138, so exact search does overturn the myopic pick ~40% of the time; the
  misses sit at myopic rank 18-48 under BOTH selectors.
- `offline/evaluate_own_spread_pool.py --candidate shortlist_belief_hypotheses=3`
  (160 teams, 2880 games, `vgc.search` path): 1427/2880 = 49.5%, cluster-robust
  [0.476, 0.515]; A/A null 50.8% OK. A wash, not a drop.
- Conclusion: the shortlist is not the bottleneck at K=10 (97% recall). The remaining
  recall loss is orders the myopic evaluator ranks very low, which is a search/value
  question (Rung 3), not a belief question. Do not raise the default without a new
  hypothesis; the knob exists so Rung 3 can revisit it once the judge changes.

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

## Neural shortlist distillation (Phase 4): M-B-era guided gate, current models unapproved

The student policy that ranks legal joint orders for `vgc.rl.search_guidance` is trained
by `selfplay/train_imitation.py` (BC from the search teacher) and evaluated by
`offline/evaluate_shortlist_recall.py`. August 2026 standing below is **M-B-era** and
does not approve a current checkpoint. See `docs/archive/learned_model_contract.md` and
`data/models/registry.json`. **No registered checkpoint loads on M-C**: the A3/B1
models have a 150-row item table vs the M-C export's 168, so they are marked
`incompatible_vocabulary` (2026-09-29), and the BC files (`bc_policy_*.pt`) differ in
species/item/ability. `vgc.model_vocabulary` is the check: RL checkpoints now save the
ordered species/item/ability/move token lists (`data_vocabulary`), and
`load_snapshot`, PPO/fixed-mirror resume, `--init-from` and release validation refuse
a file whose lists differ from `data/champions/*.json` or that records none (row counts
alone miss reordering). `load_bc_policy` disables a stale BC file; warm-start skips
stale embedding tables and says so. `tests/test_model_registry.py` requires a
`compatible` entry's `loader.vocabulary_sha256` to match today's vocabulary. Any
learned policy on M-C needs retraining first.

- **The shortlist is NOT the network's raw top-K** -- up to half its budget is
  heuristic safety slots (`vgc.rl.guided_selection`, shared by live play and offline
  replay). Screens must report BOTH flavors; a guided verdict on a metadata-covered
  subset prints INDETERMINATE, never PASS.
- **Schema v2.x**: every collected `DistillationSample` also carries per-candidate
  myopic ranks, safety-tag columns, the teacher's full search-score vector, and a
  searched-mask. Old datasets load unchanged but cannot replay guided selection.
- **M-B-era standing (2026-08-25):** retrained on 76,801 v2.x decisions. On the clean
  150-team expanded holdout (18,209 decisions): pure R@10 97.7% (LCB 0.974),
  **guided@10 LCB 0.984 = PASS**, live shadow **guided@10 99.1% / LCB 0.985**. Powered
  re-gate after `guided_upset_margin=10`: hybrid +0.4pts vs full search. Historical
  public smoke 6-4. Path:
  `ladder/run_ladder.py --policy-checkpoint <ckpt> --policy-mode hybrid`. Public ladder
  still requires a named compatible checkpoint and current release approval; a file
  existing is not approval.
- Expanded holdout hygiene: exclude byte-identical training-pool teams by packed
  content, not filename.
- **First M-C student (2026-10-02), not approved.** Teacher collection at 20308ce on
  `mc_sheet_pool_v2` (train 226 / holdout 88 teams, team-disjoint): 5 train shards (34,002
  decisions; shard 1 lost to a full disk) + holdout shard (4,529 decisions, 600 games),
  skip rate 0.3-0.6%. `runs/mcv2/train_v1/best.pt` (warm start `runs/mcv2/bc_regmc`, M-B
  recipe, best epoch 4/7). Holdout recall: pure R@10 91.8% (LCB 0.907), **guided@10 LCB
  0.920 = FAIL** (bar 0.98). The heuristic's own top-10 contains the teacher's pick 90.9%
  of the time, so the student roughly equals the shortlist it imitates: the K=10 teacher
  caps it (see the 2026-10-01 architecture review). Next: A/B search width (K=10/20/40)
  before re-collecting with a wider teacher. `runs/` is gitignored.

## Pure-RL 100k scaling closeout: do not promote or scale this recipe further

The frozen scaling study completed on 2026-08-26 (M-B). Three seeds each trained for
100,096 games from the same imitation checkpoint. Verdict:
`MIXED_OR_INSUFFICIENT_EVIDENCE`. All three exact-100k promotion gates failed vs full
search on unseen teams (42.6%, 39.5%, 36.4%). Do not promote those checkpoints or
launch a larger run with the same recipe. Search remains the decision authority.
Evidence: `runs/full_pipeline/rl_scale/scaling_verdict.json`.

## Commands

All Python invocations use `.venv/bin/python` -- there is no `python` on PATH in fresh
shells on this machine, and `node` may also need an absolute path
(`~/.nvm/versions/node/v22.22.0/bin/node`) if it isn't on PATH.

```bash
# Mechanics gate -- must PASS before any training or ladder command runs
.venv/bin/python offline/check_mechanics_readiness.py

# Battle-state gate -- must also PASS before any training or ladder command runs
.venv/bin/python offline/check_battle_state_readiness.py

# Action-generation gate (Problem C) -- must also PASS before any training or
# ladder command runs. Full write-up: `docs/action_generation_contract.md`.
.venv/bin/python offline/check_action_readiness.py

# Showdown parity -- both gates and the public ladder run this; it fetches origin/master
# and BLOCKS if the local checkout is dirty, differs from the catalog's pinned commit, or
# is missing upstream commits on watched paths (mod, sim, lib, dex tables, rulesets, tags,
# aliases, formats) that `vgc.showdown_relevance` cannot prove irrelevant to Reg M-D. Only
# other-format edits to config/formats.ts and unrelated data/aliases.ts nicknames are
# cleared (parsed with Showdown's own TypeScript via tools/parse_showdown_entries.mjs),
# and a formats edit only if the pinned BUILT Showdown can still load and serve the
# commit's whole format list (its own loader + server format-list code, with the commit's
# aliases; needs `dist/`) -- a broken neighbour format breaks ours too. Cleared commits
# print as "irrelevant_upstream_commits". Every other change blocks, and the report
# names which Reg M-D moves/abilities/etc. each blocking commit touched. When a sync is not
# needed, `tools/sync_showdown.py` reports "already in parity" and does not pull. To update,
# run tools/sync_showdown.py (below): it fast-forwards + `node build --force`es Showdown,
# re-exports data/champions and the mechanics catalog, re-pins `catalog_sha256`, commits, and runs the three gates. It
# STOPS for review if the catalog changed beyond its recorded commit/path (rerun with
# --accept-catalog-changes once reviewed). The public ladder runner calls it automatically
# (`--no-sync-showdown` to opt out). Training only checks the saved gate certificates, so
# sync before a training run too. Last done 2026-12-05 -> 7aa073fb2 (M-D).
.venv/bin/python offline/check_showdown_parity.py
.venv/bin/python tools/sync_showdown.py

# Start the local server (from the showdown repo, port 8000, no auth)
cd /Users/edmundyu/code/projects/pokemon-showdown && node pokemon-showdown start --no-security

# Validate a team against the target format (from the showdown repo)
cat teams/md_ladder_01.packed.txt | ./pokemon-showdown validate-team gen9championsvgc2026regmd

# Download rated public replays for the live format (incremental)
.venv/bin/python tools/download_replays.py --min-rating 1200

# Active Rust RL + lookahead search stack (smoke, public ladder, parity/fuzz, v4d training)
.venv/bin/python ladder/run_ladder.py --local-smoke --n 2 --policy-mode rust-search \
    --rust-checkpoint runs/rust_v4c_m256_l6_5m/policy_5000000.pt --team teams/md_ladder_01.packed.txt
.venv/bin/python ladder/run_ladder.py --n 10 --policy-mode rust-search \
    --rust-checkpoint runs/rust_v4c_m256_l6_5m/policy_5000000.pt --team teams/md_ladder_01.packed.txt
.venv/bin/python offline/audit_rust_mirror_fidelity.py --battles 100 --random-teams 60 --fail-on-unexplained
.venv/bin/python offline/fuzz_rust_stack.py --battles 40 --workers 4

# Regenerate data/champions/*.json from the showdown repo's champions mod
.venv/bin/python tools/export_champions_data.py

# Regenerate data/usage/spreads.json from a downloaded Smogon chaos-stats file (see
# "Heuristic evaluator / team preview (Phase 2b)" above)
.venv/bin/python tools/build_usage_spreads.py

# Run matches between two registered baselines against the local server
.venv/bin/python offline/run_matches.py --p1 random --p2 maxpower --n 50 \
    --team teams/dev.packed.txt

# Acceptance gate (Wilson-CI lower bound over a threshold)
.venv/bin/python offline/run_gates.py --candidate vgc --incumbent random --n 100 \
    --threshold 0.55 --team teams/dev.packed.txt

# Varied-team gate (see "Multi-team gates" above). Build the pool once, then A/A the
# harness, then run the A/B. --null-test MUST come back at 50% or the A/B means nothing.
.venv/bin/python tools/build_archetype_pool.py --variants-per-archetype 25 \
    --seed 20260901 --out data/selfplay/archetype_pool_150
.venv/bin/python offline/evaluate_own_spread_pool.py --null-test \
    --manifest data/selfplay/archetype_pool_150/manifest.json \
    --output runs/eval/pool_null_test.json
.venv/bin/python offline/evaluate_own_spread_pool.py \
    --manifest data/selfplay/archetype_pool_150/manifest.json --workers 10 \
    --output runs/eval/own_spread_pool160_gate.json

# First controlled RL experiment (fixed team, fixed leads, fogged, terminal ±1,
# gamma=1.0). Heuristic weights stay frozen; this is the learning-curve run.
.venv/bin/python selfplay/train_fixed_mirror.py --opponent random \
    --iterations 20 --games-per-iteration 256 --eval-games 500 \
    --eval-every-iterations 4 --out-dir runs/ppo/fixed_mirror_vs_random
.venv/bin/python selfplay/train_fixed_mirror.py --opponent maxpower \
    --init-from runs/ppo/fixed_mirror_vs_random/latest.pt \
    --iterations 20 --games-per-iteration 256 --eval-games 500 \
    --eval-every-iterations 4 --out-dir runs/ppo/fixed_mirror_vs_maxpower

# The two Phase 2b acceptance gates (meta1 team mirror on both sides -- see "gate
# results" in the Phase 2b experiment log, runs/experiments.jsonl, for the latest run):
.venv/bin/python offline/run_gates.py --candidate vgc --incumbent random --n 100 \
    --threshold 0.90 --team teams/meta1.packed.txt \
    --output runs/eval/vgc_vs_random_gate.json
.venv/bin/python offline/run_gates.py --candidate vgc --incumbent heuristic --n 100 \
    --threshold 0.65 --team teams/meta1.packed.txt \
    --output runs/eval/vgc_vs_heuristic_gate.json

# See a turn's evaluator reasoning (top-K scored candidates) or a team-preview pick's
# breakdown -- set before any script that drives a real/local battle:
VGC_TRACE=1 .venv/bin/python offline/run_matches.py --p1 vgc --p2 heuristic --n 1 \
    --team teams/meta1.packed.txt

# Exercise replay/trace/outcome logging against the local server before public ladder:
.venv/bin/python ladder/run_ladder.py --local-smoke --n 2

# Public ladder (credentials are read from env or .showdown-credentials.json):
.venv/bin/python ladder/run_ladder.py --n 1

# Rung 3a diagnostic: how often does signing the exact search's effect term change its
# top pick? Reports an overall rate AND a rate restricted to decisions that actually had
# a signed effect on the board -- the second is the honest denominator.
.venv/bin/python offline/measure_effect_polarity_impact.py --pairs 60

# Log an experiment note
.venv/bin/python offline/log_experiment.py --name "..." --summary "..."

# Tests (unit only by default; integration starts a real local server for
# tests/integration/, and separately drives the sim directly -- no server needed -- for
# tests/test_*_ground_truth.py)
.venv/bin/python -m pytest
.venv/bin/python -m pytest -m integration

# Run tools/sim_probe.mjs directly (mainly useful for debugging a ground-truth case) --
# scenario JSON shape is documented in the script's header comment.
node tools/sim_probe.mjs /Users/edmundyu/code/projects/pokemon-showdown scenario.json
```

## CI (GitHub Actions, 2026-10-01)

- `.github/workflows/ci.yml`, on every PR and push to main: **unit** (ruff + default
  pytest) and **engine** (clones public Showdown at the catalog's pinned commit, builds
  it, rebuilds `archetype_pool_150` with the seeded command below -- byte-identical to
  local -- runs the three readiness gates `--static-only`, then `pytest -m integration`).
  The engine job fails if any integration test skips: a skip there means a test could
  not find the engine or pool, i.e. silently lost coverage.
- It does NOT check whether the pin is current, so upstream commits cannot turn
  unrelated PRs red. `.github/workflows/showdown-watch.yml` does that weekly and keeps
  one "Showdown drift" issue open/updated/closed.
- `VGC_SHOWDOWN_REPO` overrides `vgc.config.SHOWDOWN_REPO` (the only place the path
  lives; `vgc.rl.env.DEFAULT_SHOWDOWN_REPO` reads it). CI installs torch from the CPU
  index, constrained to `uv.lock` (`.github/scripts/install_python_deps.sh`, Linux only).
- Not in CI on purpose: win-rate gates, training, ladder play (credentials stay local),
  formatting checks.

## Testing and iteration preference (2026-09-07)

Prioritize getting the battle bot running and iterating on data and training. Do not
write unit tests for everything. Add tests only for critical behavior where a failure
would invalidate a run, silently corrupt its evidence, or stop the bot from playing.
Examples include public/private information boundaries, training/evaluation separation,
legal battle choices, correct model loading, and essential training/battle execution.

Prefer existing checks and small end-to-end trial runs over expanding the test suite.
For low-impact helpers, formatting, routine plumbing, and reversible changes, use a
quick manual check and debug problems when they occur. Do not add tests that merely
repeat implementation details or delay a useful experiment to chase exhaustive coverage.
Run the checks affected by a change; broaden testing when a failure or material risk
justifies it. Preserve critical readiness checks and honest strength measurements.
This preference does not require deleting existing tests or relaxing release criteria.

## Conventions

- `uv` for the environment (`uv sync --extra dev`); `.venv/bin/python`, never a bare
  `python`.
- `src/vgc/` is a proper src-layout package, importable as `vgc` once
  `uv sync` has run (editable install) -- do not import it as `src.vgc`.
- `runs/` is gitignored (match results, gate reports, experiment log). `data/champions/`
  IS committed -- it's the format's ground truth and regenerating it is one command.
- `ruff` line-length 100.
- `PolicyConfig` (`vgc/models.py`) is the single frozen-dataclass gate for behavior
  changes -- new strategic knobs go there, individually commented, not as bare
  literals in the decision code. Mirrors `~/code/projects/pokemon-tcg-ai`'s pattern.
  Heuristic weights themselves are frozen as of 2026-08-12 (the Protect retune did
  not generalize). Treat the shipped heuristic as a benchmark, not something to
  keep optimizing.
- `VgcPlayer.decide()` / `decide_teampreview()` (`vgc/agent.py`) are the only methods
  subclasses should override; `choose_move`/`teampreview` themselves exist only to wrap
  those hooks in an exception-safe fallback (random move / `/team 1234`) so a bug in
  strategy code can never crash or forfeit a battle.
- `torch` is a `train` extra (`uv sync --extra train`). Training code may import it
  after that extra is installed. Do not add a hard runtime dependency on torch in the
  default (non-train) install.
- `vgc/stats.py` (Stat Point -> final stat), `vgc/damage.py` (the damage calculator),
  and `vgc/sets.py` (opponent `PokemonState` assembly) are Phase 2a's API surface for
  Phase 2b's evaluator to build on -- see "Damage/mechanics engine (Phase 2a)" above.
  New damage-relevant item/ability support belongs in `vgc/damage.py`'s
  `ITEM_*`/`ABILITY_WHITELIST` tables, not scattered literals. Treat `vgc/stats.py` and
  `vgc/damage.py` as effectively frozen -- their ground-truth tests
  (`tests/test_*_ground_truth.py`) are the bar for touching them; a Phase 2b-era change
  there should be a genuine bugfix backed by a new/updated test, not a scoring tweak
  (scoring tweaks belong in `vgc/evaluator.py`/`vgc/team_preview.py`'s `PolicyConfig`
  weights instead).
- `vgc/evaluator.py` (in-battle move/switch scoring) and `vgc/team_preview.py` (4-of-6 +
  lead pick) are Phase 2b's API surface -- see "Heuristic evaluator / team preview
  (Phase 2b)" above. New strategic behavior belongs there (and its weight in
  `PolicyConfig`), not as a new special case bolted onto `vgc/agent.py`.

## TypeSafe/Jev usage

Use TypeSafe/Jev for fuzzy or semantic judgment that would otherwise need brittle
heuristics, regex/string matching for meaning, classification, scoring/ranking subjective
properties, probabilistic yes/no decisions, or an LLM call for a small judgment.

Do NOT use Jev for deterministic calculations, schema validation, exact comparisons,
normal business logic, or open-ended generation / complex reasoning.

When Jev is appropriate:

1. Load the TypeSafe skill.
2. Decompose the problem into atomic judgments.
3. Batch independent judgments where possible.
4. Keep questions and thresholds centralized.
5. Validate important judgments with test cases.

**Status: parked (2026-09-29).** No Jev code is in the bot. The first planned use,
tagging why ladder games were lost, needs a VGC-competent person to hand-label an answer
key first (`tools/build_loss_review.py` builds the sheet); labels written by another AI
only measure AI-to-AI agreement. Until such a reviewer exists, study losses with code
that needs no judgement: `tools/loss_patterns.py` (checkable facts, losses vs wins) and
the engine re-check of lost decisions (`offline/review_lost_decisions.py`). Reopen Jev only with a real answer key or a new,
concrete fuzzy-judgement need.

Re-reviewed 2026-09-30 (Opus and Codex/Sol independently): team-preview archetype
tagging, loss labelling and replay labelling all stay parked. A tag that can be checked
is cheaper and exact as plain code; one that cannot has no answer key. That review found
the real preview gap was code, not judgement -- see "Hidden opponent sets at preview".

Project rules for this bot (reviewed 2026-09-29; see the closed PR #8 for why):

- **Never call Jev inside the per-turn move-choice loop** (`score_joint_orders`,
  `search_joint_orders`, exact search, rollouts, or any reusable scoring function).
  Those run many times per decision -- once per side, per hidden-state hypothesis, and
  again during teacher collection -- so a hook there multiplies network calls and adds
  blocking latency before search. Call Jev explicitly, once per thing being judged
  (e.g. once per game at team preview, or offline over replays and traces).
- **Public information only.** Build Jev state through the same fog-safe boundary as
  live play; never from a private simulator root or the opponent's side of a direct
  battle. Normalize sentinels (`vgc.sets.normalize_item` for `unknown_item`) and keep
  observed facts separate from estimates in the state you send.
- **Jev is not a Pokemon strategist.** Exact outcomes come from Showdown, and move
  judgement from search. Good fits are fuzzy, text-shaped, time-insensitive labels:
  opponent team archetype at preview (baseline: `vgc.principles.detect_team_signals`),
  loss-reason tagging next to `vgc.postmortem.classify_loss`, replay-corpus labelling.
  Never use Jev to invent replay action labels or training targets.
- **Measure before it touches play.** Pin the evaluated model version (not
  `jev-latest`), check accuracy on a hand-labelled set, put any behavior knob and
  threshold on `PolicyConfig`, and require a same-session A/B before it changes moves.
- **"Faster" needs a named saving.** A Jev call is a network round trip, slower than
  the local myopic evaluator or neural shortlist. Only claim a speedup if it removes
  measured work (e.g. fewer searched candidates) worth more than the call costs,
  including slow responses.

## Pattern source

`~/code/projects/pokemon-tcg-ai` is the sibling project this one's conventions are
copied from (`PolicyConfig`, exception-safe `decide()`, Wilson-CI
`offline/run_matches.py` + `offline/run_gates.py`, JSONL `offline/log_experiment.py`,
`ContextVar`-based `decision_trace.py`). When in doubt about a pattern not covered here,
check how that repo does it first.

## Mirror fidelity audit (2026-10-10): does the live judge's Showdown rebuild match the game?

`offline/audit_mirror_fidelity.py` plays seeded local battles (synthetic mechanics-heavy teams +
team pools, random/maxpower/heuristic/vgc_myopic players), and at many decision points from BOTH
seats builds the mirror root exactly like the live judge (`judge_config` + `with_exact_timers`,
posterior beliefs, every timer branch; the private simulator root is stripped from the view).

- **Field comparison** (normal mirror, public info only): public fields must match Showdown's
  `dump` (forme, HP, status, boosts, volatiles + counters, field/side conditions, Choice lock,
  Mega state, our PP, our regenerated request). Hidden facts (foe Stat Points/nature/item/
  ability/moves/bring) are reported as GUESS ACCURACY, not defects.
- **Oracle equivalence**: the same rebuild code path with the TRUE hidden info injected (sets,
  spreads, bring, timers, foe absolute HP); from that root and from a true-battle clone the same
  joint choices + PRNG seed must give identical protocol and requests.
- Groups are classified (`CLASSIFICATION`): hidden / noise / documented gap / UNEXPLAINED. A pair is
  `pass` (identical), `gap-explained` (root state had a documented gap) or `fail`.
- Run: `.venv/bin/python offline/audit_mirror_fidelity.py --battles 200 --workers 8 --seed 20261010
  --point-rate 0.5` (~60 s); `--config FIELD=VALUE,...` overrides PolicyConfig (all `exact_mirror_*`
  fix knobs False = the legacy rebuild); `--only N --trace REGEX` follows one battle.
  `tests/test_mirror_fidelity.py` (integration, ~20 s) is the standing check.
- **Result, 3 seeds x 200 battles**: ~3,800 oracle pairs each, 77% identical, 22% explained by a
  documented gap, 0.7-1.4% unexplained (mostly 1-HP damage-roll shifts); legacy rebuild on seed
  20261010: 0 identical, 364 fail, 12 crashes, 12,617 unexplained episodes (now 4). True sleep
  timer inside the searched branches 100%; confusion 80%.
- **Defects found and fixed** (knobs in `PolicyConfig`, default True): `exact_mirror_own_order`
  (**the fainted-switch judge error**: the search turns `switch <name>` into a POSITION in our real
  request, the mirror listed its bench in preview order, so a position named another, sometimes
  fainted, Pokemon; also the bring now comes from the request so a trapped active no longer
  loses a bench mon), `exact_mirror_foe_forme` (foes built as BASE species: Persian-Alola, Rotom-
  Wash, Indeedee-F...), `exact_mirror_champions_pp` (PP is `(pp/5+1)*4`, not vanilla), `_gender`,
  `_stall_duration`, `_fainted_state`, `_volatile_timers` (mustrecharge/two-turn moves never
  expired; Dig/Fly user was hittable; foe trap recomputed; Outrage lock), `_public_bookkeeping`
  (activeTurns, totalFainted, faintedLastTurn, move actions from protocol history, last move),
  `_keep_revealed_moves`. Ungated crash/correctness fixes: Meganium was read as a Mega
  (`"mega" in "meganium"`), Mega forme from `detailschange` (Mega Sol), Perish Song duration,
  `apparentType` after Mega, Wrap-family `sourceEffect`, null/duplicate active slots, Floette-Mega.
- **Known gaps** (classified, reasons in the script): Substitute HP, Transform/Imposter/Illusion
  (battles with an intact Illusion are skipped), Ally Switch slot loss, Metronome item counter,
  Rage Fist/Stomping Tantrum/Belch/Recycle history, +-1 turn on Taunt/Encore/Disable/Yawn,
  pending Future Sight, target slot of a charging move, PP drift of one, hidden Outrage length.
