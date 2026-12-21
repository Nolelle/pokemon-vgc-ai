# Exact Showdown mechanics and the readiness gate

> Moved word for word from `CLAUDE.md` on 2026-12-21, so "above"/"below" and "see CLAUDE.md" may point
> to another file in [this folder](README.md). Dated numbers were true when written. Where this
> disagrees with `CLAUDE.md`, `CLAUDE.md` wins.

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
