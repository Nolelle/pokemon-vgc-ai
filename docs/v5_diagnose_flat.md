# Exploratory full-game test of calibrated opponent priors

The public replay diagnostic established that the original V5 C policy assigns excessively concentrated opponent-reply probabilities even when the eventual reply is among the selected actions. The exponent fitted on earlier rated games for the original eight-column search is 0.10. This experiment tests whether that single probability change improves complete simulated games on the rebuilt roster panel. It does not alter the live bot or checkpoint.

## Design

Reuse all 96 pairs from `runs/v5_coverage_pool/diverse8/plan.json`, including the fixed ladder team, rebuilt opposing rosters, simulator and decision seeds, team preview, seat assignments, and three opponent policies (original search, highest-probability V5, or sampled V5). Both arms play the identical schedule. Re-run the incumbent under the same clock and CPU conditions to gather paired control outcomes.

Both use the frozen 1.5-million-game, six-layer V5 C checkpoint, ten worlds, eight own actions with the original 1% filter, eight opponent actions, four future draws, 2,000 solver iterations and a two-turn search. The opponent matrices, candidate selection and 50:50 weight between the game-theoretic worst-response component and prior-weighted expectation stay fixed. The treatment raises every positive opponent column prior to the 0.10 power before the solver normalizes it. The incumbent passes the original probabilities unchanged. No ranking or diversity changes are applied. The opposing original-search policy continues using the original prior in both arms.

The existing whole-game harness measures actual decision wall time under the production deadline guard with conservative virtual clock accounting. Both arms follow the same original-search fallback behavior. This is a local Rust simulator test with the original cheap replacement policy, a limitation shared with the reference full-game panel.

Each search records its original and transformed normalized per-world column probabilities, unchanged selected reply identities, raw world weight, matrix shape and payoff hash, and effective solver settings. The independent replay verifies the submitted choice, legal request, observation/history hashes, fixed decision seeds, treatment flag, exponent formula, clock debits, reply coverage, terminal log and game winner. A separate check compares the complete matrix, original prior and world fingerprints whenever the two arms reach the same public root with matching seeds and complete budgets.

Before the run, the saved-root check compared the untouched search with the incumbent diagnostic wrapper. The complete result matched exactly. The two treatments on that root had identical own and opponent action lists, raw priors, world weights and payoff fingerprints in all ten worlds. Both mapped to legal choices and preserved the root observation. The exponent was the only solver input difference.

Report the matched ladder-team win-point change and approximate 95% interval grouped by opposing base roster, together with opponent-style and training-overlap subsets, search coverage, measured deadlines, effective widths and fallback counts. This is exploratory strength evidence on a specific rebuilt pool. The observed public opponent distribution differs from these three V5-based policies, which covered roughly 92% of simulated replies in previous comparisons versus roughly 75% on the rated ladder. Improvement in public prediction scores therefore may transfer differently against these local opponents.

## Reproduction

```sh
.venv/bin/python -m offline.v5_diagnose_flat --shard 0
.venv/bin/python -m offline.v5_diagnose_flat --shard 1
.venv/bin/python -m offline.v5_diagnose_flat --verify
.venv/bin/python -m offline.v5_diagnose_flat_verify
```

Outputs live in `runs/v5_diagnose_flat/`. The plan pins the earlier calibration fit, reference schedule, checkpoint, data and source hashes. Each matched pair is saved after both games complete. Repeating a shard resumes its existing records.

## Verified results

The calibrated search won 76/96 versus 73/96 for the original. Eight outcomes improved, five worsened and 83 stayed the same. The estimated change was +3.13 percentage points (approximate 95% roster-clustered interval −4.35 to +10.60). On the 62 pairs without training roster overlap the result was 49/62 versus 47/62. There were no deadline fallbacks.

All 96 original trajectories matched the frozen reference. The independent audit checked 1,746 solver calls, including the search-based opponent. Of 474 paired decision points with matching public state and payoff matrices, 428 had different output distributions but only 39 had different selected moves using the recorded draws. On the 96 openings, ten choices changed. The better probability model therefore has a limited opportunity to change results. Once the games diverge, later positions are not directly paired.

The result is exploratory and uncertain. Fitting used earlier ladder games that also informed the reconstructed roster pool. This is separate from the held-out human prediction check. No new rated games tested the calibrated search.
