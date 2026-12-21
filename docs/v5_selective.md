# Selective deeper lookahead

## Screening plan

Test whether extra simulation on only the most promising moves improves the existing V5 C 1.5-million-game search. The reference searches two turns, uses up to ten public-information hypotheses, four future simulator draws per action pair, eight own and eight opponent actions and 2,000 solver iterations. Keep the checkpoint, action ranking, scenario reconstruction, solver and opponent priors unchanged.

Use 96 replayed pre-outcome positions from `runs/v5_scale/screen` (the earlier scale screen), two positions per each of its 48 development rosters. Select odd/even turn pairs by roster index to represent each turn 2–5 equally. Read only the previously frozen root files from that screen. No confirmation or repeat artifacts enter this experiment. The existing screen move choices are used solely to check that the reference has replayed exactly. Generate 24 fresh terminal continuations per distinct selected candidate for each position, playing both seats with the frozen V5 policy and using paired seeds and action draws across choices. The simulator's hidden state supplies outcomes only, with the real player's search using its public view to build hypotheses.

After completing the original two-turn matrix search, keep the top solver action, all actions that its live mixture rule could select, and fill to three with the strongest rows under the solver's mixed opponent strategy and original policy priors. If fewer than three are legal, keep all of them. The remaining opponent actions and world weights are unchanged. Reuse the actual leaf simulator states from the original search, including its automatic Perish Song extension. Continue only the shortlisted own moves, all their existing opponent replies, and all four original future draws. This shares the exact simulated history and random stream before extending the horizon. After an extra turn, evaluate the position with the original value network. If the simulator has ended, use the exact terminal result. Calculate the value change to the original leaf, retaining the production matrix's own-choice regularization and tiebreak terms.

Four exploratory alternatives are evaluated:

- **Shortlist**. Restrict to the same three rows and solve without changing the reference leaf values. This isolates any effect of action restriction itself.
- **Depth 3**. Extend the original leaves by one greedy policy turn and re-solve.
- **Blend 3**. Average the original and extended values to limit horizon sensitivity, then re-solve.
- **Depth 4**. Extend the original leaves by two greedy policy turns and re-solve.

These are nominal horizons, since the existing Perish Song extension is retained and some battles finish early. The original rollout and deeper continuation use the engine's ordinary deterministic batched policy decoder. Terminal outcome evaluation uses separately sampled frozen policy actions. Verify that the old leaf average plus a per-own-row constant equals the original matrix, ensuring the branch ordering and value calculation were preserved. Require the original reference action and probabilities, actual hypothesis count and legal action mapping to reproduce exactly. Replayed observations must retain their original hashes and remain unchanged throughout search.

Record elapsed reference work and incremental work for each candidate, including the shortlist and its solver. A retrospective deadline simulation retains the reference result if the extension would finish after ten seconds. Two single-thread CPU workers are used. This measures the offline search core under shared load; real deadline handling and network overhead remain outside the scope. Consider a fresh confirmation only if at least one deeper arm has a meaningful positive gain (at least 0.5 percentage points) against reference and the improvement survives the ten-second budget. Cluster uncertainty by opposing roster and treat comparisons as screening evidence. The aim is to test the idea, with no live changes or training.

## Screen result

Keep the existing two-turn search. Restricting to promising moves reproduced all 96 reference choices, but extending the same leaf scenarios did not improve the paired outcome by the required half percentage point. Straight deeper lookahead reduced the average score in this screen, and averaging depths produced a small uncertain gain.

| Choice | Terminal score | Change from reference (95% interval, percentage points) | Decisions changed | Mean search core | 95th percentile |
|---|---:|---:|---:|---:|---:|
| 10 × 4, two turns | 76.56% | Reference | 0 | 3.16 s | 5.58 s |
| Shortlist, existing values | 76.56% | 0.000 | 0 | 3.59 s | 6.10 s |
| Depth 3 | 74.96% | −1.606 [−3.490, +0.279] | 21 | 4.78 s | 7.65 s |
| Blend 3 | 76.74% | +0.174 [−0.188, +0.535] | 8 | 4.77 s | 7.64 s |
| Depth 4 | 75.91% | −0.651 [−2.463, +1.161] | 13 | 5.70 s | 9.30 s |

All 96 observations were distinct, with 24 positions per turn. Each position had 24 fresh paired simulator and action draws, yielding 2,880 distinct terminal branches. The deeper stage extended an average 61.2% of the original leaf states because the original search often offered fewer than eight viable own actions. No reference, depth-three or blended searches exceeded ten seconds in measured core time. Two depth-four searches exceeded ten seconds, and both already retained the original reference choice. Therefore the ten-second retrospective results equal those in the table. Timings reflect shared two-worker CPU load and include verification work to reproduce the original leaf values. The off-line benchmark excludes final live mapping, audit and network overhead.

Depth-three extensions gained on six positions and lost on seven, tying the remaining 83 in paired outcomes. Depth-four extensions gained on five and lost on four. Blend-three gained on three and lost on one, with 92 ties. The intervals reflect repeated opposing rosters. A much larger panel would be necessary to establish a gain of the size observed for the blend. It did not meet the initial screening threshold and consumes additional time. The later confirmation below was requested to assess the remaining uncertainty.

This experiment extends the existing deterministic continuation policy into further hypothetical turns. The result suggests the extra depth does not automatically improve action ranking even when the initial width, scenario samples and priors remain identical. It applies to single midgame interventions on the selected exploratory development positions and frozen policy continuations. There was no whole-game or live ladder comparison.

## Verification, recovery and reproduction

Both shards initially stopped at a fully losing position because the unadjusted solver result could fall below −1 after applying its existing policy-prior bonus. The production search clips the reported game value before returning. The experimental checks now apply the same clipping to the reported value without changing any payoff matrix or action probability. Archived the exact initial source at `runs/v5_selective/original_before_clamp.py`. Replayed and preserved all 91 successfully frozen root records without changing a choice, then evaluated the remaining five roots with the corrected value metadata. Both terminal jobs ran only after all their choices were frozen. Verified the original and corrected source hashes and plans, all 96 baseline choices and their complete probability vectors, own-seat observations, legal choices, unchanged true roots and matched terminal random streams. Three focused tests, lint and diff checks passed. No existing source or live configuration files were edited.

Run both shards in separate single-thread workers. Use a new output folder when reproducing.

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python -m offline.v5_selective --out runs/v5_selective/repeat/0 --shard 0 --shards 2
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python -m offline.v5_selective --out runs/v5_selective/repeat/1 --shard 1 --shards 2
.venv/bin/python -m offline.v5_selective_report runs/v5_selective/repeat
.venv/bin/pytest -q tests/test_v5_selective.py
.venv/bin/ruff check offline/v5_selective*.py tests/test_v5_selective.py
```

The completed study is at `runs/v5_selective/screen`, with the aggregate `summary.json`, each shard's before-outcome `roots.json`, complete `results.json`, and original and corrected source plans.

## Independent confirmation plan for the blend

The exploratory blend's point estimate was positive and its upper interval extended above half a percentage point. Confirm precisely this candidate against the existing two-turn 10 × 4 search using all 192 saved pre-outcome positions from `runs/v5_scale/repeat1`. These positions use seed 53260000 and have 192 distinct observation hashes and game seeds, with zero overlap against the selective screen. Use only the stored replay inputs and existing 10 × 4 choices for parity checks. No previous terminal outcomes or alternate value-head choices enter the comparison, and no other depth candidate is selected after confirmation.

Reuse the unchanged selective-screen decision implementation. Only retain the original reference and frozen 50:50 blend decisions for confirmation. Evaluate both on 24 newly sampled paired terminal draws per position, using seed streams 79260000 and 79260001 on two single-thread CPU workers. Require exact baseline probability and choice replay, legal mapped choices, matching own observations and correct paired outcome artifacts. Group uncertainty by opposing roster. The stated decision threshold is at least +0.5 percentage points on the ten-second retrospective budget with a positive lower 95% interval. Also report unconstrained results. This confirmation is a single pre-specified comparison and leaves the original screen data and code intact.

## Confirmation result

The 50:50 blend again produced a small positive point estimate. It failed both confirmation criteria, so retain the current two-turn search.

| Method | Paired terminal score | Difference from reference (95% interval, percentage points) | Mean search core | 95th percentile |
|---|---:|---:|---:|---:|
| Original two turns | 73.980% | Reference | 3.35 s | 5.70 s |
| Selective two/three-turn blend | 74.284% | +0.304 [−0.549, +1.157] | 5.12 s | 8.43 s |

All 192 positions and 5,160 distinct terminal branches were verified. The blend changed 23 choices. Eight positions improved, nine worsened and 175 tied in the paired terminal scores. Both approaches completed all measured search cores within ten seconds, so the retrospective ten-second comparison was identical to the unconstrained comparison. The slowest blend took 9.974 seconds and the slowest reference took 7.052 seconds. The confirmation did not reach the +0.5 percentage point threshold and its approximate 95% lower bound was below zero. The extra computation is substantial relative to the observed change. All original reference choices and complete probability vectors matched their saved counterparts; every selected action was legal on the replayed root. No source or observation overlap with the selective screen was found.

Re-run the confirmation in fresh directories by following the module's frozen repeat1 source plan. The completed output lives at `runs/v5_selective/confirm` and is independent of the preserved `runs/v5_selective/screen` artifacts.

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python -c 'from pathlib import Path; from offline import v5_selective_confirm as m; m.OUT=Path("runs/v5_selective/confirm_reproduction"); m.run(0)'
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python -c 'from pathlib import Path; from offline import v5_selective_confirm as m; m.OUT=Path("runs/v5_selective/confirm_reproduction"); m.run(1)'
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python -c 'from pathlib import Path; from offline import v5_selective_confirm as m; m.OUT=Path("runs/v5_selective/confirm_reproduction"); m.report()'
.venv/bin/pytest -q tests/test_v5_selective*.py
```

Both confirmation workers completed. Four focused tests and lint passed. Read-only reproduction of the original screen exactly matched its saved metrics and branch count. The confirmation's `summary.json` records the paired result, timing and failed promotion threshold. There were no live changes or training.
