# Combining candidate coverage and selective search

Primary direction chosen before this run: keep eight legal choices per side, remove the 1% own-action filter, then extend the three most promising own rows by one additional turn. Use the average of the two- and three-turn values and retain the two-turn choice if the extension is late. Use the original 10 scenarios and four random futures with V5 C. Compare the unmodified 10 by 4 search, removal of pruning alone, the combined rule, and exploratory three- and four-turn alternatives. Use matched independent terminal draws, not the values used to select moves.

The first 192 fresh positions (seed 81260000) are for development. Freeze a finalist before separate confirmation on four 192-position panels (82260000, 83260000, 84260000, 85260000). Average equal-weight paired changes by position and group uncertainty by opposing roster. Use a ten-second cutoff, with unrestricted comparison as sensitivity. The training threshold remains a gain of at least half a percentage point and a lower bound above zero, corrected for multiple independently tested directions. Use no public games or training labels from evaluation positions. If the gain cannot be confirmed, do not train on that search. Additional development candidates include public sampled continuations and action ranking on saved matrices.

## Iteration after the development screen

Across the earlier width screen, removing the filter gained 2.17 and 1.30 points on turns 2 and 3 and lost 0.09 and 0.52 on turns 4 and 5. The subsequent four width panels showed +0.48, +1.52, −0.30 and −0.61. This is a retrospective split. The new 192-position combined experiment did not consistently reproduce it. As a separate candidate, use full eight on turns 2–3 and otherwise keep the reference. This rule never needs future information. Do not optimize the split on the next four panels.

The combined screen scored 75.50% original, 75.54% unfiltered, 75.17% combined blend, 75.54% selective three turns and 75.41% selective four turns at ten seconds. Use only combined blend and early unfiltered as decision candidates on the new panels. Keep other methods as diagnostics. For strength qualification use the two-sided 98.75% interval (four directions including the separately screened stochastic continuation and learned ranker), and at least +0.5 percentage points. Recheck observed timeouts. Confirm on the four planned panels regardless of interim results.

## Final replication plan

The four development follow-ups produced +0.99 points unfiltered, +0.95 blended and +0.63 early, with the 98.75% intervals still including zero. A frozen nonlinear ranker gained +0.80 points on a separate 384-position study at the ladder budget. The independent public terminal simulation screen lost 0.37 points with a conservative rule and 0.39 with the highest mean. Stop that direction.

Use a single final comparison on 1,536 fresh games, seeds 91260000 through 98260000 in increments of one million, four turns per roster, 48 terminal samples per position. Before collecting these games freeze the original and four alternatives (unfiltered eight, early unfiltered eight, unfiltered blend, original with frozen neural ranking). No fitting on these games. Keep earlier panels out of the decision statistic. For each alternative require at least +0.50 points versus the original and a positive paired lower bound adjusted across all four challengers, grouping all repeats and panels by opposing roster. Compare at ten seconds, report unrestricted scores, and require the direction to remain positive unrestricted. Confirm the practical clock profile. Choose the eligible configuration with highest paired gain. Otherwise keep current weights. Only use the independent training pool for any teacher pilot.

## Independent result

The combined unfiltered blend passed. On 1,536 fresh positions across 48 opposing development rosters, 135,888 terminal branches were evaluated. The table shows win points at the ten-second cutoff and percentage-point changes with approximate 98.75% paired intervals, grouped by roster. Timings are CPU measurements during concurrent evaluation. The extension timing includes only the relevant calculations, excluding the alternative deeper controls computed in the same experimental run.

| Search | Score | Change and adjusted interval | Moves changed | Time, 95th percentile |
|---|---:|---:|---:|---:|
| Original 10 × 4 | 74.95% | Reference | 0 | 4.51 s |
| Eight without probability filter | 75.55% | +0.60 [−0.05, +1.25] | 171 | 5.80 s |
| **Unfiltered plus selective blend** | **75.77%** | **+0.82 [+0.16, +1.48]** | **315** | **7.84 s** |
| Frozen learned ranker | 75.14% | +0.18 [−0.34, +0.71] | 339 | 4.51 s |
| Unfiltered only on turns 2 and 3 | 75.28% | +0.32 [−0.20, +0.85] | 98 | 5.75 s |

The blend improved in seven of eight panels. Its gain without a cutoff was also +0.82 points. Excluding exact observations from earlier studies and duplicates left 1,479 positions and +0.78 points [+0.13, +1.44]. The unconstrained maximum measured core time was 10.82 seconds. The ten-second cutoff retains the unfiltered two-turn result if the extension finishes late. This is a simulation of deadline handling. The live player remains unchanged.

This supports a training experiment on the combined method. It does not establish that the extra depth alone improves upon the unfiltered method. These single-decision midgames use a fixed ladder team, the same development roster pool and the frozen V5 continuation policy. They cannot establish a ladder rating or a result against humans.

## Training design

Use the unmodified six-layer V5 C checkpoint trained for 1.5 million games. Collect 16 batches of eight games from the disjoint training pool. Sample up to 64 simultaneous decisions from each and solve twice using independent search seeds. Train on the full legal joint distribution over the selected three rows, weighted by the probability mass shared across the two repeats. Include the blended value target. The teacher adapter runs the same selective solver as the study, including unused diagnostic branches. This costs more than an optimized playing implementation. Replay observation, legal mapping, action pair round trip, value and exact checkpoint reload are checked before accepting the candidate.

Compare eight optimizer steps of distillation with eight steps of ordinary continued training on the same games. The starting checkpoint contains no optimizer state, so both optimizers start fresh. Evaluate without search on 10,000 seat-swapped pairs for each of student versus parent, student versus control and control versus parent. Fix preview, matchup schedule and per-seat random draws across comparisons. Measure policy strength separately from teacher strength. Do not auto-promote.

## Student result

Training used 128 games and 2,439 replayed choices. Of 1,024 sampled decisions, 1,022 produced targets from 2,044 searches. Two positions did not require a pair of searches. The student and control each completed eight optimizer updates, were saved separately, and reloaded with exactly matching weights.

The student assigned more probability to the teacher’s recommended actions. On all 1,536 development positions excluded from training, average cross-entropy against the teacher distribution fell from 2.405 for the parent to 2.323 for the student (3.4% lower). The ordinary training control scored 2.397. This checks imitation only. The head-to-head evaluation below checked actual outcomes with search disabled, stochastic actions and identical frozen preview decisions for both players.

| First model against second | Wins in 20,000 games | Score | Approximate 95% interval |
|---|---:|---:|---:|
| Student against parent | 9,960 | 49.80% | 49.46–50.14% |
| Student against control | 9,994 | 49.97% | 49.61–50.33% |
| Control against parent | 9,963 | 49.82% | 49.51–50.12% |

The policy-only student did not earn promotion. Use the original checkpoint for play. The promising direction is the unfiltered selective blend as a decision-time search. A complete-game comparison of the two searches using a real deadline and the original model is needed to assess whether the single-decision improvement compounds. This experiment did not change the live player.

## Evidence and reproduction

All commands use the repository virtual environment. Existing output files preserve the seed lists, source hashes, choices and final labels. Use separate output locations when repeating training to preserve the originals.

- Run `.venv/bin/python -m offline.v5_combined screen --shard N` for N from 0 through 3. For the four follow-up seeds replace screen with the seed and pass the same seed via --seed. Verify with the module's --verify mode on the corresponding tags. Aggregate with offline.v5_combined_report.
- Run `.venv/bin/python -m offline.v5_final_search --seed S --shard N` for all eight final seeds and four shards. Use --verify to check observations, legal choices, search inputs, repeated seeds, representative search replays and outcomes. See runs/v5_final_search/summary.json.
- Run `.venv/bin/python -m selfplay.v5_combined_teacher label --worker N` for workers 0–3 and then the same module with fit. The files in runs/v5_combined_teacher include the independent student.pt and control.pt, all batch labels and training.json.
- Run `.venv/bin/python -m offline.v5_combined_student --match N` for N from 0 through 2, then omit --match to verify all winner records and matched schedules. Run `.venv/bin/python -m offline.v5_student_transfer` for the imitation diagnostic. See evaluation.json and transfer.json in the training folder.
