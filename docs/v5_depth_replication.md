# How much evidence do we have for six versus eight layers?

**Keep six layers for now.** The two trained eight-layer models did slightly worse than their matched six-layer controls. Another training budget, learning rate or initialization could change that conclusion.

## What 400,000 training games bought us

Each of two V5 C models already had 1.5 million games of V5 training on top of the earlier V4 weights. We made two copies of each. One kept its six layers. The other added two residual blocks initialized to leave the output unchanged. Each copy trained for another 100,000 games, 500 batches of 200 games and eight optimizer updates per batch. The new layers got 4,000 updates per run at the existing board learning rate of 0.00001. Their starting point and learning rate are part of this result.

Each depth therefore got 200,000 additional games across two independent starts. No individual eight-layer model got more than 100,000 games with its new layers. Adding those counts together cannot turn this into one long learning curve. We have no later eight-layer checkpoint to estimate a crossover from.

## Fresh games with frozen weights

We kept the same 48 development teams and sampled fresh pairings, previews and battle randomness. Each pair plays twice with the models swapping seats. The preview policy is fixed. Both models sample moves from their learned policies without lookahead. These tests measure battle decisions conditional on this setup. The final confirmation pool was untouched.

| Eight-layer score against six | Games | Training seed 1 | Training seed 2 | Combined | Approximate 95% interval |
|---|---:|---:|---:|---:|---:|
| Original | 10,000 | 49.64% | 48.86% | 49.25% | 48.46–50.04% |
| Fresh replication | 20,000 | 49.54% | 49.42% | 49.48% | 48.88–50.08% |
| All draws | 30,000 | 49.57% | 49.23% | 49.40% | 48.92–49.89% |

The fresh interval includes a tie. The pooled estimate slightly favors six. Pooling was exploratory after seeing the original result. Intervals group repeat roster matchups across both training seeds. They cannot measure variability across future training runs or new metagames.

We also played 10,000 games against copies of the eight-layer models with just the two new blocks disabled. The original six blocks in each copy retained everything they learned during the continuation. All four originally zero output matrices in each model developed nonzero weights. The full models scored 49.83% (49.39–50.27%). The new blocks affect play, with no clear net gain at this point. This intervention does not reverse learning in earlier layers.

## How much evaluation?

For a single planned comparison, assume an 80% chance to detect a real effect and a 5% two-sided false-positive rate under a tie. The [NIST planning approximation](https://www.itl.nist.gov/div898/handbook/prc/section2/prc242.htm) uses a multiplier of about 2.80 standard errors. The paired column scales the measured standard error of 0.249 percentage points at 30,000 games by the inverse square root of game count. The independent column assumes head-to-head results close to 50%. The final column compares two separate win rates against independent opponents, also near 50%.

| True edge over 50%, or difference between groups | Similar seat-swapped games, total | Independent head-to-head games, total | Separate ladder games per model |
|---|---:|---:|---:|
| 2 points | 3,650 | 4,910 | 9,820 |
| 1 point | 14,600 | 19,630 | 39,250 |
| 0.5 points | 58,400 | 78,500 | 157,000 |

These are planning estimates. They assume comparable variability and enough new independent matchups. Repeated accounts and shared matchmaking can change the numbers. Counting more games on the same two checkpoints cannot substitute for independently trained models. The original 10,000 games had about 80% power for a 1.14-point edge under their observed variability. The combined 30,000 have approximately that sensitivity for 0.70 points.

## A longer training test

Keep both sides on matched teams, opponents and game budgets. Save checkpoints at 250,000 and 500,000 total continuation games per copy. The first step adds 150,000 games to each of four copies, or 600,000 total. Going to 500,000 costs 1.6 million additional games from today. These are proposed measurement points. There is no known game count at which eight layers will pull ahead.

Use 250,000 as a diagnostic and 500,000 as the planned primary comparison. At the endpoint play about 20,000 matched games, split across both seeds, for roughly one-point sensitivity. Check both depths against the original fixed model too. A gain over an eroding six-layer model alone is insufficient. Require a consistent, practically meaningful lead on both seeds and replicate on fresh training starts before promotion. A separate experiment could vary the learning rate of just the new blocks. Keep that question separate from training duration.

## Rating reconciliation

All 300 outcome rows stored pregame Elo. The state bundles contain Showdown's before and after updates. Game 5 took the account from 1,439 to 1,449, the highest recorded finish. Game 15 ended at 1,444 and game 16 began at 1,456. The unexplained 12-point gap is the only discontinuity. The account started at 1,392, hit a low of 1,165 after game 274, and finished at 1,407. The recorded battles contributed a net three points. All three configurations shared a rating.

Reproduce from the project root with `.venv/bin/python -m offline.v5_rating_audit`, `.venv/bin/python -m offline.v5_depth_replication` and `.venv/bin/python -m offline.v5_depth_contribution`. Evidence is in runs/ladder-v5c-ab/ratings.csv, runs/v5_depth_replication and runs/v5_depth_contribution.

## Does a better switch forecast actually improve the reply list?

The live matrix search ranks both sides via the joint action policy in src/vgc/rl/rust_search.py. Its opponent shortlist does not directly use the separate three-class switch forecast. So a more accurate forecast by itself does not change what search simulates.

I joined [held-out switch forecasts](v5_switch_study.md) to [reconstructed search decisions](v5_reply_study.md) by battle, turn and slot. I refit the model excluding each opponent's entire fold, including all occupied slots at prediction time regardless of whether their later action could be scored. Each hypothetical opponent team keeps its original reply budget. If a forecast suggests a switch in a slot that has none represented, the highest-ranked available pair with that switch replaces the last pair. At most one replacement is made. When both slots qualify, the higher forecast gets priority. This uses the fetched list and pre-action observations only.

| Selector | Sampled worlds changed out of 7,702 | Observed switches covered out of 122 | Moves covered out of 1,151 | Joint replies covered out of 601 |
|---|---:|---:|---:|---:|
| Original | 0 | 85 | 1,059 | 435 |
| Frozen forecast at 50% | 59 | 86 | 1,058 | 435 |
| Recalibrated forecast with public features and fitted threshold | 390 | 89 | 1,058 | 436 |

Coverage means a matching reply in at least one sampled world, ignoring move targets. The recalibrated variant added five switch destinations and lost one. It added three joint replies and lost two. This modest change gives no basis for deployment. The comparison is retrospective and changes both the predictor and threshold. It does not measure wins. Reproduce using `.venv/bin/python -m offline.v5_switch_coverage` after the two linked studies. Results are in runs/v5_switch_study/coverage.json.

## Context from previous training and alternative openings

A longer six-layer run offers a reason to keep the longer-horizon question open. I recomputed the two direct six-layer 1.5-million versus 100,000 comparisons from runs/v5_followup/expanded_*_C1500_C100.json. On the expanded development pool the later checkpoint scored 51.26% (50.10–52.42%). On the [other development pool](v5_followup.md) the reported result was 50.39% (49.06–51.73%). This is evidence that improvement can be small and pool-dependent. It supplies no learning curve for eight layers.

In the [matched opening study](../runs/v5_opening_study/main/report.md), search with four candidates improved the opening score by 1.26 points (−1.01 to +3.52) and eight candidates improved it by 0.95 (−1.81 to +3.72). The large lead-specific effects suggested by the ladder did not recur against simulated replies. A diagnostic used six finished simulations per opening to choose among the four candidate orders and six different simulations to score that choice, then reversed halves. This gained 3.86 points (1.22 to 6.51). It demonstrates the potential value of ranking alternatives better under these simulations. The diagnostic can see outcomes unavailable to live play and is not a playable strategy.
