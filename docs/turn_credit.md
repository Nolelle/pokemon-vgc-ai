# Turn-by-turn grading trial

Status 2026-12-23: marks fixed, runs not started. No change to the champion or defaults.

**Question.** V5 C grades every move by the final result minus its own forecast (`lambda` = 1 in
generalized advantage estimation). Would grading by how the forecast moves over the next few
decisions teach it better? V3 and V4 trained with `lambda` 0.95, but no run ever compared values,
and V5 has only used 1.

**The trade.** `lambda` 1 is unbiased but noisy: about nine decisions per player share one result.
A smaller `lambda` removes noise and adds the forecast's own mistakes.

## Before training: which way do the updates point?

`offline/probe_credit.py` played 40,000 self-play games with V5 C (749,332 decisions, no training).
For each `lambda` it asks how well one 200-game batch points along the true policy gradient, taken
from the other batches at `lambda` 1 and scaled as AdamW would. Standard errors in brackets.

| `lambda` | Alignment of one batch | Against `lambda` 1 |
|---:|---:|---:|
| 1 (now) | 0.031 (0.005) | 1 |
| 0.95 | 0.038 (0.005) | 1.23 (0.06) |
| 0.9 | 0.044 (0.006) | 1.44 (0.11) |
| 0.8 | 0.055 (0.007) | 1.79 (0.21) |
| 0.6 | 0.070 (0.009) | 2.28 (0.37) |
| 0.3 | 0.082 (0.011) | 2.65 (0.54) |
| 0 | 0.085 (0.012) | 2.78 (0.63) |

Today's updates are mostly noise, and turn-by-turn grading at least doubles the useful share. This
is measured at V5 C's starting weights only. The bias could grow as training moves on, and a better
gradient does not guarantee more wins.

**Choice: 0.6.** It gets most of the improvement while still looking a few decisions ahead. The
differences below 0.6 are within the error.

## Trial

- **New runs:** `lambda` 0.6, four seeds (97000000, 98000000, 101000000, 102000000), 100,000 games
  each, both seats from the practice pool, continuing V5 C. The advantages are rescaled to their
  usual spread in every batch, so only their direction changes.
- **Controls:** the two finished `lambda` 1 runs of the [learning-rate trial](learning_rate_trial.md)
  (seeds 97000000 and 98000000): same trainer, start, mix, rate and games.
- **Scoring:** final checkpoints, 59 held-out ladder teams, mirrored games (same teams and seats,
  models swapped), so an uneven draw of teams cancels. All eight new-control pairings, 10,000 games
  each. All six models also meet V5 C and the human-like opponent `human_v2`, 10,000 games each.

**Can it see 3 points?** Four earlier models from the control recipe, differing in seed, met in a
36,000-game round robin. Seeds differ by about 0.7 points (standard deviation; only four models, so
this is rough). With four seeds against two that gives a standard error near 0.7, enough to find a
true gain of about 2 points 80% of the time. If seeds really differ by 1.5 points it is about 4.

| Result, fixed before training | Reading |
|---|---|
| At least 53% against the controls, 95% range above 50%, all four seeds above 50%, and not clearly worse than the controls against `human_v2` (range of the difference not wholly below zero) | pass: propose it for the next plan |
| Range above 50% but the score is under 53% | real but smaller than the mark: report, no adoption |
| Range includes 50% | no clear gain; work on the forecast itself |
| Range below 50% | harmful; keep `lambda` 1 |

The range is 1.96 standard errors either way. The standard error combines resampled teams with the
spread between seeds, taken as the larger of 0.7 points and the spread seen in this trial. A pass here is offline evidence
only. It would not change the live bot.
