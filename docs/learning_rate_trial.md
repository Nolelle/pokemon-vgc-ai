# Learning-rate trial

Status 2026-12-22: finished. 5e-5 failed clearly; keep 1e-5. No change to the champion or defaults.

**Question.** V5 C's shared body learns at 1e-5. Would 5e-5 improve it faster without harming its
win forecasts?

**Runs.** `offline/trial_rate.py`, on the faster trainer. Two rates by two seeds (97000000 and
98000000), 100,000 games each, continuing V5 C with its optimizer state. Both seats draw from the
practice pool, with the usual league mix. Only the body's rate differs: it is set after the saved
optimizer is loaded, and every batch records and checks it. Each run has its own folder.

**Scoring.** Final checkpoints only, 59 held-out ladder teams, both seats. Each 5e-5 model meets each
1e-5 model for 3,000 games (12,000 in all), and all four meet V5 C. Ranges resample the teams.

| Result | Reading |
|---|---|
| 5e-5 wins at least 51.5% head to head, range above 50%, both of its seeds above 50%, and the Brier score on real public and ranked positions is not worse with its whole range | use 5e-5 in the next plan |
| Range includes 50% | no clear difference; keep 1e-5 |
| Range below 50%, or forecasts clearly worse | keep 1e-5 |

With two seeds per rate this can miss a small gain. It cannot show how either rate behaves over a
much longer run.

## Results, 2026-12-22

All four runs finished, and all 500 batches of each recorded the intended rate.

| Comparison on 59 held-out teams | Score |
|---|---|
| 5e-5 against 1e-5, 12,000 games | **40.8% [38.8, 42.8]** |
| its two seeds separately | 40.7% [38.6, 42.9] and 40.9% [38.5, 43.4] |
| 1e-5 against V5 C, 6,000 games | 50.9% [48.5, 53.4] |
| 5e-5 against V5 C, 6,000 games | 42.1% [39.9, 44.4] |

| Forecast error (Brier x100, 5e-5 minus 1e-5; lower is better) | Single models | Averaged models |
|---|---|---|
| Ranked positions | +0.8 [0.4, 1.1] | +0.51 [0.11, 0.81] |
| Public positions | +0.5 [0.3, 0.6] | +0.18 [0.03, 0.34] |

**Verdict.** By the rule above, keep 1e-5. The faster rate lost strength and forecast worse in both
seeds. In practice games its score against older versions was already down within 10,000 to 20,000
games and had not recovered by 100,000. Each batch moved its policy about 12 times as far (KL 0.005
against 0.0004). Steps too large for noisy batches would explain this, but that cause was not tested.

**Also seen.** 100,000 games at 1e-5 gave no clear gain over V5 C. The range still allows about 3
points either way, so this does not show that 1e-5 has stopped learning. It does mean a trial this
short cannot tell whether a larger run at the current settings is worth its cost. This trial did
not cover rates below 1e-5 or larger batches.

**Larger batches: no new trial.** They were tested earlier the same day
([overnight tests](v5_big_run_plan.md)): 500 games per batch against 200, two seeds, 100,000 games
each, same rate and number of steps per batch. The gain was +1.6 points [-0.2, 3.2], and +0.1
[-1.8, 2.0] once both arms were averaged over checkpoints and seeds. That test used our own team in
the learner's seat; varied teams are untested. 1,000 games per batch ran out of memory with two
trainers at once.

A repeat of the present size could not settle it. Its range was about 2 points either way, so it
would find a true gain reliably (80% of the time) only from about 2.8 points, before counting
differences between seeds. For a gain of 1.5 points the standard error must be about 0.5. If the
effect varies by 1 to 1.5 points between seeds (an assumption; two seeds gave +2.7 and +0.4), that
takes roughly 8 to 12 seeds per arm: 16 to 24 runs of 16 minutes, or 4 to 6.5 hours, and probably
more than 59 test teams.
