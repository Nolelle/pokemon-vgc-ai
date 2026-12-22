# Learning-rate trial

Status 2026-12-22: plan and marks fixed before any run. No change to the champion or defaults.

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
