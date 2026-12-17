# V5 C value readout capacity

Do the trained board features already support better win predictions than the saved value head produces? Both 1.5-million-game C checkpoints saw identical champion-play positions. For each checkpoint I froze the transformer and used its 256 normalized context features. The value head predicts the outcome from the side making the decision.

I fit on 512 battles from the old development pool, then scored 512 fresh battles from the expanded pool. The two pools have disjoint six-species rosters. All decisions and both sides of a battle stay in one partition. Fit and scoring use only simultaneous move requests, with 7,756 fitting positions and 6,954 test positions. Each battle has equal weight regardless of its length. The two checkpoint seeds have independent learned features and face the same fitting and test examples. The final confirmation pool stays reserved.

## Held-out prediction errors

Brier score is the mean squared gap between the predicted win probability and the observed outcome. Log loss also penalizes overconfident errors. Smaller is better.

| Value readout | Seed 1 Brier | Seed 2 Brier | Seed 1 log loss | Seed 2 log loss |
|---|---:|---:|---:|---:|
| Saved value head | 0.14695 | 0.14649 | 0.43872 | 0.43831 |
| Two-parameter recalibration | 0.14700 | 0.14672 | 0.43895 | 0.43868 |
| Refit the 257-parameter linear readout | 0.15219 | 0.15184 | 0.44987 | 0.45008 |
| Add a 66,049-parameter nonlinear residual | 0.21729 | 0.21829 | 0.75676 | 0.76027 |

All three probes used 24 fixed passes over the fitting data. The affine and linear probes started at the saved predictions. The nonlinear residual began at zero, so it also started at the saved values. Paired 95% bootstrap intervals over test battles included zero for two-parameter recalibration. The linear refit raised Brier error by 0.00524 [0.00093, 0.00933] and 0.00535 [0.00173, 0.00902]. The nonlinear residual raised it by 0.07034 [0.05915, 0.08142] and 0.07179 [0.06124, 0.08212]. The bootstrap quantifies uncertainty on these test draws and treats games as sampling units. Repeated teams can produce correlated outcomes, so the intervals do not generalize to other team pools or seeds.

## What this says about adding parameters

Increasing the number of parameters gives a model more ways to express a relationship, but useful learning also depends on the examples and the target. The larger readout fit its training games far better than the saved head did, dropping Brier error from 0.153 to 0.030 and 0.031 in the two seeds. Its higher test errors show that the fit did poorly on different battles. There is no evidence here that V5 C is limited by the size of its value head.

The target is who won after the champion's actual continuation. A model could improve that prediction yet fail to choose between Tailwind and attacking. Those actions need matched alternative simulations or another source of comparable action values. The larger-readout result cannot rule out a wider transformer trained end to end, a better value target, or a better-regularized readout fit with additional data. For a wider model, hold the architecture change to one dimension and report both equal-games and equal-wall-time results. Use common opponents and paired action comparisons before committing to a longer run.

Run with `.venv/bin/python -m offline.v5c_capacity`. The command uses one CPU thread and writes per-game scores, checkpoint hashes and paired intervals to `runs/v5c_capacity/`.
