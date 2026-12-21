# Longer training for V5 C

## Decision before evaluating

The primary question is whether extending training to 500,000 games puts eight layers ahead of six under the original learning rate. Check 250,000 for diagnostics. Use a one-percentage-point head-to-head edge at 500,000 as the practical target. Require a lower 95% interval above 50%, positive direction for both initial seeds and support on fresh training draws. Compare against the frozen parent to distinguish gains from deterioration of the control. Treat the faster learning rate as exploratory. No automatic deployment.

## Runs

- Primary trajectories 12600000 and 12700000 resume their original 100,000-game six- and eight-layer copies. This adds 1.6 million games.
- Two fresh trajectory seeds 21260000 and 21270000 restart from the corresponding 1.5-million-game six-layer parents. They use independent episode seeds and random initialization for the extra blocks. Each runs both depths to 500,000 games, adding two million games. They share the two original parents, so these are replications of continuation training only.
- Two more eight-layer runs restart from the same 100,000-game eight-layer checkpoints. The new blocks use 0.00005, the existing history projection rate, instead of 0.00001. All other optimizer groups and moments remain unchanged. This adds 800,000 games. The initial draw is checked against the ordinary continuation.

Each run uses batches of 200 games with eight optimizer steps and the original mixture of opponents. The new directory preserves earlier training artifacts. Checkpoint identity includes the source digests, parent snapshots, starting checkpoint where used, seed and rate. Training and evaluation both invoke the project readiness checks.

## Evaluation

Each matchup plays both seats with the same team preview, simulator draw and per-seat policy draws. Use the same 48 expanded development rosters as the prior study, preserving the final confirmation pool. Score directly without gameplay search. Each comparison uses 1,250 seat-swapped pairs per seed at 250,000 and 5,000 pairs per seed at 500,000. This gives 5,000 and 20,000 games per two-seed comparison respectively. The nine comparisons total 225,000 games. Intervals group repeated unordered roster matchups. They do not estimate all uncertainty across training runs.

## Reproduction

Run these from the project root in separate shells. The coordinator uses an exclusive lock and resumes from saved progress. The report waits for completed milestone files. Use the verification command on completed results.

```sh
caffeinate -i .venv/bin/python -u -m selfplay.v5_depth_long
.venv/bin/python -u -m offline.v5_depth_long_report --wait
.venv/bin/python -m offline.v5_depth_long_report --verify
```

Evidence lives in runs/v5_depth_long, with report_250000.md and report_500000.md. The logs are runs/v5_depth_long.log and runs/v5_depth_long_eval.log.

## Verified outcome

Keep six layers and the ordinary learning rate. All ten models reached 500,000 continuation games, totaling 4.4 million new training games. The verification pass checked 225,000 evaluation games across both milestones.

| Eight against six | Original runs | Fresh repeats |
|---|---:|---:|
| 250,000 games | 50.44% | 49.78% |
| 500,000 games | 50.215% | 49.66% |

At 500,000 only one of four runs favored eight. Pooling all four direct comparisons with the same roster grouping gives 49.94% over 40,000 games (approximate 95% interval 49.49–50.38%). A one-point advantage is outside that interval for these checkpoints and opponents. The faster rate scored 49.96% against ordinary eight (49.36–50.56%).

Both depths beat their starting models on the repeats (eight 50.88%, six 50.70%), while the originals were near even. Extra training may help both. Neither the depth advantage nor consistent improvement over the starting models was established. More matches with these weights cannot resolve how different training starts or longer budgets would behave. Prioritize independent starting models and better action scoring over extending this specific comparison.

See [the midgame study](v5_midgame.md) for the separate search results. No public ladder estimate follows from these matches.
