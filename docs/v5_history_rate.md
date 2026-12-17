# V5 battle-history learning rate

Lowering the rate on history_proj from 0.0005 to 0.00005 consistently improved scores against original V5. The remaining V5 parameters use their original rates. Both runs started from the same champion, made identical first-batch choices and used the same team schedule, opponent ages and update count. Each version faces its own past weights.

| Games per model | Lower rate vs original V5 | Approx. 95% range | vs matched V4 | vs champion |
|---:|---:|---:|---:|---:|
| 100,000 | 57.52% | 55.99–59.05% | 48.73% | 49.80% |
| 200,000 | 56.02% | 54.44–57.60% | 50.78% | 50.88% |
| 300,000 | 56.77% | 55.17–58.37% | 45.02% | 48.44% |
| 400,000 | 58.11% | 56.55–59.66% | 48.44% | 51.95% |

Each row combines 1,024 direct comparison games and 2,048 on a second schedule, grouping uncertainty by roster matchup across both schedules. The V4 and champion columns use 1,024 games each. All use champion preview and no search. These checkpoints share one training seed. The results support the lower learning rate for the next experiment. They do not establish an advantage over V4 or justify promotion.

The original campaign finished at one million games per arm under runs/v5_campaign_long. The separate run finished at 600,000 under runs/v5_history_rate. The 500,000 checkpoint uses 5,000 games against each opponent plus the direct repeat. See the [completed comparisons and battle history diagnosis](v5_diagnosis.md).

The two trainers each used 200 games per batch, one PyTorch CPU compute thread and the shared Mac graphics processor. Concurrent execution produced approximately 92 games per second over one 50-batch sample, with 94.8% mean device utilization over 30 readings. Batch size changes the number of optimizer updates per game and would confound this experiment.
