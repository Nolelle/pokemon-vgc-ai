# Extended V5 Mac campaign

Started December 15, 2026. This supersedes the proposed 500k endpoint in [the diagnosis](v5_diagnosis.md). Earlier frozen-policy interventions motivate the comparison. They cannot establish which input will work best after training.

## Question and controls

Does scaling previous move identities improve long-run play over lower-rate V5? Train from the same champion with seeds 12600000 and 12700000, matched within seed. No search. Use two concurrent workers, 256 games per batch through 8,192, one batch of 208 then 200, eight updates per batch. All arms use a common snapshot schedule at 256, 8,192 and every 20,000 thereafter to bound storage. This differs from the earlier 10,000 interval, so compare within this campaign. Each arm faces its own league. All use the same 1,048 training entries.

| Arm | Input to the shared transformer |
|---|---|
| A | V4 board baseline |
| B | Lower-rate V5 with full public history |
| C | B with both previous move representations multiplied by 0.1 |
| D | B with those representations zeroed |

B–D use the same history learning rate of 0.00005, auxiliary tasks and contextual order information. Only the previous move inputs to the history projection change. Load these checkpoints through the extended trainer's snapshot function because a plain weight file does not apply the intervention. Deduplication is deferred until the role of move identity is clearer.

## Decision rule recorded before evaluation

- Verify identical first-batch actions and schedules within seed. Early technical checks are for data integrity. No strength-based early stopping.
- Run all six pairings over 2,048 games each per seed at 100k on development teams and 500k and 1M on the expanded 48-team pool. Track learning curves without selecting a checkpoint.
- At 1.5M per arm per seed, use the separate 48-team final pool once for 5,000 games per pairing per seed. All final teams are synthetic recombinations. See [pool limitations](md_evaluation_pools_20261211.md). Champion preview, swapped seats, same schedules within each seed.
- Primary test C vs B. Report each seed and their equal-weight average. For pooled uncertainty group all observations of the same unordered roster matchup across seeds together. Require both seed scores above 50% and the combined approximate 95% lower limit above 50%. Apply the same gate to C vs A before claiming a gain over V4. Other comparisons are exploratory. Two training seeds still give limited evidence on training variability. No automatic promotion.

## Operations

Run or resume with `caffeinate -i .venv/bin/python -m selfplay.train_v5_extended >> runs/v5_extended.log 2>&1`. Keep the Mac awake with the lid open. An exclusive lock guards the coordinator. Stop on configuration drift or insufficient free disk. Source hashes and optimizer state are checked on resume. Do not start a second coordinator.

Progress is in `runs/v5_extended.log`. Each seed directory under `runs/v5_extended/` holds the plan, model folders with metrics and checkpoints, paired evaluation files and milestone completion markers. The four arms rotate through milestones, so some can be further along during a stage. The overall target is 12 million training games plus 133,728 evaluation games.
