# V5 C search comparison

The question is whether adding a selective third turn and dropping the prior cutoff improves whole battles. The comparison measures both changes together. The previous position study and small training pilot are in [the combined search report](v5_combined.md).

## Decision rule

Use the [matched complete-game experiment](v5_full_game.md) to decide whether to expand training. The lower endpoint of the approximate 95% interval for the new method's score must exceed 50% across 48 opposing rosters. The public ladder provides a separate check on timing and results against humans. Leave the original model and default settings in place during evaluation.

## Public comparison

Both methods use the same team, account, original six-layer V5 C model, matrix search over ten sampled worlds, eight actions, four random draws and 2,000 solver iterations. The network chooses the team preview. Only the second method enables `--rust-selective-blend`. The optional deeper search can be skipped when time is short.

The schedule uses ten groups of 20 games. Each group plays five original, ten selective and five original in that order. Games run sequentially. The order balances early and late periods, though human opponents, ratings and queue conditions change. At 100 games each, a small lead could easily be noise.

- Run `.venv/bin/python ladder/v5_search_blocks.py --dry-run` in the same device environment to check the schedule and recorded evidence. Omitting the flag starts or resumes rated play. The runner verifies source and data identity and each saved block.
- Run `.venv/bin/python -m offline.v5_search_ratings` to read the server's postgame rating messages. The report in `runs/ladder-v5-search-ab/ratings.json` includes any gaps and missing data. The peak is the highest recorded finish on the shared account. Neither method has an independent rating.
- Score wins as one and draws as half. Compare the two scores within each 20-game group and calculate a two-sided 95% Student t interval using the ten differences. This assumes groups are approximately independent. Repeated opponents and rating carryover can weaken that assumption.

## Completed comparison

Showdown recorded all 200 rating changes with no gaps. The shared account began at 1,360, reached 1,618 after game 182 using original search, and finished at 1,513. The peak is 82 points short of 1,700.

| Search | Record | Mean opponent rating | Observed rating change | Median decision | 95th percentile | Maximum |
| --- | --- | --- | --- | --- | --- | --- |
| Original | 55–45 | 1,493.90 | +295 | 1.55 s | 3.14 s | 4.55 s |
| Selective | 43–57 | 1,503.73 | −142 | 3.47 s | 5.42 s | 6.34 s |

Across the ten time blocks selective scored 12 percentage points lower, with an approximate 95% interval from 25.4 points lower to 1.4 points higher. These data favor retaining the original but leave uncertainty about the actual difference. There were only 37 distinct opponent names. A single opponent accounted for 51 games. Excluding that opponent as a sensitivity check leaves 49–26 for original and 33–41 for selective. Giving each of the 24 opponents faced by both methods equal weight puts selective 16.3 points behind across the 182 shared-opponent games. These checks are descriptive.

Neither method used an emergency fallback in 1,994 recorded post-preview decisions. Of 965 selective decisions, 788 completed the extension and 177 used a reduced search budget. The deeper calculation changed the highest-probability move 102 times among the 788 completions. This is different from comparing the actual sampled move to the original search, which also uses a prior cutoff.

Keep original V5 C with original search. The offline test compared the methods head to head against the same model on a fixed set of teams. Showdown matched them against different human players and teams on a shared rating. The discrepancy warrants testing the prior cutoff and extra turn separately against varied opponents before training further. The present data cannot assign the discrepancy to either change. See `runs/ladder-v5-search-ab/{summary.json,ratings.json,ratings.csv}`.
