# V5 battle history diagnosis · 15 December 2026

**Keep V4 as the comparison standard. Test a smaller previous-move input in V5.** The strongest evidence points to how much weight V5 gives the last move each active Pokémon used. It gives us a specific change to test while preserving public battle information and the shared transformer.

## 1. Did more games fix the loss?

Both original runs reached one million training games. The separate lower-rate run reached 600,000. Only the learning rate on the layer that adds history changed, from 0.0005 to 0.00005. All scores use the champion for team selection and disable search.

| Comparison | Early mean | Late mean | Change in percentage points, approximate 95% interval |
|---|---:|---:|---:|
| Original V5 vs matched V4 | 41.82% | 42.10% | +0.28 [−1.59, +2.15] |
| Original V5 vs starting champion | 44.60% | 44.49% | −0.12 [−1.99, +1.75] |
| V4 vs starting champion | 51.54% | 52.05% | +0.51 [−1.33, +2.34] |
| Lower-rate V5 vs matched V4 | 48.18% | 47.95% | −0.23 [−2.33, +1.88] |
| Lower-rate V5 vs starting champion | 49.71% | 52.27% | +2.57 [+0.42, +4.71] |

Equal checkpoint weights, every 100k. Original windows cover 100–400k and 700k–1M. Lower-rate windows cover 100–300k and 400–600k. The apparent improvement against the champion is exploratory. V4 also trained during these windows. At 1M original V5 scored 41.34% against matched V4. There is little evidence of the deficit closing.

At 500k the lower rate beat original V5 directly with 57.42% over 7,048 games [56.34, 58.50]. At 600k it scored 57.39% over 3,072 games [55.80, 58.98]. At 500k it scored 49.42% against matched V4 and 53.40% against the starting champion. The training schedule matched, but each learner faced its own past weights. The repeated evaluations share a single training seed and development roster pool. They cannot establish ladder strength or variability across independent training runs.

## 2. What history does to the board

The network converts each active Pokémon into a list of numbers describing its current state. It adds a learned correction for recent history before the shared transformer considers how Pokémon interact. Two fields each expand to 256 numbers for the last eligible and last attempted moves. The other fields contribute 17 numbers including outcomes, targets, order and weather. Another 24 contextual order fields have a separate path.

In 128 development games played by the starting champion, 1,606 of 1,862 simultaneous decisions had a previous move visible. In 4,344 of 4,346 active records with both moves known, they matched. The distinction can matter when an action is interrupted. An input appearing twice through two learned sets of weights can amplify its effect. It does not necessarily double it.

| Median size of history correction relative to the board | 100k | 500k | 1M |
|---|---:|---:|---:|
| Original V5 | 42.9% | 67.4% | 75.4% |
| Lower-rate V5 | 5.7% | 10.6% | — |

At 1M the average lengths were 45.98 for the board, 34.86 for history, 34.23 for the two moves alone and 2.45 for the other fields alone. Vector lengths do not add directly. History exceeded the board in 17.88% of active records with a known move. Size alone cannot tell us if a change helps.

| Hidden at evaluation | Original 1M decisions changed | Lower-rate 500k decisions changed |
|---|---:|---:|
| All 217 history fields | 55.3% | 23.2% |
| Only the two previous moves per Pokémon | 55.3% | 23.0% |
| Remaining 193 history fields | 5.5% | 2.5% |
| Separate 24 order fields | 6.0% | 6.2% |

A change means either slot's top legal action changed on an eligible observation. The second slot is conditioned on the same recorded first choice. Equal rates can involve different decisions. Hiding the previous moves also reduced mean squared win prediction error against champion-play outcomes from 0.1600 to 0.1505 at 1M and 0.1542 to 0.1530 at lower-rate 500k. These are observations from another policy's games.

**Order has a separate limitation.** A simulator check shows Whimsicott using Prankster Encore before Excadrill uses Swords Dance, then Moonblast after Swords Dance on the following turn. The moves have equal listed priority but the ability changes effective priority. Observed order is valid evidence of who acted first. Inferring permanent speed from it would be wrong. A speed-specific target needs effective priority and field context, including changes during the turn. Keep public evidence separate from hidden simulator facts.

### Is the problem already visible during learning?

Replay three independent batches of 256 games each from the same champion. Within a batch, hold training rows, targets, initial policy probabilities and eight update steps fixed. The first column measures how far the joint action probabilities drift during learning using approximate Kullback–Leibler divergence. Larger means more drift. The second measures how much probability moved between choices per slot after the update on the first 768 rows. Both are averages across batches.

| Change from original V5 | Divergence | Probability moved |
|---|---:|---:|
| None | 0.21228 | 6.67% |
| Disable order and opponent prediction losses | 0.22568 | 6.89% |
| Drop one copy only for equal moves | 0.04948 | 4.51% |
| Scale just the two move inputs to 10% | 0.00785 | 3.40% |
| Lower history learning rate tenfold | 0.00755 | 3.45% |
| Hide both move identities | 0.00515 | 3.29% |
| Hide all 217 history fields | 0.00481 | 3.26% |

The large initial shift occurs even without the extra prediction tasks. Deduplication helps but leaves considerable drift. Scaling the two move inputs alone can stabilize the first batch while leaving the learning rate for other information intact. A small update can also mean too little learning, so actual games must decide.

### Frozen checkpoint games

All comparisons below use two games per matchup with sides exchanged, identical team selection and simulator seeds, and search off. Each panel reuses one schedule across comparisons. Intervals group repeated roster matchups and are approximate, without adjustment for multiple comparisons. Separate panels use fresh draws from the same development pool. Masking is an intervention on already trained weights. The weights may have adapted to bad inputs throughout training.

- **Full** leaves the checkpoint unchanged. **No moves** hides only previous move identities. **Moves only** retains those identities and hides other fields in the 217.
- **Off** hides all 217. **No own** and **no foe** hide the indicated team's per-Pokémon history. **No eligible** and **no attempt** hide one move field at a time.
- **Tenth** multiplies only the history layer's move weights by 0.1. **No context** alone hides the separate 24 comparisons. The current board and available actions remain intact throughout.

| Checkpoint | Intervention | Against | Games | Score | Approximate 95% interval |
|---|---|---|---:|---:|---:|
| Original 1000k | No moves | Full | 1,024 | 54.39% | 51.89%–56.90% |
| Original 1000k | Moves only | Full | 1,024 | 52.05% | 50.38%–53.72% |
| Original 1000k | No moves | Off | 1,024 | 50.88% | 48.92%–52.83% |
| Original 1000k | No eligible | Full | 1,024 | 52.64% | 50.36%–54.91% |
| Original 1000k | No attempt | Full | 1,024 | 54.59% | 52.23%–56.95% |
| Original 1000k | No own | Full | 1,024 | 50.88% | 48.43%–53.32% |
| Original 1000k | No foe | Full | 1,024 | 54.00% | 51.53%–56.47% |
| Original 1000k | Tenth | Full | 1,024 | 55.66% | 53.28%–58.05% |
| Original 1000k | Tenth | No Moves | 1,024 | 51.07% | 48.94%–53.21% |
| Original 1000k | No moves | V4 | 1,024 | 45.21% | 42.57%–47.86% |
| Original 1000k | Off | V4 | 1,024 | 44.73% | 42.17%–47.28% |
| Lower rate 500k | No moves | Full | 1,024 | 51.86% | 49.60%–54.11% |
| Lower rate 500k | No moves | V4 | 1,024 | 50.39% | 47.73%–53.05% |
| Lower rate 500k | Off | Full | 1,024 | 51.95% | 49.67%–54.23% |
| Lower rate 500k | No context | Full | 1,024 | 49.90% | 48.38%–51.42% |
| Original 500k | No moves | Full | 2,048 | 54.20% | 52.28%–56.12% |
| Original 500k | Moves only | Full | 2,048 | 49.12% | 48.00%–50.24% |
| Original 500k | No moves | V4 | 2,048 | 46.44% | 44.54%–48.33% |
| Original 500k | Tenth | Full | 2,048 | 56.93% | 55.14%–58.72% |
| Lower rate 600k | No moves | Full | 2,048 | 50.05% | 48.33%–51.77% |
| Lower rate 600k | No moves | V4 | 2,048 | 50.29% | 48.26%–52.32% |

Across 21 comparisons and 27,648 games, reducing the previous-move contribution beat original V5 twice. Hiding it also helped twice but still left original V5 below V4. At 1M the direct comparison of scaling against hiding was inconclusive. Removing the remaining history while keeping move identities did not consistently help. The apparent opponent-side effect at 1M is exploratory.

At the lower rate, removing previous moves scored 51.86% at 500k and 50.05% at 600k against the intact version. Both intervals include 50%. The clearest penalty appears largely resolved. We have yet to demonstrate that including these identities improves outcomes. The experiment cannot distinguish lasting changes to the learned board representation from the effects of other training differences between V4 and V5.

## 3. How many games to run concurrently on this Mac

Apple M4 Pro with 24 GB unified memory. Each worker has one PyTorch compute thread and shares the Mac graphics device. Each trial restores the checkpoint and optimizer, plays a batch and takes eight learning steps. Exclude warmup. Combine three repeats using 40% self-play and 60% frozen opponents, timing concurrent workers together. Rates are aggregate games per second. Memory is the sum of each worker's highest sampled graphics driver allocation in GiB, excluding other system usage. Peaks need not coincide.

| Games per worker | One worker | Two workers | Driver memory, one / two | System swap-outs during two-worker case |
|---:|---:|---:|---:|---:|
| 200 | 65.3 | 101.0 | 2.53 / 5.07 | 0 |
| 256 | 71.8 | 110.3 | 3.52 / 7.04 | 0 |
| 384 | 76.6 | 114.6 | 4.67 / 9.39 | 0 |
| 512 | 81.6 | 114.1 | 6.93 / 10.79 | 71,772 |

Two workers at 384 gave the highest short-run rate. At 512 the system moved memory to disk and gained no speed. Keep two independent trainers at 200 each for the comparison. At 384 the trainer would make almost half as many updates per game. Evaluate that change separately for sustained speed and strength.

## 4. Next controlled V5 run

**Decision to make** — can we keep previous moves while giving other information room to learn? The primary comparison is C against B at 500k. The other comparisons explain the result.

| Arm | Inputs during both training and evaluation | History learning rate |
|---|---|---:|
| A | Matched V4 board baseline | Disabled |
| B | Current lower-rate V5, all history | 0.00005 |
| C | Same as B with both previous move inputs scaled to 10% | 0.00005 |
| D | Same as B with previous move identities hidden | 0.00005 |

1. Start from the same champion with two independent training seeds per arm. Freeze the training roster manifest, schedule, opponent ages, preview, optimizer, 200 games per batch, eight updates per full batch and search off. Use the same auxiliary losses for B–D. Sample each learner's own league. Ensure the intervention applies to rollout, frozen opponents, training, evaluation and resumed checkpoints. Verify equal initial action probabilities, unchanged legal choices, no private data and identical outputs after reload.
2. Reserve a roster-disjoint evaluation pool before viewing scores. Keep the original development pool for diagnostics. At 100k run 2,048 seat-swapped development games per comparison per seed. Check the change in move probabilities, history size, field use, value error and legal battle completion. Stop for corrupted data, a broken invariant, or a clear regression against B on both seeds with both upper 95% limits below 50%. Do not choose a winning checkpoint here.
3. At the fixed 500k endpoint play 5,000 seat-swapped games per seed per comparison on the reserved pool. Compare C–B, D–B, C–D, C–A and B–A. Group repeated rosters by matchup, report each seed and their equal-weight mean. Require C to beat B on both seeds and the combined matchup interval to clear 50%. A claim of improvement over V4 also requires the direct C–A check to pass. Two seeds give limited evidence on training variability. Keep the incumbent for uncertain results.
4. If D wins clearly over C, test a single normalized representation per distinct previous move with presence and equality indicators. If C and D tie, the value of move identity remains unresolved. If all history versions trail V4, isolate the extra prediction losses in a matched training comparison and audit effective priority labels before extending the run. Keep search optional and evaluate it separately after choosing a policy.

The 10% factor in C is a controlled sensitivity test based on the frozen games. It may suppress useful signal when combined with the lower rate. D measures that risk. No automatic promotion or new training run is part of this diagnosis.

## Reproduction

From the repository root with the original checkpoints and manifests present, run each module with `.venv/bin/python -m`. Local outputs are under `runs/v5_diagnosis/`.

| Module | Output |
|---|---|
| `offline.v5_curves` | `curves.html` and `curves.json` |
| `offline.v5_mechanism` | `mechanism.json` |
| `offline.v5_order_witness` | Public order example and assertions |
| `offline.v5_projection_probe` | `projection.json` |
| `offline.v5_ablation_arena` | `arena/plan.json` and paired raw games, resumable with unchanged sources |
| `offline.v5_benchmark --out runs/v5_diagnosis/throughput_repeat.json` | New Mac samples, requires an unused output path and an otherwise idle machine |

The saved benchmark is `throughput.json`. The benchmark stops after a case with substantial memory pressure. Use `--sizes 200 256 384` to avoid repeating the swapping case.
