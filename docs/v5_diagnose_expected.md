# Pure expected-payoff search versus incumbent half-worst-case blend

The existing two-turn matrix solver combines two opponent assumptions with equal weights. Half the payoff comes from the expectation over the policy's inferred distribution of opponent replies, and half allows the opposing player to select an adversarial reply. To test whether the latter emphasis harms actual decisions, isolate the blend coefficient while holding every other search and game setting fixed.

## Matched offline protocol

Reuse the exact 96-pair rebuilt-roster schedule of the prior 24-reply and diverse-eight comparisons. That fixes the ladder team, the 59 opponent rosters and their empirical frequencies, both simulator seats, each simulator and per-seat decision seed, no-search preview, and 32 pairs per opposing style (original search, greedy V5, sampled V5). Both games in a pair face the unchanged opposing style. The frozen six-layer V5 C 1.5-million-game checkpoint is shared. The original arm uses `worst_case_weight=0.5`. The challenger uses `worst_case_weight=0.0`, pure expected payoff. Both use the same eight-column incumbent reply selection, eight own actions, 1% own-prior cutoff, ten public belief worlds, four future random draws, 2,000 regret-matching iterations, prior regularization and two-turn search.

Each seat sees only its own exact team and public view/history. The production matrix search is called with the single changed coefficient, which is recorded in each result and rechecked on independent replay. The common clock guard uses real local decision deadlines and the same virtual per-seat bank accounting as preceding complete-game trials. No public play or checkpoint edits are involved. This design isolates the payoff mixture under the original column cap and model-based opponent distribution. It does not test changing the reply probabilities, candidate coverage, own-action width or deeper simulations.

The primary estimate is the matched ladder team's final win-point difference, with approximate 95% interval grouped by opposing base-species roster. Also report training-disjoint and overlapping subsets, fixed opposing styles, changed outcomes, actual coverage and timings. A positive interval excluding zero supports further replication. The panel is a reused development schedule and cannot independently establish new ladder strength.

## Reproduction

```sh
.venv/bin/python -m offline.v5_diagnose_expected --shard 0
.venv/bin/python -m offline.v5_diagnose_expected --shard 1
.venv/bin/python -m offline.v5_diagnose_expected --verify
```

Both workers use the same frozen plan and write each matched pair atomically. The existing width24 sources and schedule, and the previous diverse runner reused by this script, are hashed in the manifest. Independent replay verifies all saved decisions, observations, candidate mappings, coverage, clock arithmetic and outcomes. The run directory is `runs/v5_diagnose_expected`.

## Verified results

The original scored 73/96 versus 72/96 using predicted probabilities alone. Nine outcomes improved, ten worsened and 77 stayed the same. The difference was −1.04 percentage points with an approximate 95% roster-clustered interval of −13.07 to +10.99. The expected-only version used a deadline fallback once in 648 searches, on pair 29 where both versions won. On 62 training-disjoint pairs the score was 48/62 against 47/62.

As a second exploratory comparison, run `.venv/bin/python -m offline.v5_diagnose_worst --shard N` for 0 and 1, followed by `--verify`. This sets the worst-response weight to 1.0 and otherwise follows the same design. The result was 68/96 versus 73/96, with six improvements, 11 losses and 79 unchanged. The difference was −5.21 points (−13.87 to +3.45). No deadline fallback was used. Training-disjoint scores were 44/62 versus 47/62.

Both runs replayed all games successfully and matched all 96 original public trajectories to the reference campaign. The comparisons share the same controls and are not independent replications. Neither extreme showed a reliable advantage. Outputs in `runs/v5_diagnose_expected` and `runs/v5_diagnose_worst`.
