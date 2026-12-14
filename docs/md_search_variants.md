# Choosing opponent replies under a fixed simulation budget

## Experimental plan

Use the same v4f-sd2 Wave 4 checkpoint, 591 saved decisions, replay labels, ten sampled setups, eight choices, four simulation seeds and 2,000 solver iterations as the [baseline](md_search_evaluation.md). Keep the baseline journal and the earlier distinct-move experiment intact. Run all three selectors offline. No training or live play.

- A1 groups replies by the actions of both opponents. It spends a slot on a different likely combination before a second target for the same combination.
- A2 balances the probability of an exact reply with the probability of the combination and each individual action. A switch destination counts as a distinct action.
- A3 uses an extra shallow simulation to identify plausible replies that punish the network's preferred legal action. Its main search has the same width but its preliminary simulations cost extra.

Choose a candidate for a competitive screen by complete reply coverage, breaking ties by fewer turns with a danger flag in any compatible setup, then more switches covered, then lower median search time. Require equal widths, matched observations and unchanged own candidates. Report regressions as well as gains. A replay screen can identify a candidate even when it falls short of engineering targets. Do not promote on these replays.

Test the selected method on the expanded pool against the identical checkpoint using standard search. Play both sides of each scheduled pairing, and test the actual ladder team separately against a fixed opponent. Proceed to the reserved final collection only with positive evidence from the expanded pool and support on the ladder team. See the [evaluation protocol](md_search_evaluation.md) for uncertainty and promotion criteria.

## How to reproduce

Run from the repository root. Replace a1 with a2 or a3 for the other variants.

```sh
.venv/bin/python offline/md_world_coverage.py --worlds 16
.venv/bin/python offline/audit_md_variants.py --variant a1 --out runs/md_a1.jsonl > runs/md_a1_summary.json
.venv/bin/python offline/compare_md_replies.py runs/md_decisions.jsonl runs/md_a1.jsonl > runs/md_a1_compare.json
```

## Results from the 90 saved battles

Each variant completed all 591 decisions, with all 5,768 searched setups matched in width. All own candidate lists, network-only choices, observed labels and legal reply counts matched the baseline. Opponent estimates differ from those saved at play time. These are retrospective estimates, with unknown targets and unplayed actions excluded as described in the baseline protocol.

| Method | Complete / 368 | Moves / 786 | Status / 196 | Switch / 58 | Switch pairs / 50 | Flagged turns / 368 | Changes / 591 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Current | 324 | 762 | 183 | 46 | 32 | 8 | 0 |
| A1 combinations | 331 | 768 | 187 | 50 | 36 | 9 | 49 |
| A2 weighted coverage | 327 | 765 | 182 | 48 | 34 | 8 | 22 |
| A3 threat screen | 336 | 778 | 194 | 52 | 37 | 3 | 81 |

A3 adds 24 complete replies and displaces 12. Its complete coverage rises from 174 to 182 of 203 in wins and 150 to 154 of 165 in losses. Of its 32 remaining misses, 23 have both actions considered separately in at least one compatible setup. Its three danger flags are all in wins. A flag compares the actual reply against the worst reply selected by each method. Finding other punishing replies can lower this count without improving the chosen action. See the [switch audit](md_switch_analysis.md).

A3 keeps two likely exact replies and screens up to 16 alternative plans using a shared random outcome against one likely own play. Its ranking adds relative plan probability and estimated harm, giving each an equal range. This is an experimental choice. The screen can miss a reply that threatens a different own play. Of 81 changed preferred actions, only 45 had enough evidence to compare. Ten looked better, three worse and 32 were unresolved under conservative target bounds. The average change across all scored decisions was bounded by −0.034 to +0.038 in model score. The range spans zero.

A3 included Encore individually on all five uses but did not change our preferred play on any. On turn two of games 16 and 21 it covered the observed combination in zero and one of ten setups respectively. Individual coverage does not resolve the original failures.

Replay median search times were 1.87 seconds for the earlier baseline and 2.31, 2.37 and 2.38 seconds for A1 through A3. Different concurrent workloads limit this timing comparison. Use the matched game timings below to estimate the actual additional cost.

## Where to spend more computation

- More hidden teams. The 10-setup control reproduced legal coverage exactly. Allowing 16 produced 16 setups on 292 turns and 15 on 193, with the remaining 106 unchanged at nine or six. This gained and lost zero legal actions or combinations. Increasing this cap alone does not address the seven missing switch destinations. This check precedes search filtering and measures availability only.
- More simultaneous replies. Reconstructing A1 at eight slots reproduced its aggregate coverage. Ranking 12 raised complete replies from 331 to 345 of 368 (93.8%), moves from 768 to 782 and switches from 50 to 52. This ranks extra columns without simulating them. It cannot estimate strength or clock cost. The live eight-choice limit remains intact.
- More depth. Tested the existing selective hybrid tree search on turns 1, 3 and 5 when present in every tenth game starting at game 1 in each session. It refined 22 of 26 turns. Median time on those turns rose from 2.20 to 4.36 seconds, with one changed preferred action and unresolved estimated benefit. This is a cost probe. Earlier [depth comparisons](rust_rl_and_search.md) also found mixed results.

```sh
.venv/bin/python offline/md_world_coverage.py --worlds 10 --width-study
.venv/bin/python offline/audit_md_depth.py --out runs/md_depth.jsonl --game 1 11 21 31 41 51 --turn 1 3 5
.venv/bin/python offline/arena_md_search.py --variant a3 --out runs/md_search_arena --modes general ladder --play
```

## Competitive results and decision

**Keep v4f-sd2 Wave 4 with the current search.** A3 led the replay screen, but its broader reply coverage did not produce a clear competitive gain. The 192 local games completed without errors or draws. Both policies loaded the same checkpoint. The expanded pool contains historical and recombined teams, and the same teams appear in multiple roles. Results are exploratory.

| Test | A3 | Current | Approximate 95% interval |
| --- | ---: | ---: | --- |
| General, 48 swapped pairs | 46 wins in 96 | 50 wins in 96 | A3 score 40.2% to 55.6% |
| md_ladder_01, 48 matched opponents | 30 wins in 48 | 26 wins in 48 | Difference −8.0 to +24.7 percentage points |

General play had six A3 sweeps, eight current sweeps and 34 splits. In the fixed-team comparison both won 20 and both lost 12. A3 alone won ten, while the current method alone won six. Across the 48 opponents this gave A3 four additional wins. The interval includes a disadvantage as well as a meaningful gain. The small style groups cannot resolve the uncertainty.

In general play median turn search took 1.51 seconds for A3 versus 1.47 for current. The 95th percentiles were 3.42 versus 3.30 seconds. The fixed-team baseline timing pools both seats, so use general play for the comparison. The recorded settings, per-game results and summaries are in `runs/md_search_arena/a3_general/` and `runs/md_search_arena/a3_ladder/`.

Keep the reserved collection untouched. The next strength test should repeat the fixed-team comparison on fresh paired seeds to check whether the gain holds. Separately test a limited expansion for uncertain positions where the top eight omit significant probability mass, measuring target accuracy and extra time before rollout. For v5 retain the [public history design](v4_information_audit.md) and require the existing hidden-information witnesses to pass before collecting training data. No live changes or new training were made.
