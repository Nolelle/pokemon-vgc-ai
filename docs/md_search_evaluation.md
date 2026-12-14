# Measuring search decisions and choosing a champion

December 11, 2026. Keep v4f-sd2 Wave 4 as the reference. The eight waves of v4g-sd1 finished after 1,024 games. Their scores against the starting v4g network without lookahead were 49.61%, 48.05%, 47.66%, 47.66%, 45.70%, 44.53%, 45.70% and 44.53%. The separate Wave 3 and Wave 2 screen uses the original 17 teams and 40 swapped pairs per candidate. A fresh seed on those teams still measures familiar matchups.

## What the player knew

Run `.venv/bin/python offline/md_ladder_baseline.py > runs/md_ladder_baseline.json` from the repository root.

Both sessions used one checkpoint and one team across 90 battles, 36 opposing rosters, 17 players and 805 timed decisions. None exceeded its allocated budget or used an emergency choice. For the 379 ordinary decisions the median was 1.53 seconds and 95% took at most 2.17 seconds. The rest included 212 critical decisions, 124 forced switches and 90 team previews.

| Rating shown in battle | Wins | Losses | Players | Win rate |
| --- | ---: | ---: | ---: | ---: |
| All | 58 | 32 | 17 | 64.4% |
| 1500+ | 38 | 23 | 9 | 62.3% |
| 1600+ | 13 | 16 | 6 | 44.8% |
| 1700+ | 8 | 5 | 3 | 61.5% |

The thresholds overlap. Weighting each player equally gives 32.0% against 1600+ opponents. The apparent rebound above 1700 depends on three players. Record the official account rating separately when public play resumes.

Across 591 move decisions, of 812 visible opposing move uses, three were excluded for uncertain origin or execution and 239 were already known. Among the remaining 570 uses, 553 appeared in a saved possible set (97.0%), one appeared only in the separate move estimates, and 16 were absent. The set counts were 326/337 in wins and 227/233 in losses. A visible use can differ from the originally submitted order. Unexecuted choices, switches and targets are outside this count. A saved possible set need not have been sampled by search.

## What search actually considered

```sh
.venv/bin/python offline/audit_ladder_decisions.py --out runs/md_decisions.jsonl --limit 4 > runs/md_decisions_summary.json
.venv/bin/python offline/audit_ladder_decisions.py --out runs/md_decisions.jsonl > runs/md_decisions_summary.json
.venv/bin/python offline/check_v4_information_aliases.py
```

The first command limits new work. The second resumes eligible move decisions in both sessions. Schedule the full run separately from expensive match batches. Use a new journal when changing settings or source.

In both Turn 2 Encore losses (first session game 16, second session game 21), the reconstructed state and legal choices matched the saved fingerprints. Today's hidden-set estimates differed. Encore was legal in 10/10 simulated setups and missing from all searched replies in both examples. At Turn 7 of game 21, the observed Encore and Earth Power combination was covered in 10/10. In a win (first session game 2, Turn 2), Shadow Ball was covered in all eight setups where it was legal. The other slot was uncertain.

Estimated harm from omitting Encore changed sign across compatible targets. Regret measures the gap to the best tested alternative given a possible reply. It does not establish that the game was winnable. These four selected positions cannot estimate overall search coverage.

See the [network information audit](v4_information_audit.md) for examples of histories the model cannot distinguish.

## Matched evaluations

Verify the [frozen team inputs](md_evaluation_pools_20261211.md) before use. The builder writes ignored local files under data/selfplay.

```sh
.venv/bin/python tools/build_md_evaluation_pools.py --verify
.venv/bin/python offline/evaluate_md_waves.py \
  --candidates runs/rust_v4g_sd1/policy_wave_000{1,2,3,4}.pt \
  --baselines runs/rust_v4f_sd2_phase_d_v2/policy_wave_0004.pt runs/rust_v4g_m256_l6_regmd/policy_3000007.pt \
  --out runs/md_comparisons
```

This prints a plan only. Adding `--play` runs 1,536 games for the entire grid. Narrow the list to promising checkpoints after the separate screen. Use `--device cpu` without Apple graphics acceleration. The runner uses one game at a time, stores the schedule and input fingerprints, resumes completed legs and records failures separately. Use a distinct output directory for a changed experiment.

- **General** swaps the two policies between the same teams with the same random seeds. Score a win as 1, a tie as 0.5 and a loss as 0. Break out games by the style the candidate actually faced.
- **Ladder** keeps the opposing baseline fixed. Each model plays md_ladder_01 in the same seat against the same opponent. Report candidate minus baseline on that team. This is an offline test.
- Only complete pairs count. The approximate 95% intervals group repeated pairs by scheduled opponent. General mode also reuses teams in the other role, so its interval is exploratory. Per-style samples are small. Timing includes both seats of the baseline when it plays itself.
- The previous 150-pair comparison had a pair-score standard deviation of 0.314. With similar variation even 48 independent pairs would have roughly ±8.9 percentage points of uncertainty. More seeds reduce random battle noise but cannot remove bias from a narrow team selection.

Freeze one candidate, its settings, the number of repeats and the comparison rule before using `--manifest data/selfplay/md_evaluation_20261211/final_manifest.json --confirm-final`. Prefer a general score with a lower confidence bound above 50%, supporting results on the ladder team, no unexplained failures and acceptable clock use. Reserve fresh human opponents for a later independent check.

## Before further training

1. Measure how often costly replies are missing across wins and losses. Compare a proposed change against the current eight-choice search at matched time budgets. Track decisions that get worse too.
2. Test a public history input separately from changes to search. Maintain model size and compare against the unchanged reference. Check that hidden simulator state cannot change player inputs.
3. Only after the teacher improves, collect difficult positions from training sources. Keep evaluation pools and diagnostic ladder examples out of training. Start with a short experiment and repeat the matched comparison before scaling up.

## Completed champion comparison and reply experiment

The original 40-pair screens scored 53.75% for Wave 3 and 57.5% for Wave 2. The larger Wave 2 comparison on seed 4242 finished at 50.67% against v4f-sd2 Wave 4 (150 swapped pairs, 300 games, zero errors, approximate 95% interval 45.51% to 55.83%). Wave 2 won both games in 32 pairs, split 88 and lost both in 30. Keep the current champion. The result is in `runs/h2h/sd1_w0002_vs_v4fsd2_search.jsonl`.

### Reproduction

Run these from the repository root. The first command resumes the standard audit above. The second changes only how the opponent's initial move combinations are chosen. Each journal pins its own code and settings. Keep the journals separate. Both runs used one processor thread each, 10 possible setups per turn, up to eight actions per side, four random seeds, one additional simulated turn and 2,000 solver iterations.

```sh
.venv/bin/python offline/audit_ladder_decisions.py --out runs/md_decisions.jsonl > runs/md_decisions_summary.json
.venv/bin/python offline/audit_md_reply_selector.py --out runs/md_reply_trial.jsonl > runs/md_reply_trial_summary.json
.venv/bin/python offline/compare_md_replies.py runs/md_decisions.jsonl runs/md_reply_trial.jsonl > runs/md_reply_comparison.json
```

The baseline fetches up to 24 ranked pairs before diversifying them. The experiment scores the full masked pair pool, checks legality, keeps the two most probable legal pairs and maximizes the number of distinct moves represented per acting slot. It breaks ties by the original ranking. Different targets or Mega choices for the same move count once for diversity, but still matter during simulation. Switches can occupy a place by rank and get no extra credit. This tests both a larger candidate pool and a different selection rule together.

### What the data can establish

All 591 move decisions in 90 saved games used the reference checkpoint. The reconstructed board, legal actions and request boundaries matched throughout. The saved hidden-set estimates differed in all 591 reconstructions. The baseline's preferred action matched the recorded play on 410 turns. Treat this as a comparison of today's methods on historical positions. The original player can also sample an action other than its highest-ranked one.

The baseline preferred a different action from the network alone on 271 turns. Its mean squared probability error against the recorded game result was 0.1432 versus 0.1507 for the network alone (lower is better). These scores reuse outcomes across turns and reflect the recorded policy's games. They cannot show which alternative would have won.

A reply counts as covered if it appears in at least one searched setup where it was legal. A complete reply must match both slots together, including visible Mega use and switches. Targets remain unresolved. Unknown actions are excluded from complete replies. The earlier 812-use count came from a different parser for previously known and predicted moves. This analysis uses the replay supervision labels for the original acting slots.

A danger flag requires an omitted complete reply to score at least 0.20 worse for our preferred play than its worst tested opponent response, across **every** compatible target in that setup. The score runs from −1 to +1. A flag in one low-weight setup can disappear under another plausible set. The comparison also reports the stricter count across every scored setup. Neither count is a number of games lost.

### Results and decision

**Keep the current search.** Both runs completed all 591 decisions without errors or exclusions, using the same number of simulated replies in each of 5,768 matched setups. The experiment improved individual move coverage but displaced switches and move combinations.

| Observed action | Labeled | Legal in at least one setup | Current covered | Experiment covered | Gained | Lost |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Individual move | 809 | 786 | 762 | 785 | 23 | 0 |
| Status move (subset) | 198 | 196 | 183 | 195 | 12 | 0 |
| Encore (subset) | 5 | 5 | 2 | 5 | 3 | 0 |
| Switch | 65 | 58 | 46 | 43 | 0 | 3 |
| Complete reply | 393 | 368 | 324 | 321 | 4 | 7 |
| Complete reply in wins | 218 | 203 | 174 | 173 | 3 | 4 |
| Complete reply in losses | 175 | 165 | 150 | 148 | 1 | 3 |

The current search missed 44 legal complete replies. On 18 it considered both actions separately in the same setup. The experiment missed 47 and considered both separately on 33. It reduced cases with a missing component from 26 to 14. At the two highlighted Turn 2 positions, Encore alone went from 0/10 to 10/10 each. Neither method tested it together with Expanding Force in game 16 or Power Gem in game 21. Across all five Encore turns, only one complete combination was covered by either method and all five preferred plays stayed unchanged.

| Danger flag | Current | Experiment |
| --- | ---: | ---: |
| At least one setup, 368 scored turns | 8 | 10 |
| In wins, 203 scored turns | 5 | 4 |
| In losses, 165 scored turns | 3 | 6 |
| Every scored setup on a turn | 1 | 0 |
| Individual flagged setups out of 3,061 | 20 | 16 |

The experimental choice differed on 37 turns, of which 26 had scorable replies. Five scored higher and one lower across conservative target bounds after weighting compatible setups. The other 20 were unresolved. Across all 368 scored turns, the average change lay between −0.0142 and +0.0301 score units. This range reflects unresolved targets, not statistical confidence. We subtract opposing extremes when choices differ, normalize the original setup weights within each turn and give each turn equal weight. The simulated result is inconclusive.

Median search time was 1.87 versus 1.89 seconds. The 95th percentiles were 3.50 and 3.56 seconds. Both runs shared the machine, so these timings are descriptive. The historical live median was 1.30 seconds.

Next test whether preserving likely pairs and switches while replacing redundant target variants improves **complete** replies. Compare against this same baseline and measure displaced replies, danger flags and timing. Use new matched games before promotion. The reserved final teams were untouched.
