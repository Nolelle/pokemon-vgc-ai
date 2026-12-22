# V5 C continuation on December 18

## Decision rules

The original depth report selects eight layers for research only if it beats both six layers and the original parent on both seeds and the lower end of each pooled 95% interval exceeds 50%. Otherwise retain six layers. Each comparison uses the same 2,500 seat-swapped matchups per seed. Use the first training seed for the primary teacher comparison and repeat on the second seed with independent evaluation draws. Keep the final team pool unused. No automatic promotion.

For the teacher pilot use 128 games per seed, up to 1,024 labeled roots, two independent searches per root, four sampled worlds, four candidates, two simulation draws, 2,000 solver iterations and one turn. Evaluate 128 pairs per configuration per seed. The primary comparison is the student against continued proximal policy optimization with gameplay search off. Also compare both to the frozen parent and measure the benefit of turning on search for each. Use matching opponents, previews, teams, random seeds and swapped seats. A positive result on both training seeds with intervals excluding zero would justify a larger trial. Small or inconsistent differences remain inconclusive.

## Reproduction

The public runner uses the clean f25097f checkout and the same exact team and model hashes as the first 15 games. Command settings for those games were not saved. Preview timings support a shared direct preview for both V5 arms. The resumed blocks use explicit runner defaults for the unrecorded settings. Compare the full sample with the resumed sample separately. The account rating is shared across arms.

The old campaign's mechanics catalog and the new one differ only at the Showdown revision. Offline training uses the same Rust simulator. The resume adapter verifies the original byte digest after substituting that one reviewed field, verifies all other inputs and retains the parent identities. All three gate certificates come from the same clean commit as the run, checked against the current catalog. Only one coordinator should run at a time.

```sh
caffeinate -i .venv/bin/python -u -m selfplay.v5_depth_resume
caffeinate -i .venv/bin/python -u ladder/v5_blocks.py --repo ../pokemon-vgc-ai-worktrees/v5-live-block-1
.venv/bin/python -m offline.v5_ladder_analysis
.venv/bin/python -m offline.v5_ladder_summary
```

The depth report is in runs/v5c_depth/report.md. The ladder summary is in runs/v5_ladder_analysis/summary.md. The JSON outcome log, state bundles, traces and HTML replays are in runs/ladder-v5c-ab. The first 15 games have a separate review in [the original diagnostic report](v5_ladder_analysis.md).

## Completed depth and teacher results

All 400,000 depth continuation games and 30,000 paired evaluation games finished. Eight layers scored 49.25% against six (approximate 95% interval 48.46% to 50.04%) and 49.57% against the original model (48.75% to 50.39%). Six layers scored 49.52% against the original model (48.72% to 50.32%). Keep the six-layer architecture. Neither continuation earned promotion.

The two teacher pilots used six-layer continuations from seeds 12600000 and 12700000. Frozen copies are in runs/v5_teacher/frozen. Use the commands in [the teacher guide](v5_teacher.md) with the settings above, seeds 17260000 and 17360000 respectively, and separate output directories. Verified reports are in runs/v5_teacher/pilot126 and runs/v5_teacher/pilot127. Across 256 training games, the replay reproduced 5,113 pre-action observations exactly. Public search supplied 2,042 usable labels from 2,048 sampled positions. Training took roughly 1,059 seconds with search and 10 seconds for ordinary training in these runs. The comparison matches games and updates, with different computation costs.

Each entry below comes from 512 games against that seed's frozen six-layer model without search. Preview is fixed. The same teams, initial seeds and seat assignments are used across all six configurations. The model playing itself scores exactly 50% by construction.

| Training | Without gameplay search | With gameplay search |
|---|---:|---:|
| Frozen six-layer continuation | 50.00% | 68.36% |
| Continued proximal policy optimization | 49.80% | 66.02% |
| Search distillation | 50.78% | 67.19% |

For each contrast, concatenate the two verified results.rows arrays by cell in seed order and apply offline.v5_teacher_arena.difference using the common roster list. This groups the 256 paired draws by 231 distinct roster matchups. Intervals describe matchup uncertainty conditional on these two model seeds and the development pool.

- Turning on search for the frozen model gained 18.36 percentage points (approximate 95% interval +14.77 to +21.95).
- Distillation versus ordinary continuation gained 0.98 points without search (−0.94 to +2.89) and 1.17 with search (−1.59 to +3.93).
- With search, the student trailed the frozen model by 1.17 points (−3.47 to +1.12).

Both pilots passed independent verification with zero evaluation search fallbacks. The evidence supports using gameplay search in this offline setting. It does not justify promoting the student or scaling this recipe. The public comparison uses the original 1.5-million-game model, a different opponent population and a different search budget.

## Completed rated ladder comparison

All 285 remaining games finished. The 300 distinct games had 90 opposing accounts, 3,181 decisions and 900 saved replay, state and trace files. The log contains 270 played-out games, 29 forfeits and one V5 search win by opponent inactivity. All outcomes count. Median opponent ratings are similar across groups, but the shared account, repeated opponents, time and fixed block order limit causal conclusions. Separate model ratings cannot be recovered from a single account.

| Model | All games | Resumed games | Search overrides on move turns | Median move time |
|---|---:|---:|---:|---:|
| V4f-SD2 with search | 52/100 | 48/95 | 382/807 | 1.303 s |
| V5 C without search | 42/100 | 41/95 | — | 0.048 s |
| V5 C with search | 54/100 | 51/95 | 363/795 | 1.568 s |

The V5 search advantage was 12 percentage points over V5 alone (approximate 95% interval −2.6 to +26.9) and 2 over V4 search (−16.3 to +19.9). Resampling accounts together preserves correlations between repeated opponents. Both intervals include zero. Four clock-guard fallbacks occurred in one V5 search win while offline work was running. No other decisions fell back. The analysis uses the richer protocol to restore one missing called-move annotation after verifying the move sequence, and checks base species for form changes.

V5 search lost the first Pokémon outright in 31 of 46 losses and 20 of 54 wins. Search changed 154/364 move decisions in losses and 209/431 in wins. This describes associations. It cannot establish what the unplayed moves would have achieved. The Froslass and Sneasler lead won 26/32 with V5 search and 9/33 without, while Salamence and Sneasler won 10/31 with search and 17/33 without. Opponent matchups differ. Replay both choices on matched openings before changing preview behavior.

The frozen V5 opponent head was reconstructed from each public decision prefix. On 2,504 scorable occupied slots, its top class was correct 88.9% of the time, versus 90.1% for always predicting a move. It recognized 49/248 observed switches (19.8%), including 26/150 in losses and 23/98 in wins. Probabilities carried some information. Mean negative log likelihood, where lower is better, was 0.306 versus 0.324 for a frequency baseline excluding the current battle. We excluded 438 ambiguous slot labels and omitted clock-guard turns. These labels cover observed action classes, not exact submitted moves or targets.

Run `.venv/bin/python -m offline.v5_ladder_forecasts` to regenerate the forecast audit. Keep the incumbent for now. Test switch forecasting and search reply coverage on identical public positions before spending more on distillation.
