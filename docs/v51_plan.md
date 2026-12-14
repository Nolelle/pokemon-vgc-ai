# V5.1 Mac experiment

## Goal and decision

Test whether retaining the conditions of earlier actions and giving the player a direct route to that evidence improves choices. Keep V5-C at 8,192 games frozen. Leave the live champion, search and reserved teams untouched.

## Execution order

1. Track public comparisons separately by actor, Tailwind on each side and Trick Room. Discard ambiguous comparisons across transitions. Check both seats, a switch, and two otherwise identical Excadrill battles through Tailwind expiry. Include hypothetical Tailwind evidence as a separately identified scenario. A field change alone cannot reveal a hidden spread.
2. Collect 8,192 fresh games once from frozen C. Use the same actions, legal masks, terminal returns and pre-action observations for all fits. Compare matched small additions with history masked, with the previous order alone and with condition-specific order. Use clipped policy updates from the frozen player. Keep the existing transformer and value estimate fixed. This is a limited experiment in learning from the same experience.
3. Train three initializations. Fit the direct order prediction separately on training comparisons. Feed evidence to action scores as well. Require matching initial choices, no future observations, and a successful checkpoint reload. Inspect label coverage, probability error and sensitivity on 1,024 new development games. Report cases where evidence is absent separately.
4. Preselect the first contextual fit for paired direct play against the masked fit and champion. Swap players on identical teams and random streams. Report uncertainty by matchup. Compare other fits against their matched controls. Promotion requires independent confirmation, evidence of a real win-rate gain and search parity. Remain offline.
5. Prefer a context-aware path only if it helps on changing conditions. Treat a 0.01 drop in game-averaged squared probability error against the masked control as a useful prediction gain. Investigate regressions on missing evidence. Measure choice changes and wins separately.

## Result and decision

**Retain the tracker for further offline experiments. Keep v4f-sd2 Wave 4 in play.** The direct prediction adjustment cleared the 0.01 probability-error goal versus the masked control. The evidence for a benefit over simply taking the last comparison is inconclusive. The move adjustment did not show a repeatable win-rate gain.

### Implementation

[ContextOrder](../src/vgc/rl/context_order.py) retains the original 1,425 values and adds 24 signed observations. Each of the four active pairs gets six entries, covering the current field, own Tailwind on and own Tailwind off, each in both Trick Room conditions. A missing observation stays zero. The tracker discards comparisons across transitions and removes a departing Pokémon's observations. Equal base priority does not imply equal effective priority. This version does not separate weather, stat stages, speed-changing items, abilities, ties or paralysis into additional conditions.

The [collector](../selfplay/v51_data.py) used the 8,192-game C checkpoint with its old history input zeroed in every arm. Mac GPU collection produced 168,682 player requests in 8,192 fresh training games and a separate 1,024 development games. All fits used the same experience. The three seeds vary the small action network and minibatch order. They are not independent runs of the full transformer.

The [trainer](../selfplay/train_v51.py) calibrated two direct order weights using only observed training comparisons from seat one. This calibration is separate from the policy objective, so the two learning signals do not compete in the transformer. A [shared move scorer](../src/vgc/rl/context_head.py) combines each move's metadata and matchups with both actors' order estimates and observations. It starts at zero, adjusts move and target scores, and leaves switch and pass scores intact. We trained two passes with a clipped policy objective against the frozen actor's original probabilities. The small fits and paired evaluations ran locally on the CPU.

### Prediction and decisions

The [evaluation](../offline/evaluate_v51.py) used 2,476 visible comparisons with evidence in at least one representation across 789 development games. Both actors had to execute observable moves of equal base priority. This excludes interrupted actions and many knockouts. The error metric averages squared probability error within each game before averaging games. Lower is better.

| History input | Order accuracy | Game-averaged error | Choices changed by erasing history across seeds |
|---|---:|---:|---:|
| Masked | 82.6% | 0.1147 | 0, 0, 0 |
| Latest only | 88.9% | 0.0861 | 16, 20, 19 |
| Contextual | 89.5% | 0.0833 | 35, 29, 37 |

Context reduced error by 0.0314 compared with masked, with an approximate paired 95% interval of 0.0229 to 0.0400. Compared with latest only, the reduction was 0.0028 with an interval of −0.0005 to 0.0061. On the 397 comparisons with differing records, error was 0.1147 for context and 0.1286 for latest only, again inconclusive. On 6,062 comparisons without evidence the three predictions were identical.

Choice sensitivity uses 10,845 requests with at least one alternative and evidence for some active pair. We removed history from each fitted model and counted a change to either slot's top legal action while holding the sampled first action fixed for the second slot. A different choice need not be better. The earlier V5 study used different positions and a different behavior policy.

### Tailwind check

In the paired [Excadrill witness](../offline/verify_v51.py), the chance of Gengar moving first before turn two was 36.1% against fast Excadrill and 93.6% against slow Excadrill. Marking Tailwind active in a copy of the public board and looking up matching evidence produced 90.2% in both cases. This conditional estimate assumes successful activation. The simulator separately confirmed that Gengar moved first immediately in both battles. After expiry on turn six, the old inputs were identical. V5.1 recovered the earlier comparisons and assigned 47.5% versus 95.9%. The hypothetical probability diagnostic is not a planning module. The move scorer receives the separate scenario records, not a simulated future board.

### Paired direct battles

The [arena](../offline/arena_v51.py) fixed the champion's preview, swapped players on the same teams, and matched simulator seeds and action draws. These are policy-only games on development rosters. The self-match check reproduced identical logs in both legs. The initial schedule and repeat used different draws from the same development pool. The tables count games, including both legs. No ties occurred.

| Comparison | Wins–losses for first player | Score |
|---|---:|---:|
| Context vs masked, seeds 5101 / 5102 / 5103 | 253–259 / 257–255 / 256–256 | 49.4% / 50.2% / 50.0% |
| Latest vs masked, same seeds | 253–259 / 256–256 / 256–256 | 49.4% / 50.0% / 50.0% |
| Context vs latest, 5101 | 256–256 | 50.0% |
| Context vs champion, 5101 | 282–230 | 55.1% |
| Context vs champion, fresh repeat | 510–514 | 49.8% |
| Original V5-C vs champion, fresh repeat | 517–507 | 50.5% |
| Context vs original V5-C, fresh repeat | 499–525 | 48.7% |

The fresh champion comparison has an approximate matchup-clustered 95% interval of 47.1–52.6%. In the comparison with original V5-C, 471 of 512 pairs split, 14 favored context and 27 favored original. Treat that as a regression warning. With few non-split pairs the normal intervals in the raw files can be overly narrow or even degenerate. Do not promote based on them.

### Evidence and next experiment

Artifacts are in `runs/v51_mac/` with collection settings, batches, nine reloadable fits, `evaluation.json`, `tailwind.json`, and the joint-action outcomes in the arena and repeat JSON files. The repeat driver is archived as `verify_as_run.py` before a local variable rename for linting. All 72 focused tests passed. No live player, reserved pool, or paid hardware was used.

Next isolate whether the few moves that changed were actually better. Compare paired continuations from those positions, including failed or interrupted speed control, before training a larger model. A useful follow-up is to train on the value difference between alternative legal actions under sampled hidden setups. Keep the prediction and battle gates separate.
