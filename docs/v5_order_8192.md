# V5 move-order investigation on the M4 Pro

## Decision

Keep v4f-sd2 Wave 4 as the playing model. Test a direct connection for move-order evidence that retains the conditions under which the evidence was observed. Preserve a control with exactly the same training budget. A stronger prediction alone does not establish more battle wins.

## What we tested

Each player started from the same champion, with the same optimizer, team sampler and training seed 12131000. A masks move order. B feeds each active pair’s public order into the transformer. C does the same and trains a second output to predict which member of the pair acts first. This additional loss has a weight of 0.1. The main learning signal comes from the final battle result. Each player generates its own self-play games, so battle trajectories can diverge even with the same seeds.

An initial continuation of C stopped after 5,120 games. On a Revival Blessing request, the engine allowed both actors to pass, while the collector's inferred minimum switch count left no legal second action after a first pass. The corrected collector builds the conditional masks for forced replacements from complete engine choices. It rejects unrepresentable choices. The exact failing batch completed on replay. We set aside the first attempt under `before_fix/` and restarted **every** version from the original champion. The comparison below uses the corrected 512-game checkpoint and its continuation to 8,192 per arm. The earlier pilot files remain intact.

## Did training longer change the decisions?

The Mac GPU completed 8,192 games and 512 optimizer steps per version. The measured collection and update rates were 39.0, 38.4 and 38.1 games per second for A, B and C. These exclude checkpoint verification, startup and evaluation.

A common set of 1,024 fresh development games from the starting champion gave 18,968 decisions. Of 11,065 with visible prior order, 1,065 had no alternative legal choice. The remaining 10,000 positions were scored twice per model, once normally and once with history erased. A change means at least one slot's highest-scoring legal action changed. The second slot used the same sampled first action in both passes.

| Version | Changed at 512 games | Changed at 8,192 games | Mean probability mass moved at 8,192 |
|---|---:|---:|---:|
| A · masked control | 0 | 0 | 0 |
| B · order | 1 | 3 | 0.0353 percentage points |
| C · order and prediction | 0 | 2 | 0.0155 percentage points |

The final column averages the larger of the two slots’ total variation distances. All five changes were close calls, with a gap at most 0.1 between the two best masked action scores in at least one slot. B had 454 such decisions and C had 477. This is one training seed. Counts of changed moves reveal dependence on history and do not rank the players by strength.

## Fair comparison of the learned representations

The original predictor is trained only in C. To compare all three encoders, freeze them and train identical small predictors from the same initialization on 8,706 labeled examples from 1,024 archived training games. Lower game-averaged squared probability error is better.

| Frozen representation | Error with prior order | Error without prior order |
|---|---:|---:|
| A | 0.1047 | 0.1093 |
| B | 0.1072 | 0.1102 |
| C | 0.1024 | 0.1076 |
| C with order supplied directly to this predictor | 0.0908 | 0.1074 |

Neither B nor C reached the planned 0.01 improvement over A on the prior-order subset. C improved by 0.0022. Supplying the previous order directly to a diagnostic predictor on C reduced its error by another 0.0117, with an approximate paired 95% interval of 0.0093–0.0140. This is a separate diagnostic from adjusting C's original prediction below.

## Why the signal is weak

**The information is small when it reaches the transformer.** The first pair layer combines 512 learned actor coordinates, two move-order values and one Trick Room flag. Its output projection starts at zero to preserve the champion. At 8,192 games in C, removing prior order changed the first layer's output by about 1.55% of its typical magnitude. After projection the order contribution was only 0.58% of the pair adjustment. The whole adjustment was itself just 0.54% of the underlying actor representation. These are ratios of root mean square magnitudes on pairs with evidence, measured in both directions. They describe this run and do not prove that dimensionality alone caused the effect.

**The auxiliary training signal reaches the input.** On eight new training batches at each checkpoint, we measured the gradients of the two objectives with respect to the order columns of the first pair layer. The median ratio of weighted prediction gradient to main gradient rose from 1.7% to 3.6%. At 8,192 games the range was 2.3–6.6%. The signals pointed partly against each other in four of eight samples. These are local measurements before gradient clipping and optimizer scaling. They do not prescribe a new loss weight.

**The predictor learned to rely on the board.** On 2,418 equal-base-priority move comparisons with prior evidence in 813 fresh games, C reached 82.67% accuracy. It achieved the same accuracy with the order history erased. The mean absolute change in its predicted probability was only 0.007 percentage points. Accuracy is conditional on both actions being observable. Interrupted moves and knockouts that prevent the other action are underrepresented.

**A direct test recovered useful information.** Freeze C and add two adjustable weights to its move-order score. One uses the last comparison in the current Trick Room condition. The other uses the opposite condition. Fit only those weights on 1,024 archived training games, separately from development. Without prior evidence the adjustment is exactly zero.

| Predictor on the 2,418 comparisons | Correct | Game-averaged squared probability error ↓ |
|---|---:|---:|
| C | 82.67% | 0.1227 |
| Repeat previous order or reverse for Trick Room | 88.38% | 0.1128 |
| C plus the two direct weights | 88.50% | 0.0867 |

The direct adjustment reduced game-averaged error by 0.0361 relative to C. The approximate paired 95% interval for the reduction was 0.0279–0.0443 across games. It barely beat simple repetition on accuracy. Its more useful distinction was better probability estimates. This diagnostic does not change the player's actions. The interval does not include uncertainty across training seeds or repeated team matchups.

## The Gengar and Excadrill example

We ran the same public scenario twice, once with a fast Excadrill and once with a slow one. The policy receives only information visible before each decision. These predictions do not condition on a planned partner move.

| Moment | Fast Excadrill | Slow Excadrill |
|---|---|---|
| Turn 1, before any evidence | Excadrill moves first | Gengar moves first |
| Turn 2, C's chance of Gengar acting first before choosing Tailwind | 74.19% | 74.21% |
| Same moment with direct weights | 41.04% | 92.24% |
| Whimsicott sets Tailwind on turn 2 | Gengar moves first immediately | Gengar moves first immediately |
| Turns 3–5 | Gengar moves first | Gengar moves first |
| Turn 6, Tailwind expired | Excadrill moves first | Gengar moves first |

The entire 1,425-value observation was identical in both battles at turn 6. The tracker keeps the latest comparison for the pair under each Trick Room condition. An observation under Tailwind replaced the earlier unboosted one. C predicted 82.19% for Gengar in both cases. The direct shortcut raised both to 95.01%, which made the fast case worse. No amount of training on these identical inputs can distinguish the two histories.

Separately, in 1,024 archived development games, we checked previous comparisons recorded under the current Trick Room state, excluding ambiguous comparisons where Tailwind changed between the two observed moves. Repeating the previous order was correct on 1,618/1,785 (90.6%) when the sides with Tailwind matched the current board and 97/153 (63.4%) when they differed. C's direct adjustment improved prediction from 1,468 to 1,608 correct in the matched group. In the changed group both achieved 128/153. Only nine changed cases retained an older comparison in the current conditions. This is a concrete failure mode with limited evidence about its total cost.

## Next experiment

1. Preserve observations with the **effective Speed conditions when each actor moved**. Start with Tailwind and Trick Room, then account for stat changes, weather, items, abilities, priority, switches and ties. Keep unknown opponent facts uncertain. Verify the paired expiry fixture retains the earlier evidence.
2. Compare the current connection against a separate pair-specific input to the action scorer and order predictor. Keep conditions, optimizer, opponent pool and game count matched. A shortcut to the prediction output alone may leave the player unchanged.
3. Check missing-history cases, changed field conditions and calibration on fresh games. Use multiple training seeds and paired head-to-head battles before considering promotion.

## Evidence and reproduction

The run directory is `runs/v5_order_8192/`. Each version has a `12131000/` folder with settings, metrics and a reloadable checkpoint. Short controls are under `short/`. The evaluation manifest records sixteen batches of 64 battles from seed 12140000. Training rosters and development rosters were grouped separately. Reserved teams were untouched. The corrected rollout and 63 focused tests passed. No ladder games or direct competitive matches were played.

- [Rollout collector](../selfplay/order_rollouts.py) and [trainer](../selfplay/train_order_policy.py) produced the checkpoints. For each arm run 512 games first, save a copy, then resume to 8,192 with identical settings.
- [Sensitivity and gradient checks](../offline/order_diagnosis.py) generated the development set and measured each checkpoint. [Pair projection trace](../offline/order_path.py) measures the order signal.
- [Frozen predictors](../offline/order_readout.py), [direct adjustment](../offline/order_skip_probe.py), [paired Tailwind witness](../offline/order_tailwind_witness.py) and [archived battle audit](../offline/order_tailwind_audit.py) provide the remaining comparisons.
