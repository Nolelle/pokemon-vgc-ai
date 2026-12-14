# Next v5 run · public action order

**Train the model to predict which active Pokémon will act first. Then measure whether that changes the right decisions.** Start with the existing 256-wide, six-layer transformer. Keep the production player on v4f-sd2 Wave 4. The experiments so far support an action-order target. They do not establish a benefit from adding model capacity.

The [first 8,192-game comparison](v5_order_8192.md) is complete for one seed. It supersedes the next-step recommendation in the short pilot below.

## Why this target

The [December experiments](md_roadmap_20261212.md) found 20 of 32 losses already behind in knockouts by turn three. That is a symptom. One plausible cause is judging a trade incorrectly because the bot expects the wrong attacker to move first. Prior order was visible on 290 of 591 recorded turns under the equal-base-priority definition. Speed ties, modifiers and priority changes still matter.

The first v5 pilot adjusted only the final board summary. Removing all history from the trained 128-unit version changed a highest-probability slot action on just 43 of 19,126 self-play evaluation decisions. The 512-unit version changed 65. These counts condition the second slot on the original sampled first action, and include forced replacements. See [feature removal](../offline/md_history_effect.py). Information was available on 17,074 evaluation decisions, but most of it had little influence on the move scores.

A separate [prediction probe](../offline/md_order_probe.py) kept the v4 encoder frozen. It trained paired predictors on 69,643 observed same-base-priority move comparisons from self-play. Both saw the board and the two actors. Only one saw the pair's previous public order, separated by whether Trick Room was active. The first fit gave the following results.

| Observed comparisons | Count | Without order | With order |
| --- | ---: | ---: | ---: |
| Simulated evaluation | 8,064 | 87.3% | 88.2% |
| Simulated, prior order available for this pair | 2,185 | 87.6% | 90.5% |
| Recorded ladder | 520 | 79.4% | 82.1% |
| Recorded, prior order available for this pair | 97 | 80.4% | 89.7% |

Across three training seeds, the reduction in game-averaged squared probability error on the simulated prior-order subset was 0.018–0.019. On the recorded subset it was 0.030–0.040. Masking the evidence in the same trained predictor also increased error. The repeats use the same examples. Only 55 historical games contributed to the 97 comparisons, with repeated opponents. The comparison ends at the next request in both sources, excluding turns without a subsequent request. Both actions must execute and be visible to receive a label. Interrupted and lethal exchanges are underrepresented, so predictive accuracy cannot establish a competitive gain.

A simple check repeats the previous relative order for the current Trick Room state, or reverses the other state's order if that is all we have. It scored 1,933/2,185 (88.5%) in simulation and 86/97 (88.7%) in recorded games. The first learned probe was just one event ahead of this check on the historical subset. The robust finding is that order carries information. The added benefit of a learned predictor over directly supplying that evidence is still open.

## Lock the next experiment before training

1. **Data.** Use the local weighted Regulation M-D manifest for generation. It has 982 training entries and 137 evaluation entries after grouping by base roster, representing 852 and 123 unique rosters. Generate fresh seeds and keep each battle, both seats and all cutoffs in one partition. The earlier 1,024-game set and 90 ladder games are now development data. Keep the 48 reserved teams out of all model work. Record counts of repeated opponents, shared sets and opening situations. The 9,850-replay ability prior already includes 154 open team sheets. It cannot provide an independent final test.
2. **Representation.** Feed the same public observation into every model. Attach the prior comparisons to the two relevant active Pokémon before the transformer, preserving which actor and opponent were involved. Reset a comparison when either leaves. Account for field state, changing priority, action denial and switches. Keep the [public-history witnesses](v5_history.md) and introduce no access to private opponent Speed or items. Require identical initial action and value outputs with new connections zeroed.
3. **Matching.** Compare three equal-size versions with the same optimizer, sampling, initialization, turn budget and number of updates. A masks history. B adds prior action order. C uses the same history as B and a second learning objective to predict the next pair's order. Keep the extra prediction head in all three, disabling its training loss in A and B. Use the same underlying v4 weights. Keep opponent ability estimates fixed across arms. Defer the other history fields to separate experiments.
4. **Labels.** From each pre-action cutoff, collect the next public move of each active slot. Mask comparisons after a switch, skip, called move, ambiguous event or unequal base priority. Retain terminal transitions and interrupted actions separately. For simulated battles, save the resolved action order before damage where the engine provides it, including actions interrupted by a knockout. Validate this new target against observable comparisons and ties before using it. Never give future action identifiers or simulation internals to the policy.
5. **Run size.** First verify 64 games end to end. Then use a fresh 8,192-game batch with a 1,024-game development comparison and three initialization seeds. If the policy still ignores the signal, inspect gradient flow into the active tokens and competing losses before scaling. Use a fresh confirmation set of at least 1,024 games for the selected design. These budgets are proposed starting points.
6. **Pass criteria.** Require zero visibility, legality and checkpoint failures. On the fresh prior-order subset, require at least 0.01 lower game-averaged squared probability error than A, with a paired 95% interval below zero for candidate minus A. Check the no-order subset separately for regression. For the competitive test, use matched direct games against both A and the champion, with uncertainty grouped by matchup. Require the lower bound above 50% against both before investing in full search integration. Preselect one candidate before confirmation. An inconclusive result keeps the champion.
7. **Deployment.** Pass public events through every simulated branch and compare the training, live and search observations at matched cutoffs. Direct-state search currently runs without event history. A public age correction for weather alone is insufficient. After parity, run the paired search comparison, independent repeat, reserved confirmation and serial clock checks. The current [promotion checker](md_promotion.md) accepts only the six-draw experiment. Freeze a separate v5 identity and plan before any reserved game. Verify the official public rating separately after readiness.

## Reproduce the evidence

Run these from the repository root after the paired training in the [experiment log](md_roadmap_20261212.md). The order probe trains only the small diagnostic predictors.

```sh
.venv/bin/python -m offline.md_history_effect
.venv/bin/python -m offline.md_order_probe
```

The reports are `runs/roadmap_dec12/history_effect.json` and `runs/roadmap_dec12/order_probe.json`. The larger three-seed comparison remains planned.

## Mac pilot on December 13, 2026

The first transformer integration check is complete. Keep v4f-sd2 Wave 4 in production. The earlier schedule above describes the larger experiment. This smaller run checks whether the connection works.

- The three arms each played 512 games from the same starting weights with training seed 12131000, 64 games per batch and 32 optimizer steps. The new path uses fresh self-play against itself, the existing clipped terminal-reward loss, and no league or search teacher. C adds 0.1 times mean binary cross-entropy over eligible pairs. Both seats contribute labels. Only publicly executed moves at equal base priority count, including visible terminal events. A knockout before the second move still prevents a label.
- All arms started with 1,181 decisions and 1,078 seat-level labels in the first batch. C successfully resumed from 64 games. Each checkpoint was reloaded and predictions compared. A preliminary run under runs/v5_mac_smoke was discarded after a source hash changed during formatting.
- On the M4 Pro, rollout plus update rates were 31.1, 30.6 and 28.5 games per second for A, B and C. These short samples exclude startup, checkpoint checks and evaluation. The older vectorized training speed is a poor estimate for this experiment.
- The shared development set used 1,024 fresh games from the champion with seed 12139000. Of 19,191 decisions, 11,312 contained prior order. Removing history changed a highest-scoring legal slot action on 0, 1 and 2 decisions respectively. The second slot is conditional on the originally sampled first action. This is sensitivity on shared positions, not a competitive match.
- The Tailwind fixture verified that Gengar moved after Excadrill on turn one, before it on turns two through five and after it again on turn six. The fixture checks the engine, public inputs and visible clock. The policy has yet to demonstrate that it chooses Tailwind well.
- One additional 64-game diagnostic per challenger used training rosters and seed 12138000. On 268 eligible C decisions, the weighted prediction gradient into the two order columns had norm 0.00001675 versus 0.000616 for policy and value combined, about 2.7%. Both were nonzero and their cosine similarity was +0.66. This one subset suggests weak direct feedback at this layer. It does not establish what loss weight is best.

**Next decision.** Preserve these short checkpoints. Measure the relative learning signals across further batches and compare the first 8,192-game seed before committing to a three-seed scale-up. Keep the loss weight fixed in that comparison. Score both prediction and choice sensitivity on fresh development examples. Keep reserved teams sealed. If the effect stays small, isolate the order input projection and test its scale separately.

From the repository root, the completed checks used the following commands. Choose a separate output directory with --out for a new run and pass it as --root to the effect check. The gradient diagnostic targets the saved short checkpoints.

```sh
.venv/bin/python -m selfplay.train_order_policy --arm C --games 64
.venv/bin/python -m selfplay.train_order_policy --arm C --games 512 --resume
.venv/bin/python -m selfplay.train_order_policy --arm A --games 512
.venv/bin/python -m selfplay.train_order_policy --arm B --games 512
.venv/bin/python -m offline.check_order_effect
.venv/bin/python -m offline.check_order_gradients
```

Outputs are in `runs/v5_order/`, including per-arm settings, metrics and optimizer checkpoints, `effect_12131000_512_12139000.json` and `gradient_12138000.json`.
