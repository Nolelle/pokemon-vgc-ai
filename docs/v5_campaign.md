# V5 training campaign

## Version names

The small history and coordination experiments belong to V4.x. Their original paths and checkpoint keys remain unchanged because the old trainers verify file fingerprints. Historical labels V5.0, V5.1, V5.2, V5.3 and V5.4 refer to the V4.x history pilot, context study, move correction, integrated study and coordination study respectively. The new V5 lives in `runs/v5_campaign`. Only this campaign uses the V5 name going forward.

## Inputs and training

We initialize from the same v4f-sd2 Wave 4 champion in both arms. V4 continues learning on the original 1,208-value board. V5 has 6,754,039 parameters including the 6,416,418-parameter board policy. A total of 1,449 values describe each turn from the acting player's perspective.

| Inputs | What they tell the model |
|---|---|
| Original board | Own team, public opponent information, moves, targets, matchup data, stat changes, field and team conditions |
| 217 history values | Last attempted and last eligible move, visible outcome, target, order evidence, action rank and weather age |
| 24 contextual comparisons | Observed order for active pairs under matching or alternate Tailwind and Trick Room conditions |

The V5 transformer receives semantic move embeddings and history on active Pokémon tokens before attention. Current-stint history clears on switch. Order evidence also reaches the move scores. Extra pathways start with zero influence, and first-batch choices must match. Both models learn team preview, legal conditional joint choices and position value from terminal outcomes with proximal policy optimization. V5 also learns order and opposing move/switch/pass predictions. Opposing actions are training labels only. The failed V4.x post-hoc reranker is excluded. No separate hidden-set or future-state prediction loss is enabled in this comparison.

## Team and opponent diversity

The training draw combines 40% historical weights, 40% square-root-transformed roster popularity with a three-day half-life and 20% equal roster weights. Public preview counts describe the downloaded rated sample. They are subject to upload bias. Newly disclosed team sheets have inferred Stat Points and undergo simulator and Showdown validation. The membership and weights stay fixed for both arms. Development, reserved and final rosters are excluded from the new training draw, which cannot undo prior exposure in the starting checkpoint.

Each arm trains on 1,000,000 games with matched team seeds and optimizer budgets. The schedule includes 400,136 current self-play games, 299,960 against the most recent snapshot, 199,936 against older snapshots and 99,968 against the original champion. While only one snapshot exists the historical and recent roles coincide. Frozen opponents use their own observations and alternate seats. Only learner rows train the model. The arms face their own histories, so this tests the overall system and does not isolate an individual input.

## Search and evaluation

Training and primary evaluations run without search. [Optional offline decision support](../offline/v5_decide.py) defaults to direct policy selection. For regular simultaneous turns, enabling search requires externally constructed public hypotheses. The root uses V5 history, while simulated replies, forced replacements and leaf values use the rich board alone. It solves a one-turn simultaneous game over up to eight candidates and 16 worlds. No live ladder defaults change.

At 8,192 games run a small wiring check. Every 100,000 games compare V5 against equally trained V4 and both against the champion in 1,024 games per comparison, increasing to 5,000 at 500,000 and 1,000,000. Each matchup swaps seats with fixed champion preview. Reports include raw results and approximate 95% intervals grouped by roster matchup. Intermediate checks are descriptive. A positive final lower bound against both controls warrants an independent training seed and then a separate, frozen full-bot evaluation on untouched teams before any promotion. Similar results at one seed do not establish equal strength. No automatic promotion.

## December 14 campaign

The rated archive grew from 9,850 to 20,675 games. Both arms use the same 1,048 teams and 901 unique rosters including 84 new validated sheets. Across 12,962 recent and 13,564 previous eligible team previews in adjacent three-day windows, Sneasler rose from 42.05% to 57.98% and Basculegion from 30.49% to 45.48%. The pool covers 207 observed roster compositions exactly. Weighting cannot create missing sets.

The initial run in runs/v5_campaign stopped on seed 12195213. One game had legal moves at turn 69 after 100 requests including replacements. No score was assigned. The replacement run starts from the original champion with the same seeds and identical meta.json under runs/v5_campaign_long. Both collectors and the evaluation arena allow 1,000 requests, retaining terminal-only scoring and the original first 100 arena draws. Do not pool results from these two runs.

## Commands

Run the data builder once after refreshing rated M-D replays. It writes a fixed snapshot. Rebuilding that file during a run changes the resume identity.

```sh
.venv/bin/python -m tools.v5_meta --out runs/v5_campaign_long/meta.json
.venv/bin/python -m selfplay.train_v5_campaign --root runs/v5_campaign_long
```

Repeat only the training command to resume when no existing trainer is active. Source and data hashes are checked. The latest optimizer state is saved every ten batches and at milestones. Policy snapshots at 256, 8,192 and each 10,000 games supply league opponents. Metrics, checkpoints and evaluation JSON files live under runs/v5_campaign_long. The initial smoke test in runs/v5_pilot uses the older pool and is excluded from the experiment.

## First 100,000 games per arm

Each model completed 3,928 optimizer steps. With champion preview and no search, each comparison used 512 seat-swapped pairs across 413 distinct roster matchups. The comparison uses one training seed.

| Evaluation | Score | Approximate 95% interval |
|---|---:|---:|
| V5 vs matched V4 | 414/1,024 (40.43%) | 37.82–43.04% |
| V5 vs champion | 463/1,024 (45.21%) | 42.62–47.81% |
| Matched V4 vs champion | 529/1,024 (51.66%) | 48.95–54.37% |

A separate draw of 512 pairs per comparison in `offline/v5_history_check.py` reproduced the regression against V4 (43.07%). Hiding the 217 history fields from the same V5 weights while preserving the 24 contextual comparisons gave the full model 42.09% against its masked copy (39.63–44.55%). The masked copy scored 47.46% against V4. Removing only the 24 comparisons gave the full version 49.90% against that copy. The 217 fields also include ordinary order evidence. Masking them cannot identify a single harmful field or establish how a model trained without them would do.

A CPU replay of the first 256-game training batch (seed 12195000, 4,881 decision rows) changed only the learning rate on history_proj, using identical rollout data and optimizer steps. Mean approximate policy divergence during the eight updates was 0.31818 at 0.0005, 0.00785 at 0.00005, 0.00607 at 0.00001 and 0.00597 with this projection frozen. This supports testing a lower rate for that projection in an independent matched run. It cannot establish improved game scores. Preserve the original campaign settings to track whether the deficit changes with experience.

Artifacts are eval_100000.json and history_check_100000.json under runs/v5_campaign_long. Repeat the diagnostic with `.venv/bin/python -m offline.v5_history_check --games 100000` from the same source revision.
