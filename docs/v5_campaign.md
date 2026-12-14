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

## Commands

Run the data builder once after refreshing rated M-D replays. It writes a fixed snapshot. Rebuilding that file during a run changes the resume identity.

```sh
.venv/bin/python -m tools.v5_meta
.venv/bin/python -m selfplay.train_v5_campaign
```

Repeat only the training command to resume. Source and data hashes are checked. The latest optimizer state is saved every ten batches and at milestones. Policy snapshots at 256, 8,192 and each 10,000 games supply league opponents. Metrics, checkpoints and evaluation JSON files live under runs/v5_campaign. The initial smoke test in runs/v5_pilot uses the older pool and is excluded from the experiment.
