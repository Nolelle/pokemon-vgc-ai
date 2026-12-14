# V5 development plan for Regulation M-D

December 13, 2026 · Proposed experiments and release criteria

## Part I — The big picture

**Goal.** Build a player that can sustain an official Pokémon Showdown rating of 1700 or higher in closed-sheet Regulation M-D. Improve how often it wins per hour of training on our own hardware. Keep the existing champion available throughout.

**Strategy.** Alternate experiments on the Mac. First, find out how much stronger the existing player gets through more self-play on the M4 Pro. Second, teach a same-size challenger to use information the player actually observed. Compare them at equal experience and equal training time. Scale the winner. Only then decide how much search, distillation or additional hardware is worth paying for.

**What we borrow.** Shao’s mikumiku37 report gives us a useful experiment to copy on a smaller budget. Train against older versions of the player, reward the final battle outcome and measure the benefit of search separately. We will start from our trained champion to save time. Our additional question is whether giving the model a memory of earlier turns and feedback on its predictions lets it learn useful tactics in fewer games. The reported 330 million games describe the scale of that project. We can evaluate ours much earlier.

| Phase | Question | Deliverable | Decision |
|---|---|---|---|
| 0. Baseline | Can we trust the comparison? | Frozen player, data and evaluation schedule | Fix any mismatch before training |
| 1. Local compute | What can the Mac sustain? | Measured games per hour and memory use | Choose a stable configuration |
| 2. Continuous training | How far does v4 improve with more games? | A learning curve with no new search teaching | Establish the control for v5 |
| 3. Battle information | What did we learn, and what would a move change? | Public history, Speed estimates and a Tailwind benchmark | Verify mechanics and information boundaries |
| 4. V5 training | Can the model use that evidence to win? | Matched models with and without extra learning targets | Advance only reproducible gains |
| 5. Scale | What buys the most strength per hour? | Experience, model size and cost comparisons | Continue locally, redesign or price cloud time |
| 6. Search and teams | How much does each addition help the playing bot? | Paired results for search, distillation and team selection | Freeze one complete candidate |
| 7. Release | Does the gain transfer to unfamiliar opponents? | Independent confirmation, clock checks and official rating log | Promote, retain or roll back |

**Execution order.** Start with Phase 0. Use the existing v4 runs as timing references. Build Phase 3 and run the Phase 4 smoke comparison first. Benchmark the new path before scheduling longer controls. Keep long training jobs separate from timing trials on the same machine. Phases 5–7 depend on the results. If v4 keeps improving and v5 stalls, continue the stronger v4 recipe.

**First milestone.** Reproduce the champion on the Mac, measure a stable training speed, and make the same Speed evidence reach the simulator, model and replay checker. The first major spending decision comes after we have a local learning curve.

## Part II — Detailed execution

### 0. Establish the reference

Keep **v4f-sd2 Wave 4**, the 256-wide, six-layer transformer, with ten possible opponent setups, up to eight joint actions per side, four random outcomes per interaction and the current one-turn continuation. Use `md_ladder_01` for fixed-team comparisons. Keep the current behavior unchanged while candidates are experimental.

The [December 12 results](md_roadmap_20261212.md) set our starting point.

- None of four candidate searches cleared both screens in 768 games. Six draws reduced disagreements from 154 to 120 of 591 turns, but cost five net wins in the fixed-team screen.
- We were behind in knockouts by turn three in 20 of 32 losses and 2 of 58 wins. This tells us where to examine decisions. It does not prove that the leads or Speed estimates caused those losses.
- The first history models adjusted a final board summary. Neither size beat the champion convincingly. A separate predictor made better use of prior order. We will test whether that skill transfers into move choices.

**Work before starting a run**

1. Preserve the existing uncommitted code and local artifacts. Record the local reference with the source revision, untracked dependencies, patched Rust engine, Champions data, training manifests, checkpoint and file fingerprints. Exclude credentials, reserved teams and private replay logs. A clean Git checkout alone is insufficient today.
2. Verify the Showdown pin and build, then run the project’s mechanics, battle-state and legal-action readiness checks. Validate teams under `gen9championsvgc2026regmd`. Resolve any failure before training.
3. Separate training, development and final evaluation. Group teams by base roster. Keep both sides and every turn of one battle together. Treat the 90 recorded games and previously inspected evaluation sets as development evidence. Keep the 48 reserved teams sealed.
4. Record the exact starting weights, observation version, team sampler, random seeds, training settings, hardware and evaluation code. Reproduce a fixed set of public observations and legal choices across reloads. Compare numerical predictions within a declared tolerance.
5. Run identical players against each other with swapped seats and matched randomness. Investigate unexplained asymmetry, illegal orders, unfinished games or silent fallbacks before interpreting a result.

**Exit evidence.** A saved run manifest and a repeatable control match. Every subsequent result must identify the model, data and settings that produced it.

### 1. Benchmark the local hardware

Keep development, training and timing on the **M4 Pro Mac**. Defer the RTX 3060 and paid computing. Run one heavy workload at a time. Benchmark the public-event path separately because Python logging and encoding may dominate the new experiment.

Use the [existing trainer](../selfplay/train_rust_vec.py). Explicitly select the intended model version, dimensions and Apple Metal Performance Shaders (MPS) device. Verify that neural inference and updates actually run there. The trainer defaults alone do not identify the champion.

| Test | Procedure | What it isolates |
|---|---|---|
| Correctness | Load the reference, play 64 local games, save and resume an update | Model loading, legal masks and continuity |
| Simulator | Run the Rust engine with inexpensive actions at several CPU thread counts | Battle generation ceiling |
| Inference | Run the policy without updating weights | Observation preparation and move selection |
| Full training | Try 128, 256, 512 and 1,024 parallel battles, then 2,048 only with headroom | End-to-end throughput and memory |
| Sustained run | Repeat the two best settings after warm-up, then run the winner for at least 30 minutes | Thermal slowdown, memory growth and stability |

Hold the update size and training recipe fixed during the initial sweep. If the environment count exceeds the intended batch, first check how the trainer collects complete games. Record actual games and decisions per update. Change batch size or numerical precision in separate trials.

Report completed games per second, decisions per second, simulation and update time, peak memory, sustained utilization and errors. Choose the fastest stable setup with spare memory. If simulation dominates, optimize engine batching and data transfer first. If gradient updates dominate, test mixed precision against a full-precision reference.

**Time estimate.** Divide planned games by sustained games per second and then by 3,600. V4f completed 3 million games in 12.08 hours. Measure the new path before extrapolating that rate to v5.

### 2. Measure continuous self-play

Use **Proximal Policy Optimization (PPO)**, the reinforcement learning method that updates move probabilities from battle outcomes while limiting abrupt changes. Train against the current policy and a league of historical versions. Keep the final battle result as the reward. Avoid hand-written rewards for knockouts, Tailwind or other individual actions.

- **Control A.** Continue from the same champion weights used to initialize v5. Keep the existing observations and league settings. Exclude new search-distillation updates during the comparison. The starting checkpoint already contains past distillation.
- **Separate lineage test.** If we want to isolate the effect of prior distillation, start a second branch from an available pre-distillation checkpoint and compare equal additional budgets. A from-scratch replication is a separate, more expensive question.
- **League.** Record how frequently the trainer actually faces its current version, older snapshots and fixed opponents. Check performance against earlier versions for forgetting. Test a roughly half-current, half-historical mix only as an isolated change.
- **Checkpoints.** After the smoke run, inspect 100,000, 300,000, 1 million and 3 million additional games. Save model and optimizer state, league, schedule position and random state. Verify resume does not replay the opening schedule.
- **Measure.** Track paired wins against the frozen champion and previous milestones, performance by team style, accuracy of win estimates, diversity of actions and training time. Keep the same development opponents across checkpoints and use new random draws for confirmation.

**Decision.** Continue if the learning curve improves on both broad and fixed-team comparisons. If two successive milestones are flat, check training stability, opponent diversity, learning rate and measurement uncertainty before buying more games. If results are noisy, add independent matchups before changing the model.

### 3. Build the information layer

#### 3.1 Give every component the same public history

Use the [public-history contract](v5_history.md). The prototype adds 217 values to the 1,208-value board. Preserve prior moves, visible results, targets, order comparisons and weather age. Initially expose only the order fields under test. Attach each comparison to the relevant Pokémon before the transformer combines their information.

Use only observations available at the decision. Reset or invalidate comparisons when the actors or relevant conditions change. Keep the player's known team private to its own view. The simulator may know the true opponent, but the model must receive only evidence available to its seat. Require matching inputs across self-play, saved replays, live observation and simulated search branches. Current direct-state branches need additional event tracking.

#### 3.2 Connect Speed observations to beliefs

V4 already applies active Speed modifiers and tracks Tailwind duration. Its explicit opponent Speed estimate starts from base Speed plus 36. Search can separately reweight possible spreads from battle evidence. Connect these two sources and retain uncertainty.

1. Start with plausible legal Stat Point allocations, natures, items and abilities. Use the correct form and preserve anything revealed.
2. Evaluate action order under the conditions **when it happened**. Consider priority, ties, paralysis, stat changes, weather, Trick Room and effects that alter move order. Downweight inconsistent explanations only when the comparison supports it.
3. Carry forward a weighted range of plausible Speeds. Recompute effective Speed from that range as the field changes. Avoid doubling an already modified estimate.
4. Give the model the probability of moving first for each active pair, uncertainty and the context of the evidence. Test this against simply supplying the prior observed order. Never expose the actual hidden spread.

#### 3.3 Make Tailwind the first end-to-end check

In the verified example, Gengar had Speed 132, Excadrill actually had 154 and the model's initial estimate for Excadrill was 124. Observing Excadrill move first gives evidence that the estimate is low. The player still does not know the exact 154.

| Decision | Expected behavior |
|---|---|
| Before observing either move | Different hidden spreads with identical public observations produce identical inputs |
| After Excadrill acts first at equal priority | Update plausible Speed and the chance of acting first, preserving tie and modifier uncertainty |
| Whimsicott activates Tailwind before both attackers | Simulate Gengar at 264 for remaining actions this turn. Actions already taken stay resolved |
| Following turns | Show three, two and one remaining turns, then remove the multiplier |
| Opposing Tailwind, sand, paralysis, Trick Room or priority moves | Recalculate each case through the engine, including cases where Tailwind does not help |

Test whether the policy benefits from seeing the **change** in move-order probabilities if a legal action succeeds. Keep that hypothetical separate from the current board. Include interrupted or failed attempts. Compare using the same positions and random draws. Score the resulting battle decisions, including whether the bot unnecessarily sets Tailwind when it already moves first.

#### 3.4 Extend only after the first comparison

Next test move locks and previous failures, then item and ability uncertainty on switches, then weather, terrain, screens and damage ranges. Use the [information witnesses](v4_information_audit.md) and [switch probes](md_loss_probe_20261212.md) as regression checks. Derive mechanics from the pinned engine and Champions data. The most-common-ability experiment improved prediction but lost the playing comparison. Keep it experimental and test distributions before adopting a single guess.

### 4. Train v5 under controlled conditions

Keep the transformer at 256 internal dimensions and six layers. Start all versions from identical weights. Initialize new input connections to have zero effect, then verify matching initial outputs. Use the same training schedule, roster distribution, league and updates. Each PPO player generates its own battles as its choices diverge.

| Version | Information and objective | Comparison |
|---|---|---|
| A | V4 inputs and ordinary PPO | How much does more play help? |
| B | A plus observed order attached to active Pokémon | Does the evidence itself help? |
| C | B plus a training target for who acts first | Does direct feedback make the evidence useful? |

Keep matching architecture and prediction heads in all three versions, masking inputs and disabling extra losses as appropriate. A prediction target teaches the network a skill without changing the reward for winning.

**Pilot sequence**

1. Run 64 games to validate observation parity, action masks, model updates, saved checkpoints and resume. Confirm that new connections receive a learning signal.
2. Run 8,192 fresh games per version for each of three training seeds. This is 73,728 training games across the three versions. Use 1,024 separate development games for the first comparison. Treat the pilot as a learning and integration check.
3. Measure the probability error for observed order against both the masked control and a simple rule that repeats past order adjusted for Trick Room. Remove the evidence at evaluation time to measure whether it changes relevant decisions.
4. Check ordinary and interrupted turns separately. The current predictor needs two visible moves before the next request and misses some decisive knockouts. Validate any simulator-derived labels before adding them. Future actions are training targets only.
5. Confirm the selected design on at least 1,024 fresh games. Evaluate paired direct play against both A and the frozen champion. Keep extra seeds and the reserved team pool separate.

**Advance criteria.** Use the [detailed v5 pilot design](v5_next_run.md). Propose at least 0.01 lower mean squared probability error on prior-order cases versus A, with the paired 95% interval below zero. Check for regression without evidence. Score A and B with identical diagnostic predictors trained on their frozen representations when their extra heads are disabled. Require the lower bound of the direct win-rate interval above 50% against both controls before full search integration. If prediction improves but play stays flat, inspect which legal choices changed and why.

**Next independent experiments.** Test opponent joint-action prediction, then unrevealed moves, items and abilities. Learn from actual simulated actions with targets and switches where available. Keep uncertain replay labels masked. Compare each new target separately before combining them. An opponent prediction that improves accuracy while making play worse stays out of the champion.

### 5. Decide how much to scale

Advance the winning recipe through 1 million and 3 million additional games, then consider 10 million and 30 million. A 100-million-game run is conditional on continued gains. Use an existing checkpoint when it already satisfies the same recipe and schedule.

| Evidence | Next action |
|---|---|
| Small model is still improving consistently | Continue at the same size |
| Training improves but new matchups deteriorate | Improve league and team diversity |
| Progress stalls with stable optimization | Compare the current model with an approximately 8–12 million parameter version |
| Larger model wins at equal games but costs substantially more time | Compare at equal wall time and recheck search latency |
| Local hardware is the measured bottleneck and scaling still helps | Estimate cloud cost and ask for a spending decision |

For a cloud estimate, benchmark the same workload on the proposed hardware, include evaluation and storage costs, and calculate cost per million games. Set a hard spending cap before any rental. Additional computing power buys more trials. Competitive gains remain empirical.

### 6. Combine training, search and team selection

**Search.** Compare the same checkpoint playing directly, with one simulated turn, and with today's additional continuation. Hold shortlists, random draws and teams constant. Then compare ten versus sixteen plausible opponent setups at both equal configuration and equal time. Keep four draws as the default. Revisit extra draws only on uncertain positions if they improve matched outcomes within the clock.

**Search distillation.** This trains a network to imitate search's preferred actions and position estimates. Start two copies of the strongest continuous PPO checkpoint. Give one more PPO and the other a bounded distillation run. Report equal-time results, the number of games and the cost of generating teaching examples. Evaluate both with search on and off. Retain distillation only if the resulting playing system improves on fresh matchups.

**Teams and preview.** Keep the reference team for comparability. Separately shortlist several legal teams across styles, then select a small rotation using development games alone. Measure preview choices with identical opposing selections and random draws. Report the effects of team selection and model changes separately. Freeze the rotation before final evaluation.

### 7. Confirm strength and release safely

The thresholds below are proposed for the new candidate. The [existing promotion checker](md_promotion.md) is specific to six draws and must be adapted and verified before v5 uses a final schedule.

1. **Development screen.** Run 96 general games in swapped pairs plus 48 fixed-team pairs, or 192 games total. Require at least 54% general score, no fixed-team deficit and zero error attempts. A pass earns another comparison.
2. **Independent repeat.** Use fresh random streams and matchups. Check both outcomes and uncertainty by opponent and team. If results conflict, keep the champion.
3. **Clock and fidelity.** Run the candidate serially on recorded requests and in local end-to-end battles. Check preview, ordinary moves, forced switches, timer pressure and fallbacks. Proposed limits for the ten-second move tests are a 95th percentile of at most seven seconds and no overrun. Investigate any decision over eight seconds. Verify no hidden-information leaks.
4. **Reserved confirmation.** Freeze the model, behavior settings, roster selection, schedule and pass criteria. The proposed final schedule is 192 general games and 384 fixed-team games. Require a general 95% lower bound above 50%, a positive fixed-team difference and its lower bound above −5 percentage points. Group repeated games by matchup or opposing team. Retire the final set from future selection once inspected.
5. **Public evaluation.** After readiness and authorization, run a limited monitored session. Record official account rating separately from temporary in-battle values, along with opponent diversity, losses, latency and fallback counts. Pause on illegal choices, timer failures or state mismatches. Restore the frozen champion if needed.

We propose counting the goal as sustained when we finish three separate sessions at or above 1700 official Elo across at least 100 credited games in total. Report peaks and session-end ratings separately.

## Part III — First work queue

| Order | Machine | Work | Evidence to save |
|---|---|---|---|
| 1 | Mac | Package the reproducible reference and freeze data boundaries | File fingerprints, engine pin, control outputs |
| 2A | Mac | Verify Mac GPU access and measure throughput | Benchmark table, stable configuration and run-time estimate |
| 2B | Mac | Build public order and Tailwind fixtures plus the history-to-model path | Matched inputs, legal actions, predicted order and engine outcomes |
| 3 | Mac | Start the continuous PPO control and verify resume | First learning curve and frozen checkpoints |
| 4 | Mac | Run matched A/B/C pilots and analyze changed choices | One decision report per version with uncertainty and costs |
| 5 | Mac | Select the next investment | Scale a winner, revise one mechanism or retain v4 |

Every run should end with a short record of the hypothesis, settings, data boundaries, throughput, outcome, uncertainty, failure cases and next decision. Preserve negative results so an unchanged experiment is only repeated when there is a clear reason.
