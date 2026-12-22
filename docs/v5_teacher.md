# V5 C public-search distillation pilot

The pilot asks whether the selected V5 C policy can learn from fog-safe lookahead and whether that learning improves battle score when lookahead is switched on or off. The training control is an ordinary continuation of Proximal Policy Optimization (PPO) from the same checkpoint. Both arms use the same starting trajectories and number of optimizer updates. Computation and number of teaching decisions differ, so this is an exploratory matched-game and matched-update experiment.

## Run locally

Choose the six- or eight-layer C checkpoint using the depth experiment's results. Freeze the chosen `latest.pt` before starting this experiment. The loader preserves C's 0.1 history-move scale and recreates the depth trainer's optimizer parameter groups. If the source contains optimizer state, both arms receive independent copies of its Adam moments.

```sh
.venv/bin/python -m selfplay.v5_teacher \
  --checkpoint runs/v5c_depth/12600000/6/latest.pt \
  --out runs/v5_teacher/pilot \
  --train-games 16 --max-roots 64 --teacher-repeats 2 \
  --eval-pairs 8 --worlds 4 --actions 4 --seeds 2 --rollout-turns 1

.venv/bin/python -m offline.v5_teacher_report runs/v5_teacher/pilot
```

Use `--dry-run` to verify the gates, checkpoint, roster split and experiment plan before writing output. The pilot runs on the CPU, passes through the existing mechanics, battle-state and action readiness checks, and refuses to overwrite an existing output directory. An interrupted run can be repeated with a new output directory and the same input and seed. The default bounds cover 128 teacher search calls and 96 evaluation games across six cells. Evaluation games stop with an error if they exceed 1,000 unresolved requests. Width and repetition parameters are bounded by the command line for cost control. All games run in local replica battles.

## How training is matched

1. Collect a single usual V5.3 PPO self-play batch using the frozen parent. Both seats contribute decisions and team-preview orders as usual.
2. Reconstruct that batch's team draws and simulator seeds, then replay its exact preview and joint battle orders in local `DirectBattle` player views. Compare every 1,449-float pre-action observation and final outcome with the original trajectory. A mismatch aborts the run.
3. Sample up to `--max-roots` simultaneous decisions uniformly before searching. At each sampled root, use `V5RustExactMirror` and the corresponding seat's `BattleMemory` and `ContextOrder`. All hypothetical opponents come from public evidence and the set priors. The search entry point removes the true simulator root from the view during world reconstruction. The true battle provides only the original seat's own observation and legal-choice mapping for the label. The actual turn is submitted only after its labels have been generated.
4. Run the existing regularized Rust matrix search repeatedly with independently seeded future draws. Translate every nonzero action probability back to a legal own-seat choice using exact semantic signatures. Skip a root on cancellation, incomplete mapping or a search fallback. Keep the full averaged sparse joint distribution and its mean value. Weight each root by the probability mass common to all search repeats, between zero and one. This weights repeat stability, which is limited evidence about whether the preferred action is correct.
5. Train the control using the usual PPO objective on the collected trajectories. Train the student using weighted soft-target cross entropy for the legal autoregressive joint policy and a half-weighted binary cross entropy for the search value. Search values include regularization and model evaluation; they are estimates. Each arm takes eight optimizer updates. The student receives turn-search supervision only.

The student and control checkpoints use the live loader's V5 format, preserving the selected depth and history projection. The pilot records their exact file hashes and reloads them before evaluation.

## Evaluation and evidence

Evaluate the unchanged parent, PPO control and student separately, each with turn search off and on. The opponent always uses the frozen parent policy. Use the same expanded development roster matchup, simulator seed and fixed parent preview in both seat-swapped legs and all six cells. The raw arm chooses the highest-probability legal joint pair; the search arm uses the existing live search-mixture selection rule at regular move requests. Forced replacements use the raw legal policy across all arms. Public-search mapping failures fall back to the legal raw action and are counted explicitly. A nonterminal battle or an illegal submitted choice aborts evaluation. No final holdout teams are included. The 48 expanded rosters and the 901 training rosters are disjoint.

The run writes `plan.json`, `trajectory.pt`, `teacher.pt`, `control.pt`, `student.pt`, `training.json` and `evaluation.json`. The complete PPO trajectory is an audit artifact. The student's separate teacher dataset contains only its pre-action seat observations, legal joint probabilities, public-search trial values, confidence weights and provenance for the sampled roots. After training, the independent report rechecks the source and artifact hashes, pool and schedule hashes, trajectory/teacher observation equality, weight and target arithmetic, legal masks, checkpoint identity, action fingerprint and the six-cell pairing. It recomputes win points and approximate matchup-clustered confidence intervals from the original game winners. Search fallback and wall-time costs are reported.

The comparison uses equal games and optimizer updates, and records the extra cost of search. The time measurements support a future equal-wall-time comparison using longer PPO continuation. A larger experiment should use independent training seeds and fresh roster matchups, and should require an improvement over both the untouched parent and the PPO control on policy-only battles. Tiny score differences and broad intervals should not determine promotion. A positive result with search enabled should also improve on the already searched parent before adopting a new playing system.

## Local plumbing check

A six-layer depth checkpoint copy at 96,000 continuation games was used for an intentionally tiny end-to-end check. Eight self-play games yielded 154 decisions. All were replayed exactly. All 24 sampled teacher roots mapped, with 48 successful teacher search calls and a combined agreement weight of 19.26. Both arms completed eight updates, and all six evaluation cells completed two games each with 39 successful search decisions and zero mapping fallbacks. The input stayed unchanged. The report independently validated the saved evidence. The smoke settings used one world, two actions, one future draw and one-turn search, and the resulting scores have insufficient sample size for competitive inference. The production pilot uses independent repeated draws, broader worlds and additional rollouts.

A second smoke used the default four worlds, four actions, two future draws and one rollout turn. The same 154 observations replayed exactly and all 24 roots mapped after 48 teacher calls. The combined agreement weight was 16.80. All six evaluation cells completed with 48 search requests and zero fallbacks. Its verified report is in `runs/v5_teacher/smoke_default_search/report.md`. The student took about 11.2 seconds including search, compared with 1.1 seconds for the PPO control on that batch.
