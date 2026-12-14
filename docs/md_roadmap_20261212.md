# December 12 decision experiments

The target is a sustained official Showdown rating above 1700. Local games measure a candidate against the frozen reference under controlled conditions. They do not establish a public rating.

## Recommendation

**Keep v4f-sd2 Wave 4 with four simulation draws and the current search.** None of the four candidates cleared both the varied-team and fixed-team screens. The next proposed model experiment is [predicting action order from public history](v5_next_run.md). The reserved teams and public ladder were not used.

| Change tested separately | General wins / 96 | Ladder team candidate / 48 | Same team reference / 48 | Extra wins / losses | Fixed-team difference and approximate 95% interval |
| --- | ---: | ---: | ---: | ---: | --- |
| Six simulation draws | 52 | 28 | 33 | 2 / 7 | −10.4 points (−22.4 to +1.6) |
| Longer opening search | 50 | 32 | 34 | 3 / 5 | −4.2 points (−15.8 to +7.4) |
| Adjusted position evaluation | 51 | 26 | 27 | 4 / 5 | −2.1 points (−14.4 to +10.3) |
| Most common legal ability | 47 | 30 | 32 | 3 / 5 | −4.2 points (−15.8 to +7.4) |

All 768 local games completed without errors or draws. Each row used a separate seed and schedule, so compare each candidate with its own reference. The fixed-team column gives results against the same 48 opponents. Extra wins and losses count pairs in which changing only our player changed the winner. Every interval includes zero. These results leave small gains and losses unresolved. Six draws passed the initial general threshold by one game but failed the fixed-team requirement. The [screen report](../runs/roadmap_dec12/six_screen.json) rejected it before confirmation.

The general-game 95th percentile of candidate move time was 5.70 seconds for six draws, 6.11 for longer openings, 3.88 for adjusted evaluation and 3.55 for ability estimation. The arenas ran concurrently without a live deadline. The longest timed move across the four challengers took 7.96 seconds. All candidates used the same frozen weights except for the evaluation-only correction to nonterminal leaves.

## Decision rules set before completion

Keep v4f-sd2 Wave 4 and default search as reference. All new behavior is offline. Reuse the 48 expanded teams for development. The separate 48-team final pool stays sealed until independent confirmation. An incomplete or failed comparison cannot promote a candidate.

1. Compare six versus four simulation draws per interaction. Keep ten opponent setups and the two existing shortlists. See the [promotion protocol](md_promotion.md) for complete screening and confirmation criteria.
2. Compare the [90 recorded games](md_loss_analysis_20261212.md) by outcome, then within player and opposing roster. Diagnose specific predicted errors using matched wins and counterfactuals. Observing an early deficit alone cannot identify which choice caused it.
3. Keep v4's transformer frozen. Add the [217 public features](v5_history.md) to an adapter, a small trainable network that adjusts the board summary before the move and value heads. Compare against an equally sized adapter with history masked. Test 128 and 512 hidden units separately. An improvement in outcome prediction alone cannot justify deploying a policy. Require a positive lower 95% bound against both controls in policy games before considering integration with search. Changing adapter width tests only the added component.
4. Measure the effect of one extra simulated continuation turn until either side has suffered a knockout. Compare with default search at four draws. Use the same directional screen as phase 1. Separately compare five versus three simulated turns during team preview on the ladder team. Hold the opponent's selected four and both continuation policies fixed.
5. Verify pairing, errors, timing and provenance. Run independent confirmation only for a passing candidate. Retain the live player unless all applicable checks, including a serial deployment clock trial, pass.

## Reproduction

Run from the repository root. Outputs below refer to the local ignored folder `runs/roadmap_dec12`. The paired arenas resume from a matching settings file. Training and direct evaluations require fresh output directories.

```sh
R=runs/roadmap_dec12
.venv/bin/python offline/arena_md_width.py --variant-name six_draws --own-limit 0 --opp-limit 0 --candidate-seeds 6 --seeds 4 --out "$R/six" --modes general ladder --seed 121203 --play
.venv/bin/python -m offline.arena_md_opening --variant opening --out "$R/depth" --seed 121206 --play
.venv/bin/python -m offline.md_preview_horizon
.venv/bin/python offline/check_v5_history.py
.venv/bin/python -m selfplay.v5_rollouts
for n in 128 512; do
  D="$R/v5_$n"
  .venv/bin/python -m selfplay.train_v5_adapter --hidden "$n" --out "$D"
  .venv/bin/python -m offline.arena_v5_direct --a "$D/history.pt" --b "$D/history.pt" --out "$D/aa" --repeats 2
  .venv/bin/python -m offline.arena_v5_direct --a "$D/history.pt" --b "$D/control.pt" --out "$D/ab"
  .venv/bin/python -m offline.arena_v5_direct --a "$D/history.pt" --out "$D/v4"
done
.venv/bin/python -m offline.arena_v5_direct --a "$R/v5_512/history.pt" --b "$R/v5_128/history.pt" --out "$R/capacity"
.venv/bin/python offline/md_promotion.py report-screen
```

## Interpretation

Self-play uses the weighted v4g manifest, split by the six base species. Both sides play the frozen, sampled v4 policy. Only each seat's own rich observation and visible events up to the decision reach the model. A terminal win scores +1, a loss −1 and a draw 0. The adapter starts with zero effect. Two passes over the same decisions optimize a clipped probability-ratio objective and binary outcome loss. The trainer checks the original action likelihoods and values, then reloads each saved adapter. The evaluation rosters were separated for this update only. The underlying v4 models can have seen them before.

The direct arena samples both move slots conditioned on legality, using identical team previews and matched battle and action randomness. Both legs swap policies while keeping seat and team fixed. Intervals group repetitions into 24 non-overlapping team matchups. These tests can miss small gains. They reuse development teams and are correlated. The preview study uses 64 paired continuations whenever the selection differs. Unchanged choices have an exact zero difference. Neither policy-only comparison uses the full turn search.

The direct-state search simulator normally runs without event logs. The v5 adapter requires a public observation and actual history. Do not feed guessed future features or expose the simulator's hidden state. The weather correction is independently tested. Integration into simulated branches needs equivalent event tracking and observation parity first.

## Results from replay and policy tests

The [matched loss analysis](md_loss_analysis_20261212.md) and [four simulator probes](md_loss_probe_20261212.md) separate two causes of large apparent mistakes. In one case additional random samples reduced an estimated gain from +0.41 to +0.10 and +0.08. In another, all ten opponent setups gave the incoming Pokémon the wrong ability. Correcting that ability reversed a stable move preference in the observed-reply diagnostic. The observation establishes the consequence of a mistaken belief, not that the player could have known the switch or guaranteed a win.

The [ability candidate](../offline/arena_md_ability.py) retains revealed and sampled abilities. For the remaining sets it uses the most frequent legal ability for the exact form, then a legal base-species prior if needed. With no counts it preserves the previous fallback. The diagnostic in the 48 expanded teams improved from 136 to 268 correct out of 288 when treating every ability as unassigned. These teams overlap the prior corpus. In the [prefix reconstruction](../offline/md_ability_audit.py) 65 labeled switches included five already transformed Pokémon and seven destinations missing from the modeled four. Of the remaining 53, 26 had changed ability estimates. Just 12 immediately revealed the ability in a recognized entry event, spanning five forms. The incumbent matched 4/12 and the candidate 12/12. This subsample favors conspicuous entry effects. The candidate uses current estimates. The focal form's archived estimate already favored the observed ability before the game.

### History and model size

The split contained 852 training and 123 test rosters. The paired updates used 158,965 decisions in 8,192 games and evaluated 19,126 decisions in 1,024 other games. The first run under a changing encoder was rejected by its source check. Only the reruns with the finalized schema are included. The identical-policy controls split every pair in 96 games for each size.

| Challenger | Opponent | Direct score in 3,072 games | Approximate 95% interval |
| --- | --- | ---: | ---: |
| 128 history | 128 masked | 50.07% | 49.58–50.55% |
| 128 history | champion | 49.93% | 49.29–50.58% |
| 512 history | 512 masked | 49.45% | 49.05–49.84% |
| 512 history | champion | 50.00% | 49.30–50.70% |
| 512 history | 128 history | 49.67% | 48.90–50.45% |

Neither size qualifies for deployment. The 128-history and masked versions disagreed on the winner in only 28 of 1,536 paired comparisons. Small differences can be estimated fairly precisely here because both legs draw the same random numbers until play diverges. This result concerns one update, a frozen transformer and sampled direct play. It leaves other history architectures and longer training open.

On the separate simulated games, lower average outcome log loss is better. The champion scored 0.5253, the 128 masked control 0.4633 and the corresponding history model 0.4641. The history-minus-control interval was −0.00018 to +0.00175. The 512 pair scored 0.4637 and 0.4643 respectively. A second [replay check](../offline/md_v5_calibration.py) reproduced all 591 champion value predictions within 0.0001 from closed-sheet prefixes. The mean squared win-probability error, equally weighted by game, fell from 0.1380 to 0.1267 with the 128 control and 0.1256 with history. The four variants were evaluated on the same 90 historical games. Better prediction did not require the history features. To isolate the effect on play, an exploratory search trial uses the 128 control only to evaluate nonterminal positions in turn search. Move ranking, preview and both players' rollout policies stay fixed.

### Team preview

Five simulated turns changed 16 of 48 selections relative to three. The 2,048 paired continuation games produced an estimated gain of 1.30 percentage points across all 48 teams, with an approximate interval from −1.66 to +4.26. One preview draw per opponent and the sampled continuation policies limit the inference. Keep the current preview.

### Follow-up commands

```sh
R=runs/roadmap_dec12
.venv/bin/python -m offline.md_v5_calibration "$R/v5_128"
.venv/bin/python -m offline.md_v5_calibration "$R/v5_512"
.venv/bin/python -m offline.md_ability_audit
.venv/bin/python -m offline.arena_md_value --variant value --seed 121401 --out "$R/leaf" --play
.venv/bin/python -m offline.arena_md_ability --variant ability --seed 121501 --out "$R/ability" --play
```

## Reconstructed decisions and next model

The [ability replay](../offline/audit_md_ability.py) matched all 591 decisions and raw picks. The candidate changed 53 preferred choices across 39 games, including 37 in turns one to three. The same own action sets were available. On A16 turn 3 the reported value dropped from +0.499 to +0.178 but the same move still ranked first. The [oracle probe](md_loss_probe_20261212.md) asks how a particular reply plays out, while search must choose across all replies. Among 368 assessable complete opposing replies, coverage decreased from 324 to 322. The number of danger flags in at least one setup rose from 8 to 12. Both methods had one flag across every compatible setup. No win count can be assigned to these changes.

See the [next v5 run](v5_next_run.md) for the feature-removal test, three matched order-prediction fits, a simple repeat-order benchmark and the proposed training and decision criteria.

```sh
R=runs/roadmap_dec12
.venv/bin/python -m offline.audit_md_ability --out "$R/abilities.jsonl"
.venv/bin/python offline/compare_md_replies.py runs/md_decisions.jsonl "$R/abilities.jsonl" > "$R/ability_compare.json"
.venv/bin/python -m offline.md_clock_trial --variant champion --out "$R/clock_champion.json"
.venv/bin/python -m offline.md_clock_trial --variant ability --out "$R/clock_ability.json"
```

## Full stability and deadline checks

The [serial trial](../offline/md_clock_trial.py) replayed the 591 move requests through the normal deadline worker, including fallback preparation, turn search and conversion to a legal order. Each recorded budget was 10 seconds. The two four-draw reference runs with and without the ability change reproduced their respective untimed preferred orders on all 591 moves. No fallback, deadline overrun or budget trim occurred in the five passes. This is a local check of the search path. It excludes network delay, live timer updates, preview and forced replacement requests.

| Search | Random stream | Median seconds | 95th percentile | Maximum |
| --- | ---: | ---: | ---: | ---: |
| Reference, four draws | 1000 | 1.69 | 3.08 | 6.26 |
| Reference, four draws | 19102 | 1.70 | 3.05 | 6.30 |
| Reference, six draws | 1000 | 2.45 | 4.56 | 9.34 |
| Reference, six draws | 19102 | 2.45 | 4.52 | 9.31 |
| Ability correction, four draws | 1000 | 1.69 | 3.07 | 5.95 |

On the full sample the two random streams produced different preferred actions on 154/591 turns (26.1%) with four draws, versus 120/591 (20.3%) with six. The difference averaged −5.7 percentage points across games, with an approximate 95% interval of −9.0 to −2.5. On turns 1–3 the counts were 89/270 and 68/270. Six resolved 58 disagreements and introduced 24. This is repeatability under two draws of simulation randomness on familiar positions. It neither identifies the best move nor measures independent human matchups.

The only position above eight seconds in either six-draw trial was turn 2 of battle 2726917556. An isolated repeat took 9.45 and 9.44 seconds at six draws, versus 6.36 and 6.29 with four. Both six-draw runs still selected the same action as their corresponding previous runs. The additional consistency comes at a real cost to clock margin.

After running the two serial trials above, reproduce the remaining three passes with `.venv/bin/python -m offline.md_full_stability`. The grouped estimates are in `runs/roadmap_dec12/full_stability.json`, and the isolated repeats are in `slow_recheck.json` in that directory.

## Verification and scope

The full default test run passed 1,779 tests on the first pass. One offline logging test failed to open its cache and local socket under sandboxing. That test passed separately with local access. Eleven tests were skipped and the default configuration deselected 267 integration tests. Ruff lint and format checks passed for all 28 new Python files. The public ladder and full integration suite were not run.

All generated evidence stays under `runs/roadmap_dec12`. The original ability replay runner is saved as `audit_md_ability_as_run.py` there. Final formatting added one blank line to the source. Its parsed syntax tree is unchanged, but the journal checks the file hash. Use a fresh output path for a new replay and propagate that path to downstream inputs, or restore the archived runner in an isolated checkout. Existing results remain unmodified.

The [file inventory](../runs/roadmap_dec12/files.json) lists the 34 new source, test and documentation files. The original worktree contained other untracked experimental tools that these scripts use. The local implementation archive includes those dependencies. Checkpoints, replays, training manifests and the installed simulator stay in the project environment.
