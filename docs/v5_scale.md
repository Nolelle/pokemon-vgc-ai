# Search tuning under the Showdown clock

## Selection plan

Freeze the V5 C 1.5-million-game checkpoint and the ladder team. The reference is ladder matrix search, two turns, 10 hidden-team hypotheses, four future simulator draws per joint action, eight actions and 2,000 solver iterations. Search timings are instrumented CPU runs, not server measurements. Keep the same simulator and search draws, public view and terminal continuation across choices at each position. Interleave the order of the search budgets at random. Exclude pilots.

Screen 48 development rosters on turns 2 through 5 (192 positions, seed 51260000) with 24 terminal repeats. Vary one axis at a time to 16 and 24 hypotheses and to 8 and 16 future draws. Also include 16 by 8 and a cheap 4 by 2 pass. The 24-hypothesis offline variant changes only the input limits in private copies of the Python search and solver. Require exact parity with ordinary search on 10 by 4 in each worker. A higher budget can change legal candidate sets. Evaluate every selected move.

Adaptive routes first complete a cheaper choice, then consider a larger search if the first solver assigns less than 60%, 90% or 99% to its top move, disagrees with the network, or always. Charge both passes. If time expires, keep the last complete choice, falling back to the network when none completed. Simulate hard cutoffs at 10, 15 and 20 seconds from measured times. These are retrospective stopping simulations. Do not assume workers can be interrupted for free. Screen under 10 seconds. Also report unconstrained scores to separate compute limits from decision quality.

Confirm the strongest fixed and adaptive challengers against 10 by 4 on fresh games, freezing routing before new outcomes. Test each at 10 seconds and show sensitivity to time budgets. A promotion requires a positive paired lower bound accounting for two primary comparisons and a gain of at least half a percentage point. If unsupported, retain the reference. Summarize paired uncertainty grouped by opposing roster. This does not estimate a universal optimum or live Elo.

## Screening and independent confirmation

Each row below compares terminal win points after changing a single midgame decision, with the same frozen policy sampling all later moves. Changes are percentage points against 10 × 4 in the same panel. The first number in each configuration is the requested scenario count and the second is the number of simulator draws. Four concurrent CPU workers handled the four turns. These 10-second cutoffs are simulations based on measured elapsed times under shared load. A missed first pass uses the raw policy in this study. Live fallback choices can differ.

| Configuration | Screen at 10 seconds | Screen without cutoff | Confirmation at 10 seconds | Confirmation without cutoff |
|---|---:|---:|---:|---:|
| 10 × 4 reference | 76.80% | 76.80% | 75.17% | 75.17% |
| 4 × 2 | −0.82 | −0.82 | −0.54 | −0.54 |
| 16 × 4 | +0.07 | +0.13 | — | — |
| 24 × 4 | −0.37 | +0.24 | — | — |
| 10 × 8 | +0.72 | +0.67 | −0.34 | −0.11 |
| 10 × 16 | −2.37 | +0.15 | — | — |
| 16 × 8 | −1.28 | −0.48 | — | — |
| Adaptive finalist | +0.67 | +0.82 | −0.46 | −0.51 |
| Refined V5 at 10 × 4 | — | — | +0.15 | +0.15 |
| Refined V5 at 10 × 8 | — | — | −0.63 | −0.41 |

The 10, 16 and 24 settings averaged 9.69, 14.28 and 18.77 actual hypotheses because fewer distinct plausible scenarios were sometimes available. The first round scored seven fixed configurations and 55 simulated routes. The 10 × 8 winner and a cheap 4 × 2 pass followed by 10 × 8 when the leading move had less than 99% solver mass were selected. That mass measures the solver's choice concentration, not its chance of winning. Both finalists had fresh nominal 95% intervals that crossed zero (−0.98 to +0.31 and −1.11 to +0.20 points respectively). The corrected comparisons also failed. At 15 and 20 seconds both finalists matched their unconstrained confirmation gains. The two sets comprised 192 positions each, 7,872 and 15,696 distinct terminal branches, with 24 and 48 paired draws per position respectively. Screen and confirmation use the same 48 development rosters, fresh games and distinct random draws. No sealed final pool or live changes.

The [V5 correction](v5_value_refine.md) changed eight of 192 decisions at 10 × 4. The initial estimate was +0.15 points (nominal 95% interval −0.10 to +0.40). A further two panels with 48 paired draws per position were reserved to compare this one change under the original search budget. Fixed-budget selection is separate from evaluating the quality of probability estimates.

## Standalone timing and the bank

A separate test ran each of the three shortlisted configurations alone with the actual deadline wrapper. We replayed one position per roster and 12 per turn from the confirmation panel in randomized configuration order. This measures local search after observation preparation, not network delay or the public server. Every completed search matched its earlier action and probabilities. A late worker was allowed to unwind before another trial.

| Method | Median | Mean | 95th percentile | Deadlines reached |
|---|---:|---:|---:|---:|
| 10 × 4 | 2.31 s | 2.28 s | 3.90 s | 0/48 |
| 10 × 8 | 4.33 s | 4.37 s | 7.78 s | 1/48 |
| Adaptive | 0.59 s | 2.67 s | 8.44 s | 2/48 |

Both adaptive deadlines preserved the completed cheap pass. The adaptive tail took enough time to make its mean higher than the reference. The 10 × 8 timeout used the network action. The maximum measured wrapper times under a 10-second limit were 10.004 and 10.015 seconds for the two challengers.

See the [recorded ladder timer audit](v5_clock_audit.md). The offline continuous guard in offline/v5_clock_trial.py reserves five seconds per assumed future decision and a further five seconds of margin. It splits the remaining time continuously, retains existing per-request caps and skips search if the share is five seconds or less. At 379.999 seconds remaining the original rule rounds the share down to five and forces a fallback. The candidate keeps 9.99996 seconds. With a one-millisecond elapsed assumption on the stored rounded bank estimates, it removed all four fallback-only decisions. No claim is made about their counterfactual outcomes.

For the actual lengths of the last 100 V5 games, charging every move the entire 10-second budget, every forced switch four seconds, and one extra five-second tick per request leaves at least 102 seconds. At 15 seconds the minimum is two seconds, below the safety margin in two games. At 20 seconds two games would exceed the bank. These stress cases exclude preview covered by grace and do not predict future game lengths.

## Reproduction

Use the repository virtual environment. The study coordinator saves each decision before evaluating terminal outcomes. Use fresh output directories for new timings. The original data files remain under runs/v5_scale.

- Run `.venv/bin/python -m offline.v5_scale screen 51260000 SHARD` for shards 0 through 3 concurrently. Run `.venv/bin/python -m offline.v5_adaptive screen` to verify, select and freeze the shortlist.
- With the frozen value correction available, run `.venv/bin/python -m offline.v5_scale_confirm run --shard SHARD` for the same four shards and then `.venv/bin/python -m offline.v5_scale_confirm verify`.
- Run `.venv/bin/python -m offline.v5_scale_timing` alone. Use `.venv/bin/python -m offline.v5_clock_trial` after the timer audit.
- Run `.venv/bin/python -m offline.v5_scale_repeat PANEL --shard SHARD` for repeat1 and repeat2, four shards each. Finish with `.venv/bin/python -m offline.v5_scale_repeat verify`.

## Final decision

The 384 additional positions produced 26,640 terminal branches. At the original search settings, the unmodified network scored 75.445% and the refined network 75.429%. The paired change was −0.016 percentage points (approximate 95% interval −0.133 to +0.101). The refinement changed 10 decisions, with four improvements, three losses and three ties. Both versions finished all of these searches within ten seconds. The improved forecast did not establish stronger play. Across all four panels the search study used 768 positions and 50,208 terminal branches.

Retain six-layer V5 C at 1.5 million games, two-turn matrix search, up to 10 opponent hypotheses, four draws, eight actions and 2,000 solver iterations. The most actionable change is to address the timer rounding boundary separately. None of the tested challengers cleared the promotion threshold. This study leaves the live configuration and checkpoint untouched.
