# V5 C joint actions and one-turn lookahead

Compare three rules for choosing both actions at a turn. Use both completed 1.5 million-game V5 C checkpoints. Draw roots from frozen champion self-play on the existing development roster pool and select at most one simultaneous decision per source battle. Both root seats can be selected. The replay helper checks that the visible observation and legal masks match the original decision exactly.

| Rule | How it chooses |
|---|---|
| Sequential greedy | Choose the most likely legal first-slot action, then the most likely legal second-slot action conditioned on that choice. |
| Joint policy probability | Score a pair by multiplying its first-slot probability by its conditional second-slot probability. Choose the greatest product. |
| One-turn value | Use the greedy pair and up to three other high-probability legal pairs. Submit each against the same eight sampled champion replies and simulator draws, then average V5 C's estimated win points after that single turn. |

Candidate probabilities use the full legal conditional distributions. Every shortlist member must be unique and legal in the replayed simulator. A terminal branch uses its exact result. A branch waiting for a forced switch uses the value before that replacement. The model sees the evaluated seat's own board view, its projected battle log and the observed turn-order features.

**Scope of the search test.** The simulator starts from the actual root, including the true hidden state, and samples the opposing champion's response from its own view. A ladder agent would need to construct plausible worlds given only the information available to its seat. The test measures the choice rule under this actual-state assumption and the chosen champion reply model. It does not estimate public-information search or live play strength.

## Independent outcome check

The search chooses an action before seeing any terminal outcomes. Use ten independent terminal repeats for each candidate. For each repeat, all candidates share a sampled opposing reply, simulator seed and frozen champion continuation draws. Identical-action controls must finish identically. Re-running the same greedy branch paired with each different alternative must also reproduce the same outcomes.

A second check splits the terminal repeats into halves. It selects by one half's average terminal result and scores the resulting choice on the other half, then reverses those roles. This measures how well a simple terminal-rollout teacher can choose among the four options given a small budget. The value head may predict outcomes under a different continuation policy from the frozen champion, so preference disagreements can reflect continuation policy as well as value error.

Win points give a win one point and a draw half a point. Intervals group repeated unordered roster pairings together across seeds. They measure uncertainty from the sampled positions and continuations, with only two training seeds. Intervals that collapse to zero for an unchanged or nearly unchanged policy reflect the observed sample.

The initial execution used 40 roots per seed. The expanded execution uses 256 per seed with the same selection, search and scoring recipe. The larger source batch uses the same seed streams as the initial execution. The results are reported separately because the source games can overlap.

## Results

Expanded panel with 512 root decisions across 406 unordered roster matchups and 20,480 distinct scored terminal branches. Percentages measure a change in win points per decision relative to sequential greedy.

| Choice rule | Seed 1 gain | Seed 2 gain | Pooled gain | Approximate 95% interval |
|---|---:|---:|---:|---:|
| Joint policy probability | −0.08 pp | +0.04 pp | −0.02 pp | −0.13 to +0.10 pp |
| One-turn value | +5.39 pp | +4.61 pp | **+5.00 pp** | **+3.34 to +6.66 pp** |
| Terminal rerank using a separate five-repeat sample | +7.30 pp | +3.91 pp | +5.61 pp | +3.86 to +7.35 pp |

Sequential greedy scored 48.34% against the frozen terminal continuation policy. Value-based reranking rose to 53.34%. It changed 322 of 512 choices and expected a gain of 6.88 percentage points. Among candidate-versus-greedy comparisons whose value estimates and ten-repeat results each broke a tie, 544 of 807 agreed in direction. The 5.61-point result tests a different teacher. We did not preregister a comparison between the two rerankers.

The first 80-root pilot estimated +2.13 percentage points for one-turn value, with a range from −1.34 to +5.59. Its weaker seed lost 0.75 points. No root fingerprint matched across the expanded and initial panels when checked by roster, turn, seat and ordered candidate wires. Both panels draw from the same development pool. The expanded panel supersedes the pilot.

The policy already assigns useful candidate actions enough probability to reach this shortlist in these positions. Merely switching how policy probabilities are combined changed 11 of 512 decisions. Scoring possible consequences changed far more decisions and improved conditional terminal outcomes across both seeds. That makes value-based reranking and better joint-action targets sensible directions to test. This experiment started from selected turns and applied one decision intervention each time. A live bot using search throughout a game could visit different states and obtain different gains.

## Tailwind coverage

We replayed the expanded roots and used the simulator's legal-action list to check whether Tailwind was selectable. It was legal in **92 of 512 roots**, with 48 from seed one and 44 from seed two. A Tailwind pair reached the four-candidate shortlist in **40 of those 92 roots**, with 21 from seed one and 19 from seed two. The scorer had no Tailwind option left to consider on the other 52 eligible turns. Sequential greedy chose Tailwind on 16 roots and the value reranker on 11. Frequency alone cannot show when it was the right choice.

## Reproduce

Run from the repository root with the original checkpoints.

```sh
.venv/bin/python -m offline.v5c_actions
.venv/bin/python -m offline.v5c_actions --roots 256
.venv/bin/python -m offline.v5c_actions_examples
```

Raw per-root values and terminal outcomes, checkpoint hashes, and summary statistics are under `runs/v5c_actions/`. Both runs completed the legal-action, replay and identical-action controls. Eight focused tests and lint passed.
