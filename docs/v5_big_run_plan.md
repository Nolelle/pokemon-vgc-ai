# Plan for the big V5 training run (22 December 2026)

**Status: withdrawn on 22 December 2026, never started.** The owner wants a general model, and the
own-team gain below disappears with other teams (-0.2 points [-1.5, 1.1] against varied-team
practice). See [first_principles_20261222.md](first_principles_20261222.md). The text below is kept
as the record of the overnight tests.

## Recommendation

Do not start a 1.5-million-game run yet. Run stage 1 below first: two own-team runs to 500,000
games, averaged at the end, with a check at 250,000. It takes about 2.6 hours at the measured speed.

Why not go straight to the big run: only own-team practice made steadier, by averaging runs or by
larger batches, clearly beat V5 C. The gain was about 4 points in simulation, all within 100,000
games. A
further 40,000 games on one of those runs added nothing (-0.2 [-1.7, 1.4]). Nothing tested tonight
shows that a longer run keeps improving. Stage 1 tests exactly that, cheaply.

## What the evidence supports

"Points" are win-rate points. Brackets are 95% ranges, grouped by opposing team.

| Finding | Strength | Consequence |
|---|---|---|
| Another 500,000 games of current practice scored 50-51% against its starting model ([report](v5_depth_long.md)) | good | Do not simply train longer |
| Two extra layers added nothing (49.9% [49.5, 50.4]) | good | Keep six layers |
| Win forecasts are well calibrated on 7,719 public games from turn 2; refitting on human games adds .003 AUC | good | Do not spend the run on forecast data |
| Hindsight about hidden sets closes 3 of 20 points | good | No simulator change for this |
| Playing during updates (overlap) loses to current weights, 47.1% [45.8, 48.4], when learning from scratch | good | Train without overlap |
| Own-team practice beats normal practice by 3.3 points [0.8, 5.7] after 100,000 games; both seeds and both opponents positive | likely | Use our team in training |
| It beats V5 C itself by only 2.3 [-0.2, 4.9], and gains 0.8 [-0.9, 2.5] from 20,000 to 100,000 games | open | More games alone may add little |
| Averaging the weights of two own-team runs beats V5 C by 3.5 [1.3, 5.9]; one run averaged over time gains 0.9 [-0.3, 2.1] over its last checkpoint | likely | Average at the end, use two or more seeds |
| That average also ranks held-out ranked games slightly better (AUC +.006 [.003, .009]), but is more overconfident on turn 1 | likely, small | Keep checking real games |
| Copying opposing teams from the ladder: -2.1 [-6.7, 2.7] | no support | Leave out |
| Rivals trained only to beat us cut our win rate by 5.3 and 5.6 points | likely | They find something |
| Rivals do not reproduce which matchups real players win (rank match .31 and .35, against .41 for V5 C) | no support | They are not a stand-in for ranked opponents |
| Practising against such a rival: +1.4 [-0.4, 3.2] on usual opponents, -0.1 [-2.5, 2.2] on a rival it never met | failed its marks | Leave rivals out |
| Averaging repeated on fresh runs: +1.3 [0.0, 2.6] over their last checkpoints, +1.9 [-1.4, 5.4] over V5 C | borderline | Averaging probably helps a little |
| 500 games per batch instead of 200: +1.6 [-0.2, 3.2] over own-team practice, no gain once both are averaged (0.1 [-1.8, 2.0]) | failed its mark | Keep 200. Averaging gives the same benefit |

Seven training ideas were compared tonight, so one lucky result among them would not be surprising.
Several comparisons reuse the same 60 opposing teams, with fresh random seeds each time. Teams
kept out of training are not the same as teams never looked at.

## Setup if approved

- V5 C, six layers, from the 1.5-million-game checkpoint with its optimizer state.
- Our ranked team in the learner's seat, the original 1,048-team pool in the other.
- 200 games per batch, eight updates, no overlap. Opponent mix: the original one (40% self-play,
  the rest against frozen or recent versions).
- Trainer: `selfplay/train_v5_big.py` on `claude/project-thread-v28f55`. Merge that branch first and
  renew the readiness gates on the final commit. It has only been run for 4,000 games.
- The final candidate is the average of the last checkpoints of all own-team seeds.

The cost is generality: the model may get worse with other teams. Keep the general V5 C. A team
change needs a new run.

## Stages and stop rules

Two own-team seeds. The candidate is the average of their checkpoints. The comparison with normal
practice is already done at 100,000 games, so a control arm would double the time for little.

| Stage | Games per seed | Continue only if |
|---|---:|---|
| 0. Pilot | 20,000 | Scores match the trials, no crash, speed holds near 105 games/s |
| 1 | 500,000 | The average beats V5 C by 6+ points with its range above 3, and beats the 100,000-game average by 2+ with its range above zero |
| 2 | 1,500,000 | Final candidate, same checks |

If stage 1 fails, stop: longer training is not the answer, and the 100,000-game average is the
candidate for a ranked test.

At each stage, forecasts on real ranked games must be no worse than V5 C, including the turn-1
Brier score. Stop stage 1 early at 250,000 if the average has gained under 1 point since 100,000.

## Time on the Mac

At the measured 105 games/s, one model at a time:

| Part | Games in total | Time |
|---|---:|---|
| Pilot | 40,000 | about 6 minutes |
| Stage 1 | 1 million | about 2.6 hours |
| Stage 2 | 2 million more | about 5.3 hours |

Add time for scoring, heat and daytime use. The speed was steady over two 40,000-game runs, not
over hours.

## Proof

Simulated games are about 10 points easier than ranked ones, and no practice opponent tried so far
reproduces the hard matchups. So a simulated gain only earns a ranked test: the candidate against
V5 C with the same team and search, in alternating blocks. That needs its own approval. With 400
games per side, only a gain of roughly 7 points can be confirmed.
