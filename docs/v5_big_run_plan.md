# Plan for the big V5 training run (draft, 22 December 2026)

**Status: not approved, not started. Do not start until trial B passes and the owner agrees.**

## Goal

Raise ranked results with `md_ladder_01`, mainly in the matchups the bot keeps losing.

## What the evidence supports

| Finding | Strength | Consequence |
|---|---|---|
| Another 500,000 games of the current practice scored 50-51% against its starting model ([report](v5_depth_long.md)) | good | Do not simply train longer |
| Two extra layers added nothing (49.9%) | good | Keep the six-layer model |
| The value is well calibrated on 7,719 public games from turn 2 on, and refitting it on human games adds 0.003 AUC | good | Do not spend the run on value data |
| Hindsight about hidden sets closes 3 of 20 points | good | Not a reason to change the simulator |
| The bot wins 25% against hard rosters, players with near-copies of our team 51% [36, 64] | likely | Matchup skill is the target |
| Our exact six fills 0.9% of practice seats, hard near-copies 0.5% | measured | The target matchups are almost never practised |
| Seating our own team: +3.1 points in simulation [-0.3, 6.6] after 40,000 games, one seed | open | Trial B decides |
| Opposing teams copied from the ladder: -2.1 [-6.7, 2.7] | no support | Leave out unless new evidence appears |

## The one change

Seat our ranked team in one of the two seats. Everything else stays as in V5 C: six layers, the
league mix, batches of 200, eight updates and the original pool for the other seat.
Trainer: `selfplay/trial_practice.py own`.

The cost is generality: the model may get worse with other teams. That is acceptable for a
one-team ranked bot, but the general V5 C must be kept, and a team change needs a new run.

## Stages and stop rules

Each stage has a matched `normal` control on the same seeds. Two seeds throughout.

| Stage | Games per model | Continue only if own team beats normal |
|---|---:|---|
| Trial B | 100,000 | by 3+ points on held-out ladder teams, range above zero, both seeds positive |
| 1 | 500,000 | by 4+ points, and by more than at 100,000 |
| 2 | 1,500,000 | (final) by 5+ points |

At every stage, forecasts on our real ranked games must be no worse than the control. Stop early if
two checkpoints in a row add less than half a point.

## Time on the Mac

Four models (two seeds, two arms) to 1.5 million games is 6 million games.

| Speed | Total |
|---|---|
| 64 games/s, today's code, one process | about 26 hours |
| 100 games/s, faster code without overlap | about 17 hours |

Stage 1 alone is a third of that. Use the faster code only after its learning check passes. Speeds
come from short tests; add a margin for heat and daytime use.

## Proof

Simulated gains have misled us before, so the final step is ranked games: the new model against
V5 C, same team and search, alternating blocks. It needs its own approval. 400 games per side can
only confirm a gain of about 7 points; smaller gains will stay uncertain.
