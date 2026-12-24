# Plan: one long V5 run in a more varied league

Status 2026-12-23: built and tested, **not started**. Waiting for the owner. No change to the live bot,
champion or defaults.

## Why another long run

The learning curve of the 1.5M-game campaign, re-scored on held-out ladder teams (10,000 mirrored games per
row, `offline/league_check.py`, no search; same teams used in earlier tests, never in training):

| Final V5 C against its own checkpoint at | Seed 12600000 | Seed 12700000 |
|---|---:|---:|
| 100,000 games | 53.3 [51.2, 55.4] | 52.7 [51.0, 54.5] |
| 500,000 | 51.5 [49.7, 53.3] | 52.9 [51.1, 54.8] |
| 1,000,000 | 51.4 [49.7, 53.0] | 51.4 [49.5, 53.2] |

So practice was still paying slowly at the end: about 1.4 points per 500,000 games in both seeds, though the last
step alone is within error. A 500,000-game trial scoring 50-51% is what such a slow gain looks like, not proof
that training had stopped working. Millions of games are a fair test.

Against that: V5 C is only level with the V4 champion (50.1% over 1,000 games) after those 1.5M games, so
progress may be close to what this setup can teach. Whether it continues is what the run measures.

## What differs from the old setup

| | Old (`train_v5_big`) | New (`train_v5_league`) |
|---|---|---|
| Lineups | 905, about 370 effective after weights | 2,497: the old pool (60%) and public ladder lineups (40%) |
| Sets | each team fixed | in half the teams, each Pokemon has a 1 in 3 chance of another complete set the species carries elsewhere |
| Exact teams in 20,000 draws | at most 1,048 | 11,203 |
| Opponents | itself, its start, the V4 champion, its last checkpoint | itself 40%, last checkpoint 10%, older selves 10%, 12 differently trained models 30%, two human-like models 10% |
| Choice of opponent | fixed list | more games against those that beat it, squared loss rate, 10% spread evenly |
| Per batch | one opponent for 200 games | five shards of 40 games, each with its own opponent |

- V4 training already used loss-weighted opponents (`train_rust_vec.py`); `train_v5_big.py` did not.
- 400 sampled teams: all legal in Showdown's `validate-team`. No held-out roster can enter; a test checks it.
- The 12 other models all descend from the V4 family. The two human-like ones differ most, and V5 C beats them
  about two games in three. The variety is real but not wide.
- Unchanged: PPO with a learned value baseline, 1e-5 body rate, 200 games per batch, current weights, and the
  existing extra goals of predicting move order and the opponent's reply.

Left out, with reasons:

- **Restarting from human imitation.** The human-like model wins 19 to 31% against V5 C. It is an opponent, not a start.
- **Opponents that search.** One searched decision takes about 2 seconds, which would make games hundreds of times slower.
- **Rivals trained only to beat the learner.** One such rival gave +1.4 [-0.4, 3.2]. One is in the league, another
  is kept for testing. Fresh rounds are the first thing to add if progress goes flat.
- **More perturbation of Stat Points.** Swapped sets already bring their own spreads; invented ones may be implausible.

## Size of the network

Measured speed of the whole loop, short runs:

| Network | Parameters | Games/s |
|---|---:|---:|
| Current: 256 wide, 6 layers | 6.8M | 156 |
| 384 wide, 6 layers | 14.4M | 101 |
| 512 wide, 6 layers | 24.9M | 50 |

A wider network cannot reuse V5's weights directly. It would first have to relearn what took V4 and V5 over ten
million games. Two extra layers, which could reuse them, scored 49.9% after 500,000 games. So the first run keeps
the current size. If it goes flat, a 384-wide network taught by the best V5 is the next step.

## The run

One run from V5 C with its optimizer state, seed 120000000, for 3M games, extended to 5M and then 10M while it
keeps improving. It saves every 10,000 games and resumes with the same command.

Every 500,000 games, `run_v5_league` scores the average of the last five saved checkpoints on 60 held-out ladder
teams, mirrored: 20,000 games against V5 C, 20,000 against the same run 1.5M games earlier, and 10,000 against each
of four frozen opponents outside the league (V4 champion, V5 C's other seed, a model trained to beat us, and
`human_v1`, the parent of a league member). It also reports win rates by team type.

**Stop rule**, automatic:
- *Worse:* two checks in a row clearly below V5 C.
- *Flat:* from 3M games on, two checks in a row under 51% against itself 1.5M games earlier. Nothing stops for being
  flat before 3M, so slow gains have time to show.

**Pass mark for the final model:**
1. at least 53% against V5 C, with the 95% range above 51% (averaging checkpoints alone gave about 1 point before);
2. better than V5 C against the four frozen opponents together, range above zero;
3. no team type clearly worse;
4. the first two hold on the 48 `final` teams, scored once. That pool was used once before, for the 1.5M models.

Then measure how well a short run trained only to beat it does, compared with the same run against V5 C.
A pass earns a proposal for ranked games. It does not change the bot. Simulated gains have not yet been shown to
carry over to the ladder.

## Time on the Mac

Three unattended trials ran at 100 to 156 games/s; daytime mode ran at 105 to 108. Each check takes about 6 minutes.

| Games | Unattended, with checks | Daytime mode | Disk |
|---:|---:|---:|---:|
| 3M | 6 to 9 hours | about 9 hours | 2 GB |
| 5M | 10 to 15 hours | about 14 hours | 3 GB |
| 10M | 20 to 30 hours | about 28 hours | 6 GB |

The longest trial was 20,000 games, so speed over many hours is untested. 18 GB is free on the disk.

## Before starting

The code needs current `main`, and its test copy sits in a temporary folder. Put it on `main` by pull request, update
the owner's folder, renew the three readiness gates, then run:

    caffeinate -i .venv/bin/python -m selfplay.run_v5_league --seed 120000000 --games 3000000
