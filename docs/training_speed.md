# Training speed on the M4 Pro

Measured 2026-12-22 on a 12-core M4 Pro (8 performance, 4 efficiency), 16 GPU cores, 24 GB.
Workload: V5 C (six layers, width 256), 200 games per batch, eight updates, 40% self-play and
60% against a snapshot. Reproduce with `python -m offline.bench_v5_training`.

## Where the time went

- Random-choice battles run at roughly 10,000 to 17,000 per CPU-second in pikapro. V5 training
  managed 64 games/s, so raw simulator speed is not the limit.
- Metal reduces a short middle dimension about 25 times slower than it adds the same slices.
  These sums took about 10 of the 31 ms in a 256-row `encode_board`. `sum_dim` and
  `broadcast_dim` avoid them on MPS only. CPU outputs are bit-identical; CPU gradients differ by
  about 1e-7 relative.
- Lockstep batches are too small to fill the GPU. One performance core playing with the network
  on the CPU collects about 100 games/s, comparable to the whole GPU path.

## Short benchmarks

| Setup | Games/s |
|---|---:|
| Original code, one process | 64 |
| Same layout, faster sums, fused AdamW, less parsing | 78 to 82 |
| 4 CPU collectors, then update (current weights) | 99 to 102 |
| 3 / 4 / 6 CPU collectors, playing during the update | 157 / 172 / 162 |

The best earlier figure for two concurrent runs was about 92 games/s in total. With overlap the
GPU update is the limit, so more than four collectors do not help.

## Sustained speed

Four back-to-back 40,000-game trainings with 4 collectors, no other heavy job running:

| Order | Mode | Games/s | Last 10,000 games |
|---|---|---:|---:|
| 1 | overlap | 158 | 134 |
| 2 | overlap | 153 | 155 |
| 3 | current weights | 105 | 106 |
| 4 | current weights | 105 | 105 |

Overlap starts near 172 and settles around 150, with a slower stretch in run 1 whose cause is
unknown. macOS reported no thermal warning, swap did not grow, and system free memory stayed at
71% or more (85% when idle). The longest continuous load tested is 22 minutes.

## Settings

| Use | Command flags | Games/s | Hours per million games |
|---|---|---:|---:|
| Before this work | one process | 64 | 4.3 |
| Daytime | `--workers 2 --nice 10` | 86 | 3.2 |
| AFK | `--workers 4` | 105 | 2.6 |
| Not recommended: overlap | `--workers 4 --overlap` | about 153 | 1.8 |

Comfort was estimated with a probe that timed a 1 to 4 ms GPU job and a 5 to 15 ms CPU job every
50 ms for 20 seconds. Under the daytime setting 3% of GPU jobs took longer than one 60 Hz frame
(16.7 ms), the worst 31 ms. With four overlapped collectors it was 5%, the worst also 31 ms. CPU
jobs were not delayed by the daytime setting. This is a stand-in: nobody has used the Mac during
a run yet. Two overlapped collectors at `--nice 10` reached 148 games/s with 4% late GPU jobs.

More than 4 collectors gained nothing in short runs, so there is no reason to approach the
8-thread load that froze this Mac before.

## Simulator builds

Native-CPU flags gave no clear raw gain. Profile-guided optimization gave about 25% in noisy
one-thread runs, but no gain in V5 collection (51.9 and 55.3 games/s against 55.2 and 56.1).
All builds produced identical fingerprints. Keep the installed simulator.

## Does overlap hurt learning?

Overlap plays each batch with weights one update old. `offline/v5_overlap_check.py` trains matched
arms and plays them on the development rosters. The pass mark, set beforehand, was a pooled score
of at least 49% with a lower bound above 47%.

Fine-tuning the champion, 40,000 games per arm, 2 seeds, 2,048 games per seed and comparison:

| Comparison | Pooled score | 95% interval |
|---|---:|---:|
| overlap vs current weights | 50.0% | 48.8 to 51.3 |
| current weights vs start | 51.4% | 50.1 to 52.6 |
| overlap vs start | 50.6% | 49.4 to 51.8 |

This meets the mark but is weak evidence: 40,000 games barely move the champion, so a modest
slowdown would not show. `--scratch` repeats the check from random weights at learning rate 3e-4,
where learning is fast. Same mark, games, seeds and match counts:

| Comparison | Pooled score | 95% interval |
|---|---:|---:|
| overlap vs current weights | 47.1% | 45.8 to 48.4 |
| current weights vs its own checkpoint at two thirds of the games | 54.7% | 53.4 to 55.9 |
| overlap vs that two-thirds checkpoint | 50.9% | 49.6 to 52.1 |
| current weights vs start | 96.8% | 96.2 to 97.3 |

**Overlap fails.** Both seeds point the same way (48.1% and 46.0%). At the measured speeds, 40,000
overlapped games take about as long as 26,700 with current weights, and those two models are level
within error. Overlap therefore bought no clear strength per hour here. Do not use it.

Limits: two training seeds, and intervals cover match luck, not training-run luck. The cost may be
smaller at the fine-tuning learning rate (1e-5 for most weights), which this check does not measure.

## Trainer

`selfplay/train_v5_big.py` uses these collectors, always with current weights. It is not approved to
run at scale; see the big-run plan.

```bash
caffeinate -i .venv/bin/python -m selfplay.train_v5_big configs/v5_big.json \
    --arm own --seed 95000000 --games 500000 --mode afk   # or --mode daytime
```

Repeat the command to resume from the last 10,000-game checkpoint. The mode may change between
resumes without changing the games. The config pins the start checkpoint, our team, the pool and
the frozen opponents by content; a changed file or mix refuses to resume. Opponent shares are
counts in the repeating `mix` list. Older trainers still use the slower collectors.

Checked for up to 4,000 games: seating, identical games from 2 and 4 workers, and scores in line
with `trial_practice.py own`. Stop-and-resume is bit-identical on the CPU. On Metal, repeating one
update differs by about 1e-6, so repeated runs drift apart after about nine batches.

## Open before a long run

- Sharded seeds give different games from the old serial collector for the same batch seed. Worker
  count does not change the games, so a run may switch between daytime and AFK settings.
- The gates pass on this branch against a Showdown checkout at the pinned commit
  (`VGC_SHOWDOWN_REPO`). The default local checkout is behind the pin and blocks them.
  Each new commit makes the certificates stale, so re-run the gates after the last commit.
