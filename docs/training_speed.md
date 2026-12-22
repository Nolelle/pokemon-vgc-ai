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

A 200-batch overlap run averaged 156 games/s but fell from 175 to about 136 over its four
minutes. Swap did not grow. Other programs were starting at the time, so heat is neither shown
nor ruled out. Do not plan with 172 until a quiet sustained run settles this.

## Simulator builds

Native-CPU flags gave no clear raw gain. Profile-guided optimization gave about 25% in noisy
one-thread runs, but no gain in V5 collection (51.9 and 55.3 games/s against 55.2 and 56.1).
All builds produced identical fingerprints. Keep the installed simulator.

## Open before a long run

- **Overlap changes learning conditions.** Each batch is played by weights one update old.
  `offline/v5_overlap_check.py` trains matched arms and plays them against each other. Not run yet.
- Sustained speed, temperature and memory in a quiet window.
- A daytime setting. Shards make the games independent of worker count, so a run may change
  workers without changing its data.
- No existing trainer uses `ParallelCollector` yet; the finished campaigns pin their source hashes.
- Sharded seeds give different games from the old serial collector for the same batch seed.
- The changed files feed the readiness gates. Re-stamp them before training on this branch.
