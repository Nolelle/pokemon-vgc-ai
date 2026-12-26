# Training speed on the M4 Pro

Measured 2026-12-22 on a 12-core M4 Pro (8 performance, 4 efficiency), 16 GPU cores, 24 GB.
Workload: V5 C (six layers, width 256), 200 games per batch, eight updates, 40% self-play and
60% against a snapshot. Reproduce with `python -m offline.bench_v5_training`.

**Current speeds (third round, at the end), league trainer, Mac in ordinary use:** AFK about 194
games/s at width 256 and 125 at width 384; daytime about 156 and 115. Sections up to "Trainer"
describe the first round.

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

## Second round: shared learning

After the first round a batch spent 43% of its time playing (GPU idle) and 57% learning (CPU cores
idle). The GPU was already near its limit: it sustains about 3.8 TFLOPS on a large matrix product,
and rewriting or half-precision attention gained 10% at most. Five cores computing gradients
together matched the GPU's rate (about 4,100 against 4,400 rows/s), so the idle side was the waste.

- **Shared learning** (`selfplay/shared_update.py`): each minibatch is split between the GPU and the
  collector processes and the gradients are added before one ordinary optimizer step. Weights are
  never stale, unlike overlap. After three batches (24 steps) the weights differed from the old
  update's by 2.5e-7 RMS against 4.3e-4 of movement, the size of the old update's own GPU-to-CPU
  difference. No matches were played, because the mathematics is unchanged.
- PyTorch keeps the last Metal commands unsent until something waits on the GPU, which cost about
  30 ms of a 130 ms step. Recording an `Event` sends them.
- **Five shards of 40 games** instead of ten of 20: network calls averaged only 13 rows. Playing
  went from about 253 to 294 games/s with five workers. Six workers were slower than five.
- **`LeanEncoder`** skips `nn.TransformerEncoder` overhead on the CPU, for about 4% overall.

Measured 2026-12-22 with the Mac in ordinary use, so the first round's figures are lower than above:

| Setup | Games/s | Hours per million games |
|---|---:|---:|
| First round AFK: 4 workers, GPU learns alone | 83 to 96 | 2.9 to 3.3 |
| First round daytime: 2 workers, nice 10 | 86 | 3.2 |
| **AFK:** 5 workers, GPU share 0.55 | 134 over 22,000 games, 137 to 149 in short runs | 2.1 |
| **Daytime:** 3 workers, nice 10, GPU share 0.65 | 104 | 2.7 |

The same probe as before saw no GPU job over 16.7 ms under either new setting (worst 9 ms). CPU jobs
stayed at a 6 ms median. The 22,000 games took under 3 minutes with no thermal warning; hours-long
runs at five workers are untested.

Untried: letting the GPU play some games while the workers play. It plays 40 games in about 0.58 s
against 0.68 s for a worker shard, so the estimated gain is 5 to 10%.

## Trainer

`selfplay/train_v5_big.py` uses shared learning and always plays with current weights. It is not approved to
run at scale; see the big-run plan.

```bash
caffeinate -i .venv/bin/python -m selfplay.train_v5_big configs/v5_big.json \
    --arm own --seed 95000000 --games 500000 --mode afk   # or --mode daytime
```

Repeat the command to resume from the last 10,000-game checkpoint. The mode may change between
resumes without changing the games. The config pins the start checkpoint, our team, the pool and
the frozen opponents by content; a changed file or mix refuses to resume. Opponent shares are
counts in the repeating `mix` list. Older trainers still use the slower collectors.

Before shared learning, checked for up to 4,000 games: seating, identical games from 2 and 4
workers, and scores in line with `trial_practice.py own`. On Metal, repeating one update differs by
about 1e-6, so repeated runs drift apart after about nine batches.

## Open before a long run

- Sharded seeds give different games from the old serial collector, and five shards give different
  games from ten, for the same batch seed. Worker count does not change the games, so a run may switch between daytime and AFK settings.
- The gates pass on this branch against a Showdown checkout at the pinned commit
  (`VGC_SHOWDOWN_REPO`). The default local checkout is behind the pin and blocks them.
  Each new commit makes the certificates stale, so re-run the gates after the last commit.

## Third round: same maths, fewer operations (2026-12-25)

League trainer pattern with its real opponents, old and new code taking turns. Another program ran
benchmarks on this Mac for part of the session, so compare within the table, not with older ones.

| Width | Setting | Before (9f792cb) | After | Gain | Hours for 5M games |
|---|---|---:|---:|---:|---:|
| 256 (6.75M parameters) | AFK | 151 to 162 | 191 to 197 | 25% | 7.2 |
| 256 | daytime | 126 to 128 | 156 | 23% | 8.9 |
| 384 (14.4M parameters) | AFK | 90 to 104 | 112 to 135 | 29% | 11 |
| 384 | daytime | 87 | 112 to 118 | 32% | 12 |

The hours leave out checkpoints and strength checks.

What changed, for training only (live play keeps the original network):

- `selfplay/fast_policy.py`: weight-independent features are worked out once per position, and the
  lookups and projections of a Pokémon are merged into one of each.
- `selfplay/fast_attention.*`: attention for 13 tokens. Learning, it is about 8 times faster than
  PyTorch's on Metal and 2 to 3.5 times faster on a CPU core.
- `selfplay/flat_optimizer.py`: weights, gradients and AdamW memory in single blocks.
- `selfplay/metal_player.py`: at width 384 and above, Metal plays one self-play shard while the
  workers play the rest. Playing takes about 12% less time; at 256 it gained nothing.

Tests compare outputs, gradients and optimizer steps with the original. All 13 league opponents
gave the same outputs to within 3e-5. No strength match was run, because the maths is unchanged.

Tried and dropped: splitting shards into smaller pieces (up to 25% slower), other
GPU shares (0.35 to 0.65 are within noise with five workers), half precision (no reliable gain).
Not tried: MLX and the Neural Engine, which need new packages.

**The 5M run's late slowdown** was one step, from about 155 to 135 games/s, when the run was
restarted at 3.0M games for the daytime. Game length did not change and no thermal warning was
recorded. Other use of the Mac is the likely cause, not proven.

### Combined with the other tools' ideas (2026-12-25, evening)

A second tool made its own speed changes to the same starting code. Its ideas and two read-only
reviews were compared with the version above. Games per second, versions taking turns:

| Width 256 | Main | Other tool | Version above | Combined |
|---|---:|---:|---:|---:|
| AFK, three runs each (six for main) | 150 to 160 | 164 to 171 | 183 to 192 | 195 to 197 |
| Daytime, two runs each | not run | 132, 132 | 157, 157 | 162, 166 |

At width 384 AFK, four pairs were mixed (combined ahead in three), so no clear gain there.

Added: `selfplay/fast_rollout.py` plays the same games, bit for bit, as the two original
collectors in about 8% less time. It reads only new log lines, prepares both players' positions
together and keeps the learner's for learning. Live-play code is untouched.

Already here in another form: the move table, reused order scores, the flat optimizer, less copying.
Preview scoring already used 90 groups. No measured gain, so not added:

- previews split across helpers: level with five helpers, about 20% slower learning with three;
- GPU share 0.50 or 0.45 in place of 0.55, and three or four learning helpers in place of five.

Not retried: GPU play at width 256, which gained nothing in either tool's tests.
