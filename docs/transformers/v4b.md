# Transformer v4b (`rust_v4b_m256_l6_distill` -> `rust_v4b_m256_l6_15m`)

> **Takeaway:** `v4b` kept `v4`'s double-sized brain (`256×6`, `policy_version=3`, **6.40M params**) and replaced the broken cold start with **knowledge distillation** (teaching the bigger student network to copy our 15M-game `v3d` teacher's moves, team previews, and win probabilities). In just **13.9 minutes** (49,422 games), `v4b` reached **full 15M-game parity before PPO Game #1**, then completed **15,000,009 games of PPO self-play** to beat `v3c` **58.30% (+58.2 Elo)** offline, reach **1501 peak Elo** on the live public Reg M-C ladder (upsetting **1735 `SilverGale24`**), and serve as the warm-start base for `v4c`.

---

## 1. Quick Specs

| Field | Value |
| --- | --- |
| **Generation** | `v4b` (Distilled `256×6` `policy_version=3` Transformer + 15M PPO Self-Play) |
| **Dates** | 2026-11-25 – 2026-11-30 (completed) |
| **Distillation directory** | `runs/rust_v4b_m256_l6_distill` |
| **PPO self-play directory** | `runs/rust_v4b_m256_l6_15m` |
| **Pre-PPO best checkpoint** | `runs/rust_v4b_m256_l6_distill/v4b_from_v3d_best.pt` (24.47 MB) |
| **Final checkpoint** | `runs/rust_v4b_m256_l6_15m/policy_15000009.pt` (24.47 MB; **229** checkpoints saved) |
| **W&B run (15M PPO)** | `4geeolr9` (`rust_v4b_m256_l6_15m`) |
| **Architecture** | `RustFactoredPolicy` (`policy_version=3`, `width=256`, `layers=6`, `ffn_mult=3`) |
| **Parameters** | **6,403,618** (~6.40M) |
| **Observation** | Rust `rich` encoder (**88 floats/Pokémon, 1,124 total**) + frozen 32-feature static move metadata + GPU Speed/TR rank cues |
| **Hardware / Device** | Apple M4 Pro MPS GPU (desktop `num_envs=128, threads=4` -> AFK `--resume --num-envs 256 --threads 8`) |
| **Team pool** | `data/selfplay/v4_nov_meta_weighted_manifest.json` (696 unique Reg M-C teams, **1,168** weighted entries; `>=1500` Elo share `45.1%`) |
| **Holdout pool** | `data/selfplay/mc_sheet_pool_v2/holdout_manifest.json` (**88** unseen Reg M-C teams) |
| **Seed (15M PPO)** | `37301` (with `seed + completed` resume offset) |

---

## 2. Stage 1: Streaming Distillation (`selfplay/distill_rust_policy.py`)

Instead of wasting 13 hours letting a 6.40M-param network rediscover basic type matchups from scratch, we built `selfplay/distill_rust_policy.py` to stream live Rust self-play positions from our best `192×6` teacher and train the `256×6` student to match its turn moves, 90-group Team Preview probabilities, and win-chance predictions.

We ran **three progressive distillation passes**:

| Pass | Teacher -> Student Init | Waves / Games | Wall Time | LR Schedule | Turn Top-1 Agree | Preview Top-1 Agree | Preview KL | Value MAE | Eval vs Teacher / `v3c` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **Pass 1 (`v4b_init`)** | `v3c` (11M) -> scratch | 12 waves / 24,643g | **7.6 min** | `3e-4 -> 3.5e-5` | 77.8% | 52.7% | 1.807 | 0.1653 | **39.8% (-72 Elo)** vs `v3c` (+90 Elo over 13h `v4`!) |
| **Pass 2 (`v4b_polished`)** | `v3c` (11M) -> `v4b_init_best` | 24 waves / 49,317g | **14.9 min** | `1.5e-4 -> 1.5e-5` | **83.8%** | **64.6%** | 1.473 | 0.1153 | **45.7% (-30 Elo)** vs `v3c` (+131 Elo over 13h `v4`) |
| **Pass 3 (`v4b_from_v3d`)** | **`v3d` (15M)** -> `v4b_polished_best` | 24 waves / 49,422g | **13.9 min** | `1.2e-4 -> 1.5e-5` | 82.9% | 59.9% | **0.729** (cut in half!) | **0.1049** | **50.0%** wave eval vs `v3d` |

### Verified Pre-PPO Strength of `v4b_from_v3d_best.pt` (1,024 paired unseen holdout games each)
- **vs `v3c` (11M):** **`v4b` won 50.78% ± 2.85% (+5.4 Elo)** — **+167 Elo stronger than the old 13-hour 4M-game `v4` before playing a single game of PPO!**
- **vs `v3d` (15M):** `v4b` scored **48.93% ± 2.86% (-7.5 Elo)** — virtual tie with its 15M-game teacher.
- **vs `simple_heuristics` (holdout):** **86.0%** (peak **89.0%**).
- **vs `max_base_power` (holdout):** **86.0%**.

---

## 3. Stage 2: 15M-Game PPO Self-Play (`runs/rust_v4b_m256_l6_15m`)

With `v4b_from_v3d_best.pt` already at full 15M-game parity and all 5 post-`v4` trainer bugs fixed, `v4b` completed **15,000,009 games** of self-play (`W&B 4geeolr9`).

### Hyperparameters & Config

| Parameter | Value | Why |
| --- | --- | --- |
| **Init checkpoint** | `runs/rust_v4b_m256_l6_distill/v4b_from_v3d_best.pt` | Starts at 15M-game skill instead of random |
| **Target games** | **15,000,000** (`15,000,009` completed) | Gives the 2× larger 6.40M brain enough runway to surpass `192×6` |
| **Learning rate** | **`2e-5 -> 3e-6`** (cosine) | Gentle warm-start rate so PPO refines without destabilizing distilled weights |
| **Weight decay** | **`0.01`** (decoupled `AdamW`) | Restored post-`v4` regularization on linear weights |
| **Batch / Update** | `games_per_update=1024`, `batch_size=512`, `epochs=2` | Proven stable update size |
| **GAE / Discount** | `gamma=1.0`, `gae_lambda=0.95` | Undiscounted return matching BCE win-probability value head |
| **KL guardrail** | `target_kl=0.025` (checked per minibatch) | Prevented trust-region blowups (**213** minibatch KL early-stops across 14,702 updates) |
| **League & Anchors** | `league_size=32`, `snapshot_games=65,536`, `snapshots_per_wave=2`, `pfsp_ema_games=1000.0`, `anchor_fraction=0.10` | Wider 32-snapshot league prevented cyclical forgetting over 15M games |
| **Eval cadence** | `eval_every=65,536` (100g Rust baselines), `vgc_eval_every=262,144` (40g Python `vgc`) | Tracked steady progress without slowing throughput |

### Completed Training Metrics (`15,000,009` games, `0` crashes, `0` MPS leaks)

| Metric | Start | Peak / Min | Last-50 / Last-10 Avg | Final (`15M`) |
| --- | --- | --- | --- | --- |
| **Win-chance accuracy (`value_accuracy`)** | 73.30% | **79.09%** | 76.56% | 75.61% |
| **Value loss (BCE)** | 0.4929 | **0.4149** (min) | 0.4500 | 0.4624 |
| **Policy update size (`approx_kl`)** | 0.0106 | 0.0151 (max) | **0.0014** | 0.0014 |
| **Decision randomness (`entropy`)** | 1.3631 | 1.3915 (max) | 0.8855 | 0.8853 |
| **Avg battle length (`mean_turns`)** | 7.57 | 8.58 | 7.83 | 7.73 |
| **Throughput (`games_per_sec`)** | 63.98 | **109.22** | 68.43 | — |
| **vs `anchors` (`simple_heuristics`, train)** | 76.7% | **95.1%** @12.84M | 86.6% | 86.2% |
| **vs `max_base_power` (100g holdout)** | 90.0% | **98.0%** @7.32M | 93.4% | 95.0% |
| **vs `simple_heuristics` (100g holdout)** | 77.0% | **90.0%** @9.50M | 83.5% | 83.0% |
| **vs Python `vgc` 2-ply (40g holdout)** | 70.0% | **87.5%** @5.80M | 72.5% | 67.5% |

Both `policy_version=3` feature projections learned strongly (`move_meta_proj` RMS `0.0973`, `speed_proj` RMS `0.2613`).

---

## 4. Paired Offline Head-to-Head & Team Gauntlet

- **vs `v3c` (11M, 1593-peak) on all 88 unseen holdout teams (1,024g):** **`58.30% ± 3.02% (+58.2 Elo)`** — a **+219 Elo** turnaround over cold-start `v4` (`28.3% / -161 Elo`).
- **vs `v3d` (15M) on all 88 unseen holdout teams (1,024g):** **`56.93% ± 3.03% (+48.5 Elo)`** (`0M 48.9% -> 4.7M 51.4% -> 8M 56.25% -> 12M 59.77% -> 15M 56.93%`; direct `15M vs 12M` = `50.39% ± 3.06%`).
- **vs `v4b` Day-0 distilled start (`v4b_from_v3d_best.pt`, 512g):** **`58.40% ± 4.27% (+58.9 Elo)`** pure PPO gain.
- **vs `v3c` / `v3d` on High-Elo Meta `w>=3` teams (1,024g each):** **`68.75% (+137.0 Elo)`** vs `v3c`, **`64.75% (+105.6 Elo)`** vs `v3d`.
- **vs `v3c` in `mc_ladder_01` mirrors (512g):** **`92.77% ± 2.24% (+443.3 Elo)`**.
- **48-game `mc_ladder_01` live `rust-search` Team Gauntlet:** **`27.0/48 (56.25%)`** baseline, rising to **`31.0/48 (64.58%)`** after Phase 1–2 live-search fixes (`trick_room_farig` 6–0, `psyspam_balance` 6–0, `sun_rain_screens` 2–4, `perish_control` 2–4, 4 unseen holdouts 15–9).

---

## 5. Live Public Reg M-C Ladder Confirmation (`90` games across 3 sessions)

All three 30-game sessions used `teams/mc_ladder_01.packed.txt`, rejected Open Team Sheets, and logged **`0` fallbacks / `0` errors**:

| Session | Live Search Config | Record | Elo (Start -> Peak -> End) | Avg Opp | Key Matchup Notes |
| --- | --- | --- | --- | --- | --- |
| `20261129T172131Z` (30g) | Track A `10w` Matrix | **15–15 (50.0%)** | 1487 -> **1501** -> ~1490 | 1447 | `4–2` vs `SunRainCoach`, `0–4` vs `bot_ruleBased`, `11–9` vs rest |
| `20261129T211426Z` (30g) | Track A `10w` Matrix | **15–15 (50.0%)** | 1398 -> 1449 -> ~1368 | 1400 | Upset **1735 `SilverGale24`** in 7 turns; `1–7` vs `SunRainCoach`, `14–8` vs rest |
| `20261130T064217Z` (30g) | Phase 1–2 (`61k`-style scouting + preview guard) | **16–14 (53.3%)** | 1351 -> **1493** -> 1474 | 1400 | **`14–4 (77.8%)` vs non-Archaludon** (incl. 1728 `SilverGale24`); `2–10` vs Archaludon (`0–6` Rain+Archaludon due to `weather_blocked` guard) |

**Post-mortem takeaway:** Phase 1–2 scouting fixed non-Archaludon matchups (`77.8%`), while Session #3 exposed the non-universal `weather_blocked` preview guard that crippled Rain+Archaludon responses. Removing that guard (PR #60) and adding deterministic fog-safe physics/status eyes led directly to **`v4c`**.
