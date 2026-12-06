# Transformer v4c (`rust_v4c_m256_l6_5m`)

> **Takeaway:** `v4c` upgraded `v4b` (`15M`) losslessly (`--upgrade-to-v4`) to `policy_version=4`, giving the `256×6` (**6.42M-param**) Transformer deterministic fog-safe "eyes" over a **95-column (1,208-float)** rich observation (Unburden/Flash Fire/Imprison/Taunt/Encore/Disable/Throat Chop countdowns, 48-class move rulebook, `2×` Speed & Post-Mega Speed, Combat Physics, and Move Matchups) and trained **5,000,000 more PPO games**. Together with removing the non-universal `weather_blocked` preview guard (PR #60), `v4c` swept every offline benchmark (**75.0%** Team Gauntlet vs `v4b`'s `64.6%`, **59.4% / ~+66 Elo** search-vs-search over `v4b`) and jumped to **42–18 (70.0%, peak 1573 Elo)** on the live public Reg M-C ladder.

---

## 1. Quick Specs

| Field | Value |
| --- | --- |
| **Generation** | `v4c` (`policy_version=4` Deterministic Eyes on `256×6`) |
| **Dates** | 2026-12-01 – 2026-12-03 |
| **Run directory** | `runs/rust_v4c_m256_l6_5m` |
| **Warm-start parent** | `runs/rust_v4b_m256_l6_15m/policy_15000009.pt` (15M `v4b`, upgraded via `--upgrade-to-v4`) |
| **Final checkpoint** | `runs/rust_v4c_m256_l6_5m/policy_5000000.pt` (24.52 MB / 25,710,078 bytes; **77** checkpoints saved) |
| **W&B run** | `n93lvxv9` (`rust_v4c_m256_l6_5m`) |
| **Architecture** | `RustFactoredPolicy` (`policy_version=4`, `width=256`, `layers=6`, `ffn_mult=3`) |
| **Parameters** | **6,423,458** (~6.42M) |
| **Observation** | Rust `rich` encoder (**95 floats/Pokémon, 1,208 total**) + 48-dim move rulebook + 8-dim Speed + 12-dim Combat Physics + 8-dim Move Matchups |
| **Hardware / Device** | Apple M4 Pro MPS GPU (desktop `num_envs=128, threads=4` / AFK `num_envs=256, threads=8`) |
| **Training games** | **5,000,000** new games (**20.0M** cumulative PPO on `256×6` after `v4b`) |
| **Team pool** | `data/selfplay/v4_nov_meta_weighted_manifest.json` (696 unique Reg M-C teams, **1,168** weighted entries; 0 holdout overlap) |
| **Holdout pool** | `data/selfplay/mc_sheet_pool_v2/holdout_manifest.json` (**88** unseen Reg M-C teams) |

---

## 2. What We Built & Changed from `v4b`

- **Removed non-universal preview guard (PR #60, `5862c19`):** deleted `weather_blocked`, `weather_drop_penalty`, and `_opponent_has_weather_setter` from `src/vgc/rl/rust_search.py` after `v4b` Run #3 showed it hurting Rain+Archaludon team preview.
- **Phase A — Deterministic Rust/GPU "Eyes" (`RUST_POLICY_VERSION = 4`):**
  - Expanded `pikapro`'s `rich.rs` encoder (`patches/pikapro/0001-rich-encoder-and-patch-public.patch`) from **88 -> 95** floats/mon (**1,124 -> 1,208** total), adding fog-safe `vol_unburden` (`PublicVolatiles::ITEM_LOST_THIS_STINT`), `vol_flash_fire`, `vol_imprison`, `taunt_turns`, `encore_turns`, `disable_turns`, and `throat_chop_turns`, plus `flash_fire`/`imprison` syncing in `patch_public`.
  - Added **48-dim static move rulebook**, **8-dim Speed** (`2×` Unburden, `2×` Surge Surfer, `0.5×` Iron Ball, same-turn Post-Mega Speed gated by `foe.mega_used`, Magic Room & Neutralizing Gas awareness), **12-dim Combat Physics** (Burn/Guts, Huge/Pure Power, Weather/Terrain/Screens, Groundedness, Neutralizing Gas), and **8-dim Move Matchups** (`4x`/`0x`/ability/terrain immunities, STAB, Prankster vs Dark & Psychic Terrain, Armor Tail, Gravity & Iron Ball grounding vs Levitate/Earth Eater).
  - Zero-amnesia `upgrade_v3_to_v4` transfer initialized all new columns to `0.000` Day-0 drift across 123 clean boards; after 5M games, all new projections learned active weights (`move_matchup_proj` RMS `0.0230`, `mon_scalars[:, 72:]` RMS `0.0097`, `combat_phys_proj` RMS `0.0081`, `speed_proj[:, 4:]` RMS `0.0053`, `move_meta_proj[:, 32:]` RMS `0.0048`).
- **Reg M-D forward compatibility (`94441c7`):** `load_rust_policy(..., auto_expand_dex=True)` calls `expand_dex_embeddings` automatically when `champions_dex_sizes` grows (verified expanding `v4c` `abilities: 318 -> 319` for Reg M-D's `Special Order`).

---

## 3. Training Hyperparameters & Metrics (`5,000,000` games)

- **Config:** `lr 2e-5 -> 3e-6` (cosine), `gamma=1.0`, `gae_lambda=0.95`, `weight_decay=0.01` (decoupled `AdamW`), `target_kl=0.025` (**1,229** minibatch KL early-stops across 4,931 updates), `league_size=32`, `pfsp_ema_games=1000.0`, `0` crashes.

| Metric | Start | Peak / Min | Last-50 / Last-10 Avg | Final (`5M`) |
| --- | --- | --- | --- | --- |
| **Win-chance accuracy (`value_accuracy`)** | 75.89% | **78.88%** | 76.30% | 75.96% |
| **Value loss (BCE)** | 0.4563 | **0.4166** (min) | 0.4555 | 0.4622 |
| **Policy update size (`approx_kl`)** | 0.0133 | 0.0182 (max) | **0.0012** | 0.0011 |
| **Decision randomness (`entropy`)** | 0.8770 | 1.0965 (max) | 0.8897 | 0.8937 |
| **Avg battle length (`mean_turns`)** | 7.56 | 8.59 | 7.73 | 7.52 |
| **Throughput (`games_per_sec`)** | 66.05 | **108.40** | — | — |
| **vs `anchors` (`simple_heuristics`, train)** | 86.7% | **95.3%** @4.92M | 87.2% | 89.7% |
| **vs `max_base_power` (100g holdout)** | 90.0% | **96.0%** @1.85M | 90.1% | 93.0% |
| **vs `simple_heuristics` (100g holdout)** | 81.0% | **87.0%** @2.90M | 79.7% | 83.0% |
| **vs Python `vgc` 2-ply (40g holdout)** | 65.0% | **85.0%** @2.63M | **76.7%** | 75.0% |

---

## 4. Paired Offline Head-to-Head, Gauntlet & Phase C Search Benchmarks

- **Pure neural (`VecEnv`) vs `v4b (15M)`:**
  - **88 unseen holdout teams (1,024g):** **`526.0/1024 (51.37% ± 3.06%, +9.5 Elo)`** (`2.64M 51.17% -> 3.90M 50.39% -> 5.00M 51.95%` on 512g checkpoints).
  - **153 High-Elo Meta `w>=3` teams (1,024g):** **`526.0/1024 (51.37%, +9.5 Elo)`**.
  - **`mc_ladder_01` mirrors (512g):** **`259.0/512 (50.59%, +4.1 Elo)`**.
- **48-game `mc_ladder_01` live `rust-search` Team Gauntlet:** **`36.0/48 (75.0%)`**, `CI95 [0.6265, 0.8735]` (up from `v4b`'s `31.0/48 / 64.6%`: `perish_control` 5–1, `trick_room_farig` 5–1, `sun_rain_screens` 3–3, `psyspam_balance` 4–2, 4 unseen holdouts **19–5**).
- **Paired Search-vs-Search vs `v4b` (`32g` unseen holdouts, `6w × 6a × 2s × 1000i`):** **`v4c + search` beat `v4b + search` 19.0/32 (59.38%, ~+66 Elo)**, `CI95 [0.410, 0.778]`, `preview_p50=0.179s`, `turn_p50=0.252s`, `turn_p95=0.475s`.
- **Phase C search depth & SM-MCTS / Hybrid benchmarks on `v4c`:**
  - Unbranched lookahead depth sweep (24g each vs 2-turn baseline): `1-turn 45.8%`, `3-turn 41.7%`, `4-turn 41.7%`, `5-turn 37.5%`, `6-turn 33.3%`, `2-turn + 2×2 Nash 50.0%` — confirmed 2-turn unbranched rollout is optimal.
  - Pure SM-MCTS (`--rust-search-mode mcts`): `37.5%` (64 sims) -> `40.6%` (128 sims) -> `43.8%` (192 sims) vs 2-turn Matrix over 32 holdout games.
  - Hybrid Turn-1 Nash + `3×3` SM-MCTS (`--rust-search-mode hybrid`, 48 sims/cell): **`17–15 (53.12%, +21.7 Elo)`** on 32 holdouts (`p50=1.12s`), but `27.0/48 (56.25%)` vs Matrix's `36.0/48 (75.0%)` on the Team Gauntlet — so `"matrix"` stays the production default.

---

## 5. Live Public Reg M-C Ladder Confirmation (`60` games, `2026-12-03`)

Both 30-game sessions used `v4c` (`policy_5000000.pt`) + default `"matrix"` `rust-search` with `teams/mc_ladder_01.packed.txt`, `2026-11` chaos spreads, and `61k`-replay priors (rejected Open Team Sheets):

| Session | Record | Elo (Start -> Peak -> G30) | Avg Opp (Range) | Fallbacks / Errors | Latency (Median / p95) |
| --- | --- | --- | --- | --- | --- |
| `20261203T183539Z` (30g) | **22–8 (73.3%)** | 1327 -> **1494** (entering G30, +won G30) | 1342.2 (`1106–1577`) | `0` / `0` | Preview `618ms`, Turn `1263ms` (`2111ms`) |
| `20261203T205129Z` (30g) | **20–10 (66.7%)** | 1493 -> **1573** -> 1497 | 1367.4 (`1187–1580`) | `2` clock-guard (1 game) / `0` | Preview `664ms`, Turn `1203ms` (`2105ms`) |
| **Combined (60g)** | **42–18 (70.0%)** | 1327 -> **1573 peak** | **1354.8** | **59/60 clean / `0` crashes** | Preview `644ms`, Turn `1232ms`, Forced `196ms` |

---

## 6. Regulation M-D Readiness & Next (`v4d`)

`v4c` is our current promoted main checkpoint (`runs/rust_v4c_m256_l6_5m/policy_5000000.pt`), automatically expanded (`abilities: 318 -> 319`) for Reg M-D (`gen9championsvgc2026regmd`, `pikapro 0.3.0` patches `0001`–`0003`, Showdown `7aa073fb2`). Next: run the Day-0 Reg M-D ladder probe on `teams/md_ladder_01.packed.txt` / `md_ladder_02.packed.txt`, warm-start **`v4d`** on `data/selfplay/v4d_regmd_weighted_manifest.json` (`973` teams, `9`-team unseen `md_holdout_manifest.json`), and proceed to Phase D search-to-policy distillation.
