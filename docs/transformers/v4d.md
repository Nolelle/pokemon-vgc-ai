# Transformer v4d (`rust_v4d_m256_l6_regmd`)

> **Takeaway:** `v4d` adapted our `6.42M`-parameter `policy_version=4` Transformer from Reg M-C (`v4c`) to **Regulation M-D** (`gen9championsvgc2026regmd`) via `expand_dex_embeddings` (`318 -> 319` abilities for Mega Tatsugiri's `Special Order`) and **3,000,001 PPO self-play games** (`23.0M` cumulative `256×6` games) on a Reg M-D-weighted 973-team manifest. Pure neural `v4d` beat `v4c` by **`+109.3` to `+163.0` Elo** across every Reg M-D benchmark (**65.23%** on unseen Reg M-D OTS holdouts, **67.77%** across all 39 real Reg M-D OTS teams, **71.88%** on `md_ladder_01` vs `md_ladder_02`) with zero forgetting on Reg M-C (**51.76% / +12.2 Elo**), and swept **`38–22 (63.3%)`** across **60 live public Reg M-D ladder games** (`1117 -> peak 1456 Elo`, **`0` fallbacks / `0` errors**, upsetting a `1593`-Elo opponent).

---

## 1. Quick Specs

| Field | Value |
| --- | --- |
| **Generation** | `v4d` (Reg M-D warm-started `policy_version=4` on `256×6`) |
| **Dates** | 2026-12-05 – 2026-12-06 |
| **Run directory** | `runs/rust_v4d_m256_l6_regmd` |
| **Warm-start parent** | `runs/rust_v4c_m256_l6_5m/policy_5000000.pt` (expanded via `expand_dex_embeddings`) |
| **Final checkpoint** | `runs/rust_v4d_m256_l6_regmd/policy_3000001.pt` (24.52 MB / 25,711,102 bytes; **183** checkpoints saved) |
| **W&B run** | `rust_v4d_m256_l6_regmd` (online, resumed at 1.07M -> 3.00M) |
| **Architecture** | `RustFactoredPolicy` (`policy_version=4`, `width=256`, `layers=6`, `ffn_mult=3`) |
| **Parameters** | **6,416,418** (~6.42M; `dex_sizes={'species': 1388, 'moves': 851, 'abilities': 319, 'items': 581}`) |
| **Observation** | Rust `rich` encoder (**95 floats/Pokémon, 1,208 total**) + 48-dim move rulebook + 8-dim Speed + 12-dim Combat Physics + 8-dim Move Matchups |
| **Hardware / Device** | Apple M4 Pro MPS GPU (desktop `num_envs=128, threads=4` 0–1.07M / AFK `num_envs=256, threads=8` 1.07M–3.00M) |
| **Training games** | **3,000,001** new games (**23.0M** cumulative `256×6` PPO after `v4b` 15M + `v4c` 5M) |
| **Team pool** | `data/selfplay/v4d_regmd_weighted_manifest.json` (973 validated teams, **1,433** weighted entries: 30 M-D OTS @ w=8, 250 M-D synth @ w=2, 693 M-C meta @ w=1) |
| **Holdout pool** | `data/selfplay/md_holdout_manifest.json` (**9** unseen real Reg M-D OTS teams; `0` 6-species overlap) |

---

## 2. What Changed from `v4c`

- **Showdown `7aa073fb2` + `pikapro 0.3.0` (`patches/pikapro/0001`–`0003`):** Ported Reg M-D Champions mechanics (`Special Order`, Commander `commanded`/`commanding` spread-target exclusion, `Choice Band`/`Choice Specs`/`Assault Vest`/`Toxic Boost`/`Dragon Energy`/`Crush Grip`/`Flash Fire` combat physics).
- **Automatic dex expansion (`94441c7`):** Expanded `ability_emb` cleanly from `318 -> 319` (`Special Order` initialized at norm `0.000` -> trained to active norm **`0.377`** by 3.0M games) while keeping all prior Reg M-C knowledge intact.
- **Refreshed Reg M-D opponent priors (`b3a6cd3`):** Rebuilt `data/usage/set_priors.json` across **289** species from **1,797** rated (`>=1200`) Reg M-D replays (`2026-12-02`–`2026-12-06`) + **39** validated Reg M-D OTS teams + **106** Reg M-C fallback species.

---

## 3. Training Hyperparameters & Metrics (`3,000,001` games)

- **Config:** `lr 2e-5 -> 3e-6` (cosine), `gamma=1.0`, `gae_lambda=0.95`, `weight_decay=0.01` (decoupled `AdamW`), `target_kl=0.025`, `league_size=24`, `pfsp_ema_games=1000.0`, `anchor_opponent=simple_heuristics` (`anchor_fraction=0.1`), `seed=37301`, `0` crashes.
- *(Note: row `3,000,001` was a 10-game tail remainder; `2,999,953` was the last full 1,024-game batch.)*

| Metric | Start | Peak / Min | Last-50 / Last-5 Avg | Final Full Batch / End |
| --- | --- | --- | --- | --- |
| **Win-chance accuracy (`value_accuracy`)** | 75.88% | **80.58%** | 77.01% (L50) | 77.10% |
| **Value loss (BCE)** | 0.4569 | **0.4122** (min @2.58M) | 0.4498 (L50) | 0.4366 |
| **Policy update size (`approx_kl`)** | 0.0118 | — | **0.0012** (L50) | 0.0011 (`0.0009` @3M) |
| **Decision randomness (`entropy`)** | 0.9158 | — | 0.9222 (L50) | 0.9122 |
| **Avg battle length (`mean_turns`)** | 7.52 | 8.48 | 7.42 (L50) | 7.39 |
| **Throughput (`games_per_sec`)** | 62.54 | **92.78** (@1.58M) | 67.25 (L50) | 68.90 |
| **vs `anchors` (`simple_heuristics`, train)** | 74.3% | **95.1%** (@2.50M) | 85.7% (L5) | — |
| **vs `max_base_power` (100g M-D holdout)** | 93.0% | **98.0%** (@2.20M) | 94.0% (L5) | **95.0%** |
| **vs `simple_heuristics` (100g M-D holdout)** | 81.0% | **97.0%** (@2.72M) | **93.2%** (L5) | **93.0%** |
| **vs Python `vgc` 2-ply (40g M-D holdout)** | 70.0% | **87.5%** (@0.52M) | **83.0%** (L5) | **80.0%** |

---

## 4. Direct Pure-Neural Head-to-Head vs `v4c (5M)` (MPS, Seat-Swapped)

| Matchup / Pool | Games | `v4d` Score | Win Rate (± 95% CI) | Elo Delta |
| --- | --- | --- | --- | --- |
| **Reg M-D Unseen Holdout (9 real OTS teams)** | 1,024 | 668 / 1,024 | **65.23% ± 2.92%** | **+109.3 Elo** |
| **Reg M-D All Real OTS (39 teams)** | 1,024 | 694 / 1,024 | **67.77% ± 2.86%** | **+129.1 Elo** |
| **`md_ladder_01` vs `md_ladder_02`** | 512 | 368 / 512 | **71.88% ± 3.89%** | **+163.0 Elo** |
| **Reg M-C Unseen Holdout (88 teams, forgetting check)** | 512 | 265 / 512 | **51.76% ± 4.33%** | **+12.2 Elo** |

---

## 5. Live Public Reg M-D Ladder Confirmation (`60` games, `2026-12-06`)

Both 30-game sessions used **`v4d`** (`runs/rust_v4d_m256_l6_regmd/policy_3000001.pt`) + default `"matrix"` `rust-search` with `teams/md_ladder_01.packed.txt`, refreshed Reg M-D priors (`set_priors.json`), and rejected Open Team Sheets:

| Session | Record | Elo (Start -> Peak / G30) | Avg Opp (Range) | Fallbacks / Errors | Latency (Median / p95 / Max) |
| --- | --- | --- | --- | --- | --- |
| `20261206T165031Z` (30g) | **20–10 (66.7%)** | 1117 -> **1313+** (won G30) | 1187.2 (`1080–1381`) | `0` / `0` | `823ms` / `1650ms` / `2474ms` (`n=295`) |
| `20261206T214024Z` (30g) | **18–12 (60.0%)** | 1221 -> **1456 peak** -> 1414 entering G30 | 1390.8 (`1124–1593`) | `0` / `0` | `959ms` / `2205ms` / `6302ms` (`n=341`) |
| **Combined (60g)** | **38–22 (63.3%)** | **1117 -> 1456 peak** | **1287.3 (`1080–1593`)** | **`60/60` clean / `0` errors (`636` decisions)** | **Sub-second median** |

Notable Run #1 & #2 matchups: beat `SunRainCoach` at **`1593` Elo** (`3–6` vs `SunRainCoach` avg `1515`), split `1–1` vs `ChamPPO` (`1526` avg, won at `1518`), beat `0missvgc` `2–0` (`1379`, `1381`), beat `GabsterMasterVGC` (Dondozo+Tatsugiri+Latios+Heatran) `1–0`, went `6–2` vs Archaludon in Run #2 (`4–1` in Run #1), `4–1` vs Regidrago in Run #1, and **`14–5 (73.7%)`** against all opponents outside `SunRainCoach`/`ChamPPO` in Run #2.

---

## 6. Next: Phase D Search-to-Policy Distillation (`v4e`)

`v4d` (`runs/rust_v4d_m256_l6_regmd/policy_3000001.pt`) is our **current promoted main checkpoint**. Next: run **Phase D AlphaZero-style search-to-policy distillation** (`selfplay/distill_search_rust.py`), using our 2-turn regularized `"matrix"` lookahead search and `search_teampreview_rust` as a fog-safe teacher to sharpen `v4d`'s raw policy and calibrated win-probability estimates toward 1700+ live Reg M-D Elo.
