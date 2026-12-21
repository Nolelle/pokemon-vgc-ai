# Rust VecEnv RL & Live Lookahead Search Architecture

*Last updated: 2026-12-21*

This document describes the active playing and training architecture of `pokemon-vgc-ai`
for **Pokemon Showdown Champions VGC 2026 Reg M-D** (`gen9championsvgc2026regmd`, Showdown
commit pinned in `data/champions/mechanics_catalog.json`: **422** species/formes, **178** legal
items, **520** moves, **228** abilities).

**Current champion:** `v4f-sd2` Wave 4 (`runs/rust_v4f_sd2_phase_d_v2/policy_wave_0004.pt`). `v4g` and
`v4g-sd1` did not beat it. V5 is experimental; see [`v5_master_plan.md`](v5_master_plan.md).

## Why this architecture

Earlier phases drove Pokemon Showdown's Node.js simulator one turn at a time over IPC,
capping self-play throughput to tens of games per minute. Inspired by MikuMiku-style
self-play + search (see [`archive/mikumiku_replication_pilot.md`](archive/mikumiku_replication_pilot.md)),
we moved self-play and live lookahead to a patched Rust Champions battle simulator
(`pikapro 0.3.0`, `v0.3.0-vgc-patched` @ `eacb6751` with three stacked patches):

- [`patches/pikapro/0001-rich-encoder-and-patch-public.patch`](../patches/pikapro/0001-rich-encoder-and-patch-public.patch):
  95-col rich encoder, `ITEM_LOST_THIS_STINT`, `patch_public` (`flash_fire`, `imprison`,
  `commanded`/`commanding` Commander linking), and Showdown Flash Fire & Order Up fixes.
- [`patches/pikapro/0002-transform-last-resort-transient-formes.patch`](../patches/pikapro/0002-transform-last-resort-transient-formes.patch):
  `used_moves`, `forme_transient`, `transform_into`/`transform_moves`, and Last Resort /
  Transform / Yawn mirror parity.
- [`patches/pikapro/0003-champions-commanding-targets.patch`](../patches/pikapro/0003-champions-commanding-targets.patch):
  Showdown `7aa073fb2` Champions Commander spread-target exclusion.

Key characteristics:

- **Training throughput:** ~64–109 full doubles games/sec on Apple Silicon (M4 Pro MPS) for
  `256×6` (`v4b`/`v4c`), making multi-million-game self-play runs practical overnight.
- **Live lookahead speed:** ~1.23s median/turn (`p95 ~2.11s`) on the live Reg M-C ladder for
  10-world determinized 2-turn lookahead search directly in Rust with unified cross-world MPS
  GPU batching, plus ~0.64s median for Rust Team Preview lookahead search (~0.25s/turn at
  6-world offline benchmark width).
- **Verified Reg M-D simulator parity:** **2,200/2,200 (100%)** and **1,084/1,084 (100%,
  post-patch-0003)** mirror fidelity (`offline/audit_rust_mirror_fidelity.py`), **30/30**
  exact Showdown vs `pikapro 0.3.0` parity (`offline/check_replica_engine.py`), and **40**
  fuzz battles (**860** steps, **66** preview + **1,280** turn decisions, **0** bugs via
  `offline/fuzz_rust_stack.py`).

## Components

### 1. Neural policy & value network (`src/vgc/rl/rust_policy.py`)
- **`RUST_POLICY_VERSION = 4`** (`RustFactoredPolicy`, backwards-compatible with v2/v3
  checkpoints via `--upgrade-to-v3` and lossless zero-amnesia `upgrade_v3_to_v4`): a
  move-order and team-slot equivariant Transformer (`256×6`, `ffn_mult=3`, **6.42M
  parameters** for `v4c`; `192×6`, `ffn_mult=2`, **3.32M–3.33M** for `v3`–`v3d`).
- **Dex auto-expansion:** `load_rust_policy(..., auto_expand_dex=True)` calls
  `expand_dex_embeddings` automatically when `champions_dex_sizes` grows across
  regulations (e.g., expanding `v4c`'s `abilities` embedding `318 -> 319` for Reg M-D's
  `Special Order`).
- **Inputs (95 floats/mon, 1,208 total):** rich fog-safe per-Pokemon tokens from
  `encode_battle_state_rich` (species, items, abilities, moves, HP, status, boosts,
  volatiles, public turn counters including `vol_unburden` via `ITEM_LOST_THIS_STINT`,
  `vol_flash_fire`, `vol_imprison`, `taunt_turns`, `encore_turns`, `disable_turns`,
  `throat_chop_turns`, `commanded`/`commanding`, 8-turn extenders, field/side conditions,
  and unbrought opponent preview rows).
- **Built-in v4 deterministic domain cues:**
  - Frozen **48-feature static move rulebook** from `data/champions/moves.json`.
  - GPU-computed fog-safe **8-dim effective Speed** cues (`2×` Unburden, `2×` Surge
    Surfer, `0.5×` Iron Ball, same-turn Post-Mega Speed gated by `foe.mega_used`, Magic
    Room & Neutralizing Gas awareness, Trick Room move-order ranks).
  - **12-dim Combat Physics** cues (Burn/Guts, Huge/Pure Power, Weather/Terrain/Screens,
    Groundedness, Neutralizing Gas, plus Reg M-D `Choice Band`/`Choice Specs`/`Assault Vest`/
    `Toxic Boost`).
  - **8-dim Move Matchup** cues (`4x`/`0x`/ability/terrain immunities, STAB, Prankster vs
    Dark & Psychic Terrain, side-wide Armor Tail, Gravity & Iron Ball grounding vs
    Levitate/Earth Eater).
- **Outputs:**
  - **90-group permutation-invariant Team Preview head** with `LayerNorm`.
  - Semantic move/switch action heads with **Slot 0 -> Slot 1 conditioning**.
  - Calibrated scalar win-probability value head (BCE loss).

### 2. Self-play & distillation trainers (`selfplay/train_rust_vec.py`, `distill_rust_policy.py`, `distill_search_rust.py`)
- **Streaming neural distillation (`selfplay/distill_rust_policy.py`):** trains a larger
  student (`256×6`) on live Rust self-play positions from a `192×6` teacher (used for `v4b`:
  reached full 15M-game `v3d` parity in 13.9 minutes before PPO Game #1).
- **Phase D search-to-policy distillation (`selfplay/distill_search_rust.py`):** AlphaZero-
  style Expert Iteration loop that uses fog-safe 2-turn regularized `"matrix"` search
  (`search_public_rust`) and Team Preview search (`search_teampreview_rust`) as teachers to
  distill sharper Slot 0 / conditional Slot 1 policies, Team Preview distributions, and
  blended search/outcome values back into the starting model (`v4f` for the champion) (`KL(pi_search || p_theta)` + frozen
  `ref_policy` KL anchor + sliding replay buffer).
- **Vectorized PPO self-play (`selfplay/train_rust_vec.py`):** plays against a **PFSP
  (Prioritized Fictitious Self-Play)** pool of historical checkpoints plus native Rust
  `simple_heuristics` anchors, with `--init-from`, `--upgrade-to-v3`/`--upgrade-to-v4`,
  `--use-manifest-weights`, and atomic `--resume` (`seed + completed` RNG offset).
- **Post-`v4` trainer configuration:** undiscounted `--gamma 1.0`, decoupled `AdamW`
  weight decay (`0.0` on embeddings/LayerNorm/biases), minibatch-checked `target_kl=0.025`,
  MPS cache cleanup + 64-row micro-batching, multi-snapshot waves (`--snapshots-per-wave 2`),
  and widened PFSP EMA (`pfsp_ema_games=1000.0`, `league_size=32`).
- **Reg M-D weighted team pool (`v4d`):**
  [`data/selfplay/v4d_regmd_weighted_manifest.json`](../data/selfplay/v4d_regmd_weighted_manifest.json)
  — **973** validated teams (total weight **1,433**: **30** Reg M-D OTS teams at `w=8`,
  **250** synthesized Reg M-D teams at `w=2`, **693** Reg M-C meta teams at `w=1`), with
  **0** 6-species overlap against the **9** unseen Reg M-D OTS holdout teams in
  [`data/selfplay/md_holdout_manifest.json`](../data/selfplay/md_holdout_manifest.json).
- **Champion team pool (`v4f-sd2`):** `data/selfplay/v4f_sd2_regmd_weighted_manifest.json`, **1,077**
  unique teams (total weight **2,009**), holdout-safe.
- **Reg M-D opponent set priors:** [`data/usage/set_priors.json`](../data/usage/set_priors.json),
  built across **291** species from **9,850** rated (`>=1200`) Reg M-D replays + **154** Reg M-D
  OTS teams, with Reg M-C fallback species (Reg M-C backup at
  [`data/usage/set_priors_regmc.json`](../data/usage/set_priors_regmc.json); chaos stats
  prefer `gen9championsvgc2026regmd-1760.json` and fall back to `regmc-1760` until Jan 2027).

### 3. Live Team Preview + 2-turn regularized search (`src/vgc/rl/rust_search.py`, `src/vgc/rl/rust_mcts.py`)
- Runs at live decision time (`--policy-mode rust-search`) without reading any private
  opponent state (fog-safe public snapshot only; verified invariant to hidden opponent
  mutations on both `p1` and `p2`).
- **Team Preview Search (`search_teampreview_rust`):** lead-first opponent world allocation
  (top-6 neural + top-4 hybrid leads), 6 deterministic matchup seeds, deduplicated
  `(lead2, back2)` candidates with setter-diversity guard, and confidence-scaled prior
  regularization (legacy weather-drop guard removed in PR #60; opt-out via
  `--no-rust-preview-search`).
- **In-battle Search (`search_public_rust`, default `--rust-search-mode matrix`):** defaults
  to **`10w × 8a × 4s × 2000 iters`** with uncapped `3×3×3` hypothesis axes, marginal-first
  world diversity, unified cross-world MPS GPU batching, root tail-noise pruning (`<10%`,
  argmax `>=85%`), Slot-0 plan diversity, adaptive `+2` turn Perish Song rollout extension,
  Zoroark-Hisui Illusion faint guard, Pawmot Revival Blessing `reviving=True` fallback, and
  symmetric public-knowledge tracking (`BattleMemory` + `RustWorldRoot.encode_obs`).
- **Phase C search benchmarks (`v4c`, `feat/phase-c-sm-mcts` & `feat/phase-c-hybrid-search`):**
  - Unbranched depth sweep (`24` paired holdout games/variant vs 2-turn baseline) confirmed
    2-turn unbranched rollout is optimal: `1-turn 45.8%`, `3-turn 41.7%`, `4-turn 41.7%`,
    `5-turn 37.5%`, `6-turn 33.3%`, `2-turn + 2×2 Nash 50.0%`.
  - Pure Decoupled-PUCT SM-MCTS (`--rust-search-mode mcts`) scaled from `37.5%` (64 sims)
    -> `40.6%` (128 sims) -> `43.8%` (192 sims) vs 2-turn Matrix over 32 holdout games.
  - Hybrid Turn-1 Nash Matrix + selective `3×3` SM-MCTS refinement (`--rust-search-mode
    hybrid`) scored `17–15 (53.12%, +21.7 Elo)` vs 2-turn Matrix at `48` sims/cell (`p50
    1.12s`), but regressed on the 48-game Team Gauntlet (`27.0/48 = 56.25%` vs `v4c`
    Matrix's `36.0/48 = 75.0%`). `"matrix"` remains the production default while `"mcts"` and
    `"hybrid"` stay available as opt-in flags.

## Measured progression (`v1` -> `v4f-sd2`)

Full per-generation reports live in [`docs/transformers/README.md`](transformers/README.md).
All live ladder runs below rejected Open Team Sheets:

| Generation | Training | Live Search | Public Ladder | Peak Elo | Notes |
| --- | --- | --- | --- | --- | --- |
| `v1` | 500k Python replica (`128×4`) | 1-turn `rust-search` | 17–13 (M-C) | **1255** | First live neural baseline |
| `v3` | 3.0M Rust (`192×6`, `v2`, 379 teams) | 1-turn `rust-search` | 16–14 (30g, M-C) | **1346** | Native Rust `VecEnv` breakthrough |
| `v3b` | 7.0M total (696 Nov teams) | `10w` + Preview + 88-col counters | 14–16 (30g, M-C) | **1477** | `10–2 (83.3%)` vs non-clones |
| `v3c` | 11.0M total (`192×6`, 88-col counters) | Track A `10w` + Preview Search | — (M-C) | **1593** | **All-time M-C live peak**; `58.8%` vs `v3b` |
| `v3d` | 15.0M total (`192×6`, `v3` head) | Track A `10w` + Preview Search | 23–37 (60g, M-C) | **1490** | Proved `192×6` ceiling; `v4b` teacher |
| `v4` | 4.0M scratch (`256×6`, `v3`) | *Not deployed* | — | — | Post-mortem fixed 5 trainer bugs |
| `v4b` | Distill (`v3d`) + 15M PPO (`256×6`) | Phase 1–2 `10w` + Preview Search | 30–30 + 16–14 (M-C) | **1501** | Beat `v3c` `58.3%` offline; upset `1735` |
| `v4c` | +5M PPO (`256×6`, `v4`, 95-col obs) | Default `10w` Matrix + PR #60 | **42–18** (M-C) / **10–2** (M-D) | **1573** | `75.0%` M-C gauntlet; Day-0 M-D probe |
| `v4d` | +3M M-D PPO (`256×6`, `v4`, `319` ab.) | Default `10w` Matrix (`md_ladder_01`) | 38–22 (63.3%, 60g M-D) | **1456** | `+109..+163` Elo vs `v4c`; `0` fallbacks |
| `v4f` | +3M M-D PPO (1,039 teams) | Default `10w` Matrix (`md_ladder_01`) | 17–13 (30g M-D) | **1447** | `54.9%` raw vs `v4d` on unseen M-D holdouts |
| **`v4f-sd2` W4** | **Search distillation from `v4f`** | **Default `10w` Matrix, 4 seeds** | **39–21 (65.0%, 60g M-D)** | **1758 in-session** | **Official profile then read about 1407. An earlier 26–34 run had `266` clock fallbacks, since fixed** |

## Common commands

```bash
# 1. Local smoke test (requires local Showdown server on port 8000)
.venv/bin/python ladder/run_ladder.py --local-smoke --n 2 \
  --policy-mode rust-search --rust-search-mode matrix \
  --policy-checkpoint runs/rust_v4f_sd2_phase_d_v2/policy_wave_0004.pt \
  --team teams/md_ladder_01.packed.txt

# 2. Public Reg M-D ladder session
.venv/bin/python ladder/run_ladder.py --n 30 \
  --policy-mode rust-search --rust-search-mode matrix \
  --policy-checkpoint runs/rust_v4f_sd2_phase_d_v2/policy_wave_0004.pt \
  --team teams/md_ladder_01.packed.txt

# 3. Mirror fidelity & fuzz checks (Reg M-D)
.venv/bin/python offline/audit_rust_mirror_fidelity.py --battles 100 --random-teams 60 --fail-on-unexplained
.venv/bin/python offline/fuzz_rust_stack.py --battles 40 --workers 4

# 4. Phase D distillation, with the inputs used for v4f-sd2 (choose a new --out)
.venv/bin/python selfplay/distill_search_rust.py \
  --init-from runs/rust_v4f_m256_l6_regmd/policy_3000019.pt \
  --team-manifest data/selfplay/v4f_sd2_regmd_weighted_manifest.json --use-manifest-weights \
  --holdout-manifest data/selfplay/md_holdout_manifest.json \
  --out runs/<new_run>
```

## Next steps

The `v4e` steps once listed here are superseded. Current work is recorded at the end of
`.agents/worklog.md`, and the V5 release criteria are in [`v5_master_plan.md`](v5_master_plan.md).
