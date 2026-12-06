# pokemon-vgc-ai

A Pokémon Showdown AI bot for **[Gen 9 Champions] VGC 2026 Reg M-D**
(`gen9championsvgc2026regmd`): doubles, bring-6-pick-4, level 50, Mega Evolutions
allowed, best-of-one with **hidden opponent team sheets** (the bot rejects Open Team
Sheets and infers hidden sets from public reveals and recent ladder usage data).

## Goal & Current State (2026-12-05)

- **Target:** **1700+ Elo** on the public Champions Reg M-D ladder.
- **Live public ladder baseline (Reg M-C, prior to Reg M-D rollout):**
  - All-time peak **1593 Elo** (`v3c`).
  - Latest promoted checkpoint **`v4c`** confirmed **42–18 (70.0%)**, **peak 1573 Elo**
    over 60 public Reg M-C games (`59/60` games clean, `0` crashes, on
    [`teams/mc_ladder_01.packed.txt`](teams/mc_ladder_01.packed.txt)), up from `v4b`'s
    `30–30 (50.0%, peak 1501)` baseline.
  - Reg M-D rollout is queued next with
    [`teams/md_ladder_01.packed.txt`](teams/md_ladder_01.packed.txt) and
    [`teams/md_ladder_02.packed.txt`](teams/md_ladder_02.packed.txt).
- **Active promoted checkpoint (`v4c`, 5M warm-started PPO after 15M `v4b`):**
  `runs/rust_v4c_m256_l6_5m/policy_5000000.pt` (`256×6`, `ffn_mult=3`,
  `RUST_POLICY_VERSION = 4`, **6.42M parameters**, **95-col / 1,208-float** rich encoder,
  lossless `upgrade_v3_to_v4` from `v4b`, and `auto_expand_dex=True` for Reg M-D's
  `318 -> 319` abilities). Beat `v4b (15M)` across every offline benchmark, including
  **36.0/48 (75.0%)** on the Team Gauntlet (up from `31.0/48 / 64.6%`) and
  **19.0/32 (59.38%, ~+66 Elo)** in direct `v4c + search` vs `v4b + search` holdout games.
- **Active architecture:** patched Rust `pikapro 0.3.0`
  ([`patches/pikapro/`](patches/pikapro/0001-rich-encoder-and-patch-public.patch))
  vectorized self-play RL paired with **Team Preview search + 2-turn regularized live
  lookahead search**:
  - **Policy & value network:** [`src/vgc/rl/rust_policy.py`](src/vgc/rl/rust_policy.py)
    (`RUST_POLICY_VERSION = 4`) — move-order and team-slot equivariant Transformer with
    a 48-feature static move rulebook, 8-dim Speed cues (Unburden/Surge Surfer/Iron Ball/
    post-Mega Speed), 12-dim Combat Physics (including Reg M-D Choice Band/Choice Specs/
    Assault Vest/Toxic Boost), 8-dim Move Matchup cues, and a 90-group permutation-invariant
    Team Preview head.
  - **Live lookahead search:** [`src/vgc/rl/rust_search.py`](src/vgc/rl/rust_search.py)
    runs Rust Team Preview lookahead (`search_teampreview_rust`) plus in-battle 2-turn
    regularized `"matrix"` search across **10 true hidden-info worlds**
    (`10w × 8a × 4s × 2000 iters`, cross-world MPS GPU batching). Experimental
    `"mcts"` and `"hybrid"` search modes also live in
    [`src/vgc/rl/rust_mcts.py`](src/vgc/rl/rust_mcts.py) behind `--rust-search-mode`
    (`"matrix"` remains the production default).
- **Reg M-D data & parity:**
  - Showdown `7aa073fb2` Champions v1.3.0 export (`data/champions/*.json` — **422**
    species/formes, **178** legal items including Choice Band/Specs/Assault Vest, **520**
    moves, **234** abilities, Stat Points, custom Megas).
  - Refreshed Reg M-D priors ([`data/usage/set_priors.json`](data/usage/set_priors.json)):
    **289** species built from **1,797** rated (`>=1200`) Reg M-D replays + **39**
    validated Reg M-D OTS teams + **106** Reg M-C fallback species
    ([`data/usage/set_priors_regmc.json`](data/usage/set_priors_regmc.json)).
  - Verified **2,200/2,200** & **1,084/1,084 (100%)** mirror fidelity, **30/30** exact
    Showdown vs `pikapro 0.3.0` parity, and **40** fuzz battles (**1,280** turn + **66**
    preview decisions, **0** bugs).
- **Next milestone:** stamp local Reg M-D readiness gates, run `--local-smoke` + Day-0
  `v4c` Reg M-D ladder probe, launch **`v4d`** warm-start PPO on
  [`data/selfplay/v4d_regmd_weighted_manifest.json`](data/selfplay/v4d_regmd_weighted_manifest.json)
  (`973` teams, total weight `1,433`; `9`-team unseen OTS holdout
  [`data/selfplay/md_holdout_manifest.json`](data/selfplay/md_holdout_manifest.json)),
  then proceed to Phase D search-to-policy distillation.
- Coaching UI / product work remains deferred until the 1700+ Elo playing goal is met.

## Documentation

- **Current architecture & results:** [`docs/rust_rl_and_search.md`](docs/rust_rl_and_search.md)
- **Transformer version reports (`v1`–`v4c`):** [`docs/transformers/README.md`](docs/transformers/README.md)
- **Developer handbook & Champions quirks:** [`CLAUDE.md`](CLAUDE.md) (and [`AGENTS.md`](AGENTS.md))
- **Historical model inventory (Node-sim era):** [`data/models/registry.json`](data/models/registry.json)
- **Active technical contracts (enforced by tests & gates):**
  - [`docs/champions_mechanics_catalog.md`](docs/champions_mechanics_catalog.md)
  - [`docs/battle_state_contract.md`](docs/battle_state_contract.md) & [`docs/action_generation_contract.md`](docs/action_generation_contract.md)
  - [`docs/calculator_coverage.md`](docs/calculator_coverage.md), [`docs/data_requirements.md`](docs/data_requirements.md), [`docs/replay_label_contract.md`](docs/replay_label_contract.md)
- **Historical audits, superseded plans, and dated experiment logs:** [`docs/archive/`](docs/archive/README.md)

## Quickstart & Local Verification

Environment uses `uv` (`.venv/bin/python`). Node 22 is auto-detected via `vgc.node.find_node`
(override with `VGC_NODE`).

```bash
# Unit tests (fast, no Showdown server needed)
.venv/bin/python -m pytest -m "not integration"

# Simulator integration tests (needs local Showdown checkout + Node 22)
.venv/bin/python -m pytest -m integration

# Lint
.venv/bin/ruff check .
```

## Running on the Ladder

1. Always verify with a local Showdown smoke run first (start the local server with
   `node pokemon-showdown start --no-security`):

```bash
.venv/bin/python ladder/run_ladder.py --local-smoke --n 2 \
  --policy-mode rust-search \
  --rust-checkpoint runs/rust_v4c_m256_l6_5m/policy_5000000.pt \
  --team teams/md_ladder_01.packed.txt
```

2. For the public Showdown ladder, supply credentials via environment variables
   (`VGC_SHOWDOWN_USERNAME`, `VGC_SHOWDOWN_PASSWORD`) or a `chmod 600` gitignored
   `.showdown-credentials.json` (`{"username": "...", "password": "..."}`):

```bash
.venv/bin/python ladder/run_ladder.py --n 10 \
  --policy-mode rust-search \
  --rust-checkpoint runs/rust_v4c_m256_l6_5m/policy_5000000.pt \
  --team teams/md_ladder_01.packed.txt
```

Replays and decision traces are saved under `runs/ladder/`, and one summary record per
game is appended to `runs/ladder.jsonl`. The rule-based heuristic (`--policy-mode heuristic`)
remains available as the zero-checkpoint fallback.
