# Full command list and CI

> Moved word for word from `CLAUDE.md` on 2026-12-21, so "above"/"below" and "see CLAUDE.md" may point
> to another file in [this folder](README.md). Dated numbers were true when written. Where this
> disagrees with `CLAUDE.md`, `CLAUDE.md` wins.

## Commands

All Python invocations use `.venv/bin/python` -- there is no `python` on PATH in fresh
shells on this machine, and `node` may also need an absolute path
(`~/.nvm/versions/node/v22.22.0/bin/node`) if it isn't on PATH.

```bash
# Mechanics gate -- must PASS before any training or ladder command runs
.venv/bin/python offline/check_mechanics_readiness.py

# Battle-state gate -- must also PASS before any training or ladder command runs
.venv/bin/python offline/check_battle_state_readiness.py

# Action-generation gate (Problem C) -- must also PASS before any training or
# ladder command runs. Full write-up: `docs/action_generation_contract.md`.
.venv/bin/python offline/check_action_readiness.py

# Showdown parity -- both gates and the public ladder run this; it fetches origin/master
# and BLOCKS if the local checkout is dirty, differs from the catalog's pinned commit, or
# is missing upstream commits on watched paths (mod, sim, lib, dex tables, rulesets, tags,
# aliases, formats) that `vgc.showdown_relevance` cannot prove irrelevant to Reg M-D. Only
# other-format edits to config/formats.ts and unrelated data/aliases.ts nicknames are
# cleared (parsed with Showdown's own TypeScript via tools/parse_showdown_entries.mjs),
# and a formats edit only if the pinned BUILT Showdown can still load and serve the
# commit's whole format list (its own loader + server format-list code, with the commit's
# aliases; needs `dist/`) -- a broken neighbour format breaks ours too. Cleared commits
# print as "irrelevant_upstream_commits". Every other change blocks, and the report
# names which Reg M-D moves/abilities/etc. each blocking commit touched. When a sync is not
# needed, `tools/sync_showdown.py` reports "already in parity" and does not pull. To update,
# run tools/sync_showdown.py (below): it fast-forwards + `node build --force`es Showdown,
# re-exports data/champions and the mechanics catalog, re-pins `catalog_sha256`, commits, and runs the three gates. It
# STOPS for review if the catalog changed beyond its recorded commit/path (rerun with
# --accept-catalog-changes once reviewed). The public ladder runner calls it automatically
# (`--no-sync-showdown` to opt out). Training only checks the saved gate certificates, so
# sync before a training run too. Last done 2026-12-05 -> 7aa073fb2 (M-D).
.venv/bin/python offline/check_showdown_parity.py
.venv/bin/python tools/sync_showdown.py

# Start the local server (from the showdown repo, port 8000, no auth)
cd /Users/edmundyu/code/projects/pokemon-showdown && node pokemon-showdown start --no-security

# Validate a team against the target format (from the showdown repo)
cat teams/md_ladder_01.packed.txt | ./pokemon-showdown validate-team gen9championsvgc2026regmd

# Download rated public replays for the live format (incremental)
.venv/bin/python tools/download_replays.py --min-rating 1200

# Active Rust RL + lookahead search stack (smoke, public ladder, parity/fuzz)
.venv/bin/python ladder/run_ladder.py --local-smoke --n 2 --policy-mode rust-search \
    --policy-checkpoint runs/rust_v4f_sd2_phase_d_v2/policy_wave_0004.pt --team teams/md_ladder_01.packed.txt
.venv/bin/python ladder/run_ladder.py --n 10 --policy-mode rust-search \
    --policy-checkpoint runs/rust_v4f_sd2_phase_d_v2/policy_wave_0004.pt --team teams/md_ladder_01.packed.txt
.venv/bin/python offline/audit_rust_mirror_fidelity.py --battles 100 --random-teams 60 --fail-on-unexplained
.venv/bin/python offline/fuzz_rust_stack.py --battles 40 --workers 4

# Regenerate data/champions/*.json from the showdown repo's champions mod
.venv/bin/python tools/export_champions_data.py

# Regenerate data/usage/spreads.json from a downloaded Smogon chaos-stats file (see
# "Heuristic evaluator / team preview (Phase 2b)" above)
.venv/bin/python tools/build_usage_spreads.py

# Run matches between two registered baselines against the local server
.venv/bin/python offline/run_matches.py --p1 random --p2 maxpower --n 50 \
    --team teams/dev.packed.txt

# Acceptance gate (Wilson-CI lower bound over a threshold)
.venv/bin/python offline/run_gates.py --candidate vgc --incumbent random --n 100 \
    --threshold 0.55 --team teams/dev.packed.txt

# Varied-team gate (see "Multi-team gates" above). Build the pool once, then A/A the
# harness, then run the A/B. --null-test MUST come back at 50% or the A/B means nothing.
.venv/bin/python tools/build_archetype_pool.py --variants-per-archetype 25 \
    --seed 20260901 --out data/selfplay/archetype_pool_150
.venv/bin/python offline/evaluate_own_spread_pool.py --null-test \
    --manifest data/selfplay/archetype_pool_150/manifest.json \
    --output runs/eval/pool_null_test.json
.venv/bin/python offline/evaluate_own_spread_pool.py \
    --manifest data/selfplay/archetype_pool_150/manifest.json --workers 10 \
    --output runs/eval/own_spread_pool160_gate.json

# First controlled RL experiment (fixed team, fixed leads, fogged, terminal ±1,
# gamma=1.0). Heuristic weights stay frozen; this is the learning-curve run.
.venv/bin/python selfplay/train_fixed_mirror.py --opponent random \
    --iterations 20 --games-per-iteration 256 --eval-games 500 \
    --eval-every-iterations 4 --out-dir runs/ppo/fixed_mirror_vs_random
.venv/bin/python selfplay/train_fixed_mirror.py --opponent maxpower \
    --init-from runs/ppo/fixed_mirror_vs_random/latest.pt \
    --iterations 20 --games-per-iteration 256 --eval-games 500 \
    --eval-every-iterations 4 --out-dir runs/ppo/fixed_mirror_vs_maxpower

# The two Phase 2b acceptance gates (meta1 team mirror on both sides -- see "gate
# results" in the Phase 2b experiment log, runs/experiments.jsonl, for the latest run):
.venv/bin/python offline/run_gates.py --candidate vgc --incumbent random --n 100 \
    --threshold 0.90 --team teams/meta1.packed.txt \
    --output runs/eval/vgc_vs_random_gate.json
.venv/bin/python offline/run_gates.py --candidate vgc --incumbent heuristic --n 100 \
    --threshold 0.65 --team teams/meta1.packed.txt \
    --output runs/eval/vgc_vs_heuristic_gate.json

# See a turn's evaluator reasoning (top-K scored candidates) or a team-preview pick's
# breakdown -- set before any script that drives a real/local battle:
VGC_TRACE=1 .venv/bin/python offline/run_matches.py --p1 vgc --p2 heuristic --n 1 \
    --team teams/meta1.packed.txt

# Exercise replay/trace/outcome logging against the local server before public ladder:
.venv/bin/python ladder/run_ladder.py --local-smoke --n 2

# Public ladder (credentials are read from env or .showdown-credentials.json):
.venv/bin/python ladder/run_ladder.py --n 1

# Rung 3a diagnostic: how often does signing the exact search's effect term change its
# top pick? Reports an overall rate AND a rate restricted to decisions that actually had
# a signed effect on the board -- the second is the honest denominator.
.venv/bin/python offline/measure_effect_polarity_impact.py --pairs 60

# Log an experiment note
.venv/bin/python offline/log_experiment.py --name "..." --summary "..."

# Tests (unit only by default; integration starts a real local server for
# tests/integration/, and separately drives the sim directly -- no server needed -- for
# tests/test_*_ground_truth.py)
.venv/bin/python -m pytest
.venv/bin/python -m pytest -m integration

# Run tools/sim_probe.mjs directly (mainly useful for debugging a ground-truth case) --
# scenario JSON shape is documented in the script's header comment.
node tools/sim_probe.mjs /Users/edmundyu/code/projects/pokemon-showdown scenario.json
```

## CI (GitHub Actions, 2026-10-01)

- `.github/workflows/ci.yml`, on every PR and push to main: **unit** (ruff + default
  pytest) and **engine** (clones public Showdown at the catalog's pinned commit, builds
  it, rebuilds `archetype_pool_150` with the seeded command below -- byte-identical to
  local -- runs the three readiness gates `--static-only`, then `pytest -m integration`).
  The engine job fails if any integration test skips: a skip there means a test could
  not find the engine or pool, i.e. silently lost coverage.
- It does NOT check whether the pin is current, so upstream commits cannot turn
  unrelated PRs red. `.github/workflows/showdown-watch.yml` does that weekly and keeps
  one "Showdown drift" issue open/updated/closed.
- `VGC_SHOWDOWN_REPO` overrides `vgc.config.SHOWDOWN_REPO` (the only place the path
  lives; `vgc.rl.env.DEFAULT_SHOWDOWN_REPO` reads it). CI installs torch from the CPU
  index, constrained to `uv.lock` (`.github/scripts/install_python_deps.sh`, Linux only).
- Not in CI on purpose: win-rate gates, training, ladder play (credentials stay local),
  formatting checks.

## Rebuild the patched simulator

`uv.lock` lists the public `pikapro 0.2.0`, so plain `uv sync` replaces the patched `0.3.0`. The
sibling checkout already has `patches/pikapro/*.patch` applied. Reinstall from it:

```bash
uv pip install --python .venv/bin/python --no-deps --force-reinstall /Users/edmundyu/code/projects/pikapro-engine/crates/pikapro-py
```

`torch` is a `train` extra: the default install must not depend on it. `vgc.node.find_node` selects
Node 22; override with `VGC_NODE`.
