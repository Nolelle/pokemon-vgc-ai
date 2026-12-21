# Closed or parked experiments

> Moved word for word from `CLAUDE.md` on 2026-12-21, so "above"/"below" and "see CLAUDE.md" may point
> to another file in [this folder](README.md). Dated numbers were true when written. Where this
> disagrees with `CLAUDE.md`, `CLAUDE.md` wins.

## Closed list

Learned Q, opponent-response models and learned-value blending in the legacy Node-sim search; the
legacy pure-RL 100k recipe (the Rust RL stack is separate and active); the belief-aware shortlist;
replacing poke-env with `@pkmn/client` ([battle_parsing.md](battle_parsing.md)); fixed multi-turn
continuation in the exact judge ([exact_judge.md](exact_judge.md)). M-B-era models do not load on
current data and are not approved.

## Counterfactual Q / search integration: closed, do not resume without a new hypothesis

Learned Q(o, a, b) was evaluated against the engineered search evaluator on a powered,
team-separated test set (768 roots, 192 teams, 424 matchups --
`data/selfplay/counterfactual_q_powered_validation_pool`, declared in
`data/meta/counterfactual_q_powered_validation_split.json`). **No variant showed a
reproducible advantage.** Nine configurations -- frozen backbone, and trainable backbone
at lr 1e-5 and 1e-4, three seeds each -- gave `search - model` differences scattered
around zero (+0.0085, -0.0046, +0.0068, -0.0098, -0.0055, +0.0042, +0.0072, +0.0049,
-0.0150); none significant, none surviving Holm. Unfreezing the shared encoder tested and
**rejected** the last live hypothesis (that features fitted for policy/value lacked what Q
needs): it widened the train-validation gap from 0.032 to 0.053-0.056 and did not
generalize better. Opponent-response weighting was closed separately -- noise-corrected
headroom +0.0011 +/- 0.0013 over the collected top-two responses, with 92.3% of roots
having exactly zero at any weight.

Consequences, in order of how much time they save:

- **Do not add learned Q, an opponent-response model, or learned-value blending to the
  playing agent** on current evidence. Engineered search stays the reasoning engine. This
  is a measured dead end, not an unexplored one -- reopening it needs a materially
  different hypothesis, not another seed or another learning rate.
- **This says nothing about the RL policy work**, which measured a large reproducible
  win and is unaffected. "Can the RL policy approach or beat engineered search?" is still
  the open benchmark; "can learned Q improve search?" is not.
- **The earlier "best run" was an artifact of an underpowered test set**, and this is the
  reusable lesson: 120 roots drawn from only 24 teams had a cluster-robust SE floor of
  0.035 against a ~0.015 effect, so it ranked seeds by noise. Cluster by team and check
  the power floor BEFORE running -- same rule as the multi-team gates above.
  `vgc.evaluation.clustered_mean` is the continuous-value counterpart of
  `clustered_interval`/`variance_components` for per-position quantities like regret;
  `offline/evaluate_q_vs_search_powered.py` is the worked example.

## Rung 2 (belief-aware shortlist): built, gated, not enabled

`vgc.belief_scoring` scores joint orders as a probability-weighted mixture over the
opponent's posterior Stat Point spreads (`joint_spread_hypotheses` +
`score_joint_orders_under_beliefs`), and `belief_ordered_candidates` re-sorts the myopic
list by that mixture before top-K selection in both `vgc.search` and
`vgc.rl.exact_search` (same objects, scores untouched, opponent-response enumeration
untouched). `PolicyConfig.shortlist_belief_hypotheses` controls it and **ships at 1**
(identity). Evidence, 2026-09-01:

- `offline/evaluate_belief_shortlist_recall.py` (derived gate: does the winner of a
  wide exact search on the public mirror survive into K=10?) -- 138 decisions / 46
  teams: point estimate 0.971, mixture 0.978, paired diff +0.007 [-0.007, +0.022],
  `verdict: PASS` (pre-registered non-inferiority, margin 0.02). Winner was myopic rank
  1 in only 82/138, so exact search does overturn the myopic pick ~40% of the time; the
  misses sit at myopic rank 18-48 under BOTH selectors.
- `offline/evaluate_own_spread_pool.py --candidate shortlist_belief_hypotheses=3`
  (160 teams, 2880 games, `vgc.search` path): 1427/2880 = 49.5%, cluster-robust
  [0.476, 0.515]; A/A null 50.8% OK. A wash, not a drop.
- Conclusion: the shortlist is not the bottleneck at K=10 (97% recall). The remaining
  recall loss is orders the myopic evaluator ranks very low, which is a search/value
  question (Rung 3), not a belief question. Do not raise the default without a new
  hypothesis; the knob exists so Rung 3 can revisit it once the judge changes.

## Neural shortlist distillation (Phase 4): M-B-era guided gate, current models unapproved

The student policy that ranks legal joint orders for `vgc.rl.search_guidance` is trained
by `selfplay/train_imitation.py` (BC from the search teacher) and evaluated by
`offline/evaluate_shortlist_recall.py`. August 2026 standing below is **M-B-era** and
does not approve a current checkpoint. See `docs/archive/learned_model_contract.md` and
`data/models/registry.json`. **No registered checkpoint loads on M-C**: the A3/B1
models have a 150-row item table vs the M-C export's 168, so they are marked
`incompatible_vocabulary` (2026-09-29), and the BC files (`bc_policy_*.pt`) differ in
species/item/ability. `vgc.model_vocabulary` is the check: RL checkpoints now save the
ordered species/item/ability/move token lists (`data_vocabulary`), and
`load_snapshot`, PPO/fixed-mirror resume, `--init-from` and release validation refuse
a file whose lists differ from `data/champions/*.json` or that records none (row counts
alone miss reordering). `load_bc_policy` disables a stale BC file; warm-start skips
stale embedding tables and says so. `tests/test_model_registry.py` requires a
`compatible` entry's `loader.vocabulary_sha256` to match today's vocabulary. Any
learned policy on M-C needs retraining first.

- **The shortlist is NOT the network's raw top-K** -- up to half its budget is
  heuristic safety slots (`vgc.rl.guided_selection`, shared by live play and offline
  replay). Screens must report BOTH flavors; a guided verdict on a metadata-covered
  subset prints INDETERMINATE, never PASS.
- **Schema v2.x**: every collected `DistillationSample` also carries per-candidate
  myopic ranks, safety-tag columns, the teacher's full search-score vector, and a
  searched-mask. Old datasets load unchanged but cannot replay guided selection.
- **M-B-era standing (2026-08-25):** retrained on 76,801 v2.x decisions. On the clean
  150-team expanded holdout (18,209 decisions): pure R@10 97.7% (LCB 0.974),
  **guided@10 LCB 0.984 = PASS**, live shadow **guided@10 99.1% / LCB 0.985**. Powered
  re-gate after `guided_upset_margin=10`: hybrid +0.4pts vs full search. Historical
  public smoke 6-4. Path:
  `ladder/run_ladder.py --policy-checkpoint <ckpt> --policy-mode hybrid`. Public ladder
  still requires a named compatible checkpoint and current release approval; a file
  existing is not approval.
- Expanded holdout hygiene: exclude byte-identical training-pool teams by packed
  content, not filename.
- **First M-C student (2026-10-02), not approved.** Teacher collection at 20308ce on
  `mc_sheet_pool_v2` (train 226 / holdout 88 teams, team-disjoint): 5 train shards (34,002
  decisions; shard 1 lost to a full disk) + holdout shard (4,529 decisions, 600 games),
  skip rate 0.3-0.6%. `runs/mcv2/train_v1/best.pt` (warm start `runs/mcv2/bc_regmc`, M-B
  recipe, best epoch 4/7). Holdout recall: pure R@10 91.8% (LCB 0.907), **guided@10 LCB
  0.920 = FAIL** (bar 0.98). The heuristic's own top-10 contains the teacher's pick 90.9%
  of the time, so the student roughly equals the shortlist it imitates: the K=10 teacher
  caps it (see the 2026-10-01 architecture review). Next: A/B search width (K=10/20/40)
  before re-collecting with a wider teacher. `runs/` is gitignored.

## Pure-RL 100k scaling closeout: do not promote or scale this recipe further

The frozen scaling study completed on 2026-08-26 (M-B). Three seeds each trained for
100,096 games from the same imitation checkpoint. Verdict:
`MIXED_OR_INSUFFICIENT_EVIDENCE`. All three exact-100k promotion gates failed vs full
search on unseen teams (42.6%, 39.5%, 36.4%). Do not promote those checkpoints or
launch a larger run with the same recipe. Search remains the decision authority.
Evidence: `runs/full_pipeline/rl_scale/scaling_verdict.json`.
