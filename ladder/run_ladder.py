#!/usr/bin/env python
"""Run a small, observable Champions VGC ladder session.

Use ``--local-smoke`` against a running local Showdown server before using the public
ladder. Public credentials come from ``VGC_SHOWDOWN_USERNAME`` /
``VGC_SHOWDOWN_PASSWORD`` or the gitignored ``.showdown-credentials.json`` file.

Smoke sessions default their replay/trace artifacts and outcome log to the
``-local-smoke`` paths (``runs/ladder-local-smoke/`` and
``runs/ladder-local-smoke.jsonl``) instead of the public-ladder defaults, so running
``--local-smoke`` never silently appends to (or overwrites replays under) the real
``runs/ladder.jsonl``/``runs/ladder/`` record -- pass ``--log``/``--artifacts-dir``
explicitly to override either mode's default.

The first-principles robust-response search (``PolicyConfig.use_two_ply_search``) is the
default. ``--myopic`` opts a diagnostic session back into the old one-turn evaluator;
``--search`` remains as a backwards-compatible explicit spelling of the default. ``--bc``
independently opts into the BC v2 candidate re-ranker (``PolicyConfig.use_bc_policy``,
also False by default -- see its comment in ``vgc/models.py``) on top of whichever of
those two an evaluator path (search or myopic) is running. ``--value`` independently
opts into the Phase 3 outcome value head (``PolicyConfig.use_value_head``, also False by
default) -- only actually consumed inside the 2-ply search, so it's a no-op without
``--search``. Every ``runs/ladder.jsonl`` record carries a ``"policy"`` field
(``"myopic"`` | any ``"+"``-joined combo of ``"search"``/``"bc"``/``"value"``, e.g.
``"search+bc"`` or ``"search+bc+value"``) so sessions stay attributable after the fact;
the running mode is also printed at startup and in the session summary (see
``session_config``/``policy_label``).
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import logging
import os
import sys
from contextlib import suppress
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

# Ladder sessions always retain the reasoning needed for post-loss review. The trace
# module reads this dynamically, so this remains effective even when imported in tests.
os.environ["VGC_TRACE"] = "1"

from poke_env.battle.abstract_battle import AbstractBattle  # noqa: E402
from poke_env.player.player import Player  # noqa: E402
from poke_env.ps_client.account_configuration import AccountConfiguration  # noqa: E402
from poke_env.ps_client.server_configuration import (  # noqa: E402
    LocalhostServerConfiguration,
    ShowdownServerConfiguration,
)

from vgc.agent import VgcPlayer  # noqa: E402
from vgc.baselines import BASELINES, make_player  # noqa: E402
from vgc.config import FORMAT_ID, RUNS_DIR, TEAMS_DIR  # noqa: E402
from vgc.models import PolicyConfig  # noqa: E402
from vgc.mechanics_gate import enforce_mechanics_gate_for_cli  # noqa: E402
from vgc.battle_state_gate import enforce_battle_state_gate_for_cli  # noqa: E402
from vgc.action_gate import enforce_action_gate_for_cli  # noqa: E402
from vgc.showdown_parity import enforce_showdown_parity_for_cli  # noqa: E402
from vgc.showdown_sync import SyncBlocked, sync_showdown  # noqa: E402
from vgc.postmortem import classify_loss  # noqa: E402

USERNAME_ENV = "VGC_SHOWDOWN_USERNAME"
PASSWORD_ENV = "VGC_SHOWDOWN_PASSWORD"
DEFAULT_CREDENTIALS_FILE = REPO_ROOT / ".showdown-credentials.json"
DEFAULT_ARTIFACTS_DIR = RUNS_DIR / "ladder"
DEFAULT_LOG_PATH = RUNS_DIR / "ladder.jsonl"
# --local-smoke defaults -- kept separate from the public-ladder defaults above so a
# smoke run against the local server can never silently append to (or write replays
# alongside) the real public-ladder record just because the caller forgot to override
# --log/--artifacts-dir.
DEFAULT_LOCAL_SMOKE_ARTIFACTS_DIR = RUNS_DIR / "ladder-local-smoke"
DEFAULT_LOCAL_SMOKE_LOG_PATH = RUNS_DIR / "ladder-local-smoke.jsonl"
POKE_ENV_LOG_FORMAT = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
LADDER_PROGRESS_POLL_SECONDS = 1.0


@dataclass(frozen=True)
class Credentials:
    username: str
    password: str


def load_credentials(path: Path | None = None) -> Credentials:
    """Load credentials without ever logging or returning them as a plain dictionary."""

    username = os.environ.get(USERNAME_ENV)
    password = os.environ.get(PASSWORD_ENV)
    if username is not None or password is not None:
        if not username or not password:
            raise ValueError(f"set both {USERNAME_ENV} and {PASSWORD_ENV}, or neither")
        return Credentials(username=username, password=password)

    resolved = path or DEFAULT_CREDENTIALS_FILE
    if not resolved.exists():
        raise FileNotFoundError(
            f"Showdown credentials not found. Set {USERNAME_ENV}/{PASSWORD_ENV} or create "
            f"{resolved} with username/password fields."
        )
    payload = json.loads(resolved.read_text())
    username = payload.get("username")
    password = payload.get("password")
    if (
        not isinstance(username, str)
        or not username
        or not isinstance(password, str)
        or not password
    ):
        raise ValueError(f"{resolved} must contain non-empty username and password strings")
    return Credentials(username=username, password=password)


class LadderPlayer(VgcPlayer):
    """VgcPlayer that writes replay-adjacent outcome and reasoning artifacts."""

    def __init__(
        self,
        *,
        artifacts_dir: Path,
        log_path: Path,
        session_id: str,
        **player_kwargs,
    ) -> None:
        self.artifacts_dir = artifacts_dir
        self.replay_dir = artifacts_dir / "replays"
        self.trace_dir = artifacts_dir / "traces"
        self.state_replay_dir = artifacts_dir / "state-replays"
        self.log_path = log_path
        self.session_id = session_id
        self.completed_records: list[dict[str, object]] = []
        self._pending_finished_battles: dict[str, AbstractBattle] = {}
        self.replay_dir.mkdir(parents=True, exist_ok=True)
        self.trace_dir.mkdir(parents=True, exist_ok=True)
        self.state_replay_dir.mkdir(parents=True, exist_ok=True)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        player_kwargs.setdefault("save_replays", str(self.replay_dir))
        player_kwargs.setdefault("start_timer_on_battle_start", True)
        player_kwargs.setdefault("record_decision_replays", True)
        super().__init__(**player_kwargs)
        _deduplicate_poke_env_stream_handlers(self.logger)

    def _battle_finished_callback(self, battle: AbstractBattle) -> None:
        # Showdown can send rating updates immediately after the win/tie line that
        # triggers this synchronous callback. Defer the JSONL write until the session
        # coroutine has briefly yielded, so battle.rating has time to populate.
        self._pending_finished_battles[battle.battle_tag] = battle

    async def flush_finished_battles(self, delay_seconds: float = 0.0) -> None:
        if delay_seconds > 0 and self._pending_finished_battles:
            await asyncio.sleep(delay_seconds)
        pending = list(self._pending_finished_battles.values())
        self._pending_finished_battles.clear()
        for battle in pending:
            self._write_battle_record(battle)

    def _write_battle_record(self, battle: AbstractBattle) -> None:
        traces = [
            trace
            for trace in self.decision_trace_history
            if trace.get("battle_tag") == battle.battle_tag
        ]
        trace_path = self.trace_dir / f"{battle.battle_tag}.json"
        trace_path.write_text(json.dumps(traces, indent=2, sort_keys=True))

        state_replay = self.decision_replay_bundle(battle)
        state_replay_path = self.state_replay_dir / f"{battle.battle_tag}.json"
        if state_replay is None:
            raise RuntimeError(
                f"missing decision replay bundle for completed battle {battle.battle_tag}"
            )
        state_replay_path.write_text(json.dumps(state_replay, indent=2, sort_keys=True))

        replay_matches = list(self.replay_dir.glob(f"*{battle.battle_tag}.html"))
        replay_path = replay_matches[0] if replay_matches else None
        record: dict[str, object] = {
            "timestamp": datetime.now(UTC).isoformat(),
            "session_id": self.session_id,
            "battle_tag": battle.battle_tag,
            "format": battle.format,
            "opponent": battle.opponent_username,
            "won": battle.won,
            "lost": battle.lost,
            "turns": battle.turn,
            "rating": battle.rating,
            "opponent_rating": battle.opponent_rating,
            "open_team_sheets": "accept" if self.accept_open_team_sheet else "reject",
            "fallback_count": sum(bool(trace.get("fallback_used")) for trace in traces),
            # Machine-readable A/B tag for the evaluator plus optional BC/value layers.
            "policy": _policy_tag(self.config),
            "trace_path": str(trace_path.resolve()),
            "replay_path": str(replay_path.resolve()) if replay_path else None,
            "state_replay_path": str(state_replay_path.resolve()),
        }
        learned_checkpoint = getattr(self, "learned_checkpoint_path", None)
        if learned_checkpoint is not None:
            replica_mode = getattr(self, "replica_mode", None)
            if replica_mode is not None:
                record["policy"] = replica_mode
            else:
                record["policy"] = (
                    "learned-hybrid" if getattr(self, "hybrid_mode", False) else "learned"
                )
            record["checkpoint_path"] = str(learned_checkpoint.resolve())
            record["checkpoint_sha256"] = self.learned_checkpoint_sha256
            if hasattr(self, "rust_search_settings"):
                record["rust_search_settings"] = self.rust_search_settings
            policy_obj = getattr(self, "policy", None)
            if hasattr(policy_obj, "arm_label"):
                record["policy_arch"] = "v5"
                record["v5_arm"] = policy_obj.arm_label
                record["v5_layers"] = policy_obj.layers
                record["v5_move_scale"] = policy_obj.move_scale
        if battle.lost:
            record["loss_classification"] = classify_loss(traces)
        with self.log_path.open("a") as log_file:
            log_file.write(json.dumps(record, sort_keys=True) + "\n")
        self.completed_records.append(record)


def checkpoint_sha256(path: Path) -> str:
    """Return a stable identity for the exact saved model file being evaluated."""

    digest = hashlib.sha256()
    with path.open("rb") as checkpoint_file:
        while chunk := checkpoint_file.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


@dataclass(frozen=True)
class AblationConfig(PolicyConfig):
    """Campaign-only settings, recorded alongside the regular frozen configuration."""

    rust_search_ablation: str = "original"


COVERAGE_ARMS = {
    f"reply{width}{suffix}": (width, bool(suffix))
    for width in (8, 12, 16, 24) for suffix in ("", "d")
}


CALIBRATION_ARMS = {
    "original8": (8, 1.0, False),
    "cal8": (8, 0.10, False),
    "cal24": (24, 0.15, False),
    "adaptive8": (8, 0.10, True),
}


def ablation_options(arm: str) -> dict:
    if arm in CALIBRATION_ARMS:
        width, exponent, adaptive = CALIBRATION_ARMS[arm]
        return dict(min_prior_prob=0.01, selective_blend=False, opponent_actions=width,
                    opponent_diversity=False, record_replies=True,
                    opponent_exponent=exponent, adaptive_risk=adaptive)
    if arm in COVERAGE_ARMS:
        width, diverse = COVERAGE_ARMS[arm]
        return dict(min_prior_prob=0.01, selective_blend=False, opponent_actions=width,
                    opponent_diversity=diverse, record_replies=True)
    if arm not in ("original", "width", "depth"):
        raise ValueError("Unknown search treatment")
    return dict(min_prior_prob=0.0 if arm == "width" else 0.01,
                selective_blend=arm == "depth", retain_blend_filter=arm == "depth")


def validate_selective_blend(settings: dict[str, object]) -> None:
    """The confirmed blend uses the standard V5 public matrix search settings."""
    if not settings["selective_blend"]:
        return
    expected = {
        "policy_mode": "rust-search", "mode": "matrix", "worlds": 10,
        "actions": 8, "seeds": 4, "iterations": 2000, "turn2_branch": 1,
    }
    if any(settings[key] != value for key, value in expected.items()):
        raise ValueError("selective blend requires rust-search matrix, 10 worlds, 8 actions, "
                         "4 seeds, 2000 iterations and turn2 branch 1")


def _make_session_player(
    *,
    checkpoint_path: Path | None,
    device: str,
    policy_mode: str = "deterministic",
    safety_slots: int = 4,
    replica_worlds: int = 4,
    replica_actions: int = 4,
    replica_seeds: int = 2,
    replica_iterations: int = 400,
    replica_seed: int = 1,
    rust_preview_search: bool = True,
    rust_turn2_branch: int = 1,
    rust_search_mode: str = "matrix",
    rust_mcts_simulations: int = 96,
    **player_kwargs,
) -> LadderPlayer:
    """Construct the heuristic logger or an explicitly selected learned logger.

    The learned imports are lazy so the normal ladder bot still works without the
    optional training dependency installed. ``policy_mode="hybrid"`` swaps WHO picks
    the search shortlist (neural ranking inside the deployed safety-slot selector)
    while search still chooses every move -- see `vgc.rl.guided_selection`.
    ``policy_mode="replica"`` and ``"replica-search"`` run the from-scratch
    replication transformer (`vgc.rl.replication_policy.ReplicationPolicy`), with or
    without one-turn sampled-world lookahead search.
    """

    if policy_mode not in (
        "deterministic",
        "hybrid",
        "replica",
        "replica-search",
        "rust",
        "rust-search",
    ):
        raise ValueError(f"unknown policy_mode {policy_mode!r}")
    if (
        policy_mode in ("hybrid", "replica", "replica-search", "rust", "rust-search")
        and checkpoint_path is None
    ):
        raise ValueError(f"policy_mode={policy_mode!r} requires a policy checkpoint")

    config = player_kwargs.get("config") or PolicyConfig()
    selective_blend = config.rust_selective_blend
    settings = {
        "policy_mode": policy_mode, "mode": rust_search_mode,
        "worlds": replica_worlds, "actions": replica_actions, "seeds": replica_seeds,
        "iterations": replica_iterations, "seed": replica_seed, "preview_search": rust_preview_search,
        "turn2_branch": rust_turn2_branch, "mcts_simulations": rust_mcts_simulations,
        "selective_blend": selective_blend, "device": device,
    }
    ablation = getattr(config, "rust_search_ablation", None)
    options = {"selective_blend": True} if selective_blend else {}
    if ablation is not None:
        options = ablation_options(ablation)
        if options["selective_blend"] != selective_blend or rust_preview_search:
            raise ValueError("Ablation requires the assigned mode and policy preview")
        settings["ablation"] = ablation
        validate_selective_blend(dict(settings, selective_blend=True))
    validate_selective_blend(settings)
    if checkpoint_path is None:
        return LadderPlayer(**player_kwargs)

    if policy_mode in ("rust", "rust-search"):
        import numpy as np
        import pikapro
        import pikapro.rl as rl

        from vgc.actions import enumerate_joint_orders
        from vgc.decision_trace import record_note
        from vgc.rl.context_order import ContextOrder
        from vgc.rl.live_mirror import mirror_side
        from vgc.rl.rust_mcts import HybridConfig, search_public_hybrid, search_public_mcts
        from vgc.rl.rust_policy import RICH_OBS_SIZE
        from vgc.rl.rust_search import (
            RustExactMirror,
            match_pikapro_choice_to_order,
            search_public_rust,
            search_teampreview_rust,
            select_search_action_index,
        )
        from vgc.rl.v5_live import V5RustExactMirror, load_live_rust_policy

        use_search = policy_mode == "rust-search"
        resolved_dev = (
            "mps"
            if device == "auto" and __import__("torch").backends.mps.is_available()
            else ("cpu" if device == "auto" else device)
        )

        class RustLadderPlayer(LadderPlayer):
            def __init__(self, *, rust_checkpoint: Path, rust_device: str, **kwargs) -> None:
                self.learned_checkpoint_path = rust_checkpoint
                self.learned_checkpoint_sha256 = checkpoint_sha256(rust_checkpoint)
                self.replica_mode = policy_mode
                self.packed_team = str(kwargs["team"])
                self.policy = load_live_rust_policy(rust_checkpoint, device=rust_device)
                self.uses_v5_history = bool(getattr(self.policy, "expects_context_obs", False))
                if (selective_blend or ablation is not None) and not self.uses_v5_history:
                    raise ValueError("selective blend requires a compatible V5 history checkpoint")
                self.space = pikapro.ActionSpace("championsvgc")
                self.use_rust_search = use_search
                if use_search:
                    self.rust_search_settings = settings.copy()
                    self.rust_search_settings["resolved_device"] = rust_device
                self.rust_rng = np.random.default_rng(replica_seed)
                self._rust_mirror: RustExactMirror | None = None
                self._rust_sessions: dict[str, rl.ChannelSession] = {}
                self._v5_histories: dict[str, ContextOrder] = {}
                super().__init__(**kwargs)

            def _history_for(self, battle_tag: str) -> ContextOrder:
                hist = self._v5_histories.get(battle_tag)
                if hist is None:
                    hist = ContextOrder()
                    self._v5_histories[battle_tag] = hist
                return hist

            def _policy_obs(self, battle: AbstractBattle, sess: rl.ChannelSession) -> np.ndarray:
                if not self.uses_v5_history:
                    return sess.obs
                side_idx = 0 if mirror_side(battle) == "p1" else 1
                return self._history_for(battle.battle_tag).encode(sess.obs, side_idx)

            def _get_rust_mirror(self) -> RustExactMirror:
                if self._rust_mirror is None:
                    mirror_config = replace(
                        PolicyConfig(), exact_search_total_hypotheses=replica_worlds
                    )
                    if self.uses_v5_history:
                        self._rust_mirror = V5RustExactMirror(
                            self.packed_team, mirror_config, history_provider=self._history_for
                        )
                    else:
                        self._rust_mirror = RustExactMirror(self.packed_team, mirror_config)
                return self._rust_mirror

            def _session_for(self, battle_tag: str) -> rl.ChannelSession:
                sess = self._rust_sessions.get(battle_tag)
                if sess is None:
                    sess = rl.ChannelSession(
                        "championsvgc",
                        observation="rich",
                        masks="factored",
                        team=self.packed_team,
                        username=self.username,
                    )
                    self._rust_sessions[battle_tag] = sess
                return sess

            def _observe_raw_protocol_line(self, battle_tag: str, message: list[str]) -> None:
                # Feed `ChannelSession` the exact RAW Showdown line (unmodified by
                # `normalize_for_poke_env`) in exact line-by-line lockstep before poke-env
                # triggers `decide()`/`decide_teampreview()`.
                if len(message) > 1:
                    line = "|" + "|".join(message[1:])
                    sess = self._session_for(battle_tag)
                    sess.feed_many([line])
                    if self.uses_v5_history:
                        self._history_for(battle_tag).observe([line])

            def _battle_finished_callback(self, battle: AbstractBattle) -> None:
                self._rust_sessions.pop(battle.battle_tag, None)
                self._v5_histories.pop(battle.battle_tag, None)
                super()._battle_finished_callback(battle)

            def _record_rust_decision(
                self,
                *,
                mode: str,
                chosen_wire: str,
                history_nonzero: bool,
                search_value: float | None = None,
                top_prob: float | None = None,
                budget_trimmed: bool | None = None,
                search_overrode_policy: bool | None = None,
                selective_audit: dict | None = None,
                experiment: dict | None = None,
            ) -> None:
                note: dict[str, object] = {
                    "arch": "v5" if hasattr(self.policy, "arm_label") else "v4",
                    "mode": mode,
                    "chosen_wire": chosen_wire,
                    "history_nonzero": history_nonzero,
                }
                if hasattr(self.policy, "arm_label"):
                    note["v5_arm"] = self.policy.arm_label
                    note["v5_layers"] = self.policy.layers
                if search_value is not None:
                    note["search_value"] = round(float(search_value), 4)
                if top_prob is not None:
                    note["top_prob"] = round(float(top_prob), 4)
                if budget_trimmed is not None:
                    note["budget_trimmed"] = bool(budget_trimmed)
                if search_overrode_policy is not None:
                    note["search_overrode_policy"] = bool(search_overrode_policy)
                if self.use_rust_search:
                    note["selective_blend_enabled"] = selective_blend
                if selective_audit is not None:
                    note["selective_blend"] = selective_audit
                if experiment is not None:
                    note.update(experiment)
                record_note("rust_decision", note)

            def decide_teampreview(self, battle: AbstractBattle) -> str:
                # Ensure `BattleMemory.our_role` is initialized before Turn-1 lead switch-ins.
                self._memory_for(battle)
                sess = self._session_for(battle.battle_tag)
                if sess.needs_action:
                    s = self.space.slot_size
                    pv_mask = sess.mask[2 * s :]
                    if self.use_rust_search and rust_preview_search:
                        try:
                            cmd, _audit = search_teampreview_rust(
                                battle,
                                self.packed_team,
                                self.policy,
                                sess.obs,
                                pv_mask,
                                seed=None,
                            )
                            digits = cmd.replace("/team", "").replace("team", "").strip()
                            if len(digits) == 4 and digits.isdigit():
                                return f"/team {digits}"
                        except Exception:
                            self.logger.warning(
                                "rust preview search failed; falling back to neural preview",
                                exc_info=True,
                            )
                    pv_idx = self.policy.choose_preview_index(sess.obs, pv_mask)
                    choice_str = str(sess.choice([pv_idx]))
                    # Showdown expects "/team 1234" from decide_teampreview.
                    digits = choice_str.replace("team", "").strip()
                    if len(digits) == 4 and digits.isdigit():
                        return f"/team {digits}"
                return "/team 1234"

            def decide(self, battle: AbstractBattle):
                legal = enumerate_joint_orders(battle)
                if not legal:
                    raise ValueError("Showdown request has no enumerated legal orders")
                experiment = None
                if self.use_rust_search:
                    if rust_search_mode == "mcts":
                        result, audit = search_public_mcts(
                            battle,
                            self.packed_team,
                            self.policy,
                            worlds=replica_worlds,
                            actions=replica_actions,
                            simulations=rust_mcts_simulations,
                            seed=int(self.rust_rng.integers(0, 2**31)),
                            mirror=self._get_rust_mirror(),
                            memory=self._memory_for(battle),
                        )
                    elif rust_search_mode == "hybrid":
                        sims_per_cell = (
                            max(8, int(rust_mcts_simulations) // 4)
                            if int(rust_mcts_simulations) != 96
                            else 24
                        )
                        result, audit = search_public_hybrid(
                            battle,
                            self.packed_team,
                            self.policy,
                            worlds=replica_worlds,
                            actions=replica_actions,
                            seeds=replica_seeds,
                            iterations=replica_iterations,
                            seed=int(self.rust_rng.integers(0, 2**31)),
                            mirror=self._get_rust_mirror(),
                            memory=self._memory_for(battle),
                            hybrid_config=HybridConfig(simulations_per_cell=sims_per_cell),
                        )
                    else:
                        search_seed = int(self.rust_rng.integers(0, 2**31))
                        result, audit = search_public_rust(
                            battle,
                            self.packed_team,
                            self.policy,
                            worlds=replica_worlds,
                            actions=replica_actions,
                            seeds=replica_seeds,
                            iterations=replica_iterations,
                            seed=search_seed,
                            mirror=self._get_rust_mirror(),
                            memory=self._memory_for(battle),
                            second_turn_branch=rust_turn2_branch,
                            **options,
                        )
                    sess = self._session_for(battle.battle_tag)
                    obs_for_history = (
                        self._policy_obs(battle, sess) if sess.needs_action else None
                    )
                    history_nonzero = bool(
                        self.uses_v5_history
                        and obs_for_history is not None
                        and np.any(obs_for_history[RICH_OBS_SIZE:] != 0)
                    )
                    if ablation is not None:
                        if not (audit.get("cancelled") or audit.get("reviving_fallback")) and (
                            audit.get("own_prior_cutoff") != options["min_prior_prob"]
                            or ("selective_blend" in audit) != selective_blend
                        ):
                            raise ValueError("Ladder search treatment mismatch")
                        experiment = dict(
                            ablation=ablation, own_prior_cutoff=options["min_prior_prob"],
                            search_seed=search_seed, selection_state=self.rust_rng.bit_generator.state,
                            actions=list(result.actions), probabilities=list(map(float, result.probabilities)),
                        )
                        if ablation in COVERAGE_ARMS or ablation in CALIBRATION_ARMS:
                            experiment["reply_audit"] = {
                                key: audit[key] for key in (
                                    "opponent_width_requested", "opponent_width_effective",
                                    "opponent_columns", "opponent_diversity", "effective_world_limit",
                                    "effective_seed_count", "opponent_replies",
                                    "reviving_fallback", "cancelled", "opponent_exponent",
                                    "adaptive_risk", "effective_worst_case_weight", "original_probabilities", "original_actions",
                                ) if key in audit
                            }
                    selected = select_search_action_index(result, self.rust_rng)
                    if experiment is not None:
                        experiment["selected_index"] = int(selected)
                    chosen_wire = result.actions[selected]

                    def _search_overrode(wire: str) -> bool | None:
                        if obs_for_history is None:
                            return None
                        try:
                            top_pairs, _, _ = self.policy.top_joint_actions(
                                obs_for_history,
                                sess.mask,
                                sess.min_switches,
                                self.space,
                                limit=1,
                            )
                        except Exception:
                            return None
                        if not top_pairs:
                            return None
                        return str(sess.choice([top_pairs[0][0], top_pairs[0][1]])) != wire

                    matched = match_pikapro_choice_to_order(
                        chosen_wire,
                        battle,
                        legal,
                        slot_moves=audit.get("root_slot_moves"),
                        team_species=audit.get("root_team_species"),
                    )
                    if matched is not None:
                        self._record_rust_decision(
                            mode="rust-search",
                            chosen_wire=chosen_wire,
                            history_nonzero=history_nonzero,
                            search_value=result.value,
                            top_prob=(
                                result.probabilities[selected]
                                if selected < len(result.probabilities)
                                else None
                            ),
                            budget_trimmed=audit.get("budget_trimmed"),
                            search_overrode_policy=_search_overrode(chosen_wire),
                            experiment=experiment, selective_audit=audit.get("selective_blend"),
                        )
                        return matched
                    for fallback_wire in result.actions:
                        matched = match_pikapro_choice_to_order(
                            fallback_wire,
                            battle,
                            legal,
                            slot_moves=audit.get("root_slot_moves"),
                            team_species=audit.get("root_team_species"),
                        )
                        if matched is not None:
                            self._record_rust_decision(
                                mode="rust-search",
                                chosen_wire=fallback_wire,
                                history_nonzero=history_nonzero,
                                search_value=result.value,
                                top_prob=None,
                                budget_trimmed=audit.get("budget_trimmed"),
                                search_overrode_policy=_search_overrode(fallback_wire),
                                experiment=experiment, selective_audit=audit.get("selective_blend"),
                            )
                            return matched
                    # The public mirror cannot always rebuild our side exactly (our own
                    # transformed Ditto keeps its pre-Transform moveset there), so none of
                    # its wires may name a legal order. Degrade to the network's own pick
                    # over the real request instead of the outer wrapper's random move.
                    self.logger.warning(
                        "rust-search returned no order in the Showdown request (%r); "
                        "using the policy's pick",
                        chosen_wire,
                    )
                    self.rust_search_unmatched = getattr(self, "rust_search_unmatched", 0) + 1
                sess = self._session_for(battle.battle_tag)
                if not sess.needs_action:
                    raise ValueError("ChannelSession did not observe Showdown request")
                obs = self._policy_obs(battle, sess)
                pairs, _, _ = self.policy.top_joint_actions(
                    obs, sess.mask, sess.min_switches, self.space, limit=4
                )
                if not pairs:
                    raise ValueError("rust policy returned no legal joint actions")
                a0, a1 = pairs[0]
                chosen_wire = str(sess.choice([a0, a1]))
                matched = match_pikapro_choice_to_order(chosen_wire, battle, legal)
                if matched is not None:
                    self._record_rust_decision(
                        mode="rust-search-fallback" if self.use_rust_search else "rust",
                        chosen_wire=chosen_wire,
                        history_nonzero=bool(
                            self.uses_v5_history and np.any(obs[RICH_OBS_SIZE:] != 0)
                        ),
                        experiment=experiment, selective_audit=audit.get("selective_blend") if self.use_rust_search else None,
                    )
                    return matched
                raise ValueError(
                    f"rust policy selected an order absent from Showdown request: {chosen_wire!r}"
                )

        return RustLadderPlayer(
            rust_checkpoint=checkpoint_path,
            rust_device=resolved_dev,
            **player_kwargs,
        )

    if policy_mode in ("replica", "replica-search"):
        import numpy as np

        from vgc.actions import enumerate_joint_orders
        from vgc.rl.env import choice_string
        from vgc.rl.replication_policy import load_replication_policy

        use_search = policy_mode == "replica-search"

        class ReplicaLadderPlayer(LadderPlayer):
            def __init__(self, *, replica_checkpoint: Path, replica_device: str, **kwargs) -> None:
                self.learned_checkpoint_path = replica_checkpoint
                self.learned_checkpoint_sha256 = checkpoint_sha256(replica_checkpoint)
                self.replica_mode = policy_mode
                self.packed_team = str(kwargs["team"])
                self.policy = load_replication_policy(replica_checkpoint, device=replica_device)
                self.use_replica_search = use_search
                self.replica_rng = np.random.default_rng(replica_seed)
                self._replica_mirror = None
                super().__init__(**kwargs)

            def _get_replica_mirror(self):
                if self._replica_mirror is None:
                    from vgc.rl.live_mirror import LiveExactMirror

                    mirror_config = replace(
                        PolicyConfig(), exact_search_total_hypotheses=replica_worlds
                    )
                    self._replica_mirror = LiveExactMirror(self.packed_team, mirror_config)
                return self._replica_mirror

            def close_replica_mirror(self) -> None:
                if self._replica_mirror is not None:
                    self._replica_mirror.close()
                    self._replica_mirror = None

            def decide_teampreview(self, battle: AbstractBattle) -> str:
                order = self.policy.choose_preview(battle)
                prefix, slots = order.split()
                request = battle.last_request or {}
                team_size = len((request.get("side") or {}).get("pokemon", []))
                max_chosen = int(request.get("maxChosenTeamSize", 4))
                if (
                    prefix != "/team"
                    or len(slots) != max_chosen
                    or len(set(slots)) != len(slots)
                    or any(not 1 <= int(slot) <= team_size for slot in slots)
                ):
                    raise ValueError(f"replication model selected an illegal preview: {order}")
                return order

            def decide(self, battle: AbstractBattle):
                legal = enumerate_joint_orders(battle)
                if not legal:
                    raise ValueError("Showdown request has no enumerated legal orders")
                if self.use_replica_search:
                    from offline.replica_search_probe import search_public_decision

                    result, _ = search_public_decision(
                        battle,
                        self.packed_team,
                        self.policy,
                        worlds=replica_worlds,
                        actions=replica_actions,
                        seeds=replica_seeds,
                        iterations=replica_iterations,
                        seed=int(self.replica_rng.integers(0, 2**31)),
                        mirror=self._get_replica_mirror(),
                        memory=self._memory_for(battle),
                    )
                    selected = int(
                        self.replica_rng.choice(len(result.actions), p=result.probabilities)
                    )
                    chosen = result.actions[selected]
                else:
                    logits, _ = self.policy.score(battle, legal)
                    if len(logits) != len(legal) or not np.isfinite(logits).all():
                        raise ValueError("replication model returned invalid order scores")
                    chosen = legal[int(np.argmax(logits))]
                wire = choice_string(chosen)
                if wire not in {choice_string(order) for order in legal}:
                    raise ValueError(
                        f"replication model selected an order absent from request: {wire}"
                    )
                return chosen

        return ReplicaLadderPlayer(
            replica_checkpoint=checkpoint_path,
            replica_device=device,
            **player_kwargs,
        )

    from vgc.rl.opponents import load_snapshot

    if policy_mode == "hybrid":
        from vgc.rl.search_guidance import NeuralSearchPlayer

        class HybridLadderPlayer(NeuralSearchPlayer, LadderPlayer):
            def __init__(
                self, *, hybrid_checkpoint: Path, hybrid_device: str, **kwargs
            ) -> None:
                self.learned_checkpoint_path = hybrid_checkpoint
                self.learned_checkpoint_sha256 = checkpoint_sha256(hybrid_checkpoint)
                self.hybrid_mode = True
                model = load_snapshot(hybrid_checkpoint, device=hybrid_device)
                super().__init__(
                    model=model,
                    checkpoint_path=hybrid_checkpoint,
                    mode="hybrid",
                    device=hybrid_device,
                    safety_slots=safety_slots,
                    **kwargs,
                )
                self._written_decision_records = 0

            def _battle_finished_callback(self, battle: AbstractBattle) -> None:
                # Stamps win/loss onto this battle's decision records BEFORE they are
                # flushed, then defers replay/trace handling like every other mode.
                NeuralSearchPlayer._battle_finished_callback(self, battle)
                records_path = self.artifacts_dir / "neural_decisions.jsonl"
                with records_path.open("a") as out:
                    for record in self.decision_records[self._written_decision_records :]:
                        out.write(json.dumps(record, sort_keys=True) + "\n")
                self._written_decision_records = len(self.decision_records)
                LadderPlayer._battle_finished_callback(self, battle)

        return HybridLadderPlayer(
            hybrid_checkpoint=checkpoint_path,
            hybrid_device=device,
            **player_kwargs,
        )

    if policy_mode != "deterministic":
        raise ValueError(f"unknown policy_mode {policy_mode!r}")

    from vgc.rl.player import PpoVgcPlayer

    class LearnedLadderPlayer(PpoVgcPlayer, LadderPlayer):
        def __init__(self, *, learned_checkpoint: Path, learned_device: str, **kwargs) -> None:
            self.learned_checkpoint_path = learned_checkpoint
            self.learned_checkpoint_sha256 = checkpoint_sha256(learned_checkpoint)
            model = load_snapshot(learned_checkpoint, device=learned_device)
            super().__init__(
                model=model,
                device=learned_device,
                deterministic=True,
                **kwargs,
            )

        def _battle_finished_callback(self, battle: AbstractBattle) -> None:
            PpoVgcPlayer._battle_finished_callback(self, battle)
            LadderPlayer._battle_finished_callback(self, battle)

    return LearnedLadderPlayer(
        learned_checkpoint=checkpoint_path,
        learned_device=device,
        **player_kwargs,
    )


def _session_id() -> str:
    return datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")


async def _safe_stop_listening(player: Player, timeout_seconds: float = 15.0) -> None:
    """Best-effort websocket teardown. A connection that already died server-side (e.g.
    a keepalive ping timeout) can make `stop_listening()` itself hang or raise
    `TimeoutError` ("timed out while closing connection") -- during reconnect/cleanup we
    don't care, we're discarding this client regardless, so swallow (and log) any
    failure here rather than let it propagate and abort session-level retry logic.
    """
    close_mirror = getattr(player, "close_replica_mirror", None)
    if close_mirror is not None:
        with suppress(Exception):
            close_mirror()
    try:
        await asyncio.wait_for(player.ps_client.stop_listening(), timeout=timeout_seconds)
    except Exception:  # noqa: BLE001 - teardown of a dead client must never propagate
        player.logger.debug(
            "stop_listening during teardown failed; discarding client anyway", exc_info=True
        )


def _deduplicate_poke_env_stream_handlers(logger: logging.Logger) -> None:
    """Keep one copy of poke-env's console handler for a reused account logger.

    ``PSClient`` adds a new ``StreamHandler`` every time a client is constructed, while
    Python returns the same logger object for every reconnect under one username. Without
    cleanup, the same network error is printed once per client created during the session.
    Leave custom handlers alone; only collapse handlers with poke-env's exact formatter.
    """

    matching_handlers = [
        handler
        for handler in logger.handlers
        if isinstance(handler, logging.StreamHandler)
        and handler.formatter is not None
        and handler.formatter._fmt == POKE_ENV_LOG_FORMAT
    ]
    for handler in matching_handlers[1:]:
        logger.removeHandler(handler)
        handler.close()


def _listener_stopped(player: Player) -> bool:
    """Return whether poke-env's websocket listener has exited."""

    listener = getattr(player.ps_client, "_listening_coroutine", None)
    return listener is not None and listener.done()


async def _await_one_ladder_game(
    player: LadderPlayer,
    *,
    poll_seconds: float = LADDER_PROGRESS_POLL_SECONDS,
) -> None:
    """Wait through matchmaking and battle while the websocket listener is healthy.

    Neither public matchmaking nor an active timer-controlled Showdown battle has a safe
    client-side wall-clock limit. Applying ``asyncio.wait_for`` to either can orphan a
    search or disconnect a battle that the server still considers active. The websocket
    listener exiting is the reconnect signal; Showdown's battle timer bounds actual play.
    """

    if poll_seconds <= 0:
        raise ValueError("poll_seconds must be positive")

    ladder_task = asyncio.create_task(player.ladder(1))
    try:
        while True:
            if ladder_task.done():
                await ladder_task
                return

            if _listener_stopped(player):
                raise ConnectionError("Showdown websocket listener stopped during ladder search")

            await asyncio.wait({ladder_task}, timeout=poll_seconds)
    finally:
        if not ladder_task.done():
            ladder_task.cancel()
            with suppress(asyncio.CancelledError):
                await ladder_task


def _append_completed_records(records: list[dict[str, object]], player: LadderPlayer) -> int:
    """Append each flushed battle record once and return the number added."""

    seen_battle_tags = {record.get("battle_tag") for record in records}
    added = 0
    for record in player.completed_records:
        battle_tag = record.get("battle_tag")
        if battle_tag in seen_battle_tags:
            continue
        records.append(record)
        seen_battle_tags.add(battle_tag)
        added += 1
    return added


def resolve_output_paths(
    local_smoke: bool, log: Path | None, artifacts_dir: Path | None
) -> tuple[Path, Path]:
    """Resolve the effective ``(artifacts_dir, log_path)`` pair from parsed CLI args.

    An explicit ``--log``/``--artifacts-dir`` value always wins, in either mode. When the
    caller didn't override them, the default depends on ``local_smoke``:
    ``--local-smoke`` sessions fall back to the ``-local-smoke`` paths (never the public
    ladder's), while live sessions fall back to the original public-ladder defaults. Pure
    and argparse-free so it's directly unit-testable (see tests/test_ladder.py).
    """
    if local_smoke:
        default_artifacts_dir = DEFAULT_LOCAL_SMOKE_ARTIFACTS_DIR
        default_log = DEFAULT_LOCAL_SMOKE_LOG_PATH
    else:
        default_artifacts_dir = DEFAULT_ARTIFACTS_DIR
        default_log = DEFAULT_LOG_PATH
    resolved_artifacts_dir = artifacts_dir if artifacts_dir is not None else default_artifacts_dir
    resolved_log = log if log is not None else default_log
    return resolved_artifacts_dir, resolved_log


def session_config(
    search: bool = True,
    bc: bool = False,
    value: bool = False,
    horizon: bool = True,
    exact_judge: bool = False,
    llm_preview: str | None = None,
    rust_selective_blend: bool = False,
) -> PolicyConfig:
    """The `PolicyConfig` for one ladder session (smoke or live): the default config
    (robust-response search), optionally changed to the diagnostic myopic path
    (`--myopic`) and composably extended with the BC v2 candidate re-ranker (`--bc`)
    and/or the outcome value head
    (`--value`). Search is now required by the first-principles policy and defaults on;
    BC/value remain opt-in. `--value` is only actually CONSUMED inside
    `vgc.search.search_joint_orders` (see `PolicyConfig.use_value_head`'s comment), so
    it composes freely but is a no-op without `--search` -- same "orthogonal flags,
    some combinations degrade to a no-op" contract `--bc` already has (e.g. a value-only
    checkpoint at `bc_checkpoint_path` would make `--bc` itself a no-op the same way).
    Pure and argparse-free so it's directly unit-testable (see tests/test_ladder.py).
    """
    config = replace(
        PolicyConfig(log_decisions=True),
        use_two_ply_search=search,
        use_rolling_horizon=search and horizon,
        search_diverse_candidates=search and horizon,
        rust_selective_blend=rust_selective_blend,
    )
    if bc:
        config = replace(config, use_bc_policy=True)
    if value:
        config = replace(config, use_value_head=True)
    if exact_judge:
        # The exact engine re-ranks the fast search's shortlist within the clock budget
        # (PolicyConfig.exact_judge_live; held-out A/B 2026-10-04: 54.4% vs fast search).
        config = replace(config, exact_judge_live=True)
    if llm_preview:
        # GPT-6 Luna picks our 4 and leads at team preview (held-out A/B 2026-10-04 at
        # "medium": 53.6% vs the heuristic preview); any failure keeps the heuristic pick.
        config = replace(
            config,
            llm_preview_enabled=True,
            llm_preview_level=llm_preview,
            llm_preview_budget_s=30.0,
        )
    return config


def _policy_tag(config: PolicyConfig) -> str:
    """Machine-readable ``"policy"`` field for ``runs/ladder.jsonl`` records: ``"myopic"``
    when no opt-in knob is engaged, else ``"+"``-joined tags for whichever of
    ``search``/``bc``/``value`` are (in that order, e.g. ``"search+bc"``,
    ``"search+value"``, ``"bc+value"``, ``"search+bc+value"``). ``"myopic"`` alone
    (no flags) matches the pre-``--bc``/``--value`` tag exactly, so old records stay
    comparable.
    """
    parts = []
    if config.use_two_ply_search:
        parts.append("search")
    if config.use_two_ply_search and config.use_rolling_horizon:
        parts.append("horizon")
    if config.use_bc_policy:
        parts.append("bc")
    if config.use_value_head:
        parts.append("value")
    if config.exact_judge_live:
        parts.append("exactjudge")
    if config.llm_preview_enabled:
        parts.append(f"llmpreview-{config.llm_preview_level}")
    return "+".join(parts) if parts else "myopic"


def policy_label(config: PolicyConfig) -> str:
    """Human-readable mode name for startup/summary output, so a ladder session's
    ``runs/ladder.jsonl`` records (which also carry a machine-readable ``"policy"``
    field -- see `_policy_tag`/`LadderPlayer._write_battle_record`) are attributable at a
    glance.
    """
    base = "2-ply search" if config.use_two_ply_search else "myopic evaluator"
    extras = []
    if config.use_two_ply_search and config.use_rolling_horizon:
        extras.append("rolling horizon")
    if config.use_bc_policy:
        extras.append("BC re-rank")
    if config.use_value_head:
        extras.append("value head")
    if extras:
        return f"{base} + {' + '.join(extras)}"
    return base


async def run_local_smoke(
    *,
    n_games: int,
    team: str,
    opponent: str,
    artifacts_dir: Path,
    log_path: Path,
    config: PolicyConfig | None = None,
    checkpoint_path: Path | None = None,
    device: str = "cpu",
    timeout_seconds: float = 60.0,
    policy_mode: str = "deterministic",
    safety_slots: int = 4,
    replica_worlds: int = 4,
    replica_actions: int = 4,
    replica_seeds: int = 2,
    replica_iterations: int = 400,
    replica_seed: int = 1,
    rust_preview_search: bool = True,
    rust_turn2_branch: int = 1,
    rust_search_mode: str = "matrix",
    rust_mcts_simulations: int = 96,
) -> list[dict[str, object]]:
    """Exercise the ladder artifact pipeline using a local direct challenge."""

    config = config or PolicyConfig(log_decisions=True)
    session_id = f"local-{_session_id()}"
    player = _make_session_player(
        checkpoint_path=checkpoint_path,
        device=device,
        policy_mode=policy_mode,
        safety_slots=safety_slots,
        replica_worlds=replica_worlds,
        replica_actions=replica_actions,
        replica_seeds=replica_seeds,
        replica_iterations=replica_iterations,
        replica_seed=replica_seed,
        rust_preview_search=rust_preview_search,
        rust_turn2_branch=rust_turn2_branch,
        rust_search_mode=rust_search_mode,
        rust_mcts_simulations=rust_mcts_simulations,
        artifacts_dir=artifacts_dir,
        log_path=log_path,
        session_id=session_id,
        config=config,
        team=team,
        battle_format=FORMAT_ID,
        accept_open_team_sheet=False,
        server_configuration=LocalhostServerConfiguration,
    )
    anchor = make_player(
        opponent,
        team,
        FORMAT_ID,
        accept_open_team_sheet=False,
        server_configuration=LocalhostServerConfiguration,
    )
    try:
        await asyncio.wait_for(
            player.battle_against(anchor, n_battles=n_games), timeout=timeout_seconds
        )
        await player.flush_finished_battles(delay_seconds=0.1)
    finally:
        # Same dead-connection teardown hazard as run_live_session: guard both closes so a
        # hung/raising stop_listening() can't mask the real result (or a real exception).
        await _safe_stop_listening(player)
        await _safe_stop_listening(anchor)
    return player.completed_records


async def run_live_session(
    *,
    n_games: int,
    team: str,
    credentials: Credentials,
    artifacts_dir: Path,
    log_path: Path,
    config: PolicyConfig,
    game_timeout_seconds: float,
    max_retries: int,
    checkpoint_path: Path | None = None,
    device: str = "cpu",
    policy_mode: str = "deterministic",
    safety_slots: int = 4,
    replica_worlds: int = 4,
    replica_actions: int = 4,
    replica_seeds: int = 2,
    replica_iterations: int = 400,
    replica_seed: int = 1,
    rust_preview_search: bool = True,
    rust_turn2_branch: int = 1,
    rust_search_mode: str = "matrix",
    rust_mcts_simulations: int = 96,
) -> list[dict[str, object]]:
    """Play one ladder game at a time, recreating the client after connection failures.

    ``game_timeout_seconds`` is retained for API/CLI compatibility but intentionally does
    not bound a public search or battle. A quiet queue and a timer-controlled active game
    are both healthy; a stopped websocket listener is the reconnect signal while waiting.
    """

    session_id = _session_id()
    records: list[dict[str, object]] = []
    player: LadderPlayer | None = None
    consecutive_failures = 0
    try:
        while len(records) < n_games:
            if player is None:
                player = _make_session_player(
                    checkpoint_path=checkpoint_path,
                    device=device,
                    policy_mode=policy_mode,
                    safety_slots=safety_slots,
                    replica_worlds=replica_worlds,
                    replica_actions=replica_actions,
                    replica_seeds=replica_seeds,
                    replica_iterations=replica_iterations,
                    replica_seed=replica_seed,
                    rust_preview_search=rust_preview_search,
                    rust_turn2_branch=rust_turn2_branch,
                    rust_search_mode=rust_search_mode,
                    rust_mcts_simulations=rust_mcts_simulations,
                    artifacts_dir=artifacts_dir,
                    log_path=log_path,
                    session_id=session_id,
                    account_configuration=AccountConfiguration(
                        credentials.username, credentials.password
                    ),
                    config=config,
                    team=team,
                    battle_format=FORMAT_ID,
                    accept_open_team_sheet=False,
                    server_configuration=ShowdownServerConfiguration,
                )
            previous_finished = player.n_finished_battles
            try:
                await _await_one_ladder_game(player)
                await player.flush_finished_battles(delay_seconds=1.0)
                if player.n_finished_battles <= previous_finished:
                    raise RuntimeError("ladder call returned without a completed battle")
                _append_completed_records(records, player)
                consecutive_failures = 0
            except Exception:  # noqa: BLE001 - reconnect boundary for network failures
                try:
                    await player.flush_finished_battles()
                except Exception:  # noqa: BLE001 - the connection that failed above is
                    # often the same one flush_finished_battles would need -- never let
                    # a flush-on-the-way-out mask the real failure or abort the retry.
                    player.logger.debug(
                        "flush_finished_battles during teardown failed", exc_info=True
                    )
                recovered_records = _append_completed_records(records, player)
                if recovered_records:
                    consecutive_failures = 0
                    player.logger.exception(
                        "Ladder call failed after %d completed battle(s) were recovered; "
                        "reconnecting",
                        recovered_records,
                    )
                else:
                    consecutive_failures += 1
                    player.logger.exception(
                        "Ladder game failed; reconnecting (%d/%d)",
                        consecutive_failures,
                        max_retries,
                    )
                dead_player = player
                player = None  # discard BEFORE teardown -- a hung/raising
                # stop_listening() on an already-dead connection must never leave
                # `player` looking "still alive" to the retry loop above.
                await _safe_stop_listening(dead_player)
                if not recovered_records and consecutive_failures > max_retries:
                    raise
    finally:
        if player is not None:
            await _safe_stop_listening(player)
    return records[:n_games]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=1, help="number of games")
    parser.add_argument("--team", type=Path, default=TEAMS_DIR / "meta1.packed.txt")
    parser.add_argument(
        "--artifacts-dir",
        type=Path,
        default=None,
        help=(
            "directory for replays/traces (default: "
            f"{DEFAULT_ARTIFACTS_DIR} normally, {DEFAULT_LOCAL_SMOKE_ARTIFACTS_DIR} "
            "under --local-smoke)"
        ),
    )
    parser.add_argument(
        "--log",
        type=Path,
        default=None,
        help=(
            "append-only outcome JSONL path (default: "
            f"{DEFAULT_LOG_PATH} normally, {DEFAULT_LOCAL_SMOKE_LOG_PATH} "
            "under --local-smoke)"
        ),
    )
    parser.add_argument("--credentials-file", type=Path, default=DEFAULT_CREDENTIALS_FILE)
    parser.add_argument(
        "--game-timeout",
        type=float,
        default=300.0,
        help=(
            "local-smoke timeout in seconds; public ladder searches and timer-controlled "
            "battles wait while their websocket is healthy"
        ),
    )
    parser.add_argument(
        "--max-retries",
        type=int,
        default=5,
        help=(
            "consecutive reconnects allowed before giving up (resets to 0 after any "
            "completed game, so this bounds a losing STREAK of connection failures, "
            "not a lifetime/cumulative count across the whole session)"
        ),
    )
    parser.add_argument(
        "--local-smoke",
        action="store_true",
        help="challenge a local baseline instead of joining the public ladder",
    )
    parser.add_argument("--opponent", choices=sorted(BASELINES), default="heuristic")
    parser.add_argument(
        "--search",
        action="store_true",
        default=True,
        help=(
            "use the first-principles robust-response search (now the default; retained "
            "as a backwards-compatible explicit flag)"
        ),
    )
    parser.add_argument(
        "--myopic",
        action="store_false",
        dest="search",
        help="diagnostic opt-out: use the old one-turn evaluator without response search",
    )
    parser.add_argument(
        "--horizon",
        action="store_true",
        default=True,
        help="use persistent battle context plus the rolling future-position forecast (default)",
    )
    parser.add_argument(
        "--shallow-horizon",
        action="store_false",
        dest="horizon",
        help="diagnostic opt-out: keep response search but disable future-position planning",
    )
    parser.add_argument(
        "--bc",
        action="store_true",
        help=(
            "enable the BC v2 candidate re-ranker (PolicyConfig.use_bc_policy) for this "
            "session, composable with --search -- an explicit per-session A/B opt-in "
            "against real opponents (see PolicyConfig's comment for why)"
        ),
    )
    parser.add_argument(
        "--exact-judge",
        action="store_true",
        help=(
            "let the exact Showdown engine re-rank the fast search's shortlist within the "
            "turn clock (PolicyConfig.exact_judge_live)"
        ),
    )
    parser.add_argument(
        "--llm-preview",
        choices=("none", "low", "medium"),
        default=None,
        help=(
            "let GPT-6 Luna pick our 4 and leads at team preview at this reasoning level "
            "(needs OPENAI_API_KEY; 'medium' is the tested setting)"
        ),
    )
    parser.add_argument(
        "--value",
        action="store_true",
        help=(
            "enable the outcome value head (PolicyConfig.use_value_head) for this "
            "session, composable with --search/--bc -- only actually consumed inside "
            "the 2-ply search, so it's a no-op without --search (see PolicyConfig's "
            "comment for why)"
        ),
    )
    parser.add_argument(
        "--policy-checkpoint",
        type=Path,
        default=None,
        help=(
            "explicit learned-policy checkpoint to run deterministically; default stays "
            "on the shipped heuristic policy"
        ),
    )
    parser.add_argument(
        "--model-release",
        type=Path,
        default=None,
        help="verified release evidence for the exact model; required for public hybrid play",
    )
    parser.add_argument(
        "--policy-mode",
        choices=("deterministic", "hybrid", "replica", "replica-search", "rust", "rust-search"),
        default="deterministic",
        help=(
            "with --policy-checkpoint: 'deterministic' plays the legacy network's argmax; "
            "'hybrid' keeps exchange search with neural shortlist guidance; 'replica' runs "
            "the from-scratch replication transformer directly; 'replica-search' adds "
            "one-turn sampled-world lookahead search; 'rust' / 'rust-search' run the "
            "native Rust VecEnv/ChannelSession policy with or without Rust pikapro search"
        ),
    )
    parser.add_argument(
        "--safety-slots",
        type=int,
        default=4,
        help="hybrid mode only: heuristic-reserved slots inside the shortlist budget",
    )
    parser.add_argument(
        "--replica-worlds",
        type=int,
        default=None,
        help="sampled hidden-information worlds per decision (defaults: 10 for rust-search, 4 for replica-search)",
    )
    parser.add_argument(
        "--replica-actions",
        type=int,
        default=None,
        help="top candidate actions per side in lookahead (defaults: 8 for rust-search, 4 for replica-search)",
    )
    parser.add_argument(
        "--replica-seeds",
        type=int,
        default=None,
        help="RNG rollouts per action pairing (defaults: 4 for rust-search, 2 for replica-search)",
    )
    parser.add_argument(
        "--replica-iterations",
        type=int,
        default=None,
        help="game-solver iterations per decision (defaults: 2000 for rust-search, 400 for replica-search)",
    )
    parser.add_argument(
        "--replica-seed",
        type=int,
        default=1,
        help="base RNG seed for world sampling",
    )
    parser.add_argument(
        "--no-rust-preview-search",
        action="store_true",
        help="rust-search mode only: disable 2-turn Rust lookahead at Team Preview (A/B control)",
    )
    parser.add_argument(
        "--rust-turn2-branch",
        type=int,
        default=1,
        help="rust-search mode only: Turn-2 2x2 Nash mini-game branching per side (1 disables, 2 enables)",
    )
    parser.add_argument(
        "--rust-search-mode",
        choices=("matrix", "mcts", "hybrid"),
        default="matrix",
        help="rust-search turn backend: 'matrix' (default 2-turn), 'mcts' (SM-MCTS), or 'hybrid' (Matrix+MCTS)",
    )
    parser.add_argument(
        "--rust-mcts-simulations",
        type=int,
        default=96,
        help="rust-search MCTS simulations per belief world (when --rust-search-mode=mcts)",
    )
    parser.add_argument(
        "--rust-selective-blend",
        action="store_true",
        help="opt into selective two/three-turn matrix search with a V5 history checkpoint",
    )
    parser.add_argument(
        "--rust-ablation", choices=("original", "width", "depth", *COVERAGE_ARMS, *CALIBRATION_ARMS),
        help="matched V5 experiment including reply width (d adds opponent diversity)",
    )
    parser.add_argument("--device", default="auto", help="learned-policy inference device")
    parser.add_argument(
        "--no-sync-showdown",
        action="store_true",
        help=(
            "public ladder only: do not auto-update Showdown/data before playing; a parity "
            "mismatch then just blocks (see tools/sync_showdown.py)"
        ),
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.n < 1:
        raise ValueError("--n must be at least 1")
    is_rust_search = args.policy_mode == "rust-search"
    eff_worlds = args.replica_worlds if args.replica_worlds is not None else (10 if is_rust_search else 4)
    eff_actions = args.replica_actions if args.replica_actions is not None else (8 if is_rust_search else 4)
    eff_seeds = args.replica_seeds if args.replica_seeds is not None else (4 if is_rust_search else 2)
    eff_iters = args.replica_iterations if args.replica_iterations is not None else (2000 if is_rust_search else 400)
    if args.rust_ablation and (args.rust_selective_blend or not args.no_rust_preview_search):
        raise SystemExit("Use --rust-ablation with --no-rust-preview-search and no blend override")
    if args.rust_selective_blend or args.rust_ablation:
        validate_selective_blend({
            "selective_blend": True, "policy_mode": args.policy_mode,
            "mode": args.rust_search_mode, "worlds": eff_worlds,
            "actions": eff_actions, "seeds": eff_seeds,
            "iterations": eff_iters, "turn2_branch": args.rust_turn2_branch,
        })
    if not args.local_smoke and not args.no_sync_showdown:
        try:
            synced = sync_showdown(log=lambda line: print(f"sync: {line}"))
        except SyncBlocked as exc:
            raise SystemExit(f"Blocked public ladder play: {exc}") from exc
        if synced.status == "synced":
            # Rule data was re-exported under this process; restart so nothing already
            # imported keeps the old tables.
            print("sync: restarting with the refreshed data")
            os.execv(sys.executable, [sys.executable, *sys.argv, "--no-sync-showdown"])
    artifacts_dir, log_path = resolve_output_paths(args.local_smoke, args.log, args.artifacts_dir)
    config = session_config(args.search, args.bc, args.value, args.horizon, args.exact_judge,
                            args.llm_preview, args.rust_selective_blend)
    config = replace(config, rust_search_mode=args.rust_search_mode,
                     rust_mcts_simulations=args.rust_mcts_simulations)
    if args.rust_ablation:
        config = AblationConfig(**vars(replace(config, rust_selective_blend=args.rust_ablation == "depth")),
                                rust_search_ablation=args.rust_ablation)
    if args.policy_checkpoint is not None and not args.policy_checkpoint.is_file():
        raise FileNotFoundError(f"learned policy checkpoint not found: {args.policy_checkpoint}")
    if (
        args.policy_mode in ("hybrid", "replica", "replica-search", "rust", "rust-search")
        and args.policy_checkpoint is None
    ):
        raise SystemExit(f"--policy-mode {args.policy_mode} requires --policy-checkpoint")
    selected_policy = (
        f"{args.policy_mode} checkpoint {args.policy_checkpoint}"
        if args.policy_checkpoint is not None
        else policy_label(config)
    )
    print(f"policy: {selected_policy}")
    team = args.team.read_text().strip()
    rust_preview_search = not args.no_rust_preview_search

    if args.local_smoke:
        records = asyncio.run(
            run_local_smoke(
                n_games=args.n,
                team=team,
                opponent=args.opponent,
                artifacts_dir=artifacts_dir,
                log_path=log_path,
                config=config,
                checkpoint_path=args.policy_checkpoint,
                device=args.device,
                policy_mode=args.policy_mode,
                safety_slots=args.safety_slots,
                replica_worlds=eff_worlds,
                replica_actions=eff_actions,
                replica_seeds=eff_seeds,
                replica_iterations=eff_iters,
                replica_seed=args.replica_seed,
                rust_preview_search=rust_preview_search,
                rust_turn2_branch=args.rust_turn2_branch,
                rust_search_mode=args.rust_search_mode,
                rust_mcts_simulations=args.rust_mcts_simulations,
                timeout_seconds=args.game_timeout,
            )
        )
    else:
        # Fail closed: public results are not interpretable while legal mechanics remain
        # partial/missing. Local smoke stays available for mechanics development.
        enforce_mechanics_gate_for_cli("public ladder play")
        enforce_battle_state_gate_for_cli("public ladder play")
        enforce_action_gate_for_cli("public ladder play")
        enforce_showdown_parity_for_cli("public ladder play")
        if args.policy_checkpoint is not None:
            if args.policy_mode in ("replica", "replica-search"):
                from vgc.rl.replication_policy import load_replication_policy

                # Fail closed if the checkpoint version or Champions vocabulary mismatches.
                load_replication_policy(args.policy_checkpoint, device="cpu")
            elif args.policy_mode in ("rust", "rust-search"):
                from vgc.rl.v5_live import load_live_rust_policy

                load_live_rust_policy(args.policy_checkpoint, device="cpu")
            else:
                if args.policy_mode != "hybrid":
                    raise SystemExit(
                        "public ladder play with a learned checkpoint requires --policy-mode "
                        "hybrid (with --model-release) or --policy-mode replica/replica-search"
                    )
                import torch

                checkpoint_payload = torch.load(
                    args.policy_checkpoint, map_location="cpu", weights_only=False
                )
                if checkpoint_payload.get("use_mechanics_features") is not True:
                    raise SystemExit(
                        "public ladder play requires a checkpoint trained with the complete "
                        "mechanics input"
                    )
                from vgc.model_release import enforce_model_release_for_cli

                enforce_model_release_for_cli(
                    args.model_release,
                    args.policy_checkpoint,
                    config,
                    safety_slots=args.safety_slots,
                )
        credentials = load_credentials(args.credentials_file)
        records = asyncio.run(
            run_live_session(
                n_games=args.n,
                team=team,
                credentials=credentials,
                artifacts_dir=artifacts_dir,
                log_path=log_path,
                config=config,
                checkpoint_path=args.policy_checkpoint,
                device=args.device,
                policy_mode=args.policy_mode,
                safety_slots=args.safety_slots,
                replica_worlds=eff_worlds,
                replica_actions=eff_actions,
                replica_seeds=eff_seeds,
                replica_iterations=eff_iters,
                replica_seed=args.replica_seed,
                rust_preview_search=rust_preview_search,
                rust_turn2_branch=args.rust_turn2_branch,
                rust_search_mode=args.rust_search_mode,
                rust_mcts_simulations=args.rust_mcts_simulations,
                game_timeout_seconds=args.game_timeout,
                max_retries=args.max_retries,
            )
        )
    wins = sum(record.get("won") is True for record in records)
    print(f"completed {len(records)} games: {wins} wins, {len(records) - wins} non-wins")
    print(f"policy: {selected_policy}")
    print(f"artifacts: {artifacts_dir}")
    print(f"session log: {log_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
