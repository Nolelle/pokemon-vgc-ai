"""Autoregressive factored transformer policy over pikapro's native Rust `rich` observation.

Reads the flat 1,028-float `observation="rich"` tensor directly from:
- `pikapro.rl.VecEnv(..., observation="rich", masks="factored")` (self-play training)
- `pikapro.rl.ChannelSession(..., observation="rich", masks="factored")` (live Showdown play)
- `pikapro.Battle.encode_rich(side)` / `encode_state_rich(side)` (Rust lookahead search)

Architecture (v2 — move-order & team-slot equivariant):
- Encoder-only Transformer over the 12 Pokémon tokens + 1 global field/side token.
- Zero positional slot bias on own Pokémon or moves: every Pokémon and move generalizes
  100% identically regardless of team-slot ordering or move-slot ordering on unseen teams.
- Semantic move head scores each of the acting Pokémon's 4 moves directly from its move
  embedding, PP fraction, and disabled flag into the 10 `(target, mega)` variants.
- Semantic switch head scores each of the 6 own Pokémon directly from its contextualized
  Transformer token.
- Autoregressive Slot 1 conditioning encodes the semantic meaning of Slot 0's chosen move
  (move embedding + target/mega variant) or switch target (Pokémon token) rather than a
  blind action index.
"""

from __future__ import annotations

import functools
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

try:
    import pikapro
    import pikapro.rl as rl
except ImportError:  # pragma: no cover - optional replica extra
    pikapro = None  # type: ignore[assignment]
    rl = None  # type: ignore[assignment]

from vgc.damage import to_id
from vgc.data import load_moves, load_species, load_typechart

RICH_MON_WIDTH = 95
RICH_MON_IDS = 8
RICH_MON_SCALARS = RICH_MON_WIDTH - RICH_MON_IDS  # 87
RICH_SIDE_WIDTH = 20
RICH_FIELD_WIDTH = 28
RICH_GLOBAL_DIM = 2 * RICH_SIDE_WIDTH + RICH_FIELD_WIDTH  # 68
RICH_OBS_SIZE = 12 * RICH_MON_WIDTH + RICH_GLOBAL_DIM  # 1208
RICH_FIELD_TURN_IDX = 12 * RICH_MON_WIDTH + 2 * RICH_SIDE_WIDTH + 20
RUST_POLICY_VERSION = 4
SUPPORTED_RUST_POLICY_VERSIONS = (2, 3, 4)

_MOVE_META_DIM_V3 = 32
_MOVE_META_DIM_V4 = 48
_SPEED_FEAT_DIM_V3 = 4
_SPEED_FEAT_DIM_V4 = 8
_COMBAT_PHYS_DIM = 12
_MOVE_MATCHUP_DIM = 8
_TYPES_ORDER = (
    "normal",
    "fire",
    "water",
    "electric",
    "grass",
    "ice",
    "fighting",
    "poison",
    "ground",
    "flying",
    "psychic",
    "bug",
    "rock",
    "ghost",
    "dragon",
    "dark",
    "steel",
    "fairy",
)
_TYPE_TO_IDX = {t: i for i, t in enumerate(_TYPES_ORDER)}
_PROTECT_MOVES = frozenset(
    {
        "protect",
        "detect",
        "spikyshield",
        "kingsshield",
        "banefulbunker",
        "obstruct",
        "silktrap",
        "burningbulwark",
        "wideguard",
        "quickguard",
        "matblock",
    }
)


_PIVOT_MOVES = frozenset(
    {"uturn", "voltswitch", "flipturn", "partingshot", "chillyreception", "shedtail", "teleport", "batonpass"}
)
_REDIRECT_MOVES = frozenset({"followme", "ragepowder", "spotlight"})
_TURN1_ONLY_MOVES = frozenset({"fakeout", "firstimpression"})
_ALLY_SUPPORT_MOVES = frozenset(
    {"helpinghand", "coaching", "decorate", "acupressure", "instruct", "floralhealing", "pollenpuff", "lifedew", "healpulse"}
)
_SCREEN_BREAK_MOVES = frozenset({"brickbreak", "psychicfangs", "ragingbull"})
_ALT_SCALE_OR_UNAWARE_MOVES = frozenset({"bodypress", "foulplay", "sacredsword", "darkestlariat"})
_ITEM_DISRUPT_MOVES = frozenset(
    {"knockoff", "trick", "switcheroo", "thief", "covet", "incinerate", "corrosivegas"}
)
_CLEAR_BOOST_MOVES = frozenset({"haze", "clearsmog"})
_RECOIL_OR_SELFKO_MOVES = frozenset(
    {
        "flareblitz",
        "bravebird",
        "woodhammer",
        "wavecrash",
        "doubleedge",
        "wildcharge",
        "headcharge",
        "headsmash",
        "takedown",
        "submission",
        "explosion",
        "selfdestruct",
        "finalgambit",
        "memento",
        "healingwish",
        "lunardance",
        "steelbeam",
        "mindblown",
        "chloroblast",
    }
)
_SELF_STAT_DROP_MOVES = frozenset(
    {
        "closecombat",
        "dracometeor",
        "overheat",
        "leafstorm",
        "superpower",
        "headlongrush",
        "armorcannon",
        "makeitrain",
        "fleurcannon",
        "psychoboost",
        "hyperspacefury",
        "spinout",
        "hammerarm",
        "icehammer",
        "vcreate",
        "scaleshot",
        "clangingscales",
    }
)
_SETUP_STATUS_MOVES = frozenset(
    {
        "clangoroussoul",
        "noretreat",
        "bellydrum",
        "shellsmash",
        "filletaway",
        "tidyup",
        "victorydance",
        "quiverdance",
        "dragondance",
        "swordsdance",
        "nastyplot",
        "calmmind",
        "bulkup",
        "irondefense",
        "amnesia",
        "coil",
        "workup",
        "howl",
        "tailglow",
        "curse",
    }
)
_CONDITIONAL_MOVES = frozenset(
    {
        "expandingforce",
        "grassyglide",
        "risingvoltage",
        "mistyexplosion",
        "terrainpulse",
        "weatherball",
        "solarbeam",
        "solarblade",
        "electroshot",
        "hurricane",
        "thunder",
        "blizzard",
        "lastrespects",
        "ragefist",
        "storedpower",
        "facade",
        "knockoff",
        "acrobatics",
        "hex",
        "venoshock",
    }
)


def _has_flinch(entry: dict) -> bool:
    sec = entry.get("secondary")
    if isinstance(sec, dict) and sec.get("volatileStatus") == "flinch":
        return True
    secs = entry.get("secondaries")
    return isinstance(secs, list) and any(
        isinstance(s, dict) and s.get("volatileStatus") == "flinch" for s in secs
    )


def _has_neg_boost(entry: dict) -> bool:
    sec = entry.get("secondary")
    if isinstance(sec, dict) and isinstance(sec.get("boosts"), dict):
        if any(float(v) < 0 for v in sec["boosts"].values()):
            return True
    secs = entry.get("secondaries")
    if isinstance(secs, list):
        for s in secs:
            if isinstance(s, dict) and isinstance(s.get("boosts"), dict):
                if any(float(v) < 0 for v in s["boosts"].values()):
                    return True
    return False


def _has_status_inflict(entry: dict) -> bool:
    if entry.get("volatileStatus") in ("yawn", "confusion") and entry.get("category") == "Status":
        return True
    sec = entry.get("secondary")
    if isinstance(sec, dict) and (sec.get("status") or sec.get("volatileStatus") == "confusion"):
        return True
    secs = entry.get("secondaries")
    if isinstance(secs, list):
        for s in secs:
            if isinstance(s, dict) and (s.get("status") or s.get("volatileStatus") == "confusion"):
                return True
    return entry.get("category") == "Status" and entry.get("name", "").lower().replace(" ", "") in (
        "spore",
        "sleeppowder",
        "hypnosis",
        "willowisp",
        "thunderwave",
        "glare",
        "toxic",
        "poisongas",
        "lovelykiss",
        "darkvoid",
        "sing",
        "stunspore",
    )


def build_move_metadata_table(
    fmt: str = "championsvgc",
    num_rows: int | None = None,
    *,
    meta_dim: int = _MOVE_META_DIM_V3,
) -> np.ndarray:
    """Build a frozen `(num_moves + 2, meta_dim)` static move metadata table indexed by 1-based pikapro move ID.

    Columns `0..31` match `v3` identically; when `meta_dim >= 48` (`v4`), columns `32..47`
    append static Champions VGC deterministic mechanic classes (pivots, redirection, Turn-1
    flinch, ally support, screen break, stat scaling, item disruption, Haze, healing, recoil,
    self-drops, setup, debuffs, status infliction, and conditional field/counter moves).
    """
    names = pikapro.names("moves", fmt)
    rows = int(num_rows) if num_rows is not None else len(names) + 2
    table = np.zeros((rows, int(meta_dim)), dtype=np.float32)
    moves_db = load_moves()
    include_v4 = int(meta_dim) >= _MOVE_META_DIM_V4
    for idx, raw_name in enumerate(names):
        row = idx + 1
        if row >= rows:
            break
        mid = to_id(raw_name)
        entry = moves_db.get(mid)
        if not entry:
            continue
        t_idx = _TYPE_TO_IDX.get(to_id(entry.get("type")))
        if t_idx is not None:
            table[row, t_idx] = 1.0
        cat = str(entry.get("category") or "").lower()
        if cat == "physical":
            table[row, 18] = 1.0
        elif cat == "special":
            table[row, 19] = 1.0
        else:
            table[row, 20] = 1.0
        bp = float(entry.get("basePower") or 0.0)
        table[row, 21] = min(bp / 150.0, 2.0)
        acc = entry.get("accuracy")
        table[row, 22] = 1.0 if acc is True or acc is None else min(float(acc) / 100.0, 1.0)
        prio = float(entry.get("priority") or 0.0)
        table[row, 23] = max(-1.0, min(1.0, prio / 5.0))
        target = str(entry.get("target") or "")
        table[row, 24] = 1.0 if target == "allAdjacentFoes" else 0.0
        table[row, 25] = 1.0 if target in ("allAdjacent", "all") else 0.0
        table[row, 26] = (
            1.0
            if target in ("self", "allySide", "adjacentAlly", "adjacentAllyOrSelf", "allies")
            else 0.0
        )
        flags = entry.get("flags") or {}
        table[row, 27] = 1.0 if flags.get("protect") else 0.0
        table[row, 28] = 1.0 if mid in _PROTECT_MOVES else 0.0
        table[row, 29] = 1.0 if flags.get("contact") else 0.0
        table[row, 30] = 1.0 if flags.get("sound") else 0.0
        table[row, 31] = 1.0 if flags.get("bypasssub") else 0.0
        if include_v4:
            table[row, 32] = 1.0 if mid in _PIVOT_MOVES else 0.0
            table[row, 33] = 1.0 if mid in _REDIRECT_MOVES else 0.0
            table[row, 34] = 1.0 if mid in _TURN1_ONLY_MOVES else 0.0
            table[row, 35] = 1.0 if _has_flinch(entry) else 0.0
            table[row, 36] = 1.0 if mid in _ALLY_SUPPORT_MOVES else 0.0
            table[row, 37] = 1.0 if mid in _SCREEN_BREAK_MOVES else 0.0
            table[row, 38] = 1.0 if mid in _ALT_SCALE_OR_UNAWARE_MOVES else 0.0
            table[row, 39] = 1.0 if mid in _ITEM_DISRUPT_MOVES else 0.0
            table[row, 40] = 1.0 if mid in _CLEAR_BOOST_MOVES else 0.0
            table[row, 41] = 1.0 if flags.get("heal") else 0.0
            table[row, 42] = 1.0 if mid in _RECOIL_OR_SELFKO_MOVES else 0.0
            table[row, 43] = 1.0 if mid in _SELF_STAT_DROP_MOVES else 0.0
            table[row, 44] = 1.0 if mid in _SETUP_STATUS_MOVES else 0.0
            table[row, 45] = 1.0 if (_has_neg_boost(entry) or mid == "partingshot") else 0.0
            table[row, 46] = 1.0 if _has_status_inflict(entry) else 0.0
            table[row, 47] = 1.0 if mid in _CONDITIONAL_MOVES else 0.0
    return table


def _build_type_chart_tensor() -> torch.Tensor:
    chart = torch.ones((18, 18), dtype=torch.float32)
    tc_db = load_typechart()
    for def_t, def_i in _TYPE_TO_IDX.items():
        dmg_taken = (tc_db.get(def_t) or {}).get("damageTaken") or {}
        for atk_raw, code in dmg_taken.items():
            atk_i = _TYPE_TO_IDX.get(to_id(atk_raw))
            if atk_i is None:
                continue
            if code == 1:
                chart[atk_i, def_i] = 2.0
            elif code == 2:
                chart[atk_i, def_i] = 0.5
            elif code == 3:
                chart[atk_i, def_i] = 0.0
    return chart


def _build_v4_physics_tables(
    format_id: str,
    sp_names: list[str],
    it_names: list[str],
    mv_names: list[str],
    num_items: int,
    num_moves: int,
) -> dict[str, torch.Tensor]:
    sp_id_map = {to_id(raw): idx + 1 for idx, raw in enumerate(sp_names)}
    it_id_map = {to_id(raw): idx + 1 for idx, raw in enumerate(it_names)}

    mega_spe_by_item = torch.zeros(num_items, dtype=torch.float32)
    mega_req_sp_by_item = torch.zeros(num_items, dtype=torch.long)
    species_db = load_species()
    for sp_entry in species_db.values():
        if not sp_entry.get("isMega"):
            continue
        req_item = to_id(sp_entry.get("requiredItem"))
        base_sp = to_id(sp_entry.get("baseSpecies"))
        it_id = it_id_map.get(req_item)
        sp_id = sp_id_map.get(base_sp)
        if it_id and sp_id and it_id < num_items:
            mega_spe_by_item[it_id] = float((sp_entry.get("baseStats") or {}).get("spe") or 0.0)
            mega_req_sp_by_item[it_id] = int(sp_id)

    mv_type_idx = torch.full((num_moves,), -1, dtype=torch.long)
    mv_cat_idx = torch.zeros(num_moves, dtype=torch.long)
    mv_bp_norm = torch.zeros(num_moves, dtype=torch.float32)
    mv_prio = torch.zeros(num_moves, dtype=torch.float32)
    mv_sound = torch.zeros(num_moves, dtype=torch.bool)
    mv_bullet = torch.zeros(num_moves, dtype=torch.bool)
    mv_foe_target = torch.zeros(num_moves, dtype=torch.bool)
    moves_db = load_moves()
    for idx, raw in enumerate(mv_names):
        row = idx + 1
        if row >= num_moves:
            break
        entry = moves_db.get(to_id(raw))
        if not entry:
            continue
        t_idx = _TYPE_TO_IDX.get(to_id(entry.get("type")))
        if t_idx is not None:
            mv_type_idx[row] = t_idx
        cat = str(entry.get("category") or "").lower()
        mv_cat_idx[row] = 1 if cat == "physical" else (2 if cat == "special" else 0)
        mv_bp_norm[row] = float(entry.get("basePower") or 0.0) / 150.0
        mv_prio[row] = float(entry.get("priority") or 0.0)
        flags = entry.get("flags") or {}
        mv_sound[row] = bool(flags.get("sound"))
        mv_bullet[row] = bool(flags.get("bullet"))
        tgt = str(entry.get("target") or "")
        mv_foe_target[row] = tgt in ("normal", "any", "allAdjacentFoes", "allAdjacent", "all", "randomNormal", "scripted")

    return {
        "type_chart": _build_type_chart_tensor(),
        "mega_spe_by_item": mega_spe_by_item,
        "mega_req_sp_by_item": mega_req_sp_by_item,
        "mv_type_idx": mv_type_idx,
        "mv_cat_idx": mv_cat_idx,
        "mv_bp_norm": mv_bp_norm,
        "mv_prio": mv_prio,
        "mv_sound": mv_sound,
        "mv_bullet": mv_bullet,
        "mv_foe_target": mv_foe_target,
    }


def _lookup_1based_id(names: list[str], target_id: str) -> int:
    for idx, raw in enumerate(names):
        if to_id(raw) == target_id:
            return idx + 1
    return -1

_MOVE_SLOTS = 4
_VARIANTS_PER_MOVE = 10  # 5 targets x 2 (normal, mega)
_NUM_MOVE_ACTIONS = _MOVE_SLOTS * _VARIANTS_PER_MOVE  # 40
_NUM_SWITCH_ACTIONS = 6
_PASS_ACTION = 46


@dataclass(frozen=True)
class BoardEncoding:
    """Contextualized board tensors produced once per observation batch."""

    context: torch.Tensor  # (B, W)
    own_tokens: torch.Tensor  # (B, 6, W)
    active0: torch.Tensor  # (B, W)
    active1: torch.Tensor  # (B, W)
    foe0: torch.Tensor  # (B, W)
    foe1: torch.Tensor  # (B, W)
    active0_mvs: torch.Tensor  # (B, 4) long move IDs
    active1_mvs: torch.Tensor  # (B, 4) long move IDs
    active0_mfeats: torch.Tensor  # (B, 4, 2) [pp_frac, disabled]
    active1_mfeats: torch.Tensor  # (B, 4, 2) [pp_frac, disabled]
    active0_matchup: torch.Tensor | None = None  # (B, 4, 8) v4 move matchup cues
    active1_matchup: torch.Tensor | None = None  # (B, 4, 8) v4 move matchup cues

    def index(self, idx: torch.Tensor) -> BoardEncoding:
        return BoardEncoding(
            context=self.context[idx],
            own_tokens=self.own_tokens[idx],
            active0=self.active0[idx],
            active1=self.active1[idx],
            foe0=self.foe0[idx],
            foe1=self.foe1[idx],
            active0_mvs=self.active0_mvs[idx],
            active1_mvs=self.active1_mvs[idx],
            active0_mfeats=self.active0_mfeats[idx],
            active1_mfeats=self.active1_mfeats[idx],
            active0_matchup=self.active0_matchup[idx] if self.active0_matchup is not None else None,
            active1_matchup=self.active1_matchup[idx] if self.active1_matchup is not None else None,
        )

    def expand_batch(self, n: int) -> BoardEncoding:
        return BoardEncoding(
            context=self.context.expand(n, -1),
            own_tokens=self.own_tokens.expand(n, -1, -1),
            active0=self.active0.expand(n, -1),
            active1=self.active1.expand(n, -1),
            foe0=self.foe0.expand(n, -1),
            foe1=self.foe1.expand(n, -1),
            active0_mvs=self.active0_mvs.expand(n, -1),
            active1_mvs=self.active1_mvs.expand(n, -1),
            active0_mfeats=self.active0_mfeats.expand(n, -1, -1),
            active1_mfeats=self.active1_mfeats.expand(n, -1, -1),
            active0_matchup=(
                self.active0_matchup.expand(n, -1, -1)
                if self.active0_matchup is not None
                else None
            ),
            active1_matchup=(
                self.active1_matchup.expand(n, -1, -1)
                if self.active1_matchup is not None
                else None
            ),
        )


def champions_dex_sizes(fmt: str = "championsvgc") -> dict[str, int]:
    return {
        "species": len(pikapro.names("species", fmt)),
        "moves": len(pikapro.names("moves", fmt)),
        "abilities": len(pikapro.names("abilities", fmt)),
        "items": len(pikapro.names("items", fmt)),
    }


class RustFactoredPolicy(nn.Module):
    """Equivariant encoder-only transformer with semantic autoregressive doubles heads.

    Supports both v2 (legacy `v3`/`v3b`/`v3c` checkpoints) and v3 (static move metadata,
    computed effective-speed & Trick Room speed-order cues, permutation-symmetric Team
    Preview head with LayerNorm, and configurable Transformer FFN width).
    """

    def __init__(
        self,
        width: int = 192,
        layers: int = 6,
        *,
        format_id: str = "championsvgc",
        dex_sizes: dict[str, int] | None = None,
        policy_version: int = RUST_POLICY_VERSION,
        ffn_mult: int | None = None,
    ) -> None:
        super().__init__()
        if policy_version not in SUPPORTED_RUST_POLICY_VERSIONS:
            raise ValueError(f"unsupported policy_version {policy_version}")
        self.policy_version = int(policy_version)
        self.width = int(width)
        self.layers = int(layers)
        self.ffn_mult = int(ffn_mult) if ffn_mult is not None else (3 if self.policy_version >= 3 else 2)
        self.format_id = str(format_id)
        self.dex_sizes = (
            dict(dex_sizes) if dex_sizes is not None else champions_dex_sizes(format_id)
        )

        space = pikapro.ActionSpace(format_id)
        self.slot_size = int(space.slot_size)
        self.preview_size = int(space.preview_size)
        if self.slot_size != _PASS_ACTION + 1:
            raise ValueError(f"unexpected championsvgc slot_size {self.slot_size}")
        table = rl.action_table(format_id)
        preview_orders = np.asarray(table["preview_orders"], dtype=np.int64)
        self.register_buffer("preview_orders", torch.from_numpy(preview_orders), persistent=False)
        # Precompute unique `(frozenset(lead2), frozenset(back2))` canonical representatives
        # (90 unique groups out of 360 permutations) so v3 `preview_head` runs 4x faster and
        # uses 4x less GPU memory with bit-exact identical output across all 360 orders.
        group_key_to_id: dict[tuple[tuple[int, ...], tuple[int, ...]], int] = {}
        unique_orders: list[np.ndarray] = []
        order_to_group = np.empty(len(preview_orders), dtype=np.int64)
        for oi, row in enumerate(preview_orders):
            key = (tuple(sorted(int(x) for x in row[:2])), tuple(sorted(int(x) for x in row[2:4])))
            gid = group_key_to_id.get(key)
            if gid is None:
                gid = len(unique_orders)
                group_key_to_id[key] = gid
                unique_orders.append(row)
            order_to_group[oi] = gid
        self.register_buffer(
            "preview_unique_orders",
            torch.from_numpy(np.asarray(unique_orders, dtype=np.int64)),
            persistent=False,
        )
        self.register_buffer(
            "preview_group_ids", torch.from_numpy(order_to_group), persistent=False
        )

        self.species_emb = nn.Embedding(self.dex_sizes["species"] + 2, width, padding_idx=0)
        self.item_emb = nn.Embedding(self.dex_sizes["items"] + 2, width, padding_idx=0)
        self.ability_emb = nn.Embedding(self.dex_sizes["abilities"] + 2, width, padding_idx=0)
        self.move_emb = nn.Embedding(self.dex_sizes["moves"] + 2, width, padding_idx=0)
        self.active_emb = nn.Embedding(4, width)
        self.side_emb = nn.Embedding(2, width)
        self.register_buffer(
            "side_ids", torch.tensor([0] * 6 + [1] * 6, dtype=torch.long), persistent=False
        )

        if self.policy_version >= 3:
            meta_dim = _MOVE_META_DIM_V4 if self.policy_version >= 4 else _MOVE_META_DIM_V3
            speed_dim = _SPEED_FEAT_DIM_V4 if self.policy_version >= 4 else _SPEED_FEAT_DIM_V3
            move_meta_np = build_move_metadata_table(
                format_id, self.move_emb.num_embeddings, meta_dim=meta_dim
            )
            self.register_buffer("move_meta", torch.from_numpy(move_meta_np), persistent=False)
            self.move_meta_proj = nn.Linear(meta_dim, width)
            self.speed_proj = nn.Linear(speed_dim, width)
            species_names = pikapro.names("species", format_id)
            item_names = pikapro.names("items", format_id)
            ability_names = pikapro.names("abilities", format_id)
            move_names = pikapro.names("moves", format_id)
            self._scarf_item_id = _lookup_1based_id(item_names, "choicescarf")
            self._chlorophyll_id = _lookup_1based_id(ability_names, "chlorophyll")
            self._swiftswim_id = _lookup_1based_id(ability_names, "swiftswim")
            self._sandrush_id = _lookup_1based_id(ability_names, "sandrush")
            self._slushrush_id = _lookup_1based_id(ability_names, "slushrush")
        else:
            self.move_meta_proj = None
            self.speed_proj = None
            species_names = []
            item_names = []
            ability_names = []
            move_names = []
            self._scarf_item_id = -1
            self._chlorophyll_id = -1
            self._swiftswim_id = -1
            self._sandrush_id = -1
            self._slushrush_id = -1

        if self.policy_version >= 4:
            phys_tables = _build_v4_physics_tables(
                format_id,
                species_names,
                item_names,
                move_names,
                self.item_emb.num_embeddings,
                self.move_emb.num_embeddings,
            )
            for buf_name, buf_tensor in phys_tables.items():
                self.register_buffer(buf_name, buf_tensor, persistent=False)
            self.combat_phys_proj = nn.Linear(_COMBAT_PHYS_DIM, width)
            self.move_matchup_proj = nn.Linear(_MOVE_MATCHUP_DIM, width)
            self._ironball_id = _lookup_1based_id(item_names, "ironball")
            self._surgesurfer_id = _lookup_1based_id(ability_names, "surgesurfer")
            self._guts_id = _lookup_1based_id(ability_names, "guts")
            self._hugepower_id = _lookup_1based_id(ability_names, "hugepower")
            self._purepower_id = _lookup_1based_id(ability_names, "purepower")
            self._levitate_id = _lookup_1based_id(ability_names, "levitate")
            self._eartheater_id = _lookup_1based_id(ability_names, "eartheater")
            self._flashfire_id = _lookup_1based_id(ability_names, "flashfire")
            self._wellbakedbody_id = _lookup_1based_id(ability_names, "wellbakedbody")
            self._lightningrod_id = _lookup_1based_id(ability_names, "lightningrod")
            self._voltabsorb_id = _lookup_1based_id(ability_names, "voltabsorb")
            self._motordrive_id = _lookup_1based_id(ability_names, "motordrive")
            self._stormdrain_id = _lookup_1based_id(ability_names, "stormdrain")
            self._waterabsorb_id = _lookup_1based_id(ability_names, "waterabsorb")
            self._dryskin_id = _lookup_1based_id(ability_names, "dryskin")
            self._sapsipper_id = _lookup_1based_id(ability_names, "sapsipper")
            self._soundproof_id = _lookup_1based_id(ability_names, "soundproof")
            self._bulletproof_id = _lookup_1based_id(ability_names, "bulletproof")
            self._goodasgold_id = _lookup_1based_id(ability_names, "goodasgold")
            self._armortail_id = _lookup_1based_id(ability_names, "armortail")
            self._dazzling_id = _lookup_1based_id(ability_names, "dazzling")
            self._queenlymajesty_id = _lookup_1based_id(ability_names, "queenlymajesty")
            self._adaptability_id = _lookup_1based_id(ability_names, "adaptability")
            self._aerilate_id = _lookup_1based_id(ability_names, "aerilate")
            self._pixilate_id = _lookup_1based_id(ability_names, "pixilate")
            self._refrigerate_id = _lookup_1based_id(ability_names, "refrigerate")
            self._galvanize_id = _lookup_1based_id(ability_names, "galvanize")
            self._prankster_id = _lookup_1based_id(ability_names, "prankster")
            self._neutralizinggas_id = _lookup_1based_id(ability_names, "neutralizinggas")
            self._freezedry_id = _lookup_1based_id(move_names, "freezedry")
            self._choiceband_id = _lookup_1based_id(item_names, "choiceband")
            self._choicespecs_id = _lookup_1based_id(item_names, "choicespecs")
            self._assaultvest_id = _lookup_1based_id(item_names, "assaultvest")
            self._toxicboost_id = _lookup_1based_id(ability_names, "toxicboost")
        else:
            self.combat_phys_proj = None
            self.move_matchup_proj = None
            self._ironball_id = -1
            self._surgesurfer_id = -1
            self._guts_id = -1
            self._hugepower_id = -1
            self._purepower_id = -1
            self._levitate_id = -1
            self._eartheater_id = -1
            self._flashfire_id = -1
            self._wellbakedbody_id = -1
            self._lightningrod_id = -1
            self._voltabsorb_id = -1
            self._motordrive_id = -1
            self._stormdrain_id = -1
            self._waterabsorb_id = -1
            self._dryskin_id = -1
            self._sapsipper_id = -1
            self._soundproof_id = -1
            self._bulletproof_id = -1
            self._goodasgold_id = -1
            self._armortail_id = -1
            self._dazzling_id = -1
            self._queenlymajesty_id = -1
            self._adaptability_id = -1
            self._aerilate_id = -1
            self._pixilate_id = -1
            self._refrigerate_id = -1
            self._galvanize_id = -1
            self._prankster_id = -1
            self._neutralizinggas_id = -1
            self._freezedry_id = -1
            self._choiceband_id = -1
            self._choicespecs_id = -1
            self._assaultvest_id = -1
            self._toxicboost_id = -1

        # Remove per-slot PP/disabled from mon_scalars so the Transformer token is 100%
        # permutation-invariant to move slot order; PP/disabled feed directly into move_head
        # AND into the board token as a pooled move-state sum (`move_state_proj`).
        self.mon_scalars = nn.Linear(RICH_MON_SCALARS - 8, width)
        self.move_state_proj = nn.Linear(2, width)
        self.global_proj = nn.Linear(RICH_GLOBAL_DIM, width)

        block = nn.TransformerEncoderLayer(
            width,
            4,
            self.ffn_mult * width,
            dropout=0.0,
            batch_first=True,
            norm_first=True,
        )
        self.board = nn.TransformerEncoder(block, layers, enable_nested_tensor=False)

        self.value_head = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 1))

        # Slot 0 context & semantic action heads
        self.slot0_ctx_proj = nn.Sequential(
            nn.LayerNorm(5 * width),
            nn.Linear(5 * width, width),
            nn.GELU(),
        )
        self.slot0_move_head = nn.Sequential(
            nn.LayerNorm(2 * width + 2),
            nn.Linear(2 * width + 2, width),
            nn.GELU(),
            nn.Linear(width, _VARIANTS_PER_MOVE),
        )
        self.slot0_switch_head = nn.Sequential(
            nn.LayerNorm(2 * width),
            nn.Linear(2 * width, width),
            nn.GELU(),
            nn.Linear(width, 1),
        )
        self.slot0_pass_head = nn.Sequential(
            nn.LayerNorm(width),
            nn.Linear(width, 1),
        )

        # Semantic encoding of Slot 0's chosen action for autoregressive Slot 1 conditioning
        self.move_variant_emb = nn.Embedding(_VARIANTS_PER_MOVE, width)
        self.switch_chosen_emb = nn.Parameter(torch.zeros(width))
        self.pass_chosen_emb = nn.Parameter(torch.zeros(width))

        # Slot 1 context & semantic action heads
        self.slot1_ctx_proj = nn.Sequential(
            nn.LayerNorm(6 * width),
            nn.Linear(6 * width, width),
            nn.GELU(),
        )
        self.slot1_move_head = nn.Sequential(
            nn.LayerNorm(2 * width + 2),
            nn.Linear(2 * width + 2, width),
            nn.GELU(),
            nn.Linear(width, _VARIANTS_PER_MOVE),
        )
        self.slot1_switch_head = nn.Sequential(
            nn.LayerNorm(2 * width),
            nn.Linear(2 * width, width),
            nn.GELU(),
            nn.Linear(width, 1),
        )
        self.slot1_pass_head = nn.Sequential(
            nn.LayerNorm(width),
            nn.Linear(width, 1),
        )

        if self.policy_version >= 3:
            self.preview_head = nn.Sequential(
                nn.LayerNorm(5 * width),
                nn.Linear(5 * width, width),
                nn.GELU(),
                nn.Linear(width, 1),
            )
        else:
            self.preview_head = nn.Sequential(
                nn.Linear(5 * width, width),
                nn.GELU(),
                nn.Linear(width, 1),
            )

    @property
    def device(self) -> torch.device:
        return self.species_emb.weight.device

    def _move_repr(self, mvs: torch.Tensor) -> torch.Tensor:
        emb = self.move_emb(mvs)
        if self.move_meta_proj is None:
            return emb
        meta = self.move_meta[mvs]
        present = (mvs > 0).unsqueeze(-1).to(emb.dtype)
        return emb + self.move_meta_proj(meta) * present

    def _active_speed_block(
        self,
        eff_spe: torch.Tensor,
        is_active: torch.Tensor,
        is_tr: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        order_key = torch.where(is_tr > 0.5, -eff_spe, eff_spe)
        other_active = is_active.unsqueeze(1)  # (B, 1, 12)
        faster_than = (order_key.unsqueeze(2) > order_key.unsqueeze(1)) & other_active
        tied_with = (order_key.unsqueeze(2) == order_key.unsqueeze(1)) & other_active
        n_other_active = (is_active.to(eff_spe.dtype).sum(dim=1, keepdim=True) - 1.0).clamp(min=1.0)
        rank = (
            faster_than.to(eff_spe.dtype).sum(dim=2)
            + 0.5 * (tied_with.to(eff_spe.dtype).sum(dim=2) - is_active.to(eff_spe.dtype)).clamp(min=0.0)
        ) / n_other_active
        rank = rank * is_active.to(eff_spe.dtype)
        spe_norm = (eff_spe / 300.0).clamp(max=3.0)
        spe_log = torch.log1p(eff_spe.clamp(min=0.0)) / 6.0
        tr_rank = rank * is_tr
        return spe_norm, spe_log, rank, tr_rank

    def _effective_abilities(
        self, mons: torch.Tensor, act: torch.Tensor, ab: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Suppress active ability IDs across the board when Neutralizing Gas is active."""
        if self.policy_version < 4 or self._neutralizinggas_id <= 0:
            return ab, torch.zeros((mons.shape[0], 1), device=mons.device, dtype=torch.bool)
        is_alive_active = (act > 0) & (mons[:, :, 11] < 0.5)
        ngas_active = (is_alive_active & (ab == self._neutralizinggas_id)).any(dim=1, keepdim=True)
        ab_eff = torch.where(ngas_active, 0, ab)
        return ab_eff, ngas_active

    def _compute_speed_features(
        self,
        mons: torch.Tensor,
        glob: torch.Tensor,
        it: torch.Tensor,
        ab: torch.Tensor,
        act: torch.Tensor,
        sp: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute fog-safe effective Speed & Trick Room speed-order features on GPU `(B, 12, 4|8)`."""
        present = mons[:, :, 8]
        # Exact Speed for own mons (`col 53`), fog-safe Level-50 estimate (`base + 36`) for foes (`col 59`).
        own_raw = mons[:, :6, 53] * 255.0
        foe_raw = mons[:, 6:12, 59] * 255.0 + 36.0
        raw_spe = torch.cat((own_raw, foe_raw), dim=1)

        ab_eff, ngas_active = self._effective_abilities(mons, act, ab)

        # Stat stage multiplier from Speed boost (`col 27`, stored as stage / 6.0).
        stage = torch.round(mons[:, :, 27] * 6.0)
        stage_mult = torch.where(stage >= 0.0, (2.0 + stage) * 0.5, 2.0 / (2.0 - stage))

        # Paralysis (`col 18`), side Tailwind (`glob 3` own, `glob 23` foe), Choice Scarf, weather abilities.
        par_mult = torch.where(mons[:, :, 18] > 0.5, 0.5, 1.0)
        own_tw = glob[:, 3:4].expand(-1, 6)
        foe_tw = glob[:, 23:24].expand(-1, 6)
        tw_mult = 1.0 + torch.cat((own_tw, foe_tw), dim=1)

        scarf_mult = (
            torch.where(it == self._scarf_item_id, 1.5, 1.0)
            if self._scarf_item_id > 0
            else torch.ones_like(raw_spe)
        )
        sun = ((glob[:, 40] > 0.5) | (glob[:, 44] > 0.5)).unsqueeze(-1)
        rain = ((glob[:, 41] > 0.5) | (glob[:, 45] > 0.5)).unsqueeze(-1)
        sand = (glob[:, 42] > 0.5).unsqueeze(-1)
        snow = (glob[:, 43] > 0.5).unsqueeze(-1)
        w_boost = torch.zeros_like(it, dtype=torch.bool)
        if self._chlorophyll_id > 0:
            w_boost = w_boost | (sun & (ab_eff == self._chlorophyll_id))
        if self._swiftswim_id > 0:
            w_boost = w_boost | (rain & (ab_eff == self._swiftswim_id))
        if self._sandrush_id > 0:
            w_boost = w_boost | (sand & (ab_eff == self._sandrush_id))
        if self._slushrush_id > 0:
            w_boost = w_boost | (snow & (ab_eff == self._slushrush_id))

        if self.policy_version >= 4:
            magic_room = (glob[:, 57] > 0.5).unsqueeze(-1)
            if self._scarf_item_id > 0:
                scarf_mult = torch.where(magic_room, 1.0, scarf_mult)
            electric = (glob[:, 48] > 0.5).unsqueeze(-1)
            if self._surgesurfer_id > 0:
                w_boost = w_boost | (electric & (ab_eff == self._surgesurfer_id))
            unburden_mult = torch.where((mons[:, :, 88] > 0.5) & (~ngas_active), 2.0, 1.0)
            ironball_mult = (
                torch.where((it == self._ironball_id) & (~magic_room), 0.5, 1.0)
                if self._ironball_id > 0
                else torch.ones_like(raw_spe)
            )
            extra_mult = unburden_mult * ironball_mult
        else:
            extra_mult = torch.ones_like(raw_spe)

        weather_mult = torch.where(w_boost, 2.0, 1.0)
        total_mult = stage_mult * par_mult * tw_mult * scarf_mult * weather_mult * extra_mult
        eff_spe = (raw_spe * total_mult) * present

        is_active = (act > 0) & (mons[:, :, 11] < 0.5)
        is_tr = glob[:, 53:54]  # (B, 1)
        spe_norm, spe_log, rank, tr_rank = self._active_speed_block(eff_spe, is_active, is_tr)
        if self.policy_version < 4:
            return torch.stack((spe_norm, spe_log, rank, tr_rank), dim=-1)

        # Same-turn Post-Mega Speed for own Mega-ready mons and un-Mega'd foes when foe Mega is still available.
        if sp is None:
            sp = mons[:, :, 0].long().clamp(0, self.species_emb.num_embeddings - 1)
        req_sp = self.mega_req_sp_by_item[it]
        target_mega_base = self.mega_spe_by_item[it]
        base_spe = mons[:, :, 59] * 255.0
        foe_can_mega = (mons[:, :, 9] < 0.5) & (glob[:, 22:23] < 0.5)
        mega_ready = (req_sp > 0) & (sp == req_sp) & (mons[:, :, 13] < 0.5) & ((mons[:, :, 63] > 0.5) | foe_can_mega)
        mega_raw = torch.where(mega_ready, (raw_spe + (target_mega_base - base_spe)).clamp(min=1.0), raw_spe)
        mega_eff_spe = (mega_raw * total_mult) * present
        m_norm, m_log, m_rank, m_tr_rank = self._active_speed_block(mega_eff_spe, is_active, is_tr)
        return torch.stack(
            (spe_norm, spe_log, rank, tr_rank, m_norm, m_log, m_rank, m_tr_rank), dim=-1
        )

    def _is_grounded_mask(self, mons: torch.Tensor, glob: torch.Tensor, it: torch.Tensor, ab_eff: torch.Tensor) -> torch.Tensor:
        gravity = (glob[:, 55] > 0.5).unsqueeze(-1)
        magic_room = (glob[:, 57] > 0.5).unsqueeze(-1)
        has_ironball = ((it == self._ironball_id) & (~magic_room)) if self._ironball_id > 0 else torch.zeros_like(it, dtype=torch.bool)
        is_flying = mons[:, :, 30 + _TYPE_TO_IDX["flying"]] > 0.5
        has_levitate = (ab_eff == self._levitate_id) if self._levitate_id > 0 else torch.zeros_like(ab_eff, dtype=torch.bool)
        return gravity | has_ironball | (~(is_flying | has_levitate))

    def _compute_combat_physics(
        self,
        mons: torch.Tensor,
        glob: torch.Tensor,
        it: torch.Tensor,
        ab: torch.Tensor,
        act: torch.Tensor,
    ) -> torch.Tensor:
        """Compute deterministic offense/defense, weather, terrain, and volatile physics `(B, 12, 12)`."""
        present = mons[:, :, 8]
        ab_eff, _ = self._effective_abilities(mons, act, ab)

        def _stage_m(col: int) -> torch.Tensor:
            st = torch.round(mons[:, :, col] * 6.0)
            return torch.where(st >= 0.0, (2.0 + st) * 0.5, 2.0 / (2.0 - st))

        is_guts = (ab_eff == self._guts_id) if self._guts_id > 0 else torch.zeros_like(ab_eff, dtype=torch.bool)
        burn_atk_mult = torch.where((mons[:, :, 16] > 0.5) & (~is_guts), 0.5, 1.0)
        is_huge = torch.zeros_like(ab_eff, dtype=torch.bool)
        if self._hugepower_id > 0:
            is_huge = is_huge | (ab_eff == self._hugepower_id)
        if self._purepower_id > 0:
            is_huge = is_huge | (ab_eff == self._purepower_id)
        huge_mult = torch.where(is_huge, 2.0, 1.0)
        magic_room = (glob[:, 57] > 0.5).unsqueeze(-1)
        has_cb = (
            (it == self._choiceband_id) & (~magic_room)
            if self._choiceband_id > 0
            else torch.zeros_like(it, dtype=torch.bool)
        )
        cb_mult = torch.where(has_cb, 1.5, 1.0)
        has_cs = (
            (it == self._choicespecs_id) & (~magic_room)
            if self._choicespecs_id > 0
            else torch.zeros_like(it, dtype=torch.bool)
        )
        cs_mult = torch.where(has_cs, 1.5, 1.0)
        has_av = (
            (it == self._assaultvest_id) & (~magic_room)
            if self._assaultvest_id > 0
            else torch.zeros_like(it, dtype=torch.bool)
        )
        av_mult = torch.where(has_av, 1.5, 1.0)
        is_toxicboost = (
            ab_eff == self._toxicboost_id
            if self._toxicboost_id > 0
            else torch.zeros_like(ab_eff, dtype=torch.bool)
        )
        is_poisoned = (mons[:, :, 19] > 0.5) | (mons[:, :, 20] > 0.5)
        tb_mult = torch.where(is_toxicboost & is_poisoned, 2.0, 1.0)
        atk_eff = (_stage_m(23) * burn_atk_mult * huge_mult * cb_mult * tb_mult * present) / 4.0
        spa_eff = (_stage_m(25) * cs_mult * present) / 4.0

        sand = (glob[:, 42] > 0.5).unsqueeze(-1)
        snow = (glob[:, 43] > 0.5).unsqueeze(-1)
        is_ice = mons[:, :, 30 + _TYPE_TO_IDX["ice"]] > 0.5
        is_rock = mons[:, :, 30 + _TYPE_TO_IDX["rock"]] > 0.5
        snow_def = torch.where(snow & is_ice, 1.5, 1.0)
        sand_spd = torch.where(sand & is_rock, 1.5, 1.0)

        own_ref = ((glob[:, 5] > 0.5) | (glob[:, 9] > 0.5)).unsqueeze(-1).expand(-1, 6)
        foe_ref = ((glob[:, 25] > 0.5) | (glob[:, 29] > 0.5)).unsqueeze(-1).expand(-1, 6)
        own_ls = ((glob[:, 7] > 0.5) | (glob[:, 9] > 0.5)).unsqueeze(-1).expand(-1, 6)
        foe_ls = ((glob[:, 27] > 0.5) | (glob[:, 29] > 0.5)).unsqueeze(-1).expand(-1, 6)
        ref_mult = torch.where(torch.cat((own_ref, foe_ref), dim=1), 1.5, 1.0)
        ls_mult = torch.where(torch.cat((own_ls, foe_ls), dim=1), 1.5, 1.0)
        def_eff = (_stage_m(24) * snow_def * ref_mult * present) / 4.0
        spd_eff = (_stage_m(26) * sand_spd * ls_mult * av_mult * present) / 4.0

        grounded = self._is_grounded_mask(mons, glob, it, ab_eff) & (present > 0.5)
        grounded_f = grounded.to(mons.dtype)
        is_active_f = ((act > 0) & (mons[:, :, 11] < 0.5)).to(mons.dtype)
        sun = (((glob[:, 40] > 0.5) | (glob[:, 44] > 0.5)).unsqueeze(-1)).to(mons.dtype) * is_active_f
        rain = (((glob[:, 41] > 0.5) | (glob[:, 45] > 0.5)).unsqueeze(-1)).to(mons.dtype) * is_active_f
        gr_elec = grounded_f * (glob[:, 48:49] > 0.5).to(mons.dtype) * is_active_f
        gr_gras = grounded_f * (glob[:, 49:50] > 0.5).to(mons.dtype) * is_active_f
        gr_psyc = grounded_f * (glob[:, 51:52] > 0.5).to(mons.dtype) * is_active_f
        flash_fire = mons[:, :, 89]
        imprison = mons[:, :, 90]
        return torch.stack(
            (
                atk_eff,
                spa_eff,
                def_eff,
                spd_eff,
                grounded_f,
                sun,
                rain,
                gr_elec,
                gr_gras,
                gr_psyc,
                flash_fire,
                imprison,
            ),
            dim=-1,
        )

    def _compute_move_matchup(
        self,
        mons: torch.Tensor,
        glob: torch.Tensor,
        it: torch.Tensor,
        ab: torch.Tensor,
        act: torch.Tensor,
        own_mvs: torch.Tensor,
    ) -> torch.Tensor:
        """Compute deterministic type effectiveness, ability/terrain immunities, and STAB `(B, 6, 4, 8)`."""
        bsz = mons.shape[0]
        dtype = mons.dtype
        ab_eff, _ = self._effective_abilities(mons, act, ab)
        foe_mons = mons[:, 6:12, :]
        foe_act = act[:, 6:12]
        foe_ab = ab_eff[:, 6:12]
        foe_alive = mons[:, 6:12, 11] < 0.5
        foe_grounded = self._is_grounded_mask(mons, glob, it, ab_eff)[:, 6:12]

        m_f0 = (foe_act == 1) & foe_alive
        m_f1 = (foe_act == 2) & foe_alive
        f0_present = m_f0.any(dim=1)
        f1_present = m_f1.any(dim=1)
        f0_types = (foe_mons[:, :, 30:48] * m_f0.unsqueeze(-1).to(dtype)).sum(dim=1)  # (B, 18)
        f1_types = (foe_mons[:, :, 30:48] * m_f1.unsqueeze(-1).to(dtype)).sum(dim=1)  # (B, 18)
        f0_ab = (foe_ab * m_f0.long()).sum(dim=1)
        f1_ab = (foe_ab * m_f1.long()).sum(dim=1)
        f0_gr = (foe_grounded & m_f0).any(dim=1)
        f1_gr = (foe_grounded & m_f1).any(dim=1)

        mv_present = own_mvs > 0
        mv_cat = self.mv_cat_idx[own_mvs]
        is_dmg = mv_present & (mv_cat > 0)
        mv_t = self.mv_type_idx[own_mvs].clamp(min=0)  # (B, 6, 4)
        own_ab = ab_eff[:, :6].unsqueeze(-1)  # (B, 6, 1)

        is_normal = is_dmg & (mv_t == _TYPE_TO_IDX["normal"])
        ate_mult = torch.ones((bsz, 6, 4), device=mons.device, dtype=dtype)
        for ab_id, new_t_name in (
            (self._aerilate_id, "flying"),
            (self._pixilate_id, "fairy"),
            (self._refrigerate_id, "ice"),
            (self._galvanize_id, "electric"),
        ):
            if ab_id > 0:
                cond = is_normal & (own_ab == ab_id)
                mv_t = torch.where(cond, _TYPE_TO_IDX[new_t_name], mv_t)
                ate_mult = torch.where(cond, 1.2, ate_mult)

        chart_rows = self.type_chart[mv_t]  # (B, 6, 4, 18)
        mv_prio = self.mv_prio[own_mvs]
        mv_sound = self.mv_sound[own_mvs]
        mv_bullet = self.mv_bullet[own_mvs]
        mv_foe_tgt = self.mv_foe_target[own_mvs]
        psychic_ter = glob[:, 51] > 0.5
        is_prankster_status = (
            (mv_present & (mv_cat == 0) & (own_ab == self._prankster_id))
            if self._prankster_id > 0
            else torch.zeros_like(mv_present)
        )

        def _ab_in(fab: torch.Tensor, ids: tuple[int, ...]) -> torch.Tensor:
            out = torch.zeros_like(fab, dtype=torch.bool)
            for aid in ids:
                if aid > 0:
                    out = out | (fab == aid)
            return out

        foe_side_prio_blk = (
            (f0_present & _ab_in(f0_ab, (self._armortail_id, self._dazzling_id, self._queenlymajesty_id)))
            | (f1_present & _ab_in(f1_ab, (self._armortail_id, self._dazzling_id, self._queenlymajesty_id)))
        )

        flying_i = _TYPE_TO_IDX["flying"]
        ground_i = _TYPE_TO_IDX["ground"]
        dark_i = _TYPE_TO_IDX["dark"]

        def _vs_foe(ftypes: torch.Tensor, fab: torch.Tensor, fgr: torch.Tensor, fpres: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
            eff_terms = torch.where(ftypes[:, None, None, :] > 0.5, chart_rows, 1.0)
            ground_fgr = is_dmg & (mv_t == ground_i) & fgr[:, None, None]
            fly_col = torch.where(ground_fgr, torch.ones_like(eff_terms[..., flying_i]), eff_terms[..., flying_i])
            eff = torch.cat(
                (eff_terms[..., :flying_i], fly_col.unsqueeze(-1), eff_terms[..., flying_i + 1 :]), dim=-1
            ).prod(dim=-1)
            if self._freezedry_id > 0:
                has_water = ftypes[:, _TYPE_TO_IDX["water"]] > 0.5
                fd_cond = (own_mvs == self._freezedry_id) & has_water[:, None, None]
                eff = torch.where(fd_cond, eff * 4.0, eff)

            imm = torch.zeros_like(eff, dtype=torch.bool)
            # Ground vs Levitate (negated when foe is grounded by Gravity/Iron Ball) & Earth Eater (ability-suppressed only)
            imm = imm | (is_dmg & (mv_t == ground_i) & (~fgr[:, None, None]) & _ab_in(fab, (self._levitate_id,))[:, None, None])
            imm = imm | (is_dmg & (mv_t == ground_i) & _ab_in(fab, (self._eartheater_id,))[:, None, None])
            # Electric absorb/redirect
            imm = imm | (is_dmg & (mv_t == _TYPE_TO_IDX["electric"]) & _ab_in(fab, (self._lightningrod_id, self._voltabsorb_id, self._motordrive_id))[:, None, None])
            # Water absorb/redirect
            imm = imm | (is_dmg & (mv_t == _TYPE_TO_IDX["water"]) & _ab_in(fab, (self._stormdrain_id, self._waterabsorb_id, self._dryskin_id))[:, None, None])
            # Fire immune
            imm = imm | (is_dmg & (mv_t == _TYPE_TO_IDX["fire"]) & _ab_in(fab, (self._flashfire_id, self._wellbakedbody_id))[:, None, None])
            # Grass immune
            imm = imm | (is_dmg & (mv_t == _TYPE_TO_IDX["grass"]) & _ab_in(fab, (self._sapsipper_id,))[:, None, None])
            # Soundproof / Bulletproof / Good as Gold
            if self._soundproof_id > 0:
                imm = imm | (mv_sound & mv_foe_tgt & (fab == self._soundproof_id)[:, None, None])
            if self._bulletproof_id > 0:
                imm = imm | (mv_bullet & (fab == self._bulletproof_id)[:, None, None])
            if self._goodasgold_id > 0:
                imm = imm | (mv_present & (mv_cat == 0) & mv_foe_tgt & (fab == self._goodasgold_id)[:, None, None])
            # Prankster status moves fail against Dark-type foes
            is_dark = ftypes[:, dark_i] > 0.5
            imm = imm | (is_prankster_status & mv_foe_tgt & is_dark[:, None, None])
            # Priority blockers: opposing Armor Tail/Dazzling/Queenly Majesty side-wide, or Psychic Terrain on grounded target
            prio_blk = foe_side_prio_blk | (psychic_ter & fgr)
            imm = imm | (mv_present & ((mv_prio > 0.0) | is_prankster_status) & mv_foe_tgt & prio_blk[:, None, None])

            eff = torch.where(imm, 0.0, eff)
            active_mask = fpres[:, None, None] & mv_present
            is_zero = active_mask & (eff < 1e-4) & (is_dmg | imm)
            log_eff = torch.where(
                active_mask & is_dmg & (~is_zero),
                torch.log2(eff.clamp(min=0.125)) / 2.0,
                torch.where(is_zero, -1.5, 0.0),
            )
            super_f = (active_mask & is_dmg & (eff >= 1.99)).to(dtype)
            eff_valid = torch.where(active_mask & is_dmg, eff, 0.0)
            return log_eff, is_zero.to(dtype), super_f, eff_valid

        l0, z0, s0, e0 = _vs_foe(f0_types, f0_ab, f0_gr, f0_present)
        l1, z1, s1, e1 = _vs_foe(f1_types, f1_ab, f1_gr, f1_present)

        own_types = mons[:, :6, 30:48]  # (B, 6, 18)
        has_stab = (own_types.gather(-1, mv_t) > 0.5) & is_dmg
        adapt_mult = torch.where(own_ab == self._adaptability_id, 2.0, 1.5) if self._adaptability_id > 0 else torch.full_like(ate_mult, 1.5)
        stab_mult = torch.where(has_stab, adapt_mult, 1.0)
        stab_feat = torch.where(has_stab, adapt_mult - 1.0, 0.0)
        best_eff = torch.maximum(e0, e1)
        eff_bp_norm = (self.mv_bp_norm[own_mvs] * ate_mult * stab_mult * best_eff).clamp(max=4.0)
        eff_bp_norm = eff_bp_norm * is_dmg.to(dtype)

        out = torch.stack((l0, z0, s0, l1, z1, s1, stab_feat, eff_bp_norm), dim=-1)
        return out * mv_present.unsqueeze(-1).to(dtype)

    def encode_board(
        self,
        obs: torch.Tensor,
        *,
        token_delta: Callable[[torch.Tensor], torch.Tensor] | None = None,
    ) -> BoardEncoding:
        """Encode rich observations, optionally adding a residual to the Pokémon tokens."""
        bsz = obs.shape[0]
        mons = obs[:, : 12 * RICH_MON_WIDTH].view(bsz, 12, RICH_MON_WIDTH)
        glob = obs[:, 12 * RICH_MON_WIDTH :]

        ids = mons[:, :, :RICH_MON_IDS].long()
        sp = ids[:, :, 0].clamp(0, self.species_emb.num_embeddings - 1)
        it = ids[:, :, 1].clamp(0, self.item_emb.num_embeddings - 1)
        ab = ids[:, :, 2].clamp(0, self.ability_emb.num_embeddings - 1)
        act = ids[:, :, 3].clamp(0, 3)
        mvs = ids[:, :, 4:8].clamp(0, self.move_emb.num_embeddings - 1)

        # Columns 66..70 are move0..3_pp, 70..74 are move0..3_disabled.
        # Pair each move's (pp, disabled) with its own embedding so the mon token is
        # 100% invariant to permuting move slots 0..3.
        move_pp = mons[:, :, 66:70]
        move_dis = mons[:, :, 70:74]
        move_feats = torch.stack((move_pp, move_dis), dim=-1)  # (B, 12, 4, 2)
        move_present = (mvs > 0).unsqueeze(-1).to(obs.dtype)
        move_pool = (
            (self._move_repr(mvs) + self.move_state_proj(move_feats)) * move_present
        )
        move_pool = sum_dim(move_pool, -2)

        own_mvs = mvs[:, :6, :]  # (B, 6, 4)
        own_mfeats = move_feats[:, :6, :, :]  # (B, 6, 4, 2)
        own_mv_present = move_present[:, :6, :, :]

        own_matchup = None
        if self.policy_version >= 4 and self.move_matchup_proj is not None:
            own_matchup = self._compute_move_matchup(mons, glob, it, ab, act, own_mvs)
            own_matchup_pool = sum_dim(
                self.move_matchup_proj(own_matchup) * own_mv_present, -2
            )
            move_pool = torch.cat(
                (move_pool[:, :6] + own_matchup_pool, move_pool[:, 6:12]), dim=1
            )

        scalars_no_mv = torch.cat((mons[:, :, RICH_MON_IDS:66], mons[:, :, 74:]), dim=-1)
        mon_tokens = (
            self.species_emb(sp)
            + self.item_emb(it)
            + self.ability_emb(ab)
            + self.active_emb(act)
            + move_pool
            + self.side_emb(self.side_ids)
            + self.mon_scalars(scalars_no_mv)
        )
        if self.speed_proj is not None:
            speed_feats = self._compute_speed_features(mons, glob, it, ab, act, sp=sp)
            mon_tokens = mon_tokens + self.speed_proj(speed_feats)
        if self.combat_phys_proj is not None:
            combat_feats = self._compute_combat_physics(mons, glob, it, ab, act)
            mon_tokens = mon_tokens + self.combat_phys_proj(combat_feats)
        if token_delta is not None:
            mon_tokens = mon_tokens + token_delta(mon_tokens)
        glob_token = self.global_proj(glob).unsqueeze(1)
        encoded = self.board(torch.cat((glob_token, mon_tokens), dim=1))
        context = encoded[:, 0]
        own_tokens = encoded[:, 1:7]  # (B, 6, W)
        foe_tokens = encoded[:, 7:13]  # (B, 6, W)

        own_act = act[:, :6]
        foe_act = act[:, 6:12]
        m_own0 = (own_act == 1).unsqueeze(-1)
        m_own1 = (own_act == 2).unsqueeze(-1)
        m_foe0 = (foe_act == 1).unsqueeze(-1)
        m_foe1 = (foe_act == 2).unsqueeze(-1)

        active0 = sum_dim(own_tokens * m_own0.to(own_tokens.dtype), 1)
        active1 = sum_dim(own_tokens * m_own1.to(own_tokens.dtype), 1)
        foe0 = sum_dim(foe_tokens * m_foe0.to(foe_tokens.dtype), 1)
        foe1 = sum_dim(foe_tokens * m_foe1.to(foe_tokens.dtype), 1)

        active0_mvs = sum_dim(own_mvs * m_own0.long(), 1)
        active1_mvs = sum_dim(own_mvs * m_own1.long(), 1)
        active0_mfeats = sum_dim(own_mfeats * m_own0.unsqueeze(-1).to(obs.dtype), 1)
        active1_mfeats = sum_dim(own_mfeats * m_own1.unsqueeze(-1).to(obs.dtype), 1)
        if own_matchup is not None:
            active0_matchup = sum_dim(own_matchup * m_own0.unsqueeze(-1).to(obs.dtype), 1)
            active1_matchup = sum_dim(own_matchup * m_own1.unsqueeze(-1).to(obs.dtype), 1)
        else:
            active0_matchup = None
            active1_matchup = None

        return BoardEncoding(
            context=context,
            own_tokens=own_tokens,
            active0=active0,
            active1=active1,
            foe0=foe0,
            foe1=foe1,
            active0_mvs=active0_mvs,
            active1_mvs=active1_mvs,
            active0_mfeats=active0_mfeats,
            active1_mfeats=active1_mfeats,
            active0_matchup=active0_matchup,
            active1_matchup=active1_matchup,
        )

    def value_from_context(self, context: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        value_logit = self.value_head(context).squeeze(-1)
        value = 2.0 * torch.sigmoid(value_logit) - 1.0
        return value, value_logit

    def preview_logits(self, enc: BoardEncoding) -> torch.Tensor:
        bsz = enc.own_tokens.shape[0]
        if self.policy_version >= 3:
            # Evaluate the permutation-invariant head only on the 90 unique `(lead_pair, back_pair)`
            # groups, then expand to all 360 permutations (4x faster, 4x less GPU RAM, bit-exact).
            gathered = enc.own_tokens[:, self.preview_unique_orders, :]  # (B, 90, 4, W)
            n_groups = gathered.shape[1]
            ctx = broadcast_dim(enc.context, 1, n_groups)
            l0 = gathered[:, :, 0, :]
            l1 = gathered[:, :, 1, :]
            b0 = gathered[:, :, 2, :]
            b1 = gathered[:, :, 3, :]
            feats = torch.cat(
                (ctx, l0 + l1, (l0 - l1).abs(), b0 + b1, (b0 - b1).abs()), dim=-1
            )
            group_logits = self.preview_head(feats).squeeze(-1)  # (B, 90)
            return group_logits[:, self.preview_group_ids]
        gathered = enc.own_tokens[:, self.preview_orders, :]
        ctx = enc.context[:, None, :].expand(-1, self.preview_size, -1)
        return self.preview_head(
            torch.cat((ctx, gathered.reshape(bsz, self.preview_size, 4 * self.width)), dim=-1)
        ).squeeze(-1)

    def _score_slot(
        self,
        slot_ctx: torch.Tensor,
        active_mvs: torch.Tensor,
        active_mfeats: torch.Tensor,
        active_matchup: torch.Tensor | None,
        own_tokens: torch.Tensor,
        move_head: nn.Module,
        switch_head: nn.Module,
        pass_head: nn.Module,
    ) -> torch.Tensor:
        bsz = slot_ctx.shape[0]
        mv_ctx = broadcast_dim(slot_ctx, 1, _MOVE_SLOTS)
        mv_repr = self._move_repr(active_mvs)
        if active_matchup is not None and self.move_matchup_proj is not None:
            mv_present = (active_mvs > 0).unsqueeze(-1).to(mv_repr.dtype)
            mv_repr = mv_repr + self.move_matchup_proj(active_matchup) * mv_present
        mv_in = torch.cat((mv_ctx, mv_repr, active_mfeats), dim=-1)
        mv_logits = move_head(mv_in).reshape(bsz, _NUM_MOVE_ACTIONS)

        sw_ctx = broadcast_dim(slot_ctx, 1, _NUM_SWITCH_ACTIONS)
        sw_in = torch.cat((sw_ctx, own_tokens), dim=-1)
        sw_logits = switch_head(sw_in).squeeze(-1)

        pass_logit = pass_head(slot_ctx)
        return torch.cat((mv_logits, sw_logits, pass_logit), dim=-1)

    def slot0_logits(self, enc: BoardEncoding) -> torch.Tensor:
        slot0_ctx = self.slot0_ctx_proj(
            torch.cat((enc.context, enc.active0, enc.active1, enc.foe0, enc.foe1), dim=-1)
        )
        return self._score_slot(
            slot0_ctx,
            enc.active0_mvs,
            enc.active0_mfeats,
            enc.active0_matchup,
            enc.own_tokens,
            self.slot0_move_head,
            self.slot0_switch_head,
            self.slot0_pass_head,
        )

    def _encode_slot0_action(self, enc: BoardEncoding, a0: torch.Tensor) -> torch.Tensor:
        """Build a semantic `(B, W)` vector describing Slot 0's chosen move or switch."""
        bsz = a0.shape[0]
        a0_safe = a0.clamp(0, _PASS_ACTION)
        is_move = a0_safe < _NUM_MOVE_ACTIONS
        is_switch = (a0_safe >= _NUM_MOVE_ACTIONS) & (a0_safe < _PASS_ACTION)

        # Move branch: embed actual chosen move ID + static metadata + target/mega variant
        mv_slot = (a0_safe // _VARIANTS_PER_MOVE).clamp(0, _MOVE_SLOTS - 1)
        mv_var = (a0_safe % _VARIANTS_PER_MOVE).clamp(0, _VARIANTS_PER_MOVE - 1)
        chosen_mv_id = enc.active0_mvs.gather(1, mv_slot.unsqueeze(-1)).squeeze(-1)
        mv_repr = self._move_repr(chosen_mv_id) + self.move_variant_emb(mv_var)

        # Switch branch: embed contextualized token of the chosen bench Pokémon
        sw_slot = (a0_safe - _NUM_MOVE_ACTIONS).clamp(0, _NUM_SWITCH_ACTIONS - 1)
        sw_idx = sw_slot.view(bsz, 1, 1).expand(-1, 1, self.width)
        sw_repr = enc.own_tokens.gather(1, sw_idx).squeeze(1) + self.switch_chosen_emb

        pass_repr = self.pass_chosen_emb.unsqueeze(0).expand(bsz, -1)
        out = torch.where(is_switch.unsqueeze(-1), sw_repr, pass_repr)
        out = torch.where(is_move.unsqueeze(-1), mv_repr, out)
        return out

    def slot1_logits(self, enc: BoardEncoding, a0: torch.Tensor) -> torch.Tensor:
        a0_repr = self._encode_slot0_action(enc, a0)
        slot1_ctx = self.slot1_ctx_proj(
            torch.cat(
                (enc.context, enc.active1, enc.active0, enc.foe0, enc.foe1, a0_repr), dim=-1
            )
        )
        return self._score_slot(
            slot1_ctx,
            enc.active1_mvs,
            enc.active1_mfeats,
            enc.active1_matchup,
            enc.own_tokens,
            self.slot1_move_head,
            self.slot1_switch_head,
            self.slot1_pass_head,
        )

    @torch.no_grad()
    def values_from_obs(self, obs_np: np.ndarray) -> np.ndarray:
        if len(obs_np) == 0:
            return np.empty(0, dtype=np.float32)
        x = torch.from_numpy(np.ascontiguousarray(obs_np, dtype=np.float32)).to(self.device)
        enc = self.encode_board(x)
        val, _ = self.value_from_context(enc.context)
        return val.cpu().numpy()

    @torch.no_grad()
    def top_joint_actions(
        self,
        obs_1d: np.ndarray,
        factored_mask: np.ndarray,
        min_switches: int,
        space: pikapro.ActionSpace,
        *,
        limit: int = 8,
    ) -> tuple[list[tuple[int, int]], np.ndarray, float]:
        """Rank legal joint `(a0, a1)` pairs by exact autoregressive log-probability."""
        s = self.slot_size
        x = (
            torch.from_numpy(np.ascontiguousarray(obs_1d, dtype=np.float32))
            .unsqueeze(0)
            .to(self.device)
        )
        enc = self.encode_board(x)
        val, _ = self.value_from_context(enc.context)
        value_f = float(val[0].item())

        m0 = np.asarray(factored_mask[:s], dtype=bool)
        legal_a0 = np.flatnonzero(m0)
        if len(legal_a0) == 0:
            return [], np.empty(0, dtype=np.float64), value_f

        l0 = self.slot0_logits(enc)[0].cpu().numpy()
        l0_masked = np.where(m0, l0, -1e9)
        lp0 = l0_masked - float(np.max(l0_masked))
        lp0 = lp0 - float(np.log(np.sum(np.exp(lp0[m0]))))

        a0_order = legal_a0[np.argsort(-lp0[legal_a0], kind="stable")][: max(limit, 8)]
        n0 = len(a0_order)
        m1_batch = space.pair_mask(
            np.broadcast_to(factored_mask[None, :], (n0, len(factored_mask))),
            np.full(n0, min_switches, dtype=np.uint8),
            a0_order,
        )
        enc_rep = enc.expand_batch(n0)
        a0_t = torch.from_numpy(a0_order.astype(np.int64)).to(self.device)
        l1_batch = self.slot1_logits(enc_rep, a0_t).cpu().numpy()

        scored: list[tuple[float, int, int]] = []
        for idx, a0_val in enumerate(a0_order):
            m1 = m1_batch[idx]
            legal_a1 = np.flatnonzero(m1)
            if len(legal_a1) == 0:
                continue
            l1 = np.where(m1, l1_batch[idx], -1e9)
            l1_shift = l1 - float(np.max(l1[m1]))
            log_z = float(np.log(np.sum(np.exp(l1_shift[m1]))))
            for a1_val in legal_a1:
                joint_lp = float(lp0[a0_val]) + float(l1_shift[a1_val] - log_z)
                scored.append((joint_lp, int(a0_val), int(a1_val)))

        scored.sort(key=lambda item: -item[0])
        top = scored[:limit]
        if not top:
            return [], np.empty(0, dtype=np.float64), value_f
        top_lps = np.asarray([t[0] for t in top], dtype=np.float64)
        top_lps -= float(np.max(top_lps))
        probs = np.exp(top_lps)
        probs /= float(np.sum(probs))
        return [(t[1], t[2]) for t in top], probs, value_f

    @torch.no_grad()
    def top_preview_indices(
        self, obs_1d: np.ndarray, preview_mask: np.ndarray, *, limit: int = 10
    ) -> tuple[list[int], np.ndarray]:
        """Rank legal team-preview indices by policy probability (descending)."""
        x = (
            torch.from_numpy(np.ascontiguousarray(obs_1d, dtype=np.float32))
            .unsqueeze(0)
            .to(self.device)
        )
        enc = self.encode_board(x)
        logits = self.preview_logits(enc)[0].cpu().numpy()
        mask = np.asarray(preview_mask, dtype=bool)
        legal = np.flatnonzero(mask)
        if len(legal) == 0:
            return [], np.empty(0, dtype=np.float64)
        masked = np.where(mask, logits, -1e9)
        shifted = masked - float(np.max(masked[legal]))
        exp_legal = np.exp(shifted[legal])
        probs_legal = exp_legal / float(np.sum(exp_legal))
        order = np.argsort(-probs_legal, kind="stable")[:limit]
        return [int(legal[i]) for i in order], probs_legal[order].astype(np.float64)

    @torch.no_grad()
    def choose_preview_index(self, obs_1d: np.ndarray, preview_mask: np.ndarray) -> int:
        top, _ = self.top_preview_indices(obs_1d, preview_mask, limit=1)
        if not top:
            return 0
        return top[0]

    def checkpoint(self) -> dict[str, object]:
        return {
            "rust_policy_version": self.policy_version,
            "format_id": self.format_id,
            "width": self.width,
            "layers": self.layers,
            "ffn_mult": self.ffn_mult,
            "dex_sizes": self.dex_sizes,
            "rich_mon_width": RICH_MON_WIDTH,
            "model": {k: v.detach().cpu() for k, v in self.state_dict().items()},
        }


def save_rust_policy(path: str | Path, model: RustFactoredPolicy) -> Path:
    path = Path(path)
    tmp = path.with_suffix(".tmp")
    torch.save(model.checkpoint(), tmp)
    tmp.replace(path)
    return path


def load_rust_policy(
    path: str | Path,
    device: str = "cpu",
    *,
    auto_expand_dex: bool = True,
) -> RustFactoredPolicy:
    ckpt = torch.load(path, map_location=device, weights_only=True)
    ver = ckpt.get("rust_policy_version")
    if ver not in SUPPORTED_RUST_POLICY_VERSIONS:
        raise ValueError(
            f"unsupported rust policy checkpoint version {ver}: {path}"
        )
    ffn_mult = ckpt.get("ffn_mult")
    model = RustFactoredPolicy(
        width=int(ckpt["width"]),
        layers=int(ckpt["layers"]),
        format_id=str(ckpt.get("format_id", "championsvgc")),
        dex_sizes=dict(ckpt["dex_sizes"]),
        policy_version=int(ver),
        ffn_mult=int(ffn_mult) if ffn_mult is not None else (3 if int(ver) >= 3 else 2),
    ).to(device)
    state = dict(ckpt["model"])
    # Backwards-compatible zero-padding when loading an older rich-obs checkpoint (e.g.
    # 80-float mon rows -> 88-float mon rows with appended VGC counter features). Since
    # new columns are appended at the tail of `scalars_no_mv`, zero-initialized input
    # columns produce bit-identical logits and values until fine-tuned.
    saved_w = state.get("mon_scalars.weight")
    target_w = model.mon_scalars.weight
    if saved_w is not None and saved_w.shape[0] == target_w.shape[0] and saved_w.shape[1] < target_w.shape[1]:
        padded = torch.zeros_like(target_w, device=saved_w.device, dtype=saved_w.dtype)
        padded[:, : saved_w.shape[1]] = saved_w
        state["mon_scalars.weight"] = padded
    model.load_state_dict(state)
    model.eval()
    if auto_expand_dex:
        try:
            target_dex = champions_dex_sizes(model.format_id)
        except Exception:
            target_dex = None
        if target_dex is not None and (
            all(target_dex[k] >= model.dex_sizes[k] for k in ("species", "moves", "abilities", "items"))
            and any(target_dex[k] > model.dex_sizes[k] for k in ("species", "moves", "abilities", "items"))
        ):
            model = expand_dex_embeddings(model, target_dex_sizes=target_dex)
    return model.eval()


def upgrade_v2_to_v3(src: RustFactoredPolicy) -> RustFactoredPolicy:
    """Function-preserving warm-start upgrade from a `policy_version=2` model to `v3`.

    Copies the entire Transformer trunk, embeddings, value head, and Slot 0/1 heads
    bit-for-bit, and zero-initializes the new additive `move_meta_proj` and `speed_proj`
    projections so Day-0 in-battle logits and win probabilities are bit-exact identical
    to `src` while gradients flow into both new branches starting on Step 1.
    """
    if src.policy_version != 2:
        raise ValueError(f"upgrade_v2_to_v3 expects policy_version=2, got {src.policy_version}")
    dst = RustFactoredPolicy(
        width=src.width,
        layers=src.layers,
        format_id=src.format_id,
        dex_sizes=src.dex_sizes,
        policy_version=3,
        ffn_mult=src.ffn_mult,
    ).to(src.device)
    src_state = src.state_dict()
    dst_state = dst.state_dict()
    for key, tensor in src_state.items():
        if key.startswith("preview_head."):
            continue
        if key in dst_state and dst_state[key].shape == tensor.shape:
            dst_state[key] = tensor.detach().clone().to(dst.device)
    dst.load_state_dict(dst_state)
    with torch.no_grad():
        assert dst.move_meta_proj is not None and dst.speed_proj is not None
        dst.move_meta_proj.weight.zero_()
        dst.move_meta_proj.bias.zero_()
        dst.speed_proj.weight.zero_()
        dst.speed_proj.bias.zero_()
    return dst.eval()


def upgrade_v3_to_v4(src: RustFactoredPolicy) -> RustFactoredPolicy:
    """Function-preserving lossless warm-start upgrade from a `policy_version=3` model to `v4`.

    Copies the entire Transformer trunk, embeddings, `preview_head`, `value_head`,
    Slot 0/1 heads, `mon_scalars[:, :72]`, `move_meta_proj[:, :32]`, and `speed_proj[:, :4]`
    from `src`, and zero-initializes only newly appended `v4` sensor inputs and
    deterministic physics projections (`combat_phys_proj`, `move_matchup_proj`).
    """
    if src.policy_version != 3:
        raise ValueError(f"upgrade_v3_to_v4 expects policy_version=3, got {src.policy_version}")
    dst = RustFactoredPolicy(
        width=src.width,
        layers=src.layers,
        format_id=src.format_id,
        dex_sizes=src.dex_sizes,
        policy_version=4,
        ffn_mult=src.ffn_mult,
    ).to(src.device)
    src_state = src.state_dict()
    dst_state = dst.state_dict()
    for key, tensor in src_state.items():
        if key not in dst_state:
            continue
        dst_t = dst_state[key]
        if dst_t.shape == tensor.shape:
            dst_state[key] = tensor.detach().clone().to(dst.device)
        elif key in ("mon_scalars.weight", "move_meta_proj.weight", "speed_proj.weight"):
            if tensor.shape[0] == dst_t.shape[0] and tensor.shape[1] < dst_t.shape[1]:
                padded = torch.zeros_like(dst_t, device=dst.device, dtype=tensor.dtype)
                padded[:, : tensor.shape[1]] = tensor.detach().to(dst.device)
                dst_state[key] = padded
    dst.load_state_dict(dst_state)
    with torch.no_grad():
        assert dst.combat_phys_proj is not None and dst.move_matchup_proj is not None
        dst.combat_phys_proj.weight.zero_()
        dst.combat_phys_proj.bias.zero_()
        dst.move_matchup_proj.weight.zero_()
        dst.move_matchup_proj.bias.zero_()
    return dst.eval()


def expand_dex_embeddings(
    src: RustFactoredPolicy,
    target_dex_sizes: dict[str, int] | None = None,
) -> RustFactoredPolicy:
    """Losslessly expand dex embedding tables on a policy when pikapro appends new dex entries.

    Copies rows ``0..src_count`` (``0`` = padding/absent, ``1..src_count`` = existing IDs)
    bit-exact into the larger model and zero-initializes newly added ID slots so any board
    using only previously known IDs produces identical logits and value.
    """
    dst_dex = (
        dict(target_dex_sizes)
        if target_dex_sizes is not None
        else champions_dex_sizes(src.format_id)
    )
    for key in ("species", "moves", "abilities", "items"):
        if dst_dex[key] < src.dex_sizes[key]:
            raise ValueError(
                f"cannot shrink {key} dex size from {src.dex_sizes[key]} to {dst_dex[key]}"
            )
    dst = RustFactoredPolicy(
        width=src.width,
        layers=src.layers,
        format_id=src.format_id,
        dex_sizes=dst_dex,
        policy_version=src.policy_version,
        ffn_mult=src.ffn_mult,
    ).to(src.device)
    src_state = src.state_dict()
    dst_state = dst.state_dict()
    emb_limits = {
        "species_emb.weight": src.dex_sizes["species"] + 1,
        "item_emb.weight": src.dex_sizes["items"] + 1,
        "ability_emb.weight": src.dex_sizes["abilities"] + 1,
        "move_emb.weight": src.dex_sizes["moves"] + 1,
    }
    for key, tensor in src_state.items():
        if key not in dst_state:
            continue
        dst_t = dst_state[key]
        if dst_t.shape == tensor.shape:
            dst_state[key] = tensor.detach().clone().to(dst.device)
        elif key in emb_limits and tensor.shape[1] == dst_t.shape[1]:
            keep = emb_limits[key]
            expanded = torch.zeros_like(dst_t, device=dst.device, dtype=tensor.dtype)
            expanded[:keep] = tensor.detach()[:keep].to(dst.device)
            dst_state[key] = expanded
    dst.load_state_dict(dst_state)
    return dst.eval()


def fit_v3_preview_head_from_teacher(
    student: RustFactoredPolicy,
    teacher: RustFactoredPolicy,
    teams: list[str],
    *,
    boards: int = 8192,
    steps: int = 120,
    batch_size: int = 256,
    lr: float = 3e-3,
    seed: int = 37401,
    threads: int = 8,
) -> dict[str, float]:
    """Fit ONLY `student.preview_head` to match `teacher`'s Team Preview policy.

    Freezes every parameter outside `preview_head` so in-battle logits and values stay
    bit-exact identical to `teacher`, and minimizes `KL(p_teacher || p_student)` over
    real Rust Team Preview boards (automatically learning the optimal 90-group
    symmetrized projection of a 360-way v2 teacher).
    """
    dev = student.device
    s = student.slot_size
    pool = rl.TeamPool(teams, student.format_id)
    n_envs = min(256, max(16, boards // 4))
    env = rl.VecEnv(
        student.format_id,
        n=n_envs,
        teams=pool,
        threads=threads,
        seed=seed,
        opponent="external",
        ots=0.0,
        preview="learned",
        masks="factored",
        observation="rich",
        autoreset="next_step",
        side_randomization=True,
    )
    obs_chunks: list[np.ndarray] = []
    mask_chunks: list[np.ndarray] = []
    collected = 0
    while collected < boards:
        step = env.reset()
        for slot in (0, 1):
            pv_m = step.masks[:, slot, 2 * s :]
            has_pv = pv_m.any(axis=-1)
            if has_pv.any():
                idx = np.flatnonzero(has_pv)
                obs_chunks.append(step.obs[idx, slot].copy())
                mask_chunks.append(pv_m[idx].copy())
                collected += len(idx)
                if collected >= boards:
                    break

    obs_np = np.concatenate(obs_chunks, axis=0)[:boards]
    mask_np = np.concatenate(mask_chunks, axis=0)[:boards]

    # Precompute frozen `enc` (context + own_tokens) and teacher target probabilities once!
    teacher.eval()
    student.eval()
    ctx_list: list[torch.Tensor] = []
    own_list: list[torch.Tensor] = []
    tgt_list: list[torch.Tensor] = []
    with torch.no_grad():
        for start in range(0, len(obs_np), 256):
            xb = torch.from_numpy(obs_np[start : start + 256]).to(dev)
            mb = torch.from_numpy(mask_np[start : start + 256]).to(dev)
            enc_s = student.encode_board(xb)
            enc_t = teacher.encode_board(xb.to(teacher.device))
            t_logits = teacher.preview_logits(enc_t).to(dev).masked_fill(~mb, -1e9)
            t_probs = F.softmax(t_logits, dim=-1)
            ctx_list.append(enc_s.context.detach())
            own_list.append(enc_s.own_tokens.detach())
            tgt_list.append(t_probs.detach())
    ctx_all = torch.cat(ctx_list, dim=0)
    own_all = torch.cat(own_list, dim=0)
    tgt_all = torch.cat(tgt_list, dim=0)
    mask_all = torch.from_numpy(mask_np).to(dev)

    saved_req = {name: p.requires_grad for name, p in student.named_parameters()}
    for name, p in student.named_parameters():
        p.requires_grad_(name.startswith("preview_head."))

    opt = torch.optim.Adam(student.preview_head.parameters(), lr=float(lr))
    student.preview_head.train()
    rng_t = torch.Generator(device="cpu").manual_seed(seed)
    n_total = len(obs_np)
    pv_micro = 64 if dev.type == "mps" else batch_size
    last_kl = 0.0
    try:
        for _ in range(steps):
            perm = torch.randint(0, n_total, (min(batch_size, n_total),), generator=rng_t)
            opt.zero_grad(set_to_none=True)
            step_kl = 0.0
            total_rows = len(perm)
            for sub_s in range(0, total_rows, pv_micro):
                sub = perm[sub_s : sub_s + pv_micro].to(dev)
                w = len(sub) / total_rows
                sub_enc = BoardEncoding(
                    context=ctx_all[sub],
                    own_tokens=own_all[sub],
                    active0=ctx_all[sub],
                    active1=ctx_all[sub],
                    foe0=ctx_all[sub],
                    foe1=ctx_all[sub],
                    active0_mvs=torch.empty(0, device=dev, dtype=torch.long),
                    active1_mvs=torch.empty(0, device=dev, dtype=torch.long),
                    active0_mfeats=torch.empty(0, device=dev),
                    active1_mfeats=torch.empty(0, device=dev),
                )
                s_logits = student.preview_logits(sub_enc).masked_fill(~mask_all[sub], -1e9)
                s_lp = F.log_softmax(s_logits, dim=-1)
                t_p = tgt_all[sub]
                t_lp = torch.log(t_p.clamp(min=1e-12))
                kl = (t_p * (t_lp - s_lp)).masked_fill(~mask_all[sub], 0.0).sum(dim=-1).mean()
                (kl * w).backward()
                step_kl += float(kl.detach().item()) * w
            torch.nn.utils.clip_grad_norm_(student.preview_head.parameters(), 1.0)
            opt.step()
            last_kl = step_kl
    finally:
        for name, p in student.named_parameters():
            p.requires_grad_(saved_req[name])
        student.eval()

    # Measure final canonical 90-group top-1 agreement against teacher.
    with torch.no_grad():
        eval_n = min(1024, n_total)
        sub_enc = BoardEncoding(
            context=ctx_all[:eval_n],
            own_tokens=own_all[:eval_n],
            active0=ctx_all[:eval_n],
            active1=ctx_all[:eval_n],
            foe0=ctx_all[:eval_n],
            foe1=ctx_all[:eval_n],
            active0_mvs=torch.empty(0, device=dev, dtype=torch.long),
            active1_mvs=torch.empty(0, device=dev, dtype=torch.long),
            active0_mfeats=torch.empty(0, device=dev),
            active1_mfeats=torch.empty(0, device=dev),
        )
        s_logits = student.preview_logits(sub_enc).masked_fill(~mask_all[:eval_n], -1e9)
        s_top = student.preview_group_ids[s_logits.argmax(dim=-1)]
        t_top = student.preview_group_ids[tgt_all[:eval_n].argmax(dim=-1)]
        agree = float((s_top == t_top).float().mean().item())
    return {"preview_kl": round(last_kl, 5), "preview_top1_group_agree": round(agree, 4), "boards": float(n_total)}


def sum_dim(x: torch.Tensor, dim: int) -> torch.Tensor:
    """`x.sum(dim)` for short, non-last dimensions, avoiding Metal's slow strided reduction.

    MPS reduces a middle dimension about 25x slower than it adds the same slices
    (5.4 ms vs 0.2 ms for 256x12x4x256), which used to be two thirds of `encode_board`.
    Other devices keep the plain reduction, so CPU results stay bit-identical.
    """
    if x.device.type != "mps":
        return x.sum(dim)
    if x.size(dim) > 16:
        return x.movedim(dim, -1).contiguous().sum(-1)
    return functools.reduce(torch.add, x.unbind(dim))


class _Broadcast(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, dim: int, size: int) -> torch.Tensor:
        ctx.dim = dim
        shape = list(x.shape)
        shape.insert(dim, size)
        return x.unsqueeze(dim).expand(shape)

    @staticmethod
    def backward(ctx, grad: torch.Tensor):
        return sum_dim(grad, ctx.dim), None, None


def broadcast_dim(x: torch.Tensor, dim: int, size: int) -> torch.Tensor:
    """Insert dimension `dim` (counted from the front) and repeat `x` along it `size` times.

    A plain `expand` has the slow Metal reduction of `sum_dim` as its gradient.
    """
    if x.device.type != "mps" or not x.requires_grad:
        shape = list(x.shape)
        shape.insert(dim, size)
        return x.unsqueeze(dim).expand(shape)
    return _Broadcast.apply(x, dim, size)


def masked_log_prob_and_entropy(
    logits: torch.Tensor, mask: torch.Tensor, actions: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute exact log-probability and entropy over masked categorical actions."""
    masked = logits.masked_fill(~mask, -1e9)
    log_probs = F.log_softmax(masked, dim=-1)
    probs = log_probs.exp() * mask.to(log_probs.dtype)
    entropy = -(probs * torch.where(mask, log_probs, torch.zeros_like(log_probs))).sum(dim=-1)
    chosen = log_probs.gather(-1, actions.clamp(min=0).unsqueeze(-1)).squeeze(-1)
    return chosen, entropy
