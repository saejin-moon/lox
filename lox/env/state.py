"""Lazy zero-copy `GameState` wrapper over NLE observations and C symbol tables."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from lox.env._passability import (
    RE_SHOP_MSG,
    auto_update_mem_from_init,
    compute_passability_masks,
    get_mem_aux,
)
from lox.env._state_entities import (
    decode_inventory_cached,
    extract_visible_monsters,
    extract_visible_objects,
)
from lox.env._state_entities import (
    monster_info_by_name as _monster_info_by_name_impl,
)
from lox.env._state_prompts import (
    classify_prompts,
    decode_c_string,
    decode_tty_lines,
    extract_menu_title_and_items,
)
from lox.env._state_spatial import (
    BRANCH_BY_DNUM,
    ENCUMBRANCE_NAMES,
    HUNGER_NAMES,
    compute_trap_mask,
    compute_unexplored_frontier_mask,
    find_glyph_positions,
)
from lox.env.contracts import Coord, GridShapeError, PathDelta, PromptFlags
from lox.env.grid_utils import (
    astar_next_step as astar_next_step,
)
from lox.env.grid_utils import (
    bfs_distance_grid as bfs_distance_grid,
)
from lox.env.grid_utils import (
    multi_source_bfs_distance_grid as multi_source_bfs_distance_grid,
)
from lox.env.grid_utils import (
    weighted_dijkstra_grid as weighted_dijkstra_grid,
)
from lox.env.memory import FloorMemory as FloorMemory
from lox.env.memory import WorldMemory as WorldMemory
from lox.env.types import (
    _ASCII_TRANS_TABLE as _ASCII_TRANS_TABLE,
)
from lox.env.types import (
    _CHAR_LUT as _CHAR_LUT,
)
from lox.env.types import (
    _CMAP_NAME_BY_GLYPH as _CMAP_NAME_BY_GLYPH,
)
from lox.env.types import (
    _CORPSE_MON_BY_GLYPH as _CORPSE_MON_BY_GLYPH,
)
from lox.env.types import (
    _FLOOR_GLYPH_FLAGS_LUT as _FLOOR_GLYPH_FLAGS_LUT,
)
from lox.env.types import (
    _HAS_RUST_FLOOR_MEM as _HAS_RUST_FLOOR_MEM,
)
from lox.env.types import (
    _IS_ALTAR_GLYPH_LUT,
    _IS_FOUNTAIN_GLYPH_LUT,
    _IS_STAIRS_DOWN_GLYPH_LUT,
    _IS_STAIRS_UP_GLYPH_LUT,
    _IS_STATUE_LUT,
    _STATUE_MON_BY_GLYPH,
)
from lox.env.types import (
    _IS_BODY_LUT as _IS_BODY_LUT,
)
from lox.env.types import (
    _IS_BOULDER_GLYPH_LUT as _IS_BOULDER_GLYPH_LUT,
)
from lox.env.types import (
    _IS_CLOSED_DOOR_GLYPH_LUT as _IS_CLOSED_DOOR_GLYPH_LUT,
)
from lox.env.types import (
    _IS_CMAP_LUT as _IS_CMAP_LUT,
)
from lox.env.types import (
    _IS_DOORWAY_GLYPH_LUT as _IS_DOORWAY_GLYPH_LUT,
)
from lox.env.types import (
    _IS_DRAWBRIDGE_GLYPH_LUT as _IS_DRAWBRIDGE_GLYPH_LUT,
)
from lox.env.types import (
    _IS_EXIT_CMAP_LUT as _IS_EXIT_CMAP_LUT,
)
from lox.env.types import (
    _IS_HAZARD_CMAP_LUT as _IS_HAZARD_CMAP_LUT,
)
from lox.env.types import (
    _IS_ICE_GLYPH_LUT as _IS_ICE_GLYPH_LUT,
)
from lox.env.types import (
    _IS_IRON_BARS_OR_TREE_LUT as _IS_IRON_BARS_OR_TREE_LUT,
)
from lox.env.types import (
    _IS_LAVA_GLYPH_LUT as _IS_LAVA_GLYPH_LUT,
)
from lox.env.types import (
    _IS_LOWERED_DRAWBRIDGE_GLYPH_LUT as _IS_LOWERED_DRAWBRIDGE_GLYPH_LUT,
)
from lox.env.types import (
    _IS_MONSTER_LUT as _IS_MONSTER_LUT,
)
from lox.env.types import (
    _IS_OBJECT_LUT as _IS_OBJECT_LUT,
)
from lox.env.types import (
    _IS_OPEN_DOOR_GLYPH_LUT as _IS_OPEN_DOOR_GLYPH_LUT,
)
from lox.env.types import (
    _IS_PASSABLE_CMAP_LUT as _IS_PASSABLE_CMAP_LUT,
)
from lox.env.types import (
    _IS_PET_LUT as _IS_PET_LUT,
)
from lox.env.types import (
    _IS_PORTAL_GLYPH_LUT as _IS_PORTAL_GLYPH_LUT,
)
from lox.env.types import (
    _IS_SWALLOW_LUT as _IS_SWALLOW_LUT,
)
from lox.env.types import (
    _IS_TRAP_LUT as _IS_TRAP_LUT,
)
from lox.env.types import (
    _IS_WALL_GLYPH_LUT as _IS_WALL_GLYPH_LUT,
)
from lox.env.types import (
    _IS_WARNING_LUT as _IS_WARNING_LUT,
)
from lox.env.types import (
    _IS_WATER_GLYPH_LUT as _IS_WATER_GLYPH_LUT,
)
from lox.env.types import (
    _MAX_GLYPH as _MAX_GLYPH,
)
from lox.env.types import (
    _MG_INVIS as _MG_INVIS,
)
from lox.env.types import (
    _MG_PET as _MG_PET,
)
from lox.env.types import (
    _MG_RIDDEN as _MG_RIDDEN,
)
from lox.env.types import (
    _MG_STATUE as _MG_STATUE,
)
from lox.env.types import (
    _MON_INFO_BY_GLYPH as _MON_INFO_BY_GLYPH,
)
from lox.env.types import (
    _MON_INFO_BY_NAME as _MON_INFO_BY_NAME,
)
from lox.env.types import (
    _OBJ_INFO_BY_GLYPH as _OBJ_INFO_BY_GLYPH,
)
from lox.env.types import (
    _OBJ_INFO_BY_NAME as _OBJ_INFO_BY_NAME,
)
from lox.env.types import (
    _OCLASS_NAMES as _OCLASS_NAMES,
)
from lox.env.types import (
    _OCLASS_TO_CHAR as _OCLASS_TO_CHAR,
)
from lox.env.types import (
    _TRAP_NAME_BY_GLYPH as _TRAP_NAME_BY_GLYPH,
)
from lox.env.types import (
    InventoryItem as InventoryItem,
)
from lox.env.types import (
    MonsterInfo as MonsterInfo,
)
from lox.env.types import (
    ObjectInfo as ObjectInfo,
)
from lox.env.types import (
    VisibleMonster as VisibleMonster,
)
from lox.env.types import (
    VisibleObject as VisibleObject,
)
from lox.env.types import (
    _CallableList as _CallableList,
)
from lox.env.types import (
    _make_mon_info as _make_mon_info,
)
from lox.env.types import (
    _make_obj_info as _make_obj_info,
)
from lox.env.types import (
    lookup_object_info_by_name as lookup_object_info_by_name,
)
from lox.env.types import (
    lox_core as lox_core,
)
from lox.env.types import (
    nh as _types_nh,
)

nh: Any = _types_nh

_CHAR_TERRAIN_FALLBACK: dict[int, str] = {
    ord("."): "floor",
    ord("#"): "corridor",
    ord("<"): "staircase up",
    ord(">"): "staircase down",
    ord("_"): "altar",
    ord("{"): "fountain",
    ord("}"): "water",
    ord("\\"): "opulent throne",
    ord("^"): "trap",
    ord("-"): "wall",
    ord("|"): "wall",
}
_EMPTY_I16 = np.zeros(0, dtype=np.int16)
_EMPTY_U8 = np.zeros(0, dtype=np.uint8)
_EMPTY_INV_STRS = np.zeros((0, 80), dtype=np.uint8)

_BL_STONE = int(getattr(nh, "BL_MASK_STONE", 1))
_BL_SLIME = int(getattr(nh, "BL_MASK_SLIME", 2))
_BL_STRNGL = int(getattr(nh, "BL_MASK_STRNGL", 4))
_BL_FOODPOIS = int(getattr(nh, "BL_MASK_FOODPOIS", 8))
_BL_TERMILL = int(getattr(nh, "BL_MASK_TERMILL", 16))
_BL_BLIND = int(getattr(nh, "BL_MASK_BLIND", 32))
_BL_DEAF = int(getattr(nh, "BL_MASK_DEAF", 64))
_BL_STUN = int(getattr(nh, "BL_MASK_STUN", 128))
_BL_CONF = int(getattr(nh, "BL_MASK_CONF", 256))
_BL_HALLU = int(getattr(nh, "BL_MASK_HALLU", 512))
_BL_LEV = int(getattr(nh, "BL_MASK_LEV", 1024))
_BL_FLY = int(getattr(nh, "BL_MASK_FLY", 2048))
_BL_RIDE = int(getattr(nh, "BL_MASK_RIDE", 4096))


class GameState:
    """Lazy zero-copy wrapper over an NLE observation dict or tuple."""

    __slots__ = (
        "mem",
        "blstats",
        "glyphs",
        "chars",
        "colors",
        "specials",
        "raw_message",
        "inv_glyphs",
        "inv_strs",
        "inv_letters",
        "inv_oclasses",
        "program_state",
        "internal",
        "screen_descriptions",
        "tty_chars",
        "tty_colors",
        "tty_cursor",
        "misc",
        "step_count",
        "x",
        "y",
        "pos",
        "score",
        "depth",
        "gold",
        "energy",
        "max_energy",
        "ac",
        "xp_level",
        "turn",
        "hunger_state",
        "carrying_capacity",
        "dungeon_num",
        "level_num",
        "condition_mask",
        "_message_cache",
        "_trap_mask_cache",
        "_trap_grid_cache",
        "_altar_positions_cache",
        "_tty_lines_cache",
        "_prompt_flags_cache",
        "_stairs_down_cache",
        "_stairs_up_cache",
        "_fountain_positions_cache",
        "_portal_positions_cache",
        "_boulder_positions_cache",
    )

    def __init__(
        self,
        raw_obs: dict[str, np.ndarray] | tuple[np.ndarray, ...],
        step_count: int = 0,
        mem: WorldMemory | None = None,
        obs_keys: tuple[str, ...] | list[str] | None = None,
        obs_idx_map: dict[str, int] | None = None,
    ) -> None:
        if isinstance(raw_obs, dict):

            def _get(k: str, default: Any = None) -> Any:
                return raw_obs.get(k, default)
        else:
            idx_map = obs_idx_map
            if idx_map is None and obs_keys is not None:
                idx_map = {k: i for i, k in enumerate(obs_keys)}
            if idx_map is None:
                raise GridShapeError(
                    "GameState tuple observation requires `obs_keys` or `obs_idx_map`"
                )
            tup = raw_obs

            def _get(k: str, default: Any = None) -> Any:
                idx = idx_map.get(k)
                if idx is None or idx < 0 or idx >= len(tup):
                    return default
                return tup[idx]

        self.blstats = np.asarray(_get("blstats"))
        self.glyphs = np.asarray(_get("glyphs"))
        self.chars = np.asarray(_get("chars"))
        self.colors = np.asarray(_get("colors"))
        self.specials = np.asarray(_get("specials"))
        self.raw_message = np.asarray(_get("message", _EMPTY_U8))
        self.inv_glyphs = np.asarray(_get("inv_glyphs", _EMPTY_I16))
        self.inv_strs = np.asarray(_get("inv_strs", _EMPTY_INV_STRS))
        self.inv_letters = np.asarray(_get("inv_letters", _EMPTY_U8))
        self.inv_oclasses = np.asarray(_get("inv_oclasses", _EMPTY_U8))

        self.program_state = _get("program_state", None)
        self.internal = _get("internal", None)
        self.screen_descriptions = _get("screen_descriptions", None)
        self.tty_chars = _get("tty_chars", None)
        self.tty_colors = _get("tty_colors", None)
        self.tty_cursor = _get("tty_cursor", None)
        self.misc = _get("misc", None)

        if (
            self.chars.ndim != 2
            or self.glyphs.ndim != 2
            or self.chars.shape != self.glyphs.shape
        ):
            raise GridShapeError(
                f"GameState requires matching 2D chars/glyphs grids, got chars={self.chars.shape}, glyphs={self.glyphs.shape}"
            )

        self.step_count = int(step_count)
        bl = self.blstats
        n_bl = len(bl)
        self.x = int(bl[0]) if n_bl > 0 else 0
        self.y = int(bl[1]) if n_bl > 1 else 0
        self.pos = (self.y, self.x)
        self.score = int(bl[9]) if n_bl > 9 else 0
        self.depth = int(bl[12]) if n_bl > 12 else 0
        self.gold = int(bl[13]) if n_bl > 13 else 0
        self.energy = int(bl[14]) if n_bl > 14 else 0
        self.max_energy = int(bl[15]) if n_bl > 15 else 0
        self.ac = int(bl[16]) if n_bl > 16 else 10
        self.xp_level = int(bl[18]) if n_bl > 18 else 1
        self.turn = int(bl[20]) if n_bl > 20 else 0
        self.hunger_state = int(bl[21]) if n_bl > 21 else 1
        self.carrying_capacity = int(bl[22]) if n_bl > 22 else 0
        self.dungeon_num = int(bl[23]) if n_bl > 23 else 0
        self.level_num = int(bl[24]) if n_bl > 24 else 0
        self.condition_mask = int(bl[25]) if n_bl > 25 else 0

        self._message_cache: str | None = None
        self._trap_mask_cache: np.ndarray | None = None
        self._trap_grid_cache: list[list[bool]] | None = None
        self._altar_positions_cache: list[Coord] | None = None
        self._tty_lines_cache: list[str] | None = None
        self._prompt_flags_cache: PromptFlags | None = None
        self._stairs_down_cache: list[Coord] | None = None
        self._stairs_up_cache: list[Coord] | None = None
        self._fountain_positions_cache: list[Coord] | None = None
        self._portal_positions_cache: list[Coord] | None = None
        self._boulder_positions_cache: list[Coord] | None = None

        if mem is None:
            self.mem = WorldMemory()
            self.mem.update(self)
        else:
            self.mem = mem
            auto_update_mem_from_init(self.mem, self)

    def _prompt_flags(self) -> PromptFlags:
        if self._prompt_flags_cache is None or self._message_cache is not None:
            # Recompute when message cache may have been overridden by caller/tests
            return classify_prompts(
                self.internal,
                self.program_state,
                self.message,
                self.tty_lines,
                has_tty=self.tty_chars is not None,
            )
        return self._prompt_flags_cache

    @property
    def hp(self) -> int:
        return int(self.blstats[10]) if len(self.blstats) > 10 else 0

    @property
    def max_hp(self) -> int:
        return int(self.blstats[11]) if len(self.blstats) > 11 else 0

    @property
    def in_mines(self) -> bool:
        return self.dungeon_num == 2

    @property
    def in_quest(self) -> bool:
        return self.dungeon_num == 3

    @property
    def in_sokoban(self) -> bool:
        return self.dungeon_num == 4

    @property
    def in_ludios(self) -> bool:
        return self.dungeon_num == 5

    @property
    def in_vlad(self) -> bool:
        return self.dungeon_num == 6

    @property
    def in_gehennom(self) -> bool:
        return self.dungeon_num == 1

    @property
    def in_planes(self) -> bool:
        return self.dungeon_num == 7 or self.depth < 0

    @property
    def branch_name(self) -> str:
        return BRANCH_BY_DNUM.get(self.dungeon_num, "doom")

    def screen_description_at(self, y: int, x: int) -> str:
        if self.screen_descriptions is None:
            return ""
        sd = self.screen_descriptions
        if sd.ndim < 3:
            return ""
        h, w = int(sd.shape[0]), int(sd.shape[1])
        if not (0 <= y < h and 0 <= x < w):
            return ""
        return decode_c_string(sd[y, x])

    @property
    def raw(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "glyphs": self.glyphs,
            "chars": self.chars,
            "colors": self.colors,
            "specials": self.specials,
            "blstats": self.blstats,
            "message": self.raw_message,
            "inv_glyphs": self.inv_glyphs,
            "inv_strs": self.inv_strs,
            "inv_letters": self.inv_letters,
            "inv_oclasses": self.inv_oclasses,
        }
        for key_name in (
            "program_state",
            "internal",
            "screen_descriptions",
            "tty_chars",
            "tty_colors",
            "tty_cursor",
            "misc",
        ):
            val = getattr(self, key_name)
            if val is not None:
                out[key_name] = val
        return out

    @property
    def strength(self) -> int:
        return int(self.blstats[2]) if len(self.blstats) > 2 else 0

    @property
    def strength_pct(self) -> int:
        return int(self.blstats[3]) if len(self.blstats) > 3 else 0

    @property
    def dex(self) -> int:
        return int(self.blstats[4]) if len(self.blstats) > 4 else 0

    @property
    def con(self) -> int:
        return int(self.blstats[5]) if len(self.blstats) > 5 else 0

    @property
    def intel(self) -> int:
        return int(self.blstats[6]) if len(self.blstats) > 6 else 0

    @property
    def wis(self) -> int:
        return int(self.blstats[7]) if len(self.blstats) > 7 else 0

    @property
    def cha(self) -> int:
        return int(self.blstats[8]) if len(self.blstats) > 8 else 0

    @property
    def monster_level(self) -> int:
        return int(self.blstats[17]) if len(self.blstats) > 17 else 0

    @property
    def xp(self) -> int:
        return int(self.blstats[19]) if len(self.blstats) > 19 else 0

    @property
    def hunger_name(self) -> str:
        return HUNGER_NAMES.get(self.hunger_state, "Unknown")

    @property
    def encumbrance(self) -> int:
        return self.carrying_capacity

    @property
    def encumbrance_name(self) -> str:
        return ENCUMBRANCE_NAMES.get(self.carrying_capacity, "Unknown")

    @property
    def align(self) -> int:
        return int(self.blstats[26]) if len(self.blstats) > 26 else 0

    @property
    def is_blind(self) -> bool:
        return bool(self.condition_mask & _BL_BLIND)

    @property
    def is_confused(self) -> bool:
        return bool(self.condition_mask & _BL_CONF)

    @property
    def is_deaf(self) -> bool:
        return bool(self.condition_mask & _BL_DEAF)

    @property
    def is_flying(self) -> bool:
        return bool(self.condition_mask & _BL_FLY)

    @property
    def is_food_poisoned(self) -> bool:
        return bool(self.condition_mask & _BL_FOODPOIS)

    @property
    def is_hallucinating(self) -> bool:
        return bool(self.condition_mask & _BL_HALLU)

    @property
    def is_levitating(self) -> bool:
        return bool(self.condition_mask & _BL_LEV)

    @property
    def is_riding(self) -> bool:
        return bool(self.condition_mask & _BL_RIDE)

    @property
    def is_slimed(self) -> bool:
        return bool(self.condition_mask & _BL_SLIME)

    @property
    def is_stoning(self) -> bool:
        return bool(self.condition_mask & _BL_STONE)

    @property
    def is_strangled(self) -> bool:
        return bool(self.condition_mask & _BL_STRNGL)

    @property
    def is_stunned(self) -> bool:
        return bool(self.condition_mask & _BL_STUN)

    @property
    def is_terminally_ill(self) -> bool:
        return bool(self.condition_mask & _BL_TERMILL)

    @property
    def message(self) -> str:
        if self._message_cache is None:
            self._message_cache = decode_c_string(self.raw_message)
        return self._message_cache

    @property
    def inventory(self) -> list[InventoryItem]:
        items = decode_inventory_cached(
            self.inv_letters,
            self.inv_glyphs,
            self.inv_oclasses,
            self.inv_strs,
            self.mem,
        )
        return _CallableList(items)

    def char_at(self, y: int, x: int) -> str:
        h, w = self.chars.shape
        if not (0 <= y < h and 0 <= x < w):
            return " "
        return _CHAR_LUT[int(self.chars[y, x]) & 0xFF]

    def glyph_at(self, y: int, x: int) -> int:
        h, w = self.glyphs.shape
        if not (0 <= y < h and 0 <= x < w):
            return int(nh.NO_GLYPH)
        return int(self.glyphs[y, x])

    @staticmethod
    def is_monster_glyph(glyph: int) -> bool:
        return 0 <= glyph < _MAX_GLYPH and bool(_IS_MONSTER_LUT[glyph])

    @staticmethod
    def is_pet_glyph(glyph: int) -> bool:
        return 0 <= glyph < _MAX_GLYPH and bool(_IS_PET_LUT[glyph])

    @staticmethod
    def is_body_glyph(glyph: int) -> bool:
        return 0 <= glyph < _MAX_GLYPH and bool(_IS_BODY_LUT[glyph])

    @staticmethod
    def is_object_glyph(glyph: int) -> bool:
        return 0 <= glyph < _MAX_GLYPH and bool(_IS_OBJECT_LUT[glyph])

    @staticmethod
    def is_cmap_glyph(glyph: int) -> bool:
        return 0 <= glyph < _MAX_GLYPH and bool(_IS_CMAP_LUT[glyph])

    @staticmethod
    def is_trap_glyph(glyph: int) -> bool:
        return 0 <= glyph < _MAX_GLYPH and bool(_IS_TRAP_LUT[glyph])

    @staticmethod
    def is_swallow_glyph(glyph: int) -> bool:
        return 0 <= glyph < _MAX_GLYPH and bool(_IS_SWALLOW_LUT[glyph])

    @staticmethod
    def is_warning_glyph(glyph: int) -> bool:
        return 0 <= glyph < _MAX_GLYPH and bool(_IS_WARNING_LUT[glyph])

    @staticmethod
    def monster_info(glyph: int) -> MonsterInfo | None:
        if 0 <= glyph < _MAX_GLYPH:
            return _MON_INFO_BY_GLYPH[glyph]
        return None

    @staticmethod
    def monster_info_by_name(name: str) -> MonsterInfo | None:
        return _monster_info_by_name_impl(name)

    @staticmethod
    def object_info(glyph: int) -> ObjectInfo | None:
        if 0 <= glyph < _MAX_GLYPH:
            return _OBJ_INFO_BY_GLYPH[glyph]
        return None

    @staticmethod
    def object_info_by_name(name: str) -> ObjectInfo | None:
        return lookup_object_info_by_name(name)

    @staticmethod
    def cmap_name(glyph: int) -> str | None:
        if 0 <= glyph < _MAX_GLYPH:
            return _CMAP_NAME_BY_GLYPH[glyph]
        return None

    @staticmethod
    def trap_name(glyph: int) -> str | None:
        if 0 <= glyph < _MAX_GLYPH:
            return _TRAP_NAME_BY_GLYPH[glyph]
        return None

    def terrain_at(self, y: int, x: int) -> str:
        h, w = self.glyphs.shape
        if not (0 <= y < h and 0 <= x < w):
            return ""
        g = int(self.glyphs[y, x])
        if 0 <= g < _MAX_GLYPH and bool(_IS_CMAP_LUT[g]):
            return _CMAP_NAME_BY_GLYPH[g] or ""
        if self.mem is not None:
            rg_grid = self.mem.remembered_glyphs
            if y < rg_grid.shape[0] and x < rg_grid.shape[1]:
                rg = int(rg_grid[y, x])
                if 0 <= rg < _MAX_GLYPH and bool(_IS_CMAP_LUT[rg]):
                    return _CMAP_NAME_BY_GLYPH[rg] or ""
            rc_grid = self.mem.remembered_chars
            if y < rc_grid.shape[0] and x < rc_grid.shape[1]:
                rc = int(rc_grid[y, x])
                if rc in _CHAR_TERRAIN_FALLBACK:
                    return _CHAR_TERRAIN_FALLBACK[rc]
        ch_val = int(self.chars[y, x])
        return _CHAR_TERRAIN_FALLBACK.get(ch_val, "")

    def trap_at(self, y: int, x: int) -> str | None:
        h, w = self.glyphs.shape
        if not (0 <= y < h and 0 <= x < w):
            return None
        g = int(self.glyphs[y, x])
        if 0 <= g < _MAX_GLYPH and bool(_IS_TRAP_LUT[g]):
            return _TRAP_NAME_BY_GLYPH[g]
        if self.mem is not None:
            rt_grid = self.mem.remembered_trap_glyphs
            if y < rt_grid.shape[0] and x < rt_grid.shape[1]:
                rt = int(rt_grid[y, x])
                if 0 < rt < _MAX_GLYPH:
                    return _TRAP_NAME_BY_GLYPH[rt]
        return None

    @property
    def trap_mask(self) -> np.ndarray:
        if self._trap_mask_cache is None:
            self._trap_mask_cache = compute_trap_mask(self.glyphs, self.mem)
        return self._trap_mask_cache

    def adjacent_closed_doors(self) -> list[Coord]:
        h, w = self.glyphs.shape
        out: list[Coord] = []
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dy == 0 and dx == 0:
                    continue
                ny, nx = self.y + dy, self.x + dx
                if 0 <= ny < h and 0 <= nx < w and self.is_closed_door(ny, nx):
                    out.append((ny, nx))
        return out

    def unexplored_frontier_mask(
        self,
        passable_mask: np.ndarray | None = None,
        include_doors: bool = True,
    ) -> np.ndarray:
        pm = self.passable_mask if passable_mask is None else passable_mask
        return compute_unexplored_frontier_mask(
            self.glyphs, self.mem, pm, include_doors=include_doors
        )

    def description_at(self, y: int, x: int) -> str:
        h, w = self.chars.shape
        if not (0 <= y < h and 0 <= x < w):
            return ""
        sdesc = self.screen_description_at(y, x)
        if sdesc:
            return sdesc
        g = int(self.glyphs[y, x])
        if not (0 <= g < _MAX_GLYPH):
            return ""
        if bool(_IS_MONSTER_LUT[g]):
            minfo = _MON_INFO_BY_GLYPH[g]
            return minfo.name if minfo is not None else ""
        if bool(_IS_BODY_LUT[g]):
            cmon = _CORPSE_MON_BY_GLYPH[g]
            return f"{cmon.name} corpse" if cmon is not None else "corpse"
        if bool(_IS_STATUE_LUT[g]):
            smon = _STATUE_MON_BY_GLYPH[g]
            return f"statue of {smon.name}" if smon is not None else "statue"
        if bool(_IS_OBJECT_LUT[g]):
            oinfo = _OBJ_INFO_BY_GLYPH[g]
            return oinfo.name if oinfo is not None else ""
        if bool(_IS_CMAP_LUT[g]):
            return _CMAP_NAME_BY_GLYPH[g] or ""
        return ""

    def _check_glyph_lut(
        self, y: int, x: int, lut: np.ndarray, *, check_mem: bool = False
    ) -> bool:
        h, w = self.glyphs.shape
        if not (0 <= y < h and 0 <= x < w):
            return False
        g = int(self.glyphs[y, x])
        if 0 <= g < _MAX_GLYPH and bool(lut[g]):
            return True
        if check_mem and self.mem is not None:
            rg_grid = self.mem.remembered_glyphs
            if y < rg_grid.shape[0] and x < rg_grid.shape[1]:
                rg = int(rg_grid[y, x])
                if 0 <= rg < _MAX_GLYPH and bool(lut[rg]):
                    return True
        return False

    def is_closed_door(self, y: int, x: int) -> bool:
        return self._check_glyph_lut(y, x, _IS_CLOSED_DOOR_GLYPH_LUT, check_mem=True)

    def is_open_door(self, y: int, x: int) -> bool:
        return self._check_glyph_lut(y, x, _IS_OPEN_DOOR_GLYPH_LUT, check_mem=True)

    def is_stairs_down(self, y: int, x: int) -> bool:
        return self._check_glyph_lut(y, x, _IS_STAIRS_DOWN_GLYPH_LUT, check_mem=True)

    def is_stairs_up(self, y: int, x: int) -> bool:
        return self._check_glyph_lut(y, x, _IS_STAIRS_UP_GLYPH_LUT, check_mem=True)

    def is_altar(self, y: int, x: int) -> bool:
        return self._check_glyph_lut(y, x, _IS_ALTAR_GLYPH_LUT, check_mem=True)

    def is_fountain(self, y: int, x: int) -> bool:
        return self._check_glyph_lut(y, x, _IS_FOUNTAIN_GLYPH_LUT, check_mem=True)

    def is_sink(self, y: int, x: int) -> bool:
        return self.terrain_at(y, x) == "sink"

    def is_trap(self, y: int, x: int) -> bool:
        tm = self.trap_mask
        if not (0 <= y < tm.shape[0] and 0 <= x < tm.shape[1]):
            return False
        return bool(tm[y, x])

    def _mem_glyphs_matching(self) -> np.ndarray | None:
        if (
            self.mem is not None
            and self.mem.remembered_glyphs.shape == self.glyphs.shape
        ):
            return self.mem.remembered_glyphs
        return None

    @property
    def stairs_down_positions(self) -> list[Coord]:
        if self._stairs_down_cache is None:
            self._stairs_down_cache = find_glyph_positions(
                self.glyphs, _IS_STAIRS_DOWN_GLYPH_LUT, self._mem_glyphs_matching()
            )
        return self._stairs_down_cache

    @property
    def stairs_up_positions(self) -> list[Coord]:
        if self._stairs_up_cache is None:
            self._stairs_up_cache = find_glyph_positions(
                self.glyphs, _IS_STAIRS_UP_GLYPH_LUT, self._mem_glyphs_matching()
            )
        return self._stairs_up_cache

    @property
    def altar_positions(self) -> list[Coord]:
        if self._altar_positions_cache is None:
            self._altar_positions_cache = find_glyph_positions(
                self.glyphs, _IS_ALTAR_GLYPH_LUT, self._mem_glyphs_matching()
            )
        return self._altar_positions_cache

    @property
    def fountain_positions(self) -> list[Coord]:
        if self._fountain_positions_cache is None:
            self._fountain_positions_cache = find_glyph_positions(
                self.glyphs, _IS_FOUNTAIN_GLYPH_LUT, self._mem_glyphs_matching()
            )
        return self._fountain_positions_cache

    @property
    def portal_positions(self) -> list[Coord]:
        if self._portal_positions_cache is None:
            self._portal_positions_cache = find_glyph_positions(
                self.glyphs, _IS_PORTAL_GLYPH_LUT, self._mem_glyphs_matching()
            )
        return self._portal_positions_cache

    @property
    def stairs_down_pos(self) -> Coord | None:
        pts = self.stairs_down_positions
        if not pts:
            return None
        return min(pts, key=lambda p: max(abs(p[0] - self.y), abs(p[1] - self.x)))

    @property
    def stairs_up_pos(self) -> Coord | None:
        pts = self.stairs_up_positions
        if not pts:
            return None
        return min(pts, key=lambda p: max(abs(p[0] - self.y), abs(p[1] - self.x)))

    @property
    def tty_lines(self) -> list[str]:
        if self._tty_lines_cache is None:
            self._tty_lines_cache = decode_tty_lines(self.tty_chars)
        return self._tty_lines_cache

    @property
    def tty_text(self) -> str:
        return "\n".join(self.tty_lines)

    @property
    def deepest_level_reached(self) -> int:
        if self.internal is not None and len(self.internal) > 0:
            val = int(self.internal[0])
            if val > 0:
                return val
        return max(1, self.depth)

    @property
    def is_on_stairs_down(self) -> bool:
        if self.internal is not None and len(self.internal) > 4:
            if bool(self.internal[4]):
                return True
        return self.is_stairs_down(self.y, self.x)

    @property
    def internal_hunger(self) -> int:
        if self.internal is not None and len(self.internal) > 7:
            return int(self.internal[7])
        return 0

    @property
    def waiting_for_space(self) -> bool:
        return self._prompt_flags().waiting_for_space

    @property
    def in_pager(self) -> bool:
        return self._prompt_flags().in_pager

    @property
    def in_menu(self) -> bool:
        return self._prompt_flags().in_menu

    @property
    def menu_title(self) -> str:
        title, _ = extract_menu_title_and_items(self.tty_lines, self.in_menu)
        return title

    @property
    def menu_items(self) -> list[tuple[str, str]]:
        _, items = extract_menu_title_and_items(self.tty_lines, self.in_menu)
        return items

    @property
    def in_count_prompt(self) -> bool:
        return self._prompt_flags().in_count_prompt

    @property
    def is_in_moveloop(self) -> bool:
        return self._prompt_flags().in_moveloop

    @property
    def in_moveloop(self) -> bool:
        return self._prompt_flags().in_moveloop

    @property
    def is_in_yn(self) -> bool:
        return self._prompt_flags().in_yn

    @property
    def in_getobj_prompt(self) -> bool:
        return self._prompt_flags().in_getobj_prompt

    @property
    def in_getdir_prompt(self) -> bool:
        return self._prompt_flags().in_getdir_prompt

    @property
    def in_yn_prompt(self) -> bool:
        return self._prompt_flags().in_yn_prompt

    @property
    def is_in_getlin(self) -> bool:
        return self._prompt_flags().in_getlin

    @property
    def in_text_prompt(self) -> bool:
        return self._prompt_flags().in_text_prompt

    @property
    def in_naming_prompt(self) -> bool:
        if not self.in_text_prompt:
            return False
        msg_l = self.message.lower()
        return "call " in msg_l or "name " in msg_l

    @property
    def turn_advanced(self) -> bool:
        return not self.mem.last_action_zero_turn if self.mem is not None else True

    @property
    def consecutive_stalls(self) -> int:
        return self.mem.consecutive_stalls if self.mem is not None else 0

    @property
    def time_delta(self) -> int:
        return int(get_mem_aux(self.mem).last_turn_delta) if self.mem is not None else 0

    @property
    def is_game_over(self) -> bool:
        return self._prompt_flags().is_game_over

    def visible_monsters(self, exclude_self: bool = True) -> list[VisibleMonster]:
        return extract_visible_monsters(
            self.glyphs, self.chars, self.colors, self.y, self.x, exclude_self
        )

    def visible_objects(self) -> list[VisibleObject]:
        return extract_visible_objects(self.glyphs, self.chars, self.colors)

    def objects_here(self) -> list[VisibleObject]:
        return [o for o in self.visible_objects() if o.y == self.y and o.x == self.x]

    def adjacent_monsters(self, exclude_pets: bool = True) -> list[VisibleMonster]:
        return [
            m
            for m in self.visible_monsters(exclude_self=True)
            if m.is_adjacent_to(self.y, self.x) and (not exclude_pets or not m.is_pet)
        ]

    def adjacent_hostiles(self) -> list[VisibleMonster]:
        return [
            m
            for m in self.adjacent_monsters(exclude_pets=True)
            if not (m.info is not None and m.info.is_peaceful)
        ]

    @property
    def kv(self) -> dict[str, Any]:
        return self.mem.kv

    @property
    def recent_messages(self) -> list[tuple[int, int, str]]:
        return list(self.mem.recent_messages)

    @property
    def level_exits(self) -> dict[tuple[int, int], dict[Coord, int]]:
        return self.mem.level_exits

    @property
    def in_shop(self) -> bool:
        if self.mem is not None and (self.y, self.x) in self.mem.shop_tiles:
            return True
        if any(
            (it.unpaid_price is not None and it.unpaid_price > 0) or it.is_for_sale
            for it in self.inventory
        ):
            return True
        msg_l = self.message.lower()
        return bool(msg_l and RE_SHOP_MSG.search(msg_l) is not None)

    @property
    def near_shopkeep(self) -> bool:
        return any(
            m.info is not None
            and m.info.is_shopkeep
            and max(abs(m.y - self.y), abs(m.x - self.x)) <= 3
            for m in self.visible_monsters(exclude_self=True)
        )

    @property
    def worn_oprop_mask(self) -> int:
        mask = 0
        for it in self.inventory:
            if it.is_worn and it.info is not None and it.info.oprop > 0:
                mask |= 1 << it.info.oprop
        return mask

    def is_water(self, y: int, x: int) -> bool:
        return self._check_glyph_lut(y, x, _IS_WATER_GLYPH_LUT)

    def is_lava(self, y: int, x: int) -> bool:
        return self._check_glyph_lut(y, x, _IS_LAVA_GLYPH_LUT)

    def is_ice(self, y: int, x: int) -> bool:
        return self._check_glyph_lut(y, x, _IS_ICE_GLYPH_LUT)

    def is_iron_bars(self, y: int, x: int) -> bool:
        return self._check_glyph_lut(y, x, _IS_IRON_BARS_OR_TREE_LUT)

    def is_boulder(self, y: int, x: int) -> bool:
        return self._check_glyph_lut(y, x, _IS_BOULDER_GLYPH_LUT)

    @property
    def boulder_positions(self) -> list[Coord]:
        if self._boulder_positions_cache is None:
            self._boulder_positions_cache = find_glyph_positions(
                self.glyphs, _IS_BOULDER_GLYPH_LUT
            )
        return self._boulder_positions_cache

    @property
    def passable_mask(self) -> np.ndarray:
        if self.mem is not None:
            return self.mem.passable_mask
        pm, _ = compute_passability_masks(
            self.chars,
            self.glyphs,
            None,
            sy=self.y,
            sx=self.x,
            is_on_stairs_down=self.is_on_stairs_down,
        )
        return pm

    @property
    def safe_passable_mask(self) -> np.ndarray:
        if self.mem is not None:
            return self.mem.safe_passable_mask
        _, spm = compute_passability_masks(
            self.chars,
            self.glyphs,
            None,
            sy=self.y,
            sx=self.x,
            is_on_stairs_down=self.is_on_stairs_down,
        )
        return spm

    def ascii_map(self) -> str:
        h, w = self.chars.shape
        if h == 0 or w == 0:
            return ""
        return "\n".join(
            self.chars[r].tobytes().translate(_ASCII_TRANS_TABLE).decode("ascii")
            for r in range(h)
        )

    def bfs_distances(
        self,
        passable_mask: np.ndarray,
        start: Coord | None = None,
        allow_diagonal: bool = True,
        no_diag: np.ndarray | None = None,
    ) -> np.ndarray:
        sy, sx = self.pos if start is None else start
        pm = passable_mask
        if (
            start is None
            and pm.ndim == 2
            and 0 <= sy < pm.shape[0]
            and 0 <= sx < pm.shape[1]
            and not bool(pm[sy, sx])
        ):
            pm = pm.copy()
            pm[sy, sx] = True
        return bfs_distance_grid(
            pm, sy, sx, allow_diagonal=allow_diagonal, no_diag=no_diag
        )

    def multi_source_bfs_distances(
        self,
        passable_mask: np.ndarray,
        sources: Sequence[Coord],
        allow_diagonal: bool = True,
        no_diag: np.ndarray | None = None,
    ) -> np.ndarray:
        return multi_source_bfs_distance_grid(
            passable_mask, sources, allow_diagonal=allow_diagonal, no_diag=no_diag
        )

    def weighted_dijkstra(
        self,
        cost_grid: np.ndarray,
        start: Coord | None = None,
        allow_diagonal: bool = True,
        no_diag: np.ndarray | None = None,
    ) -> np.ndarray:
        sy, sx = self.pos if start is None else start
        return weighted_dijkstra_grid(
            cost_grid, sy, sx, allow_diagonal=allow_diagonal, no_diag=no_diag
        )

    def path_step(
        self,
        passable_mask: np.ndarray,
        target: Coord,
        start: Coord | None = None,
        allow_diagonal: bool = True,
        no_diag: np.ndarray | None = None,
    ) -> PathDelta:
        sy, sx = self.pos if start is None else start
        pm = passable_mask
        if (
            start is None
            and pm.ndim == 2
            and 0 <= sy < pm.shape[0]
            and 0 <= sx < pm.shape[1]
            and not bool(pm[sy, sx])
        ):
            pm = pm.copy()
            pm[sy, sx] = True
        return astar_next_step(
            pm,
            sy,
            sx,
            int(target[0]),
            int(target[1]),
            allow_diagonal=allow_diagonal,
            no_diag=no_diag,
        )


__all__ = [
    "FloorMemory",
    "GameState",
    "InventoryItem",
    "MonsterInfo",
    "ObjectInfo",
    "VisibleMonster",
    "VisibleObject",
    "WorldMemory",
    "astar_next_step",
    "bfs_distance_grid",
    "lookup_object_info_by_name",
    "lox_core",
    "multi_source_bfs_distance_grid",
    "weighted_dijkstra_grid",
    "_ASCII_TRANS_TABLE",
    "_CHAR_LUT",
    "_CMAP_NAME_BY_GLYPH",
    "_CORPSE_MON_BY_GLYPH",
    "_CallableList",
    "_FLOOR_GLYPH_FLAGS_LUT",
    "_HAS_RUST_FLOOR_MEM",
    "_IS_BODY_LUT",
    "_IS_BOULDER_GLYPH_LUT",
    "_IS_CLOSED_DOOR_GLYPH_LUT",
    "_IS_CMAP_LUT",
    "_IS_DOORWAY_GLYPH_LUT",
    "_IS_DRAWBRIDGE_GLYPH_LUT",
    "_IS_EXIT_CMAP_LUT",
    "_IS_HAZARD_CMAP_LUT",
    "_IS_ICE_GLYPH_LUT",
    "_IS_IRON_BARS_OR_TREE_LUT",
    "_IS_LAVA_GLYPH_LUT",
    "_IS_LOWERED_DRAWBRIDGE_GLYPH_LUT",
    "_IS_MONSTER_LUT",
    "_IS_OBJECT_LUT",
    "_IS_OPEN_DOOR_GLYPH_LUT",
    "_IS_PASSABLE_CMAP_LUT",
    "_IS_PET_LUT",
    "_IS_PORTAL_GLYPH_LUT",
    "_IS_SWALLOW_LUT",
    "_IS_TRAP_LUT",
    "_IS_WALL_GLYPH_LUT",
    "_IS_WARNING_LUT",
    "_IS_WATER_GLYPH_LUT",
    "_MAX_GLYPH",
    "_MG_INVIS",
    "_MG_PET",
    "_MG_RIDDEN",
    "_MG_STATUE",
    "_MON_INFO_BY_GLYPH",
    "_MON_INFO_BY_NAME",
    "_OBJ_INFO_BY_GLYPH",
    "_OBJ_INFO_BY_NAME",
    "_OCLASS_NAMES",
    "_OCLASS_TO_CHAR",
    "_TRAP_NAME_BY_GLYPH",
    "_make_mon_info",
    "_make_obj_info",
]
