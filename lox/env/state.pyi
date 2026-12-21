from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from lox.env.contracts import Coord, FloorCoord, FloorKey, PathDelta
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

nh: Any

class GameState:
    __slots__: tuple[str, ...]
    mem: WorldMemory
    blstats: np.ndarray
    glyphs: np.ndarray
    chars: np.ndarray
    colors: np.ndarray
    specials: np.ndarray
    raw_message: np.ndarray
    inv_glyphs: np.ndarray
    inv_strs: np.ndarray
    inv_letters: np.ndarray
    inv_oclasses: np.ndarray
    program_state: np.ndarray | None
    internal: np.ndarray | None
    screen_descriptions: np.ndarray | None
    tty_chars: np.ndarray | None
    tty_colors: np.ndarray | None
    tty_cursor: np.ndarray | None
    misc: np.ndarray | None
    step_count: int
    x: int
    y: int
    pos: Coord
    score: int
    depth: int
    gold: int
    energy: int
    max_energy: int
    ac: int
    xp_level: int
    turn: int
    hunger_state: int
    carrying_capacity: int
    dungeon_num: int
    level_num: int
    condition_mask: int
    _message_cache: str | None
    _trap_mask_cache: np.ndarray | None
    _trap_grid_cache: list[list[bool]] | None
    _altar_positions_cache: list[Coord] | None

    def __init__(
        self,
        raw_obs: dict[str, np.ndarray] | tuple[np.ndarray, ...],
        step_count: int = 0,
        mem: WorldMemory | None = None,
        obs_keys: tuple[str, ...] | list[str] | None = None,
        obs_idx_map: dict[str, int] | None = None,
    ) -> None: ...

    @property
    def hp(self) -> int: ...
    @property
    def max_hp(self) -> int: ...
    @property
    def in_mines(self) -> bool: ...
    @property
    def in_quest(self) -> bool: ...
    @property
    def in_sokoban(self) -> bool: ...
    @property
    def in_ludios(self) -> bool: ...
    @property
    def in_vlad(self) -> bool: ...
    @property
    def in_gehennom(self) -> bool: ...
    @property
    def in_planes(self) -> bool: ...
    @property
    def branch_name(self) -> str: ...
    def screen_description_at(self, y: int, x: int) -> str: ...
    @property
    def raw(self) -> dict[str, Any]: ...
    @property
    def strength(self) -> int: ...
    @property
    def strength_pct(self) -> int: ...
    @property
    def dex(self) -> int: ...
    @property
    def con(self) -> int: ...
    @property
    def intel(self) -> int: ...
    @property
    def wis(self) -> int: ...
    @property
    def cha(self) -> int: ...
    @property
    def monster_level(self) -> int: ...
    @property
    def xp(self) -> int: ...
    @property
    def hunger_name(self) -> str: ...
    @property
    def encumbrance(self) -> int: ...
    @property
    def encumbrance_name(self) -> str: ...
    @property
    def align(self) -> int: ...
    @property
    def is_blind(self) -> bool: ...
    @property
    def is_confused(self) -> bool: ...
    @property
    def is_deaf(self) -> bool: ...
    @property
    def is_flying(self) -> bool: ...
    @property
    def is_food_poisoned(self) -> bool: ...
    @property
    def is_hallucinating(self) -> bool: ...
    @property
    def is_levitating(self) -> bool: ...
    @property
    def is_riding(self) -> bool: ...
    @property
    def is_slimed(self) -> bool: ...
    @property
    def is_stoning(self) -> bool: ...
    @property
    def is_strangled(self) -> bool: ...
    @property
    def is_stunned(self) -> bool: ...
    @property
    def is_terminally_ill(self) -> bool: ...
    @property
    def message(self) -> str: ...
    @property
    def inventory(self) -> list[InventoryItem]: ...
    def char_at(self, y: int, x: int) -> str: ...
    def glyph_at(self, y: int, x: int) -> int: ...
    @staticmethod
    def is_monster_glyph(glyph: int) -> bool: ...
    @staticmethod
    def is_pet_glyph(glyph: int) -> bool: ...
    @staticmethod
    def is_body_glyph(glyph: int) -> bool: ...
    @staticmethod
    def is_object_glyph(glyph: int) -> bool: ...
    @staticmethod
    def is_cmap_glyph(glyph: int) -> bool: ...
    @staticmethod
    def is_trap_glyph(glyph: int) -> bool: ...
    @staticmethod
    def is_swallow_glyph(glyph: int) -> bool: ...
    @staticmethod
    def is_warning_glyph(glyph: int) -> bool: ...
    @staticmethod
    def monster_info(glyph: int) -> MonsterInfo | None: ...
    @staticmethod
    def monster_info_by_name(name: str) -> MonsterInfo | None: ...
    @staticmethod
    def object_info(glyph: int) -> ObjectInfo | None: ...
    @staticmethod
    def object_info_by_name(name: str) -> ObjectInfo | None: ...
    @staticmethod
    def cmap_name(glyph: int) -> str | None: ...
    @staticmethod
    def trap_name(glyph: int) -> str | None: ...
    def terrain_at(self, y: int, x: int) -> str: ...
    def trap_at(self, y: int, x: int) -> str | None: ...
    @property
    def trap_mask(self) -> np.ndarray: ...
    def adjacent_closed_doors(self) -> list[Coord]: ...
    def unexplored_frontier_mask(
        self,
        passable_mask: np.ndarray | None = None,
        include_doors: bool = True,
    ) -> np.ndarray: ...
    def description_at(self, y: int, x: int) -> str: ...
    def is_closed_door(self, y: int, x: int) -> bool: ...
    def is_open_door(self, y: int, x: int) -> bool: ...
    def is_stairs_down(self, y: int, x: int) -> bool: ...
    def is_stairs_up(self, y: int, x: int) -> bool: ...
    def is_altar(self, y: int, x: int) -> bool: ...
    def is_fountain(self, y: int, x: int) -> bool: ...
    def is_sink(self, y: int, x: int) -> bool: ...
    def is_trap(self, y: int, x: int) -> bool: ...
    @property
    def stairs_down_positions(self) -> list[Coord]: ...
    @property
    def stairs_up_positions(self) -> list[Coord]: ...
    @property
    def altar_positions(self) -> list[Coord]: ...
    @property
    def fountain_positions(self) -> list[Coord]: ...
    @property
    def portal_positions(self) -> list[Coord]: ...
    @property
    def stairs_down_pos(self) -> Coord | None: ...
    @property
    def stairs_up_pos(self) -> Coord | None: ...
    @property
    def tty_lines(self) -> list[str]: ...
    @property
    def tty_text(self) -> str: ...
    @property
    def deepest_level_reached(self) -> int: ...
    @property
    def is_on_stairs_down(self) -> bool: ...
    @property
    def internal_hunger(self) -> int: ...
    @property
    def waiting_for_space(self) -> bool: ...
    @property
    def in_pager(self) -> bool: ...
    @property
    def in_menu(self) -> bool: ...
    @property
    def menu_title(self) -> str: ...
    @property
    def menu_items(self) -> list[tuple[str, str]]: ...
    @property
    def in_count_prompt(self) -> bool: ...
    @property
    def is_in_moveloop(self) -> bool: ...
    @property
    def in_moveloop(self) -> bool: ...
    @property
    def is_in_yn(self) -> bool: ...
    @property
    def in_getobj_prompt(self) -> bool: ...
    @property
    def in_getdir_prompt(self) -> bool: ...
    @property
    def in_yn_prompt(self) -> bool: ...
    @property
    def is_in_getlin(self) -> bool: ...
    @property
    def in_text_prompt(self) -> bool: ...
    @property
    def in_naming_prompt(self) -> bool: ...
    @property
    def turn_advanced(self) -> bool: ...
    @property
    def consecutive_stalls(self) -> int: ...
    @property
    def time_delta(self) -> int: ...
    @property
    def is_game_over(self) -> bool: ...
    def visible_monsters(self, exclude_self: bool = True) -> list[VisibleMonster]: ...
    def visible_objects(self) -> list[VisibleObject]: ...
    def objects_here(self) -> list[VisibleObject]: ...
    def adjacent_monsters(self, exclude_pets: bool = True) -> list[VisibleMonster]: ...
    def adjacent_hostiles(self) -> list[VisibleMonster]: ...
    @property
    def kv(self) -> dict[str, Any]: ...
    @property
    def recent_messages(self) -> list[tuple[int, int, str]]: ...
    @property
    def level_exits(self) -> dict[FloorKey, dict[Coord, int]]: ...
    @property
    def in_shop(self) -> bool: ...
    @property
    def near_shopkeep(self) -> bool: ...
    @property
    def worn_oprop_mask(self) -> int: ...
    def is_water(self, y: int, x: int) -> bool: ...
    def is_lava(self, y: int, x: int) -> bool: ...
    def is_ice(self, y: int, x: int) -> bool: ...
    def is_iron_bars(self, y: int, x: int) -> bool: ...
    def is_boulder(self, y: int, x: int) -> bool: ...
    @property
    def boulder_positions(self) -> list[Coord]: ...
    @property
    def passable_mask(self) -> np.ndarray: ...
    @property
    def safe_passable_mask(self) -> np.ndarray: ...
    def ascii_map(self) -> str: ...
    def bfs_distances(
        self,
        passable_mask: np.ndarray,
        start: Coord | None = None,
        allow_diagonal: bool = True,
        no_diag: np.ndarray | None = None,
    ) -> np.ndarray: ...
    def multi_source_bfs_distances(
        self,
        passable_mask: np.ndarray,
        sources: Sequence[Coord],
        allow_diagonal: bool = True,
        no_diag: np.ndarray | None = None,
    ) -> np.ndarray: ...
    def weighted_dijkstra(
        self,
        cost_grid: np.ndarray,
        start: Coord | None = None,
        allow_diagonal: bool = True,
        no_diag: np.ndarray | None = None,
    ) -> np.ndarray: ...
    def path_step(
        self,
        passable_mask: np.ndarray,
        target: Coord,
        start: Coord | None = None,
        allow_diagonal: bool = True,
        no_diag: np.ndarray | None = None,
    ) -> PathDelta: ...

__all__ = [
    "FloorCoord",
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
