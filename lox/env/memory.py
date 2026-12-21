"""Per-floor and multi-floor spatial/episodic memory for NetHack (`WorldMemory`)."""

from __future__ import annotations

import collections
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from lox.env._passability import (
    RE_SHOP_MSG,
    clear_stale_occupied_glyphs,
    compute_passability_masks,
    extract_exits_python,
    flood_fill_shop_tiles,
    get_mem_aux,
    update_floor_memory_python,
)
from lox.env.contracts import (
    CANONICAL_GRID_HEIGHT,
    CANONICAL_GRID_WIDTH,
    INVOLUNTARY_DROP_KEYWORDS,
    OSCILLATION_MAX_UNIQUE_TILES,
    OSCILLATION_WINDOW,
    POS_HISTORY_MAXLEN,
    RECENT_MESSAGES_MAXLEN,
    Coord,
    FloorCoord,
    FloorKey,
    GridShapeError,
    MemoryUpdateError,
)
from lox.env.types import (
    _FLOOR_GLYPH_FLAGS_LUT,
    _HAS_RUST_FLOOR_MEM,
    _IS_EXIT_CMAP_LUT,
    _IS_OBJECT_LUT,
    _MAX_GLYPH,
    _STAIRS_DOWN_GLYPH,
    lox_core,
)

_EMPTY_ROOM_CLEAR_PHRASES = (
    "nothing here to pick up",
    "there is nothing here",
    "nothing to pick up",
    "you see no objects here",
    "you pick up",
)


def _alloc_grid(h: int, w: int, dtype: Any) -> np.ndarray:
    return np.zeros((h, w), dtype=dtype)


def _readonly_view(arr: np.ndarray) -> np.ndarray:
    view = arr.view()
    view.flags.writeable = False
    return view


def _require_int_attr(state: Any, name: str) -> int:
    val = getattr(state, name, None)
    if val is None or isinstance(val, bool):
        raise MemoryUpdateError(
            f"WorldMemory.update() requires integer state.{name}, got {val!r}"
        )
    try:
        return int(val)
    except (TypeError, ValueError) as exc:
        raise MemoryUpdateError(
            f"WorldMemory.update() invalid integer state.{name}={val!r}: {exc}"
        ) from exc


@dataclass
class FloorMemory:
    """Per-floor persistent spatial memory across visits and occlusion."""

    visited: np.ndarray = field(
        default_factory=lambda: _alloc_grid(
            CANONICAL_GRID_HEIGHT, CANONICAL_GRID_WIDTH, np.bool_
        )
    )
    visit_count: np.ndarray = field(
        default_factory=lambda: _alloc_grid(
            CANONICAL_GRID_HEIGHT, CANONICAL_GRID_WIDTH, np.int32
        )
    )
    remembered_chars: np.ndarray = field(
        default_factory=lambda: _alloc_grid(
            CANONICAL_GRID_HEIGHT, CANONICAL_GRID_WIDTH, np.uint8
        )
    )
    remembered_glyphs: np.ndarray = field(
        default_factory=lambda: _alloc_grid(
            CANONICAL_GRID_HEIGHT, CANONICAL_GRID_WIDTH, np.int16
        )
    )
    remembered_colors: np.ndarray = field(
        default_factory=lambda: _alloc_grid(
            CANONICAL_GRID_HEIGHT, CANONICAL_GRID_WIDTH, np.uint8
        )
    )
    searched_counts: np.ndarray = field(
        default_factory=lambda: _alloc_grid(
            CANONICAL_GRID_HEIGHT, CANONICAL_GRID_WIDTH, np.int32
        )
    )
    door_mask: np.ndarray = field(
        default_factory=lambda: _alloc_grid(
            CANONICAL_GRID_HEIGHT, CANONICAL_GRID_WIDTH, np.bool_
        )
    )
    remembered_obj_glyphs: np.ndarray = field(
        default_factory=lambda: _alloc_grid(
            CANONICAL_GRID_HEIGHT, CANONICAL_GRID_WIDTH, np.int32
        )
    )
    remembered_trap_glyphs: np.ndarray = field(
        default_factory=lambda: _alloc_grid(
            CANONICAL_GRID_HEIGHT, CANONICAL_GRID_WIDTH, np.int32
        )
    )
    locked_doors: set[Coord] = field(default_factory=set)
    shop_tiles: set[Coord] = field(default_factory=set)
    _passable_mask: np.ndarray = field(
        default_factory=lambda: _alloc_grid(
            CANONICAL_GRID_HEIGHT, CANONICAL_GRID_WIDTH, np.bool_
        )
    )
    _safe_passable_mask: np.ndarray = field(
        default_factory=lambda: _alloc_grid(
            CANONICAL_GRID_HEIGHT, CANONICAL_GRID_WIDTH, np.bool_
        )
    )
    _passable_dirty: bool = True

    def _recompute_passability(self) -> None:
        if self._passable_dirty:
            pm, spm = compute_passability_masks(
                self.remembered_chars,
                self.remembered_glyphs,
                self.remembered_trap_glyphs,
            )
            self._passable_mask[...] = pm
            self._safe_passable_mask[...] = spm
            self._passable_dirty = False

    @property
    def passable_mask(self) -> np.ndarray:
        self._recompute_passability()
        return _readonly_view(self._passable_mask)

    def copy_passable_mask(self) -> np.ndarray:
        return self.passable_mask.copy()

    @property
    def safe_passable_mask(self) -> np.ndarray:
        self._recompute_passability()
        return _readonly_view(self._safe_passable_mask)

    def copy_safe_passable_mask(self) -> np.ndarray:
        return self.safe_passable_mask.copy()

    def ensure_shape(self, min_h: int, min_w: int) -> None:
        if min_h <= 0 or min_w <= 0:
            return
        cur_h, cur_w = self.visited.shape
        if cur_h >= min_h and cur_w >= min_w:
            return
        new_h = max(cur_h, int(min_h))
        new_w = max(cur_w, int(min_w))
        for attr in (
            "visited",
            "visit_count",
            "remembered_chars",
            "remembered_glyphs",
            "remembered_colors",
            "searched_counts",
            "door_mask",
            "remembered_obj_glyphs",
            "remembered_trap_glyphs",
            "_passable_mask",
            "_safe_passable_mask",
        ):
            old = getattr(self, attr)
            new_arr = np.zeros((new_h, new_w), dtype=old.dtype)
            new_arr[:cur_h, :cur_w] = old
            setattr(self, attr, new_arr)
        self._passable_dirty = True


def _make_floor_with_shape(h: int, w: int) -> FloorMemory:
    if h == CANONICAL_GRID_HEIGHT and w == CANONICAL_GRID_WIDTH:
        return FloorMemory()
    if h <= 0 or w <= 0:
        return FloorMemory()
    return FloorMemory(
        visited=_alloc_grid(h, w, np.bool_),
        visit_count=_alloc_grid(h, w, np.int32),
        remembered_chars=_alloc_grid(h, w, np.uint8),
        remembered_glyphs=_alloc_grid(h, w, np.int16),
        remembered_colors=_alloc_grid(h, w, np.uint8),
        searched_counts=_alloc_grid(h, w, np.int32),
        door_mask=_alloc_grid(h, w, np.bool_),
        remembered_obj_glyphs=_alloc_grid(h, w, np.int32),
        remembered_trap_glyphs=_alloc_grid(h, w, np.int32),
        _passable_mask=_alloc_grid(h, w, np.bool_),
        _safe_passable_mask=_alloc_grid(h, w, np.bool_),
    )


class WorldMemory:
    """Multi-floor spatial and episodic memory tracker across an episode."""

    floors: dict[FloorKey, FloorMemory]
    pos_history: collections.deque[FloorCoord]
    current_floor_key: FloorKey
    _cached_floor_key: FloorKey | None
    _cached_floor: FloorMemory | None
    stair_graph: dict[FloorCoord, FloorCoord]
    level_exits: dict[FloorKey, dict[Coord, int]]
    kv: dict[str, Any]
    recent_messages: collections.deque[tuple[int, int, str]]
    prev_turn: int
    consecutive_stalls: int
    last_action_zero_turn: bool
    _inv_sig: tuple[bytes, bytes, bytes, bytes] | None
    _inv_items_cache: tuple[Any, ...] | None

    def __init__(self) -> None:
        self.floors = {}
        self.pos_history = collections.deque(maxlen=POS_HISTORY_MAXLEN)
        self.current_floor_key = (0, 1)
        self._cached_floor_key = None
        self._cached_floor = None
        self.stair_graph = {}
        self.level_exits = {}
        self.kv = {}
        self.recent_messages = collections.deque(maxlen=RECENT_MESSAGES_MAXLEN)
        self.prev_turn = -1
        self.consecutive_stalls = 0
        self.last_action_zero_turn = False
        self._inv_sig = None
        self._inv_items_cache = None

    def reset(self) -> None:
        self.floors.clear()
        self.pos_history.clear()
        self.current_floor_key = (0, 1)
        self._cached_floor_key = None
        self._cached_floor = None
        self.stair_graph.clear()
        self.level_exits.clear()
        self.kv.clear()
        self.recent_messages.clear()
        self.prev_turn = -1
        self.consecutive_stalls = 0
        self.last_action_zero_turn = False
        self._inv_sig = None
        self._inv_items_cache = None
        get_mem_aux(self).reset()

    def get_floor(
        self,
        dnum: int,
        dlvl: int,
        shape: tuple[int, int] = (CANONICAL_GRID_HEIGHT, CANONICAL_GRID_WIDTH),
    ) -> FloorMemory:
        key = (int(dnum), int(dlvl))
        floor = self.floors.get(key)
        if floor is None:
            floor = _make_floor_with_shape(int(shape[0]), int(shape[1]))
            self.floors[key] = floor
        return floor

    @property
    def current_floor(self) -> FloorMemory:
        if (
            self._cached_floor is not None
            and self._cached_floor_key == self.current_floor_key
        ):
            return self._cached_floor
        floor = self.get_floor(*self.current_floor_key)
        self._cached_floor_key = self.current_floor_key
        self._cached_floor = floor
        return floor

    @property
    def visited(self) -> np.ndarray:
        return self.current_floor.visited

    @property
    def visit_count(self) -> np.ndarray:
        return self.current_floor.visit_count

    @property
    def remembered_chars(self) -> np.ndarray:
        return self.current_floor.remembered_chars

    @property
    def remembered_glyphs(self) -> np.ndarray:
        return self.current_floor.remembered_glyphs

    @property
    def remembered_colors(self) -> np.ndarray:
        return self.current_floor.remembered_colors

    @property
    def door_mask(self) -> np.ndarray:
        return self.current_floor.door_mask

    @property
    def passable_mask(self) -> np.ndarray:
        return self.current_floor.passable_mask

    @property
    def safe_passable_mask(self) -> np.ndarray:
        return self.current_floor.safe_passable_mask

    def copy_passable_mask(self) -> np.ndarray:
        return self.current_floor.copy_passable_mask()

    def copy_safe_passable_mask(self) -> np.ndarray:
        return self.current_floor.copy_safe_passable_mask()

    @property
    def locked_doors(self) -> set[Coord]:
        return self.current_floor.locked_doors

    @property
    def shop_tiles(self) -> set[Coord]:
        return self.current_floor.shop_tiles

    @property
    def searched_counts(self) -> np.ndarray:
        return self.current_floor.searched_counts

    @property
    def remembered_obj_glyphs(self) -> np.ndarray:
        return self.current_floor.remembered_obj_glyphs

    @property
    def remembered_trap_glyphs(self) -> np.ndarray:
        return self.current_floor.remembered_trap_glyphs

    @property
    def is_oscillating(self) -> bool:
        if len(self.pos_history) < OSCILLATION_WINDOW:
            return False
        tail = list(self.pos_history)[-OSCILLATION_WINDOW:]
        first_floor = (tail[0][0], tail[0][1])
        if any((fc[0], fc[1]) != first_floor for fc in tail):
            return False
        unique_tiles = {(fc[2], fc[3]) for fc in tail}
        return len(unique_tiles) <= OSCILLATION_MAX_UNIQUE_TILES

    def _update_grid_on_floor(
        self,
        floor: FloorMemory,
        g_arr: np.ndarray,
        c_arr: np.ndarray,
        col_arr: np.ndarray,
        sy: int,
        sx: int,
        is_on_down: bool,
        use_rust: bool,
    ) -> None:
        gh, gw = g_arr.shape
        fh, fw = floor.visited.shape
        sdg = int(_STAIRS_DOWN_GLYPH) if _STAIRS_DOWN_GLYPH > 0 else None

        if fh == gh and fw == gw:
            if use_rust and lox_core is not None:
                lox_core.fast_update_floor_memory(
                    g_arr,
                    c_arr,
                    col_arr,
                    _FLOOR_GLYPH_FLAGS_LUT,
                    floor.remembered_chars,
                    floor.remembered_glyphs,
                    floor.remembered_colors,
                    floor.door_mask,
                    floor.remembered_obj_glyphs,
                    floor.remembered_trap_glyphs,
                    floor._passable_mask,
                    floor._safe_passable_mask,
                    sy,
                    sx,
                    is_on_down,
                    sdg,
                )
            else:
                update_floor_memory_python(
                    g_arr,
                    c_arr,
                    col_arr,
                    floor.remembered_chars,
                    floor.remembered_glyphs,
                    floor.remembered_colors,
                    floor.door_mask,
                    floor.remembered_obj_glyphs,
                    floor.remembered_trap_glyphs,
                    floor._passable_mask,
                    floor._safe_passable_mask,
                    sy,
                    sx,
                    is_on_down,
                    sdg,
                )
            clear_stale_occupied_glyphs(
                g_arr,
                floor.remembered_chars,
                floor.remembered_glyphs,
                floor.door_mask,
                floor.remembered_trap_glyphs,
                floor._passable_mask,
                floor._safe_passable_mask,
                sy,
                sx,
                is_on_down,
            )
            floor._passable_dirty = False
            return

        # Sub-buffer sync when floor already had larger dimensions in one/both axes
        rc = np.ascontiguousarray(floor.remembered_chars[:gh, :gw], dtype=np.uint8)
        rg = np.ascontiguousarray(floor.remembered_glyphs[:gh, :gw], dtype=np.int16)
        rcol = np.ascontiguousarray(floor.remembered_colors[:gh, :gw], dtype=np.uint8)
        dm = np.ascontiguousarray(floor.door_mask[:gh, :gw], dtype=np.bool_)
        ro = np.ascontiguousarray(floor.remembered_obj_glyphs[:gh, :gw], dtype=np.int32)
        rt = np.ascontiguousarray(
            floor.remembered_trap_glyphs[:gh, :gw], dtype=np.int32
        )
        pm = np.ascontiguousarray(floor._passable_mask[:gh, :gw], dtype=np.bool_)
        spm = np.ascontiguousarray(floor._safe_passable_mask[:gh, :gw], dtype=np.bool_)

        if use_rust and lox_core is not None:
            lox_core.fast_update_floor_memory(
                g_arr,
                c_arr,
                col_arr,
                _FLOOR_GLYPH_FLAGS_LUT,
                rc,
                rg,
                rcol,
                dm,
                ro,
                rt,
                pm,
                spm,
                sy,
                sx,
                is_on_down,
                sdg,
            )
        else:
            update_floor_memory_python(
                g_arr,
                c_arr,
                col_arr,
                rc,
                rg,
                rcol,
                dm,
                ro,
                rt,
                pm,
                spm,
                sy,
                sx,
                is_on_down,
                sdg,
            )
        clear_stale_occupied_glyphs(g_arr, rc, rg, dm, rt, pm, spm, sy, sx, is_on_down)
        floor.remembered_chars[:gh, :gw] = rc
        floor.remembered_glyphs[:gh, :gw] = rg
        floor.remembered_colors[:gh, :gw] = rcol
        floor.door_mask[:gh, :gw] = dm
        floor.remembered_obj_glyphs[:gh, :gw] = ro
        floor.remembered_trap_glyphs[:gh, :gw] = rt
        floor._passable_mask[:gh, :gw] = pm
        floor._safe_passable_mask[:gh, :gw] = spm
        floor._passable_dirty = True

    def update(
        self,
        state: Any,
        action_name: str = "",
        messages: list[str] | None = None,
    ) -> None:
        aux = get_mem_aux(self)
        is_followup = aux.last_auto_state is state
        aux.last_auto_state = None

        dnum = _require_int_attr(state, "dungeon_num")
        dlvl = _require_int_attr(state, "level_num")
        sy = _require_int_attr(state, "y")
        sx = _require_int_attr(state, "x")

        chars_raw = getattr(state, "chars", None)
        glyphs_raw = getattr(state, "glyphs", None)
        colors_raw = getattr(state, "colors", None)

        has_grids = chars_raw is not None and glyphs_raw is not None
        g_arr: np.ndarray | None = None
        c_arr: np.ndarray | None = None
        col_arr: np.ndarray | None = None
        if has_grids:
            c_np = np.asarray(chars_raw)
            g_np = np.asarray(glyphs_raw)
            if c_np.ndim != 2 or g_np.ndim != 2 or c_np.shape != g_np.shape:
                raise GridShapeError(
                    f"WorldMemory.update() grid shape mismatch: chars={c_np.shape}, glyphs={g_np.shape}"
                )
            gh, gw = int(c_np.shape[0]), int(c_np.shape[1])
            g_arr = np.ascontiguousarray(g_np, dtype=np.int16)
            c_arr = np.ascontiguousarray(c_np, dtype=np.uint8)
            if colors_raw is not None:
                col_np = np.asarray(colors_raw)
                if col_np.ndim != 2 or col_np.shape != (gh, gw):
                    raise GridShapeError(
                        f"WorldMemory.update() colors shape mismatch: {col_np.shape} != {(gh, gw)}"
                    )
                col_arr = np.ascontiguousarray(col_np, dtype=np.uint8)
            else:
                col_arr = np.zeros((gh, gw), dtype=np.uint8)
        else:
            gh, gw = 0, 0

        fkey: FloorKey = (dnum, dlvl)
        prev_pos = self.pos_history[-1] if self.pos_history else None
        floor_shape = (
            (gh, gw)
            if (gh > 0 and gw > 0)
            else (
                CANONICAL_GRID_HEIGHT,
                CANONICAL_GRID_WIDTH,
            )
        )
        floor = self.get_floor(dnum, dlvl, shape=floor_shape)
        self.current_floor_key = fkey
        self._cached_floor_key = fkey
        self._cached_floor = floor
        if gh > 0 and gw > 0:
            floor.ensure_shape(gh, gw)

        raw_turn = getattr(state, "turn", None)
        if raw_turn is not None and not isinstance(raw_turn, bool):
            curr_turn = int(raw_turn)
        else:
            curr_turn = self.prev_turn

        if not is_followup:
            if self.prev_turn >= 0 and curr_turn >= 0:
                aux.last_turn_delta = curr_turn - self.prev_turn
                if curr_turn == self.prev_turn:
                    self.last_action_zero_turn = True
                    self.consecutive_stalls += 1
                else:
                    self.last_action_zero_turn = False
                    self.consecutive_stalls = 0
            else:
                aux.last_turn_delta = 0
                self.last_action_zero_turn = False
                self.consecutive_stalls = 0
            self.prev_turn = curr_turn

        if messages is not None:
            if is_followup and aux.auto_msgs_added > 0:
                for _ in range(min(aux.auto_msgs_added, len(self.recent_messages))):
                    self.recent_messages.pop()
                aux.auto_msgs_added = 0
            msg_list = [str(m) for m in messages if str(m)]
        elif not is_followup:
            raw_msg = getattr(state, "message", None)
            msg_s = str(raw_msg) if raw_msg is not None else ""
            msg_list = [msg_s] if msg_s else []
        else:
            raw_msg = getattr(state, "message", None)
            msg_s = str(raw_msg) if raw_msg is not None else ""
            msg_list = [msg_s] if msg_s else []

        if not is_followup or messages is not None:
            for m in msg_list:
                self.recent_messages.append((curr_turn, dlvl, m))

        joined_msgs = " | ".join(msg_list).lower()

        # Stair graph linking with involuntary-drop protection
        is_involuntary = any(kw in joined_msgs for kw in INVOLUNTARY_DROP_KEYWORDS)
        if is_followup:
            if is_involuntary and aux.auto_stair_edge is not None:
                src_fc, dst_fc = aux.auto_stair_edge
                if self.stair_graph.get(src_fc) == dst_fc:
                    del self.stair_graph[src_fc]
                if self.stair_graph.get(dst_fc) == src_fc:
                    del self.stair_graph[dst_fc]
                aux.auto_stair_edge = None
        elif prev_pos is not None and (prev_pos[0], prev_pos[1]) != fkey:
            prev_dnum, prev_dlvl, prev_y, prev_x = prev_pos
            prev_exits = self.level_exits.get((prev_dnum, prev_dlvl), {})
            valid_transition = (not is_involuntary) and (
                ((prev_y, prev_x) in prev_exits) or (abs(dlvl - prev_dlvl) <= 1)
            )
            if valid_transition:
                src_fc = (prev_dnum, prev_dlvl, prev_y, prev_x)
                dst_fc = (dnum, dlvl, sy, sx)
                self.stair_graph[src_fc] = dst_fc
                self.stair_graph[dst_fc] = src_fc
                aux.auto_stair_edge = (src_fc, dst_fc)
            else:
                aux.auto_stair_edge = None
        else:
            aux.auto_stair_edge = None

        fh_eff, fw_eff = floor.visited.shape
        bound_h = gh if (gh > 0 and gw > 0) else fh_eff
        bound_w = gw if (gh > 0 and gw > 0) else fw_eff

        if not is_followup:
            if (gh > 0 and gw > 0 or not has_grids) and (
                0 <= sy < bound_h and 0 <= sx < bound_w
            ):
                floor.visited[sy, sx] = True
                floor.visit_count[sy, sx] += 1
            self.pos_history.append((dnum, dlvl, sy, sx))

        if action_name == "SEARCH" and bound_h > 0 and bound_w > 0:
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    ny, nx = sy + dy, sx + dx
                    if 0 <= ny < bound_h and 0 <= nx < bound_w:
                        floor.searched_counts[ny, nx] += 1

        if (
            gh > 0
            and gw > 0
            and g_arr is not None
            and c_arr is not None
            and col_arr is not None
        ):
            if floor.locked_doors:
                floor.locked_doors = {
                    (dy, dx)
                    for (dy, dx) in floor.locked_doors
                    if 0 <= dy < gh and 0 <= dx < gw
                }

            is_on_down = bool(getattr(state, "is_on_stairs_down", False))
            use_rust = bool(_HAS_RUST_FLOOR_MEM and lox_core is not None)
            self._update_grid_on_floor(
                floor, g_arr, c_arr, col_arr, sy, sx, is_on_down, use_rust
            )

            exits_dict = self.level_exits.setdefault(fkey, {})
            if use_rust and lox_core is not None:
                exits = lox_core.fast_extract_exits(g_arr, _IS_EXIT_CMAP_LUT)
            else:
                exits = extract_exits_python(g_arr)
            for ey, ex, eg in exits:
                exits_dict[(int(ey), int(ex))] = int(eg)
            if is_on_down and _STAIRS_DOWN_GLYPH > 0 and 0 <= sy < gh and 0 <= sx < gw:
                exits_dict[(sy, sx)] = int(_STAIRS_DOWN_GLYPH)

            # Clear stale remembered_obj_glyphs when hero tile reports empty/picked-up
            if (
                0 <= sy < gh
                and 0 <= sx < gw
                and any(phrase in joined_msgs for phrase in _EMPTY_ROOM_CLEAR_PHRASES)
            ):
                cur_g = int(g_arr[sy, sx])
                is_vis_obj = 0 <= cur_g < _MAX_GLYPH and bool(_IS_OBJECT_LUT[cur_g])
                if not is_vis_obj:
                    floor.remembered_obj_glyphs[sy, sx] = 0

            # Flood-fill shop interior tiles on shop greeting / unpaid / sale messages
            if joined_msgs and RE_SHOP_MSG.search(joined_msgs):
                flood_fill_shop_tiles(
                    floor.shop_tiles,
                    floor.remembered_chars,
                    floor.door_mask,
                    sy,
                    sx,
                    gh,
                    gw,
                )


__all__ = ["FloorMemory", "WorldMemory"]
