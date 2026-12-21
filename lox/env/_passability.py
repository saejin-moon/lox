"""Single-source-of-truth passability math, floor-memory update parity, and shop flood-fill."""

from __future__ import annotations

import collections
import re
from dataclasses import dataclass
from typing import Any
from weakref import WeakKeyDictionary

import numpy as np

from lox.env.contracts import PASSABLE_CHARS_BYTES, S_STONE_GLYPH, Coord, FloorCoord
from lox.env.types import (
    _FLOOR_GLYPH_FLAGS_LUT,
    _IS_EXIT_CMAP_LUT,
    _IS_HAZARD_CMAP_LUT,
    _IS_MONSTER_LUT,
    _IS_OBJECT_LUT,
    _IS_PASSABLE_CMAP_LUT,
    _MAX_GLYPH,
)

_F_CMAP = 1 << 0
_F_DOORWAY = 1 << 4
_F_OBJECT = 1 << 5
_F_MONSTER = 1 << 6
_F_TRAP = 1 << 7
_F_PASSABLE = 1 << 8
_F_HAZARD = 1 << 9

_PASSABLE_CHAR_LUT = np.zeros(256, dtype=np.bool_)
for _b in PASSABLE_CHARS_BYTES:
    _PASSABLE_CHAR_LUT[_b] = True

RE_SHOP_MSG = re.compile(
    r"welcome to .*(?:store|shop|emporium|bazaar|mart|delicatessen|boutique|salon|parlor|stand|armor|weapon|general|lighting)"
    r"|for sale|unpaid|will you pay|shoplifters",
    re.IGNORECASE,
)


@dataclass
class MemAuxState:
    """Internal per-`WorldMemory` bookkeeping kept outside `memory.pyi` surface."""

    last_turn_delta: int = 0
    suppress_auto_update: bool = False
    last_auto_state: Any = None
    auto_msgs_added: int = 0
    auto_stair_edge: tuple[FloorCoord, FloorCoord] | None = None

    def reset(self) -> None:
        self.last_turn_delta = 0
        self.suppress_auto_update = False
        self.last_auto_state = None
        self.auto_msgs_added = 0
        self.auto_stair_edge = None


_MEM_AUX_MAP: WeakKeyDictionary[Any, MemAuxState] = WeakKeyDictionary()


def get_mem_aux(mem: Any) -> MemAuxState:
    """Returns or creates internal bookkeeping state for `mem`."""
    aux = _MEM_AUX_MAP.get(mem)
    if aux is None:
        aux = MemAuxState()
        _MEM_AUX_MAP[mem] = aux
    return aux


def auto_update_mem_from_init(mem: Any, state: Any) -> None:
    """Runs initial `WorldMemory.update()` from `GameState.__init__` unless suppressed."""
    aux = get_mem_aux(mem)
    if aux.suppress_auto_update:
        return
    aux.last_auto_state = None
    aux.auto_msgs_added = 0
    aux.auto_stair_edge = None
    before_msg_len = len(mem.recent_messages)
    mem.update(state, action_name="", messages=None)
    aux.auto_msgs_added = max(0, len(mem.recent_messages) - before_msg_len)
    aux.last_auto_state = state


def compute_passability_masks(
    remembered_chars: np.ndarray,
    remembered_glyphs: np.ndarray,
    remembered_trap_glyphs: np.ndarray | None = None,
    *,
    sy: int = -1,
    sx: int = -1,
    is_on_stairs_down: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Single-source-of-truth passability and safe-passability derivation (SPEC §3.1).
    Shared by `FloorMemory._recompute_passability()` and standalone `GameState`.
    """
    rc = np.asarray(remembered_chars, dtype=np.uint8)
    rg = np.asarray(remembered_glyphs)
    h, w = rc.shape
    if h == 0 or w == 0:
        return np.zeros((h, w), dtype=np.bool_), np.zeros((h, w), dtype=np.bool_)

    has_rg = (rg > 0) & (rg < _MAX_GLYPH) & (rg != S_STONE_GLYPH)
    safe_rg = np.where(has_rg, rg, 0)

    char_passable = _PASSABLE_CHAR_LUT[rc]
    passable = np.where(has_rg, _IS_PASSABLE_CMAP_LUT[safe_rg], char_passable)
    hazard = np.where(has_rg, _IS_HAZARD_CMAP_LUT[safe_rg], False)

    if is_on_stairs_down and 0 <= sy < h and 0 <= sx < w:
        passable[sy, sx] = True
        hazard[sy, sx] = False

    if remembered_trap_glyphs is not None:
        safe = passable & (~hazard) & (remembered_trap_glyphs == 0)
    else:
        safe = passable & (~hazard)
    return passable, safe


def update_floor_memory_python(
    glyphs: np.ndarray,
    chars: np.ndarray,
    colors: np.ndarray,
    remembered_chars: np.ndarray,
    remembered_glyphs: np.ndarray,
    remembered_colors: np.ndarray,
    door_mask: np.ndarray,
    remembered_obj_glyphs: np.ndarray,
    remembered_trap_glyphs: np.ndarray,
    passable_mask: np.ndarray,
    safe_passable_mask: np.ndarray,
    sy: int,
    sx: int,
    is_on_stairs_down: bool,
    stairs_down_glyph: int | None = None,
) -> None:
    """Bit-identical vectorized Python mirror of `lox_core.fast_update_floor_memory`."""
    h, w = glyphs.shape
    if h == 0 or w == 0:
        return

    in_lut = (glyphs >= 0) & (glyphs < _MAX_GLYPH)
    g_safe = np.where(in_lut, glyphs, 0)
    flags = np.where(in_lut, _FLOOR_GLYPH_FLAGS_LUT[g_safe], np.uint16(0))

    is_cmap = (flags & _F_CMAP) != 0
    is_obj = (flags & _F_OBJECT) != 0
    is_mon = (flags & _F_MONSTER) != 0

    is_hero = np.zeros((h, w), dtype=np.bool_)
    if 0 <= sy < h and 0 <= sx < w:
        is_hero[sy, sx] = True

    is_occ = (~is_cmap) & (is_obj | is_mon | is_hero)
    is_zero_rg = (~is_cmap) & (~is_occ) & (remembered_glyphs == 0)

    if np.any(is_cmap):
        valid_ch = is_cmap & (chars != 0) & (chars != ord(" "))
        remembered_chars[valid_ch] = chars[valid_ch]
        remembered_glyphs[is_cmap] = glyphs[is_cmap]
        remembered_colors[is_cmap] = colors[is_cmap]
        door_mask[is_cmap] = (flags[is_cmap] & _F_DOORWAY) != 0
        remembered_obj_glyphs[is_cmap] = 0
        is_trap_cmap = is_cmap & ((flags & _F_TRAP) != 0)
        remembered_trap_glyphs[is_cmap] = 0
        if np.any(is_trap_cmap):
            remembered_trap_glyphs[is_trap_cmap] = glyphs[is_trap_cmap].astype(np.int32)
        pm_c = (flags[is_cmap] & _F_PASSABLE) != 0
        passable_mask[is_cmap] = pm_c
        safe_passable_mask[is_cmap] = pm_c & ((flags[is_cmap] & _F_HAZARD) == 0)

    if np.any(is_occ):
        occ_blank = is_occ & ((remembered_chars == 0) | (remembered_chars == ord("+")))
        occ_stone = is_occ & (~occ_blank) & (remembered_glyphs == S_STONE_GLYPH)

        if np.any(occ_blank):
            clear_rg = occ_blank & (
                (remembered_glyphs == S_STONE_GLYPH)
                | ((remembered_glyphs > 0) & door_mask)
            )
            remembered_chars[occ_blank] = ord(".")
            passable_mask[occ_blank] = True
            safe_passable_mask[occ_blank] = remembered_trap_glyphs[occ_blank] == 0
            remembered_glyphs[clear_rg] = 0

        if np.any(occ_stone):
            remembered_glyphs[occ_stone] = 0
            pm_s = _PASSABLE_CHAR_LUT[remembered_chars[occ_stone]]
            passable_mask[occ_stone] = pm_s
            safe_passable_mask[occ_stone] = pm_s & (
                remembered_trap_glyphs[occ_stone] == 0
            )

        occ_obj = is_occ & is_obj
        if np.any(occ_obj):
            remembered_obj_glyphs[occ_obj] = glyphs[occ_obj].astype(np.int32)

    if np.any(is_zero_rg):
        pm_z = _PASSABLE_CHAR_LUT[remembered_chars[is_zero_rg]]
        passable_mask[is_zero_rg] = pm_z
        safe_passable_mask[is_zero_rg] = pm_z & (
            remembered_trap_glyphs[is_zero_rg] == 0
        )

    if is_on_stairs_down and 0 <= sy < h and 0 <= sx < w:
        remembered_chars[sy, sx] = ord(">")
        if stairs_down_glyph is not None and stairs_down_glyph > 0:
            remembered_glyphs[sy, sx] = stairs_down_glyph
        door_mask[sy, sx] = False
        passable_mask[sy, sx] = True
        safe_passable_mask[sy, sx] = remembered_trap_glyphs[sy, sx] == 0


def clear_stale_occupied_glyphs(
    glyphs: np.ndarray,
    remembered_chars: np.ndarray,
    remembered_glyphs: np.ndarray,
    door_mask: np.ndarray,
    remembered_trap_glyphs: np.ndarray,
    passable_mask: np.ndarray,
    safe_passable_mask: np.ndarray,
    sy: int,
    sx: int,
    is_on_stairs_down: bool,
) -> None:
    """
    Enforces SPEC §3.1(2)-(3) on occupied tiles and `S_STONE_GLYPH` (2359) fallback
    with minimal array allocations on the hot path.
    """
    h, w = glyphs.shape
    if h == 0 or w == 0:
        return

    # Fast hero-tile check for S_STONE_GLYPH / doorway glyph
    if (not is_on_stairs_down) and 0 <= sy < h and 0 <= sx < w:
        hrg = int(remembered_glyphs[sy, sx])
        if hrg == S_STONE_GLYPH or (
            0 < hrg < _MAX_GLYPH and not bool(_IS_PASSABLE_CMAP_LUT[hrg])
        ):
            if remembered_chars[sy, sx] in (0, ord("+")):
                remembered_chars[sy, sx] = ord(".")
            remembered_glyphs[sy, sx] = 0
            door_mask[sy, sx] = False
            pm_h = bool(_PASSABLE_CHAR_LUT[remembered_chars[sy, sx]])
            passable_mask[sy, sx] = pm_h
            safe_passable_mask[sy, sx] = pm_h and (remembered_trap_glyphs[sy, sx] == 0)

    # Check if any occupied tile has remembered_chars == '.' with a stale impassable glyph
    g_clip = np.clip(glyphs, 0, _MAX_GLYPH - 1)
    occ = (
        (glyphs >= 0)
        & (glyphs < _MAX_GLYPH)
        & (_IS_OBJECT_LUT[g_clip] | _IS_MONSTER_LUT[g_clip])
    )
    if np.any(occ):
        rg_clip = np.clip(remembered_glyphs, 0, _MAX_GLYPH - 1)
        stale_occ = (
            occ
            & (remembered_glyphs > 0)
            & (remembered_glyphs < _MAX_GLYPH)
            & ((remembered_glyphs == S_STONE_GLYPH) | (~_IS_PASSABLE_CMAP_LUT[rg_clip]))
            & (remembered_chars == ord("."))
        )
        if np.any(stale_occ):
            remembered_glyphs[stale_occ] = 0
            door_mask[stale_occ] = False
            passable_mask[stale_occ] = True
            safe_passable_mask[stale_occ] = remembered_trap_glyphs[stale_occ] == 0

    # Ensure SPEC §3.1(3) char-fallback parity where remembered_glyphs == S_STONE_GLYPH and rc != 0 / ' '
    stone_pass = (remembered_glyphs == S_STONE_GLYPH) & _PASSABLE_CHAR_LUT[
        remembered_chars
    ]
    if np.any(stone_pass):
        passable_mask[stone_pass] = True
        safe_passable_mask[stone_pass] = remembered_trap_glyphs[stone_pass] == 0


def extract_exits_python(glyphs: np.ndarray) -> list[tuple[int, int, int]]:
    """Python parity fallback for `lox_core.fast_extract_exits`."""
    in_lut = (glyphs >= 0) & (glyphs < _MAX_GLYPH)
    g_safe = np.where(in_lut, glyphs, 0)
    mask = in_lut & _IS_EXIT_CMAP_LUT[g_safe]
    ys, xs = np.nonzero(mask)
    return [(int(y), int(x), int(glyphs[y, x])) for y, x in zip(ys, xs)]


def flood_fill_shop_tiles(
    shop_tiles: set[Coord],
    remembered_chars: np.ndarray,
    door_mask: np.ndarray,
    sy: int,
    sx: int,
    gh: int,
    gw: int,
) -> None:
    """
    Records `(sy, sx)` and flood-fills contiguous 4-connected interior `.` room tiles
    bounded by walls, doors, corridors, or unseen tiles within `(gh, gw)`.
    """
    if not (0 <= sy < gh and 0 <= sx < gw):
        return
    shop_tiles.add((sy, sx))
    if int(remembered_chars[sy, sx]) != ord(".") or bool(door_mask[sy, sx]):
        return

    q: collections.deque[Coord] = collections.deque([(sy, sx)])
    seen: set[Coord] = {(sy, sx)}
    while q:
        cy, cx = q.popleft()
        for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            ny, nx = cy + dy, cx + dx
            if not (0 <= ny < gh and 0 <= nx < gw):
                continue
            pos = (ny, nx)
            if pos in seen:
                continue
            if int(remembered_chars[ny, nx]) == ord(".") and not bool(
                door_mask[ny, nx]
            ):
                seen.add(pos)
                shop_tiles.add(pos)
                q.append(pos)
