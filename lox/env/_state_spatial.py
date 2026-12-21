"""Spatial grid queries, branch names, trap/frontier masks, and terrain helpers."""

from __future__ import annotations

from typing import Any

import numpy as np

from lox.env.contracts import Coord
from lox.env.types import (
    _HAS_RUST_FLOOR_MEM,
    _IS_CLOSED_DOOR_GLYPH_LUT,
    _IS_TRAP_LUT,
    _MAX_GLYPH,
    lox_core,
)

BRANCH_BY_DNUM: dict[int, str] = {
    0: "doom",
    1: "gehennom",
    2: "mines",
    3: "quest",
    4: "sokoban",
    5: "ludios",
    6: "vlad",
    7: "planes",
}

HUNGER_NAMES: dict[int, str] = {
    0: "Satiated",
    1: "Not Hungry",
    2: "Hungry",
    3: "Weak",
    4: "Fainting",
    5: "Fainted",
    6: "Starved",
}

ENCUMBRANCE_NAMES: dict[int, str] = {
    0: "Unencumbered",
    1: "Burdened",
    2: "Stressed",
    3: "Strained",
    4: "Overtaxed",
    5: "Overloaded",
}


def find_glyph_positions(
    glyphs: np.ndarray,
    lut: np.ndarray,
    fallback_glyphs: np.ndarray | None = None,
) -> list[Coord]:
    """Returns `[(y, x), ...]` where `glyphs` (or matching-shape `fallback_glyphs`) matches `lut`."""
    h, w = glyphs.shape
    if h == 0 or w == 0:
        return []
    in_lut = (glyphs >= 0) & (glyphs < _MAX_GLYPH)
    g_safe = np.where(in_lut, glyphs, 0)
    mask = in_lut & lut[g_safe]
    if fallback_glyphs is not None and fallback_glyphs.shape == (h, w):
        fb_in = (fallback_glyphs >= 0) & (fallback_glyphs < _MAX_GLYPH)
        fb_safe = np.where(fb_in, fallback_glyphs, 0)
        mask = mask | (fb_in & lut[fb_safe])
    ys, xs = np.nonzero(mask)
    return [(int(y), int(x)) for y, x in zip(ys, xs)]


def compute_trap_mask(glyphs: np.ndarray, mem: Any) -> np.ndarray:
    """Computes `bool[H, W]` trap mask via Rust `fast_trap_mask` or Python parity fallback."""
    h, w = glyphs.shape
    if h == 0 or w == 0:
        return np.zeros((h, w), dtype=np.bool_)

    g_arr = np.ascontiguousarray(glyphs, dtype=np.int16)
    rt_arr: np.ndarray
    if mem is not None and mem.remembered_trap_glyphs.shape == (h, w):
        rt_arr = np.ascontiguousarray(mem.remembered_trap_glyphs, dtype=np.int32)
    elif mem is not None and (
        mem.remembered_trap_glyphs.shape[0] >= h
        and mem.remembered_trap_glyphs.shape[1] >= w
    ):
        rt_arr = np.ascontiguousarray(
            mem.remembered_trap_glyphs[:h, :w], dtype=np.int32
        )
    else:
        rt_arr = np.zeros((h, w), dtype=np.int32)

    if _HAS_RUST_FLOOR_MEM and lox_core is not None:
        return lox_core.fast_trap_mask(rt_arr, g_arr, _IS_TRAP_LUT)

    in_lut = (g_arr >= 0) & (g_arr < _MAX_GLYPH)
    g_safe = np.where(in_lut, g_arr, 0)
    return (rt_arr > 0) | (in_lut & _IS_TRAP_LUT[g_safe])


def compute_unexplored_frontier_mask(
    glyphs: np.ndarray,
    mem: Any,
    passable_mask: np.ndarray,
    include_doors: bool = True,
) -> np.ndarray:
    """
    Computes `bool[H, W]` mask of passable tiles bordering unseen tiles (or real closed doors
    when `include_doors=True`, never firing on spellbooks `'+'`).
    """
    pm = np.ascontiguousarray(passable_mask, dtype=np.bool_)
    h, w = pm.shape
    if h == 0 or w == 0:
        return np.zeros((h, w), dtype=np.bool_)

    if mem is not None and mem.visited.shape == (h, w):
        vis = np.ascontiguousarray(mem.visited, dtype=np.bool_)
        rchars = np.ascontiguousarray(mem.remembered_chars, dtype=np.uint8)
        rg = mem.remembered_glyphs
    elif mem is not None and mem.visited.shape[0] >= h and mem.visited.shape[1] >= w:
        vis = np.ascontiguousarray(mem.visited[:h, :w], dtype=np.bool_)
        rchars = np.ascontiguousarray(mem.remembered_chars[:h, :w], dtype=np.uint8)
        rg = mem.remembered_glyphs[:h, :w]
    else:
        vis = np.zeros((h, w), dtype=np.bool_)
        rchars = np.zeros((h, w), dtype=np.uint8)
        rg = None

    g_slice = glyphs[:h, :w] if glyphs.shape[0] >= h and glyphs.shape[1] >= w else None
    closed_door = np.zeros((h, w), dtype=np.bool_)
    if g_slice is not None and g_slice.shape == (h, w):
        g_in = (g_slice >= 0) & (g_slice < _MAX_GLYPH)
        g_safe = np.where(g_in, g_slice, 0)
        closed_door |= g_in & _IS_CLOSED_DOOR_GLYPH_LUT[g_safe]
    if rg is not None and rg.shape == (h, w):
        rg_in = (rg >= 0) & (rg < _MAX_GLYPH)
        rg_safe = np.where(rg_in, rg, 0)
        closed_door |= rg_in & _IS_CLOSED_DOOR_GLYPH_LUT[rg_safe]
    closed_door = np.ascontiguousarray(closed_door, dtype=np.bool_)

    if _HAS_RUST_FLOOR_MEM and lox_core is not None:
        return lox_core.fast_unexplored_frontier_mask(
            vis, pm, rchars, bool(include_doors), closed_door
        )

    unseen = (rchars == 0) | (rchars == ord(" "))
    if include_doors:
        border = unseen | closed_door
    else:
        border = unseen
    padded = np.pad(border, 1, mode="constant", constant_values=False)
    adj_border = (
        padded[:-2, 1:-1]
        | padded[2:, 1:-1]
        | padded[1:-1, :-2]
        | padded[1:-1, 2:]
        | padded[:-2, :-2]
        | padded[:-2, 2:]
        | padded[2:, :-2]
        | padded[2:, 2:]
    )
    return pm & adj_border
