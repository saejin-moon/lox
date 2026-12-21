"""Stage 1A Blind Example-Based Test (EBT) Gate for Phase 1 `lox/env/` redesign.

Covers every ratified contract, boundary condition, error variant, and regression
invariant in `SPEC.md` using only `SPEC.md`, `lox/env/contracts.py`, `.pyi` stubs,
and untouched sibling modules.

All `lox.*` imports are intentionally deferred inside functions/fixtures so that
collection, ruff, and pyright succeed cleanly in Stage 1 before the 5 target
implementation modules exist.
"""

from __future__ import annotations

import logging
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest
from nle import nethack as _nle_nh

nh: Any = _nle_nh

if TYPE_CHECKING:
    from lox.env.harness import NetHackHarness
    from lox.env.state import GameState


# ---------------------------------------------------------------------------
# Helpers for deterministic synthetic observations & glyph lookup
# ---------------------------------------------------------------------------


def _find_cmap_glyph(explanation: str) -> int:
    """Locate a cmap glyph by NLE symdef explanation."""
    for g in range(nh.MAX_GLYPH):
        if nh.glyph_is_cmap(g):
            cid = nh.glyph_to_cmap(g)
            sd = nh.symdef.from_idx(cid)
            if sd.explanation == explanation:
                return int(g)
    raise AssertionError(f"Missing cmap glyph for {explanation!r}")


def _find_cmap_glyph_substr(substr: str) -> int:
    """Locate a cmap glyph whose explanation contains `substr`."""
    for g in range(nh.MAX_GLYPH):
        if nh.glyph_is_cmap(g):
            cid = nh.glyph_to_cmap(g)
            sd = nh.symdef.from_idx(cid)
            if substr in sd.explanation:
                return int(g)
    raise AssertionError(f"Missing cmap glyph matching {substr!r}")


def _find_first_trap_glyph() -> int:
    """Locate a trap cmap glyph via NLE."""
    for g in range(nh.MAX_GLYPH):
        if nh.glyph_is_trap(g):
            return int(g)
    raise AssertionError("No trap glyph found in NLE")


def _find_boulder_glyph() -> int:
    """Locate the NLE object glyph for a boulder."""
    for g in range(nh.MAX_GLYPH):
        if nh.glyph_is_object(g):
            oid = nh.glyph_to_obj(g)
            oc = nh.objclass(oid)
            if nh.OBJ_NAME(oc) == "boulder":
                return int(g)
    raise AssertionError("No boulder glyph found in NLE")


def _find_first_non_boulder_object_glyph() -> int:
    """Locate a regular non-boulder object glyph via NLE."""
    for g in range(nh.MAX_GLYPH):
        if (
            nh.glyph_is_object(g)
            and not nh.glyph_is_body(g)
            and not nh.glyph_is_statue(g)
        ):
            oid = nh.glyph_to_obj(g)
            oc = nh.objclass(oid)
            if nh.OBJ_NAME(oc) != "boulder":
                return int(g)
    raise AssertionError("No regular object glyph found in NLE")


def _find_monster_glyph(name: str) -> int:
    """Locate the monster glyph for `name` via NLE permonst."""
    mon_off = int(getattr(nh, "GLYPH_MON_OFF", 0))
    for mid in range(nh.NUMMONS):
        pm = nh.permonst(mid)
        if (pm.mname or "").lower() == name.lower():
            return mon_off + mid
    raise AssertionError(f"Missing monster {name!r}")


def _encode_ascii_row(text: str, width: int) -> np.ndarray:
    """Encode an ASCII string into a zero-padded uint8 buffer of length `width`."""
    arr = np.zeros(width, dtype=np.uint8)
    raw = text.encode("latin-1", errors="replace")[:width]
    if raw:
        arr[: len(raw)] = np.frombuffer(raw, dtype=np.uint8)
    return arr


def _make_raw_obs(
    height: int = 21,
    width: int = 79,
    *,
    y: int = 10,
    x: int = 20,
    depth: int = 1,
    dungeon_num: int = 0,
    level_num: int = 1,
    turn: int = 1,
    message: str = "",
    internal: list[int] | None = None,
    program_state: list[int] | None = None,
    tty_rows: list[str] | None = None,
    inv_items: list[tuple[str, str, int, int]] | None = None,
    screen_descriptions: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Build a valid synthetic NLE observation dict for arbitrary `(height, width)`."""
    from lox.env.contracts import S_STONE_GLYPH

    glyphs = np.full((height, width), S_STONE_GLYPH, dtype=np.int16)
    chars = np.full((height, width), ord(" "), dtype=np.uint8)
    colors = np.zeros((height, width), dtype=np.uint8)
    specials = np.zeros((height, width), dtype=np.uint8)

    blstats = np.zeros(27, dtype=np.int64)
    blstats[0] = x
    blstats[1] = y
    blstats[10] = 14
    blstats[11] = 14
    blstats[12] = depth
    blstats[20] = turn
    blstats[23] = dungeon_num
    blstats[24] = level_num

    inv_glyphs = np.zeros(55, dtype=np.int16)
    inv_strs = np.zeros((55, 80), dtype=np.uint8)
    inv_letters = np.zeros(55, dtype=np.uint8)
    inv_oclasses = np.zeros(55, dtype=np.uint8)
    if inv_items:
        for idx, (letter, desc, glyph, oclass) in enumerate(inv_items[:55]):
            inv_letters[idx] = ord(letter[0])
            inv_strs[idx] = _encode_ascii_row(desc, 80)
            inv_glyphs[idx] = glyph
            inv_oclasses[idx] = oclass

    obs: dict[str, np.ndarray] = {
        "glyphs": glyphs,
        "chars": chars,
        "colors": colors,
        "specials": specials,
        "blstats": blstats,
        "message": _encode_ascii_row(message, 256),
        "inv_glyphs": inv_glyphs,
        "inv_strs": inv_strs,
        "inv_letters": inv_letters,
        "inv_oclasses": inv_oclasses,
    }
    if internal is not None:
        arr = np.zeros(9, dtype=np.int32)
        arr[: len(internal)] = internal[:9]
        obs["internal"] = arr
    if program_state is not None:
        arr = np.zeros(6, dtype=np.int32)
        arr[: len(program_state)] = program_state[:6]
        obs["program_state"] = arr
    if tty_rows is not None:
        tty = np.full((24, 80), ord(" "), dtype=np.uint8)
        for r_idx, row_str in enumerate(tty_rows[:24]):
            raw = row_str.encode("latin-1", errors="replace")[:80]
            if raw:
                tty[r_idx, : len(raw)] = np.frombuffer(raw, dtype=np.uint8)
        obs["tty_chars"] = tty
        obs["tty_colors"] = np.zeros((24, 80), dtype=np.int8)
        obs["tty_cursor"] = np.array([0, 0], dtype=np.uint8)
    if screen_descriptions is not None:
        obs["screen_descriptions"] = screen_descriptions
    return obs


# ---------------------------------------------------------------------------
# 1. Passability & Read-Only Views (SPEC §3.1)
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_passable_chars_bytes_exact_set_and_wall_door_exclusion() -> None:
    """PASSABLE_CHARS_BYTES matches the exact 8-char fallback set vs walls/doors."""
    from lox.env.contracts import PASSABLE_CHARS, PASSABLE_CHARS_BYTES, S_STONE_GLYPH
    from lox.env.memory import FloorMemory

    expected_chars = (".", "#", ">", "<", "_", "{", "\\", "^")
    assert PASSABLE_CHARS == expected_chars
    assert PASSABLE_CHARS_BYTES == frozenset(ord(c) for c in expected_chars)

    fm = FloorMemory()
    fm.ensure_shape(21, 79)
    for idx, ch in enumerate(expected_chars):
        fm.remembered_chars[2, idx] = ord(ch)
        fm.remembered_glyphs[2, idx] = 0
    for idx, ch in enumerate(("+", "-", "|", " ", "0", "\x00")):
        fm.remembered_chars[3, idx] = ord(ch)
        fm.remembered_glyphs[3, idx] = S_STONE_GLYPH
    fm._passable_dirty = True

    pmask = fm.passable_mask
    smask = fm.safe_passable_mask
    for idx in range(len(expected_chars)):
        assert bool(pmask[2, idx]) is True
        assert bool(smask[2, idx]) is True
    for idx in range(6):
        assert bool(pmask[3, idx]) is False
        assert bool(smask[3, idx]) is False


@pytest.mark.unit
def test_stone_and_closed_door_stale_glyph_clearing_on_occupied_tiles() -> None:
    """S_STONE_GLYPH (2359) and closed-door glyphs clear when occupied by hero/obj/mon."""
    from lox.env.contracts import S_STONE_GLYPH
    from lox.env.memory import WorldMemory
    from lox.env.state import GameState

    closed_door_g = _find_cmap_glyph("closed door")
    obj_g = _find_first_non_boulder_object_glyph()
    mon_g = _find_monster_glyph("grid bug")
    hero_g = _find_monster_glyph("valkyrie")

    mem = WorldMemory()
    floor = mem.get_floor(0, 1, shape=(21, 79))

    # Tile (5, 5): stale closed door '+' overwritten by visible object
    floor.remembered_chars[5, 5] = ord("+")
    floor.remembered_glyphs[5, 5] = closed_door_g
    # Tile (5, 6): stale S_STONE_GLYPH on empty char 0 overwritten by visible monster
    floor.remembered_chars[5, 6] = 0
    floor.remembered_glyphs[5, 6] = S_STONE_GLYPH
    # Tile (5, 7): already remembered corridor '#' with stale S_STONE_GLYPH, hero stands here
    floor.remembered_chars[5, 7] = ord("#")
    floor.remembered_glyphs[5, 7] = S_STONE_GLYPH

    obs = _make_raw_obs(y=5, x=7, dungeon_num=0, level_num=1)
    obs["glyphs"][5, 5] = obj_g
    obs["chars"][5, 5] = ord(")")
    obs["glyphs"][5, 6] = mon_g
    obs["chars"][5, 6] = ord("x")
    obs["glyphs"][5, 7] = hero_g
    obs["chars"][5, 7] = ord("@")

    state = GameState(obs, mem=mem)
    assert mem.remembered_chars[5, 5] == ord(".")
    assert mem.remembered_glyphs[5, 5] == 0
    assert bool(mem.passable_mask[5, 5]) is True

    assert mem.remembered_chars[5, 6] == ord(".")
    assert mem.remembered_glyphs[5, 6] == 0
    assert bool(mem.passable_mask[5, 6]) is True

    assert mem.remembered_chars[5, 7] == ord("#")
    assert mem.remembered_glyphs[5, 7] == 0
    assert bool(mem.passable_mask[5, 7]) is True
    assert state.pos == (5, 7)


@pytest.mark.unit
def test_floor_memory_passable_views_readonly_and_copies_writable() -> None:
    """FloorMemory.passable_mask/safe_passable_mask return read-only views; copy_* are writable."""
    from lox.env.memory import FloorMemory

    fm = FloorMemory()
    fm.ensure_shape(21, 79)
    fm.remembered_chars[4, 4] = ord(".")
    fm._passable_dirty = True

    pm = fm.passable_mask
    spm = fm.safe_passable_mask
    assert pm.flags.writeable is False
    assert spm.flags.writeable is False
    with pytest.raises(ValueError):
        pm[4, 4] = False
    with pytest.raises(ValueError):
        spm[4, 4] = False

    cp = fm.copy_passable_mask()
    csp = fm.copy_safe_passable_mask()
    assert cp.flags.writeable is True
    assert csp.flags.writeable is True
    cp[4, 4] = False
    csp[4, 4] = False
    assert bool(fm.passable_mask[4, 4]) is True
    assert bool(fm.safe_passable_mask[4, 4]) is True


@pytest.mark.unit
def test_gamestate_standalone_safe_passable_mask_glyph_bounds_safety() -> None:
    """Detached GameState (mem=None) handles negative and >= _MAX_GLYPH glyphs safely."""
    from lox.env.contracts import S_STONE_GLYPH
    from lox.env.state import GameState
    from lox.env.types import _MAX_GLYPH

    water_g = _find_cmap_glyph_substr("water")
    trap_g = _find_first_trap_glyph()
    wall_g = _find_cmap_glyph("wall")

    obs = _make_raw_obs(y=10, x=10)
    # Negative and >= _MAX_GLYPH glyphs must fall back to PASSABLE_CHARS_BYTES safely
    obs["glyphs"][1, 1] = -1
    obs["chars"][1, 1] = ord(".")
    obs["glyphs"][1, 2] = -250
    obs["chars"][1, 2] = ord("-")
    obs["glyphs"][1, 3] = _MAX_GLYPH
    obs["chars"][1, 3] = ord("#")
    obs["glyphs"][1, 4] = _MAX_GLYPH + 1000
    obs["chars"][1, 4] = ord("|")
    obs["glyphs"][1, 5] = S_STONE_GLYPH
    obs["chars"][1, 5] = ord(".")
    obs["glyphs"][1, 6] = water_g
    obs["chars"][1, 6] = ord("}")
    obs["glyphs"][1, 7] = trap_g
    obs["chars"][1, 7] = ord("^")
    obs["glyphs"][1, 8] = wall_g
    obs["chars"][1, 8] = ord("-")

    gs = GameState(obs)
    # Detach mem to exercise standalone GameState passable_mask / safe_passable_mask
    gs.mem = None  # type: ignore[assignment]

    pm = gs.passable_mask
    spm = gs.safe_passable_mask

    assert bool(pm[1, 1]) is True and bool(spm[1, 1]) is True
    assert bool(pm[1, 2]) is False and bool(spm[1, 2]) is False
    assert bool(pm[1, 3]) is True and bool(spm[1, 3]) is True
    assert bool(pm[1, 4]) is False and bool(spm[1, 4]) is False
    assert bool(pm[1, 5]) is True and bool(spm[1, 5]) is True
    assert bool(spm[1, 6]) is False
    assert bool(pm[1, 7]) is True and bool(spm[1, 7]) is False
    assert bool(pm[1, 8]) is False and bool(spm[1, 8]) is False


# ---------------------------------------------------------------------------
# 2. Zero Silent Swallowing & Bounds (SPEC §3.2, §4, §6)
# ---------------------------------------------------------------------------


@pytest.mark.unit
@pytest.mark.parametrize(
    "bad_attrs",
    [
        {"level_num": 1, "y": 5, "x": 5},  # missing dungeon_num
        {"dungeon_num": 0, "y": 5, "x": 5},  # missing level_num
        {"dungeon_num": 0, "level_num": 1, "x": 5},  # missing y
        {"dungeon_num": 0, "level_num": 1, "y": 5},  # missing x
        {"dungeon_num": None, "level_num": 1, "y": 5, "x": 5},
        {"dungeon_num": 0, "level_num": "bad", "y": 5, "x": 5},
    ],
)
def test_world_memory_update_raises_memory_update_error_on_bad_attrs(
    bad_attrs: dict[str, Any],
) -> None:
    """WorldMemory.update() fails fast with MemoryUpdateError on missing/invalid coords."""
    from lox.env.contracts import MemoryUpdateError
    from lox.env.memory import WorldMemory

    mem = WorldMemory()
    bad_state = SimpleNamespace(
        chars=np.full((21, 79), ord(" "), dtype=np.uint8),
        glyphs=np.zeros((21, 79), dtype=np.int16),
        colors=np.zeros((21, 79), dtype=np.uint8),
        **bad_attrs,
    )
    with pytest.raises(MemoryUpdateError):
        mem.update(bad_state)


@pytest.mark.unit
def test_world_memory_update_raises_grid_shape_error_on_mismatch() -> None:
    """WorldMemory.update() raises GridShapeError on chars/glyphs shape mismatch."""
    from lox.env.contracts import GridShapeError
    from lox.env.memory import WorldMemory

    mem = WorldMemory()
    bad_state = SimpleNamespace(
        dungeon_num=0,
        level_num=1,
        y=5,
        x=5,
        turn=1,
        chars=np.full((21, 79), ord("."), dtype=np.uint8),
        glyphs=np.zeros((21, 78), dtype=np.int16),
        colors=np.zeros((21, 79), dtype=np.uint8),
    )
    with pytest.raises(GridShapeError):
        mem.update(bad_state)


@pytest.mark.unit
def test_world_memory_update_dynamic_shapes_30x90_and_0x0() -> None:
    """WorldMemory.update() dynamically resizes FloorMemory for (30, 90) and (0, 0) grids."""
    from lox.env.memory import WorldMemory
    from lox.env.state import GameState

    floor_g = _find_cmap_glyph("floor of a room")

    # (30, 90) non-canonical grid with hero outside 21x79 at (25, 85)
    obs_big = _make_raw_obs(height=30, width=90, y=25, x=85, dungeon_num=0, level_num=1)
    obs_big["chars"][25, 84] = ord(".")
    obs_big["glyphs"][25, 84] = floor_g

    mem = WorldMemory()
    floor = mem.get_floor(0, 1)
    floor.locked_doors.add((25, 84))  # valid in 30x90
    floor.locked_doors.add((30, 90))  # OOB in 30x90 -> pruned
    mem.update(GameState(obs_big, mem=mem))

    assert mem.remembered_chars.shape == (30, 90)
    assert mem.passable_mask.shape == (30, 90)
    assert bool(mem.visited[25, 85]) is True
    assert bool(mem.passable_mask[25, 84]) is True
    assert (25, 84) in mem.locked_doors
    assert (30, 90) not in mem.locked_doors

    # (0, 0) empty grid must not raise IndexError
    mem_empty = WorldMemory()
    empty_state = SimpleNamespace(
        dungeon_num=0,
        level_num=1,
        y=0,
        x=0,
        turn=1,
        chars=np.zeros((0, 0), dtype=np.uint8),
        glyphs=np.zeros((0, 0), dtype=np.int16),
        colors=np.zeros((0, 0), dtype=np.uint8),
        message="",
        is_on_stairs_down=False,
    )
    mem_empty.update(empty_state)
    assert mem_empty.current_floor.visited.shape == (
        21,
        79,
    ) or mem_empty.current_floor.visited.shape == (0, 0)


@pytest.mark.unit
def test_gamestate_spatial_queries_bounds_and_non_canonical_shapes() -> None:
    """GameState spatial methods handle negative/OOB coords and non-canonical (30, 90) / (0, 0)."""
    from lox.env.state import GameState

    trap_g = _find_first_trap_glyph()
    water_g = _find_cmap_glyph_substr("water")
    lava_g = _find_cmap_glyph("molten lava")
    ice_g = _find_cmap_glyph("ice")
    bars_g = _find_cmap_glyph("iron bars")
    boulder_g = _find_boulder_glyph()

    desc_grid = np.zeros((30, 90, 80), dtype=np.uint8)
    desc_grid[25, 85] = _encode_ascii_row("a molten lava moat", 80)

    obs = _make_raw_obs(
        height=30,
        width=90,
        y=22,
        x=80,
        screen_descriptions=desc_grid,
    )
    obs["chars"][25, 80] = ord("^")
    obs["glyphs"][25, 80] = trap_g
    obs["chars"][25, 81] = ord("}")
    obs["glyphs"][25, 81] = water_g
    obs["chars"][25, 82] = ord("}")
    obs["glyphs"][25, 82] = lava_g
    obs["chars"][25, 83] = ord(".")
    obs["glyphs"][25, 83] = ice_g
    obs["chars"][25, 84] = ord("#")
    obs["glyphs"][25, 84] = bars_g
    obs["chars"][25, 86] = ord("`")
    obs["glyphs"][25, 86] = boulder_g
    obs["chars"][25, 85] = ord("}")
    obs["glyphs"][25, 85] = lava_g

    gs = GameState(obs)

    # Queries beyond (21, 79) but inside (30, 90) must work
    assert gs.char_at(25, 80) == "^"
    assert gs.glyph_at(25, 80) == trap_g
    assert gs.is_trap(25, 80) is True
    assert gs.trap_at(25, 80) is not None
    assert isinstance(gs.terrain_at(25, 85), str) and gs.terrain_at(25, 85) != ""
    assert gs.is_water(25, 81) is True
    assert gs.is_lava(25, 82) is True
    assert gs.is_ice(25, 83) is True
    assert gs.is_iron_bars(25, 84) is True
    assert gs.is_boulder(25, 86) is True
    assert "lava" in gs.description_at(25, 85).lower()

    # Negative and >= (30, 90) OOB queries must return safe defaults
    for oy, ox in ((-1, 0), (0, -1), (-5, -5), (30, 0), (0, 90), (21, 90), (30, 79)):
        assert gs.char_at(oy, ox) == " "
        assert gs.glyph_at(oy, ox) == nh.NO_GLYPH
        assert isinstance(gs.terrain_at(oy, ox), str)
        assert gs.trap_at(oy, ox) is None
        assert gs.is_trap(oy, ox) is False
        assert gs.is_water(oy, ox) is False
        assert gs.is_lava(oy, ox) is False
        assert gs.is_ice(oy, ox) is False
        assert gs.is_iron_bars(oy, ox) is False
        assert gs.is_boulder(oy, ox) is False
        assert gs.description_at(oy, ox) == ""

    # (0, 0) grid safety
    obs_zero = _make_raw_obs(height=0, width=0, y=0, x=0)
    gs_zero = GameState(obs_zero)
    assert gs_zero.char_at(0, 0) == " "
    assert gs_zero.glyph_at(0, 0) == nh.NO_GLYPH
    assert gs_zero.trap_at(0, 0) is None
    assert gs_zero.is_trap(0, 0) is False
    assert gs_zero.is_water(0, 0) is False
    assert gs_zero.is_lava(0, 0) is False
    assert gs_zero.is_ice(0, 0) is False
    assert gs_zero.is_iron_bars(0, 0) is False
    assert gs_zero.is_boulder(0, 0) is False
    assert gs_zero.description_at(0, 0) == ""
    assert gs_zero.adjacent_closed_doors() == []


@pytest.mark.unit
def test_grid_utils_empty_shape_errors_costs_and_adjacent_impassable() -> None:
    """grid_utils enforces (0,0), GridShapeError, cost barriers, and adjacent impassable A*."""
    from lox.env.contracts import (
        MAX_PATH_GRID_DIM,
        UNREACHABLE_FLOAT_DIST,
        GridShapeError,
    )
    from lox.env.grid_utils import (
        astar_next_step,
        bfs_distance_grid,
        multi_source_bfs_distance_grid,
        weighted_dijkstra_grid,
    )

    # (0, 0) grids
    empty_b = np.zeros((0, 0), dtype=bool)
    empty_f = np.zeros((0, 0), dtype=np.float32)
    assert bfs_distance_grid(empty_b, 0, 0).shape == (0, 0)
    assert multi_source_bfs_distance_grid(empty_b, [(0, 0)]).shape == (0, 0)
    assert weighted_dijkstra_grid(empty_f, 0, 0).shape == (0, 0)
    assert astar_next_step(empty_b, 0, 0, 0, 0) == (0, 0)

    # Non-2D arrays -> GridShapeError
    for bad in (np.ones(5, dtype=bool), np.ones((2, 2, 2), dtype=bool)):
        with pytest.raises(GridShapeError):
            bfs_distance_grid(bad, 0, 0)
        with pytest.raises(GridShapeError):
            astar_next_step(bad, 0, 0, 1, 1)
        with pytest.raises(GridShapeError):
            multi_source_bfs_distance_grid(bad, [(0, 0)])
        with pytest.raises(GridShapeError):
            weighted_dijkstra_grid(bad.astype(np.float32), 0, 0)

    # no_diag shape mismatch -> GridShapeError
    g5 = np.ones((5, 5), dtype=bool)
    bad_nd = np.zeros((4, 5), dtype=bool)
    with pytest.raises(GridShapeError):
        bfs_distance_grid(g5, 0, 0, no_diag=bad_nd)
    with pytest.raises(GridShapeError):
        astar_next_step(g5, 0, 0, 4, 4, no_diag=bad_nd)
    with pytest.raises(GridShapeError):
        multi_source_bfs_distance_grid(g5, [(0, 0)], no_diag=bad_nd)
    with pytest.raises(GridShapeError):
        weighted_dijkstra_grid(np.ones((5, 5), dtype=np.float32), 0, 0, no_diag=bad_nd)

    # H/W > MAX_PATH_GRID_DIM -> GridShapeError
    for big_shape in ((MAX_PATH_GRID_DIM + 1, 1), (1, MAX_PATH_GRID_DIM + 1)):
        big_b = np.empty(big_shape, dtype=bool)
        big_f = np.empty(big_shape, dtype=np.float32)
        with pytest.raises(GridShapeError):
            bfs_distance_grid(big_b, 0, 0)
        with pytest.raises(GridShapeError):
            astar_next_step(big_b, 0, 0, 0, 0)
        with pytest.raises(GridShapeError):
            multi_source_bfs_distance_grid(big_b, [(0, 0)])
        with pytest.raises(GridShapeError):
            weighted_dijkstra_grid(big_f, 0, 0)

    # weighted_dijkstra_grid: NaN / Inf / -Inf / 0.0 / negative cost tiles are impassable
    costs = np.ones((5, 5), dtype=np.float32)
    costs[:, 2] = np.array([0.0, -1.5, np.nan, np.inf, -np.inf], dtype=np.float32)
    dist = weighted_dijkstra_grid(costs, 2, 0, allow_diagonal=True)
    for r in range(5):
        assert float(dist[r, 2]) == pytest.approx(UNREACHABLE_FLOAT_DIST)
        assert float(dist[r, 3]) == pytest.approx(UNREACHABLE_FLOAT_DIST)
    assert float(dist[2, 1]) == pytest.approx(1.0)

    # Already adjacent to an impassable target -> (0, 0)
    adj_grid = np.ones((3, 3), dtype=bool)
    adj_grid[1, 2] = False
    assert astar_next_step(adj_grid, 1, 1, 1, 2) == (0, 0)


@pytest.mark.unit
def test_grid_utils_non_import_error_propagation_all_four_functions(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Unexpected non-ImportError from lox_core logs a warning and re-raises on all 4 functions."""
    from lox.env import grid_utils

    class _FailingCore:
        def fast_bfs_distance_grid(self, *args: Any, **kwargs: Any) -> Any:
            raise RuntimeError("injected bfs failure")

        def fast_astar_next_step(self, *args: Any, **kwargs: Any) -> Any:
            raise RuntimeError("injected astar failure")

        def fast_multi_source_bfs_distance_grid(self, *args: Any, **kwargs: Any) -> Any:
            raise RuntimeError("injected msbfs failure")

        def fast_weighted_dijkstra_grid(self, *args: Any, **kwargs: Any) -> Any:
            raise RuntimeError("injected dijkstra failure")

    monkeypatch.setattr(grid_utils, "HAS_RUST_CORE", True)
    monkeypatch.setattr(grid_utils, "lox_core", _FailingCore())

    g = np.ones((5, 5), dtype=bool)
    c = np.ones((5, 5), dtype=np.float32)

    with caplog.at_level(logging.WARNING):
        with pytest.raises(RuntimeError, match="injected bfs failure"):
            grid_utils.bfs_distance_grid(g, 2, 2)
        with pytest.raises(RuntimeError, match="injected astar failure"):
            grid_utils.astar_next_step(g, 2, 2, 4, 4)
        with pytest.raises(RuntimeError, match="injected msbfs failure"):
            grid_utils.multi_source_bfs_distance_grid(g, [(2, 2)])
        with pytest.raises(RuntimeError, match="injected dijkstra failure"):
            grid_utils.weighted_dijkstra_grid(c, 2, 2)

    warnings = [rec for rec in caplog.records if rec.levelno >= logging.WARNING]
    assert len(warnings) >= 4


@pytest.mark.unit
def test_grid_utils_rust_vs_fallback_and_non_contiguous_views(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Rust and Python/Numba fallback match bit-for-bit on sliced non-contiguous views."""
    from lox.env import grid_utils

    if not grid_utils.HAS_RUST_CORE:
        pytest.skip("lox_core not compiled in environment")

    rng_a = np.random.default_rng(1337)
    base_b = rng_a.random((20, 20)) > 0.25
    base_b[2, 2] = True
    base_b[8, 8] = True
    passable_view = base_b[::2, ::2]  # non-contiguous 10x10 view
    no_diag_view = (rng_a.random((20, 20)) > 0.8)[::2, ::2]

    base_c = rng_a.uniform(0.5, 4.0, size=(20, 20)).astype(np.float32)
    base_c[0, 3] = 0.0
    base_c[2, 4] = np.nan
    cost_view = base_c[::2, ::2]

    rust_bfs = grid_utils.bfs_distance_grid(passable_view, 1, 1, no_diag=no_diag_view)
    rust_ms = grid_utils.multi_source_bfs_distance_grid(
        passable_view, [(1, 1), (4, 4)], no_diag=no_diag_view
    )
    rust_dijk = grid_utils.weighted_dijkstra_grid(cost_view, 1, 1, no_diag=no_diag_view)
    rust_astar = grid_utils.astar_next_step(
        passable_view, 1, 1, 4, 4, no_diag=no_diag_view
    )

    monkeypatch.setattr(grid_utils, "HAS_RUST_CORE", False)
    monkeypatch.setattr(grid_utils, "lox_core", None)

    py_bfs = grid_utils.bfs_distance_grid(passable_view, 1, 1, no_diag=no_diag_view)
    py_ms = grid_utils.multi_source_bfs_distance_grid(
        passable_view, [(1, 1), (4, 4)], no_diag=no_diag_view
    )
    py_dijk = grid_utils.weighted_dijkstra_grid(cost_view, 1, 1, no_diag=no_diag_view)
    py_astar = grid_utils.astar_next_step(
        passable_view, 1, 1, 4, 4, no_diag=no_diag_view
    )

    assert np.array_equal(rust_bfs, py_bfs)
    assert np.array_equal(rust_ms, py_ms)
    assert np.allclose(rust_dijk, py_dijk, atol=1e-6, equal_nan=True)
    assert rust_astar == py_astar


# ---------------------------------------------------------------------------
# 3. Prompt / Menu / Sequence State Machine & StepInfo (SPEC §3.3)
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_more_banner_precedence_over_internal_yn_collision() -> None:
    """--More-- banner strictly beats internal[1] (in_yn) with or without tty_chars."""
    from lox.env.state import GameState

    # Case 1: tty_chars present with --More-- on row 0 AND internal[1]=1, internal[3]=1
    obs_tty = _make_raw_obs(
        message="What do you want to eat? [f or ?*]",
        internal=[1, 1, 0, 1, 0, 0, 0, 900, 0],
        program_state=[0, 0, 0, 0, 0, 0],
        tty_rows=["You feel hungry. --More--"],
    )
    gs_tty = GameState(obs_tty)
    assert gs_tty.waiting_for_space is True
    assert gs_tty.is_in_yn is False
    assert gs_tty.in_yn_prompt is False
    assert gs_tty.in_getobj_prompt is False
    assert gs_tty.in_getdir_prompt is False
    assert gs_tty.in_menu is False
    assert gs_tty.in_pager is False

    # Case 2: tty_chars absent (lean_obs), message has --More-- AND internal[1]=1, internal[3]=1
    obs_msg = _make_raw_obs(
        message="Really attack? [yn] --More--",
        internal=[1, 1, 0, 1, 0, 0, 0, 900, 0],
        program_state=[0, 0, 0, 0, 0, 0],
        tty_rows=None,
    )
    gs_msg = GameState(obs_msg)
    assert gs_msg.waiting_for_space is True
    assert gs_msg.is_in_yn is False
    assert gs_msg.in_yn_prompt is False
    assert gs_msg.in_menu is False


@pytest.mark.unit
def test_prompt_menu_pager_count_and_echoed_yn_classification() -> None:
    """Verify mutual prompt dispatch order, menu/pager, count prompt, and echoed yn suppression."""
    from lox.env.state import GameState

    # Menu / Pager (waiting_for_space=1, no --More-- on row 0, tty_chars present)
    gs_menu = GameState(
        _make_raw_obs(
            internal=[1, 0, 0, 1, 0, 0, 0, 900, 0],
            program_state=[0, 0, 0, 0, 0, 0],
            tty_rows=["Pick up what?", " a - a dagger", " (1 of 1)"],
        )
    )
    assert gs_menu.in_menu is True
    assert gs_menu.in_pager is True
    assert gs_menu.in_count_prompt is False

    # getobj prompt beats getdir/yn when internal[1]=1
    gs_getobj = GameState(
        _make_raw_obs(
            message="What do you want to quaff? [a or ?*]",
            internal=[1, 1, 0, 0, 0, 0, 0, 900, 0],
            program_state=[0, 0, 0, 0, 0, 0],
        )
    )
    assert gs_getobj.is_in_yn is True
    assert gs_getobj.in_getobj_prompt is True
    assert gs_getobj.in_getdir_prompt is False
    assert gs_getobj.in_yn_prompt is False

    # getdir prompt
    gs_getdir = GameState(
        _make_raw_obs(
            message="In what direction?",
            internal=[1, 1, 0, 0, 0, 0, 0, 900, 0],
            program_state=[0, 0, 0, 0, 0, 0],
        )
    )
    assert gs_getdir.in_getobj_prompt is False
    assert gs_getdir.in_getdir_prompt is True
    assert gs_getdir.in_yn_prompt is False

    # yn prompt with internal[1]=1
    gs_yn = GameState(
        _make_raw_obs(
            message="Really attack the shopkeeper? [yn]",
            internal=[1, 1, 0, 0, 0, 0, 0, 900, 0],
            program_state=[0, 0, 0, 0, 0, 0],
        )
    )
    assert gs_yn.in_getobj_prompt is False
    assert gs_yn.in_getdir_prompt is False
    assert gs_yn.in_yn_prompt is True

    # Fallback yn prompt without internal: active vs echoed ') n' / '] y' / ') q'
    gs_fb_active = GameState(
        _make_raw_obs(
            message="Eat it? [ynq]",
            internal=None,
            program_state=[0, 0, 0, 1, 0, 1],
        )
    )
    assert gs_fb_active.in_yn_prompt is True

    for echoed in (
        "Eat it? [ynq] n",
        "Eat it? [ynq] y",
        "Eat it? [ynq] q",
        "Really attack? (yn) n",
        "Really attack? (yn) y",
        "Really attack? (yn) q",
    ):
        gs_echo = GameState(
            _make_raw_obs(
                message=echoed,
                internal=None,
                program_state=[0, 0, 0, 1, 0, 1],
            )
        )
        assert gs_echo.in_yn_prompt is False, f"Echoed yn not suppressed: {echoed!r}"

    # getlin / text prompt
    gs_getlin = GameState(
        _make_raw_obs(
            message="Call a potion: ",
            internal=[1, 0, 1, 0, 0, 0, 0, 900, 0],
            program_state=[0, 0, 1, 0, 0, 0],
        )
    )
    assert gs_getlin.is_in_getlin is True
    assert gs_getlin.in_text_prompt is True
    assert gs_getlin.in_count_prompt is False

    # count prompt: moveloop=True, no yn/getlin/space, count message
    gs_count = GameState(
        _make_raw_obs(
            message="Count: 5",
            internal=[1, 0, 0, 0, 0, 0, 0, 900, 0],
            program_state=[0, 0, 0, 1, 0, 1],
        )
    )
    assert gs_count.in_count_prompt is True


@pytest.mark.gym
def test_seq_aborted_mid_sequence_and_done_stepinfo_keys() -> None:
    """Invalid multi-byte seq(ZAP, E) aborts with seq_aborted=True; done step returns all StepInfo keys."""
    from lox.env.actions import Action, seq
    from lox.env.contracts import StepInfo
    from lox.env.harness import NetHackHarness

    expected_keys = set(StepInfo.__annotations__.keys())

    h = NetHackHarness(max_steps=50, auto_dismiss_more=True)
    try:
        st0 = h.reset(seed=42)
        start_pos = st0.pos
        bytes_before = len(h.action_bytes)

        # val-hum-law-fem on seed 42 has no wands; ZAP fails immediately at byte 0
        st1, done1, info1 = h.step(seq(Action.ZAP, Action.E))
        assert done1 is False
        assert info1["seq_aborted"] is True
        assert st1.pos == start_pos
        # Second byte (Action.E) was NOT sent after abort
        assert len(h.action_bytes) == bytes_before + 1

        # Exhaust max_steps and then call step() when already done == True
        while not h.done:
            _, _, _ = h.step(Action.WAIT)
        assert h.done is True

        st_done, done_after, info_done = h.step(Action.WAIT)
        assert done_after is True
        assert st_done is not None
        assert expected_keys.issubset(set(info_done.keys()))
        assert info_done["action_name"] == "DONE"
    finally:
        h.close()


@pytest.mark.gym
def test_mid_seq_more_dismissal_and_settle_precedence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Mid-seq --More-- auto-dismisses without seq_aborted and --More-- beats internal[1] in _settle_prompts."""
    from lox.env.actions import Action, seq
    from lox.env.harness import ASCII_SPACE, NetHackHarness

    sent_bytes: list[int] = []
    injected_more = {"active": False, "armed": False}

    h = NetHackHarness(max_steps=50, auto_dismiss_more=True)
    try:
        h.reset(seed=42)
        real_nh = h.nh
        int_idx = h.obs_idx_map["internal"]
        msg_idx = h.obs_idx_map["message"]
        ps_idx = h.obs_idx_map["program_state"]

        class _MoreProxy:
            def __getattr__(self, name: str) -> Any:
                return getattr(real_nh, name)

            def step(self, b: int) -> tuple[tuple[np.ndarray, ...], Any]:
                sent_bytes.append(int(b))
                obs, end = real_nh.step(b)
                obs_list = list(obs)
                if injected_more["armed"] and int(b) == int(Action.WAIT.value):
                    injected_more["armed"] = False
                    injected_more["active"] = True
                    internal_arr = obs_list[int_idx].copy()
                    internal_arr[1] = 1  # NLE collision!
                    internal_arr[3] = 1  # waiting_for_space
                    obs_list[int_idx] = internal_arr
                    ps_arr = obs_list[ps_idx].copy()
                    ps_arr[3] = 0
                    obs_list[ps_idx] = ps_arr
                    obs_list[msg_idx] = _encode_ascii_row(
                        "You hear a noise. --More--", 256
                    )
                elif injected_more["active"] and int(b) == ASCII_SPACE:
                    injected_more["active"] = False
                return tuple(obs_list), end

        monkeypatch.setattr(h, "nh", _MoreProxy())
        injected_more["armed"] = True

        st, done, info = h.step(seq(Action.WAIT, Action.N))
        assert done is False
        assert info["seq_aborted"] is False
        assert h.prompt_aborts == 0
        # Byte 0 (WAIT) -> injected --More-- (+ internal[1]=1) -> ASCII_SPACE -> Byte 1 (N)
        assert sent_bytes == [int(Action.WAIT.value), ASCII_SPACE, int(Action.N.value)]
        assert st is not None
    finally:
        h.close()


@pytest.mark.gym
def test_zero_turn_stall_termination_and_max_steps_truncation() -> None:
    """Zero-turn stall fires at max_zero_turn_stalls; max_steps truncation fires cleanly."""
    from lox.env.actions import Action
    from lox.env.harness import NetHackHarness

    # Zero-turn stall boundary at max_zero_turn_stalls=5
    h_stall = NetHackHarness(
        max_steps=500, max_zero_turn_stalls=5, auto_dismiss_more=True
    )
    try:
        h_stall.reset(seed=42)
        for i in range(4):
            _, done, info = h_stall.step(Action.ESC)
            assert done is False, f"Stalled early at step {i + 1}"
            assert info["stalled_zero_turn"] is False
        _, done_final, info_final = h_stall.step(Action.ESC)
        assert done_final is True
        assert info_final["stalled_zero_turn"] is True
        assert info_final["truncated"] is False
    finally:
        h_stall.close()

    # Max-steps truncation boundary at max_steps=3
    h_trunc = NetHackHarness(
        max_steps=3, max_zero_turn_stalls=100, auto_dismiss_more=True
    )
    try:
        h_trunc.reset(seed=42)
        for _ in range(2):
            _, done, info = h_trunc.step(Action.WAIT)
            assert done is False
            assert info["truncated"] is False
        _, done_t, info_t = h_trunc.step(Action.WAIT)
        assert done_t is True
        assert info_t["truncated"] is True
        assert info_t["stalled_zero_turn"] is False
    finally:
        h_trunc.close()


# ---------------------------------------------------------------------------
# 4. Replay Parity, replay_steps, xlogfile, shop_tiles, Planes, Checkpoints
# ---------------------------------------------------------------------------


@pytest.mark.gym
def test_replay_steps_and_replay_bytes_exact_mem_parity_with_live() -> None:
    """replay_steps and replay_bytes(..., exact_mem=True) match live step() 1-to-1."""
    from lox.env.actions import Action, seq
    from lox.env.harness import NetHackHarness

    actions = [
        Action.E,
        Action.SEARCH,
        seq(Action.ZAP, Action.E),  # aborts mid-seq
        Action.S,
        Action.PICKUP,
        seq(Action.INVENTORY, Action.ESC),  # menu / prompt sequence
        Action.W,
        Action.WAIT,
        Action.N,
        Action.SEARCH,
    ]

    h_live = NetHackHarness(
        max_steps=50, allow_menu_linger=True, auto_dismiss_more=True
    )
    try:
        h_live.reset(seed=42)
        live_state: GameState | None = None
        mid_step = 5
        mid_snapshot: dict[str, Any] = {}

        for idx, act in enumerate(actions, start=1):
            live_state, done, _ = h_live.step(act)
            if idx == mid_step:
                mid_snapshot = {
                    "step_count": h_live.step_count,
                    "offsets": list(h_live.step_byte_offsets),
                    "glyphs": live_state.glyphs.copy(),
                    "visited": live_state.mem.visited.copy(),
                    "visit_count": live_state.mem.visit_count.copy(),
                    "pos_history": list(live_state.mem.pos_history),
                }
            if done:
                break

        assert live_state is not None
        recorded = bytes(h_live.action_bytes)
        offsets = list(h_live.step_byte_offsets)
        live_msg = h_live.extract_raw_message(h_live.last_raw_tuple)
        live_obs_keys = list(h_live.obs_keys)
        live_idx_map = dict(h_live.obs_idx_map)
        live_step_count = h_live.step_count

        # Full replay_steps parity
        h_rep = NetHackHarness(
            max_steps=50, allow_menu_linger=True, auto_dismiss_more=True
        )
        try:
            rep_state = h_rep.replay_steps(
                42, recorded, offsets, exact_mem=True, settle_prompts=False
            )
            assert h_rep.step_count == live_step_count
            assert list(h_rep.step_byte_offsets) == offsets
            assert list(h_rep.obs_keys) == live_obs_keys
            assert dict(h_rep.obs_idx_map) == live_idx_map
            assert h_rep.extract_raw_message(h_rep.last_raw_tuple) == live_msg
            assert np.array_equal(rep_state.glyphs, live_state.glyphs)
            assert np.array_equal(rep_state.chars, live_state.chars)
            assert np.array_equal(rep_state.blstats, live_state.blstats)
            assert np.array_equal(rep_state.inv_strs, live_state.inv_strs)
            assert np.array_equal(
                rep_state.mem.remembered_chars, live_state.mem.remembered_chars
            )
            assert np.array_equal(
                rep_state.mem.remembered_glyphs, live_state.mem.remembered_glyphs
            )
            assert np.array_equal(
                rep_state.mem.remembered_obj_glyphs,
                live_state.mem.remembered_obj_glyphs,
            )
            assert np.array_equal(
                rep_state.mem.remembered_trap_glyphs,
                live_state.mem.remembered_trap_glyphs,
            )
            assert np.array_equal(rep_state.mem.visited, live_state.mem.visited)
            assert np.array_equal(rep_state.mem.visit_count, live_state.mem.visit_count)
            assert np.array_equal(
                rep_state.mem.searched_counts, live_state.mem.searched_counts
            )
            assert np.array_equal(rep_state.mem.door_mask, live_state.mem.door_mask)
            assert np.array_equal(
                rep_state.mem.passable_mask, live_state.mem.passable_mask
            )
            assert np.array_equal(
                rep_state.mem.safe_passable_mask, live_state.mem.safe_passable_mask
            )
            assert rep_state.mem.level_exits == live_state.mem.level_exits
            assert rep_state.mem.stair_graph == live_state.mem.stair_graph
            assert rep_state.mem.shop_tiles == live_state.mem.shop_tiles
            assert rep_state.mem.locked_doors == live_state.mem.locked_doors
            assert list(rep_state.mem.pos_history) == list(live_state.mem.pos_history)
            assert list(rep_state.mem.recent_messages) == list(
                live_state.mem.recent_messages
            )
            assert rep_state.mem.prev_turn == live_state.mem.prev_turn

            # Mid-rollout stop_at_step parity
            rep_mid = h_rep.replay_steps(
                42,
                recorded,
                offsets,
                stop_at_step=mid_step,
                exact_mem=True,
                settle_prompts=False,
            )
            assert h_rep.step_count == mid_snapshot["step_count"]
            assert list(h_rep.step_byte_offsets) == mid_snapshot["offsets"]
            assert np.array_equal(rep_mid.glyphs, mid_snapshot["glyphs"])
            assert np.array_equal(rep_mid.mem.visited, mid_snapshot["visited"])
            assert np.array_equal(rep_mid.mem.visit_count, mid_snapshot["visit_count"])
            assert list(rep_mid.mem.pos_history) == mid_snapshot["pos_history"]

            # replay_bytes(..., exact_mem=True) must not double-count tail frame
            rep_bytes_st = h_rep.replay_bytes(
                42,
                recorded,
                stop_at_byte_idx=offsets[-1],
                exact_mem=True,
                settle_prompts=False,
                step_count_override=live_step_count,
            )
            assert np.array_equal(
                rep_bytes_st.mem.visit_count, live_state.mem.visit_count
            )
            assert list(rep_bytes_st.mem.pos_history) == list(
                live_state.mem.pos_history
            )
        finally:
            h_rep.close()
    finally:
        h_live.close()


@pytest.mark.gym
def test_involuntary_drop_does_not_create_stair_graph_edge_live_or_replay(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Trap door / hole / teleport floor changes never create stair_graph edges in live or replay."""
    from lox.env import harness as harness_mod
    from lox.env.actions import Action
    from lox.env.harness import NetHackHarness
    from lox.env.memory import WorldMemory
    from lox.env.state import GameState

    # 1. Direct WorldMemory.update check for each involuntary drop keyword
    for drop_msg in (
        "You fall through a trap door!",
        "You fall into a hole!",
        "You teleport to another level!",
    ):
        mem = WorldMemory()
        mem.update(
            GameState(
                _make_raw_obs(y=10, x=10, dungeon_num=0, level_num=1, turn=1), mem=mem
            )
        )
        mem.update(
            GameState(
                _make_raw_obs(
                    y=5, x=5, dungeon_num=0, level_num=2, turn=2, message=drop_msg
                ),
                mem=mem,
            ),
            messages=[drop_msg],
        )
        assert mem.stair_graph == {}, f"Unexpected stair_graph edge on {drop_msg!r}"

    # 2. Live step() vs replay_bytes(..., exact_mem=True) parity on involuntary drop
    real_nh_cls = harness_mod.nh.Nethack

    class _DropNethackProxy:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            self._real = real_nh_cls(*args, **kwargs)
            self._keys = tuple(kwargs.get("observation_keys", ()))
            self._step_num = 0

        def __getattr__(self, name: str) -> Any:
            return getattr(self._real, name)

        def reset(self, *args: Any, **kwargs: Any) -> Any:
            self._step_num = 0
            return self._real.reset(*args, **kwargs)

        def step(self, b: int) -> tuple[tuple[np.ndarray, ...], Any]:
            obs, end = self._real.step(b)
            obs_list = list(obs)
            if "program_state" in self._keys and "internal" in self._keys:
                ps_idx = self._keys.index("program_state")
                in_idx = self._keys.index("internal")
                if bool(obs_list[ps_idx][3]) and not bool(obs_list[in_idx][3]):
                    self._step_num += 1
                    if self._step_num >= 2:
                        bl_idx = self._keys.index("blstats")
                        msg_idx = self._keys.index("message")
                        bl = obs_list[bl_idx].copy()
                        bl[0] = 6
                        bl[1] = 6
                        bl[12] = 2
                        bl[24] = 2
                        obs_list[bl_idx] = bl
                        obs_list[msg_idx] = _encode_ascii_row(
                            "You fall through a trap door!", 256
                        )
            return tuple(obs_list), end

    monkeypatch.setattr(harness_mod.nh, "Nethack", _DropNethackProxy)

    h_live = NetHackHarness(max_steps=20, auto_dismiss_more=True)
    try:
        h_live.reset(seed=42)
        h_live.step(Action.WAIT)
        st_live, _, _ = h_live.step(Action.E)
        assert st_live.level_num == 2
        assert st_live.mem.stair_graph == {}

        recorded = bytes(h_live.action_bytes)
        end_byte = h_live.step_byte_offsets[-1]

        h_rep = NetHackHarness(max_steps=20, auto_dismiss_more=True)
        try:
            st_rep = h_rep.replay_bytes(
                42,
                recorded,
                stop_at_byte_idx=end_byte,
                exact_mem=True,
                settle_prompts=False,
                step_count_override=h_live.step_count,
            )
            assert st_rep.level_num == 2
            assert st_rep.mem.stair_graph == {}
        finally:
            h_rep.close()
    finally:
        h_live.close()


@pytest.mark.gym
def test_on_stairs_down_memory_and_exits_live_vs_replay() -> None:
    """is_on_stairs_down=True records '>', _STAIRS_DOWN_GLYPH, and level_exits identically in live & replay."""
    from lox.env.actions import Action
    from lox.env.harness import NetHackHarness
    from lox.env.types import _STAIRS_DOWN_GLYPH

    assert _STAIRS_DOWN_GLYPH > 0

    h_live = NetHackHarness(max_steps=40, auto_dismiss_more=True)
    try:
        st = h_live.reset(seed=182)
        target = st.stairs_down_pos
        assert target is not None, (
            "Seed 182 expected visible downstairs in starting room"
        )

        for _ in range(25):
            if st.is_on_stairs_down:
                break
            delta = st.path_step(st.passable_mask, target)
            move_act = delta if delta != (0, 0) else Action.W
            st, done, _ = h_live.step(move_act)
            if done:
                break

        assert st.is_on_stairs_down is True
        sy, sx = st.pos
        fkey = (st.dungeon_num, st.level_num)

        assert st.mem.remembered_chars[sy, sx] == ord(">")
        assert st.mem.remembered_glyphs[sy, sx] == _STAIRS_DOWN_GLYPH
        assert bool(st.mem.door_mask[sy, sx]) is False
        assert bool(st.mem.passable_mask[sy, sx]) is True
        assert (sy, sx) in st.mem.level_exits.get(fkey, {})

        recorded = bytes(h_live.action_bytes)
        end_byte = h_live.step_byte_offsets[-1]

        h_rep = NetHackHarness(max_steps=40, auto_dismiss_more=True)
        try:
            st_rep = h_rep.replay_bytes(
                182,
                recorded,
                stop_at_byte_idx=end_byte,
                exact_mem=True,
                settle_prompts=False,
                step_count_override=h_live.step_count,
            )
            assert st_rep.mem.remembered_chars[sy, sx] == ord(">")
            assert st_rep.mem.remembered_glyphs[sy, sx] == _STAIRS_DOWN_GLYPH
            assert (sy, sx) in st_rep.mem.level_exits.get(fkey, {})
            assert np.array_equal(st_rep.mem.remembered_chars, st.mem.remembered_chars)
            assert np.array_equal(
                st_rep.mem.remembered_glyphs, st.mem.remembered_glyphs
            )
            assert st_rep.mem.level_exits == st.mem.level_exits
        finally:
            h_rep.close()
    finally:
        h_live.close()


@pytest.mark.unit
def test_shop_tiles_flood_fill_bounded_and_in_shop_near_shopkeep() -> None:
    """shop_tiles flood-fills interior '.' room bounded by walls/doors without spilling."""
    from lox.env.memory import WorldMemory
    from lox.env.state import GameState

    wall_g = _find_cmap_glyph("wall")
    floor_g = _find_cmap_glyph("floor of a room")
    door_g = _find_cmap_glyph("open door")
    corridor_g = _find_cmap_glyph("corridor")
    shopkeep_g = _find_monster_glyph("shopkeeper")
    bug_g = _find_monster_glyph("grid bug")

    obs = _make_raw_obs(y=6, x=14, dungeon_num=0, level_num=2, turn=10)
    # Build shop room rows 4..8, cols 10..18, doorway at (6, 18), corridor (6, 19..21), adjacent room (5..7, 22..24)
    for r in range(4, 9):
        for c in range(10, 19):
            if r in (4, 8) or c in (10, 18):
                obs["chars"][r, c] = ord("-") if r in (4, 8) else ord("|")
                obs["glyphs"][r, c] = wall_g
            else:
                obs["chars"][r, c] = ord(".")
                obs["glyphs"][r, c] = floor_g
    obs["chars"][6, 18] = ord("+")
    obs["glyphs"][6, 18] = door_g
    for c in range(19, 22):
        obs["chars"][6, c] = ord("#")
        obs["glyphs"][6, c] = corridor_g
    for r in range(5, 8):
        for c in range(22, 25):
            obs["chars"][r, c] = ord(".")
            obs["glyphs"][r, c] = floor_g

    mem = WorldMemory()
    # First update teaches floor geometry without shop message
    _ = GameState(obs, mem=mem)
    assert mem.shop_tiles == set()

    # Second update triggers shop greeting
    obs_shop = dict(obs)
    obs_shop["message"] = _encode_ascii_row("Welcome to Izchak's lighting store!", 256)
    gs_shop = GameState(obs_shop, mem=mem)

    expected_interior = {(r, c) for r in range(5, 8) for c in range(11, 18)}
    assert mem.shop_tiles == expected_interior
    assert (6, 18) not in mem.shop_tiles  # doorway boundary not spilled
    assert (6, 19) not in mem.shop_tiles  # corridor not spilled
    assert (6, 23) not in mem.shop_tiles  # adjacent room not spilled
    assert gs_shop.in_shop is True

    # Outside shop_tiles: in_shop via unpaid inventory item or shop message
    obs_outside = _make_raw_obs(
        y=6,
        x=23,
        dungeon_num=0,
        level_num=2,
        turn=11,
        inv_items=[("a", "a lantern (unpaid, 50 zorkmids)", 0, 6)],
    )
    assert GameState(obs_outside, mem=mem).in_shop is True

    obs_outside_msg = _make_raw_obs(
        y=6,
        x=23,
        dungeon_num=0,
        level_num=2,
        turn=12,
        message="For sale: a potion of healing, 100 zorkmids.",
    )
    assert GameState(obs_outside_msg, mem=WorldMemory()).in_shop is True

    obs_plain = _make_raw_obs(
        y=6, x=23, dungeon_num=0, level_num=2, turn=13, message="You hear footsteps."
    )
    assert GameState(obs_plain, mem=mem).in_shop is False

    # near_shopkeep: Chebyshev <= 3 vs == 4 vs non-shopkeeper
    obs_sk_near = _make_raw_obs(y=10, x=20)
    obs_sk_near["glyphs"][13, 23] = shopkeep_g
    obs_sk_near["chars"][13, 23] = ord("@")
    assert GameState(obs_sk_near).near_shopkeep is True

    obs_sk_far = _make_raw_obs(y=10, x=20)
    obs_sk_far["glyphs"][14, 20] = shopkeep_g
    obs_sk_far["chars"][14, 20] = ord("@")
    assert GameState(obs_sk_far).near_shopkeep is False

    obs_non_sk = _make_raw_obs(y=10, x=20)
    obs_non_sk["glyphs"][10, 21] = bug_g
    obs_non_sk["chars"][10, 21] = ord("x")
    assert GameState(obs_non_sk).near_shopkeep is False


@pytest.mark.unit
def test_gamestate_in_planes_and_monotonic_planes_metric() -> None:
    """GameState.in_planes is False on zeroed blstats; primary_metric_from_state is strictly monotonic."""
    from lox.env.nethack.adapter import NetHackCheckpointAdapter
    from lox.env.state import GameState

    # Zero-filled blstats (depth=0, dungeon_num=0) -> NOT in_planes
    gs_zero = GameState(_make_raw_obs(depth=0, dungeon_num=0, level_num=0))
    assert gs_zero.in_planes is False

    # Positive main dungeon depth -> NOT in_planes
    gs_main = GameState(_make_raw_obs(depth=5, dungeon_num=0, level_num=5))
    assert gs_main.in_planes is False

    # Planes: dnum==7 or depth < 0
    assert (
        GameState(_make_raw_obs(depth=0, dungeon_num=7, level_num=0)).in_planes is True
    )
    assert (
        GameState(_make_raw_obs(depth=-1, dungeon_num=7, level_num=-1)).in_planes
        is True
    )
    assert (
        GameState(_make_raw_obs(depth=-2, dungeon_num=0, level_num=1)).in_planes is True
    )

    adapter = NetHackCheckpointAdapter()
    plane_scores = [
        adapter.primary_metric_from_state(SimpleNamespace(dungeon_num=7, depth=d))
        for d in (-1, -2, -3, -4, -5, 0)
    ]
    assert plane_scores == [51.0, 52.0, 53.0, 54.0, 55.0, 56.0]
    assert all(a < b for a, b in zip(plane_scores, plane_scores[1:]))

    # Main dungeon depths are strictly below Elemental Planes scores
    assert (
        adapter.primary_metric_from_state(SimpleNamespace(dungeon_num=0, depth=None))
        == 1.0
    )
    assert (
        adapter.primary_metric_from_state(SimpleNamespace(dungeon_num=0, depth=0))
        == 1.0
    )
    assert (
        adapter.primary_metric_from_state(SimpleNamespace(dungeon_num=0, depth=50))
        == 50.0
    )
    assert (
        adapter.primary_metric_from_state(SimpleNamespace(dungeon_num=0, depth=50))
        < plane_scores[0]
    )


@pytest.mark.gym
def test_restore_checkpoint_rejects_corrupt_and_mismatched_payloads() -> None:
    """restore_checkpoint raises ReplayError (ValueError) on every invalid payload variant."""
    from lox.core.checkpoints import CheckpointPayload, compress_blob
    from lox.env.actions import Action
    from lox.env.contracts import ReplayError
    from lox.env.nethack.adapter import NetHackCheckpointAdapter

    adapter = NetHackCheckpointAdapter()
    h = adapter.make_harness(max_steps=50)
    try:
        h.reset(seed=42)
        h.step(Action.E)
        valid_payload = adapter.extract_payload(h, h.step_count)
        fp = adapter.options_fingerprint(h)
        raw = bytes(h.action_bytes)
        offset = int(
            valid_payload.byte_offset
            if valid_payload.byte_offset is not None
            else len(raw)
        )

        # Valid restore + verify_replayable succeed
        restored = adapter.restore_checkpoint(h, valid_payload)
        assert restored.step_count == h.step_count
        ok, _ = adapter.verify_replayable(valid_payload)
        assert ok is True

        invalid_payloads = [
            CheckpointPayload(
                kind="byte_prefix",
                env_id=adapter.env_id,
                options_fingerprint="0" * 32,
                seed=42,
                step_idx=1,
                byte_offset=offset,
                blob=compress_blob(raw),
            ),
            CheckpointPayload(
                kind="action_prefix",
                env_id=adapter.env_id,
                options_fingerprint=fp,
                seed=42,
                step_idx=1,
                byte_offset=offset,
                blob=compress_blob(raw),
            ),
            CheckpointPayload(
                kind="byte_prefix",
                env_id=adapter.env_id,
                options_fingerprint=fp,
                seed=None,
                step_idx=1,
                byte_offset=offset,
                blob=compress_blob(raw),
            ),
            CheckpointPayload(
                kind="byte_prefix",
                env_id=adapter.env_id,
                options_fingerprint=fp,
                seed=42,
                step_idx=-1,
                byte_offset=offset,
                blob=compress_blob(raw),
            ),
            CheckpointPayload(
                kind="byte_prefix",
                env_id=adapter.env_id,
                options_fingerprint=fp,
                seed=42,
                step_idx=1,
                byte_offset=offset,
                blob=b"not-valid-zlib-data",
            ),
            CheckpointPayload(
                kind="byte_prefix",
                env_id=adapter.env_id,
                options_fingerprint=fp,
                seed=42,
                step_idx=1,
                byte_offset=-1,
                blob=compress_blob(raw),
            ),
            CheckpointPayload(
                kind="byte_prefix",
                env_id=adapter.env_id,
                options_fingerprint=fp,
                seed=42,
                step_idx=1,
                byte_offset=len(raw) + 10,
                blob=compress_blob(raw),
            ),
        ]

        h_check: NetHackHarness = h
        for bad_payload in invalid_payloads:
            with pytest.raises(ReplayError) as exc_info:
                adapter.restore_checkpoint(h_check, bad_payload)
            assert isinstance(exc_info.value, ValueError)
    finally:
        h.close()


@pytest.mark.gym
def test_vardir_record_truncation_and_xlogfile_death_cause_sequential_episodes() -> (
    None
):
    """_vardir/record is truncated on reset/replay and xlogfile death= is isolated per episode."""
    from lox.env.actions import extcmd
    from lox.env.harness import NetHackHarness

    h = NetHackHarness(max_steps=100, auto_dismiss_more=True)
    try:
        h.reset(seed=42)
        vardir_attr = getattr(h.nh, "_vardir", None)
        assert vardir_attr is not None
        vardir = Path(vardir_attr)
        rec_path = vardir / "record"
        xlog_path = vardir / "xlogfile"

        # Seed stale record and stale xlogfile before episode 1 reset
        rec_path.write_bytes(
            b"100 0 1 1 0 Val-Hum-Fem-Law Agent,killed by stale goblin\n"
        )
        xlog_path.write_bytes(b"version=3.6.7\tdeath=stale death from earlier\n")

        h.reset(seed=42)
        assert rec_path.read_bytes() == b""

        # Quit episode 1 cleanly -> NLE appends new xlogfile row with death=quit
        _, done1, info1 = h.step(extcmd("quit", "y"))
        assert done1 is True
        assert info1["death_cause"] == "quit"

        # Seed stale record again before episode 2 reset
        rec_path.write_bytes(b"200 0 1 1 0 Val-Hum-Fem-Law Agent,stale record 2\n")
        h.reset(seed=43)
        assert rec_path.read_bytes() == b""

        # Episode 2 quit -> must read episode 2's newly appended xlogfile line cleanly
        _, done2, info2 = h.step(extcmd("quit", "y"))
        assert done2 is True
        assert info2["death_cause"] == "quit"

        # replay_bytes must also truncate stale record before replaying
        rec_path.write_bytes(b"300 0 1 1 0 Val-Hum-Fem-Law Agent,stale record 3\n")
        h.replay_bytes(42, b".")
        assert rec_path.read_bytes() == b""
    finally:
        h.close()
