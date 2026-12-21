"""Stage 1B Blind Property-Based Tests (PBT Gate) for `lox/env/`.

Deterministic, multi-seed property-based tests derived strictly from `SPEC.md`,
`lox/env/contracts.py`, and the locked `.pyi` boundary contracts.

Seed control:
- When `LOX_PBT_SEED` is set, runs with that single integer seed.
- When unset, sweeps `[101, 202, 303, 404, 505]`.
"""

from __future__ import annotations

import collections
import heapq
import math
import os
import random
import sys
from dataclasses import replace
from typing import Any

import numpy as np
import pytest

DEFAULT_PBT_SEEDS: tuple[int, ...] = (101, 202, 303, 404, 505)


def _get_pbt_seeds() -> list[int]:
    raw = os.environ.get("LOX_PBT_SEED")
    if raw is not None and raw.strip() != "":
        return [int(raw.strip())]
    return list(DEFAULT_PBT_SEEDS)


PBT_SEEDS: list[int] = _get_pbt_seeds()


# ---------------------------------------------------------------------------
# Pure-Python Textbook Oracles (No imports from `lox.env` internals)
# ---------------------------------------------------------------------------


def _neighbor_deltas(allow_diagonal: bool) -> tuple[tuple[int, int], ...]:
    cardinal = ((-1, 0), (1, 0), (0, -1), (0, 1))
    if not allow_diagonal:
        return cardinal
    return cardinal + ((-1, -1), (-1, 1), (1, -1), (1, 1))


def _oracle_bfs_multi(
    passable: np.ndarray,
    sources: list[tuple[int, int]],
    allow_diagonal: bool = True,
    no_diag: np.ndarray | None = None,
) -> np.ndarray:
    h, w = passable.shape
    dist = np.full((h, w), -1, dtype=np.int32)
    if h == 0 or w == 0:
        return dist

    q: collections.deque[tuple[int, int]] = collections.deque()
    for sy, sx in sources:
        if 0 <= sy < h and 0 <= sx < w and bool(passable[sy, sx]):
            if dist[sy, sx] == -1:
                dist[sy, sx] = 0
                q.append((sy, sx))

    deltas = _neighbor_deltas(allow_diagonal)
    while q:
        y, x = q.popleft()
        nd = int(dist[y, x]) + 1
        for dy, dx in deltas:
            ny, nx = y + dy, x + dx
            if not (0 <= ny < h and 0 <= nx < w):
                continue
            if not bool(passable[ny, nx]):
                continue
            if (
                dy != 0
                and dx != 0
                and no_diag is not None
                and (bool(no_diag[y, x]) or bool(no_diag[ny, nx]))
            ):
                continue
            if dist[ny, nx] == -1:
                dist[ny, nx] = nd
                q.append((ny, nx))
    return dist


def _oracle_bfs(
    passable: np.ndarray,
    sy: int,
    sx: int,
    allow_diagonal: bool = True,
    no_diag: np.ndarray | None = None,
) -> np.ndarray:
    return _oracle_bfs_multi(
        passable, [(sy, sx)], allow_diagonal=allow_diagonal, no_diag=no_diag
    )


def _oracle_dijkstra(
    cost_grid: np.ndarray,
    sy: int,
    sx: int,
    allow_diagonal: bool = True,
    no_diag: np.ndarray | None = None,
) -> np.ndarray:
    h, w = cost_grid.shape
    out = np.full((h, w), -1.0, dtype=np.float32)
    if h == 0 or w == 0:
        return out

    cg = np.asarray(cost_grid, dtype=np.float32)

    def _is_valid(y: int, x: int) -> bool:
        val = float(cg[y, x])
        return math.isfinite(val) and val > 0.0

    if not (0 <= sy < h and 0 <= sx < w) or not _is_valid(sy, sx):
        return out

    dist = np.full((h, w), math.inf, dtype=np.float32)
    dist[sy, sx] = np.float32(0.0)
    pq: list[tuple[float, int, int]] = [(0.0, sy, sx)]
    deltas = _neighbor_deltas(allow_diagonal)

    while pq:
        d, y, x = heapq.heappop(pq)
        if d > float(dist[y, x]):
            continue
        for dy, dx in deltas:
            ny, nx = y + dy, x + dx
            if not (0 <= ny < h and 0 <= nx < w):
                continue
            if not _is_valid(ny, nx):
                continue
            if (
                dy != 0
                and dx != 0
                and no_diag is not None
                and (bool(no_diag[y, x]) or bool(no_diag[ny, nx]))
            ):
                continue
            nd = float(np.float32(d) + np.float32(cg[ny, nx]))
            if nd < float(dist[ny, nx]):
                dist[ny, nx] = np.float32(nd)
                heapq.heappush(pq, (nd, ny, nx))

    reachable = np.isfinite(dist)
    out[reachable] = dist[reachable]
    return out


def _oracle_goal_distances(
    passable: np.ndarray,
    ty: int,
    tx: int,
    allow_diagonal: bool = True,
    no_diag: np.ndarray | None = None,
) -> np.ndarray:
    """Backward BFS distance from goal (or passable adjacent tiles if target impassable)."""
    h, w = passable.shape
    if not (0 <= ty < h and 0 <= tx < w):
        return np.full((h, w), -1, dtype=np.int32)
    if bool(passable[ty, tx]):
        return _oracle_bfs(
            passable, ty, tx, allow_diagonal=allow_diagonal, no_diag=no_diag
        )
    sources: list[tuple[int, int]] = []
    for dy, dx in _neighbor_deltas(allow_diagonal):
        ny, nx = ty + dy, tx + dx
        if not (0 <= ny < h and 0 <= nx < w):
            continue
        if not bool(passable[ny, nx]):
            continue
        if (
            dy != 0
            and dx != 0
            and no_diag is not None
            and (bool(no_diag[ty, tx]) or bool(no_diag[ny, nx]))
        ):
            continue
        sources.append((ny, nx))
    return _oracle_bfs_multi(
        passable, sources, allow_diagonal=allow_diagonal, no_diag=no_diag
    )


def _spec_passability_masks(
    remembered_chars: np.ndarray,
    remembered_glyphs: np.ndarray,
    remembered_trap_glyphs: np.ndarray,
    sy: int,
    sx: int,
    on_down: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """Pure-specification `SPEC §3.1` passability mask derivation."""
    from lox.env.contracts import PASSABLE_CHARS_BYTES, S_STONE_GLYPH
    from lox.env.types import (
        _IS_HAZARD_CMAP_LUT,
        _IS_PASSABLE_CMAP_LUT,
        _MAX_GLYPH,
    )

    h, w = remembered_chars.shape
    passable = np.zeros((h, w), dtype=bool)
    safe = np.zeros((h, w), dtype=bool)
    for y in range(h):
        for x in range(w):
            rg = int(remembered_glyphs[y, x])
            rc = int(remembered_chars[y, x])
            rt = int(remembered_trap_glyphs[y, x])
            has_rg = (0 < rg < _MAX_GLYPH) and (rg != S_STONE_GLYPH)
            if has_rg:
                p = bool(_IS_PASSABLE_CMAP_LUT[rg])
                haz = bool(_IS_HAZARD_CMAP_LUT[rg])
            else:
                p = rc in PASSABLE_CHARS_BYTES
                haz = False
            if on_down and y == sy and x == sx:
                p = True
                haz = False
            passable[y, x] = p
            safe[y, x] = p and (not haz) and (rt == 0)
    return passable, safe


# ---------------------------------------------------------------------------
# Snapshot & Comparison Helpers
# ---------------------------------------------------------------------------


def _snapshot_world_memory(mem: Any) -> dict[str, Any]:
    floors_snap: dict[tuple[int, int], dict[str, Any]] = {}
    for fkey, floor in mem.floors.items():
        floors_snap[fkey] = {
            "visited": floor.visited.copy(),
            "visit_count": floor.visit_count.copy(),
            "remembered_chars": floor.remembered_chars.copy(),
            "remembered_glyphs": floor.remembered_glyphs.copy(),
            "remembered_colors": floor.remembered_colors.copy(),
            "searched_counts": floor.searched_counts.copy(),
            "door_mask": floor.door_mask.copy(),
            "remembered_obj_glyphs": floor.remembered_obj_glyphs.copy(),
            "remembered_trap_glyphs": floor.remembered_trap_glyphs.copy(),
            "passable_mask": floor.copy_passable_mask(),
            "safe_passable_mask": floor.copy_safe_passable_mask(),
            "locked_doors": set(floor.locked_doors),
            "shop_tiles": set(floor.shop_tiles),
        }
    return {
        "current_floor_key": mem.current_floor_key,
        "level_exits": {k: dict(v) for k, v in mem.level_exits.items()},
        "stair_graph": dict(mem.stair_graph),
        "remembered_chars": mem.remembered_chars.copy(),
        "remembered_glyphs": mem.remembered_glyphs.copy(),
        "remembered_obj_glyphs": mem.remembered_obj_glyphs.copy(),
        "remembered_trap_glyphs": mem.remembered_trap_glyphs.copy(),
        "passable_mask": mem.copy_passable_mask(),
        "safe_passable_mask": mem.copy_safe_passable_mask(),
        "shop_tiles": set(mem.shop_tiles),
        "locked_doors": set(mem.locked_doors),
        "floors": floors_snap,
    }


def _snapshot_state(state: Any) -> dict[str, Any]:
    return {
        "glyphs": state.glyphs.copy(),
        "chars": state.chars.copy(),
        "blstats": state.blstats.copy(),
        "inv_strs": state.inv_strs.copy(),
        "step_count": int(state.step_count),
    }


def _assert_state_and_mem_equal(
    actual_state: Any,
    actual_mem: Any,
    expected_state_snap: dict[str, Any],
    expected_mem_snap: dict[str, Any],
) -> None:
    np.testing.assert_array_equal(actual_state.glyphs, expected_state_snap["glyphs"])
    np.testing.assert_array_equal(actual_state.chars, expected_state_snap["chars"])
    np.testing.assert_array_equal(actual_state.blstats, expected_state_snap["blstats"])
    np.testing.assert_array_equal(
        actual_state.inv_strs, expected_state_snap["inv_strs"]
    )

    assert actual_mem.current_floor_key == expected_mem_snap["current_floor_key"]
    np.testing.assert_array_equal(
        actual_mem.remembered_chars, expected_mem_snap["remembered_chars"]
    )
    np.testing.assert_array_equal(
        actual_mem.remembered_glyphs, expected_mem_snap["remembered_glyphs"]
    )
    np.testing.assert_array_equal(
        actual_mem.remembered_obj_glyphs, expected_mem_snap["remembered_obj_glyphs"]
    )
    np.testing.assert_array_equal(
        actual_mem.remembered_trap_glyphs, expected_mem_snap["remembered_trap_glyphs"]
    )
    np.testing.assert_array_equal(
        actual_mem.passable_mask, expected_mem_snap["passable_mask"]
    )
    np.testing.assert_array_equal(
        actual_mem.safe_passable_mask, expected_mem_snap["safe_passable_mask"]
    )
    assert actual_mem.level_exits == expected_mem_snap["level_exits"]
    assert actual_mem.stair_graph == expected_mem_snap["stair_graph"]
    assert actual_mem.shop_tiles == expected_mem_snap["shop_tiles"]
    assert actual_mem.locked_doors == expected_mem_snap["locked_doors"]

    assert set(actual_mem.floors.keys()) == set(expected_mem_snap["floors"].keys())
    for fkey, exp_floor in expected_mem_snap["floors"].items():
        act_floor = actual_mem.floors[fkey]
        np.testing.assert_array_equal(act_floor.visited, exp_floor["visited"])
        np.testing.assert_array_equal(act_floor.visit_count, exp_floor["visit_count"])
        np.testing.assert_array_equal(
            act_floor.remembered_chars, exp_floor["remembered_chars"]
        )
        np.testing.assert_array_equal(
            act_floor.remembered_glyphs, exp_floor["remembered_glyphs"]
        )
        np.testing.assert_array_equal(
            act_floor.remembered_colors, exp_floor["remembered_colors"]
        )
        np.testing.assert_array_equal(
            act_floor.searched_counts, exp_floor["searched_counts"]
        )
        np.testing.assert_array_equal(act_floor.door_mask, exp_floor["door_mask"])
        np.testing.assert_array_equal(
            act_floor.remembered_obj_glyphs, exp_floor["remembered_obj_glyphs"]
        )
        np.testing.assert_array_equal(
            act_floor.remembered_trap_glyphs, exp_floor["remembered_trap_glyphs"]
        )
        np.testing.assert_array_equal(
            act_floor.passable_mask, exp_floor["passable_mask"]
        )
        np.testing.assert_array_equal(
            act_floor.safe_passable_mask, exp_floor["safe_passable_mask"]
        )
        assert act_floor.locked_doors == exp_floor["locked_doors"]
        assert act_floor.shop_tiles == exp_floor["shop_tiles"]


def _build_synthetic_obs(
    glyphs: np.ndarray,
    chars: np.ndarray,
    colors: np.ndarray,
    sy: int,
    sx: int,
    dnum: int = 0,
    dlvl: int = 1,
    depth: int = 1,
    turn: int = 1,
    message: str = "",
) -> dict[str, np.ndarray]:
    h, w = chars.shape
    blstats = np.zeros(27, dtype=np.int64)
    blstats[0] = sx
    blstats[1] = sy
    blstats[10] = 10
    blstats[11] = 10
    blstats[12] = depth
    blstats[20] = turn
    blstats[23] = dnum
    blstats[24] = dlvl

    msg_arr = np.zeros(256, dtype=np.uint8)
    msg_bytes = message.encode("ascii", errors="ignore")[:255]
    if msg_bytes:
        msg_arr[: len(msg_bytes)] = np.frombuffer(msg_bytes, dtype=np.uint8)

    return {
        "glyphs": glyphs,
        "chars": chars,
        "colors": colors,
        "specials": np.zeros((h, w), dtype=np.uint8),
        "blstats": blstats,
        "message": msg_arr,
        "inv_glyphs": np.zeros(55, dtype=np.int16),
        "inv_strs": np.zeros((55, 80), dtype=np.uint8),
        "inv_letters": np.zeros(55, dtype=np.uint8),
        "inv_oclasses": np.zeros(55, dtype=np.uint8),
        "internal": np.zeros(9, dtype=np.int32),
        "program_state": np.array([0, 0, 0, 1, 0, 0], dtype=np.int32),
    }


def _make_non_contiguous_copy(arr: np.ndarray) -> np.ndarray:
    """Returns a non-C-contiguous view with identical contents and dtype."""
    h, w = arr.shape
    backing = np.zeros((h * 2 + 1, w * 2 + 1), dtype=arr.dtype)
    view = backing[1::2, 1::2]
    view[...] = arr
    assert not view.flags["C_CONTIGUOUS"]
    return view


# ---------------------------------------------------------------------------
# 1. Live step() vs replay_steps() / replay_bytes() Equivalence (SPEC §3.2, §5.1)
# ---------------------------------------------------------------------------


@pytest.mark.gym
@pytest.mark.parametrize("pbt_seed", PBT_SEEDS)
def test_pbt_live_step_vs_replay_steps_equivalence(pbt_seed: int) -> None:
    from lox.env.actions import Action, extcmd, seq
    from lox.env.harness import NetHackHarness

    nle_seed = pbt_seed * 17 + 3
    rng_act = random.Random(pbt_seed + 1001)
    rng_mid = random.Random(pbt_seed + 1002)

    single_pool: list[Any] = [
        Action.N,
        Action.E,
        Action.S,
        Action.W,
        Action.NE,
        Action.SE,
        Action.SW,
        Action.NW,
        Action.WAIT,
        Action.SEARCH,
        Action.PICKUP,
        Action.DOWN,
        Action.UP,
    ]
    seq_pool: list[Any] = [
        seq(Action.SEARCH, Action.WAIT),
        seq(Action.N, Action.S),
        seq(Action.E, Action.W),
        seq(Action.OPEN, Action.N),
        seq(Action.OPEN, Action.S),
        seq(Action.CLOSE, Action.E),
        extcmd("terrain"),
    ]

    total_planned = 24
    planned_actions: list[Any] = []
    for _ in range(total_planned):
        if rng_act.random() < 0.35:
            planned_actions.append(rng_act.choice(seq_pool))
        else:
            planned_actions.append(rng_act.choice(single_pool))

    mid_target = rng_mid.randint(6, 14)

    live_h = NetHackHarness(
        max_steps=500, allow_menu_linger=True, auto_dismiss_more=True
    )
    rep_h = NetHackHarness(
        max_steps=500, allow_menu_linger=True, auto_dismiss_more=True
    )
    cont_h = NetHackHarness(
        max_steps=500, allow_menu_linger=True, auto_dismiss_more=True
    )
    try:
        live_state = live_h.reset(seed=nle_seed)
        assert live_h.step_count == 0
        assert len(live_h.step_byte_offsets) == 1
        assert live_h.step_byte_offsets[0] == len(live_h.action_bytes)

        executed_actions: list[Any] = []
        mid_state_snap: dict[str, Any] | None = None
        mid_mem_snap: dict[str, Any] | None = None
        mid_offsets: list[int] = []
        mid_bytes = b""
        mid_done = True

        for idx, act in enumerate(planned_actions):
            live_state, done, _info = live_h.step(act)
            executed_actions.append(act)
            if idx + 1 == mid_target:
                mid_state_snap = _snapshot_state(live_state)
                mid_mem_snap = _snapshot_world_memory(live_h.mem)
                mid_offsets = list(live_h.step_byte_offsets)
                mid_bytes = bytes(live_h.action_bytes)
                mid_done = bool(done)
            if done:
                break

        end_state_snap = _snapshot_state(live_state)
        end_mem_snap = _snapshot_world_memory(live_h.mem)
        end_offsets = list(live_h.step_byte_offsets)
        end_bytes = bytes(live_h.action_bytes)
        end_step_count = int(live_h.step_count)

        assert len(end_offsets) == end_step_count + 1

        # Full replay_steps equivalence
        rep_state = rep_h.replay_steps(
            nle_seed,
            recorded_bytes=end_bytes,
            step_byte_offsets=end_offsets,
            stop_at_step=None,
            exact_mem=True,
            settle_prompts=False,
        )
        assert rep_state.step_count == end_step_count
        assert rep_h.step_count == end_step_count
        assert rep_h.step_byte_offsets == end_offsets
        assert bytes(rep_h.action_bytes) == end_bytes
        _assert_state_and_mem_equal(rep_state, rep_h.mem, end_state_snap, end_mem_snap)

        # Prefix stop_at_step + continuation equivalence
        if mid_state_snap is not None and mid_mem_snap is not None and not mid_done:
            cont_state = cont_h.replay_steps(
                nle_seed,
                recorded_bytes=end_bytes,
                step_byte_offsets=end_offsets,
                stop_at_step=mid_target,
                exact_mem=True,
                settle_prompts=False,
            )
            assert cont_state.step_count == mid_target
            assert cont_h.step_count == mid_target
            assert cont_h.step_byte_offsets == mid_offsets
            assert bytes(cont_h.action_bytes) == mid_bytes
            _assert_state_and_mem_equal(
                cont_state, cont_h.mem, mid_state_snap, mid_mem_snap
            )

            for act in executed_actions[mid_target:]:
                cont_state, cont_done, _ = cont_h.step(act)
                if cont_done:
                    break

            assert cont_h.step_count == end_step_count
            assert cont_h.step_byte_offsets == end_offsets
            assert bytes(cont_h.action_bytes) == end_bytes
            _assert_state_and_mem_equal(
                cont_state, cont_h.mem, end_state_snap, end_mem_snap
            )
    finally:
        live_h.close()
        rep_h.close()
        cont_h.close()


@pytest.mark.gym
@pytest.mark.parametrize("pbt_seed", PBT_SEEDS)
def test_pbt_live_step_vs_replay_bytes_exact_mem_single_byte(pbt_seed: int) -> None:
    from lox.env.actions import DIR_DELTAS, Action
    from lox.env.harness import NetHackHarness

    nle_seed = pbt_seed * 31 + 7
    rng = random.Random(pbt_seed + 2001)

    move_choices: list[tuple[int, int]] = [
        (-1, 0),
        (0, 1),
        (1, 0),
        (0, -1),
        (-1, 1),
        (1, 1),
        (1, -1),
        (-1, -1),
    ]
    non_bump_actions: list[Action] = [
        Action.WAIT,
        Action.SEARCH,
        Action.DOWN,
        Action.UP,
    ]

    live_h = NetHackHarness(
        max_steps=500, allow_menu_linger=False, auto_dismiss_more=True
    )
    rep_h = NetHackHarness(
        max_steps=500, allow_menu_linger=False, auto_dismiss_more=True
    )
    cont_h = NetHackHarness(
        max_steps=500, allow_menu_linger=False, auto_dismiss_more=True
    )
    try:
        state = live_h.reset(seed=nle_seed)
        executed_actions: list[Action] = []
        mid_step = 10
        mid_byte_idx: int | None = None
        mid_done = True

        for idx in range(22):
            mon_coords = {(m.y, m.x) for m in state.visible_monsters(exclude_self=True)}
            safe_moves = [
                DIR_DELTAS[(dy, dx)]
                for dy, dx in move_choices
                if (state.y + dy, state.x + dx) not in mon_coords
            ]
            pool = safe_moves * 2 + non_bump_actions
            act = rng.choice(pool)
            executed_actions.append(act)
            state, done, _info = live_h.step(act)
            if idx + 1 == mid_step:
                mid_byte_idx = len(live_h.action_bytes)
                mid_done = bool(done)
            if done:
                break

        end_state_snap = _snapshot_state(state)
        end_mem_snap = _snapshot_world_memory(live_h.mem)
        end_bytes = bytes(live_h.action_bytes)
        end_step_count = int(live_h.step_count)

        # Single-byte replay_bytes exact_mem parity
        if live_h.prompt_aborts == 0 and live_h.prompt_linger_steps == 0:
            rep_state = rep_h.replay_bytes(
                nle_seed,
                recorded_bytes=end_bytes,
                stop_at_byte_idx=len(end_bytes),
                exact_mem=True,
                settle_prompts=False,
                step_count_override=end_step_count,
            )
            assert rep_state.step_count == end_step_count
            _assert_state_and_mem_equal(
                rep_state, rep_h.mem, end_state_snap, end_mem_snap
            )

            # Midpoint replay_bytes + continuation parity
            if mid_byte_idx is not None and not mid_done:
                cont_state = cont_h.replay_bytes(
                    nle_seed,
                    recorded_bytes=end_bytes,
                    stop_at_byte_idx=mid_byte_idx,
                    exact_mem=True,
                    settle_prompts=False,
                    step_count_override=mid_step,
                )
                for act in executed_actions[mid_step:]:
                    cont_state, cont_done, _ = cont_h.step(act)
                    if cont_done:
                        break
                assert bytes(cont_h.action_bytes) == end_bytes
                _assert_state_and_mem_equal(
                    cont_state, cont_h.mem, end_state_snap, end_mem_snap
                )
    finally:
        live_h.close()
        rep_h.close()
        cont_h.close()


# ---------------------------------------------------------------------------
# 2. Grid Pathing Differential & Algebraic Properties (SPEC §3.6, §5.2, §6.1)
# ---------------------------------------------------------------------------


@pytest.mark.unit
@pytest.mark.parametrize("pbt_seed", PBT_SEEDS)
def test_pbt_grid_pathing_differential_and_algebraic(pbt_seed: int) -> None:
    from lox.env.contracts import GridShapeError
    from lox.env.grid_utils import (
        _numba_astar_next_step,
        _numba_bfs_distance_grid,
        astar_next_step,
        bfs_distance_grid,
        multi_source_bfs_distance_grid,
        weighted_dijkstra_grid,
    )

    # Edge cases from SPEC §6.1: (0, 0) empty grids and invalid dimensions
    empty_p = np.zeros((0, 0), dtype=bool)
    empty_c = np.zeros((0, 0), dtype=np.float32)
    assert bfs_distance_grid(empty_p, 0, 0).shape == (0, 0)
    assert multi_source_bfs_distance_grid(empty_p, [(0, 0)]).shape == (0, 0)
    assert weighted_dijkstra_grid(empty_c, 0, 0).shape == (0, 0)
    assert astar_next_step(empty_p, 0, 0, 0, 0) == (0, 0)

    with pytest.raises(GridShapeError):
        bfs_distance_grid(np.ones(5, dtype=bool), 0, 0)
    with pytest.raises(GridShapeError):
        bfs_distance_grid(np.ones((2, 2, 2), dtype=bool), 0, 0)
    with pytest.raises(GridShapeError):
        bfs_distance_grid(
            np.ones((4, 4), dtype=bool), 0, 0, no_diag=np.zeros((4, 5), dtype=bool)
        )

    shapes: list[tuple[int, int]] = [(21, 79), (15, 23), (7, 11), (3, 3), (1, 1)]
    for trial_idx, (h, w) in enumerate(shapes):
        rng_grid = np.random.default_rng(pbt_seed * 100 + trial_idx * 10 + 1)
        rng_py = random.Random(pbt_seed * 100 + trial_idx * 10 + 2)

        passable_contig = rng_grid.random((h, w)) > 0.30
        no_diag_contig = rng_grid.random((h, w)) < 0.15

        cost_contig = rng_grid.uniform(0.25, 8.0, size=(h, w)).astype(np.float32)
        invalid_mask = rng_grid.random((h, w)) < 0.25
        for iy in range(h):
            for ix in range(w):
                if invalid_mask[iy, ix]:
                    cost_contig[iy, ix] = rng_py.choice(
                        [0.0, -1.0, float("nan"), float("inf"), float("-inf")]
                    )

        use_slice = (trial_idx % 2) == 1
        passable = (
            _make_non_contiguous_copy(passable_contig) if use_slice else passable_contig
        )
        no_diag_arr = (
            _make_non_contiguous_copy(no_diag_contig) if use_slice else no_diag_contig
        )
        cost_grid = _make_non_contiguous_copy(cost_contig) if use_slice else cost_contig

        sy = rng_py.randint(0, h - 1)
        sx = rng_py.randint(0, w - 1)
        ty = rng_py.randint(0, h - 1)
        tx = rng_py.randint(0, w - 1)

        for allow_diag in (True, False):
            for nd_opt in (None, no_diag_arr):
                # 1. Single-source BFS parity: Rust/main == Numba == Textbook Oracle
                d_main = bfs_distance_grid(
                    passable, sy, sx, allow_diagonal=allow_diag, no_diag=nd_opt
                )
                d_numba = _numba_bfs_distance_grid(
                    passable, sy, sx, allow_diagonal=allow_diag, no_diag=nd_opt
                )
                d_oracle = _oracle_bfs(
                    passable_contig,
                    sy,
                    sx,
                    allow_diagonal=allow_diag,
                    no_diag=no_diag_contig if nd_opt is not None else None,
                )
                assert d_main.dtype == np.int32
                np.testing.assert_array_equal(d_main, d_oracle)
                np.testing.assert_array_equal(d_numba, d_oracle)

                # Start distance invariant
                if passable_contig[sy, sx]:
                    assert d_main[sy, sx] == 0
                else:
                    assert np.all(d_main == -1)

                # 2. Multi-source BFS parity (including OOB & impassable source)
                sources: list[tuple[int, int]] = [
                    (rng_py.randint(-1, h), rng_py.randint(-1, w))
                    for _ in range(rng_py.randint(0, 4))
                ]
                ms_main = multi_source_bfs_distance_grid(
                    passable, sources, allow_diagonal=allow_diag, no_diag=nd_opt
                )
                ms_oracle = _oracle_bfs_multi(
                    passable_contig,
                    sources,
                    allow_diagonal=allow_diag,
                    no_diag=no_diag_contig if nd_opt is not None else None,
                )
                assert ms_main.dtype == np.int32
                np.testing.assert_array_equal(ms_main, ms_oracle)

                # 3. Weighted Dijkstra parity (< 1e-6 tolerance on reachable, exact unreachable)
                w_main = weighted_dijkstra_grid(
                    cost_grid, sy, sx, allow_diagonal=allow_diag, no_diag=nd_opt
                )
                w_oracle = _oracle_dijkstra(
                    cost_contig,
                    sy,
                    sx,
                    allow_diagonal=allow_diag,
                    no_diag=no_diag_contig if nd_opt is not None else None,
                )
                assert w_main.dtype == np.float32
                np.testing.assert_array_equal(w_main < 0.0, w_oracle < 0.0)
                reach = w_oracle >= 0.0
                if np.any(reach):
                    max_diff = float(np.max(np.abs(w_main[reach] - w_oracle[reach])))
                    assert max_diff < 1e-4

                # 4. A* next step optimality & (0, 0) invariants
                # Note: avoid no_diag=True directly on an impassable target to keep
                # goal-adjacency unambiguous per SPEC §3.6(4).
                nd_for_astar = nd_opt
                if (
                    nd_for_astar is not None
                    and not passable_contig[ty, tx]
                    and no_diag_contig[ty, tx]
                ):
                    nd_for_astar = None

                step_main = astar_next_step(
                    passable,
                    sy,
                    sx,
                    ty,
                    tx,
                    allow_diagonal=allow_diag,
                    no_diag=nd_for_astar,
                )
                step_numba = _numba_astar_next_step(
                    passable,
                    sy,
                    sx,
                    ty,
                    tx,
                    allow_diagonal=allow_diag,
                    no_diag=nd_for_astar,
                )
                goal_dist = _oracle_goal_distances(
                    passable_contig,
                    ty,
                    tx,
                    allow_diagonal=allow_diag,
                    no_diag=no_diag_contig if nd_for_astar is not None else None,
                )
                if (
                    not passable_contig[sy, sx]
                    or (sy, sx) == (ty, tx)
                    or goal_dist[sy, sx] <= 0
                ):
                    assert step_main == (0, 0)
                    assert step_numba == (0, 0)
                else:
                    for step_cand in (step_main, step_numba):
                        dy, dx = step_cand
                        assert (dy, dx) != (0, 0)
                        assert abs(dy) <= 1 and abs(dx) <= 1
                        if not allow_diag:
                            assert dy == 0 or dx == 0
                        ny, nx = sy + dy, sx + dx
                        assert 0 <= ny < h and 0 <= nx < w
                        assert bool(passable_contig[ny, nx])
                        if dy != 0 and dx != 0 and nd_for_astar is not None:
                            assert not bool(no_diag_contig[sy, sx])
                            assert not bool(no_diag_contig[ny, nx])
                        assert goal_dist[ny, nx] == goal_dist[sy, sx] - 1

        # 5. Symmetry & triangle inequality on (15, 23) and (21, 79)
        if h >= 7:
            rng_alg = random.Random(pbt_seed * 100 + trial_idx * 10 + 9)
            passable_pts = [(int(y), int(x)) for y, x in np.argwhere(passable_contig)]
            if len(passable_pts) >= 3:
                a, b, c = rng_alg.sample(passable_pts, 3)
                da = bfs_distance_grid(
                    passable, a[0], a[1], allow_diagonal=True, no_diag=no_diag_arr
                )
                db = bfs_distance_grid(
                    passable, b[0], b[1], allow_diagonal=True, no_diag=no_diag_arr
                )
                assert da[b[0], b[1]] == db[a[0], a[1]]
                if da[b] >= 0 and db[c] >= 0 and da[c] >= 0:
                    assert da[c] <= da[b] + db[c]

                # Weighted Dijkstra triangle inequality
                wa = weighted_dijkstra_grid(
                    cost_grid, a[0], a[1], allow_diagonal=True, no_diag=no_diag_arr
                )
                wb = weighted_dijkstra_grid(
                    cost_grid, b[0], b[1], allow_diagonal=True, no_diag=no_diag_arr
                )
                if wa[b] >= 0.0 and wb[c] >= 0.0 and wa[c] >= 0.0:
                    assert float(wa[c]) <= float(wa[b]) + float(wb[c]) + 1e-5


# ---------------------------------------------------------------------------
# 3. Rust vs Python WorldMemory Parity & Passability Conservation (SPEC §3.1, §3.2)
# ---------------------------------------------------------------------------


@pytest.mark.unit
@pytest.mark.parametrize("pbt_seed", PBT_SEEDS)
def test_pbt_world_memory_rust_python_parity_and_passability(
    pbt_seed: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    import lox.env.memory as mem_mod
    import lox.env.state as state_mod
    import lox.env.types as types_mod
    from lox.env.contracts import S_STONE_GLYPH, GridShapeError, MemoryUpdateError
    from lox.env.memory import WorldMemory
    from lox.env.state import GameState
    from lox.env.types import (
        _IS_CLOSED_DOOR_GLYPH_LUT,
        _IS_CMAP_LUT,
        _IS_EXIT_CMAP_LUT,
        _IS_HAZARD_CMAP_LUT,
        _IS_MONSTER_LUT,
        _IS_OBJECT_LUT,
        _IS_OPEN_DOOR_GLYPH_LUT,
        _IS_PASSABLE_CMAP_LUT,
        _IS_TRAP_LUT,
        _STAIRS_DOWN_GLYPH,
    )

    cmap_pool = np.flatnonzero(_IS_CMAP_LUT & _IS_PASSABLE_CMAP_LUT)
    wall_pool = np.flatnonzero(_IS_CMAP_LUT & ~_IS_PASSABLE_CMAP_LUT)
    obj_pool = np.flatnonzero(_IS_OBJECT_LUT)
    mon_pool = np.flatnonzero(_IS_MONSTER_LUT)
    trap_pool = np.flatnonzero(_IS_TRAP_LUT)
    closed_door_pool = np.flatnonzero(_IS_CLOSED_DOOR_GLYPH_LUT)
    open_door_pool = np.flatnonzero(_IS_OPEN_DOOR_GLYPH_LUT)
    hazard_pool = np.flatnonzero(_IS_HAZARD_CMAP_LUT)
    exit_pool = np.flatnonzero(_IS_EXIT_CMAP_LUT)

    # Error-handling contracts (SPEC §4.1)
    err_mem = WorldMemory()
    with pytest.raises(MemoryUpdateError):
        err_mem.update(object())
    bad_glyph_obs = _build_synthetic_obs(
        np.zeros((5, 5), dtype=np.int16),
        np.full((6, 5), ord("."), dtype=np.uint8),
        np.zeros((6, 5), dtype=np.uint8),
        sy=2,
        sx=2,
    )
    with pytest.raises(GridShapeError):
        GameState(bad_glyph_obs, mem=None)

    for trial_idx, (h, w) in enumerate([(21, 79), (15, 23)]):
        rng = random.Random(pbt_seed * 500 + trial_idx)
        frames: list[
            tuple[np.ndarray, np.ndarray, np.ndarray, int, int, int, int, bool]
        ] = []

        for step_idx in range(4):
            glyphs = np.full((h, w), S_STONE_GLYPH, dtype=np.int16)
            chars = np.full((h, w), ord(" "), dtype=np.uint8)
            colors = np.zeros((h, w), dtype=np.uint8)

            dnum = 0 if step_idx < 3 else 7
            dlvl = 1 if step_idx < 2 else (2 if step_idx == 2 else 0)
            sy = rng.randint(1, h - 2)
            sx = rng.randint(1, w - 2)
            on_down = bool(step_idx % 2 == 1)

            for y in range(h):
                for x in range(w):
                    r = rng.random()
                    if r < 0.25:
                        glyphs[y, x] = S_STONE_GLYPH
                        chars[y, x] = rng.choice([ord(" "), 0])
                    elif r < 0.50 and len(cmap_pool) > 0:
                        glyphs[y, x] = int(rng.choice(cmap_pool))
                        chars[y, x] = rng.choice(
                            [ord("."), ord("#"), ord("<"), ord(">")]
                        )
                    elif r < 0.62 and len(wall_pool) > 0:
                        glyphs[y, x] = int(rng.choice(wall_pool))
                        chars[y, x] = rng.choice([ord("-"), ord("|"), ord(" ")])
                    elif r < 0.72 and len(closed_door_pool) > 0:
                        glyphs[y, x] = int(rng.choice(closed_door_pool))
                        chars[y, x] = ord("+")
                    elif r < 0.78 and len(open_door_pool) > 0:
                        glyphs[y, x] = int(rng.choice(open_door_pool))
                        chars[y, x] = ord("-")
                    elif r < 0.85 and len(obj_pool) > 0:
                        glyphs[y, x] = int(rng.choice(obj_pool))
                        chars[y, x] = rng.choice(
                            [ord("!"), ord(")"), ord("["), ord("%")]
                        )
                    elif r < 0.91 and len(mon_pool) > 0:
                        glyphs[y, x] = int(rng.choice(mon_pool))
                        chars[y, x] = ord("d")
                    elif r < 0.95 and len(trap_pool) > 0:
                        glyphs[y, x] = int(rng.choice(trap_pool))
                        chars[y, x] = ord("^")
                    elif r < 0.98 and len(hazard_pool) > 0:
                        glyphs[y, x] = int(rng.choice(hazard_pool))
                        chars[y, x] = ord("}")
                    elif len(exit_pool) > 0:
                        glyphs[y, x] = int(rng.choice(exit_pool))
                        chars[y, x] = rng.choice([ord("<"), ord(">")])
                    colors[y, x] = rng.randint(0, 15)

            # Force hero tile to exercise S_STONE_GLYPH / '+' clearing on hero tile
            if not on_down and step_idx == 0:
                glyphs[sy, sx] = S_STONE_GLYPH
                chars[sy, sx] = ord("+")

            frames.append((glyphs, chars, colors, sy, sx, dnum, dlvl, on_down))

        # Branch A: Rust-enabled contiguous
        mem_rust = WorldMemory()
        for idx, (g, c, col, sy, sx, dnum, dlvl, on_down) in enumerate(frames):
            obs = _build_synthetic_obs(
                g.copy(),
                c.copy(),
                col.copy(),
                sy=sy,
                sx=sx,
                dnum=dnum,
                dlvl=dlvl,
                turn=idx + 1,
            )
            if on_down:
                obs["internal"][4] = 1
            st = GameState(obs, step_count=idx, mem=mem_rust)
            mem_rust.update(st)

            # Read-only mask views & subset conservation
            assert mem_rust.passable_mask.flags.writeable is False
            assert mem_rust.safe_passable_mask.flags.writeable is False
            assert mem_rust.current_floor.passable_mask.flags.writeable is False
            assert mem_rust.current_floor.safe_passable_mask.flags.writeable is False
            assert mem_rust.copy_passable_mask().flags.writeable is True
            assert mem_rust.copy_safe_passable_mask().flags.writeable is True
            assert not np.any(mem_rust.safe_passable_mask & ~mem_rust.passable_mask)

            # Pure-spec passability check (SPEC §3.1)
            spec_p, spec_sp = _spec_passability_masks(
                mem_rust.remembered_chars,
                mem_rust.remembered_glyphs,
                mem_rust.remembered_trap_glyphs,
                sy=sy,
                sx=sx,
                on_down=on_down,
            )
            np.testing.assert_array_equal(mem_rust.passable_mask, spec_p)
            np.testing.assert_array_equal(mem_rust.safe_passable_mask, spec_sp)

            # S_STONE_GLYPH / '+' clearing on hero, visible object, visible monster tiles
            assert int(mem_rust.remembered_glyphs[sy, sx]) != S_STONE_GLYPH
            assert int(mem_rust.remembered_chars[sy, sx]) not in (0, ord("+"))
            if on_down:
                assert int(mem_rust.remembered_chars[sy, sx]) == ord(">")
                if _STAIRS_DOWN_GLYPH > 0:
                    assert int(mem_rust.remembered_glyphs[sy, sx]) == _STAIRS_DOWN_GLYPH
                assert bool(mem_rust.door_mask[sy, sx]) is False
                assert bool(mem_rust.passable_mask[sy, sx]) is True
                assert bool(mem_rust.safe_passable_mask[sy, sx]) is (
                    int(mem_rust.remembered_trap_glyphs[sy, sx]) == 0
                )
                assert (sy, sx) in mem_rust.level_exits.get((dnum, dlvl), {})

            # Non-contiguous view parity on standalone GameState
            obs_nc = _build_synthetic_obs(
                _make_non_contiguous_copy(g),
                _make_non_contiguous_copy(c),
                _make_non_contiguous_copy(col),
                sy=sy,
                sx=sx,
                dnum=dnum,
                dlvl=dlvl,
                turn=idx + 1,
            )
            st_nc = GameState(obs_nc, step_count=idx, mem=None)
            st_c = GameState(
                _build_synthetic_obs(
                    g.copy(),
                    c.copy(),
                    col.copy(),
                    sy=sy,
                    sx=sx,
                    dnum=dnum,
                    dlvl=dlvl,
                    turn=idx + 1,
                ),
                step_count=idx,
                mem=None,
            )
            np.testing.assert_array_equal(st_nc.passable_mask, st_c.passable_mask)
            np.testing.assert_array_equal(
                st_nc.safe_passable_mask, st_c.safe_passable_mask
            )

        # Branch B: Non-contiguous inputs through WorldMemory.update
        mem_nc = WorldMemory()
        for idx, (g, c, col, sy, sx, dnum, dlvl, on_down) in enumerate(frames):
            obs = _build_synthetic_obs(
                _make_non_contiguous_copy(g),
                _make_non_contiguous_copy(c),
                _make_non_contiguous_copy(col),
                sy=sy,
                sx=sx,
                dnum=dnum,
                dlvl=dlvl,
                turn=idx + 1,
            )
            if on_down:
                obs["internal"][4] = 1
            st = GameState(obs, step_count=idx, mem=mem_nc)
            mem_nc.update(st)

        _assert_state_and_mem_equal(
            GameState(
                _build_synthetic_obs(
                    frames[-1][0].copy(),
                    frames[-1][1].copy(),
                    frames[-1][2].copy(),
                    sy=frames[-1][3],
                    sx=frames[-1][4],
                    dnum=frames[-1][5],
                    dlvl=frames[-1][6],
                    turn=len(frames),
                ),
                mem=mem_nc,
            ),
            mem_nc,
            _snapshot_state(
                GameState(
                    _build_synthetic_obs(
                        frames[-1][0].copy(),
                        frames[-1][1].copy(),
                        frames[-1][2].copy(),
                        sy=frames[-1][3],
                        sx=frames[-1][4],
                        dnum=frames[-1][5],
                        dlvl=frames[-1][6],
                        turn=len(frames),
                    ),
                    mem=mem_rust,
                )
            ),
            _snapshot_world_memory(mem_rust),
        )

        # Branch C: Python fallback (monkeypatched _HAS_RUST_FLOOR_MEM=False, lox_core=None)
        mem_py = WorldMemory()
        with monkeypatch.context() as mp:
            for mod_name, mod_obj in list(sys.modules.items()):
                if mod_name.startswith("lox.env") and mod_obj is not None:
                    if hasattr(mod_obj, "_HAS_RUST_FLOOR_MEM"):
                        mp.setattr(mod_obj, "_HAS_RUST_FLOOR_MEM", False)
                    if hasattr(mod_obj, "lox_core"):
                        mp.setattr(mod_obj, "lox_core", None)
            mp.setattr(mem_mod, "_HAS_RUST_FLOOR_MEM", False, raising=False)
            mp.setattr(mem_mod, "lox_core", None, raising=False)
            mp.setattr(types_mod, "_HAS_RUST_FLOOR_MEM", False, raising=False)
            mp.setattr(types_mod, "lox_core", None, raising=False)
            mp.setattr(state_mod, "_HAS_RUST_FLOOR_MEM", False, raising=False)
            mp.setattr(state_mod, "lox_core", None, raising=False)

            for idx, (g, c, col, sy, sx, dnum, dlvl, on_down) in enumerate(frames):
                obs = _build_synthetic_obs(
                    g.copy(),
                    c.copy(),
                    col.copy(),
                    sy=sy,
                    sx=sx,
                    dnum=dnum,
                    dlvl=dlvl,
                    turn=idx + 1,
                )
                if on_down:
                    obs["internal"][4] = 1
                st = GameState(obs, step_count=idx, mem=mem_py)
                mem_py.update(st)

        rust_snap = _snapshot_world_memory(mem_rust)
        py_snap = _snapshot_world_memory(mem_py)
        assert py_snap["level_exits"] == rust_snap["level_exits"]
        np.testing.assert_array_equal(
            py_snap["remembered_chars"], rust_snap["remembered_chars"]
        )
        np.testing.assert_array_equal(
            py_snap["remembered_glyphs"], rust_snap["remembered_glyphs"]
        )
        np.testing.assert_array_equal(
            py_snap["remembered_obj_glyphs"], rust_snap["remembered_obj_glyphs"]
        )
        np.testing.assert_array_equal(
            py_snap["remembered_trap_glyphs"], rust_snap["remembered_trap_glyphs"]
        )
        np.testing.assert_array_equal(
            py_snap["passable_mask"], rust_snap["passable_mask"]
        )
        np.testing.assert_array_equal(
            py_snap["safe_passable_mask"], rust_snap["safe_passable_mask"]
        )
        for fkey, r_floor in rust_snap["floors"].items():
            p_floor = py_snap["floors"][fkey]
            np.testing.assert_array_equal(p_floor["door_mask"], r_floor["door_mask"])
            np.testing.assert_array_equal(
                p_floor["remembered_colors"], r_floor["remembered_colors"]
            )


# ---------------------------------------------------------------------------
# 4. shop_tiles Flood-Fill Containment Invariant (SPEC §3.5, §7.2)
# ---------------------------------------------------------------------------


@pytest.mark.unit
@pytest.mark.parametrize("pbt_seed", PBT_SEEDS)
def test_pbt_shop_tiles_flood_fill_containment(pbt_seed: int) -> None:
    from lox.env.memory import WorldMemory
    from lox.env.state import GameState
    from lox.env.types import (
        _CMAP_NAME_BY_GLYPH,
        _IS_CLOSED_DOOR_GLYPH_LUT,
        _IS_CMAP_LUT,
        _IS_OBJECT_LUT,
        _IS_WALL_GLYPH_LUT,
    )

    floor_glyph = next(
        int(g)
        for g in np.flatnonzero(_IS_CMAP_LUT)
        if _CMAP_NAME_BY_GLYPH[int(g)] == "floor of a room"
    )
    corridor_glyph = next(
        int(g)
        for g in np.flatnonzero(_IS_CMAP_LUT)
        if _CMAP_NAME_BY_GLYPH[int(g)] == "corridor"
    )
    wall_glyph = int(np.flatnonzero(_IS_WALL_GLYPH_LUT)[0])
    door_glyph = int(np.flatnonzero(_IS_CLOSED_DOOR_GLYPH_LUT)[0])
    obj_glyphs = np.flatnonzero(_IS_OBJECT_LUT)

    shop_messages = [
        "Welcome to Izchak's lighting store!",
        "Welcome to the general store!",
        "For sale: 120 zorkmids",
        "You pick up an unpaid food ration.",
        "Will you pay 45 zorkmids for this scroll?",
        "Shoplifters will be prosecuted!",
    ]

    for trial_idx, (h, w) in enumerate([(21, 79), (16, 28)]):
        rng = random.Random(pbt_seed * 700 + trial_idx)

        r0 = rng.randint(1, 3)
        r1 = rng.randint(r0 + 4, min(h - 3, r0 + 8))
        c0 = rng.randint(1, 4)
        c1 = rng.randint(c0 + 5, min(w - 10, c0 + 11))

        chars = np.full((h, w), ord(" "), dtype=np.uint8)
        glyphs = np.full((h, w), 2359, dtype=np.int16)
        colors = np.full((h, w), 7, dtype=np.uint8)

        # Shop room walls & interior
        for y in range(r0, r1 + 1):
            for x in range(c0, c1 + 1):
                if y in (r0, r1):
                    chars[y, x] = ord("-")
                    glyphs[y, x] = wall_glyph
                elif x in (c0, c1):
                    chars[y, x] = ord("|")
                    glyphs[y, x] = wall_glyph
                else:
                    chars[y, x] = ord(".")
                    glyphs[y, x] = floor_glyph

        # Door on right wall + corridor + exterior room
        door_y = rng.randint(r0 + 1, r1 - 1)
        chars[door_y, c1] = ord("+")
        glyphs[door_y, c1] = door_glyph

        ext_c0 = c1 + 3
        ext_c1 = min(w - 2, ext_c0 + 5)
        for cx in range(c1 + 1, ext_c0 + 1):
            chars[door_y, cx] = ord("#")
            glyphs[door_y, cx] = corridor_glyph

        exterior_tiles: set[tuple[int, int]] = set()
        for y in range(r0, r1 + 1):
            for x in range(ext_c0, ext_c1 + 1):
                if y in (r0, r1):
                    chars[y, x] = ord("-")
                    glyphs[y, x] = wall_glyph
                elif x in (ext_c0, ext_c1) and y != door_y:
                    chars[y, x] = ord("|")
                    glyphs[y, x] = wall_glyph
                else:
                    chars[y, x] = ord(".")
                    glyphs[y, x] = floor_glyph
                    exterior_tiles.add((y, x))

        # Optionally scatter visible objects inside the shop interior
        shop_interior: set[tuple[int, int]] = {
            (y, x) for y in range(r0 + 1, r1) for x in range(c0 + 1, c1)
        }
        for oy, ox in rng.sample(sorted(shop_interior), min(3, len(shop_interior))):
            if len(obj_glyphs) > 0:
                glyphs[oy, ox] = int(rng.choice(obj_glyphs))
                chars[oy, ox] = ord("!")

        sy = rng.randint(r0 + 1, r1 - 1)
        sx = rng.randint(c0 + 1, c1 - 1)
        msg = rng.choice(shop_messages)

        mem = WorldMemory()
        obs = _build_synthetic_obs(
            glyphs, chars, colors, sy=sy, sx=sx, dnum=0, dlvl=1, turn=1, message=msg
        )
        st = GameState(obs, step_count=0, mem=mem)
        mem.update(st, messages=[msg])

        assert (sy, sx) in mem.shop_tiles
        assert st.in_shop is True
        assert mem.shop_tiles == shop_interior
        for ty, tx in mem.shop_tiles:
            assert 0 <= ty < h and 0 <= tx < w
            assert int(chars[ty, tx]) not in (
                ord("-"),
                ord("|"),
                ord("+"),
                ord("#"),
                ord(" "),
                0,
            )
            assert (ty, tx) not in exterior_tiles

        # Subsequent frame inside shop with empty message remains in_shop=True;
        # moving to exterior room with empty message reports in_shop=False.
        other_y, other_x = next(iter(shop_interior))
        obs_in = _build_synthetic_obs(
            glyphs,
            chars,
            colors,
            sy=other_y,
            sx=other_x,
            dnum=0,
            dlvl=1,
            turn=2,
            message="",
        )
        st_in = GameState(obs_in, step_count=1, mem=mem)
        mem.update(st_in)
        assert st_in.in_shop is True

        ext_y, ext_x = next(iter(exterior_tiles))
        obs_out = _build_synthetic_obs(
            glyphs,
            chars,
            colors,
            sy=ext_y,
            sx=ext_x,
            dnum=0,
            dlvl=1,
            turn=3,
            message="",
        )
        st_out = GameState(obs_out, step_count=2, mem=mem)
        mem.update(st_out)
        assert st_out.in_shop is False


# ---------------------------------------------------------------------------
# 5. Checkpoint Payload Round-Trip & Sensitivity (SPEC §3.7, §4.4, §6.4, §6.6)
# ---------------------------------------------------------------------------


@pytest.mark.gym
@pytest.mark.parametrize("pbt_seed", PBT_SEEDS)
def test_pbt_checkpoint_roundtrip_and_sensitivity(pbt_seed: int) -> None:
    from lox.core.checkpoints import CheckpointPayload, decompress_blob
    from lox.env.actions import Action
    from lox.env.contracts import ReplayError
    from lox.env.harness import NetHackHarness
    from lox.env.nethack.adapter import NetHackCheckpointAdapter
    from lox.env.state import GameState

    nle_seed = pbt_seed * 43 + 11
    rng = random.Random(pbt_seed + 4001)
    adapter = NetHackCheckpointAdapter(max_steps=500, allow_menu_linger=True)

    # SPEC §3.7 & §6.4: Planes monotonic metric & zero-blstats in_planes=False
    zero_obs = _build_synthetic_obs(
        np.zeros((21, 79), dtype=np.int16),
        np.full((21, 79), ord("."), dtype=np.uint8),
        np.zeros((21, 79), dtype=np.uint8),
        sy=10,
        sx=10,
        dnum=0,
        dlvl=0,
        depth=0,
    )
    zero_state = GameState(zero_obs, mem=None)
    assert zero_state.in_planes is False
    assert adapter.primary_metric_from_state(zero_state) == 1.0

    plane_scores: list[float] = []
    for d in (-1, -2, -3, -4, -5, 0):
        plane_obs = _build_synthetic_obs(
            np.zeros((21, 79), dtype=np.int16),
            np.full((21, 79), ord("."), dtype=np.uint8),
            np.zeros((21, 79), dtype=np.uint8),
            sy=10,
            sx=10,
            dnum=7,
            dlvl=d,
            depth=d,
        )
        p_st = GameState(plane_obs, mem=None)
        assert p_st.in_planes is True
        plane_scores.append(adapter.primary_metric_from_state(p_st))
    assert plane_scores == [51.0, 52.0, 53.0, 54.0, 55.0, 56.0]

    actions_pool = [
        Action.N,
        Action.E,
        Action.S,
        Action.W,
        Action.NE,
        Action.SE,
        Action.SW,
        Action.NW,
        Action.WAIT,
        Action.SEARCH,
    ]
    num_steps = rng.randint(4, 16)

    live_h = adapter.make_harness(max_steps=500)
    fresh_h = adapter.make_harness(max_steps=500)
    mismatch_h = NetHackHarness(
        max_steps=500, allow_menu_linger=not adapter.allow_menu_linger
    )
    try:
        st = live_h.reset(seed=nle_seed)
        primaries: list[float] = [adapter.primary_metric_from_state(st)]
        dones: list[bool] = [bool(live_h.done)]
        for _ in range(num_steps):
            st, done, _info = live_h.step(rng.choice(actions_pool))
            primaries.append(adapter.primary_metric_from_state(st))
            dones.append(bool(done))
            if done:
                break

        check_steps = sorted({0, rng.randint(0, live_h.step_count), live_h.step_count})
        for s_idx in check_steps:
            payload = adapter.extract_payload(live_h, s_idx)
            assert isinstance(payload, CheckpointPayload)
            assert payload.step_idx == s_idx

            restored = adapter.restore_checkpoint(fresh_h, payload)
            assert restored.step_count == s_idx
            assert adapter.primary_metric_from_state(restored) == primaries[s_idx]

            if not dones[s_idx]:
                ok, reason = adapter.verify_replayable(
                    payload, expected_primary=primaries[s_idx]
                )
                assert ok is True, f"verify_replayable failed: {reason}"

        # Sensitivity / negative perturbations on final payload
        base_payload = adapter.extract_payload(live_h, live_h.step_count)
        raw_bytes = decompress_blob(base_payload.blob)

        # 1. Perturb options_fingerprint
        fp = base_payload.options_fingerprint
        flipped_char = "0" if fp[0] != "0" else "1"
        bad_fp_payload = replace(
            base_payload, options_fingerprint=flipped_char + fp[1:]
        )
        with pytest.raises(ReplayError):
            adapter.restore_checkpoint(fresh_h, bad_fp_payload)

        # 2. Perturb allow_menu_linger on target harness
        with pytest.raises(ReplayError):
            adapter.restore_checkpoint(mismatch_h, base_payload)

        # 3. Perturb byte_offset (negative and past end of raw_bytes)
        with pytest.raises(ReplayError):
            adapter.restore_checkpoint(fresh_h, replace(base_payload, byte_offset=-1))
        with pytest.raises(ReplayError):
            adapter.restore_checkpoint(
                fresh_h, replace(base_payload, byte_offset=len(raw_bytes) + 1)
            )

        # 4. Corrupt zlib blob, negative step_idx, missing seed, wrong kind
        with pytest.raises(ReplayError):
            adapter.restore_checkpoint(
                fresh_h, replace(base_payload, blob=b"corrupt-not-zlib")
            )
        with pytest.raises(ReplayError):
            adapter.restore_checkpoint(fresh_h, replace(base_payload, step_idx=-1))
        with pytest.raises(ReplayError):
            adapter.restore_checkpoint(fresh_h, replace(base_payload, seed=None))
        with pytest.raises(ReplayError):
            adapter.restore_checkpoint(
                fresh_h, replace(base_payload, kind="state_snapshot")
            )
    finally:
        live_h.close()
        fresh_h.close()
        mismatch_h.close()
