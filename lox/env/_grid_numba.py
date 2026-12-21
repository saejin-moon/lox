"""Lazy Numba/Python fallback kernels for 2D grid pathfinding."""

from __future__ import annotations

import heapq
import math
from collections.abc import Sequence

import numpy as np
from numba import njit

from lox.env.contracts import (
    UNREACHABLE_FLOAT_DIST,
    UNREACHABLE_INT_DIST,
    Coord,
    PathDelta,
)

_DUMMY_NO_DIAG = np.zeros((1, 1), dtype=np.bool_)


@njit(cache=True)
def _bfs_kernel(
    passable: np.ndarray,
    sy: int,
    sx: int,
    allow_diagonal: bool,
    has_no_diag: bool,
    no_diag: np.ndarray,
) -> np.ndarray:
    h, w = passable.shape
    dist = np.full((h, w), -1, dtype=np.int32)
    if h == 0 or w == 0:
        return dist
    if sy < 0 or sy >= h or sx < 0 or sx >= w or not passable[sy, sx]:
        return dist

    n_cells = h * w
    qy = np.empty(n_cells, dtype=np.int32)
    qx = np.empty(n_cells, dtype=np.int32)
    head = 0
    tail = 0
    dist[sy, sx] = 0
    qy[tail] = sy
    qx[tail] = sx
    tail += 1

    dys = (-1, 1, 0, 0, -1, -1, 1, 1)
    dxs = (0, 0, -1, 1, -1, 1, -1, 1)
    n_dirs = 8 if allow_diagonal else 4

    while head < tail:
        cy = qy[head]
        cx = qx[head]
        head += 1
        cd = dist[cy, cx] + 1
        for i in range(n_dirs):
            ny = cy + dys[i]
            nx = cx + dxs[i]
            if 0 <= ny < h and 0 <= nx < w:
                if dist[ny, nx] == -1 and passable[ny, nx]:
                    if i >= 4 and has_no_diag and (no_diag[cy, cx] or no_diag[ny, nx]):
                        continue
                    dist[ny, nx] = cd
                    qy[tail] = ny
                    qx[tail] = nx
                    tail += 1
    return dist


@njit(cache=True)
def _multi_bfs_kernel(
    passable: np.ndarray,
    src_ys: np.ndarray,
    src_xs: np.ndarray,
    allow_diagonal: bool,
    has_no_diag: bool,
    no_diag: np.ndarray,
) -> np.ndarray:
    h, w = passable.shape
    dist = np.full((h, w), -1, dtype=np.int32)
    if h == 0 or w == 0 or len(src_ys) == 0:
        return dist

    n_cells = h * w
    qy = np.empty(n_cells, dtype=np.int32)
    qx = np.empty(n_cells, dtype=np.int32)
    head = 0
    tail = 0
    for idx in range(len(src_ys)):
        sy = int(src_ys[idx])
        sx = int(src_xs[idx])
        if 0 <= sy < h and 0 <= sx < w and passable[sy, sx] and dist[sy, sx] == -1:
            dist[sy, sx] = 0
            qy[tail] = sy
            qx[tail] = sx
            tail += 1

    dys = (-1, 1, 0, 0, -1, -1, 1, 1)
    dxs = (0, 0, -1, 1, -1, 1, -1, 1)
    n_dirs = 8 if allow_diagonal else 4

    while head < tail:
        cy = qy[head]
        cx = qx[head]
        head += 1
        cd = dist[cy, cx] + 1
        for i in range(n_dirs):
            ny = cy + dys[i]
            nx = cx + dxs[i]
            if 0 <= ny < h and 0 <= nx < w:
                if dist[ny, nx] == -1 and passable[ny, nx]:
                    if i >= 4 and has_no_diag and (no_diag[cy, cx] or no_diag[ny, nx]):
                        continue
                    dist[ny, nx] = cd
                    qy[tail] = ny
                    qx[tail] = nx
                    tail += 1
    return dist


@njit(cache=True)
def _astar_kernel(
    passable: np.ndarray,
    sy: int,
    sx: int,
    ty: int,
    tx: int,
    allow_diagonal: bool,
    has_no_diag: bool,
    no_diag: np.ndarray,
) -> tuple[int, int]:
    h, w = passable.shape
    if sy == ty and sx == tx:
        return (0, 0)
    if (
        h == 0
        or w == 0
        or sy < 0
        or sy >= h
        or sx < 0
        or sx >= w
        or ty < 0
        or ty >= h
        or tx < 0
        or tx >= w
        or not passable[sy, sx]
    ):
        return (0, 0)

    n_cells = h * w
    dist = np.full((h, w), -1, dtype=np.int32)
    qy = np.empty(n_cells, dtype=np.int32)
    qx = np.empty(n_cells, dtype=np.int32)
    head = 0
    tail = 0

    dist[ty, tx] = 0
    qy[tail] = ty
    qx[tail] = tx
    tail += 1

    dys = (-1, 1, 0, 0, -1, -1, 1, 1)
    dxs = (0, 0, -1, 1, -1, 1, -1, 1)
    n_dirs = 8 if allow_diagonal else 4

    while head < tail:
        cy = qy[head]
        cx = qx[head]
        head += 1
        if cy == sy and cx == sx:
            break
        cd = dist[cy, cx] + 1
        for i in range(n_dirs):
            ny = cy + dys[i]
            nx = cx + dxs[i]
            if 0 <= ny < h and 0 <= nx < w:
                if dist[ny, nx] == -1 and (passable[ny, nx] or (ny == sy and nx == sx)):
                    if i >= 4 and has_no_diag and (no_diag[cy, cx] or no_diag[ny, nx]):
                        continue
                    dist[ny, nx] = cd
                    qy[tail] = ny
                    qx[tail] = nx
                    tail += 1

    start_dist = dist[sy, sx]
    if start_dist <= 0:
        return (0, 0)

    best_dist = start_dist
    best_dy = 0
    best_dx = 0
    for i in range(n_dirs):
        ny = sy + dys[i]
        nx = sx + dxs[i]
        if 0 <= ny < h and 0 <= nx < w:
            d = dist[ny, nx]
            if d >= 0 and d < best_dist and passable[ny, nx]:
                if i >= 4 and has_no_diag and (no_diag[sy, sx] or no_diag[ny, nx]):
                    continue
                best_dist = d
                best_dy = dys[i]
                best_dx = dxs[i]
    return (best_dy, best_dx)


def fallback_bfs_distance_grid(
    passable: np.ndarray,
    sy: int,
    sx: int,
    allow_diagonal: bool = True,
    no_diag: np.ndarray | None = None,
) -> np.ndarray:
    """Runs Numba-accelerated single-source BFS distance transform."""
    has_nd = no_diag is not None
    nd = no_diag if no_diag is not None else _DUMMY_NO_DIAG
    return _bfs_kernel(passable, int(sy), int(sx), bool(allow_diagonal), has_nd, nd)


def fallback_multi_source_bfs_distance_grid(
    passable: np.ndarray,
    sources: Sequence[Coord],
    allow_diagonal: bool = True,
    no_diag: np.ndarray | None = None,
) -> np.ndarray:
    """Runs Numba-accelerated multi-source BFS distance transform."""
    h, w = passable.shape
    if h == 0 or w == 0 or not sources:
        return np.full((h, w), UNREACHABLE_INT_DIST, dtype=np.int32)
    src_ys = np.array([int(s[0]) for s in sources], dtype=np.int32)
    src_xs = np.array([int(s[1]) for s in sources], dtype=np.int32)
    has_nd = no_diag is not None
    nd = no_diag if no_diag is not None else _DUMMY_NO_DIAG
    return _multi_bfs_kernel(passable, src_ys, src_xs, bool(allow_diagonal), has_nd, nd)


def fallback_astar_next_step(
    passable: np.ndarray,
    sy: int,
    sx: int,
    ty: int,
    tx: int,
    allow_diagonal: bool = True,
    no_diag: np.ndarray | None = None,
) -> PathDelta:
    """Runs Numba-accelerated shortest-path first-step query."""
    has_nd = no_diag is not None
    nd = no_diag if no_diag is not None else _DUMMY_NO_DIAG
    dy, dx = _astar_kernel(
        passable,
        int(sy),
        int(sx),
        int(ty),
        int(tx),
        bool(allow_diagonal),
        has_nd,
        nd,
    )
    return (int(dy), int(dx))


def fallback_weighted_dijkstra_grid(
    cost_grid: np.ndarray,
    sy: int,
    sx: int,
    allow_diagonal: bool = True,
    no_diag: np.ndarray | None = None,
) -> np.ndarray:
    """Exact Python binary-heap Dijkstra matching `lox_core.fast_weighted_dijkstra_grid`."""
    h, w = cost_grid.shape
    dist = np.full((h, w), UNREACHABLE_FLOAT_DIST, dtype=np.float32)
    if h == 0 or w == 0 or not (0 <= sy < h and 0 <= sx < w):
        return dist
    start_cost = float(cost_grid[sy, sx])
    if not math.isfinite(start_cost) or start_cost <= 0.0:
        return dist

    dist[sy, sx] = np.float32(0.0)
    heap: list[tuple[float, int]] = [(0.0, sy * w + sx)]
    dys = (-1, 1, 0, 0, -1, -1, 1, 1)
    dxs = (0, 0, -1, 1, -1, 1, -1, 1)
    n_dirs = 8 if allow_diagonal else 4

    while heap:
        cd, idx = heapq.heappop(heap)
        if cd > float(dist[idx // w, idx % w]):
            continue
        cy, cx = divmod(idx, w)
        for i in range(n_dirs):
            ny = cy + dys[i]
            nx = cx + dxs[i]
            if not (0 <= ny < h and 0 <= nx < w):
                continue
            step_cost = float(cost_grid[ny, nx])
            if not math.isfinite(step_cost) or step_cost <= 0.0:
                continue
            if (
                i >= 4
                and no_diag is not None
                and (bool(no_diag[cy, cx]) or bool(no_diag[ny, nx]))
            ):
                continue
            ndist = float(np.float32(cd + step_cost))
            cur = float(dist[ny, nx])
            if cur < 0.0 or ndist < cur:
                dist[ny, nx] = np.float32(ndist)
                heapq.heappush(heap, (ndist, ny * w + nx))
    return dist
