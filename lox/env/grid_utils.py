"""2D grid pathfinding facade dispatching to Rust `lox_core` with Numba/Python fallback."""

from __future__ import annotations

import logging
import math
from collections.abc import Sequence
from typing import Any

import numpy as np

from lox.env._grid_numba import (
    fallback_astar_next_step,
    fallback_bfs_distance_grid,
    fallback_multi_source_bfs_distance_grid,
    fallback_weighted_dijkstra_grid,
)
from lox.env.contracts import (
    MAX_PATH_GRID_DIM,
    UNREACHABLE_FLOAT_DIST,
    UNREACHABLE_INT_DIST,
    Coord,
    GridShapeError,
    PathDelta,
)

_LOG = logging.getLogger(__name__)

lox_core: Any = None
HAS_RUST_CORE: bool = False
try:
    import lox_core as _lox_core_mod  # type: ignore[import-not-found]

    lox_core = _lox_core_mod
    HAS_RUST_CORE = True
except ImportError:
    lox_core = None
    HAS_RUST_CORE = False


def _validate_and_coerce_2d(
    arr: np.ndarray, dtype: Any, name: str
) -> tuple[np.ndarray, int, int]:
    a = np.asarray(arr)
    if a.ndim != 2:
        raise GridShapeError(
            f"{name} must be a 2D array, got {a.ndim}D shape={a.shape}"
        )
    h, w = int(a.shape[0]), int(a.shape[1])
    if h > MAX_PATH_GRID_DIM or w > MAX_PATH_GRID_DIM:
        raise GridShapeError(
            f"{name} shape ({h}, {w}) exceeds MAX_PATH_GRID_DIM={MAX_PATH_GRID_DIM}"
        )
    return np.ascontiguousarray(a, dtype=dtype), h, w


def _validate_no_diag(
    no_diag: np.ndarray | None, h: int, w: int, name: str
) -> np.ndarray | None:
    if no_diag is None:
        return None
    nd = np.asarray(no_diag)
    if nd.ndim != 2 or nd.shape != (h, w):
        raise GridShapeError(
            f"no_diag shape {nd.shape} does not match {name} shape ({h}, {w})"
        )
    return np.ascontiguousarray(nd, dtype=np.bool_)


def _numba_bfs_distance_grid(
    passable: np.ndarray,
    sy: int,
    sx: int,
    allow_diagonal: bool = True,
    no_diag: np.ndarray | None = None,
) -> np.ndarray:
    """Numba single-source BFS fallback exported for differential parity tests."""
    p, h, w = _validate_and_coerce_2d(passable, np.bool_, "passable")
    nd = _validate_no_diag(no_diag, h, w, "passable")
    return fallback_bfs_distance_grid(
        p, sy, sx, allow_diagonal=allow_diagonal, no_diag=nd
    )


def _numba_astar_next_step(
    passable: np.ndarray,
    sy: int,
    sx: int,
    ty: int,
    tx: int,
    allow_diagonal: bool = True,
    no_diag: np.ndarray | None = None,
) -> PathDelta:
    """Numba A* next-step fallback exported for differential parity tests."""
    p, h, w = _validate_and_coerce_2d(passable, np.bool_, "passable")
    nd = _validate_no_diag(no_diag, h, w, "passable")
    return fallback_astar_next_step(
        p, sy, sx, ty, tx, allow_diagonal=allow_diagonal, no_diag=nd
    )


def bfs_distance_grid(
    passable: np.ndarray,
    sy: int,
    sx: int,
    allow_diagonal: bool = True,
    no_diag: np.ndarray | None = None,
) -> np.ndarray:
    """Computes shortest-step BFS distance grid from `(sy, sx)` (`-1` if unreachable)."""
    p, h, w = _validate_and_coerce_2d(passable, np.bool_, "passable")
    nd = _validate_no_diag(no_diag, h, w, "passable")
    if h == 0 or w == 0:
        return np.full((h, w), UNREACHABLE_INT_DIST, dtype=np.int32)
    sy_i, sx_i = int(sy), int(sx)
    if not (0 <= sy_i < h and 0 <= sx_i < w) or not bool(p[sy_i, sx_i]):
        return np.full((h, w), UNREACHABLE_INT_DIST, dtype=np.int32)
    if HAS_RUST_CORE and lox_core is not None:
        try:
            return lox_core.fast_bfs_distance_grid(
                p, sy_i, sx_i, bool(allow_diagonal), nd
            )
        except ImportError:
            pass
        except (ValueError, GridShapeError):
            raise
        except Exception as exc:
            _LOG.warning("lox_core.fast_bfs_distance_grid failed: %s", exc)
            raise
    return fallback_bfs_distance_grid(
        p, sy_i, sx_i, allow_diagonal=allow_diagonal, no_diag=nd
    )


def astar_next_step(
    passable: np.ndarray,
    sy: int,
    sx: int,
    ty: int,
    tx: int,
    allow_diagonal: bool = True,
    no_diag: np.ndarray | None = None,
) -> PathDelta:
    """Returns optimal `(dy, dx)` first step from `(sy, sx)` toward `(ty, tx)` (or `(0, 0)`)."""
    p, h, w = _validate_and_coerce_2d(passable, np.bool_, "passable")
    nd = _validate_no_diag(no_diag, h, w, "passable")
    if h == 0 or w == 0:
        return (0, 0)
    sy_i, sx_i, ty_i, tx_i = int(sy), int(sx), int(ty), int(tx)
    if (
        not (0 <= sy_i < h and 0 <= sx_i < w and 0 <= ty_i < h and 0 <= tx_i < w)
        or (sy_i == ty_i and sx_i == tx_i)
        or not bool(p[sy_i, sx_i])
    ):
        return (0, 0)
    if HAS_RUST_CORE and lox_core is not None:
        try:
            dy, dx = lox_core.fast_astar_next_step(
                p, sy_i, sx_i, ty_i, tx_i, bool(allow_diagonal), nd
            )
            return (int(dy), int(dx))
        except ImportError:
            pass
        except (ValueError, GridShapeError):
            raise
        except Exception as exc:
            _LOG.warning("lox_core.fast_astar_next_step failed: %s", exc)
            raise
    return fallback_astar_next_step(
        p, sy_i, sx_i, ty_i, tx_i, allow_diagonal=allow_diagonal, no_diag=nd
    )


def multi_source_bfs_distance_grid(
    passable: np.ndarray,
    sources: Sequence[Coord],
    allow_diagonal: bool = True,
    no_diag: np.ndarray | None = None,
) -> np.ndarray:
    """Computes multi-source BFS distance grid over passable starting coordinates."""
    p, h, w = _validate_and_coerce_2d(passable, np.bool_, "passable")
    nd = _validate_no_diag(no_diag, h, w, "passable")
    if h == 0 or w == 0:
        return np.full((h, w), UNREACHABLE_INT_DIST, dtype=np.int32)
    valid_sources = [
        (int(y), int(x))
        for y, x in sources
        if 0 <= int(y) < h and 0 <= int(x) < w and bool(p[int(y), int(x)])
    ]
    if not valid_sources:
        return np.full((h, w), UNREACHABLE_INT_DIST, dtype=np.int32)
    if HAS_RUST_CORE and lox_core is not None:
        try:
            return lox_core.fast_multi_source_bfs_distance_grid(
                p, valid_sources, bool(allow_diagonal), nd
            )
        except ImportError:
            pass
        except (ValueError, GridShapeError):
            raise
        except Exception as exc:
            _LOG.warning("lox_core.fast_multi_source_bfs_distance_grid failed: %s", exc)
            raise
    return fallback_multi_source_bfs_distance_grid(
        p, valid_sources, allow_diagonal=allow_diagonal, no_diag=nd
    )


def weighted_dijkstra_grid(
    cost_grid: np.ndarray,
    sy: int,
    sx: int,
    allow_diagonal: bool = True,
    no_diag: np.ndarray | None = None,
) -> np.ndarray:
    """Computes float32 weighted Dijkstra costs from `(sy, sx)` (`-1.0` if unreachable)."""
    c, h, w = _validate_and_coerce_2d(cost_grid, np.float32, "cost_grid")
    nd = _validate_no_diag(no_diag, h, w, "cost_grid")
    if h == 0 or w == 0:
        return np.full((h, w), UNREACHABLE_FLOAT_DIST, dtype=np.float32)
    sy_i, sx_i = int(sy), int(sx)
    if not (0 <= sy_i < h and 0 <= sx_i < w):
        return np.full((h, w), UNREACHABLE_FLOAT_DIST, dtype=np.float32)
    start_cost = float(c[sy_i, sx_i])
    if not math.isfinite(start_cost) or start_cost <= 0.0:
        return np.full((h, w), UNREACHABLE_FLOAT_DIST, dtype=np.float32)
    if HAS_RUST_CORE and lox_core is not None:
        try:
            return lox_core.fast_weighted_dijkstra_grid(
                c, sy_i, sx_i, bool(allow_diagonal), nd
            )
        except ImportError:
            pass
        except (ValueError, GridShapeError):
            raise
        except Exception as exc:
            _LOG.warning("lox_core.fast_weighted_dijkstra_grid failed: %s", exc)
            raise
    return fallback_weighted_dijkstra_grid(
        c, sy_i, sx_i, allow_diagonal=allow_diagonal, no_diag=nd
    )


__all__ = [
    "HAS_RUST_CORE",
    "_numba_astar_next_step",
    "_numba_bfs_distance_grid",
    "astar_next_step",
    "bfs_distance_grid",
    "lox_core",
    "multi_source_bfs_distance_grid",
    "weighted_dijkstra_grid",
]
