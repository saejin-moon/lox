from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from lox.env.contracts import Coord, PathDelta

HAS_RUST_CORE: bool
lox_core: Any

def _numba_bfs_distance_grid(
    passable: np.ndarray,
    sy: int,
    sx: int,
    allow_diagonal: bool = True,
    no_diag: np.ndarray | None = None,
) -> np.ndarray: ...

def _numba_astar_next_step(
    passable: np.ndarray,
    sy: int,
    sx: int,
    ty: int,
    tx: int,
    allow_diagonal: bool = True,
    no_diag: np.ndarray | None = None,
) -> PathDelta: ...

def bfs_distance_grid(
    passable: np.ndarray,
    sy: int,
    sx: int,
    allow_diagonal: bool = True,
    no_diag: np.ndarray | None = None,
) -> np.ndarray: ...

def astar_next_step(
    passable: np.ndarray,
    sy: int,
    sx: int,
    ty: int,
    tx: int,
    allow_diagonal: bool = True,
    no_diag: np.ndarray | None = None,
) -> PathDelta: ...

def multi_source_bfs_distance_grid(
    passable: np.ndarray,
    sources: Sequence[Coord],
    allow_diagonal: bool = True,
    no_diag: np.ndarray | None = None,
) -> np.ndarray: ...

def weighted_dijkstra_grid(
    cost_grid: np.ndarray,
    sy: int,
    sx: int,
    allow_diagonal: bool = True,
    no_diag: np.ndarray | None = None,
) -> np.ndarray: ...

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
