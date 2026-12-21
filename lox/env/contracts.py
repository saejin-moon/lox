"""
Typed Domain Contracts, Error Taxonomy, Protocols, and Single-Source Invariant Constants
for `lox.env` ("Hard Code Nothing", compatibility mode: `preserve-public-api`).

This module is pure specification: zero implementation bodies and zero game heuristics.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal, Protocol, TypedDict, runtime_checkable

import numpy as np

# ---------------------------------------------------------------------------
# Canonical Geometry & Single-Source-of-Truth Spatial Constants
# ---------------------------------------------------------------------------

CANONICAL_GRID_HEIGHT: int = 21
CANONICAL_GRID_WIDTH: int = 79
CANONICAL_TTY_ROWS: int = 24
CANONICAL_TTY_COLS: int = 80

# Maximum 2D grid dimension supported by u16 BFS/A* stack queues in `lox_core`.
MAX_PATH_GRID_DIM: int = 65535
MAX_STACK_BFS_TILES: int = 2048

# NLE `S_stone` unseen-stone cmap glyph cleared when a passable char is known.
S_STONE_GLYPH: int = 2359

# Single source of truth for ASCII fallback passable chars (matches Rust `is_passable_byte`).
PASSABLE_CHARS: tuple[str, ...] = (".", "#", ">", "<", "_", "{", "\\", "^")
PASSABLE_CHARS_BYTES: frozenset[int] = frozenset(ord(ch) for ch in PASSABLE_CHARS)

UNREACHABLE_INT_DIST: int = -1
UNREACHABLE_FLOAT_DIST: float = -1.0

# ---------------------------------------------------------------------------
# Prompt, Linger, Stall, and Memory Bookkeeping Constants
# ---------------------------------------------------------------------------

DEFAULT_MAX_PROMPT_LINGER: int = 3
MENU_MAX_PROMPT_LINGER: int = 16
DEFAULT_MAX_ZERO_TURN_STALLS: int = 100
RESET_SETTLE_SAFETY_LIMIT: int = 100
SETTLE_PROMPTS_SAFETY_LIMIT: int = 64
MID_SEQ_MORE_SAFETY_LIMIT: int = 8

POS_HISTORY_MAXLEN: int = 32
RECENT_MESSAGES_MAXLEN: int = 25
OSCILLATION_WINDOW: int = 12
OSCILLATION_MAX_UNIQUE_TILES: int = 3

INVOLUNTARY_DROP_KEYWORDS: tuple[str, ...] = (
    "trap door",
    "fall through",
    "fell through",
    "teleport",
    "hole",
)

# ---------------------------------------------------------------------------
# Domain Type Aliases & Structured Payloads
# ---------------------------------------------------------------------------

Coord = tuple[int, int]
FloorKey = tuple[int, int]
FloorCoord = tuple[int, int, int, int]
PathDelta = tuple[int, int]
DungeonBranch = Literal[
    "doom",
    "gehennom",
    "mines",
    "quest",
    "sokoban",
    "ludios",
    "vlad",
    "planes",
]


class StepInfo(TypedDict, total=False):
    """Structured metadata returned by `NetHackHarness.step()`."""

    action_name: str
    truncated: bool
    is_ascended: bool
    how_done: str
    death_cause: str
    stalled_zero_turn: bool
    seq_aborted: bool


@dataclass(frozen=True, slots=True)
class PromptFlags:
    """Mutually-disambiguated prompt/UI state flags for a single observation frame."""

    in_moveloop: bool
    is_game_over: bool
    waiting_for_space: bool
    has_more_banner: bool
    in_yn: bool
    in_getlin: bool
    in_menu: bool
    in_pager: bool
    in_count_prompt: bool
    in_getobj_prompt: bool
    in_getdir_prompt: bool
    in_yn_prompt: bool
    in_text_prompt: bool


# ---------------------------------------------------------------------------
# Error Taxonomy (No Silent `except Exception: pass`)
# ---------------------------------------------------------------------------


class LoxEnvError(Exception):
    """Base exception for all explicit `lox.env` contract and runtime failures."""


class HarnessStateError(LoxEnvError, RuntimeError):
    """Raised when a harness is stepped/replayed in an invalid or uninitialized state."""


class MemoryUpdateError(LoxEnvError):
    """Raised when `WorldMemory.update()` receives malformed or inconsistent state."""


class GridShapeError(LoxEnvError, ValueError):
    """Raised when pathing/mask grids are non-2D, mismatched, or exceed bounds."""


class ReplayError(LoxEnvError, ValueError):
    """Raised on corrupt checkpoint blobs, out-of-range byte offsets, or fingerprint drift."""


# ---------------------------------------------------------------------------
# Cross-Layer & Public Facade Protocols
# ---------------------------------------------------------------------------


@runtime_checkable
class FloorMemoryProtocol(Protocol):
    """Per-floor spatial memory contract."""

    visited: np.ndarray
    visit_count: np.ndarray
    remembered_chars: np.ndarray
    remembered_glyphs: np.ndarray
    remembered_colors: np.ndarray
    searched_counts: np.ndarray
    door_mask: np.ndarray
    remembered_obj_glyphs: np.ndarray
    remembered_trap_glyphs: np.ndarray
    locked_doors: set[Coord]
    shop_tiles: set[Coord]

    @property
    def passable_mask(self) -> np.ndarray: ...

    @property
    def safe_passable_mask(self) -> np.ndarray: ...

    def copy_passable_mask(self) -> np.ndarray: ...

    def copy_safe_passable_mask(self) -> np.ndarray: ...

    def ensure_shape(self, min_h: int, min_w: int) -> None: ...


@runtime_checkable
class WorldMemoryProtocol(Protocol):
    """Multi-floor spatial and episodic memory contract."""

    floors: dict[FloorKey, Any]
    current_floor_key: FloorKey
    stair_graph: dict[FloorCoord, FloorCoord]
    level_exits: dict[FloorKey, dict[Coord, int]]
    kv: dict[str, Any]
    prev_turn: int
    consecutive_stalls: int
    last_action_zero_turn: bool

    def reset(self) -> None: ...

    def get_floor(
        self, dnum: int, dlvl: int, shape: tuple[int, int] = (21, 79)
    ) -> Any: ...

    @property
    def current_floor(self) -> Any: ...

    @property
    def is_oscillating(self) -> bool: ...

    def update(
        self,
        state: Any,
        action_name: str = "",
        messages: list[str] | None = None,
    ) -> None: ...


@runtime_checkable
class GridPathingProtocol(Protocol):
    """Contract for 2D grid pathing kernels (Rust `lox_core` & Numba/Python fallback)."""

    def bfs_distance_grid(
        self,
        passable: np.ndarray,
        sy: int,
        sx: int,
        allow_diagonal: bool = True,
        no_diag: np.ndarray | None = None,
    ) -> np.ndarray: ...

    def astar_next_step(
        self,
        passable: np.ndarray,
        sy: int,
        sx: int,
        ty: int,
        tx: int,
        allow_diagonal: bool = True,
        no_diag: np.ndarray | None = None,
    ) -> PathDelta: ...

    def multi_source_bfs_distance_grid(
        self,
        passable: np.ndarray,
        sources: Sequence[Coord],
        allow_diagonal: bool = True,
        no_diag: np.ndarray | None = None,
    ) -> np.ndarray: ...

    def weighted_dijkstra_grid(
        self,
        cost_grid: np.ndarray,
        sy: int,
        sx: int,
        allow_diagonal: bool = True,
        no_diag: np.ndarray | None = None,
    ) -> np.ndarray: ...


__all__ = [
    "CANONICAL_GRID_HEIGHT",
    "CANONICAL_GRID_WIDTH",
    "CANONICAL_TTY_COLS",
    "CANONICAL_TTY_ROWS",
    "Coord",
    "DEFAULT_MAX_PROMPT_LINGER",
    "DEFAULT_MAX_ZERO_TURN_STALLS",
    "DungeonBranch",
    "FloorCoord",
    "FloorKey",
    "FloorMemoryProtocol",
    "GridPathingProtocol",
    "GridShapeError",
    "HarnessStateError",
    "INVOLUNTARY_DROP_KEYWORDS",
    "LoxEnvError",
    "MAX_PATH_GRID_DIM",
    "MAX_STACK_BFS_TILES",
    "MENU_MAX_PROMPT_LINGER",
    "MID_SEQ_MORE_SAFETY_LIMIT",
    "MemoryUpdateError",
    "OSCILLATION_MAX_UNIQUE_TILES",
    "OSCILLATION_WINDOW",
    "PASSABLE_CHARS",
    "PASSABLE_CHARS_BYTES",
    "POS_HISTORY_MAXLEN",
    "PathDelta",
    "PromptFlags",
    "RECENT_MESSAGES_MAXLEN",
    "RESET_SETTLE_SAFETY_LIMIT",
    "ReplayError",
    "SETTLE_PROMPTS_SAFETY_LIMIT",
    "S_STONE_GLYPH",
    "StepInfo",
    "UNREACHABLE_FLOAT_DIST",
    "UNREACHABLE_INT_DIST",
    "WorldMemoryProtocol",
]
