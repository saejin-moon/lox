from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from lox.env.memory import WorldMemory
from lox.env.state import GameState

nh: Any
DEFAULT_NETHACKOPTIONS: tuple[str, ...]
ALL_OBSERVATION_KEYS: tuple[str, ...]
LEAN_OBSERVATION_KEYS: tuple[str, ...]
ASCII_SPACE: int
ASCII_ESC: int
ASCII_CR: int
ASCII_N: int

def policy_handles_menus(
    policy_code: str = "", skills: dict[str, str] | None = None
) -> bool: ...

class NetHackHarness:
    role: str
    max_steps: int
    auto_dismiss_more: bool
    allow_menu_linger: bool
    lean_obs: bool
    max_zero_turn_stalls: int
    options: tuple[str, ...]
    nh: Any
    step_count: int
    current_seed: int
    action_bytes: bytearray
    step_byte_offsets: list[int]
    prompt_aborts: int
    prompt_linger_steps: int
    max_prompt_linger: int
    consecutive_zero_turn_steps: int
    done: bool
    mem: WorldMemory

    # Subclass & replay/counterfactual compatibility hooks
    _obs_keys: list[str]
    _idx_map: dict[str, int]
    _prog_state_idx: int
    _msg_idx: int
    _internal_idx: int
    _blstats_idx: int | None
    _prev_turn: int
    _last_raw_tuple: tuple[np.ndarray, ...]

    def __init__(
        self,
        role: str = "val-hum-law-fem",
        max_steps: int = 25000,
        options: tuple[str, ...] | None = None,
        auto_dismiss_more: bool = True,
        lean_obs: bool = True,
        max_zero_turn_stalls: int = 100,
        allow_menu_linger: bool = True,
        _init_nh: bool = True,
    ) -> None: ...

    @property
    def steps_taken(self) -> int: ...
    @property
    def obs_keys(self) -> list[str]: ...
    @property
    def obs_idx_map(self) -> dict[str, int]: ...
    @property
    def last_raw_tuple(self) -> tuple[np.ndarray, ...]: ...

    def extract_raw_message(self, obs_tuple: tuple[np.ndarray, ...]) -> str: ...
    def _extract_raw_message(self, obs_tuple: tuple[np.ndarray, ...]) -> str: ...
    def _extract_turn(self, obs_tuple: tuple[np.ndarray, ...]) -> int: ...

    def reset(self, seed: int = 42) -> GameState: ...
    def wrap_state(
        self, obs_tuple: tuple[np.ndarray, ...] | None = None
    ) -> GameState: ...
    def step(self, policy_action: Any) -> tuple[GameState, bool, dict[str, Any]]: ...
    def replay_bytes(
        self,
        seed: int,
        recorded_bytes: bytes | bytearray | None = None,
        stop_at_byte_idx: int | None = None,
        action_bytes: bytes | bytearray | None = None,
        exact_mem: bool = False,
        settle_prompts: bool = True,
        step_count_override: int | None = None,
    ) -> GameState: ...
    def replay_steps(
        self,
        seed: int,
        recorded_bytes: bytes | bytearray,
        step_byte_offsets: Sequence[int],
        stop_at_step: int | None = None,
        exact_mem: bool = True,
        settle_prompts: bool = False,
    ) -> GameState: ...
    def close(self) -> None: ...

__all__ = [
    "ALL_OBSERVATION_KEYS",
    "ASCII_CR",
    "ASCII_ESC",
    "ASCII_N",
    "ASCII_SPACE",
    "DEFAULT_NETHACKOPTIONS",
    "LEAN_OBSERVATION_KEYS",
    "NetHackHarness",
    "nh",
    "policy_handles_menus",
]
