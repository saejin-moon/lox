"""Direct C++ NLE NetHack environment harness with deterministic byte/step replay."""

from __future__ import annotations

import ast
import logging
import re
from collections.abc import Sequence
from typing import Any

import numpy as np
from nle import nethack as _nle_nh

from lox.env._passability import get_mem_aux
from lox.env._prompt_engine import (
    ASCII_CR,
    ASCII_ESC,
    ASCII_N,
    ASCII_SPACE,
    classify_raw_obs_prompts,
    execute_action_sequence,
    safe_nh_step,
    settle_prompts,
)
from lox.env._replay import replay_bytes_impl, replay_steps_impl
from lox.env._state_prompts import decode_c_string
from lox.env._vardir import (
    anchor_xlogfile_offset,
    extract_death_cause,
    truncate_vardir_record,
)
from lox.env.actions import normalize_action_to_bytes
from lox.env.contracts import (
    DEFAULT_MAX_PROMPT_LINGER,
    DEFAULT_MAX_ZERO_TURN_STALLS,
    RESET_SETTLE_SAFETY_LIMIT,
    HarnessStateError,
    PromptFlags,
    StepInfo,
)
from lox.env.memory import WorldMemory
from lox.env.state import GameState

_LOG = logging.getLogger(__name__)

nh: Any = _nle_nh

DEFAULT_NETHACKOPTIONS: tuple[str, ...] = tuple(
    "noautopickup" if opt == "autopickup" else opt for opt in nh.NETHACKOPTIONS
)

ALL_OBSERVATION_KEYS: tuple[str, ...] = tuple(
    getattr(
        nh.Nethack.__init__.__defaults__[0],
        "keys",
        lambda: nh.Nethack.__init__.__defaults__[0],
    )()
    if hasattr(nh.Nethack.__init__.__defaults__[0], "keys")
    else nh.Nethack.__init__.__defaults__[0]
)

LEAN_OBSERVATION_KEYS: tuple[str, ...] = (
    "glyphs",
    "chars",
    "colors",
    "specials",
    "blstats",
    "message",
    "program_state",
    "internal",
    "inv_glyphs",
    "inv_letters",
    "inv_oclasses",
    "inv_strs",
    "tty_chars",
)

_MENU_ATTRS = frozenset({"in_menu", "in_pager", "menu_items", "menu_title"})
_RE_MENU_ATTR = re.compile(r"\b(?:in_menu|in_pager|menu_items|menu_title)\b")


def policy_handles_menus(
    policy_code: str = "", skills: dict[str, str] | None = None
) -> bool:
    """Returns True if `policy_code` or any skill references menu/pager state attributes."""
    sources = [policy_code]
    if skills:
        sources.extend(skills.values())
    for src in sources:
        if not src:
            continue
        try:
            tree = ast.parse(src)
        except SyntaxError:
            if _RE_MENU_ATTR.search(src):
                return True
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and node.attr in _MENU_ATTRS:
                return True
    return False


class NetHackHarness:
    """Direct 1-to-1 C++ NLE NetHack simulation harness with zero game heuristics."""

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
        max_zero_turn_stalls: int = DEFAULT_MAX_ZERO_TURN_STALLS,
        allow_menu_linger: bool = True,
        _init_nh: bool = True,
    ) -> None:
        self.role = str(role)
        self.max_steps = int(max_steps)
        self.auto_dismiss_more = bool(auto_dismiss_more)
        self.allow_menu_linger = bool(allow_menu_linger)
        self.lean_obs = bool(lean_obs)
        self.max_zero_turn_stalls = max(1, int(max_zero_turn_stalls))
        self.options = tuple(options) if options is not None else DEFAULT_NETHACKOPTIONS

        obs_keys = LEAN_OBSERVATION_KEYS if self.lean_obs else ALL_OBSERVATION_KEYS
        self._obs_keys = list(obs_keys)
        self._idx_map = {k: i for i, k in enumerate(self._obs_keys)}
        self._prog_state_idx = self._idx_map.get("program_state", -1)
        self._msg_idx = self._idx_map.get("message", -1)
        self._internal_idx = self._idx_map.get("internal", -1)
        self._blstats_idx = self._idx_map.get("blstats")

        self.nh = None
        if _init_nh:
            playername = f"Agent-{self.role}"
            self.nh = nh.Nethack(
                observation_keys=tuple(self._obs_keys),
                playername=playername,
                options=self.options,
                fix_moon_phase=True,
                spawn_monsters=True,
            )

        self.step_count = 0
        self.current_seed = 42
        self.action_bytes = bytearray()
        self.step_byte_offsets = []
        self.prompt_aborts = 0
        self.prompt_linger_steps = 0
        self.max_prompt_linger = DEFAULT_MAX_PROMPT_LINGER
        self.consecutive_zero_turn_steps = 0
        self.done = False
        self.mem = WorldMemory()
        self._prev_turn = -1
        self._last_raw_tuple = ()
        self._xlogfile_offset: int = 0

    @property
    def steps_taken(self) -> int:
        return self.step_count

    @property
    def obs_keys(self) -> list[str]:
        return self._obs_keys

    @property
    def obs_idx_map(self) -> dict[str, int]:
        return self._idx_map

    @property
    def last_raw_tuple(self) -> tuple[np.ndarray, ...]:
        return self._last_raw_tuple

    def extract_raw_message(self, obs_tuple: tuple[np.ndarray, ...]) -> str:
        if obs_tuple is None or self._msg_idx < 0 or self._msg_idx >= len(obs_tuple):
            return ""
        return decode_c_string(obs_tuple[self._msg_idx])

    def _extract_raw_message(self, obs_tuple: tuple[np.ndarray, ...]) -> str:
        return self.extract_raw_message(obs_tuple)

    def _extract_turn(self, obs_tuple: tuple[np.ndarray, ...]) -> int:
        if obs_tuple is None or self._blstats_idx is None:
            return -1
        if self._blstats_idx < 0 or self._blstats_idx >= len(obs_tuple):
            return -1
        bl = obs_tuple[self._blstats_idx]
        return int(bl[20]) if len(bl) > 20 else -1

    def _classify_raw_prompts(self, obs_tuple: tuple[np.ndarray, ...]) -> PromptFlags:
        msg = self.extract_raw_message(obs_tuple)
        return classify_raw_obs_prompts(obs_tuple, self._idx_map, msg)

    def reset(self, seed: int = 42) -> GameState:
        if self.nh is None:
            raise HarnessStateError("Cannot reset NetHackHarness when `nh` is None")

        truncate_vardir_record(self.nh)
        self._xlogfile_offset = anchor_xlogfile_offset(self.nh)

        self.nh.set_initial_seeds(int(seed), int(seed), False, None)
        obs_tuple = self.nh.reset()

        self.current_seed = int(seed)
        self.action_bytes.clear()
        self.step_count = 0
        self.prompt_aborts = 0
        self.prompt_linger_steps = 0
        self.consecutive_zero_turn_steps = 0
        self._prev_turn = -1
        self.done = False
        self.mem.reset()
        self._last_raw_tuple = obs_tuple

        for _ in range(RESET_SETTLE_SAFETY_LIMIT):
            flags = self._classify_raw_prompts(obs_tuple)
            if (
                flags.in_moveloop
                and not flags.waiting_for_space
                and not flags.in_yn
                and not flags.in_getlin
            ):
                break
            self.action_bytes.append(ASCII_SPACE)
            obs_next, nh_done, _ = safe_nh_step(self.nh, ASCII_SPACE)
            if obs_next is not None:
                obs_tuple = obs_next
                self._last_raw_tuple = obs_tuple
            if nh_done:
                self.done = True
                break

        self._prev_turn = self._extract_turn(self._last_raw_tuple)
        self.step_byte_offsets = [len(self.action_bytes)]
        state = self._wrap_state_no_mem_update(self._last_raw_tuple)
        self.mem.update(state)
        return state

    def wrap_state(self, obs_tuple: tuple[np.ndarray, ...] | None = None) -> GameState:
        tup = self._last_raw_tuple if obs_tuple is None else obs_tuple
        if not tup:
            raise HarnessStateError(
                "Cannot wrap_state before reset() or replay() initializes observations"
            )
        return GameState(
            tup,
            step_count=self.step_count,
            mem=self.mem,
            obs_keys=self._obs_keys,
            obs_idx_map=self._idx_map,
        )

    def _wrap_state_no_mem_update(
        self, obs_tuple: tuple[np.ndarray, ...] | None = None
    ) -> GameState:
        tup = self._last_raw_tuple if obs_tuple is None else obs_tuple
        if not tup:
            raise HarnessStateError(
                "Cannot wrap_state before reset() or replay() initializes observations"
            )
        aux = get_mem_aux(self.mem)
        prev_suppress = aux.suppress_auto_update
        aux.suppress_auto_update = True
        try:
            return GameState(
                tup,
                step_count=self.step_count,
                mem=self.mem,
                obs_keys=self._obs_keys,
                obs_idx_map=self._idx_map,
            )
        finally:
            aux.suppress_auto_update = prev_suppress

    def step(self, policy_action: Any) -> tuple[GameState, bool, dict[str, Any]]:
        if self.nh is None:
            raise HarnessStateError("Cannot step NetHackHarness when `nh` is None")

        if self.done:
            done_info: StepInfo = {
                "action_name": "DONE",
                "truncated": False,
                "is_ascended": False,
                "how_done": "",
                "death_cause": "",
                "stalled_zero_turn": False,
                "seq_aborted": False,
            }
            return self._wrap_state_no_mem_update(), True, dict(done_info)

        bytes_seq, action_name = normalize_action_to_bytes(policy_action)
        step_msgs, seq_aborted = execute_action_sequence(self, bytes_seq)

        if not self.done and self.auto_dismiss_more:
            settle_prompts(self, step_msgs)

        self.step_count += 1
        self.step_byte_offsets.append(len(self.action_bytes))

        curr_turn = self._extract_turn(self._last_raw_tuple)
        turn_advanced = self._prev_turn < 0 or curr_turn != self._prev_turn
        if self._prev_turn >= 0 and curr_turn == self._prev_turn:
            self.consecutive_zero_turn_steps += 1
        else:
            self.consecutive_zero_turn_steps = 0
        self._prev_turn = curr_turn

        stalled_zero_turn = False
        truncated = False
        if (
            not self.done
            and self.consecutive_zero_turn_steps >= self.max_zero_turn_stalls
        ):
            self.done = True
            stalled_zero_turn = True
        elif not self.done and self.step_count >= self.max_steps:
            self.done = True
            truncated = True

        state = self._wrap_state_no_mem_update(self._last_raw_tuple)
        if step_msgs:
            state._message_cache = " | ".join(step_msgs)
        mem_action = (
            "" if (action_name == "SEARCH" and not turn_advanced) else action_name
        )
        self.mem.update(state, action_name=mem_action, messages=step_msgs)

        is_ascended = False
        how_done_str = ""
        death_cause = ""
        if self.done and not truncated and not stalled_zero_turn:
            try:
                hd = self.nh.how_done()
                how_done_str = str(getattr(hd, "name", hd))
            except Exception as exc:
                _LOG.warning("Failed querying nh.how_done(): %s", exc)
                how_done_str = "DIED"
            is_ascended = how_done_str == "ASCENDED"
            if not is_ascended:
                death_cause = extract_death_cause(
                    self.nh,
                    self._xlogfile_offset,
                    state.tty_lines,
                    state.message,
                    how_done_str,
                )

        info: StepInfo = {
            "action_name": action_name,
            "truncated": truncated,
            "is_ascended": is_ascended,
            "how_done": how_done_str,
            "death_cause": death_cause,
            "stalled_zero_turn": stalled_zero_turn,
            "seq_aborted": seq_aborted,
        }
        return state, self.done, dict(info)

    def replay_bytes(
        self,
        seed: int,
        recorded_bytes: bytes | bytearray | None = None,
        stop_at_byte_idx: int | None = None,
        action_bytes: bytes | bytearray | None = None,
        exact_mem: bool = False,
        settle_prompts: bool = True,
        step_count_override: int | None = None,
    ) -> GameState:
        if self.nh is None:
            raise HarnessStateError("Cannot replay_bytes when `nh` is None")
        return replay_bytes_impl(
            self,
            seed=seed,
            recorded_bytes=recorded_bytes,
            stop_at_byte_idx=stop_at_byte_idx,
            action_bytes=action_bytes,
            exact_mem=exact_mem,
            settle_prompts_flag=settle_prompts,
            step_count_override=step_count_override,
        )

    def replay_steps(
        self,
        seed: int,
        recorded_bytes: bytes | bytearray,
        step_byte_offsets: Sequence[int],
        stop_at_step: int | None = None,
        exact_mem: bool = True,
        settle_prompts: bool = False,
    ) -> GameState:
        if self.nh is None:
            raise HarnessStateError("Cannot replay_steps when `nh` is None")
        return replay_steps_impl(
            self,
            seed=seed,
            recorded_bytes=recorded_bytes,
            step_byte_offsets=step_byte_offsets,
            stop_at_step=stop_at_step,
            exact_mem=exact_mem,
            settle_prompts_flag=settle_prompts,
        )

    def close(self) -> None:
        if self.nh is not None:
            try:
                self.nh.close()
            except Exception as exc:
                _LOG.warning("Failed closing NLE Nethack instance: %s", exc)
            self.nh = None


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
