"""Shared multi-byte sequence execution and prompt-settling state machine."""

from __future__ import annotations

from typing import Any

import numpy as np

from lox.env._state_prompts import classify_prompts, decode_tty_lines
from lox.env.contracts import (
    MENU_MAX_PROMPT_LINGER,
    MID_SEQ_MORE_SAFETY_LIMIT,
    SETTLE_PROMPTS_SAFETY_LIMIT,
    PromptFlags,
)

ASCII_SPACE: int = 32
ASCII_ESC: int = 27
ASCII_CR: int = 13
ASCII_N: int = ord("n")


def safe_nh_step(
    nh_obj: Any, byte_val: int
) -> tuple[tuple[np.ndarray, ...] | None, bool, bool]:
    """
    Executes `nh_obj.step(byte_val)`, cleanly handling finished NetHack `RuntimeError`s
    without swallowing unrelated runtime errors.
    Returns `(obs_tuple_or_none, done, finished_caught)`.
    """
    try:
        obs, end = nh_obj.step(int(byte_val))
        return obs, bool(end), False
    except RuntimeError as err:
        if "finished" in str(err).lower():
            return None, True, True
        raise


def classify_raw_obs_prompts(
    obs_tuple: tuple[np.ndarray, ...],
    idx_map: dict[str, int],
    message: str,
) -> PromptFlags:
    """Classifies prompt flags directly on a raw NLE tuple without allocating `GameState`."""
    i_idx = idx_map.get("internal")
    p_idx = idx_map.get("program_state")
    t_idx = idx_map.get("tty_chars")

    internal = (
        obs_tuple[i_idx] if i_idx is not None and 0 <= i_idx < len(obs_tuple) else None
    )
    program_state = (
        obs_tuple[p_idx] if p_idx is not None and 0 <= p_idx < len(obs_tuple) else None
    )
    tty_chars = (
        obs_tuple[t_idx] if t_idx is not None and 0 <= t_idx < len(obs_tuple) else None
    )
    tty_lines = decode_tty_lines(tty_chars) if tty_chars is not None else []
    return classify_prompts(
        internal,
        program_state,
        message,
        tty_lines,
        has_tty=tty_chars is not None,
    )


def execute_action_sequence(
    harness: Any, bytes_seq: tuple[int, ...]
) -> tuple[list[str], bool]:
    """
    Executes `bytes_seq` byte-by-byte against `harness.nh`, auto-dismissing transient
    mid-sequence `--More--` banners and cleanly aborting failed/menu-lingering sequences.
    """
    step_msgs: list[str] = []
    seq_aborted = False
    is_extcmd = len(bytes_seq) >= 2 and bytes_seq[0] == ord("#")
    is_repeat = len(bytes_seq) >= 2 and (48 <= bytes_seq[0] <= 57)
    seen_cr = False

    for idx, raw_b in enumerate(bytes_seq):
        if harness.done:
            break
        b_int = int(raw_b) & 0xFF
        if b_int in (ASCII_CR, 10):
            seen_cr = True
        turn_before = harness._extract_turn(harness._last_raw_tuple)
        harness.action_bytes.append(b_int)
        obs_next, nh_done, _ = safe_nh_step(harness.nh, b_int)
        if obs_next is not None:
            harness._last_raw_tuple = obs_next
            rm = harness._extract_raw_message(obs_next)
            if rm and (not step_msgs or step_msgs[-1] != rm):
                step_msgs.append(rm)
        if nh_done:
            harness.done = True
            break

        if idx < len(bytes_seq) - 1:
            if harness.auto_dismiss_more:
                for _ in range(MID_SEQ_MORE_SAFETY_LIMIT):
                    flags = harness._classify_raw_prompts(harness._last_raw_tuple)
                    if not (flags.waiting_for_space and flags.has_more_banner):
                        break
                    harness.action_bytes.append(ASCII_SPACE)
                    obs_m, nh_done_m, _ = safe_nh_step(harness.nh, ASCII_SPACE)
                    if obs_m is not None:
                        harness._last_raw_tuple = obs_m
                        rm = harness._extract_raw_message(obs_m)
                        if rm and (not step_msgs or step_msgs[-1] != rm):
                            step_msgs.append(rm)
                    if nh_done_m:
                        harness.done = True
                        break
                if harness.done:
                    break

            flags = harness._classify_raw_prompts(harness._last_raw_tuple)
            if harness.allow_menu_linger and flags.in_menu:
                seq_aborted = True
                break

            in_extcmd_header = (
                is_extcmd
                and (not seen_cr)
                and (not flags.in_yn)
                and (not flags.waiting_for_space)
            )
            in_repeat_header = (
                is_repeat
                and (48 <= b_int <= 57)
                and flags.in_moveloop
                and (not flags.in_yn)
                and (not flags.in_getlin)
                and (not flags.waiting_for_space)
            )
            turn_after = harness._extract_turn(harness._last_raw_tuple)
            if (
                not in_extcmd_header
                and not in_repeat_header
                and not flags.in_count_prompt
                and turn_before >= 0
                and turn_after == turn_before
                and flags.in_moveloop
                and not flags.in_yn
                and not flags.in_getlin
                and not flags.waiting_for_space
            ):
                seq_aborted = True
                break

    return step_msgs, seq_aborted


def settle_prompts(harness: Any, step_msgs: list[str]) -> None:
    """
    Settles transient `--More--` / death-screen spaces and manages bounded lingering
    of interactive `yn`, `getlin`, `getobj`, `getdir`, and menu prompts.
    """
    if not harness.auto_dismiss_more or harness.done:
        return

    for _ in range(SETTLE_PROMPTS_SAFETY_LIMIT):
        if harness.done:
            break
        flags = harness._classify_raw_prompts(harness._last_raw_tuple)
        needs_settle = (
            flags.waiting_for_space
            or (not flags.in_moveloop)
            or flags.in_yn
            or flags.in_getlin
        )
        if not needs_settle:
            harness.prompt_linger_steps = 0
            break

        if flags.is_game_over:
            send_b = ASCII_SPACE
        elif flags.waiting_for_space and flags.has_more_banner:
            send_b = ASCII_SPACE
        elif (
            flags.in_yn
            or flags.in_getlin
            or (harness.allow_menu_linger and flags.in_menu)
        ):
            menu_linger = harness.allow_menu_linger and flags.in_menu
            linger_limit = (
                max(harness.max_prompt_linger, MENU_MAX_PROMPT_LINGER)
                if menu_linger
                else harness.max_prompt_linger
            )
            if harness.prompt_linger_steps < linger_limit:
                harness.prompt_linger_steps += 1
                break
            send_b = (
                ASCII_ESC
                if (
                    flags.in_getlin
                    or menu_linger
                    or flags.in_getobj_prompt
                    or flags.in_getdir_prompt
                )
                else ASCII_N
            )
            harness.prompt_aborts += 1
            harness.prompt_linger_steps = 0
        else:
            send_b = ASCII_SPACE

        harness.action_bytes.append(send_b)
        obs_next, nh_done, _ = safe_nh_step(harness.nh, send_b)
        if obs_next is not None:
            harness._last_raw_tuple = obs_next
            rm = harness._extract_raw_message(obs_next)
            if rm and (not step_msgs or step_msgs[-1] != rm):
                step_msgs.append(rm)
        if nh_done:
            harness.done = True
            break
