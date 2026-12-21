"""Unified deterministic byte and step replay using `WorldMemory.update()`."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from lox.env._prompt_engine import ASCII_SPACE, safe_nh_step, settle_prompts
from lox.env._vardir import anchor_xlogfile_offset, truncate_vardir_record
from lox.env.actions import ACTION_BY_CHAR
from lox.env.contracts import MENU_MAX_PROMPT_LINGER
from lox.env.state import GameState


def _action_name_for_slice(b_slice: bytes, turn_advanced: bool = True) -> str:
    if len(b_slice) == 1:
        b = int(b_slice[0])
        if b == ord("s") and not turn_advanced:
            return ""
        return ACTION_BY_CHAR.get(b, f"KEY_{b}")
    if b_slice:
        if int(b_slice[0]) == ord("s") and all(
            int(x) == ASCII_SPACE for x in b_slice[1:]
        ):
            return "SEARCH" if turn_advanced else ""
        return f"seq({len(b_slice)})"
    return ""


def _reset_c_engine_for_replay(harness: Any, seed: int) -> Any:
    truncate_vardir_record(harness.nh)
    harness._xlogfile_offset = anchor_xlogfile_offset(harness.nh)
    harness.nh.set_initial_seeds(int(seed), int(seed), False, None)
    obs_tuple = harness.nh.reset()
    harness.current_seed = int(seed)
    harness.action_bytes.clear()
    harness.step_byte_offsets = []
    harness.step_count = 0
    harness.prompt_aborts = 0
    harness.prompt_linger_steps = 0
    harness.consecutive_zero_turn_steps = 0
    harness._prev_turn = -1
    harness.done = False
    harness.mem.reset()
    harness._last_raw_tuple = obs_tuple
    return obs_tuple


def _update_turn_stall_state(harness: Any, obs_tuple: Any) -> bool:
    curr_turn = harness._extract_turn(obs_tuple)
    turn_advanced = harness._prev_turn < 0 or curr_turn != harness._prev_turn
    if harness._prev_turn >= 0 and curr_turn == harness._prev_turn:
        harness.consecutive_zero_turn_steps += 1
    else:
        harness.consecutive_zero_turn_steps = 0
    harness._prev_turn = curr_turn
    return turn_advanced


def _update_linger_after_step(harness: Any, obs_tuple: Any) -> None:
    flags = harness._classify_raw_prompts(obs_tuple)
    needs_settle = (
        flags.waiting_for_space
        or (not flags.in_moveloop)
        or flags.in_yn
        or flags.in_getlin
    )
    if not needs_settle:
        harness.prompt_linger_steps = 0
        return
    if flags.waiting_for_space and flags.has_more_banner:
        return
    if flags.in_yn or flags.in_getlin or (harness.allow_menu_linger and flags.in_menu):
        menu_linger = harness.allow_menu_linger and flags.in_menu
        linger_limit = (
            max(harness.max_prompt_linger, MENU_MAX_PROMPT_LINGER)
            if menu_linger
            else harness.max_prompt_linger
        )
        if harness.prompt_linger_steps < linger_limit:
            harness.prompt_linger_steps += 1


def replay_bytes_impl(
    harness: Any,
    seed: int,
    recorded_bytes: bytes | bytearray | None = None,
    stop_at_byte_idx: int | None = None,
    action_bytes: bytes | bytearray | None = None,
    exact_mem: bool = False,
    settle_prompts_flag: bool = True,
    step_count_override: int | None = None,
) -> GameState:
    raw_src = recorded_bytes if recorded_bytes is not None else action_bytes
    raw_buf = bytes(raw_src) if raw_src is not None else b""
    limit = (
        len(raw_buf)
        if stop_at_byte_idx is None
        else max(0, min(len(raw_buf), int(stop_at_byte_idx)))
    )
    target_bytes = raw_buf[:limit]

    obs_tuple = _reset_c_engine_for_replay(harness, seed)

    if not exact_mem:
        return _replay_bytes_fast(
            harness,
            target_bytes,
            obs_tuple,
            settle_prompts_flag=settle_prompts_flag,
            step_count_override=step_count_override,
        )

    # Exact-memory replay: execute reset prefix, update step=0 once, then 1 update per step
    idx = 0
    while idx < limit and not harness.done:
        flags = harness._classify_raw_prompts(obs_tuple)
        if (
            flags.in_moveloop
            and not flags.waiting_for_space
            and not flags.in_yn
            and not flags.in_getlin
        ):
            break
        b = int(target_bytes[idx])
        harness.action_bytes.append(b)
        obs_next, nh_done, _ = safe_nh_step(harness.nh, b)
        if obs_next is not None:
            obs_tuple = obs_next
            harness._last_raw_tuple = obs_tuple
        if nh_done:
            harness.done = True
        idx += 1

    harness._prev_turn = harness._extract_turn(obs_tuple)
    harness.step_byte_offsets = [len(harness.action_bytes)]
    st0 = harness._wrap_state_no_mem_update(obs_tuple)
    harness.mem.update(st0)

    step_msgs: list[str] = []
    while idx < limit and not harness.done:
        flags_before = harness._classify_raw_prompts(obs_tuple)
        b = int(target_bytes[idx])
        harness.action_bytes.append(b)
        obs_next, nh_done, _ = safe_nh_step(harness.nh, b)
        if obs_next is not None:
            obs_tuple = obs_next
            harness._last_raw_tuple = obs_tuple
            rm = harness._extract_raw_message(obs_tuple)
            if rm and (not step_msgs or step_msgs[-1] != rm):
                step_msgs.append(rm)
        if nh_done:
            harness.done = True
        idx += 1

        is_more_dismiss = (
            flags_before.waiting_for_space
            and flags_before.has_more_banner
            and b == ASCII_SPACE
        )
        if is_more_dismiss and not harness.done and idx < limit:
            continue

        harness.step_count += 1
        harness.step_byte_offsets.append(len(harness.action_bytes))
        turn_advanced = _update_turn_stall_state(harness, obs_tuple)
        _update_linger_after_step(harness, obs_tuple)
        st = harness._wrap_state_no_mem_update(obs_tuple)
        if step_msgs:
            st._message_cache = " | ".join(step_msgs)
        act_nm = (
            ("SEARCH" if turn_advanced else "")
            if b == ord("s")
            else ACTION_BY_CHAR.get(b, f"KEY_{b}")
        )
        harness.mem.update(st, action_name=act_nm, messages=step_msgs)
        step_msgs = []

    if step_count_override is not None:
        harness.step_count = int(step_count_override)

    if settle_prompts_flag and not harness.done and harness.auto_dismiss_more:
        tail_msgs: list[str] = []
        settle_prompts(harness, tail_msgs)
        if tail_msgs:
            st_settled = harness._wrap_state_no_mem_update(harness._last_raw_tuple)
            st_settled._message_cache = " | ".join(tail_msgs)
            harness.mem.update(st_settled, action_name="", messages=tail_msgs)

    return harness._wrap_state_no_mem_update(harness._last_raw_tuple)


def _replay_bytes_fast(
    harness: Any,
    target_bytes: bytes,
    obs_tuple: Any,
    *,
    settle_prompts_flag: bool,
    step_count_override: int | None,
) -> GameState:
    limit = len(target_bytes)
    bl_idx = harness._blstats_idx
    int_idx = harness._internal_idx
    ps_idx = harness._prog_state_idx
    nh_step = harness.nh.step

    entered_moveloop = False
    prev_fkey: tuple[int, int] | None = None
    last_mem_idx = -1
    prefix_end = 0
    step_msgs: list[str] = []

    if (
        ps_idx >= 0
        and int_idx >= 0
        and bool(obs_tuple[ps_idx][3])
        and not bool(obs_tuple[int_idx][3])
        and not bool(obs_tuple[int_idx][1])
        and not bool(obs_tuple[int_idx][2])
    ):
        entered_moveloop = True
        st0 = harness._wrap_state_no_mem_update(obs_tuple)
        harness.mem.update(st0)
        last_mem_idx = 0
        if bl_idx is not None:
            bl = obs_tuple[bl_idx]
            prev_fkey = (int(bl[23]), int(bl[24]))

    n_ran = 0
    tail_start = limit - 48
    for i, b in enumerate(target_bytes):
        try:
            obs_next, nh_done = nh_step(b)
        except RuntimeError as err:
            if "finished" in str(err).lower():
                harness.done = True
                break
            raise
        n_ran = i + 1
        obs_tuple = obs_next
        if nh_done:
            harness.done = True

        if not entered_moveloop:
            in_ml = (
                bool(obs_tuple[ps_idx][3])
                and not bool(obs_tuple[int_idx][3])
                and not bool(obs_tuple[int_idx][1])
                and not bool(obs_tuple[int_idx][2])
                if (ps_idx >= 0 and int_idx >= 0)
                else True
            )
            if in_ml or nh_done or i == limit - 1:
                entered_moveloop = True
                prefix_end = n_ran
                if i >= tail_start or nh_done:
                    st0 = harness._wrap_state_no_mem_update(obs_tuple)
                    harness.mem.update(st0)
                    last_mem_idx = n_ran
                if bl_idx is not None:
                    bl = obs_tuple[bl_idx]
                    prev_fkey = (int(bl[23]), int(bl[24]))
            if nh_done:
                break
            continue

        harness.step_count += 1
        floor_changed = False
        if bl_idx is not None:
            bl = obs_tuple[bl_idx]
            fkey = (int(bl[23]), int(bl[24]))
            if prev_fkey is not None and fkey != prev_fkey:
                floor_changed = True
            prev_fkey = fkey

        in_tail = i >= tail_start
        if in_tail:
            rm = harness._extract_raw_message(obs_tuple)
            if rm and (not step_msgs or step_msgs[-1] != rm):
                step_msgs.append(rm)

        if floor_changed or (i & 31) == 0 or in_tail or nh_done:
            st = harness._wrap_state_no_mem_update(obs_tuple)
            if step_msgs:
                st._message_cache = " | ".join(step_msgs)
            act_nm = "SEARCH" if b == ord("s") else ACTION_BY_CHAR.get(b, "")
            harness.mem.update(st, action_name=act_nm, messages=step_msgs or None)
            step_msgs = []
            last_mem_idx = n_ran

        if nh_done:
            break

    harness._last_raw_tuple = obs_tuple
    harness.action_bytes.extend(target_bytes[:n_ran])
    if n_ran > 0 and entered_moveloop:
        harness.step_byte_offsets = list(range(prefix_end, n_ran + 1))
    else:
        harness.step_byte_offsets = [0]
    if len(harness.step_byte_offsets) < 2 and n_ran > 0:
        harness.step_byte_offsets.append(n_ran)

    if last_mem_idx != n_ran:
        st_tail = harness._wrap_state_no_mem_update(obs_tuple)
        harness.mem.update(st_tail)

    if step_count_override is not None:
        harness.step_count = int(step_count_override)

    harness._prev_turn = harness._extract_turn(obs_tuple)
    if settle_prompts_flag and not harness.done and harness.auto_dismiss_more:
        tail_msgs: list[str] = []
        settle_prompts(harness, tail_msgs)
        if tail_msgs:
            st_settled = harness._wrap_state_no_mem_update(harness._last_raw_tuple)
            st_settled._message_cache = " | ".join(tail_msgs)
            harness.mem.update(st_settled, action_name="", messages=tail_msgs)

    return harness._wrap_state_no_mem_update(harness._last_raw_tuple)


def replay_steps_impl(
    harness: Any,
    seed: int,
    recorded_bytes: bytes | bytearray,
    step_byte_offsets: Sequence[int],
    stop_at_step: int | None = None,
    exact_mem: bool = True,
    settle_prompts_flag: bool = False,
) -> GameState:
    offsets = [int(x) for x in step_byte_offsets]
    raw_buf = bytes(recorded_bytes)
    total_steps = max(0, len(offsets) - 1)
    target_step = (
        total_steps
        if stop_at_step is None
        else max(0, min(total_steps, int(stop_at_step)))
    )
    reset_end = min(len(raw_buf), max(0, offsets[0])) if offsets else 0

    obs_tuple = _reset_c_engine_for_replay(harness, seed)

    for b in raw_buf[:reset_end]:
        if harness.done:
            break
        b_int = int(b)
        harness.action_bytes.append(b_int)
        obs_next, nh_done, _ = safe_nh_step(harness.nh, b_int)
        if obs_next is not None:
            obs_tuple = obs_next
            harness._last_raw_tuple = obs_tuple
        if nh_done:
            harness.done = True
            break

    harness._prev_turn = harness._extract_turn(obs_tuple)
    harness.step_byte_offsets = [len(harness.action_bytes)]
    st0 = harness._wrap_state_no_mem_update(obs_tuple)
    harness.mem.update(st0)

    for s_idx in range(1, target_step + 1):
        if harness.done:
            break
        b0 = max(0, min(len(raw_buf), offsets[s_idx - 1]))
        b1 = max(b0, min(len(raw_buf), offsets[s_idx]))
        b_slice = raw_buf[b0:b1]
        step_msgs: list[str] = []

        for raw_b in b_slice:
            if harness.done:
                break
            b_int = int(raw_b)
            harness.action_bytes.append(b_int)
            obs_next, nh_done, _ = safe_nh_step(harness.nh, b_int)
            if obs_next is not None:
                obs_tuple = obs_next
                harness._last_raw_tuple = obs_tuple
                rm = harness._extract_raw_message(obs_tuple)
                if rm and (not step_msgs or step_msgs[-1] != rm):
                    step_msgs.append(rm)
            if nh_done:
                harness.done = True
                break

        harness.step_count = s_idx
        harness.step_byte_offsets.append(len(harness.action_bytes))
        turn_advanced = _update_turn_stall_state(harness, obs_tuple)
        _update_linger_after_step(harness, obs_tuple)

        if exact_mem or s_idx == target_step:
            st = harness._wrap_state_no_mem_update(obs_tuple)
            if step_msgs:
                st._message_cache = " | ".join(step_msgs)
            act_nm = _action_name_for_slice(b_slice, turn_advanced=turn_advanced)
            harness.mem.update(st, action_name=act_nm, messages=step_msgs)

    if settle_prompts_flag and not harness.done and harness.auto_dismiss_more:
        tail_msgs: list[str] = []
        settle_prompts(harness, tail_msgs)
        if tail_msgs:
            st_settled = harness._wrap_state_no_mem_update(harness._last_raw_tuple)
            st_settled._message_cache = " | ".join(tail_msgs)
            harness.mem.update(st_settled, action_name="", messages=tail_msgs)

    return harness._wrap_state_no_mem_update(harness._last_raw_tuple)
