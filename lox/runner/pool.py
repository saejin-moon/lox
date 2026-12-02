"""
Persistent Multi-Core NLE Worker Pool & Conditional Function-Trigger Evaluator.
- Each worker process initializes a `NetHackHarness` once and reuses it across episodes.
- Compiles `policy_code` + `macros_code` once per batch per worker.
- Enforces Conditional Episode Filtering: in `FUNC_MOD_ADD` mode, episodes that do not
  trigger any modified/added function (`triggered == False`) are immediately discarded
  and excluded from stats and database storage.
"""

from __future__ import annotations

# Thread env vars must be pinned before numpy/numba/lox_core initialize below.
# ruff: noqa: E402
import json
import multiprocessing as mp
import os
import re
import signal
import threading
import time
from collections import Counter, OrderedDict, deque
from collections.abc import Callable, Iterator
from typing import Any

# Pin native library / Numba / Rayon worker threads before importing numpy/lox_core
# so multi-process pool workers never oversubscribe CPU cores.
for _thread_var in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "RAYON_NUM_THREADS",
    "NUMBA_NUM_THREADS",
):
    os.environ.setdefault(_thread_var, "1")

import numpy as np

from lox.core.contracts import (
    BatchEvaluation,
    EpisodeRun,
    split_full_and_shard_runs,
)
from lox.core.records import (
    RunRecord,
    compute_policy_hash,
    detect_entropy_collapse,
    pack_step_offsets,
)
from lox.db.summarizer import summarize_episode_ticks
from lox.env import get_adapter
from lox.env.actions import Action
from lox.env.base import EnvHarness
from lox.env.harness import policy_handles_menus
from lox.lang.compiler import CompiledPolicy, compile_policy_package
from lox.lang.instrument import PolicyLoopError
from lox.lang.validator import PolicyValidationError
from lox.ui.console import ui

# Process-local persistent state inside worker processes
_WORKER_HARNESS: EnvHarness | None = None
_WORKER_ROLE: str = "val-hum-law-fem"
_WORKER_MAX_STEPS: int = 5000
_WORKER_BENCHMARK: str = "nethack"
_WORKER_CANCEL_EPOCH: Any = None
_WORKER_COMPILED_CACHE: OrderedDict[
    tuple[str, str, tuple[tuple[str, str], ...]], CompiledPolicy
] = OrderedDict()
_WORKER_COMPILED_CACHE_MAX = 16


def _pin_worker_threads() -> None:
    """Pin single-threaded BLAS/Rayon/Numba execution inside each pool worker."""
    for var in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "RAYON_NUM_THREADS",
        "NUMBA_NUM_THREADS",
    ):
        os.environ[var] = "1"
    try:
        import numba

        if hasattr(numba, "set_num_threads"):
            numba.set_num_threads(1)
    except Exception:
        pass


def _summarize_end_reason(msg: str, default: str = "died") -> str:
    """Extract a descriptive end_reason (up to 100 chars), preferring lethal/terminal clauses."""
    clean = " ".join((msg or "").split()).strip()
    if not clean:
        return default
    if len(clean) <= 100:
        return clean
    parts = [p.strip() for p in re.split(r"(?<=[.!?|])\s+", clean) if p.strip()]
    for part in reversed(parts):
        low = part.lower()
        if any(
            tok in low
            for tok in (
                "die",
                "killed",
                "starv",
                "slain",
                "petrif",
                "poison",
                "drown",
                "quit",
            )
        ):
            return part[-100:] if len(part) > 100 else part
    return clean[-100:]


def _init_worker(
    role: str,
    max_steps: int,
    benchmark: str = "nethack",
    cancel_epoch: Any = None,
) -> None:
    _pin_worker_threads()
    from lox.lang.compiler import prewarm_numpy_internals

    prewarm_numpy_internals()
    # Ignore SIGINT in worker processes so Ctrl+C in the terminal is handled cleanly by the main process
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    global \
        _WORKER_HARNESS, \
        _WORKER_ROLE, \
        _WORKER_MAX_STEPS, \
        _WORKER_BENCHMARK, \
        _WORKER_CANCEL_EPOCH
    _WORKER_ROLE = role
    _WORKER_MAX_STEPS = max_steps
    _WORKER_BENCHMARK = benchmark
    _WORKER_CANCEL_EPOCH = cancel_epoch
    _WORKER_HARNESS = get_adapter(benchmark).create_harness(
        role=role, max_steps=max_steps
    )


def _get_worker_harness(
    role: str, max_steps: int, benchmark: str = "nethack"
) -> EnvHarness:
    global _WORKER_HARNESS, _WORKER_ROLE, _WORKER_MAX_STEPS, _WORKER_BENCHMARK
    if (
        _WORKER_HARNESS is None
        or _WORKER_ROLE != role
        or _WORKER_BENCHMARK != benchmark
    ):
        if _WORKER_HARNESS is not None:
            _WORKER_HARNESS.close()
        _WORKER_ROLE = role
        _WORKER_MAX_STEPS = max_steps
        _WORKER_BENCHMARK = benchmark
        _WORKER_HARNESS = get_adapter(benchmark).create_harness(
            role=role, max_steps=max_steps
        )
    else:
        _WORKER_MAX_STEPS = max_steps
        _WORKER_HARNESS.max_steps = max_steps
    return _WORKER_HARNESS


def _get_compiled_policy(
    policy_code: str, macros_code: str, skills: dict[str, str] | None = None
) -> CompiledPolicy:
    skills_tuple = tuple(sorted((skills or {}).items()))
    key = (policy_code, macros_code, skills_tuple)
    cached = _WORKER_COMPILED_CACHE.get(key)
    if cached is not None:
        _WORKER_COMPILED_CACHE.move_to_end(key)
        return cached
    compiled = compile_policy_package(policy_code, macros_code, skills=skills)
    _WORKER_COMPILED_CACHE[key] = compiled
    while len(_WORKER_COMPILED_CACHE) > _WORKER_COMPILED_CACHE_MAX:
        _WORKER_COMPILED_CACHE.popitem(last=False)
    return compiled


def run_single_episode(task: dict[str, Any]) -> dict[str, Any]:
    """
    Executes one episode on the persistent worker harness.
    If `target_functions` is non-empty and none of them were called during the episode,
    returns `{"triggered": False, "seed": seed, "steps": steps}` immediately without
    building tick logs or summaries (disappearing into the ether as required).
    """
    t0 = time.perf_counter()
    seed = int(task["seed"])
    task_epoch = task.get("_cancel_epoch")
    if (
        task_epoch is not None
        and _WORKER_CANCEL_EPOCH is not None
        and int(task_epoch) != int(_WORKER_CANCEL_EPOCH.value)
    ):
        return {"triggered": False, "cancelled": True, "seed": seed, "steps": 0}
    run_id = str(task["run_id"])
    role = str(task.get("role", "val-hum-law-fem"))
    max_steps = int(task.get("max_steps", 25000))
    policy_code = str(task["policy_code"])
    macros_code = str(task.get("macros_code", ""))
    target_functions: list[str] = list(task.get("target_functions") or [])
    param_overrides: dict[str, float] | None = task.get("param_overrides")
    record_ticks: bool = bool(task.get("record_ticks", True))
    benchmark = str(task.get("benchmark", "nethack"))
    skills = task.get("skills")

    harness = _get_worker_harness(role, max_steps, benchmark=benchmark)
    if hasattr(harness, "allow_menu_linger"):
        harness.allow_menu_linger = policy_handles_menus(policy_code, skills)
    compiled = _get_compiled_policy(policy_code, macros_code, skills=skills)
    runner = compiled.create_runner()

    replay_bytes = task.get("replay_bytes")
    post_replay_max_steps = task.get("post_replay_max_steps")
    is_shard = replay_bytes is not None

    if is_shard:
        state = harness.replay_bytes(seed=seed, recorded_bytes=replay_bytes)
        if harness.done and replay_bytes and len(replay_bytes) > 1:
            buf_sh = bytes(replay_bytes)
            for back in (30, 80, max(120, len(buf_sh) // 2)):
                state = harness.replay_bytes(
                    seed=seed,
                    recorded_bytes=buf_sh,
                    stop_at_byte_idx=max(1, len(buf_sh) - back),
                )
                if not harness.done:
                    break
        runner.tracer.reset_for_episode()
        max_steps = int(post_replay_max_steps or 200)
        harness.step_count = 0
        harness.max_steps = max_steps
        if harness.done:
            msg = getattr(state, "message", "") or ""
            wall_ms = (time.perf_counter() - t0) * 1000.0
            return EpisodeRun(
                {
                    "triggered": True,
                    "is_shard": True,
                    "shard_id": str(task.get("shard_id") or ""),
                    "run_id": run_id,
                    "seed": seed,
                    "role": role,
                    "steps": 0,
                    "turns": int(getattr(state, "turn", 0) or 0),
                    "score": int(getattr(state, "score", 0) or 0),
                    "gold": int(getattr(state, "gold", 0) or 0),
                    "max_depth": max(1, int(getattr(state, "depth", 1) or 1)),
                    "depth": max(1, int(getattr(state, "depth", 1) or 1)),
                    "final_hp": int(getattr(state, "hp", 0) or 0),
                    "max_hp": int(getattr(state, "max_hp", 0) or 0),
                    "final_ac": int(
                        getattr(state, "ac", 10)
                        if getattr(state, "ac", None) is not None
                        else 10
                    ),
                    "xp_level": max(1, int(getattr(state, "xp_level", 1) or 1)),
                    "achievements": 0,
                    "end_reason": msg.split(".")[0][:60]
                    if msg
                    else "shard_already_done",
                    "death_message": msg[:160],
                    "summary_digest": f"Overview: Shard already terminated before replay end ({msg[:80] or 'done'})",
                    "game_log": msg[:160],
                    "milestones": {"shard_already_done": True},
                    "action_bytes": bytes(harness.action_bytes),
                    "step_byte_offsets": list(
                        getattr(harness, "step_byte_offsets", ())
                    ),
                    "last_active_function": "root",
                    "wall_ms": round(wall_ms, 2),
                    "auto_esc_count": 0,
                    "subgen_preemptions": 0,
                    "policy_exceptions": 0,
                    "unique_tiles": 1,
                    "pct_wait": 0.0,
                    "pct_search": 0.0,
                    "starved_with_food": False,
                    "died_unarmored": False,
                    "worn_oprop_count": 0,
                    "dungeons_visited": 1,
                    "ticks": [],
                    "triggered_functions": {},
                    "fn_turns": {},
                    "registered_params": {},
                }
            )
        harness.done = False
        if hasattr(state, "mem") and hasattr(state.mem, "kv"):
            for k, v in state.mem.kv.items():
                if hasattr(runner.instance, k):
                    setattr(runner.instance, k, v)
            setattr(runner.instance, "kv", state.mem.kv)
    else:
        state = harness.reset(seed=seed)
        if hasattr(state, "mem") and hasattr(state.mem, "kv"):
            setattr(runner.instance, "kv", state.mem.kv)
    curr_d = getattr(state, "depth", len(getattr(state, "achievements", ())) + 1)
    max_depth = max(1, curr_d)
    last_score = getattr(state, "score", len(getattr(state, "achievements", ())) * 100)
    last_gold = getattr(state, "gold", 0)
    last_ac = getattr(state, "ac", 10)
    last_xl = getattr(state, "xp_level", 1)
    last_hp = getattr(state, "hp", 9)
    last_max_hp = getattr(state, "max_hp", 9)
    last_turn = getattr(state, "turn", getattr(state, "step_count", 0))
    last_active_fn = "root"
    end_reason = "ended"
    death_msg = ""
    visited_positions = {
        (
            int(getattr(state, "dungeon_num", 0) or 0),
            int(curr_d),
            int(state.y),
            int(state.x),
        )
    }
    visited_dungeons: set[int] = {int(getattr(state, "dungeon_num", 0) or 0)}
    try:
        last_worn_oprop_count = int(
            getattr(state, "worn_oprop_mask", 0) or 0
        ).bit_count()
    except Exception:
        last_worn_oprop_count = 0
    wait_count = 0
    search_count = 0
    stairs_down_found = bool(
        getattr(state, "stairs_down_pos", None) is not None
        or (hasattr(state, "is_stairs_down") and state.is_stairs_down(state.y, state.x))
        or curr_d > 1
    )

    ticks: list[dict[str, Any]] = []
    last_inv_items: list[Any] = []
    last_inv_summary: str = ""

    def _summarize_inv(st_obj: Any) -> tuple[bool, list[Any], str]:
        if not hasattr(st_obj, "inventory"):
            return False, [], ""
        try:
            raw_inv = (
                st_obj.inventory() if callable(st_obj.inventory) else st_obj.inventory
            )
            if not raw_inv:
                return True, [], ""
            items_list = (
                list(raw_inv) if isinstance(raw_inv, (list, tuple, set)) else []
            )
            parts: list[str] = []
            for it in items_list:
                ltr = getattr(it, "letter", "?")
                nm = getattr(it, "name", "") or getattr(it, "char", "?")
                tags = []
                if getattr(it, "is_wielded", False):
                    tags.append("wielded")
                if getattr(it, "is_worn", False):
                    tags.append("worn")
                elif getattr(it, "is_armor", False):
                    tags.append("unworn")
                if getattr(it, "is_cursed", False):
                    tags.append("cursed")
                tag_s = f"({','.join(tags)})" if tags else ""
                parts.append(f"{ltr}:{nm}{tag_s}")
            return True, items_list, "; ".join(parts)
        except Exception:
            return False, [], ""

    _inv_ok0, last_inv_items, last_inv_summary = _summarize_inv(state)
    last_depth = max(1, int(getattr(state, "depth", 1) or 1))
    exception_tracebacks: list[str] = []
    info: dict[str, Any] = {}

    for step_idx in range(1, max_steps + 1):
        if (
            task_epoch is not None
            and _WORKER_CANCEL_EPOCH is not None
            and (step_idx & 127) == 0
            and int(task_epoch) != int(_WORKER_CANCEL_EPOCH.value)
        ):
            return {
                "triggered": False,
                "cancelled": True,
                "seed": seed,
                "steps": step_idx - 1,
            }
        try:
            raw_act, active_fn = runner.next_action(state)
        except PolicyLoopError as loop_err:
            raw_act = Action.WAIT
            active_fn = runner.tracer.active_fn
            end_reason = f"loop_guard:{active_fn}"
            death_msg = str(loop_err)
            runner.policy_exceptions += 1
            break
        except Exception as exc:
            import traceback

            raw_act = Action.WAIT
            active_fn = runner.tracer.active_fn
            end_reason = f"policy_error:{type(exc).__name__}"
            death_msg = str(exc)[:120]
            runner.policy_exceptions += 1
            try:
                frames = traceback.extract_tb(exc.__traceback__)
                loc = (
                    f"{os.path.basename(frames[-1].filename)}:{frames[-1].lineno} in {frames[-1].name}: "
                    if frames
                    else ""
                )
            except Exception:
                loc = ""
            exception_tracebacks.append(f"{loc}{type(exc).__name__}: {str(exc)[:160]}")
            break

        raw_byte = getattr(raw_act, "byte_val", None)
        raw_seq = getattr(raw_act, "bytes_seq", None)
        is_wait = (
            raw_act == Action.WAIT
            or raw_act == "."
            or raw_byte == ord(".")
            or raw_seq == (ord("."),)
        )
        is_search = (
            raw_act == Action.SEARCH
            or raw_act == "s"
            or raw_byte == ord("s")
            or raw_seq == (ord("s"),)
        )
        if is_wait:
            wait_count += 1
        elif is_search:
            search_count += 1

        last_active_fn = active_fn
        prev_d = getattr(state, "depth", 1)
        next_state, done, info = harness.step(raw_act)

        next_d = getattr(
            next_state, "depth", len(getattr(next_state, "achievements", ())) + 1
        )
        if not done and next_d > 0:
            visited_positions.add(
                (
                    int(getattr(next_state, "dungeon_num", 0) or 0),
                    int(next_d),
                    int(next_state.y),
                    int(next_state.x),
                )
            )
        if not stairs_down_found and (
            getattr(next_state, "stairs_down_pos", None) is not None
            or (
                hasattr(next_state, "is_stairs_down")
                and next_state.is_stairs_down(next_state.y, next_state.x)
            )
            or next_d > 1
        ):
            stairs_down_found = True

        if next_d > max_depth:
            max_depth = next_d
        next_sc = getattr(
            next_state, "score", len(getattr(next_state, "achievements", ())) * 100
        )
        if next_sc > last_score or (not done and next_sc >= 0):
            last_score = next_sc
        # On the terminal tombstone frame (done=True and next_d<=0), NLE zeroes out blstats (AC=0, gold=0, XL=0).
        # Preserve the hero's true pre-death AC, gold, XL, and max_hp from the last alive state!
        if not done and next_d > 0:
            last_gold = getattr(next_state, "gold", last_gold)
            last_ac = getattr(next_state, "ac", last_ac)
            visited_dungeons.add(int(getattr(next_state, "dungeon_num", 0) or 0))
            if step_idx == 1 or (step_idx & 15) == 0 or next_d != prev_d:
                try:
                    last_worn_oprop_count = int(
                        getattr(next_state, "worn_oprop_mask", 0) or 0
                    ).bit_count()
                except Exception:
                    pass
        next_xl = getattr(next_state, "xp_level", 1)
        if next_xl > 0:
            last_xl = next_xl
        last_hp = getattr(next_state, "hp", 0)
        if not done and next_d > 0:
            last_depth = next_d
        next_max_hp = getattr(next_state, "max_hp", 0)
        if next_max_hp > 0:
            last_max_hp = next_max_hp
        next_turn = getattr(
            next_state, "turn", getattr(next_state, "step_count", step_idx)
        )
        if next_turn >= last_turn:
            last_turn = next_turn

        if not done and (step_idx == 1 or next_d != prev_d or step_idx % 20 == 0):
            inv_ok, cur_items, cur_sum = _summarize_inv(next_state)
            if inv_ok:
                last_inv_items, last_inv_summary = cur_items, cur_sum
        elif done:
            inv_ok, cur_items, cur_sum = _summarize_inv(state)
            if inv_ok:
                last_inv_items, last_inv_summary = cur_items, cur_sum

        if record_ticks:
            raw_key = int(harness.action_bytes[-1]) if harness.action_bytes else 0
            vis_mons = ""
            if (
                done or step_idx % 5 == 0 or last_hp < getattr(state, "hp", 0)
            ) and hasattr(next_state, "visible_monsters"):
                mons = next_state.visible_monsters()
                if not mons and done and hasattr(state, "visible_monsters"):
                    mons = state.visible_monsters()
                if mons:
                    py0, px0 = int(next_state.y), int(next_state.x)
                    mons_sorted = sorted(
                        mons,
                        key=lambda m: max(abs(int(m.y) - py0), abs(int(m.x) - px0)),
                    )
                    mon_parts = []
                    for m in mons_sorted[:12]:
                        pet_tag = "pet," if getattr(m, "is_pet", False) else ""
                        m_info = getattr(m, "info", None)
                        diff = getattr(m_info, "difficulty", None) if m_info else None
                        d_tag = f"d{diff}" if diff is not None else ""
                        tag_str = f"[{pet_tag}{d_tag}]" if (pet_tag or d_tag) else ""
                        m_nm = getattr(m, "name", None) or (
                            m_info.name if m_info else "?"
                        )
                        mon_parts.append(f"{m.char}({m_nm}{tag_str}@{m.y},{m.x})")
                    vis_mons = ", ".join(mon_parts)
            tick_inv = (
                last_inv_summary
                if (done or step_idx == 1 or next_d != prev_d or step_idx % 20 == 0)
                else ""
            )
            ticks.append(
                {
                    "turn": last_turn,
                    "step_idx": step_idx,
                    "depth": next_d if next_d > 0 else prev_d,
                    "dungeon_num": getattr(next_state, "dungeon_num", 0),
                    "hp": last_hp,
                    "max_hp": last_max_hp,
                    "energy": getattr(next_state, "energy", 0),
                    "ac": last_ac,
                    "xp_level": last_xl,
                    "score": last_score,
                    "hunger_state": getattr(next_state, "hunger_state", 0),
                    "condition_mask": getattr(next_state, "condition_mask", 0),
                    "y": next_state.y,
                    "x": next_state.x,
                    "action_name": info.get("action_name", ""),
                    "raw_key": raw_key,
                    "active_function": active_fn,
                    "message": getattr(next_state, "message", ""),
                    "byte_offset": len(harness.action_bytes),
                    "visible_monsters": vis_mons,
                    "inventory_summary": tick_inv,
                    "achievements": len(getattr(next_state, "achievements", ())),
                }
            )

        state = next_state
        if done:
            msg = state.message
            death_msg = msg[:160]
            if info.get("is_ascended"):
                end_reason = "ascended"
            elif info.get("stalled_zero_turn"):
                end_reason = "stalled_zero_turn"
                if not death_msg:
                    death_msg = f"Zero-turn action stall ({getattr(harness, 'consecutive_zero_turn_steps', 100)} consecutive steps)"
            elif info.get("truncated"):
                end_reason = "max_steps"
            elif (
                last_hp <= 0
                or "die" in msg.lower()
                or "killed" in msg.lower()
                or "starv" in msg.lower()
            ):
                end_reason = _summarize_end_reason(msg, default="died")
            else:
                end_reason = _summarize_end_reason(msg, default="ended")
            break

    # Check Conditional Episode Filter: did the episode actually trigger the target function(s)?
    is_priority_seed = bool(task.get("is_priority_seed", False))
    enforce_trigger = bool(
        task.get("enforce_trigger", not is_priority_seed and not is_shard)
    )
    if (
        enforce_trigger
        and target_functions
        and runner.policy_exceptions == 0
        and not runner.tracer.triggered_any(target_functions)
    ):
        return {
            "triggered": False,
            "seed": seed,
            "steps": harness.step_count,
            "registered_params": {},
        }

    wall_ms = (time.perf_counter() - t0) * 1000.0
    if benchmark != "nethack":
        adapter = get_adapter(benchmark)
        summary_digest, game_log, milestones = (
            adapter.extract_milestones_and_stalls(ticks)
            if record_ticks and ticks
            else (
                f"Overview: Progress={last_depth} (Max={max_depth}) | Steps={last_turn} | Score={last_score}",
                death_msg,
                {
                    "depths_visited": [max_depth],
                    "achievements": getattr(state, "achievements", set()),
                },
            )
        )
    else:
        summary_digest, game_log, milestones = (
            summarize_episode_ticks(ticks)
            if record_ticks and ticks
            else (
                f"Overview: Depth={last_depth} (Max={max_depth}) | Turns={last_turn} | Score={last_score}",
                death_msg,
                {"depths_visited": [max_depth], "best_ac": last_ac, "max_xl": last_xl},
            )
        )

    # Check tactical blunder flags at death using the last alive inventory snapshot
    death_low = f"{death_msg} {end_reason}".lower()
    is_starved = (
        "starv" in death_low or "lack of food" in death_low or "faint" in death_low
    )
    starved_with_food = False
    died_unarmored = False

    if not last_inv_items and hasattr(state, "inventory"):
        _inv_ok_end, last_inv_items, last_inv_summary = _summarize_inv(state)

    unworn_armor = False
    if last_inv_items:
        try:
            has_food = any(
                getattr(it, "is_food", False)
                or getattr(it, "oclass", None) == 7
                or getattr(it, "char", "") == "%"
                for it in last_inv_items
            )
            starved_with_food = bool(is_starved and has_food)
            has_armor = any(
                getattr(it, "is_armor", False) or getattr(it, "oclass", None) == 3
                for it in last_inv_items
            )
            unworn_armor = any(
                (getattr(it, "is_armor", False) or getattr(it, "oclass", None) == 3)
                and not getattr(it, "is_worn", False)
                and not getattr(it, "is_cursed", False)
                for it in last_inv_items
            )
            died_unarmored = bool(
                not info.get("is_ascended") and last_ac >= 10 and has_armor
            )
        except Exception:
            unworn_armor = False

    if isinstance(milestones, dict):
        milestones["final_inventory"] = last_inv_summary
        milestones["final_ac_true"] = last_ac
        milestones["unworn_armor_in_pack"] = bool(unworn_armor)
        if exception_tracebacks:
            milestones["exception_tracebacks"] = list(
                dict.fromkeys(exception_tracebacks)
            )[:8]

    total_steps = max(1, harness.step_count)
    pct_wait = round((wait_count / total_steps) * 100.0, 2)
    pct_search = round((search_count / total_steps) * 100.0, 2)

    # Preserve 100% full, lossless ticks for exact SQL window queries and action aggregations
    full_ticks = ticks

    return EpisodeRun(
        {
            "triggered": True,
            "is_shard": is_shard,
            "shard_id": str(task.get("shard_id", "")),
            "run_id": run_id,
            "seed": seed,
            "role": role,
            "depth": int(
                locals().get("last_depth", state.depth or 1) or state.depth or 1
            ),
            "max_depth": max_depth,
            "score": last_score,
            "achievements": 0,
            "turns": last_turn,
            "steps": harness.step_count,
            "xp_level": last_xl,
            "final_xp_level": last_xl,
            "final_hp": last_hp,
            "max_hp": last_max_hp,
            "final_max_hp": last_max_hp,
            "final_ac": last_ac,
            "gold": last_gold,
            "end_reason": end_reason,
            "death_message": death_msg,
            "summary_digest": summary_digest,
            "game_log": game_log,
            "milestones": milestones,
            "auto_esc_count": runner.auto_esc_count
            + int(getattr(harness, "prompt_aborts", 0)),
            "subgen_preemptions": runner.subgen_preemptions,
            "policy_exceptions": runner.policy_exceptions,
            "unique_tiles": len(visited_positions),
            "pct_wait": pct_wait,
            "pct_search": pct_search,
            "starved_with_food": starved_with_food,
            "died_unarmored": died_unarmored,
            "stairs_down_found": stairs_down_found,
            "worn_oprop_count": int(last_worn_oprop_count),
            "dungeons_visited": max(1, len(visited_dungeons)),
            "triggered_functions": dict(runner.tracer.fn_calls),
            "functions_triggered": dict(runner.tracer.fn_calls),
            "fn_turns": dict(runner.tracer.fn_turns),
            "function_turns": dict(runner.tracer.fn_turns),
            "last_active_function": last_active_fn,
            "action_bytes": bytes(harness.action_bytes),
            "step_byte_offsets": list(getattr(harness, "step_byte_offsets", ())),
            "wall_ms": round(wall_ms, 2),
            "ticks": full_ticks,
            "registered_params": {},
        }
    )


def run_single_episode_v2(task: dict[str, Any]) -> RunRecord:
    """
    Lean v2 episode runner: zero per-tick dict allocation and zero `ticks` table writes.
    Captures O(1) summary observables, `step - 2` penultimate state snapshot, exact
    policy `action_hist`, `fn_call_counts`, `entropy_collapse_step`, `action_bytes`,
    and packed uint32 `step_byte_offsets`.
    """
    seed = int(task["seed"])
    run_id = str(task["run_id"])
    role = str(task.get("role", "val-hum-law-fem"))
    max_steps = int(task.get("max_steps", 10_000))
    policy_code = str(task["policy_code"])
    skills: dict[str, str] | None = task.get("skills")
    policy_hash = str(
        task.get("policy_hash") or compute_policy_hash(policy_code, skills)
    )
    benchmark = str(task.get("benchmark", "nethack"))
    store_replay_bytes = bool(task.get("store_replay_bytes", True))

    adapter = get_adapter(benchmark)
    harness = _get_worker_harness(role, max_steps, benchmark=benchmark)
    if hasattr(harness, "allow_menu_linger"):
        override_ml = task.get("allow_menu_linger")
        # Standardized to True for all v2 runs so checkpoints and reference replays share
        # an identical `options_fingerprint` with zero menu-linger drift.
        harness.allow_menu_linger = True if override_ml is None else bool(override_ml)
    compiled = _get_compiled_policy(policy_code, "", skills=skills)
    runner = compiled.create_runner()

    state = harness.reset(seed=seed)

    def _fast_snapshot(st: Any) -> dict[str, Any]:
        return {
            "step": int(getattr(st, "step_count", 0) or 0),
            "turn": int(getattr(st, "turn", 0) or 0),
            "depth": int(getattr(st, "depth", 0) or 0),
            "dungeon_num": int(getattr(st, "dungeon_num", 0) or 0),
            "y": int(getattr(st, "y", 0) or 0),
            "x": int(getattr(st, "x", 0) or 0),
            "hp": int(getattr(st, "hp", 0) or 0),
            "max_hp": int(getattr(st, "max_hp", 0) or 0),
            "ac": int(
                getattr(st, "ac", 10) if getattr(st, "ac", None) is not None else 10
            ),
            "xp_level": int(getattr(st, "xp_level", 1) or 1),
            "score": int(getattr(st, "score", 0) or 0),
            "hunger_state": int(
                getattr(st, "hunger_state", 1)
                if getattr(st, "hunger_state", None) is not None
                else 1
            ),
            "message": str(getattr(st, "message", "") or "")[:240],
        }

    recent_snaps: deque[dict[str, Any]] = deque(maxlen=3)
    recent_snaps.append(_fast_snapshot(state))

    action_hist: Counter[str] = Counter()
    action_seq: list[str] = []
    state_hashes: list[int] = []
    visited_tiles: set[tuple[int, int, int, int]] = set()
    visited_dungeons: set[int] = set()

    cur_d = int(getattr(state, "depth", 1) or 1)
    max_depth = cur_d
    last_live = recent_snaps[-1]
    if cur_d > 0:
        dnum0 = int(getattr(state, "dungeon_num", 0) or 0)
        visited_dungeons.add(dnum0)
        visited_tiles.add(
            (
                dnum0,
                cur_d,
                int(getattr(state, "y", 0) or 0),
                int(getattr(state, "x", 0) or 0),
            )
        )

    terminal_reason = "horizon"
    is_win = False
    stalled_zero_turn = False
    truncated = False

    while not harness.done:
        try:
            action, _active_fn = runner.next_action(state)
        except Exception:
            runner.policy_exceptions += 1
            terminal_reason = "exception"
            break

        next_state, done, info = harness.step(action)
        act_name = str(info.get("action_name") or "")
        action_hist[act_name] += 1
        action_seq.append(act_name)

        snap = _fast_snapshot(next_state)
        state_hashes.append(
            hash(
                (
                    snap["dungeon_num"],
                    snap["depth"],
                    snap["y"],
                    snap["x"],
                    snap["hp"],
                    snap["score"],
                )
            )
        )
        if snap["depth"] > 0:
            max_depth = max(max_depth, snap["depth"])
            visited_dungeons.add(snap["dungeon_num"])
            visited_tiles.add(
                (snap["dungeon_num"], snap["depth"], snap["y"], snap["x"])
            )
            last_live = snap
        recent_snaps.append(snap)

        state = next_state
        if done:
            is_win = bool(info.get("is_ascended") or info.get("is_solved"))
            stalled_zero_turn = bool(info.get("stalled_zero_turn"))
            truncated = bool(info.get("truncated"))
            break

    if is_win:
        terminal_reason = "win"
    elif runner.policy_exceptions > 0:
        terminal_reason = "exception"
    elif stalled_zero_turn:
        terminal_reason = "zero_turn_stall"
    elif truncated or int(harness.step_count) >= max_steps:
        terminal_reason = "horizon"
    else:
        terminal_reason = "death"

    # Penultimate state at step - 2 (fallback to earliest live pre-death snapshot)
    penultimate: dict[str, Any]
    if len(recent_snaps) >= 3:
        cand_pen = recent_snaps[0]
        penultimate = cand_pen if cand_pen.get("depth", 0) > 0 else last_live
    else:
        penultimate = last_live

    obs_summary = {
        "depth": last_live["depth"],
        "max_depth": max(1, max_depth),
        "turns": last_live["turn"],
        "score": last_live["score"],
        "xp_level": last_live["xp_level"],
        "final_hp": int(getattr(state, "hp", 0) or 0),
        "max_hp": last_live["max_hp"],
        "final_ac": last_live["ac"],
        "gold": int(getattr(state, "gold", 0) or 0),
        "dungeons_visited": max(1, len(visited_dungeons)),
        "unique_tiles": len(visited_tiles),
        "auto_esc_count": int(getattr(runner, "auto_esc_count", 0) or 0),
        "policy_exceptions": int(getattr(runner, "policy_exceptions", 0) or 0),
    }
    primary_metric, aux_metrics = adapter.raw_progress_metrics(obs_summary)
    ent_step = detect_entropy_collapse(action_seq, state_hashes, window=40)

    raw_bytes = bytes(harness.action_bytes) if store_replay_bytes else b""
    packed_offsets = (
        pack_step_offsets(list(getattr(harness, "step_byte_offsets", ())))
        if store_replay_bytes
        else b""
    )

    return RunRecord(
        run_id=run_id,
        policy_hash=policy_hash,
        seed=seed,
        primary_metric=float(primary_metric),
        aux_metrics=aux_metrics,
        steps=int(harness.step_count),
        terminal_reason=terminal_reason,
        penultimate_state=penultimate,
        action_hist=dict(action_hist),
        fn_call_counts=dict(runner.tracer.fn_calls),
        entropy_collapse_step=ent_step,
        action_bytes=raw_bytes,
        step_byte_offsets=packed_offsets,
    )


class PersistentEvalPool:
    """
    Manages a persistent pool of NLE worker processes across generations.
    Supports:
    - Fixed episode budgets (`FULL_WRITE`: 10,000 eps)
    - Conditional function-triggered budgets (`FUNC_MOD_ADD`: 1,000 triggered eps per modified function,
      discarding any episode that doesn't call the target function)
    - Sequential early stopping callbacks (`early_stop_fn`)
    """

    def __init__(
        self,
        workers: int = 8,
        role: str = "val-hum-law-fem",
        max_steps: int = 25000,
        benchmark: str = "nethack",
    ):
        self.workers = max(1, int(workers))
        self.role = role
        self.max_steps = max_steps
        self.benchmark = benchmark
        self._pool: Any = None
        self._pool_lock = threading.RLock()
        self._pool_cond = threading.Condition(self._pool_lock)
        self._pool_gen: int = 0
        self._active_pool_consumers: dict[int, int] = {}
        self._retiring_pools: dict[int, Any] = {}
        self._cancel_epoch = mp.get_context("spawn").Value("i", 0)

    def _ensure_pool(self) -> Any:
        if self.workers <= 1:
            return None
        with self._pool_lock:
            if self._pool is None:
                ctx = mp.get_context("spawn")
                self._pool = ctx.Pool(
                    processes=self.workers,
                    initializer=_init_worker,
                    initargs=(
                        self.role,
                        self.max_steps,
                        self.benchmark,
                        self._cancel_epoch,
                    ),
                )
                self._pool_gen += 1
            return self._pool

    def _acquire_pool(self) -> tuple[Any, int]:
        if self.workers <= 1:
            return None, self._pool_gen
        with self._pool_cond:
            pool = self._ensure_pool()
            return pool, self._pool_gen

    @staticmethod
    def _terminate_and_join_pool(pool: Any) -> None:
        if pool is None:
            return
        try:
            if hasattr(pool, "terminate"):
                pool.terminate()
            if hasattr(pool, "join"):
                pool.join()
        except Exception:
            pass

    def _iter_pool_results(self, it: Any, pool_gen: int | None) -> Iterator[Any]:
        """Yield pool results with timeout-polled pool_gen checks and consumer tracking.

        Supports dummy list-returning pools in unit tests (`hasattr(it, 'next')` check)
        while preventing deadlocks when a concurrent thread retires/recovers the pool.
        """
        if not hasattr(it, "next"):
            yield from it
            return

        tracked_gen: int | None = None
        if pool_gen is not None and hasattr(self, "_pool_cond"):
            with self._pool_cond:
                if self._pool_gen != pool_gen:
                    raise RuntimeError(
                        "Worker pool recovered concurrently before iteration; retrying on fresh pool"
                    )
                self._active_pool_consumers[pool_gen] = (
                    self._active_pool_consumers.get(pool_gen, 0) + 1
                )
                tracked_gen = pool_gen

        try:
            while True:
                try:
                    yield it.next(timeout=0.5)
                except (mp.TimeoutError, TimeoutError):
                    if tracked_gen is not None and hasattr(self, "_pool_cond"):
                        with self._pool_cond:
                            if self._pool_gen != tracked_gen:
                                raise RuntimeError(
                                    "Worker pool recovered concurrently during iteration; retrying on fresh pool"
                                )
                    continue
                except StopIteration:
                    break
        finally:
            if tracked_gen is not None and hasattr(self, "_pool_cond"):
                pool_to_close = None
                with self._pool_cond:
                    cur = self._active_pool_consumers.get(tracked_gen, 0) - 1
                    if cur <= 0:
                        self._active_pool_consumers.pop(tracked_gen, None)
                        pool_to_close = self._retiring_pools.pop(tracked_gen, None)
                    else:
                        self._active_pool_consumers[tracked_gen] = cur
                    self._pool_cond.notify_all()
                if pool_to_close is not None:
                    self._terminate_and_join_pool(pool_to_close)

    def _recover_pool(self, failed_gen: int) -> tuple[Any, int]:
        if self.workers <= 1:
            return None, self._pool_gen
        pool_to_close = None
        with self._pool_cond:
            if self._pool is not None and self._pool_gen != failed_gen:
                return self._pool, self._pool_gen
            old_pool = self._pool
            if old_pool is not None:
                self._retiring_pools[failed_gen] = old_pool
            self._pool = None
            self._pool_gen += 1
            self._pool_cond.notify_all()

            deadline = time.monotonic() + 2.0
            while self._active_pool_consumers.get(failed_gen, 0) > 0:
                rem = deadline - time.monotonic()
                if rem <= 0:
                    break
                self._pool_cond.wait(timeout=min(0.1, rem))

            if self._active_pool_consumers.get(failed_gen, 0) <= 0:
                pool_to_close = self._retiring_pools.pop(failed_gen, None)

        # Terminate & join the retired pool outside _pool_lock so concurrent callers
        # never deadlock waiting on pool teardown locks.
        if pool_to_close is not None:
            self._terminate_and_join_pool(pool_to_close)

        with self._pool_cond:
            if self._pool is not None and self._pool_gen != failed_gen:
                return self._pool, self._pool_gen
            pool = self._ensure_pool()
            return pool, self._pool_gen

    def evaluate_batch(
        self,
        batch_id: str,
        policy_code: str,
        macros_code: str = "",
        target_episodes: int = 30,
        target_functions: list[str] | None = None,
        priority_seeds: list[int] | None = None,
        unconditional_seeds: list[int] | set[int] | None = None,
        seed_start: int = 10000,
        max_raw_multiplier: int = 8,
        param_overrides: dict[str, float] | None = None,
        record_ticks: bool = True,
        show_progress: bool = True,
        early_stop_fn: Callable[[list[dict[str, Any]]], bool] | None = None,
        unreachable_abort_after: int = 500,
        shards: list[Any] | None = None,
        skills: dict[str, str] | None = None,
        benchmark: str | None = None,
        max_steps: int | None = None,
    ) -> dict[str, Any]:
        """
        Thread-safe batch entrypoint:
        - Fixed-seed batches (`not target_functions` and `early_stop_fn is None`, e.g., peer
          `micro_pilot` & `incubate`) run concurrently across worker processes without blocking on `_pool_lock`.
        - Triggered / early-stop batches serialize under `_pool_lock` to isolate `_cancel_epoch`.
        """
        uses_cancel = bool(target_functions) or early_stop_fn is not None
        if uses_cancel:
            with self._pool_lock:
                return self._evaluate_batch_unlocked(
                    batch_id=batch_id,
                    policy_code=policy_code,
                    macros_code=macros_code,
                    target_episodes=target_episodes,
                    target_functions=target_functions,
                    priority_seeds=priority_seeds,
                    unconditional_seeds=unconditional_seeds,
                    seed_start=seed_start,
                    max_raw_multiplier=max_raw_multiplier,
                    param_overrides=param_overrides,
                    record_ticks=record_ticks,
                    show_progress=show_progress,
                    early_stop_fn=early_stop_fn,
                    unreachable_abort_after=unreachable_abort_after,
                    shards=shards,
                    skills=skills,
                    benchmark=benchmark,
                    max_steps=max_steps,
                )
        return self._evaluate_batch_unlocked(
            batch_id=batch_id,
            policy_code=policy_code,
            macros_code=macros_code,
            target_episodes=target_episodes,
            target_functions=target_functions,
            priority_seeds=priority_seeds,
            unconditional_seeds=unconditional_seeds,
            seed_start=seed_start,
            max_raw_multiplier=max_raw_multiplier,
            param_overrides=param_overrides,
            record_ticks=record_ticks,
            show_progress=show_progress,
            early_stop_fn=early_stop_fn,
            unreachable_abort_after=unreachable_abort_after,
            shards=shards,
            skills=skills,
            benchmark=benchmark,
            max_steps=max_steps,
        )

    def _evaluate_batch_unlocked(
        self,
        batch_id: str,
        policy_code: str,
        macros_code: str = "",
        target_episodes: int = 30,
        target_functions: list[str] | None = None,
        priority_seeds: list[int] | None = None,
        unconditional_seeds: list[int] | set[int] | None = None,
        seed_start: int = 10000,
        max_raw_multiplier: int = 8,
        param_overrides: dict[str, float] | None = None,
        record_ticks: bool = True,
        show_progress: bool = True,
        early_stop_fn: Callable[[list[dict[str, Any]]], bool] | None = None,
        unreachable_abort_after: int = 500,
        shards: list[Any] | None = None,
        skills: dict[str, str] | None = None,
        benchmark: str | None = None,
        max_steps: int | None = None,
    ) -> dict[str, Any]:
        """
        Runs episodes until collecting `target_episodes` episodes that trigger `target_functions`
        (or until `max_raw_episodes` is reached or `early_stop_fn` returns True).
        Non-triggering episodes are discarded immediately and never added to `runs`.
        """
        if target_episodes <= 0:
            return {
                "batch_id": batch_id,
                "runs": [],
                "episodes_recorded": 0,
                "episodes_discarded": 0,
                "avg_depth": 0.0,
                "p90_depth": 0.0,
                "max_depth": 0,
                "avg_score": 0.0,
                "max_score": 0,
                "avg_turns": 0.0,
                "steps_per_sec": 0.0,
                "wall_sec": 0.0,
                "early_stopped": False,
                "unreachable_abort": False,
                "registered_params": {},
            }

        effective_max_steps = int(
            max_steps if max_steps is not None else self.max_steps
        )
        target_fns = [f for f in (target_functions or []) if f and f != "__init__"]
        bench = benchmark or self.benchmark
        max_raw_episodes = (
            max(target_episodes * max_raw_multiplier, target_episodes)
            if target_fns
            else target_episodes
        )

        priority_seeds_set = {int(s) for s in (priority_seeds or [])}
        unconditional_seeds_set = (
            {int(s) for s in unconditional_seeds}
            if unconditional_seeds is not None
            else priority_seeds_set
        )
        shard_queue = list(shards) if shards else []

        def _shard_val(sh: Any, attr: str, default: Any) -> Any:
            if hasattr(sh, attr):
                return getattr(sh, attr)
            if isinstance(sh, dict):
                return sh.get(attr, default)
            return default

        # Track full-episode seeds independently of shard seeds so paired full seeds
        # are never dropped merely because a mid-game shard originated from the same seed.
        used_full_seeds: set[int] = set()
        seed_queue: list[int] = []
        if priority_seeds:
            for s in priority_seeds:
                si = int(s)
                if si not in used_full_seeds:
                    used_full_seeds.add(si)
                    seed_queue.append(si)

        next_seed_cursor = int(seed_start)
        triggered_runs: list[dict[str, Any]] = []
        discarded_count = 0
        raw_done = 0
        fresh_raw_done = 0
        total_steps = 0
        target_fns_called_count = 0
        registered_params: dict[str, Any] = {}
        early_stopped = False
        unreachable_abort = False

        t0 = time.perf_counter()
        uses_cancel = bool(target_fns) or early_stop_fn is not None
        pool, pool_gen = self._acquire_pool()

        for attempt in range(2):
            try:
                while (
                    len(triggered_runs) < target_episodes
                    and raw_done < max_raw_episodes
                ):
                    needed = target_episodes - len(triggered_runs)
                    guaranteed_ready = len(shard_queue) + len(seed_queue)
                    if not target_fns:
                        batch_capacity = min(
                            needed,
                            max_raw_episodes - raw_done,
                        )
                    elif guaranteed_ready > 0:
                        # Fill at least `workers` (up to `needed`) so small priority/shard queues never starve the pool.
                        batch_capacity = min(
                            max(guaranteed_ready, min(needed, self.workers)),
                            needed,
                            max_raw_episodes - raw_done,
                        )
                    else:
                        batch_capacity = min(
                            max(needed * 2, self.workers * 2),
                            max_raw_episodes - raw_done,
                        )
                    if batch_capacity <= 0:
                        break

                    epoch_token = int(self._cancel_epoch.value) if uses_cancel else None
                    tasks: list[dict[str, Any]] = []
                    for _ in range(batch_capacity):
                        raw_idx = raw_done + len(tasks) + 1
                        if shard_queue:
                            sh = shard_queue.pop(0)
                            s = int(_shard_val(sh, "seed", 0))
                            sh_id = str(_shard_val(sh, "shard_id", ""))
                            sh_bytes = bytes(_shard_val(sh, "action_bytes", b""))
                            post_steps = int(
                                _shard_val(sh, "post_replay_max_steps", 200)
                            )
                            tasks.append(
                                {
                                    "seed": s,
                                    "run_id": f"{batch_id}_s{raw_idx:05d}",
                                    "shard_id": sh_id,
                                    "role": self.role,
                                    "max_steps": post_steps,
                                    "policy_code": policy_code,
                                    "macros_code": macros_code,
                                    "target_functions": target_fns,
                                    "param_overrides": param_overrides,
                                    "record_ticks": record_ticks,
                                    "replay_bytes": sh_bytes,
                                    "post_replay_max_steps": post_steps,
                                    "is_priority_seed": True,
                                    "enforce_trigger": False,
                                    "skills": skills,
                                    "benchmark": bench,
                                    "_cancel_epoch": epoch_token,
                                }
                            )
                        else:
                            if seed_queue:
                                s = seed_queue.pop(0)
                            else:
                                while next_seed_cursor in used_full_seeds:
                                    next_seed_cursor += 1
                                s = next_seed_cursor
                                used_full_seeds.add(s)
                                next_seed_cursor += 1

                            is_pri = s in unconditional_seeds_set
                            tasks.append(
                                {
                                    "seed": s,
                                    "run_id": f"{batch_id}_r{raw_idx:05d}",
                                    "role": self.role,
                                    "max_steps": effective_max_steps,
                                    "policy_code": policy_code,
                                    "macros_code": macros_code,
                                    "target_functions": target_fns,
                                    "param_overrides": param_overrides,
                                    "record_ticks": record_ticks,
                                    "is_priority_seed": is_pri,
                                    "enforce_trigger": not is_pri and bool(target_fns),
                                    "skills": skills,
                                    "benchmark": bench,
                                    "_cancel_epoch": epoch_token,
                                }
                            )

                    # Use chunksize=1 so each episode is an independent work-stealing unit,
                    # eliminating tail-chunk serialization where 15 workers sit idle.
                    chunksize = 1
                    if pool is not None:
                        results_iter = self._iter_pool_results(
                            pool.imap_unordered(
                                run_single_episode, tasks, chunksize=chunksize
                            ),
                            pool_gen,
                        )
                    else:
                        results_iter = (run_single_episode(tk) for tk in tasks)

                    last_prog_time = t0
                    iter_consumed = 0
                    for res in results_iter:
                        iter_consumed += 1
                        if res.get("cancelled"):
                            continue
                        raw_done += 1
                        res_seed = int(res.get("seed", -1))
                        is_fresh_trigger_ep = (
                            not bool(res.get("is_shard", False))
                            and res_seed not in unconditional_seeds_set
                        )
                        if is_fresh_trigger_ep:
                            fresh_raw_done += 1
                        total_steps += int(res.get("steps", 0))
                        if res.get("registered_params"):
                            registered_params.update(res["registered_params"])

                        if target_fns:
                            fn_trig = (
                                res.get("triggered_functions")
                                or res.get("functions_triggered")
                                or {}
                            )
                            if isinstance(fn_trig, str):
                                try:
                                    fn_trig = json.loads(fn_trig)
                                except Exception:
                                    fn_trig = {}
                            if any(int(fn_trig.get(fn, 0)) > 0 for fn in target_fns):
                                target_fns_called_count += 1

                        if res.get("triggered", False):
                            if len(triggered_runs) < target_episodes:
                                triggered_runs.append(res)
                        else:
                            discarded_count += 1

                        now = time.perf_counter()
                        is_tail = (
                            target_episodes - len(triggered_runs)
                        ) <= self.workers
                        if show_progress and (
                            is_tail
                            or raw_done % max(1, min(self.workers, 4)) == 0
                            or len(triggered_runs) >= target_episodes
                            or (now - last_prog_time) >= 0.5
                        ):
                            last_prog_time = now
                            elapsed = max(1e-6, now - t0)
                            sps = total_steps / elapsed
                            curr_avg_d = (
                                float(np.mean([r["max_depth"] for r in triggered_runs]))
                                if triggered_runs
                                else 0.0
                            )
                            curr_max_d = (
                                int(max(r["max_depth"] for r in triggered_runs))
                                if triggered_runs
                                else 0
                            )
                            ui.progress(
                                triggered_done=len(triggered_runs),
                                triggered_target=target_episodes,
                                raw_done=raw_done,
                                steps_per_sec=sps,
                                avg_depth=curr_avg_d,
                                max_depth=curr_max_d,
                                outliers=0,
                            )

                        # Check termination conditions immediately as episodes finish
                        if len(triggered_runs) >= target_episodes:
                            break

                        # Unreachable function circuit breaker: count only fresh trigger-enforced seeds
                        if (
                            target_fns
                            and fresh_raw_done
                            >= min(unreachable_abort_after, max_raw_episodes)
                            and target_fns_called_count == 0
                        ):
                            unreachable_abort = True
                            break

                        if early_stop_fn is not None and len(triggered_runs) >= 50:
                            if early_stop_fn(triggered_runs):
                                early_stopped = True
                                break

                    if (
                        len(triggered_runs) >= target_episodes
                        or unreachable_abort
                        or early_stopped
                    ):
                        if (
                            uses_cancel
                            and iter_consumed < len(tasks)
                            and pool is not None
                        ):
                            self._cancel_epoch.value = (
                                int(epoch_token or self._cancel_epoch.value) + 1
                            )
                            for _ in results_iter:
                                pass
                        break
                break
            except (PolicyValidationError, SyntaxError):
                # Deterministic policy compilation/validation failures will not heal by respawning workers
                raise
            except Exception as pool_exc:
                if attempt == 0 and self.workers > 1:
                    ui.warn(
                        f"Worker pool encountered transient error ({pool_exc}); "
                        "re-initializing pool and retrying batch..."
                    )
                    pool, pool_gen = self._recover_pool(pool_gen)
                    triggered_runs.clear()
                    discarded_count = 0
                    raw_done = 0
                    fresh_raw_done = 0
                    total_steps = 0
                    target_fns_called_count = 0
                    shard_queue = list(shards) if shards else []
                    seed_queue = []
                    used_full_seeds = set()
                    if priority_seeds:
                        for s in priority_seeds:
                            si = int(s)
                            if si not in used_full_seeds:
                                used_full_seeds.add(si)
                                seed_queue.append(si)
                    next_seed_cursor = int(seed_start)
                    continue
                raise

        wall_sec = time.perf_counter() - t0
        sps = total_steps / max(1e-6, wall_sec)
        full_runs, shard_runs = split_full_and_shard_runs(triggered_runs)
        stat_runs = full_runs if full_runs else triggered_runs
        depths = [r["max_depth"] for r in stat_runs]
        scores = [r["score"] for r in stat_runs]
        turns = [r["turns"] for r in stat_runs]

        return BatchEvaluation(
            {
                "batch_id": batch_id,
                "runs": triggered_runs,
                "full_runs": full_runs,
                "shard_runs": shard_runs,
                "episodes_recorded": len(triggered_runs),
                "episodes_discarded": discarded_count,
                "raw_episodes_run": raw_done,
                "avg_depth": float(np.mean(depths)) if depths else 0.0,
                "p90_depth": float(np.percentile(depths, 90)) if depths else 0.0,
                "max_depth": int(np.max(depths)) if depths else 0,
                "avg_score": float(np.mean(scores)) if scores else 0.0,
                "max_score": int(np.max(scores)) if scores else 0,
                "avg_turns": float(np.mean(turns)) if turns else 0.0,
                "steps_per_sec": round(sps, 1),
                "wall_sec": round(wall_sec, 2),
                "early_stopped": early_stopped,
                "unreachable_abort": unreachable_abort,
                "registered_params": registered_params,
            }
        )

    def evaluate_tasks(
        self,
        tasks: list[dict[str, Any]],
        show_progress: bool = False,
    ) -> list[dict[str, Any]]:
        """
        Executes an explicit list of tasks concurrently across persistent workers.
        Useful for multi-candidate tournaments and targeted seed replays.
        """
        if not tasks:
            return []
        for attempt in range(2):
            pool, pool_gen = self._acquire_pool()
            try:
                if pool is not None:
                    return list(
                        self._iter_pool_results(
                            pool.imap_unordered(run_single_episode, tasks, chunksize=1),
                            pool_gen,
                        )
                    )
                return [run_single_episode(tk) for tk in tasks]
            except (PolicyValidationError, SyntaxError):
                raise
            except Exception as pool_exc:
                if attempt == 0 and self.workers > 1:
                    ui.warn(
                        f"Worker pool encountered transient error in evaluate_tasks ({pool_exc}); "
                        "re-initializing pool and retrying..."
                    )
                    self._recover_pool(pool_gen)
                    continue
                raise
        return []

    def evaluate_v2(
        self,
        policy_code: str,
        seeds: list[int],
        skills: dict[str, str] | None = None,
        max_steps: int | None = None,
        cohort_id: str = "cohort",
        store_replay_bytes: bool = True,
        allow_menu_linger: bool | None = None,
    ) -> list[RunRecord]:
        """
        Lean v2 cohort evaluator returning `list[RunRecord]` with zero per-tick dict
        allocation and deterministic ordering by `seeds`.
        """
        if not seeds:
            return []
        eff_max_steps = int(max_steps) if max_steps is not None else int(self.max_steps)
        p_hash = compute_policy_hash(policy_code, skills)
        tasks = [
            {
                "run_id": f"{cohort_id}_{p_hash[:8]}_s{int(s)}",
                "seed": int(s),
                "role": self.role,
                "max_steps": eff_max_steps,
                "policy_code": policy_code,
                "skills": skills,
                "policy_hash": p_hash,
                "benchmark": self.benchmark,
                "store_replay_bytes": bool(store_replay_bytes),
                "allow_menu_linger": allow_menu_linger,
            }
            for s in seeds
        ]
        results: list[RunRecord] = []
        for attempt in range(2):
            pool, pool_gen = self._acquire_pool()
            try:
                if pool is not None:
                    results = list(
                        self._iter_pool_results(
                            pool.imap_unordered(
                                run_single_episode_v2, tasks, chunksize=1
                            ),
                            pool_gen,
                        )
                    )
                else:
                    results = [run_single_episode_v2(tk) for tk in tasks]
                break
            except (PolicyValidationError, SyntaxError):
                raise
            except Exception as pool_exc:
                if attempt == 0 and self.workers > 1:
                    ui.warn(
                        f"Worker pool encountered transient error in evaluate_v2 ({pool_exc}); "
                        "re-initializing pool and retrying..."
                    )
                    self._recover_pool(pool_gen)
                    continue
                raise
        seed_order = {int(s): idx for idx, s in enumerate(seeds)}
        results.sort(key=lambda r: seed_order.get(int(r.seed), len(seeds)))
        return results

    def close(self) -> None:
        global _WORKER_HARNESS
        with self._pool_lock:
            if self._pool is not None:
                try:
                    self._pool.terminate()
                    self._pool.join()
                except Exception:
                    pass
                self._pool = None
            elif self.workers <= 1 and _WORKER_HARNESS is not None:
                try:
                    _WORKER_HARNESS.close()
                except Exception:
                    pass
                _WORKER_HARNESS = None
