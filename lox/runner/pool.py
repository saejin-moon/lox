"""
Persistent Multi-Core NLE Evaluation Pool for LOX ("Hard Code Nothing").

Executes full-horizon `RunRecord` rollouts across isolated `spawn` worker processes
with NumPy sandbox pre-warming, zero per-tick dict allocation, zero `ticks` table writes,
standardized `allow_menu_linger=True`, and automatic worker-pool crash recovery.
"""

from __future__ import annotations

import multiprocessing as mp
import os
import threading
import time
from collections import Counter, deque
from collections.abc import Iterator
from typing import Any

from lox.core.records import (
    RunRecord,
    compute_policy_hash,
    detect_entropy_collapse,
    pack_step_offsets,
)
from lox.env import get_adapter
from lox.env.base import EnvHarness
from lox.lang.compiler import (
    CompiledPolicy,
    compile_policy_package,
    prewarm_numpy_internals,
    reseed_episode_rng,
)
from lox.lang.validator import PolicyValidationError
from lox.ui.console import ui

_WORKER_HARNESS: EnvHarness | None = None
_WORKER_ROLE: str = ""
_WORKER_MAX_STEPS: int = 10_000
_WORKER_BENCHMARK: str = "nethack"
_WORKER_LEAN_OBS: bool = True
_COMPILED_CACHE: dict[tuple[str, tuple[tuple[str, str], ...]], CompiledPolicy] = {}


def _get_worker_harness(
    role: str,
    max_steps: int,
    benchmark: str = "nethack",
    lean_obs: bool = True,
) -> EnvHarness:
    global \
        _WORKER_HARNESS, \
        _WORKER_ROLE, \
        _WORKER_MAX_STEPS, \
        _WORKER_BENCHMARK, \
        _WORKER_LEAN_OBS
    if (
        _WORKER_HARNESS is None
        or _WORKER_ROLE != role
        or _WORKER_BENCHMARK != benchmark
        or _WORKER_LEAN_OBS != lean_obs
    ):
        if _WORKER_HARNESS is not None:
            try:
                _WORKER_HARNESS.close()
            except Exception:
                pass
        adapter = get_adapter(benchmark)
        _WORKER_HARNESS = adapter.create_harness(
            role=role, max_steps=max_steps, lean_obs=lean_obs, allow_menu_linger=True
        )
        _WORKER_ROLE = role
        _WORKER_MAX_STEPS = max_steps
        _WORKER_BENCHMARK = benchmark
        _WORKER_LEAN_OBS = lean_obs
    else:
        _WORKER_HARNESS.max_steps = max_steps
        _WORKER_MAX_STEPS = max_steps
    return _WORKER_HARNESS


def _get_compiled_policy(
    policy_code: str, skills: dict[str, str] | None = None
) -> CompiledPolicy:
    skills_key = tuple(sorted((skills or {}).items()))
    cache_key = (policy_code, skills_key)
    compiled = _COMPILED_CACHE.get(cache_key)
    if compiled is None:
        if len(_COMPILED_CACHE) > 24:
            _COMPILED_CACHE.clear()
        compiled = compile_policy_package(policy_code, "", skills=skills)
        _COMPILED_CACHE[cache_key] = compiled
    return compiled


def _init_worker(
    role: str,
    max_steps: int,
    benchmark: str = "nethack",
    lean_obs: bool = True,
) -> None:
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    prewarm_numpy_internals()
    _get_worker_harness(role, max_steps, benchmark=benchmark, lean_obs=lean_obs)


def compute_adaptive_step_budget(
    base_max_steps: int,
    *,
    max_depth: int,
    dungeons_visited: int = 1,
    steps_per_dlvl: int = 0,
    hard_max_steps: int | None = None,
) -> int:
    """
    Computes an episode's step budget scaled dynamically by dungeon progress.
    Shallow stalls stay strictly bounded by `base_max_steps`, while reaching
    deeper levels or new dungeon branches unlocks `steps_per_dlvl` extra steps
    per milestone up to `hard_max_steps`.
    """
    base = max(1, int(base_max_steps))
    bonus_rate = max(0, int(steps_per_dlvl))
    if bonus_rate <= 0:
        return base
    progress = max(0, int(max_depth) - 1) + max(0, int(dungeons_visited) - 1)
    budget = base + progress * bonus_rate
    if hard_max_steps is not None:
        budget = min(max(base, int(hard_max_steps)), budget)
    return budget


def run_single_episode(task: dict[str, Any]) -> RunRecord:
    """
    Lean episode runner: zero per-tick dict allocation and zero `ticks` table writes.
    Captures O(1) summary observables, `step - 2` penultimate state snapshot, exact
    policy `action_hist`, `fn_call_counts`, `entropy_collapse_step`, `action_bytes`,
    and packed uint32 `step_byte_offsets`.
    """
    seed = int(task["seed"])
    run_id = str(task["run_id"])
    role = str(task.get("role", "val-hum-law-fem"))
    base_max_steps = int(task.get("max_steps", 10_000))
    steps_per_dlvl = int(task.get("steps_per_dlvl", 0))
    raw_hard = task.get("hard_max_steps")
    hard_max_steps = int(raw_hard) if raw_hard is not None else None
    eff_max_steps = compute_adaptive_step_budget(
        base_max_steps,
        max_depth=1,
        dungeons_visited=1,
        steps_per_dlvl=steps_per_dlvl,
        hard_max_steps=hard_max_steps,
    )
    policy_code = str(task["policy_code"])
    skills: dict[str, str] | None = task.get("skills")
    policy_hash = str(
        task.get("policy_hash") or compute_policy_hash(policy_code, skills)
    )
    benchmark = str(task.get("benchmark", "nethack"))
    store_replay_bytes = bool(task.get("store_replay_bytes", True))
    lean_obs = bool(task.get("lean_obs", True))
    raw_timeout = task.get("episode_timeout_secs")
    episode_timeout_secs: float | None = (
        float(raw_timeout) if raw_timeout is not None else 180.0
    )

    adapter = get_adapter(benchmark)
    harness = (
        _get_worker_harness(role, eff_max_steps, benchmark=benchmark)
        if lean_obs
        else _get_worker_harness(
            role, eff_max_steps, benchmark=benchmark, lean_obs=False
        )
    )
    if hasattr(harness, "allow_menu_linger"):
        override_ml = task.get("allow_menu_linger")
        # Standardized to True so checkpoints and reference replays share identical menu handling
        # an identical `options_fingerprint` with zero menu-linger drift.
        harness.allow_menu_linger = True if override_ml is None else bool(override_ml)
    compiled = _get_compiled_policy(policy_code, skills=skills)
    reseed_episode_rng(seed)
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
    dnum0 = int(getattr(state, "dungeon_num", 0) or 0)
    max_depth = max(1, cur_d)
    last_live = recent_snaps[-1]
    last_live_state: Any = state
    if cur_d > 0 or dnum0 > 0:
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
    wall_timed_out = False
    how_done_name = ""
    death_cause = ""
    t_episode_start = time.monotonic()

    while not harness.done:
        if (
            episode_timeout_secs is not None
            and (int(harness.step_count) & 63) == 63
            and (time.monotonic() - t_episode_start) > episode_timeout_secs
        ):
            wall_timed_out = True
            terminal_reason = "wall_timeout"
            break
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
        if snap["depth"] > 0 or snap["dungeon_num"] > 0:
            if snap["depth"] > 0:
                max_depth = max(max_depth, snap["depth"])
            visited_dungeons.add(snap["dungeon_num"])
            visited_tiles.add(
                (snap["dungeon_num"], snap["depth"], snap["y"], snap["x"])
            )
            last_live = snap
            last_live_state = next_state
            if steps_per_dlvl > 0:
                next_budget = compute_adaptive_step_budget(
                    base_max_steps,
                    max_depth=max_depth,
                    dungeons_visited=len(visited_dungeons),
                    steps_per_dlvl=steps_per_dlvl,
                    hard_max_steps=hard_max_steps,
                )
                if next_budget > eff_max_steps:
                    eff_max_steps = next_budget
                    if hasattr(harness, "max_steps"):
                        harness.max_steps = eff_max_steps
        recent_snaps.append(snap)

        state = next_state
        if done:
            is_win = bool(info.get("is_ascended") or info.get("is_solved"))
            stalled_zero_turn = bool(info.get("stalled_zero_turn"))
            truncated = bool(info.get("truncated"))
            how_done_name = str(info.get("how_done") or "")
            death_cause = str(info.get("death_cause") or "")
            break

    if is_win:
        terminal_reason = "win"
    elif wall_timed_out:
        terminal_reason = "wall_timeout"
    elif runner.policy_exceptions > 0:
        terminal_reason = "exception"
    elif stalled_zero_turn:
        terminal_reason = "zero_turn_stall"
    elif truncated or int(harness.step_count) >= eff_max_steps:
        terminal_reason = "horizon"
    else:
        terminal_reason = "death"

    if len(recent_snaps) >= 3:
        cand_pen = recent_snaps[0]
        is_cand_live = (
            cand_pen.get("depth", 0) > 0 or cand_pen.get("dungeon_num", 0) > 0
        )
        penultimate = dict(cand_pen if is_cand_live else last_live)
    else:
        penultimate = dict(last_live)

    # O(1) end-of-episode enrichment: inventory, encumbrance, conditions, and real death/terminal messages
    inv_summary: list[str] = []
    try:
        for it in getattr(last_live_state, "inventory", ())[:16]:
            inv_summary.append(f"{it.letter}:{it.name}")
    except Exception:
        inv_summary = []
    penultimate["inventory"] = inv_summary
    penultimate["gold"] = int(
        getattr(last_live_state, "gold", 0)
        if getattr(last_live_state, "gold", None) is not None
        else 0
    )
    penultimate["encumbrance"] = int(
        getattr(last_live_state, "carrying_capacity", 0)
        if getattr(last_live_state, "carrying_capacity", None) is not None
        else 0
    )
    penultimate["condition_mask"] = int(
        getattr(last_live_state, "condition_mask", 0)
        if getattr(last_live_state, "condition_mask", None) is not None
        else 0
    )
    recent_msgs: list[str] = []
    mem_obj: Any = getattr(harness, "mem", None)
    if mem_obj is not None:
        raw_recent: Any = getattr(mem_obj, "recent_messages", ())
        for _t, _d, m_txt in list(raw_recent)[-5:]:
            s_m = str(m_txt or "").strip()
            if s_m:
                recent_msgs.append(s_m[:180])
    term_msg = str(getattr(state, "message", "") or "").strip()[:240]
    if not term_msg:
        try:
            t_lines = getattr(state, "tty_lines", ())
            if t_lines and str(t_lines[0]).strip():
                term_msg = str(t_lines[0]).strip()[:240]
        except Exception:
            term_msg = ""
    if not term_msg and recent_msgs:
        term_msg = recent_msgs[-1]
    penultimate["last_messages"] = recent_msgs
    penultimate["terminal_message"] = term_msg
    if how_done_name:
        penultimate["how_done"] = how_done_name
    if death_cause:
        penultimate["death_cause"] = death_cause
    elif terminal_reason == "death":
        penultimate["death_cause"] = term_msg or (
            recent_msgs[-1] if recent_msgs else "death"
        )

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
    """Thread-safe persistent worker pool for high-throughput LOX rollouts."""

    def __init__(
        self,
        workers: int | None = None,
        role: str = "val-hum-law-fem",
        max_steps: int = 10_000,
        benchmark: str = "nethack",
        steps_per_dlvl: int = 0,
        hard_max_steps: int | None = None,
        lean_obs: bool = True,
        episode_timeout_secs: float | None = 180.0,
    ) -> None:
        self.workers = (
            max(1, int(workers))
            if workers is not None
            else max(1, (os.cpu_count() or 4) // 2)
        )
        self.role = str(role)
        self.max_steps = int(max_steps)
        self.benchmark = str(benchmark)
        self.steps_per_dlvl = max(0, int(steps_per_dlvl))
        self.hard_max_steps = (
            max(self.max_steps, int(hard_max_steps))
            if hard_max_steps is not None
            else None
        )
        self.lean_obs = bool(lean_obs)
        self.episode_timeout_secs = (
            float(episode_timeout_secs) if episode_timeout_secs is not None else None
        )
        self._pool: Any = None
        self._pool_lock = threading.RLock()
        self._pool_cond = threading.Condition(self._pool_lock)
        self._pool_gen = 0
        self._active_pool_consumers: dict[int, int] = {}

    def _ensure_pool(self) -> Any:
        if self.workers <= 1:
            return None
        with self._pool_lock:
            if self._pool is None:
                ctx = mp.get_context("spawn")
                self._pool = ctx.Pool(
                    processes=self.workers,
                    initializer=_init_worker,
                    initargs=(self.role, self.max_steps, self.benchmark, self.lean_obs),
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

    def _recover_pool(self, failed_gen: int) -> None:
        old_pool = None
        with self._pool_cond:
            if self._pool_gen != failed_gen or self._pool is None:
                return
            old_pool = self._pool
            self._pool = None
            self._pool_gen += 1
            self._pool_cond.notify_all()
            deadline = time.monotonic() + 3.0
            while self._active_pool_consumers.get(failed_gen, 0) > 0:
                rem = deadline - time.monotonic()
                if rem <= 0:
                    break
                self._pool_cond.wait(timeout=min(0.2, rem))
        self._terminate_and_join_pool(old_pool)

    def _iter_pool_results(self, it: Any, pool_gen: int | None) -> Iterator[Any]:
        if not hasattr(it, "next"):
            yield from it
            return
        tracked_gen: int | None = None
        if pool_gen is not None:
            with self._pool_cond:
                if self._pool_gen != pool_gen:
                    raise RuntimeError(
                        "Worker pool recovered concurrently before iteration; retrying"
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
                    if tracked_gen is not None:
                        with self._pool_cond:
                            if self._pool_gen != tracked_gen:
                                raise RuntimeError(
                                    "Worker pool recovered concurrently during iteration; retrying"
                                )
                    continue
                except StopIteration:
                    break
        finally:
            if tracked_gen is not None:
                with self._pool_cond:
                    rem = self._active_pool_consumers.get(tracked_gen, 1) - 1
                    if rem <= 0:
                        self._active_pool_consumers.pop(tracked_gen, None)
                    else:
                        self._active_pool_consumers[tracked_gen] = rem
                    self._pool_cond.notify_all()

    def evaluate(
        self,
        policy_code: str,
        seeds: list[int],
        skills: dict[str, str] | None = None,
        max_steps: int | None = None,
        cohort_id: str = "cohort",
        store_replay_bytes: bool = True,
        allow_menu_linger: bool | None = None,
        steps_per_dlvl: int | None = None,
        hard_max_steps: int | None = None,
    ) -> list[RunRecord]:
        """
        Lean cohort evaluator returning `list[RunRecord]` with zero per-tick dict
        allocation and deterministic ordering by `seeds`.
        """
        if not seeds:
            return []
        eff_max_steps = int(max_steps) if max_steps is not None else int(self.max_steps)
        eff_per_dlvl = (
            max(0, int(steps_per_dlvl))
            if steps_per_dlvl is not None
            else int(self.steps_per_dlvl)
        )
        eff_hard_max = (
            int(hard_max_steps) if hard_max_steps is not None else self.hard_max_steps
        )
        p_hash = compute_policy_hash(policy_code, skills)
        tasks = [
            {
                "run_id": f"{cohort_id}_{p_hash[:8]}_s{int(s)}",
                "seed": int(s),
                "role": self.role,
                "max_steps": eff_max_steps,
                "steps_per_dlvl": eff_per_dlvl,
                "hard_max_steps": eff_hard_max,
                "policy_code": policy_code,
                "skills": skills,
                "policy_hash": p_hash,
                "benchmark": self.benchmark,
                "store_replay_bytes": bool(store_replay_bytes),
                "allow_menu_linger": allow_menu_linger,
                "lean_obs": self.lean_obs,
                "episode_timeout_secs": self.episode_timeout_secs,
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
                            pool.imap_unordered(run_single_episode, tasks, chunksize=1),
                            pool_gen,
                        )
                    )
                else:
                    results = [run_single_episode(tk) for tk in tasks]
                break
            except (PolicyValidationError, SyntaxError):
                raise
            except Exception as pool_exc:
                if attempt == 0 and self.workers > 1:
                    ui.warn(
                        f"Worker pool encountered transient error in evaluate ({pool_exc}); "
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
                self._terminate_and_join_pool(self._pool)
                self._pool = None
            elif self.workers <= 1 and _WORKER_HARNESS is not None:
                try:
                    _WORKER_HARNESS.close()
                except Exception:
                    pass
                _WORKER_HARNESS = None


__all__ = [
    "PersistentEvalPool",
    "run_single_episode",
]
