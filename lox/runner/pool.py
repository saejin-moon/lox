"""
Persistent Multi-Core Evaluation Pool (`lox/runner/pool.py`).
Executes single-policy and mixed-policy batches (`evaluate` / `evaluate_batch`)
with worker-side replay compression over IPC, adaptive depth step budgets,
and `trace_calls` toggle for fast uninstrumented verification runs.
"""

from __future__ import annotations

import logging
import multiprocessing as mp
import os
import threading
from collections import Counter
from collections.abc import Sequence
from typing import Any

from lox.core.records import (
    _REPLAY_ZLIB_MAGIC,
    RunRecord,
    compress_replay_blob,
    compute_policy_hash,
    decompress_replay_blob,
    detect_entropy_collapse,
    pack_step_offsets,
)
from lox.engine.phase2_contracts import EvalTaskSpec
from lox.env.harness import NetHackHarness
from lox.lang.compiler import (
    compile_policy_package,
    prewarm_numpy_internals,
    reseed_episode_rng,
)
from lox.lang.instrument import PolicyLoopError

_LOG = logging.getLogger(__name__)

_WORKER_HARNESS: Any = None
_WORKER_HARNESS_KEY: tuple[str, str] | None = None


def _close_worker_harness() -> None:
    global _WORKER_HARNESS, _WORKER_HARNESS_KEY
    h = _WORKER_HARNESS
    _WORKER_HARNESS = None
    _WORKER_HARNESS_KEY = None
    if h is not None and hasattr(h, "close"):
        try:
            h.close()
        except Exception as exc:
            _LOG.warning("Failed closing worker harness: %s", exc)


def _get_worker_harness(
    role: str, max_steps: int, benchmark: str = "nethack"
) -> Any:
    """Returns a process-reusable harness instance (monkeypatchable in tests)."""
    global _WORKER_HARNESS, _WORKER_HARNESS_KEY
    key = (str(role), str(benchmark))
    if _WORKER_HARNESS is not None and _WORKER_HARNESS_KEY == key:
        if getattr(_WORKER_HARNESS, "nh", None) is not None or not isinstance(
            _WORKER_HARNESS, NetHackHarness
        ):
            _WORKER_HARNESS.max_steps = int(max_steps)
            return _WORKER_HARNESS
    _close_worker_harness()
    if str(benchmark) == "nethack":
        _WORKER_HARNESS = NetHackHarness(
            role=role,
            max_steps=int(max_steps),
            allow_menu_linger=True,
            lean_obs=True,
        )
    else:
        from lox.env.benchmarks.nethack_scenarios import NetHackScenariosAdapter

        adapter = NetHackScenariosAdapter()
        _WORKER_HARNESS = adapter.create_harness(
            role=role, max_steps=int(max_steps), allow_menu_linger=True
        )
    _WORKER_HARNESS_KEY = key
    return _WORKER_HARNESS


def compute_adaptive_step_budget(
    base_max_steps: int,
    *,
    max_depth: int,
    dungeons_visited: int = 1,
    steps_per_dlvl: int = 0,
    hard_max_steps: int | None = None,
) -> int:
    """Computes adaptive episode step budget scaling with depth and dungeon branches."""
    base = max(1, int(base_max_steps))
    per_dlvl = max(0, int(steps_per_dlvl))
    if per_dlvl <= 0:
        return base
    progress_units = max(0, int(max_depth) - 1) + max(0, int(dungeons_visited) - 1)
    budget = base + progress_units * per_dlvl
    if hard_max_steps is not None:
        budget = min(max(base, int(hard_max_steps)), budget)
    return max(base, budget)


def _snapshot_penultimate_state(
    state: Any,
    *,
    last_messages: list[str],
    terminal_message: str,
    how_done: str,
    death_cause: str,
) -> dict[str, Any]:
    def _int_attr(attr: str, default: int) -> int:
        val = getattr(state, attr, None)
        if val is None or isinstance(val, bool):
            return default
        try:
            return int(val)
        except (TypeError, ValueError):
            return default

    inv_list: list[str] = []
    raw_inv = getattr(state, "inventory", None)
    if raw_inv is not None:
        try:
            for item in raw_inv[:16]:
                inv_list.append(f"{item.letter}:{item.name}")
        except Exception as exc:
            _LOG.warning("Failed serializing inventory in penultimate_state: %s", exc)

    return {
        "step": _int_attr("step_count", 0),
        "turn": _int_attr("turn", 0),
        "depth": _int_attr("depth", 1),
        "dungeon_num": _int_attr("dungeon_num", 0),
        "y": _int_attr("y", 0),
        "x": _int_attr("x", 0),
        "hp": _int_attr("hp", 0),
        "max_hp": _int_attr("max_hp", 0),
        "ac": _int_attr("ac", 10),
        "xp_level": _int_attr("xp_level", 1),
        "score": _int_attr("score", 0),
        "hunger_state": _int_attr("hunger_state", 1),
        "gold": _int_attr("gold", 0),
        "encumbrance": _int_attr("encumbrance", 0),
        "condition_mask": _int_attr("condition_mask", 0),
        "inventory": inv_list,
        "last_messages": list(last_messages),
        "terminal_message": terminal_message,
        "how_done": how_done,
        "death_cause": death_cause,
    }


def _primary_from_state(state: Any) -> float:
    raw_dnum = getattr(state, "dungeon_num", None)
    dnum = (
        int(raw_dnum)
        if raw_dnum is not None and not isinstance(raw_dnum, bool)
        else 0
    )
    raw_d = getattr(state, "depth", None)
    if raw_d is None or isinstance(raw_d, bool):
        return 1.0
    d = int(raw_d)
    if dnum == 7 and d <= 0:
        return 56.0 if d == 0 else 50.0 + float(abs(d))
    return float(max(1, d))


def run_single_episode(task: EvalTaskSpec | dict[str, Any]) -> RunRecord:
    """Executes one deterministic episode in the current process/worker."""
    prewarm_numpy_internals()
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")

    raw_seed = task.get("seed")
    if raw_seed is None:
        raise KeyError("EvalTaskSpec missing required 'seed'")
    seed = int(raw_seed)
    run_id = str(task.get("run_id") or f"run_{seed}")
    role = str(task.get("role") or "val-hum-law-fem")
    raw_ms = task.get("max_steps")
    max_steps = 10_000 if raw_ms is None else int(raw_ms)
    raw_spd = task.get("steps_per_dlvl")
    steps_per_dlvl = 0 if raw_spd is None else int(raw_spd)
    raw_hms = task.get("hard_max_steps")
    hard_max_steps = None if raw_hms is None else int(raw_hms)
    policy_code = str(task.get("policy_code") or "")
    skills = task.get("skills")
    policy_hash = str(
        task.get("policy_hash") or compute_policy_hash(policy_code, skills)
    )
    benchmark = str(task.get("benchmark") or "nethack")
    raw_store = task.get("store_replay_bytes")
    store_replay_bytes = True if raw_store is None else bool(raw_store)
    raw_tc = task.get("trace_calls")
    trace_calls = True if raw_tc is None else bool(raw_tc)
    raw_ipc = task.get("compress_replay_ipc")
    compress_replay_ipc = False if raw_ipc is None else bool(raw_ipc)

    reseed_episode_rng(seed)
    compiled = compile_policy_package(
        policy_code,
        "",
        skills=skills,
        trace_calls=trace_calls,
    )
    runner = compiled.create_runner()

    harness = _get_worker_harness(role, max_steps, benchmark)
    raw_aml = task.get("allow_menu_linger")
    if hasattr(harness, "allow_menu_linger"):
        if raw_aml is not None:
            harness.allow_menu_linger = bool(raw_aml)
        else:
            harness.allow_menu_linger = True
    harness.max_steps = max_steps

    st = harness.reset(seed=seed)
    max_primary = _primary_from_state(st)
    raw_d0 = getattr(st, "depth", None)
    max_depth = int(raw_d0) if raw_d0 is not None and not isinstance(raw_d0, bool) else 1
    raw_dn0 = getattr(st, "dungeon_num", None)
    visited_dnums: set[int] = {
        0 if raw_dn0 is None or isinstance(raw_dn0, bool) else int(raw_dn0)
    }

    action_hist: Counter[str] = Counter()
    act_seq: list[str] = []
    state_hashes: list[int] = []
    last_messages: list[str] = []
    terminal_reason = "horizon"
    how_done_str = ""
    death_cause = ""
    penult_state_obj = st

    while not bool(getattr(harness, "done", False)):
        penult_state_obj = st
        try:
            act, _active_fn = runner.next_action(st)
        except PolicyLoopError as lerr:
            runner.policy_exceptions += 1
            runner.last_exception_msg = f"PolicyLoopError: {lerr}"
            terminal_reason = "exception"
            break

        if runner.policy_exceptions > 0:
            terminal_reason = "exception"
            break

        st, done, info = harness.step(act)
        act_name = str(info.get("action_name", "WAIT"))
        action_hist[act_name] += 1
        act_seq.append(act_name)
        state_hashes.append(
            hash(
                (
                    getattr(st, "depth", 0),
                    getattr(st, "dungeon_num", 0),
                    getattr(st, "y", 0),
                    getattr(st, "x", 0),
                )
            )
        )

        msg = str(getattr(st, "message", "") or "").strip()
        if msg and (not last_messages or last_messages[-1] != msg):
            last_messages.append(msg[:200])
            if len(last_messages) > 6:
                last_messages.pop(0)

        pm_now = _primary_from_state(st)
        if pm_now > max_primary:
            max_primary = pm_now
        raw_d = getattr(st, "depth", None)
        if raw_d is not None and not isinstance(raw_d, bool):
            d_i = int(raw_d)
            if d_i > max_depth:
                max_depth = d_i
        raw_dn = getattr(st, "dungeon_num", None)
        if raw_dn is not None and not isinstance(raw_dn, bool):
            visited_dnums.add(int(raw_dn))

        if steps_per_dlvl > 0 and not done:
            harness.max_steps = compute_adaptive_step_budget(
                max_steps,
                max_depth=max_depth,
                dungeons_visited=len(visited_dnums),
                steps_per_dlvl=steps_per_dlvl,
                hard_max_steps=hard_max_steps,
            )

        if done:
            if bool(info.get("is_ascended") or info.get("is_solved")):
                terminal_reason = "win"
                penult_state_obj = st
            elif bool(info.get("stalled_zero_turn")):
                terminal_reason = "zero_turn_stall"
            elif bool(info.get("truncated")):
                terminal_reason = "horizon"
                penult_state_obj = st
            else:
                terminal_reason = "death"
            how_done_str = str(info.get("how_done") or "")
            death_cause = str(info.get("death_cause") or "")
            break

    exc_msg = ""
    if runner.policy_exceptions > 0:
        terminal_reason = "exception"
        exc_msg = str(getattr(runner, "last_exception_msg", "") or "").strip()[:500]

    steps_taken = int(getattr(harness, "step_count", len(act_seq)))
    term_msg = exc_msg[:240] if exc_msg else str(getattr(st, "message", "") or "")[:240]
    penult = _snapshot_penultimate_state(
        penult_state_obj,
        last_messages=last_messages,
        terminal_message=term_msg,
        how_done=how_done_str,
        death_cause=death_cause,
    )
    if exc_msg:
        penult["exception_msg"] = exc_msg

    def _safe_num(val: Any, default: float) -> float:
        if val is None or isinstance(val, bool):
            return default
        try:
            return float(val)
        except (TypeError, ValueError):
            return default

    aux_metrics: dict[str, float] = {
        "depth": _safe_num(getattr(st, "depth", None), float(max_depth)),
        "max_depth": float(max_depth),
        "turns": _safe_num(getattr(st, "turn", None), 0.0),
        "score": _safe_num(getattr(st, "score", None), 0.0),
        "xp_level": _safe_num(getattr(st, "xp_level", None), 1.0),
        "final_hp": _safe_num(getattr(penult_state_obj, "hp", None), 0.0),
        "max_hp": _safe_num(getattr(penult_state_obj, "max_hp", None), 0.0),
        "final_ac": _safe_num(getattr(penult_state_obj, "ac", None), 10.0),
        "gold": _safe_num(getattr(st, "gold", None), 0.0),
        "dungeons_visited": float(len(visited_dnums)),
        "auto_esc_count": float(runner.auto_esc_count),
        "policy_exceptions": float(runner.policy_exceptions),
        "steps": float(steps_taken),
    }

    ent_step = detect_entropy_collapse(act_seq, state_hashes)
    if store_replay_bytes:
        raw_bytes = bytes(getattr(harness, "action_bytes", b""))
        raw_offsets = pack_step_offsets(list(getattr(harness, "step_byte_offsets", ())))
        if compress_replay_ipc:
            act_blob = compress_replay_blob(raw_bytes)
            off_blob = compress_replay_blob(raw_offsets)
        else:
            act_blob = raw_bytes
            off_blob = raw_offsets
    else:
        act_blob = b""
        off_blob = b""

    fn_counts = dict(runner.tracer.fn_calls) if trace_calls else {}

    return RunRecord(
        run_id=run_id,
        policy_hash=policy_hash,
        seed=seed,
        primary_metric=float(max_primary),
        aux_metrics=aux_metrics,
        steps=steps_taken,
        terminal_reason=terminal_reason,
        penultimate_state=penult,
        action_hist=dict(action_hist),
        fn_call_counts=fn_counts,
        entropy_collapse_step=ent_step,
        action_bytes=act_blob,
        step_byte_offsets=off_blob,
    )


def _decompress_record_if_needed(rec: RunRecord) -> RunRecord:
    ab = rec.action_bytes
    so = rec.step_byte_offsets
    if ab.startswith(_REPLAY_ZLIB_MAGIC) or so.startswith(_REPLAY_ZLIB_MAGIC):
        return RunRecord(
            run_id=rec.run_id,
            policy_hash=rec.policy_hash,
            seed=rec.seed,
            primary_metric=rec.primary_metric,
            aux_metrics=rec.aux_metrics,
            steps=rec.steps,
            terminal_reason=rec.terminal_reason,
            penultimate_state=rec.penultimate_state,
            action_hist=rec.action_hist,
            fn_call_counts=rec.fn_call_counts,
            entropy_collapse_step=rec.entropy_collapse_step,
            action_bytes=decompress_replay_blob(ab),
            step_byte_offsets=decompress_replay_blob(so),
        )
    return rec


class PersistentEvalPool:
    """Thread-safe persistent multi-core NLE evaluation pool supporting mixed-policy batches."""

    workers: int
    role: str
    max_steps: int
    benchmark: str
    steps_per_dlvl: int
    hard_max_steps: int | None
    lean_obs: bool
    episode_timeout_secs: float | None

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
        default_w = max(1, (os.cpu_count() or 2) // 2)
        self.workers = max(1, default_w if workers is None else int(workers))
        self.role = str(role)
        self.max_steps = int(max_steps)
        self.benchmark = str(benchmark)
        self.steps_per_dlvl = max(0, int(steps_per_dlvl))
        self.hard_max_steps = None if hard_max_steps is None else int(hard_max_steps)
        self.lean_obs = bool(lean_obs)
        self.episode_timeout_secs = (
            None if episode_timeout_secs is None else float(episode_timeout_secs)
        )
        self._pool: Any = None
        self._lock = threading.Lock()
        self._closed = False

    def _ensure_pool(self) -> Any:
        if self._pool is None and self.workers > 1:
            ctx = mp.get_context("spawn")
            self._pool = ctx.Pool(processes=self.workers)
        return self._pool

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
        trace_calls: bool = True,
    ) -> list[RunRecord]:
        if not seeds:
            return []
        eff_max_steps = self.max_steps if max_steps is None else int(max_steps)
        eff_spd = self.steps_per_dlvl if steps_per_dlvl is None else int(steps_per_dlvl)
        eff_hms = self.hard_max_steps if hard_max_steps is None else int(hard_max_steps)
        p_hash = compute_policy_hash(policy_code, skills)
        skills_copy = dict(skills) if skills is not None else None
        tasks: list[EvalTaskSpec] = [
            EvalTaskSpec(
                run_id=f"{cohort_id}_{p_hash[:6]}_{int(s)}",
                seed=int(s),
                role=self.role,
                max_steps=eff_max_steps,
                steps_per_dlvl=eff_spd,
                hard_max_steps=eff_hms,
                policy_code=policy_code,
                skills=skills_copy,
                policy_hash=p_hash,
                benchmark=self.benchmark,
                store_replay_bytes=bool(store_replay_bytes),
                allow_menu_linger=allow_menu_linger,
                lean_obs=self.lean_obs,
                episode_timeout_secs=self.episode_timeout_secs,
                trace_calls=bool(trace_calls),
                compress_replay_ipc=self.workers > 1 and bool(store_replay_bytes),
            )
            for s in seeds
        ]
        return self.evaluate_batch(tasks)

    def evaluate_batch(
        self, tasks: Sequence[EvalTaskSpec | dict[str, Any]]
    ) -> list[RunRecord]:
        if not tasks:
            return []
        prepared: list[dict[str, Any]] = []
        for t in tasks:
            d = dict(t)
            if "role" not in d:
                d["role"] = self.role
            if "max_steps" not in d or d["max_steps"] is None:
                d["max_steps"] = self.max_steps
            if "steps_per_dlvl" not in d or d["steps_per_dlvl"] is None:
                d["steps_per_dlvl"] = self.steps_per_dlvl
            if "hard_max_steps" not in d:
                d["hard_max_steps"] = self.hard_max_steps
            if "benchmark" not in d:
                d["benchmark"] = self.benchmark
            if "lean_obs" not in d:
                d["lean_obs"] = self.lean_obs
            if self.workers > 1 and d.get("store_replay_bytes", True):
                d.setdefault("compress_replay_ipc", True)
            prepared.append(d)

        with self._lock:
            if self._closed:
                raise RuntimeError("PersistentEvalPool is already closed.")
            if self.workers <= 1 or len(prepared) == 1:
                results = [run_single_episode(t) for t in prepared]
            else:
                pool = self._ensure_pool()
                if self.episode_timeout_secs is not None:
                    per_task_to = max(30.0, float(self.episode_timeout_secs))
                    total_to = per_task_to * max(
                        1, (len(prepared) + self.workers - 1) // self.workers
                    )
                    async_res = pool.map_async(run_single_episode, prepared)
                    results = list(async_res.get(timeout=total_to))
                else:
                    results = list(pool.map(run_single_episode, prepared))

        return [_decompress_record_if_needed(r) for r in results]

    def close(self) -> None:
        with self._lock:
            self._closed = True
            pool = self._pool
            self._pool = None
        if pool is not None:
            try:
                pool.terminate()
                pool.join()
            except Exception as exc:
                _LOG.warning("Failed terminating/joining PersistentEvalPool: %s", exc)
        _close_worker_harness()


__all__ = [
    "PersistentEvalPool",
    "compute_adaptive_step_budget",
    "run_single_episode",
]
