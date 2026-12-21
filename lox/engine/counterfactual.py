"""
Policy State Warm-Up Sync & Paired Counterfactual Branching Engine (`lox/engine/counterfactual.py`).

Inner-loop diagnostic tool ONLY — NEVER consumed by the outer E-value promotion gate.
Restores both baseline and candidate policies to the exact same `FrontierCheckpoint`
payload, synchronizes internal policy caches via `runner.observe_only(state)` over the
trailing `warm_up_steps` prefix steps (never calling `step()` on reference prefixes),
executes paired rollouts for `horizon_steps`, and stores candidate continuations in
`RunStore`'s ephemeral ring buffer under collision-free `cf:{seq}:{ckpt_id}` handles
so `trace_window()` can inspect any winning or regressed counterfactual branch immediately.
"""

from __future__ import annotations

import itertools
import logging
import multiprocessing as mp
import os
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np

from lox.core.checkpoints import (
    CheckpointPayload,
    CheckpointSource,
    FrontierCheckpoint,
    decompress_blob,
)
from lox.core.records import RunRecord, compute_policy_hash, pack_step_offsets
from lox.db.run_store import RunStore
from lox.env.actions import ACTION_BY_CHAR
from lox.env.base import CheckpointAdapter, EnvHarness
from lox.env.state import GameState
from lox.lang.compiler import (
    CompiledPolicy,
    PolicyRunner,
    compile_policy_package,
    prewarm_numpy_internals,
    reseed_episode_rng,
)
from lox.lang.instrument import PolicyLoopError

_LOG = logging.getLogger(__name__)
_CF_SEQ = itertools.count(1)


@dataclass(frozen=True)
class CounterfactualPair:
    """Paired baseline vs candidate rollout outcome starting from the exact same checkpoint."""

    ckpt_id: str
    source: CheckpointSource
    branch_step: int
    start_primary: float
    base_delta_primary: float
    cand_delta_primary: float
    base_survived_steps: int
    cand_survived_steps: int
    base_terminal: str
    cand_terminal: str
    cf_run_id: str
    cand_exception: str | None = None


@dataclass(frozen=True)
class CounterfactualReport:
    """Aggregated paired counterfactual comparison across sampled frontier checkpoints."""

    pairs: list[CounterfactualPair]
    self_count: int
    reference_count: int
    wins: int
    losses: int
    ties: int
    mean_delta_gain: float
    cold_start_errors: int
    warm_up_steps: int

    def format_summary(self, max_rows: int = 16) -> str:
        lines = [
            f"Counterfactual Report: pairs={len(self.pairs)} "
            f"(self={self.self_count}, ref={self.reference_count}) | "
            f"W/L/T={self.wins}/{self.losses}/{self.ties} | "
            f"mean_delta_gain={self.mean_delta_gain:+.3f} | "
            f"cold_start_errors={self.cold_start_errors} (warm_up={self.warm_up_steps})",
            "cf_run_id|ckpt_id|src|branch_step|start_p|base_dp|cand_dp|base_term|cand_term|exc",
        ]
        for p in self.pairs[: max(1, int(max_rows))]:
            exc_s = p.cand_exception if p.cand_exception is not None else "-"
            lines.append(
                f"{p.cf_run_id}|{p.ckpt_id}|{p.source[0]}|{p.branch_step}|"
                f"{p.start_primary:.2f}|{p.base_delta_primary:+.2f}|{p.cand_delta_primary:+.2f}|"
                f"{p.base_terminal}|{p.cand_terminal}|{exc_s}"
            )
        return "\n".join(lines)


def _restore_and_sync_policy(
    runner: PolicyRunner,
    harness: EnvHarness,
    adapter: CheckpointAdapter,
    payload: CheckpointPayload,
    warm_up_steps: int = 32,
) -> tuple[Any, str | None]:
    """
    Restores `payload` into `harness` and warms up `runner` strictly via `observe_only(state)`
    over up to `warm_up_steps` trailing prefix steps (NEVER calling `step(state)` on prefix).
    Returns `(restored_state, cold_start_error_or_none)`.
    """
    wu = max(0, int(warm_up_steps))

    # Byte-prefix warm-up path when trailing step byte offsets are available
    if (
        payload.kind == "byte_prefix"
        and payload.seed is not None
        and wu > 0
        and len(payload.warmup_byte_offsets) >= 2
        and hasattr(harness, "nh")
    ):
        active_fp = adapter.options_fingerprint(harness)
        if payload.options_fingerprint != active_fp:
            raise ValueError(
                f"Checkpoint options_fingerprint mismatch: payload={payload.options_fingerprint} != active={active_fp}"
            )
        raw_bytes = decompress_blob(payload.blob)
        offsets = payload.warmup_byte_offsets
        k_steps = min(wu, len(offsets) - 1)
        start_idx = len(offsets) - 1 - k_steps
        start_byte = int(offsets[start_idx])
        start_step = max(0, int(payload.step_idx) - k_steps)

        state = harness.replay_bytes(  # type: ignore[call-arg]
            seed=int(payload.seed),
            recorded_bytes=raw_bytes,
            stop_at_byte_idx=start_byte,
            exact_mem=True,
            settle_prompts=False,
            step_count_override=start_step,
        )
        obs_err: str | None = None
        try:
            runner.observe_only(state)
        except Exception as exc:
            obs_err = f"observe_only({type(exc).__name__}): {exc}"

        nh_obj: Any = getattr(harness, "nh")
        obs_keys = getattr(harness, "_obs_keys", None)
        idx_map = getattr(harness, "_idx_map", None)
        for rel_i in range(k_steps):
            b0 = int(offsets[start_idx + rel_i])
            b1 = int(offsets[start_idx + rel_i + 1])
            obs_tuple = getattr(harness, "_last_raw_tuple", None)
            step_msgs: list[str] = []
            for b_pos in range(b0, min(b1, len(raw_bytes))):
                if harness.done:
                    break
                b_val = int(raw_bytes[b_pos])
                harness.action_bytes.append(b_val)
                try:
                    obs_tuple, harness.done = nh_obj.step(b_val)
                except RuntimeError as err:
                    if "Called step on finished NetHack" in str(err):
                        harness.done = True
                        break
                    raise
                extract_m = getattr(harness, "_extract_raw_message", None)
                if callable(extract_m):
                    raw_m = str(extract_m(obs_tuple) or "")
                    if raw_m and (not step_msgs or step_msgs[-1] != raw_m):
                        step_msgs.append(raw_m)

            harness.step_count = start_step + rel_i + 1
            setattr(harness, "_last_raw_tuple", obs_tuple)
            if obs_tuple is not None and obs_keys is not None and idx_map is not None:
                state = GameState(
                    obs_tuple,
                    step_count=harness.step_count,
                    mem=harness.mem,
                    obs_keys=obs_keys,
                    obs_idx_map=idx_map,
                )
                if step_msgs:
                    state._message_cache = " | ".join(step_msgs)
                step_slice = raw_bytes[b0 : min(b1, len(raw_bytes))]
                if len(step_slice) == 1:
                    act_nm = ACTION_BY_CHAR.get(int(step_slice[0]), "CHAR")
                elif step_slice:
                    act_nm = f"seq({len(step_slice)})"
                else:
                    act_nm = ""
                harness.mem.update(state, action_name=act_nm, messages=step_msgs)
            if obs_err is None and not harness.done:
                try:
                    runner.observe_only(state)
                except Exception as exc:
                    obs_err = f"observe_only({type(exc).__name__}): {exc}"
            if harness.done:
                break

        extract_t = getattr(harness, "_extract_turn", None)
        if callable(extract_t):
            setattr(
                harness,
                "_prev_turn",
                extract_t(getattr(harness, "_last_raw_tuple", None)),
            )
        return state, obs_err

    # Fallback / state_snapshot path: restore directly and observe once
    state = adapter.restore_checkpoint(harness, payload)
    obs_err = None
    try:
        runner.observe_only(state)
    except Exception as exc:
        obs_err = f"observe_only({type(exc).__name__}): {exc}"
    return state, obs_err


def _run_branch_continuation(
    *,
    compiled: CompiledPolicy,
    adapter: CheckpointAdapter,
    harness_factory: Callable[[], EnvHarness],
    payload: CheckpointPayload,
    horizon_steps: int,
    warm_up_steps: int,
) -> tuple[float, float, int, str, str | None, bytes, list[int]]:
    """
    Executes one branch continuation from `payload` for `horizon_steps`.
    Returns `(start_primary, max_primary, survived_steps, terminal_reason, exc_str,
    full_action_bytes, continuation_byte_offsets)`.
    """
    harness = harness_factory()
    try:
        runner = compiled.create_runner()
        state, cold_err = _restore_and_sync_policy(
            runner, harness, adapter, payload, warm_up_steps=warm_up_steps
        )
        start_primary = adapter.primary_metric_from_state(state)
        max_primary = start_primary
        cont_offsets: list[int] = [len(harness.action_bytes)]
        survived = 0
        terminal = "horizon"
        exc_str: str | None = cold_err

        if cold_err is not None:
            terminal = "cold_start_error"
            return (
                start_primary,
                max_primary,
                0,
                terminal,
                exc_str,
                bytes(harness.action_bytes),
                cont_offsets,
            )

        reseed_episode_rng(
            int(payload.seed if payload.seed is not None else 0) * 1_000_003
            + int(payload.step_idx)
        )
        for _ in range(max(1, int(horizon_steps))):
            if harness.done:
                terminal = "death"
                break
            try:
                act, _active_fn = runner.next_action(state)
            except PolicyLoopError as lerr:
                exc_str = f"PolicyLoopError: {lerr}"
                terminal = "loop_guard"
                break
            except Exception as exc:
                exc_str = f"{type(exc).__name__}: {exc}"
                terminal = f"policy_error:{type(exc).__name__}"
                break

            if runner.policy_exceptions > 0:
                exc_str = runner.last_exception_msg or "policy_exception"
                terminal = "exception"
                break

            state, done, info = harness.step(act)
            survived += 1
            cont_offsets.append(len(harness.action_bytes))
            pm = adapter.primary_metric_from_state(state)
            if pm > max_primary:
                max_primary = pm
            if done:
                if bool(info.get("is_ascended") or info.get("is_solved")):
                    terminal = "win"
                else:
                    terminal = "death"
                break

        return (
            start_primary,
            max_primary,
            survived,
            terminal,
            exc_str,
            bytes(harness.action_bytes),
            cont_offsets,
        )
    finally:
        harness.close()


def _build_cf_step_offsets(
    payload: CheckpointPayload, cont_offsets: list[int]
) -> bytes:
    """
    Constructs `step_byte_offsets` aligned with `payload.step_idx` so
    `trace_window(cf_run_id, ckpt.step_idx, ckpt.step_idx + 40)` replays directly
    to `payload.byte_offset` in C and renders every continuation step bit-identically.
    """
    branch_step = max(0, int(payload.step_idx))
    wu = list(payload.warmup_byte_offsets)
    if wu and len(wu) >= 2:
        wu_prefix = wu[
            :-1
        ]  # offsets for [branch_step - len(wu_prefix) .. branch_step - 1]
        pad_len = max(0, branch_step - len(wu_prefix))
        full_offsets = ([0] * pad_len) + wu_prefix + list(cont_offsets)
    else:
        full_offsets = ([0] * branch_step) + list(cont_offsets)
    return pack_step_offsets(full_offsets)


def _cf_pair_worker(
    task: dict[str, Any],
) -> tuple[
    tuple[float, float, int, str, str | None, bytes, list[int]],
    tuple[float, float, int, str, str | None, bytes, list[int]],
]:
    prewarm_numpy_internals()
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    base_pol = compile_policy_package(
        str(task["base_code"]), "", skills=task.get("base_skills")
    )
    cand_pol = compile_policy_package(
        str(task["cand_code"]), "", skills=task.get("cand_skills")
    )
    adapter = task["adapter"]
    make_h = task["make_harness"]
    payload = task["payload"]
    horizon_steps = int(task["horizon_steps"])
    warm_up_steps = int(task["warm_up_steps"])
    b_res = _run_branch_continuation(
        compiled=base_pol,
        adapter=adapter,
        harness_factory=make_h,
        payload=payload,
        horizon_steps=horizon_steps,
        warm_up_steps=warm_up_steps,
    )
    c_res = _run_branch_continuation(
        compiled=cand_pol,
        adapter=adapter,
        harness_factory=make_h,
        payload=payload,
        horizon_steps=horizon_steps,
        warm_up_steps=warm_up_steps,
    )
    return b_res, c_res


def run_paired_counterfactuals(
    checkpoints: list[FrontierCheckpoint],
    baseline_policy: CompiledPolicy,
    candidate_policy: CompiledPolicy,
    adapter: CheckpointAdapter,
    harness_factory: Callable[[], EnvHarness],
    *,
    run_store: RunStore | None = None,
    candidate_policy_hash: str = "",
    horizon_steps: int = 500,
    warm_up_steps: int = 32,
    workers: int = 1,
    baseline_skills: dict[str, str] | None = None,
    candidate_skills: dict[str, str] | None = None,
) -> CounterfactualReport:
    """
    Executes paired baseline vs candidate continuations from the EXACT same restored
    `FrontierCheckpoint` payload for `horizon_steps`. Registers each candidate
    continuation in `run_store` under collision-free `cf_run_id = f"cf:{seq}:{ckpt.ckpt_id}"`
    so `trace_window(cf_run_id, ...)` works immediately.
    """
    pairs: list[CounterfactualPair] = []
    self_cnt = 0
    ref_cnt = 0
    wins = 0
    losses = 0
    ties = 0
    delta_gains: list[float] = []
    cold_errors = 0

    cand_hash = candidate_policy_hash or compute_policy_hash(
        getattr(candidate_policy, "source_code", ""),
        candidate_skills,
    )

    base_code = getattr(baseline_policy, "source_code", None)
    cand_code = getattr(candidate_policy, "source_code", None)
    make_h_fn = getattr(adapter, "make_harness", None)
    pair_results: list[
        tuple[
            tuple[float, float, int, str, str | None, bytes, list[int]],
            tuple[float, float, int, str, str | None, bytes, list[int]],
        ]
    ] = []
    use_parallel = (
        int(workers) > 1
        and len(checkpoints) >= 2
        and isinstance(base_code, str)
        and isinstance(cand_code, str)
        and bool(base_code.strip())
        and bool(cand_code.strip())
        and callable(make_h_fn)
    )
    if use_parallel:
        try:
            ctx = mp.get_context("spawn")
            n_procs = min(int(workers), len(checkpoints))
            cf_tasks = [
                {
                    "base_code": base_code,
                    "base_skills": baseline_skills,
                    "cand_code": cand_code,
                    "cand_skills": candidate_skills,
                    "adapter": adapter,
                    "make_harness": make_h_fn,
                    "payload": ckpt.payload,
                    "horizon_steps": int(horizon_steps),
                    "warm_up_steps": int(warm_up_steps),
                }
                for ckpt in checkpoints
            ]
            with ctx.Pool(processes=n_procs) as pool:
                pair_results = list(pool.map(_cf_pair_worker, cf_tasks))
        except Exception as exc:
            _LOG.warning(
                "Parallel counterfactual execution fell back to sequential: %s", exc
            )
            pair_results = []

    if not pair_results:
        for ckpt in checkpoints:
            b_res = _run_branch_continuation(
                compiled=baseline_policy,
                adapter=adapter,
                harness_factory=harness_factory,
                payload=ckpt.payload,
                horizon_steps=horizon_steps,
                warm_up_steps=warm_up_steps,
            )
            c_res = _run_branch_continuation(
                compiled=candidate_policy,
                adapter=adapter,
                harness_factory=harness_factory,
                payload=ckpt.payload,
                horizon_steps=horizon_steps,
                warm_up_steps=warm_up_steps,
            )
            pair_results.append((b_res, c_res))

    for ckpt, (b_res, c_res) in zip(checkpoints, pair_results):
        if ckpt.source == "self":
            self_cnt += 1
        else:
            ref_cnt += 1

        (
            b_start,
            b_max,
            b_steps,
            b_term,
            _b_exc,
            _b_bytes,
            _b_offsets,
        ) = b_res
        (
            c_start,
            c_max,
            c_steps,
            c_term,
            c_exc,
            c_bytes,
            c_offsets,
        ) = c_res

        if c_exc is not None:
            cold_errors += 1

        base_dp = b_max - b_start
        cand_dp = c_max - c_start
        gain = cand_dp - base_dp
        delta_gains.append(gain)

        # Primary tie-breaker: if primary delta ties, prefer non-error & longer survival
        if gain > 1e-9:
            wins += 1
        elif gain < -1e-9:
            losses += 1
        else:
            if c_exc is not None:
                losses += 1
            elif c_term != "death" and b_term == "death":
                wins += 1
            elif b_term != "death" and c_term == "death":
                losses += 1
            elif c_steps > b_steps + 20:
                wins += 1
            elif b_steps > c_steps + 20:
                losses += 1
            else:
                ties += 1

        seq_id = next(_CF_SEQ)
        cf_run_id = f"cf:{seq_id}:{ckpt.ckpt_id}"

        if run_store is not None and ckpt.payload.seed is not None:
            packed_offsets = _build_cf_step_offsets(ckpt.payload, c_offsets)
            total_steps = max(0, (len(packed_offsets) // 4) - 1)
            cf_rec = RunRecord(
                run_id=cf_run_id,
                policy_hash=cand_hash,
                seed=int(ckpt.payload.seed),
                primary_metric=float(c_max),
                aux_metrics={
                    "branch_step": float(ckpt.step_idx),
                    "start_primary": float(c_start),
                    "survived_steps": float(c_steps),
                },
                steps=total_steps,
                terminal_reason=c_term,
                action_bytes=c_bytes,
                step_byte_offsets=packed_offsets,
            )
            run_store.register_ephemeral_run(cf_rec)

        pairs.append(
            CounterfactualPair(
                ckpt_id=ckpt.ckpt_id,
                source=ckpt.source,
                branch_step=int(ckpt.step_idx),
                start_primary=float(c_start),
                base_delta_primary=float(base_dp),
                cand_delta_primary=float(cand_dp),
                base_survived_steps=int(b_steps),
                cand_survived_steps=int(c_steps),
                base_terminal=b_term,
                cand_terminal=c_term,
                cf_run_id=cf_run_id,
                cand_exception=c_exc,
            )
        )

    mean_gain = float(np.mean(delta_gains)) if delta_gains else 0.0
    return CounterfactualReport(
        pairs=pairs,
        self_count=self_cnt,
        reference_count=ref_cnt,
        wins=wins,
        losses=losses,
        ties=ties,
        mean_delta_gain=mean_gain,
        cold_start_errors=cold_errors,
        warm_up_steps=int(warm_up_steps),
    )


__all__ = [
    "CounterfactualPair",
    "CounterfactualReport",
    "_restore_and_sync_policy",
    "run_paired_counterfactuals",
]
