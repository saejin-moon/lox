"""
Phase 2 Verification Floor (`lox/engine/_verification.py`):
- Signature-safe `eval_pool` adapter (supporting legacy stub pools and `PersistentEvalPool`)
- Append-only `RegressionFloorManager` (locked MiniHack/prompt-torture scenarios + pinned checkpoints)
- Hidden blind-verification seed evaluator (never exposed to Coder)
- Pre-outer-gate counterfactual cliff stress probe
"""

from __future__ import annotations

import inspect
import logging
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np

from lox.author.roles import AuditFinding
from lox.core.records import RunRecord, compute_policy_hash
from lox.db.run_store import RunStore
from lox.engine.counterfactual import run_paired_counterfactuals
from lox.engine.evalue_gate import PolicySnapshot
from lox.engine.frontier_store import CheckpointQuery, FrontierCheckpointStore
from lox.engine.phase2_contracts import (
    DEFAULT_BLIND_NON_INFERIORITY_TOL,
    BlindVerifyResult,
    RegressionFloorResult,
    RegressionFloorSnapshot,
)
from lox.env.base import CheckpointAdapter, EnvHarness
from lox.env.benchmarks import nethack_scenarios
from lox.lang.compiler import compile_policy_package

_LOG = logging.getLogger(__name__)


def call_eval_pool(
    pool: Any,
    policy_code: str,
    seeds: list[int],
    *,
    skills: dict[str, str] | None = None,
    max_steps: int = 10_000,
    cohort_id: str = "cohort",
    store_replay_bytes: bool = True,
    allow_menu_linger: bool | None = None,
    steps_per_dlvl: int | None = None,
    hard_max_steps: int | None = None,
    trace_calls: bool = True,
) -> list[RunRecord]:
    """Dispatches `pool.evaluate(...)` passing only kwargs supported by `pool.evaluate`."""
    if not seeds:
        return []
    sig_params = inspect.signature(pool.evaluate).parameters
    accepts_varkw = any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in sig_params.values()
    )
    if accepts_varkw:
        cls_eval = getattr(type(pool), "evaluate", None)
        if callable(cls_eval):
            cls_params = inspect.signature(cls_eval).parameters
            if not any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in cls_params.values()
            ):
                sig_params = cls_params
                accepts_varkw = False
    kwargs: dict[str, Any] = {
        "policy_code": policy_code,
        "seeds": list(seeds),
        "skills": dict(skills) if skills is not None else None,
        "max_steps": int(max_steps),
        "cohort_id": str(cohort_id),
        "store_replay_bytes": bool(store_replay_bytes),
    }
    optional_kwargs: dict[str, Any] = {
        "allow_menu_linger": allow_menu_linger,
        "steps_per_dlvl": steps_per_dlvl,
        "hard_max_steps": hard_max_steps,
        "trace_calls": trace_calls,
    }
    for k, v in optional_kwargs.items():
        if v is not None and (accepts_varkw or k in sig_params):
            kwargs[k] = v
    return list(pool.evaluate(**kwargs))


def _invoke_scenario_gate(
    snap: PolicySnapshot,
    *,
    scenarios: Sequence[str] | None = None,
    seed: int = 42,
    max_steps: int = 80,
    role: str = "val-hum-law-fem",
) -> dict[str, Any]:
    """Calls `nethack_scenarios.run_scenario_gate` cleanly (compatible with test monkeypatches)."""
    fn: Any = nethack_scenarios.run_scenario_gate
    params = list(inspect.signature(fn).parameters.keys())
    if params and params[0] == "compiled":
        return fn(
            None,
            scenarios=list(scenarios) if scenarios is not None else None,
            seed=seed,
            max_steps=max_steps,
            role=role,
            policy_code=snap.policy_code,
            skills=dict(snap.skills),
        )
    return fn(
        snap.policy_code,
        skills=dict(snap.skills),
        seed=seed,
        max_steps=max_steps,
        scenarios=list(scenarios) if scenarios is not None else None,
    )


class RegressionFloorManager:
    """Maintains an append-only locked regression suite of mastered scenarios and pinned checkpoints."""

    def __init__(self) -> None:
        self.snapshot = RegressionFloorSnapshot()

    def update_from_incumbent(
        self,
        incumbent: PolicySnapshot,
        *,
        gen_idx: int,
        frontier_store: FrontierCheckpointStore | None = None,
        checkpoint_adapter: CheckpointAdapter | None = None,
        role: str = "val-hum-law-fem",
    ) -> RegressionFloorSnapshot:
        """Probes `incumbent` on scenarios and monotonically locks every passing scenario."""
        try:
            gate_res = _invoke_scenario_gate(
                incumbent,
                scenarios=list(nethack_scenarios.ALL_SCENARIOS),
                seed=42,
                max_steps=60,
                role=role,
            )
        except Exception as exc:
            _LOG.warning("Regression floor scenario probe failed: %s", exc)
            return self.snapshot

        locked_set = set(self.snapshot.locked_scenarios)
        for row in gate_res.get("scenario_results") or []:
            if isinstance(row, dict) and bool(row.get("passed")) and row.get("scenario"):
                locked_set.add(str(row["scenario"]))

        pinned_list = list(self.snapshot.pinned_ckpt_ids)
        pinned_set = set(pinned_list)
        if frontier_store is not None and checkpoint_adapter is not None:
            try:
                fp = checkpoint_adapter.options_fingerprint(None)  # type: ignore[arg-type]
                sampled = frontier_store.sample(
                    CheckpointQuery(
                        env_id=checkpoint_adapter.env_id,
                        options_fingerprint=fp,
                        min_samples=4,
                        max_samples=4,
                        allow_reference_fallback=True,
                        seed=int(gen_idx),
                    )
                )
                for c in sampled.checkpoints:
                    if c.ckpt_id not in pinned_set:
                        pinned_set.add(c.ckpt_id)
                        pinned_list.append(c.ckpt_id)
            except Exception as exc:
                _LOG.warning("Regression floor checkpoint pinning failed: %s", exc)

        ordered_scenarios = tuple(
            sc for sc in nethack_scenarios.ALL_SCENARIOS if sc in locked_set
        ) + tuple(sorted(locked_set - set(nethack_scenarios.ALL_SCENARIOS)))
        self.snapshot = RegressionFloorSnapshot(
            locked_scenarios=ordered_scenarios,
            pinned_ckpt_ids=tuple(pinned_list),
            last_updated_gen=int(gen_idx),
        )
        return self.snapshot

    def check_candidate(
        self,
        candidate: PolicySnapshot,
        *,
        frontier_store: FrontierCheckpointStore | None = None,
        checkpoint_adapter: CheckpointAdapter | None = None,
        harness_factory: Callable[[], EnvHarness] | None = None,
        role: str = "val-hum-law-fem",
    ) -> RegressionFloorResult:
        """Verifies `candidate` passes 100% of `locked_scenarios` and pinned checkpoints."""
        failures: list[str] = []
        sc_checked = len(self.snapshot.locked_scenarios)
        sc_passed = 0

        if sc_checked > 0:
            try:
                res = _invoke_scenario_gate(
                    candidate,
                    scenarios=list(self.snapshot.locked_scenarios),
                    seed=42,
                    max_steps=60,
                    role=role,
                )
                for row in res.get("scenario_results") or []:
                    if not isinstance(row, dict):
                        continue
                    sc_nm = str(row.get("scenario") or "")
                    exc_raw = row.get("exceptions")
                    exc_cnt = 0 if exc_raw is None else int(exc_raw)
                    ok = bool(row.get("passed")) and exc_cnt == 0
                    if ok:
                        sc_passed += 1
                    else:
                        failures.append(
                            f"scenario `{sc_nm}` regressed (exc={row.get('exceptions')}, end={row.get('end_reason')})"
                        )
            except Exception as exc:
                failures.append(f"scenario gate error: {type(exc).__name__}: {exc}")

        ckpt_checked = 0
        ckpt_passed = 0
        if (
            self.snapshot.pinned_ckpt_ids
            and frontier_store is not None
            and checkpoint_adapter is not None
        ):
            ckpts = []
            for cid in self.snapshot.pinned_ckpt_ids[:4]:
                c = frontier_store.get_checkpoint(cid)
                if c is not None and c.replay_verified:
                    ckpts.append(c)
            if ckpts:
                ckpt_checked = len(ckpts)
                try:
                    compiled = compile_policy_package(
                        candidate.policy_code, "", skills=candidate.skills, trace_calls=False
                    )
                    h_fn = harness_factory or (
                        lambda: checkpoint_adapter.make_harness(max_steps=250)  # type: ignore[attr-defined]
                    )
                    report = run_paired_counterfactuals(
                        checkpoints=ckpts,
                        baseline_policy=compiled,
                        candidate_policy=compiled,
                        adapter=checkpoint_adapter,
                        harness_factory=h_fn,
                        horizon_steps=80,
                        workers=1,
                        baseline_skills=candidate.skills,
                        candidate_skills=candidate.skills,
                    )
                    for p in report.pairs:
                        if p.cand_exception is None:
                            ckpt_passed += 1
                        else:
                            failures.append(f"pinned ckpt `{p.ckpt_id}` raised {p.cand_exception}")
                except Exception as exc:
                    failures.append(f"pinned ckpt probe error: {type(exc).__name__}: {exc}")

        passed = (
            len(failures) == 0
            and sc_passed >= sc_checked
            and ckpt_passed >= ckpt_checked
        )
        return RegressionFloorResult(
            passed=passed,
            scenarios_checked=sc_checked,
            scenarios_passed=sc_passed,
            checkpoints_checked=ckpt_checked,
            checkpoints_passed=ckpt_passed,
            failures=failures,
        )


def run_blind_verification(
    candidate: PolicySnapshot,
    *,
    eval_pool: Any,
    blind_seeds: list[int],
    base_blind_runs: list[RunRecord],
    gen_idx: int,
    iteration: int,
    max_steps: int,
    steps_per_dlvl: int,
    hard_max_steps: int | None,
    non_inferiority_tol: float = DEFAULT_BLIND_NON_INFERIORITY_TOL,
) -> BlindVerifyResult:
    """Evaluates `candidate` on withheld blind seeds (`trace_calls=False`, never shown to Coder)."""
    if not blind_seeds:
        return BlindVerifyResult(
            passed=True,
            blind_runs_count=0,
            blind_mean_primary=0.0,
            base_blind_mean_primary=0.0,
            exceptions=0,
            reason="no blind seeds",
        )

    cand_hash = compute_policy_hash(candidate.policy_code, candidate.skills)
    cand_blind = call_eval_pool(
        eval_pool,
        candidate.policy_code,
        blind_seeds,
        skills=candidate.skills,
        max_steps=max_steps,
        cohort_id=f"blind_g{gen_idx}_it{iteration}_{cand_hash[:8]}",
        store_replay_bytes=False,
        steps_per_dlvl=steps_per_dlvl,
        hard_max_steps=hard_max_steps,
        trace_calls=False,
    )
    exc_cnt = sum(
        1
        for r in cand_blind
        if str(r.terminal_reason or "").lower() == "exception"
        or float((r.aux_metrics or {}).get("policy_exceptions", 0.0)) > 0.0
    )
    cand_mean = float(np.mean([r.primary_metric for r in cand_blind])) if cand_blind else 0.0
    base_mean = (
        float(np.mean([r.primary_metric for r in base_blind_runs]))
        if base_blind_runs
        else cand_mean
    )
    floor = base_mean - float(non_inferiority_tol) * max(1.0, abs(base_mean))
    passed = exc_cnt == 0 and (not base_blind_runs or cand_mean >= floor)
    reason = (
        f"Blind verification failed (n={len(cand_blind)}, blind_mean={cand_mean:.3f} "
        f"vs base={base_mean:.3f}, floor={floor:.3f}, exceptions={exc_cnt})."
        if not passed
        else f"Blind verification passed (n={len(cand_blind)}, mean={cand_mean:.3f})."
    )
    return BlindVerifyResult(
        passed=passed,
        blind_runs_count=len(cand_blind),
        blind_mean_primary=cand_mean,
        base_blind_mean_primary=base_mean,
        exceptions=exc_cnt,
        reason=reason,
    )


def run_pre_gate_stress_probe(
    candidate: PolicySnapshot,
    incumbent: PolicySnapshot,
    *,
    frontier_store: FrontierCheckpointStore | None,
    checkpoint_adapter: CheckpointAdapter | None,
    harness_factory: Callable[[], EnvHarness] | None,
    run_store: RunStore,
    target_cliff_id: str = "",
    max_ckpts: int = 4,
) -> tuple[bool, str]:
    """Runs targeted counterfactual cliff stress probes before spending outer E-value budget."""
    if frontier_store is None or checkpoint_adapter is None or int(max_ckpts) <= 0:
        return True, "probes skipped"

    fp = checkpoint_adapter.options_fingerprint(None)  # type: ignore[arg-type]
    lim = max(1, int(max_ckpts))
    sampled = frontier_store.sample(
        CheckpointQuery(
            env_id=checkpoint_adapter.env_id,
            options_fingerprint=fp,
            hazard_cluster_id=target_cliff_id or None,
            min_samples=lim,
            max_samples=lim,
            allow_reference_fallback=True,
            seed=1,
        )
    )
    if not sampled.checkpoints and target_cliff_id:
        sampled = frontier_store.sample(
            CheckpointQuery(
                env_id=checkpoint_adapter.env_id,
                options_fingerprint=fp,
                min_samples=lim,
                max_samples=lim,
                allow_reference_fallback=True,
                seed=2,
            )
        )
    if not sampled.checkpoints:
        return True, "no verified checkpoints"

    h_fn = harness_factory or (
        lambda: checkpoint_adapter.make_harness(max_steps=300)  # type: ignore[attr-defined]
    )
    try:
        base_comp = compile_policy_package(
            incumbent.policy_code, "", skills=incumbent.skills, trace_calls=False
        )
        cand_comp = compile_policy_package(
            candidate.policy_code, "", skills=candidate.skills, trace_calls=False
        )
        cand_hash = compute_policy_hash(candidate.policy_code, candidate.skills)
        report = run_paired_counterfactuals(
            checkpoints=sampled.checkpoints,
            baseline_policy=base_comp,
            candidate_policy=cand_comp,
            adapter=checkpoint_adapter,
            harness_factory=h_fn,
            run_store=run_store,
            candidate_policy_hash=cand_hash,
            horizon_steps=200,
            workers=1,
            baseline_skills=incumbent.skills,
            candidate_skills=candidate.skills,
        )
    except Exception as exc:
        return False, f"Pre-gate counterfactual probe error: {type(exc).__name__}: {exc}"

    failing = [p for p in report.pairs if p.cand_exception is not None]
    if report.cold_start_errors > 0 or failing:
        exc_desc = failing[0].cand_exception if failing else "cold_start_error"
        return (
            False,
            f"Pre-gate cliff stress probe rejected candidate: cold_start_errors={report.cold_start_errors}, "
            f"exceptions={len(failing)} ({exc_desc}).",
        )
    return True, f"passed {len(report.pairs)} cliff probe(s)"


def build_pilot_failure_finding(
    *,
    pilot_runs: list[RunRecord],
    reg_result: RegressionFloorResult | None,
) -> AuditFinding:
    exc_runs = [
        r
        for r in pilot_runs
        if str(r.terminal_reason or "").lower() == "exception"
        or float((r.aux_metrics or {}).get("policy_exceptions", 0.0)) > 0.0
    ]
    if exc_runs:
        r0 = exc_runs[0]
        ps = r0.penultimate_state or {}
        exc_detail = str(
            ps.get("exception_msg") or ps.get("terminal_message") or ""
        ).strip()
        detail_suffix = f" Example (seed={r0.seed}): {exc_detail[:320]}" if exc_detail else ""
        return AuditFinding(
            seed=r0.seed,
            start_step=0,
            end_step=max(0, r0.steps - 1),
            observed_behavior=(
                f"Tier-1 pilot raised policy exception(s) on {len(exc_runs)}/{len(pilot_runs)} seed(s)."
                f"{detail_suffix}"
            ),
            affected_run_fraction=len(exc_runs) / float(max(1, len(pilot_runs))),
            kind="pilot_exception",
        )
    detail = "; ".join(reg_result.failures[:3]) if reg_result else "regression floor failed"
    return AuditFinding.from_verification_failure(
        kind="regression_floor_failure",
        observed_behavior=f"Locked regression floor failed: {detail}",
    )
