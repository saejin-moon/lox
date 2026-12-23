"""
2-Tier Multi-Fidelity Inner Synthesis Loop (`lox/engine/_inner_loop.py`):
- Splits `dev_seeds` into diagnostic (`diag_seeds`) and withheld blind (`blind_seeds`)
- Tier-1 fast pilot + locked regression floor early abort (0 wasted Tier-2/blind rollouts)
- Anomaly-gated `ExecutionAuditor`
- Selective replay blob persistence (`store_replay_bytes=True` only for peaks/winners)
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from lox.analytics.unsupervised import HazardCliff
from lox.author.roles import (
    AuditFinding,
    ContractScore,
    DiagnosticianCoderSession,
    ExecutionAuditor,
    GenerationContract,
    InnerCheckpoint,
    execute_contract,
    filter_by_execution_witness,
)
from lox.author.workspace_tools import WorkspaceTools
from lox.core.records import RunRecord, compute_policy_hash
from lox.db.run_store import RunStore
from lox.engine._verification import (
    RegressionFloorManager,
    build_pilot_failure_finding,
    call_eval_pool,
    run_blind_verification,
)
from lox.engine.evalue_gate import GateMode, PolicySnapshot
from lox.engine.frontier_store import FrontierCheckpointStore
from lox.engine.phase2_contracts import RegressionFloorResult
from lox.env.base import CheckpointAdapter, EnvHarness
from lox.lang.validate import validate_workspace


@dataclass
class InnerLoopOutcome:
    iterations: int
    exit_reason: str
    checkpoints: list[InnerCheckpoint]
    best_checkpoint: InnerCheckpoint | None
    all_diag_runs: list[RunRecord]


def _select_pilot_seeds(
    diag_seeds: list[int],
    pilot_n: int,
    hazard_cliffs: list[HazardCliff],
    base_runs: list[RunRecord],
) -> list[int]:
    """Selects `pilot_n` pilot seeds prioritizing seeds present in top `HazardCliff`s."""
    diag_set = set(diag_seeds)
    run_seed_by_id = {r.run_id: int(r.seed) for r in base_runs}
    chosen: list[int] = []
    seen: set[int] = set()
    for cliff in hazard_cliffs:
        for rid in cliff.example_run_ids:
            s = run_seed_by_id.get(rid)
            if s is not None and s in diag_set and s not in seen:
                chosen.append(s)
                seen.add(s)
                if len(chosen) >= pilot_n:
                    return chosen
    for s in diag_seeds:
        if s not in seen:
            chosen.append(s)
            seen.add(s)
            if len(chosen) >= pilot_n:
                break
    return chosen


def run_inner_loop(
    *,
    gen_idx: int,
    mode: GateMode,
    parent_snap: PolicySnapshot,
    contract: GenerationContract,
    coder: DiagnosticianCoderSession,
    auditor: ExecutionAuditor,
    tools: WorkspaceTools,
    eval_pool: Any,
    run_store: RunStore,
    workspace_dir: Path,
    diag_seeds: list[int],
    blind_seeds: list[int],
    base_diag_runs: list[RunRecord],
    base_blind_runs: list[RunRecord],
    hazard_cliffs: list[HazardCliff],
    reg_floor_mgr: RegressionFloorManager,
    enable_reg_floor: bool,
    frontier_store: FrontierCheckpointStore | None,
    checkpoint_adapter: CheckpointAdapter | None,
    harness_factory: Callable[[], EnvHarness] | None,
    materialize_fn: Callable[[PolicySnapshot, Path], None],
    max_inner_iters: int,
    pilot_seeds_n: int,
    max_steps: int,
    steps_per_dlvl: int,
    hard_max_steps: int | None,
    smoke_seed: int,
    smoke_steps: int,
    role: str,
    max_policy_sloc: int,
    max_skill_sloc: int,
    purify_min_loc_reduction: float,
    auditor_min_frac: float,
    always_audit_passes: bool,
    enable_llm_auditor: bool = False,
    plateau_patience: int,
    extra_coder_specs: list[dict[str, Any]] | None = None,
    extra_coder_handlers: dict[str, Any] | None = None,
    extra_coder_tools_fn: (
        Callable[
            [WorkspaceTools],
            tuple[list[dict[str, Any]], dict[str, Any]],
        ]
        | None
    ) = None,
) -> InnerLoopOutcome:
    """Executes the bounded 2-tier inner Coder-Auditor loop for one generation."""
    parent_hash = compute_policy_hash(parent_snap.policy_code, parent_snap.skills)
    inc_sloc = parent_snap.total_sloc
    evaluated_hashes: set[str] = {parent_hash}
    checkpoints: list[InnerCheckpoint] = []
    best_ckpt: InnerCheckpoint | None = None
    all_diag_runs: list[RunRecord] = []

    pending_findings: list[AuditFinding] = []
    latest_runs: list[RunRecord] | None = None
    no_improve = 0
    consecutive_turn_exhaustions = 0
    next_skip_diagnosis = False
    iterations_done = 0
    exit_reason = "MAX_ITERS"

    def _revert_handler(target: str) -> str:
        tgt = str(target or "best").strip().lower()
        if tgt == "best" and best_ckpt is not None:
            materialize_fn(best_ckpt.policy, workspace_dir)
            return f"Reverted workspace to best inner checkpoint (iter={best_ckpt.iteration}, hash={best_ckpt.policy_hash[:8]})."
        materialize_fn(parent_snap, workspace_dir)
        return f"Reverted workspace to generation parent (hash={parent_hash[:8]})."

    for it in range(1, max(1, int(max_inner_iters)) + 1):
        iterations_done = it
        best_banner = (
            f"iter={best_ckpt.iteration} hash={best_ckpt.policy_hash[:8]} "
            f"mean={best_ckpt.mean_primary:.3f} passed={best_ckpt.contract_score.passed}"
            if best_ckpt is not None
            else ""
        )
        iter_specs = list(extra_coder_specs or [])
        iter_handlers = dict(extra_coder_handlers or {})
        if extra_coder_tools_fn is not None:
            dyn_specs, dyn_handlers = extra_coder_tools_fn(tools)
            iter_specs.extend(dyn_specs)
            iter_handlers.update(dyn_handlers)
        skip_diag = next_skip_diagnosis or (
            it > 1 and not any(f.kind == "execution_witness" for f in pending_findings)
        )
        next_skip_diagnosis = False
        edit_sum = coder.step(
            audit_findings=pending_findings,
            tools=tools,
            latest_runs=latest_runs,
            base_dev_runs=base_diag_runs,
            best_ckpt_banner=best_banner,
            revert_fn=_revert_handler,
            skip_diagnosis_gate=skip_diag,
            extra_tool_specs=iter_specs or None,
            extra_tool_handlers=iter_handlers or None,
        )

        if not edit_sum.workspace_changed:
            if edit_sum.hit_turn_limit and consecutive_turn_exhaustions < 2:
                consecutive_turn_exhaustions += 1
                next_skip_diagnosis = bool(
                    len(edit_sum.hypotheses_recorded) >= 2
                    and edit_sum.evidence_tools_used
                )
                coder.record_attempt_outcome(
                    iteration=it,
                    policy_hash=edit_sum.policy_hash_after,
                    changed_files=edit_sum.changed_files,
                    dev_mean=None,
                    contract_passed=None,
                    contract_score=None,
                    outcome="turn_limit",
                    notes="Coder exhausted turns before editing workspace.",
                )
                run_store.save_iteration_event(
                    gen_idx=gen_idx,
                    iteration=it,
                    workspace_changed=False,
                    turns_used=edit_sum.turns_used,
                    policy_hash_before=edit_sum.policy_hash_before,
                    policy_hash_after=edit_sum.policy_hash_after,
                    hypotheses=edit_sum.hypotheses_recorded,
                    evidence_tools=edit_sum.evidence_tools_used,
                    tool_trace=edit_sum.tool_trace,
                    coder_notes=edit_sum.notes,
                    validation_ok=None,
                    validation_error="",
                    dev_mean_primary=None,
                    dev_collapses=0,
                    contract_passed=None,
                    contract_score=None,
                    contract_details="",
                    contract_error="",
                    auditor_raw_findings=[],
                    auditor_verified_findings=[],
                    auditor_raw_text="",
                )
                pending_findings = [
                    AuditFinding.from_verification_failure(
                        kind="turn_limit",
                        observed_behavior="Previous turn reached max turns without modifying files; apply edits now without re-reading unchanged files.",
                    )
                ]
                continue
            exit_reason = "NO_OP"
            run_store.save_iteration_event(
                gen_idx=gen_idx,
                iteration=it,
                workspace_changed=False,
                turns_used=edit_sum.turns_used,
                policy_hash_before=edit_sum.policy_hash_before,
                policy_hash_after=edit_sum.policy_hash_after,
                hypotheses=edit_sum.hypotheses_recorded,
                evidence_tools=edit_sum.evidence_tools_used,
                tool_trace=edit_sum.tool_trace,
                coder_notes=edit_sum.notes,
                validation_ok=None,
                validation_error="",
                dev_mean_primary=None,
                dev_collapses=0,
                contract_passed=None,
                contract_score=None,
                contract_details="",
                contract_error="",
                auditor_raw_findings=[],
                auditor_verified_findings=[],
                auditor_raw_text="",
            )
            break
        consecutive_turn_exhaustions = 0

        cand_code, cand_skills = tools.snapshot_workspace()
        cand_snap = PolicySnapshot(policy_code=cand_code, skills=cand_skills)
        cand_hash = compute_policy_hash(cand_code, cand_skills)

        if cand_hash in evaluated_hashes:
            dup_msg = (
                f"Duplicate policy hash `{cand_hash[:10]}` already evaluated in generation {gen_idx}; "
                "skipped redundant rollout."
            )
            coder.record_attempt_outcome(
                iteration=it,
                policy_hash=cand_hash,
                changed_files=edit_sum.changed_files,
                dev_mean=None,
                contract_passed=None,
                contract_score=None,
                outcome="duplicate_hash",
                notes=dup_msg,
            )
            run_store.save_iteration_event(
                gen_idx=gen_idx,
                iteration=it,
                workspace_changed=True,
                turns_used=edit_sum.turns_used,
                policy_hash_before=edit_sum.policy_hash_before,
                policy_hash_after=cand_hash,
                hypotheses=edit_sum.hypotheses_recorded,
                evidence_tools=edit_sum.evidence_tools_used,
                tool_trace=edit_sum.tool_trace,
                coder_notes=edit_sum.notes,
                validation_ok=True,
                validation_error="",
                dev_mean_primary=None,
                dev_collapses=0,
                contract_passed=None,
                contract_score=None,
                contract_details="",
                contract_error="",
                auditor_raw_findings=[],
                auditor_verified_findings=[],
                auditor_raw_text="",
            )
            pending_findings = [
                AuditFinding.from_verification_failure(
                    kind="duplicate_hash", observed_behavior=dup_msg
                )
            ]
            continue

        evaluated_hashes.add(cand_hash)

        val_res = validate_workspace(
            workspace_dir,
            smoke_seed=smoke_seed,
            smoke_steps=smoke_steps,
            role=role,
            max_policy_sloc=max_policy_sloc,
            max_skill_sloc=max_skill_sloc,
            enforce_modularity=True,
        )
        if not val_res.ok:
            val_err_f = AuditFinding.from_validation_error(val_res)
            coder.record_attempt_outcome(
                iteration=it,
                policy_hash=cand_hash,
                changed_files=edit_sum.changed_files,
                dev_mean=None,
                contract_passed=False,
                contract_score=None,
                outcome="validation_failed",
                notes=val_res.format_summary()[:240],
            )
            run_store.save_iteration_event(
                gen_idx=gen_idx,
                iteration=it,
                workspace_changed=True,
                turns_used=edit_sum.turns_used,
                policy_hash_before=edit_sum.policy_hash_before,
                policy_hash_after=cand_hash,
                hypotheses=edit_sum.hypotheses_recorded,
                evidence_tools=edit_sum.evidence_tools_used,
                tool_trace=edit_sum.tool_trace,
                coder_notes=edit_sum.notes,
                validation_ok=False,
                validation_error=val_res.format_summary(),
                dev_mean_primary=None,
                dev_collapses=0,
                contract_passed=False,
                contract_score=None,
                contract_details="",
                contract_error="",
                auditor_raw_findings=[],
                auditor_verified_findings=[],
                auditor_raw_text="",
            )
            pending_findings = [val_err_f]
            continue

        # 2-Tier Evaluation: Pilot + Locked Regression Floor -> Tier 2 Diag
        reg_res: RegressionFloorResult | None = None
        if len(diag_seeds) > int(pilot_seeds_n) > 0:
            pilot_seeds = _select_pilot_seeds(
                diag_seeds, int(pilot_seeds_n), hazard_cliffs, base_diag_runs
            )
            pilot_runs = call_eval_pool(
                eval_pool,
                cand_code,
                pilot_seeds,
                skills=cand_skills,
                max_steps=max_steps,
                cohort_id=f"dev_g{gen_idx}_it{it}_{cand_hash[:8]}",
                store_replay_bytes=True,
                steps_per_dlvl=steps_per_dlvl,
                hard_max_steps=hard_max_steps,
                trace_calls=True,
            )
            pilot_exc = sum(
                1
                for r in pilot_runs
                if str(r.terminal_reason or "").lower() == "exception"
                or float((r.aux_metrics or {}).get("policy_exceptions", 0.0)) > 0.0
            )
            if enable_reg_floor and pilot_exc == 0:
                reg_res = reg_floor_mgr.check_candidate(
                    cand_snap,
                    frontier_store=frontier_store,
                    checkpoint_adapter=checkpoint_adapter,
                    harness_factory=harness_factory,
                    role=role,
                )
            if pilot_exc > 0 or (reg_res is not None and not reg_res.passed):
                for pr in pilot_runs:
                    if pr.action_bytes:
                        run_store.register_ephemeral_run(pr)
                latest_runs = list(pilot_runs)
                tools.cohort_runs = latest_runs
                fail_f = build_pilot_failure_finding(
                    pilot_runs=pilot_runs, reg_result=reg_res
                )
                p_mean = (
                    float(np.mean([r.primary_metric for r in pilot_runs]))
                    if pilot_runs
                    else 0.0
                )
                coder.record_attempt_outcome(
                    iteration=it,
                    policy_hash=cand_hash,
                    changed_files=edit_sum.changed_files,
                    dev_mean=p_mean,
                    contract_passed=False,
                    contract_score=None,
                    outcome="pilot_abort",
                    notes=fail_f.observed_behavior[:200],
                )
                run_store.save_iteration_event(
                    gen_idx=gen_idx,
                    iteration=it,
                    workspace_changed=True,
                    turns_used=edit_sum.turns_used,
                    policy_hash_before=edit_sum.policy_hash_before,
                    policy_hash_after=cand_hash,
                    hypotheses=edit_sum.hypotheses_recorded,
                    evidence_tools=edit_sum.evidence_tools_used,
                    tool_trace=edit_sum.tool_trace,
                    coder_notes=edit_sum.notes,
                    validation_ok=True,
                    validation_error="",
                    dev_mean_primary=p_mean,
                    dev_collapses=sum(
                        1 for r in pilot_runs if r.entropy_collapse_step is not None
                    ),
                    contract_passed=False,
                    contract_score=None,
                    contract_details=fail_f.observed_behavior,
                    contract_error="",
                    auditor_raw_findings=[],
                    auditor_verified_findings=[],
                    auditor_raw_text="",
                )
                pending_findings = [fail_f]
                no_improve += 1
                if no_improve >= plateau_patience:
                    exit_reason = "PLATEAU"
                    break
                continue

            pilot_set = set(pilot_seeds)
            rem_seeds = [s for s in diag_seeds if s not in pilot_set]
            tier2_runs = (
                call_eval_pool(
                    eval_pool,
                    cand_code,
                    rem_seeds,
                    skills=cand_skills,
                    max_steps=max_steps,
                    cohort_id=f"dev_g{gen_idx}_it{it}_{cand_hash[:8]}",
                    store_replay_bytes=True,
                    steps_per_dlvl=steps_per_dlvl,
                    hard_max_steps=hard_max_steps,
                    trace_calls=True,
                )
                if rem_seeds
                else []
            )
            by_seed = {int(r.seed): r for r in (pilot_runs + tier2_runs)}
            diag_runs = [by_seed[s] for s in diag_seeds if s in by_seed]
        else:
            diag_runs = call_eval_pool(
                eval_pool,
                cand_code,
                diag_seeds,
                skills=cand_skills,
                max_steps=max_steps,
                cohort_id=f"dev_g{gen_idx}_it{it}_{cand_hash[:8]}",
                store_replay_bytes=True,
                steps_per_dlvl=steps_per_dlvl,
                hard_max_steps=hard_max_steps,
                trace_calls=True,
            )
            if enable_reg_floor:
                reg_res = reg_floor_mgr.check_candidate(
                    cand_snap,
                    frontier_store=frontier_store,
                    checkpoint_adapter=checkpoint_adapter,
                    harness_factory=harness_factory,
                    role=role,
                )

        all_diag_runs.extend(diag_runs)
        tools.cohort_runs = list(diag_runs)
        tools.register_policy_source(cand_code, cand_skills)
        latest_runs = list(diag_runs)

        c_score: ContractScore = execute_contract(
            contract.contract_code, diag_runs, base_diag_runs
        )

        purify_loc_miss: AuditFinding | None = None
        if mode == "PURIFY":
            cand_sloc = cand_snap.total_sloc
            cut = (
                (inc_sloc - cand_sloc) / float(inc_sloc)
                if inc_sloc > 0
                else (
                    (parent_snap.total_loc - cand_snap.total_loc)
                    / float(max(1, parent_snap.total_loc))
                )
            )
            if cut < float(purify_min_loc_reduction):
                purify_loc_miss = AuditFinding.from_purify_loc_miss(
                    cand_loc=cand_sloc,
                    inc_loc=inc_sloc,
                    min_reduction=purify_min_loc_reduction,
                )

        raw_findings: list[AuditFinding] = []
        verified_findings: list[AuditFinding] = []
        should_aud, _why = (
            ExecutionAuditor.should_audit(
                contract_score=c_score,
                dev_runs=diag_runs,
                base_runs=base_diag_runs,
                purify_loc_miss=purify_loc_miss,
                always_audit_passes=always_audit_passes,
            )
            if enable_llm_auditor
            else (False, "llm_auditor_disabled")
        )
        iter_auditor_raw_text = ""
        if should_aud:
            raw_findings = auditor.audit(
                contract=contract,
                contract_score=c_score,
                dev_runs=diag_runs,
                base_runs=base_diag_runs,
                tools=tools,
            )
            iter_auditor_raw_text = auditor.last_raw_text
            verified_findings = filter_by_execution_witness(
                raw_findings, diag_runs, min_frac=auditor_min_frac
            )

        if reg_res is not None and not reg_res.passed:
            verified_findings.append(
                AuditFinding.from_verification_failure(
                    kind="regression_floor_failure",
                    observed_behavior="Locked regression floor failed: "
                    + "; ".join(reg_res.failures[:4]),
                )
            )

        satisfied_now = False
        if c_score.passed and purify_loc_miss is None and not verified_findings:
            if blind_seeds:
                blind_res = run_blind_verification(
                    cand_snap,
                    eval_pool=eval_pool,
                    blind_seeds=blind_seeds,
                    base_blind_runs=base_blind_runs,
                    gen_idx=gen_idx,
                    iteration=it,
                    max_steps=max_steps,
                    steps_per_dlvl=steps_per_dlvl,
                    hard_max_steps=hard_max_steps,
                )
                if not blind_res.passed:
                    verified_findings.append(
                        AuditFinding.from_verification_failure(
                            kind="blind_verify_failure",
                            observed_behavior=blind_res.reason,
                        )
                    )
            if not verified_findings:
                satisfied_now = True

        dev_mean = (
            float(np.mean([r.primary_metric for r in diag_runs])) if diag_runs else 0.0
        )
        dev_collapses = sum(1 for r in diag_runs if r.entropy_collapse_step is not None)
        ckpt = InnerCheckpoint(
            iteration=it,
            policy=cand_snap,
            policy_hash=cand_hash,
            dev_runs=diag_runs,
            contract_score=c_score,
            mean_primary=dev_mean,
        )
        if reg_res is None or reg_res.passed:
            checkpoints.append(ckpt)

        cand_rank = (
            1 if (c_score.passed and (reg_res is None or reg_res.passed)) else 0,
            c_score.score,
            dev_mean,
        )
        if best_ckpt is None:
            best_ckpt = ckpt
            no_improve = 0
            is_peak = True
        else:
            best_rank = (
                1 if best_ckpt.contract_score.passed else 0,
                best_ckpt.contract_score.score,
                best_ckpt.mean_primary,
            )
            if cand_rank > best_rank:
                best_ckpt = ckpt
                no_improve = 0
                is_peak = True
            else:
                no_improve += 1
                is_peak = False

        if not (is_peak or satisfied_now):
            for dr in diag_runs:
                if dr.action_bytes:
                    run_store.register_ephemeral_run(dr)
        run_store.save_cohort(
            diag_runs,
            cohort_id=f"dev_g{gen_idx}_it{it}_{cand_hash[:8]}",
            generation=gen_idx,
            store_replay_bytes=bool(is_peak or satisfied_now),
        )
        run_store.save_iteration_event(
            gen_idx=gen_idx,
            iteration=it,
            workspace_changed=True,
            turns_used=edit_sum.turns_used,
            policy_hash_before=edit_sum.policy_hash_before,
            policy_hash_after=cand_hash,
            hypotheses=edit_sum.hypotheses_recorded,
            evidence_tools=edit_sum.evidence_tools_used,
            tool_trace=edit_sum.tool_trace,
            coder_notes=edit_sum.notes,
            validation_ok=True,
            validation_error="",
            dev_mean_primary=dev_mean,
            dev_collapses=dev_collapses,
            contract_passed=c_score.passed,
            contract_score=c_score.score,
            contract_details=c_score.details,
            contract_error=c_score.error or "",
            auditor_raw_findings=[
                {
                    "seed": f.seed,
                    "start_step": f.start_step,
                    "end_step": f.end_step,
                    "observed_behavior": f.observed_behavior,
                    "affected_run_fraction": f.affected_run_fraction,
                    "kind": f.kind,
                }
                for f in raw_findings
            ],
            auditor_verified_findings=[
                {
                    "seed": f.seed,
                    "start_step": f.start_step,
                    "end_step": f.end_step,
                    "observed_behavior": f.observed_behavior,
                    "affected_run_fraction": f.affected_run_fraction,
                    "kind": f.kind,
                }
                for f in verified_findings
            ],
            auditor_raw_text=iter_auditor_raw_text,
        )

        if satisfied_now:
            exit_reason = "SATISFIED"
            break

        outcome_tag = (
            "verification_failed"
            if verified_findings
            else (
                "purify_loc_miss"
                if purify_loc_miss is not None
                else ("contract_miss" if not c_score.passed else "evaluated")
            )
        )
        coder.record_attempt_outcome(
            iteration=it,
            policy_hash=cand_hash,
            changed_files=edit_sum.changed_files,
            dev_mean=dev_mean,
            contract_passed=c_score.passed,
            contract_score=c_score.score,
            outcome=outcome_tag,
            notes=c_score.details[:180],
        )

        if verified_findings:
            pending_findings = list(verified_findings)
        elif purify_loc_miss is not None:
            pending_findings = [purify_loc_miss]
        elif not c_score.passed:
            pending_findings = [AuditFinding.from_contract_miss(c_score)]
        else:
            pending_findings = []

        if no_improve >= plateau_patience:
            exit_reason = "PLATEAU"
            break

    return InnerLoopOutcome(
        iterations=iterations_done,
        exit_reason=exit_reason,
        checkpoints=checkpoints,
        best_checkpoint=best_ckpt,
        all_diag_runs=all_diag_runs,
    )
