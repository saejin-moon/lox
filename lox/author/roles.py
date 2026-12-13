"""
LOX 2.5-Role Synthesis Agents, Sandboxed Acceptance Contracts, Mechanical
Differential Diagnosis Gate, and Mechanical Execution Witness Filter
("Hard Code Nothing").
"""

from __future__ import annotations

import ast
import json
import logging
import math
import statistics
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from lox.analytics.unsupervised import (
    HazardCliff,
    TransitionDAG,
    audit_belief_consistency,
    isolate_minimal_window,
)
from lox.author.llm_client import (
    call_llm_api,
    compact_messages_blockwise,
    extract_cached_tokens,
    extract_usage_cost,
    extract_usage_tokens,
    resolve_api_key,
)
from lox.author.parsing import parse_tool_args, safe_as_int
from lox.author.prompts import (
    AUDITOR_SYSTEM_PROMPT,
    AUDITOR_TOOL_SPECS,
    CODER_SYSTEM_PROMPT,
    CODER_TOOL_SPECS,
    STRATEGIST_SYSTEM_PROMPT,
    STRATEGIST_TOOL_SPECS,
)
from lox.author.workspace_tools import WorkspaceTools
from lox.core.records import RunRecord, compute_policy_hash
from lox.engine.archive import ArchivedPolicy
from lox.engine.evalue_gate import GateMode, PolicySnapshot
from lox.env.harness import NetHackHarness
from lox.lang.bundle import extract_json_payload, strip_think_tags
from lox.lang.compiler import (
    _SAFE_STDLIB_MODULES,
    compile_policy_package,
    make_analysis_builtins,
)
from lox.lang.instrument import ExecutionTracer, PolicyInstrumentTransformer
from lox.lang.sandbox import validate_python_code
from lox.lang.validate import ValidationResult
from lox.ui.console import ui

_LOG = logging.getLogger(__name__)

LLMCallable = Callable[
    [list[dict[str, Any]], list[dict[str, Any]], bool, str], dict[str, Any]
]
ExtraToolHandler = Callable[[dict[str, Any]], str]

DEFAULT_CAPABILITY_CONTRACT_CODE = """\
def evaluate_contract(cohort, baseline):
    if not cohort:
        return {"passed": False, "score": -1.0, "details": "empty cohort"}
    c_mean = sum(float(r["primary_metric"]) for r in cohort) / len(cohort)
    b_mean = (
        sum(float(r["primary_metric"]) for r in baseline) / len(baseline)
        if baseline
        else 0.0
    )
    c_exc = sum(
        1
        for r in cohort
        if str(r.get("terminal_reason", "")).startswith(("policy_error", "loop_guard", "exception"))
    )
    delta = c_mean - b_mean
    passed = (c_exc == 0) and (delta > 0.0)
    return {
        "passed": bool(passed),
        "score": float(delta),
        "details": f"mean_primary {b_mean:.3f} -> {c_mean:.3f} (delta={delta:+.3f}, exc={c_exc})",
    }
"""

DEFAULT_PURIFY_CONTRACT_CODE = """\
def evaluate_contract(cohort, baseline):
    if not cohort:
        return {"passed": False, "score": -1.0, "details": "empty cohort"}
    c_mean = sum(float(r["primary_metric"]) for r in cohort) / len(cohort)
    b_mean = (
        sum(float(r["primary_metric"]) for r in baseline) / len(baseline)
        if baseline
        else 0.0
    )
    c_exc = sum(
        1
        for r in cohort
        if str(r.get("terminal_reason", "")).startswith(("policy_error", "loop_guard", "exception"))
    )
    delta = c_mean - b_mean
    passed = (c_exc == 0) and (delta >= -0.05 * max(1.0, abs(b_mean)))
    return {
        "passed": bool(passed),
        "score": float(delta),
        "details": f"purify non-inferiority {b_mean:.3f} -> {c_mean:.3f} (delta={delta:+.3f}, exc={c_exc})",
    }
"""

_WRITE_TOOLS = frozenset({"edit_file", "write_file", "delete_file"})
_EVIDENCE_TOOLS = frozenset(
    {
        "trace_window",
        "isolate_minimal_window",
        "audit_belief_consistency",
        "python_slice_logs",
        "query_runs_sql",
        "inspect_checkpoint",
        "run_counterfactual",
    }
)


class ContractValidationError(ValueError):
    """Raised when a Strategist's acceptance contract fails sandbox or interface checks."""


@dataclass(frozen=True)
class ContractScore:
    """Result of executing a generation's sandboxed `evaluate_contract(cohort, baseline)`."""

    passed: bool
    score: float
    details: str
    error: str | None = None


@dataclass(frozen=True)
class GenerationContract:
    """Output of `ProactiveStrategist.plan(...)` for one generation."""

    strategic_brief: str
    target_cliff_id: str
    contract_code: str
    mode: GateMode = "CAPABILITY"


@dataclass(frozen=True)
class AuditFinding:
    """Structured execution witness or mechanical feedback item for the inner loop."""

    seed: int | None
    start_step: int
    end_step: int
    observed_behavior: str
    affected_run_fraction: float
    kind: str = "execution_witness"

    @classmethod
    def from_validation_error(cls, val: ValidationResult) -> AuditFinding:
        return cls(
            seed=None,
            start_step=0,
            end_step=0,
            observed_behavior=f"Workspace validation failed:\n{val.format_summary()}",
            affected_run_fraction=1.0,
            kind="validation_error",
        )

    @classmethod
    def from_contract_miss(cls, c_score: ContractScore) -> AuditFinding:
        err_part = f" (error: {c_score.error})" if c_score.error is not None else ""
        return cls(
            seed=None,
            start_step=0,
            end_step=0,
            observed_behavior=(
                f"Acceptance contract not yet passed (score={c_score.score:.4f}): "
                f"{c_score.details}{err_part}"
            ),
            affected_run_fraction=1.0,
            kind="contract_miss",
        )

    @classmethod
    def from_purify_loc_miss(
        cls,
        *,
        cand_loc: int,
        inc_loc: int,
        min_reduction: float,
    ) -> AuditFinding:
        safe_inc = max(1, int(inc_loc))
        reduction = 1.0 - (float(cand_loc) / float(safe_inc))
        target_loc = int(safe_inc * (1.0 - float(min_reduction)))
        return cls(
            seed=None,
            start_step=0,
            end_step=0,
            observed_behavior=(
                f"PURIFY LOC reduction target not yet met: {cand_loc} / {safe_inc} LOC "
                f"({reduction:.1%} reduced; need >= {min_reduction:.0%}, i.e. <= {target_loc} LOC). "
                "Continue trimming dead code / redundant branches while maintaining non-inferiority."
            ),
            affected_run_fraction=1.0,
            kind="purify_loc_miss",
        )

    def format_for_prompt(self) -> str:
        if self.kind == "execution_witness" and self.seed is not None:
            return (
                f"- [WITNESS seed={self.seed} steps={self.start_step}..{self.end_step} "
                f"frac={self.affected_run_fraction:.1%}]: {self.observed_behavior}"
            )
        return f"- [{self.kind.upper()}]: {self.observed_behavior}"


@dataclass(frozen=True)
class EditSummary:
    """Outcome of a single `DiagnosticianCoderSession.step(...)` iteration."""

    workspace_changed: bool
    changed_files: list[str] = field(default_factory=list)
    hypotheses_recorded: list[str] = field(default_factory=list)
    evidence_tools_used: list[str] = field(default_factory=list)
    tool_trace: list[dict[str, str]] = field(default_factory=list)
    notes: str = ""
    turns_used: int = 0
    hit_turn_limit: bool = False
    policy_hash_before: str = ""
    policy_hash_after: str = ""


class UsageLedger:
    """Thread-safe per-generation token, cache, and cost accumulator across LLM roles."""

    def __init__(self) -> None:
        self.calls: int = 0
        self.prompt_tokens: int = 0
        self.completion_tokens: int = 0
        self.reasoning_tokens: int = 0
        self.cached_tokens: int = 0
        self.cost_usd: float = 0.0
        self.by_role: dict[str, dict[str, Any]] = {}

    def _record_usage_dict(self, role: str, usage: Any) -> None:
        if not isinstance(usage, dict):
            return
        p_t, c_t, r_t = extract_usage_tokens(usage)
        cached_t = extract_cached_tokens(usage)
        cost = extract_usage_cost(usage)
        cost_f = float(cost) if cost is not None else 0.0

        self.calls += 1
        self.prompt_tokens += p_t
        self.completion_tokens += c_t
        self.reasoning_tokens += r_t
        self.cached_tokens += cached_t
        self.cost_usd += cost_f

        bucket = self.by_role.setdefault(
            str(role),
            {
                "calls": 0,
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "reasoning_tokens": 0,
                "cached_tokens": 0,
                "cost_usd": 0.0,
            },
        )
        bucket["calls"] += 1
        bucket["prompt_tokens"] += p_t
        bucket["completion_tokens"] += c_t
        bucket["reasoning_tokens"] += r_t
        bucket["cached_tokens"] += cached_t
        bucket["cost_usd"] += cost_f

    def record(self, role: str, resp: dict[str, Any]) -> None:
        retry_usages = resp.get("_retry_usages")
        if isinstance(retry_usages, list):
            for ru in retry_usages:
                self._record_usage_dict(role, ru)
        self._record_usage_dict(role, resp.get("_usage"))

    def record_failed_usages(self, role: str, usages: list[dict[str, Any]]) -> None:
        for u in usages:
            self._record_usage_dict(role, u)

    def to_dict(self) -> dict[str, Any]:
        cache_rate = (
            round(self.cached_tokens / self.prompt_tokens, 4)
            if self.prompt_tokens > 0
            else 0.0
        )
        return {
            "calls": self.calls,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "reasoning_tokens": self.reasoning_tokens,
            "cached_tokens": self.cached_tokens,
            "cache_hit_rate": cache_rate,
            "cost_usd": round(self.cost_usd, 6),
            "by_role": self.by_role,
        }


def wrap_llm_with_usage(llm_fn: LLMCallable, ledger: UsageLedger) -> LLMCallable:
    """Wraps an `LLMCallable` to record `_usage` metrics (including retried/failed attempts) cleanly."""

    def _wrapped(
        messages: list[dict[str, Any]],
        tool_specs: list[dict[str, Any]],
        allow_tools: bool,
        agent_role: str,
    ) -> dict[str, Any]:
        try:
            resp = llm_fn(messages, tool_specs, allow_tools, agent_role)
        except Exception as exc:
            failed = getattr(exc, "failed_usages", None)
            if isinstance(failed, list):
                ledger.record_failed_usages(agent_role, failed)
            raise
        ledger.record(agent_role, resp)
        return resp

    return _wrapped


@dataclass(frozen=True)
class InnerCheckpoint:
    """Snapshot of a validated inner-loop candidate evaluated on full-horizon dev seeds."""

    iteration: int
    policy: PolicySnapshot
    policy_hash: str
    dev_runs: list[RunRecord]
    contract_score: ContractScore
    mean_primary: float


@dataclass(frozen=True)
class LLMConfig:
    """Configuration for live LLM role execution via `lox.author.llm_client.call_llm_api`."""

    provider: str = "openrouter"
    model: str = "z-ai/glm-5.3-flash:nitro"
    api_key: str | None = None
    base_url: str | None = None
    max_tokens: int = 32768
    reasoning_effort: str = "medium"
    routing: str = ""

    def make_caller(self) -> LLMCallable:
        key = resolve_api_key(self.provider, self.api_key)

        def _call(
            messages: list[dict[str, Any]],
            tool_specs: list[dict[str, Any]],
            allow_tools: bool,
            agent_role: str,
        ) -> dict[str, Any]:
            return call_llm_api(
                provider=self.provider,
                model=self.model,
                api_key=key,
                base_url=self.base_url,
                max_tokens=self.max_tokens,
                reasoning_effort=self.reasoning_effort,
                routing=self.routing,
                agent_role=agent_role,
                messages=messages,
                allow_tools=allow_tools,
                tool_specs=tool_specs or None,
            )

        return _call


# ---------------------------------------------------------------------------
# Sandboxed Contract Validation & Execution
# ---------------------------------------------------------------------------


def _compile_contract_callable(
    contract_code: str, max_loop_ticks: int = 100_000
) -> Callable[[list[dict[str, Any]], list[dict[str, Any]]], Any]:
    src = str(contract_code or "").strip()
    if not src:
        raise ContractValidationError("Empty `contract_code`.")
    try:
        tree = validate_python_code(
            src,
            filename="<contract>",
            extra_allowed_imports=frozenset({"json", "statistics"}),
        )
    except Exception as exc:
        raise ContractValidationError(
            f"Contract failed AST sandbox validation: {type(exc).__name__}: {exc}"
        ) from exc

    tree = PolicyInstrumentTransformer(is_macro_module=False).visit(tree)
    ast.fix_missing_locations(tree)
    code_obj = compile(tree, filename="<contract>", mode="exec")

    tracer = ExecutionTracer(max_loop_ticks=max_loop_ticks)
    ns: dict[str, Any] = {
        "__builtins__": make_analysis_builtins(),
        "__name__": "lox_contract",
        "_lox_tracer": tracer.make_proxy(),
        "math": _SAFE_STDLIB_MODULES["math"],
        "collections": _SAFE_STDLIB_MODULES["collections"],
        "itertools": _SAFE_STDLIB_MODULES["itertools"],
        "functools": _SAFE_STDLIB_MODULES["functools"],
        "re": _SAFE_STDLIB_MODULES["re"],
        "np": _SAFE_STDLIB_MODULES["np"],
        "numpy": _SAFE_STDLIB_MODULES["numpy"],
        "statistics": statistics,
        "json": json,
    }
    try:
        exec(code_obj, ns)
    except Exception as exc:
        raise ContractValidationError(
            f"Contract module exec failed: {type(exc).__name__}: {exc}"
        ) from exc

    fn = ns.get("evaluate_contract")
    if not callable(fn):
        raise ContractValidationError(
            "`contract_code` must define callable `evaluate_contract(cohort, baseline)`."
        )
    return fn


def _coerce_contract_result(raw: Any) -> ContractScore:
    if not isinstance(raw, dict):
        raise ContractValidationError(
            f"`evaluate_contract` must return a dict, got {type(raw).__name__}."
        )
    if "passed" not in raw or "score" not in raw:
        raise ContractValidationError(
            "`evaluate_contract` return dict must contain keys `'passed'` and `'score'`."
        )
    passed_val = raw["passed"]
    if not isinstance(passed_val, bool):
        raise ContractValidationError(
            f"`passed` must be bool, got {type(passed_val).__name__}."
        )
    score_raw = raw["score"]
    if isinstance(score_raw, bool) or score_raw is None:
        raise ContractValidationError(
            f"`score` must be a finite number, got {score_raw!r}."
        )
    try:
        score_f = float(score_raw)
    except (TypeError, ValueError) as exc:
        raise ContractValidationError(f"`score` is not numeric: {score_raw!r}") from exc
    if not math.isfinite(score_f):
        raise ContractValidationError(f"`score` must be finite, got {score_f!r}.")
    details_raw = raw.get("details")
    details = str(details_raw) if details_raw is not None else ""
    return ContractScore(passed=passed_val, score=score_f, details=details)


def validate_contract_callable(
    contract_code: str,
    sample_runs: list[RunRecord],
    max_loop_ticks: int = 100_000,
) -> ContractScore:
    """
    Fail-fast validation of a Strategist's `contract_code`: compiles inside the LOX
    AST sandbox, runs on `sample_runs` vs `sample_runs`, and checks the return schema.
    """
    fn = _compile_contract_callable(contract_code, max_loop_ticks=max_loop_ticks)
    sample_dicts = [r.to_summary_dict() for r in sample_runs]
    try:
        raw = fn(sample_dicts, sample_dicts)
    except Exception as exc:
        raise ContractValidationError(
            f"`evaluate_contract` raised during validation: {type(exc).__name__}: {exc}"
        ) from exc
    return _coerce_contract_result(raw)


def execute_contract(
    contract_code: str,
    cohort: list[RunRecord],
    baseline: list[RunRecord],
    max_loop_ticks: int = 100_000,
) -> ContractScore:
    """
    Executes `evaluate_contract(cohort, baseline)` in the LOX sandbox.
    Never silently passes on runtime exceptions.
    """
    try:
        fn = _compile_contract_callable(contract_code, max_loop_ticks=max_loop_ticks)
        c_dicts = [r.to_summary_dict() for r in cohort]
        b_dicts = [r.to_summary_dict() for r in baseline]
        raw = fn(c_dicts, b_dicts)
        return _coerce_contract_result(raw)
    except Exception as exc:
        _LOG.warning("execute_contract failed: %s: %s", type(exc).__name__, exc)
        return ContractScore(
            passed=False,
            score=-1e9,
            details="Contract execution failed.",
            error=f"{type(exc).__name__}: {exc}",
        )


# ---------------------------------------------------------------------------
# Mechanical Execution Witness Filter (0.5 Auditor Anti-Bloat Guard)
# ---------------------------------------------------------------------------


def filter_by_execution_witness(
    raw_findings: list[AuditFinding],
    dev_runs: list[RunRecord],
    min_frac: float = 0.05,
) -> list[AuditFinding]:
    """
    Mechanically strips static-only complaints, hallucinated seeds, out-of-range step
    windows, and low-incidence (`< min_frac`) findings.
    """
    run_by_seed: dict[int, RunRecord] = {int(r.seed): r for r in dev_runs}
    verified: list[AuditFinding] = []
    seen_keys: set[tuple[int, int, int, str]] = set()

    for f in raw_findings:
        if f.seed is None or isinstance(f.seed, bool):
            continue
        seed_i = int(f.seed)
        run = run_by_seed.get(seed_i)
        if run is None:
            continue
        total_steps = int(run.steps)
        if total_steps <= 0:
            continue
        if f.start_step < 0 or f.end_step < f.start_step or f.end_step >= total_steps:
            continue
        behavior = str(f.observed_behavior or "").strip()
        if not behavior:
            continue
        frac = float(f.affected_run_fraction)
        if not math.isfinite(frac) or frac < float(min_frac) or frac > 1.0:
            continue
        dedup_key = (seed_i, int(f.start_step), int(f.end_step), behavior[:80].lower())
        if dedup_key in seen_keys:
            continue
        seen_keys.add(dedup_key)
        verified.append(
            AuditFinding(
                seed=seed_i,
                start_step=int(f.start_step),
                end_step=int(f.end_step),
                observed_behavior=behavior,
                affected_run_fraction=frac,
                kind="execution_witness",
            )
        )
    return verified


# ---------------------------------------------------------------------------
# Shared Formatting & Tool Dispatch Helpers
# ---------------------------------------------------------------------------


def _is_exc_terminal(term: str) -> bool:
    return str(term or "").startswith(("policy_error", "loop_guard", "exception"))


def _format_cohort_telemetry_summary(runs: list[RunRecord]) -> str:
    """
    Domain-agnostic aggregate telemetry rollup for the Strategist:
    - Top aggregate action frequencies across all runs (`action_hist`)
    - Terminal reason breakdown
    - Quantiles (`p10 / p50 / p90 / max`) of `primary_metric`, `steps`, and numeric `aux_metrics`
    """
    if not runs:
        return "(no runs)"

    n = len(runs)
    lines: list[str] = []

    # 1. Aggregate action distribution across the cohort
    action_totals: dict[str, int] = {}
    action_run_presence: dict[str, int] = {}
    for r in runs:
        for k, v in (r.action_hist or {}).items():
            if v is None or isinstance(v, bool):
                continue
            try:
                cnt = int(v)
            except (TypeError, ValueError):
                continue
            if cnt <= 0:
                continue
            key_s = str(k)
            action_totals[key_s] = action_totals.get(key_s, 0) + cnt
            action_run_presence[key_s] = action_run_presence.get(key_s, 0) + 1

    total_actions = sum(action_totals.values())
    if total_actions > 0:
        top_actions = sorted(action_totals.items(), key=lambda kv: (-kv[1], kv[0]))[:12]
        act_parts = [
            f"{k}:{cnt}({100.0 * cnt / total_actions:.1f}%, {action_run_presence.get(k, 0)}/{n} runs)"
            for k, cnt in top_actions
        ]
        lines.append(
            f"Actions (unique={len(action_totals)}, total={total_actions}): "
            + ", ".join(act_parts)
        )
    else:
        lines.append("Actions: (none recorded)")

    # 2. Terminal reason distribution
    reason_counts: dict[str, int] = {}
    for r in runs:
        tr = str(r.terminal_reason if r.terminal_reason is not None else "unknown")
        reason_counts[tr] = reason_counts.get(tr, 0) + 1
    top_reasons = sorted(reason_counts.items(), key=lambda kv: (-kv[1], kv[0]))[:5]
    lines.append(
        "Terminals: "
        + ", ".join(f"{k}={cnt}({100.0 * cnt / n:.0f}%)" for k, cnt in top_reasons)
    )

    # 3. Quantiles across numeric aux_metrics (sorted, strictly domain-agnostic)
    aux_buckets: dict[str, list[float]] = {}
    for r in runs:
        for k, v in (r.aux_metrics or {}).items():
            if v is None or isinstance(v, bool):
                continue
            try:
                fv = float(v)
            except (TypeError, ValueError):
                continue
            if math.isfinite(fv):
                aux_buckets.setdefault(str(k), []).append(fv)

    if aux_buckets:
        q_parts: list[str] = []
        for k in sorted(aux_buckets.keys())[:12]:
            arr = np.asarray(aux_buckets[k], dtype=np.float64)
            p10, p50, p90 = np.percentile(arr, [10, 50, 90])
            vmax = float(np.max(arr))
            q_parts.append(
                f"{k}[p10={p10:.1f}, p50={p50:.1f}, p90={p90:.1f}, max={vmax:.1f}]"
            )
        lines.append("Aux quantiles: " + " | ".join(q_parts))

    # 4. Top death causes & terminal messages across runs
    cause_counts: dict[str, int] = {}
    msg_counts: dict[str, int] = {}
    for r in runs:
        ps = r.penultimate_state or {}
        d_cause = str(ps.get("death_cause") or "").strip()
        if d_cause:
            short_c = d_cause.replace("\n", " ").replace("|", "/")[:75]
            cause_counts[short_c] = cause_counts.get(short_c, 0) + 1
        t_msg = str(ps.get("terminal_message") or ps.get("message") or "").strip()
        if t_msg:
            short = t_msg.replace("\n", " ").replace("|", "/")[:75]
            msg_counts[short] = msg_counts.get(short, 0) + 1
    if cause_counts:
        top_causes = sorted(cause_counts.items(), key=lambda kv: (-kv[1], kv[0]))[:5]
        lines.append(
            "Top death causes: " + " | ".join(f"{cnt}x {c!r}" for c, cnt in top_causes)
        )
    if msg_counts:
        top_msgs = sorted(msg_counts.items(), key=lambda kv: (-kv[1], kv[0]))[:5]
        lines.append(
            "Top terminal msgs: " + " | ".join(f"{cnt}x {m!r}" for m, cnt in top_msgs)
        )

    return "\n".join(lines)


def _format_paired_delta_summary(
    dev_runs: list[RunRecord], base_runs: list[RunRecord] | None
) -> str:
    """Renders exact seed-paired primary & step deltas between candidate `dev_runs` and `base_runs`."""
    if not dev_runs or not base_runs:
        return ""
    base_by_seed = {int(r.seed): r for r in base_runs}
    paired: list[tuple[int, float, float, int, int]] = []
    for r in dev_runs:
        b = base_by_seed.get(int(r.seed))
        if b is None:
            continue
        paired.append(
            (
                int(r.seed),
                float(r.primary_metric),
                float(b.primary_metric),
                int(r.steps),
                int(b.steps),
            )
        )
    if not paired:
        return ""
    wins = sum(1 for _, cp, bp, _, _ in paired if cp > bp + 1e-9)
    losses = sum(1 for _, cp, bp, _, _ in paired if cp < bp - 1e-9)
    ties = len(paired) - wins - losses
    mean_dp = float(np.mean([cp - bp for _, cp, bp, _, _ in paired]))
    mean_ds = float(np.mean([cs - bs for _, _, _, cs, bs in paired]))
    improved = sorted(
        [(s, cp - bp, bp, cp) for s, cp, bp, _, _ in paired if cp > bp + 1e-9],
        key=lambda x: (-x[1], x[0]),
    )[:4]
    regressed = sorted(
        [(s, cp - bp, bp, cp) for s, cp, bp, _, _ in paired if cp < bp - 1e-9],
        key=lambda x: (x[1], x[0]),
    )[:4]
    parts = [
        f"Paired vs baseline (n={len(paired)}): {wins}W/{losses}L/{ties}T | "
        f"mean_delta_primary={mean_dp:+.3f} | mean_delta_steps={mean_ds:+.1f}"
    ]
    if improved:
        parts.append(
            "  Improved seeds: "
            + ", ".join(f"s{s}({bp:.0f}->{cp:.0f})" for s, _, bp, cp in improved)
        )
    if regressed:
        parts.append(
            "  Regressed seeds: "
            + ", ".join(f"s{s}({bp:.0f}->{cp:.0f})" for s, _, bp, cp in regressed)
        )
    return "\n".join(parts)


def _format_cohort_table(
    runs: list[RunRecord], worst_k: int = 8, best_k: int = 2
) -> str:
    """
    Emits a compact 1-line cohort rollup + failure-first sample (worst `worst_k` runs
    with exceptions/collapses prioritized + top `best_k` runs) to cut table tokens
    by 35-50% while surfacing actual failures upfront.
    """
    if not runs:
        return "(no runs)"
    primaries = [float(r.primary_metric) for r in runs]
    mean_p = float(np.mean(primaries))
    p50_p = float(np.percentile(primaries, 50))
    p90_p = float(np.percentile(primaries, 90))
    exc_cnt = sum(1 for r in runs if _is_exc_terminal(r.terminal_reason))
    col_cnt = sum(1 for r in runs if r.entropy_collapse_step is not None)
    term_counts: dict[str, int] = {}
    for r in runs:
        k = str(r.terminal_reason or "unknown")
        term_counts[k] = term_counts.get(k, 0) + 1
    term_s = ", ".join(
        f"{k}:{v}"
        for k, v in sorted(term_counts.items(), key=lambda kv: (-kv[1], kv[0]))[:5]
    )
    rollup = (
        f"n={len(runs)} | primary mean={mean_p:.3f} p50={p50_p:.2f} p90={p90_p:.2f} "
        f"| exc={exc_cnt} collapses={col_cnt} | terms=[{term_s}]"
    )

    cap = max(1, int(worst_k)) + max(0, int(best_k))
    if len(runs) <= cap:
        selected = sorted(
            runs,
            key=lambda r: (
                0 if _is_exc_terminal(r.terminal_reason) else 1,
                0 if r.entropy_collapse_step is not None else 1,
                r.primary_metric,
                r.seed,
            ),
        )
    else:
        ordered = sorted(
            runs,
            key=lambda r: (
                0 if _is_exc_terminal(r.terminal_reason) else 1,
                0 if r.entropy_collapse_step is not None else 1,
                r.primary_metric,
                r.seed,
            ),
        )
        worst_part = ordered[: max(1, int(worst_k))]
        seen_ids = {r.run_id for r in worst_part}
        best_part = [
            r
            for r in sorted(runs, key=lambda x: (-x.primary_metric, x.seed))
            if r.run_id not in seen_ids
        ][: max(0, int(best_k))]
        selected = worst_part + best_part

    lines = [
        rollup,
        "run_id|seed|primary|steps|terminal|collapse",
    ]
    for r in selected:
        col_s = (
            str(r.entropy_collapse_step) if r.entropy_collapse_step is not None else "-"
        )
        lines.append(
            f"{r.run_id}|{r.seed}|{r.primary_metric:.2f}|{r.steps}|{r.terminal_reason}|{col_s}"
        )
    if len(runs) > len(selected):
        lines.append(
            f"... ({len(runs) - len(selected)} more runs; full cohort in `runs` via python_slice_logs)"
        )
    return "\n".join(lines)


def _build_assistant_message(resp: dict[str, Any]) -> dict[str, Any]:
    """
    Constructs an assistant message preserving interleaved-thinking fields
    (`reasoning_content` / `reasoning_details`) for active tool-call blocks on
    GLM-5 / DeepSeek / OpenRouter (stripped automatically on block compaction).
    """
    msg: dict[str, Any] = {
        "role": "assistant",
        "content": str(resp.get("content") or ""),
    }
    tcs = resp.get("tool_calls") or []
    if tcs:
        msg["tool_calls"] = tcs
    if resp.get("reasoning_content"):
        msg["reasoning_content"] = resp["reasoning_content"]
    if resp.get("reasoning_details"):
        msg["reasoning_details"] = resp["reasoning_details"]
    return msg


def _parse_audit_findings(raw_list: Any) -> list[AuditFinding]:
    if not isinstance(raw_list, list):
        return []
    out_findings: list[AuditFinding] = []
    for item in raw_list:
        if not isinstance(item, dict):
            continue
        raw_seed = item.get("seed")
        seed_val: int | None = None
        if raw_seed is not None and not isinstance(raw_seed, bool):
            try:
                seed_val = int(raw_seed)
            except (TypeError, ValueError):
                seed_val = None
        raw_frac = item.get("affected_run_fraction")
        try:
            frac_val = (
                float(raw_frac)
                if raw_frac is not None and not isinstance(raw_frac, bool)
                else 0.0
            )
        except (TypeError, ValueError):
            frac_val = 0.0
        out_findings.append(
            AuditFinding(
                seed=seed_val,
                start_step=safe_as_int(item.get("start_step"), -1),
                end_step=safe_as_int(item.get("end_step"), -1),
                observed_behavior=str(item.get("observed_behavior") or "").strip(),
                affected_run_fraction=frac_val,
                kind="execution_witness",
            )
        )
    return out_findings


def _find_run_in_lists(
    run_id: str, tools: WorkspaceTools, extra_runs: list[RunRecord] | None = None
) -> RunRecord | None:
    rec = tools.run_store.get_run(run_id)
    if rec is not None:
        return rec
    for r in extra_runs or []:
        if r.run_id == run_id:
            return r
    for r in tools.cohort_runs:
        if r.run_id == run_id:
            return r
    return None


def _fmt_tool_args_for_log(t_name: str, t_args: dict[str, Any]) -> str:
    if not isinstance(t_args, dict) or not t_args:
        return ""
    if t_name in ("read_file", "edit_file", "write_file", "delete_file"):
        p = str(t_args.get("path") or "")
        if t_name == "read_file" and (
            t_args.get("start_line") is not None or t_args.get("end_line") is not None
        ):
            return f"{p}:{t_args.get('start_line', 1)}-{t_args.get('end_line', 600)}"
        return p
    if t_name == "trace_window":
        return f"{t_args.get('run_id', '')}@{t_args.get('start_step', 0)}..{t_args.get('end_step', 40)}"
    if t_name == "record_hypotheses":
        hs = t_args.get("hypotheses")
        cnt = len(hs) if isinstance(hs, list) else 0
        return f"{cnt} hypotheses"
    if t_name in ("query_wiki", "read_wiki_article", "query_real_experts", "grep_code"):
        q = str(
            t_args.get("title") or t_args.get("query") or t_args.get("pattern") or ""
        )
        sec = str(t_args.get("section") or "")
        return f"{q}#{sec}" if sec else q
    if t_name == "inspect_checkpoint":
        return str(t_args.get("ckpt_id") or "")
    if t_name == "run_counterfactual":
        cids = t_args.get("ckpt_ids")
        if isinstance(cids, list) and cids:
            return f"ckpts={len(cids)} h={t_args.get('horizon_steps', 500)}"
        return f"n={t_args.get('n_samples', 12)} cluster={t_args.get('hazard_cluster_id', '*')}"
    if t_name == "query_runs_sql":
        return str(t_args.get("sql") or "")
    if t_name == "python_slice_logs":
        first_ln = str(t_args.get("code") or "").strip().splitlines()
        return first_ln[0] if first_ln else ""
    if t_name == "submit_contract":
        return f"cliff={t_args.get('target_cliff_id', '')!r}"
    if t_name == "submit_audit":
        f_list = t_args.get("findings")
        return f"findings={len(f_list) if isinstance(f_list, list) else '?'}"
    return ", ".join(f"{k}={v}" for k, v in list(t_args.items())[:3])


def _fmt_tool_result_for_log(out: Any) -> str:
    txt = str(out or "").strip()
    if not txt:
        return "(empty)"
    first_ln = txt.splitlines()[0].strip()
    return first_ln[:80]


def _dispatch_read_tool(
    name: str,
    args: dict[str, Any],
    tools: WorkspaceTools,
    active_runs: list[RunRecord],
) -> str:
    if name == "list_files":
        return json.dumps(tools.list_files())
    if name == "read_file":
        return tools.read_file(
            path=str(args.get("path", "")),
            start_line=safe_as_int(args.get("start_line"), 1),
            end_line=safe_as_int(args.get("end_line"), 600),
        )
    if name == "grep_code":
        hits = tools.grep_code(str(args.get("pattern", "")))
        return "\n".join(hits) if hits else "(no matches)"
    if name == "trace_window":
        inc_raw = args.get("include_policy_fn")
        include_fn = True if inc_raw is None else bool(inc_raw)
        return tools.trace_window(
            run_id=str(args.get("run_id", "")),
            start_step=safe_as_int(args.get("start_step"), 0),
            end_step=safe_as_int(args.get("end_step"), 40),
            include_policy_fn=include_fn,
        )
    if name == "isolate_minimal_window":
        rid = str(args.get("run_id", ""))
        rec = _find_run_in_lists(rid, tools, active_runs)
        if rec is None:
            return f"Error: run `{rid}` not found."
        w_sz = max(10, min(80, safe_as_int(args.get("window_size"), 40)))
        harness = NetHackHarness(role=tools.role, max_steps=max(rec.steps + 64, 1000))
        try:
            s0, s1 = isolate_minimal_window(
                rec, harness=harness, window_radius=w_sz // 2, max_window=w_sz
            )
        finally:
            harness.close()
        return json.dumps({"run_id": rid, "start_step": s0, "end_step": s1})
    if name == "audit_belief_consistency":
        rid = str(args.get("run_id", ""))
        rec = _find_run_in_lists(rid, tools, active_runs)
        if rec is None:
            return f"Error: run `{rid}` not found."
        pol_code, skills = tools._policy_registry.get(rec.policy_hash, ("", {}))
        if not pol_code:
            pol_code, skills = tools.snapshot_workspace()
        policy_callable: Any = lambda _st: None  # noqa: E731
        if pol_code.strip():
            try:
                compiled = compile_policy_package(pol_code, "", skills=skills)
                runner = compiled.create_runner()

                class _RunnerPolicyAdapter:
                    def __call__(self, st: Any) -> Any:
                        act, _ = runner.next_action(st)
                        return act

                adapter_obj: Any = _RunnerPolicyAdapter()
                probe_attr = getattr(runner.instance, "belief_probe", None)
                if callable(probe_attr):
                    setattr(adapter_obj, "belief_probe", probe_attr)
                policy_callable = adapter_obj
            except Exception as exc:
                _LOG.warning("audit_belief_consistency compile fallback: %s", exc)
        harness = NetHackHarness(role=tools.role, max_steps=max(rec.steps + 64, 1000))
        try:
            metrics = audit_belief_consistency(
                policy_fn=policy_callable,
                run=rec,
                harness=harness,
                lookahead_k=5,
                max_samples=16,
            )
        finally:
            harness.close()
        return json.dumps({"run_id": rid, **metrics})
    if name == "query_runs_sql":
        return tools.query_runs_sql(str(args.get("sql", "")))
    if name == "python_slice_logs":
        return tools.python_slice_logs(str(args.get("code", "")), runs=active_runs)
    if name == "query_wiki":
        return tools.query_wiki(
            query=str(args.get("query", "")),
            k=max(1, min(10, safe_as_int(args.get("k"), 5))),
        )
    if name == "read_wiki_article":
        return tools.read_wiki_article(
            title=str(args.get("title", "")),
            section=str(args.get("section", "")),
            offset=safe_as_int(args.get("offset"), 0),
            max_chars=safe_as_int(args.get("max_chars"), 8000),
        )
    if name == "query_real_experts":
        return tools.query_real_experts(
            query=str(args.get("query", "")),
            limit=max(1, min(30, safe_as_int(args.get("limit"), 10))),
        )
    return f"Error: unknown read-only tool `{name}`."


def _parse_json_object(content: str) -> dict[str, Any] | None:
    cleaned = strip_think_tags(str(content or "")).strip()
    if not cleaned:
        return None
    try:
        direct = json.loads(cleaned)
        if isinstance(direct, dict):
            return direct
    except Exception:
        pass
    extracted = extract_json_payload(cleaned)
    if isinstance(extracted, dict):
        return extracted
    return None


# ---------------------------------------------------------------------------
# Role 1: ProactiveStrategist (1 call per generation)
# ---------------------------------------------------------------------------


class ProactiveStrategist:
    """Inspects unsupervised cohort telemetry once per generation and emits a `GenerationContract`."""

    def __init__(self, llm_fn: LLMCallable, max_turns: int = 8) -> None:
        self.llm_fn = llm_fn
        self.max_turns = max(1, int(max_turns))

    def plan(
        self,
        *,
        mode: GateMode,
        parent_policy: ArchivedPolicy,
        hazard_cliffs: list[HazardCliff],
        transition_dag: TransitionDAG,
        tools: WorkspaceTools,
        base_runs: list[RunRecord],
        frontier_summary: str = "",
        recent_history: str = "",
        archive_summary: str = "",
        track: str = "COLD",
        gens_since_promotion: int = 0,
        schema_md: str = "",
        extra_tool_specs: list[dict[str, Any]] | None = None,
        extra_tool_handlers: dict[str, ExtraToolHandler] | None = None,
        base_dev_runs: list[RunRecord] | None = None,
    ) -> GenerationContract:
        cliff_block = (
            "\n".join(f"- {c.format_summary()}" for c in hazard_cliffs)
            if hazard_cliffs
            else "(no hazard cliffs detected)"
        )
        mean_p = (
            float(np.mean([r.primary_metric for r in base_runs])) if base_runs else 0.0
        )
        files_s = ", ".join(tools.list_files()) or "policy.py"
        ws_outline = tools.describe_workspace(
            include_symbols=True, inline_max_total_loc=180
        )
        frontier_sec = (
            f"\n### Frontier Summary\n{frontier_summary}\n"
            if frontier_summary.strip()
            else ""
        )
        history_sec = (
            f"\n### Recent Campaign History\n{recent_history}\n"
            if recent_history.strip()
            else ""
        )
        archive_sec = (
            f"\n### Archive State\n{archive_summary}\n"
            if archive_summary.strip()
            else ""
        )
        schema_sec = f"\n{schema_md}\n" if schema_md.strip() else ""

        user_prompt = (
            f"Generation Mode: **{mode}** | Track: **{track}** (gens_since_promotion={int(gens_since_promotion)})\n"
            f"Parent Policy: hash=`{parent_policy.policy_hash[:12]}` | "
            f"total_loc={parent_policy.total_loc} | baseline_mean_primary={mean_p:.3f} | "
            f"files=[{files_s}]\n"
            f"{archive_sec}"
            f"{history_sec}\n"
            f"### Workspace Outline\n{ws_outline}\n\n"
            f"### Unsupervised Hazard Cliffs\n{cliff_block}\n\n"
            f"{transition_dag.format_summary()}\n"
            f"{frontier_sec}\n"
            f"### Cohort Telemetry Summary\n"
            f"{_format_cohort_telemetry_summary(base_runs)}\n\n"
            f"### Baseline Cohort\n"
            f"{_format_cohort_table(base_runs, worst_k=8, best_k=2)}\n"
            f"{schema_sec}\n"
            "Batch any needed `read_file`/`trace_window` inspection calls in Turn 1, "
            "then call `submit_contract` (or emit JSON `{strategic_brief, target_cliff_id, contract_code}`)."
        )

        messages: list[dict[str, Any]] = [
            {"role": "system", "content": STRATEGIST_SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ]

        tool_specs = list(STRATEGIST_TOOL_SPECS)
        if extra_tool_specs:
            existing_names = {
                str((t.get("function") or {}).get("name") or "") for t in tool_specs
            }
            for spec in extra_tool_specs:
                nm = str((spec.get("function") or {}).get("name") or "")
                if nm and nm not in existing_names:
                    tool_specs.append(spec)
                    existing_names.add(nm)
        extra_map = dict(extra_tool_handlers or {})
        val_sample = list(base_dev_runs) if base_dev_runs is not None else base_runs

        fallback_code = (
            DEFAULT_PURIFY_CONTRACT_CODE
            if mode == "PURIFY"
            else DEFAULT_CAPABILITY_CONTRACT_CODE
        )
        default_cliff = hazard_cliffs[0].cluster_id if hazard_cliffs else ""
        prev_compact = 0
        t_strat_start = time.monotonic()
        ui.phase(
            "STRAT",
            f"planning {mode} contract │ cliffs={len(hazard_cliffs)} baseline={mean_p:.3f} (max_turns={self.max_turns})",
            ui.MAGENTA,
        )

        def _validate_submitted_contract(code_str: str) -> None:
            res = validate_contract_callable(code_str, val_sample)
            if mode == "CAPABILITY" and val_sample and res.passed:
                raise ContractValidationError(
                    "CAPABILITY contract already returns `passed=True` on unchanged baseline "
                    f"({res.details}). Tighten `passed` so unchanged baseline evaluates to `False`."
                )

        for turn in range(self.max_turns + 1):
            allow_tools = True
            msg_view, prev_compact = compact_messages_blockwise(
                messages, prev_compact_asst_idx=prev_compact
            )
            resp = self.llm_fn(
                msg_view, tool_specs, allow_tools, "proactive_strategist"
            )
            messages.append(_build_assistant_message(resp))
            tool_calls = resp.get("tool_calls") or []
            if tool_calls and allow_tools:
                for tc in tool_calls:
                    fn_obj = tc.get("function") or {}
                    t_name = str(fn_obj.get("name") or "")
                    t_args, err = parse_tool_args(fn_obj.get("arguments"))
                    t_tc0 = time.monotonic()
                    if err is not None:
                        out = err
                    elif t_name == "submit_contract":
                        brief = str(t_args.get("strategic_brief") or "").strip()
                        cliff_id = str(
                            t_args.get("target_cliff_id") or default_cliff
                        ).strip()
                        code = str(t_args.get("contract_code") or "").strip()
                        try:
                            _validate_submitted_contract(code)
                            eff_brief = (
                                brief
                                or f"Improve cohort performance in {mode} mode targeting cliff `{cliff_id}`."
                            )
                            elapsed_ms = (time.monotonic() - t_tc0) * 1000.0
                            ui.tool_call(
                                turn + 1,
                                t_name,
                                _fmt_tool_args_for_log(t_name, t_args),
                                "contract validated",
                                elapsed_ms,
                                agent_role="strategist",
                            )
                            ui.success(
                                f"target={cliff_id or '-'} │ {eff_brief[:110]} "
                                f"({time.monotonic() - t_strat_start:.1f}s, {turn + 1}t)",
                                tag="STRAT",
                            )
                            return GenerationContract(
                                strategic_brief=eff_brief,
                                target_cliff_id=cliff_id,
                                contract_code=code,
                                mode=mode,
                            )
                        except ContractValidationError as exc:
                            _LOG.warning(
                                "Strategist submit_contract invalid on turn %d: %s",
                                turn,
                                exc,
                            )
                            ui.warn(
                                f"[STRAT T{turn + 1}] contract invalid: {str(exc).splitlines()[0][:120]}"
                            )
                            out = (
                                f"CONTRACT_VALIDATION_ERROR: {exc}\n"
                                "Fix `contract_code` and call `submit_contract` again."
                            )
                    elif t_name in extra_map:
                        out = extra_map[t_name](t_args)
                    else:
                        out = _dispatch_read_tool(t_name, t_args, tools, base_runs)
                    ui.tool_call(
                        turn + 1,
                        t_name,
                        _fmt_tool_args_for_log(t_name, t_args),
                        _fmt_tool_result_for_log(out),
                        (time.monotonic() - t_tc0) * 1000.0,
                        agent_role="strategist",
                    )
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": str(tc.get("id") or f"strat_{turn}"),
                            "name": t_name,
                            "content": str(out),
                        }
                    )
                if self.max_turns >= 2 and turn == (self.max_turns - 1):
                    messages.append(
                        {
                            "role": "user",
                            "content": (
                                "Final turn: call `submit_contract(strategic_brief, "
                                "target_cliff_id, contract_code)` now."
                            ),
                        }
                    )
                continue

            parsed = _parse_json_object(str(resp.get("content") or ""))
            if parsed is None:
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            "Call `submit_contract(strategic_brief, target_cliff_id, contract_code)` "
                            "or emit JSON with those exact keys."
                        ),
                    }
                )
                continue

            brief = str(parsed.get("strategic_brief") or "").strip()
            cliff_id = str(parsed.get("target_cliff_id") or default_cliff).strip()
            code = str(parsed.get("contract_code") or "").strip()
            try:
                _validate_submitted_contract(code)
            except ContractValidationError as exc:
                _LOG.warning("Strategist contract invalid on turn %d: %s", turn, exc)
                if turn < self.max_turns:
                    messages.append(
                        {
                            "role": "user",
                            "content": (
                                f"Your `contract_code` failed validation: {exc}\n"
                                "Fix `contract_code` and resubmit via `submit_contract`."
                            ),
                        }
                    )
                    continue
                code = fallback_code

            return GenerationContract(
                strategic_brief=brief
                or f"Improve cohort performance in {mode} mode targeting cliff `{cliff_id}`.",
                target_cliff_id=cliff_id,
                contract_code=code,
                mode=mode,
            )

        _LOG.warning(
            "ProactiveStrategist exhausted turns without valid contract; using fallback."
        )
        return GenerationContract(
            strategic_brief=f"Fallback {mode} contract targeting cliff `{default_cliff}`.",
            target_cliff_id=default_cliff,
            contract_code=fallback_code,
            mode=mode,
        )


# ---------------------------------------------------------------------------
# Role 2: DiagnosticianCoderSession (Continuous Inner Loop + Differential Gate)
# ---------------------------------------------------------------------------


class DiagnosticianCoderSession:
    """
    Bounded per-attempt workspace agent owning root-cause diagnosis and cross-module
    refactoring. Mechanically enforces the differential diagnosis gate on initial
    diagnosis / new execution witnesses, and **fully resets conversation messages**
    at each iteration boundary with a compact rolling Attempt Ledger (O(1) prompt size).
    """

    def __init__(
        self,
        contract: GenerationContract,
        base_runs: list[RunRecord],
        llm_fn: LLMCallable,
        max_turns_per_step: int = 8,
        *,
        recent_history: str = "",
        archive_summary: str = "",
        frontier_summary: str = "",
        schema_md: str = "",
    ) -> None:
        self.contract = contract
        self.base_runs = list(base_runs)
        self.llm_fn = llm_fn
        self.max_turns_per_step = max(2, int(max_turns_per_step))
        self._prev_compact = 0
        self.iteration = 0
        self._diagnosis_completed = False
        self.attempt_ledger: list[str] = []
        hist_sec = (
            f"### Recent Campaign History\n{recent_history}\n\n"
            if recent_history.strip()
            else ""
        )
        arch_sec = (
            f"### Archive State\n{archive_summary}\n\n"
            if archive_summary.strip()
            else ""
        )
        front_sec = (
            f"### Frontier Checkpoints\n{frontier_summary}\n\n"
            if frontier_summary.strip()
            else ""
        )
        sch_sec = f"\n{schema_md}\n" if schema_md.strip() else ""
        # Static generation prefix kept identical across resets so provider KV-cache hits!
        self._static_prefix = (
            f"### Generation Mode: {contract.mode}\n"
            f"### Strategic Brief\n{contract.strategic_brief}\n\n"
            f"### Target Cliff\n`{contract.target_cliff_id}`\n\n"
            f"{arch_sec}"
            f"{front_sec}"
            f"{hist_sec}"
            f"### Acceptance Contract\n```python\n{contract.contract_code}\n```"
            f"{sch_sec}"
        )
        self.messages: list[dict[str, Any]] = [
            {"role": "system", "content": CODER_SYSTEM_PROMPT},
            {"role": "user", "content": self._static_prefix},
        ]

    def record_attempt_outcome(
        self,
        *,
        iteration: int,
        policy_hash: str,
        changed_files: list[str],
        dev_mean: float | None,
        contract_passed: bool | None,
        contract_score: float | None,
        outcome: str,
        notes: str = "",
    ) -> None:
        """Appends a compact 1-line outcome entry to the rolling Attempt Ledger."""
        files_s = ",".join(changed_files[:4]) or "-"
        dm_s = f"{dev_mean:.3f}" if dev_mean is not None else "-"
        cs_s = f"{contract_score:.3f}" if contract_score is not None else "-"
        cp_s = (
            "PASS"
            if contract_passed is True
            else ("FAIL" if contract_passed is False else "-")
        )
        note_s = (notes or "").replace("\n", " ").replace("|", "/").strip()[:100]
        self.attempt_ledger.append(
            f"it={int(iteration)}|h={policy_hash[:8]}|files={files_s}|"
            f"dev={dm_s}|contract={cp_s}({cs_s})|{outcome}|{note_s}"
        )

    def _build_attempt_messages(
        self,
        *,
        tools: WorkspaceTools,
        active_runs: list[RunRecord],
        audit_findings: list[AuditFinding],
        base_dev_runs: list[RunRecord] | None,
        best_ckpt_banner: str,
        is_pure_mechanical_repair: bool,
        require_diagnosis: bool,
    ) -> list[dict[str, Any]]:
        ledger_sec = (
            "### Attempt Ledger (prior iterations this generation)\n"
            + "\n".join(self.attempt_ledger[-10:])
            + "\n\n"
            if self.attempt_ledger
            else ""
        )
        ws_outline = tools.describe_workspace(
            include_symbols=True, inline_max_total_loc=180
        )
        fb_sec = ""
        if not (self.iteration == 1 and not audit_findings):
            fb_text = (
                "\n".join(f.format_for_prompt() for f in audit_findings)
                if audit_findings
                else "(no findings)"
            )
            ckpt_block = f"{best_ckpt_banner}\n\n" if best_ckpt_banner.strip() else ""
            paired_sec = _format_paired_delta_summary(
                active_runs,
                base_dev_runs if base_dev_runs is not None else self.base_runs,
            )
            paired_block = f"{paired_sec}\n\n" if paired_sec else ""
            fb_sec = f"### Iteration {self.iteration} Feedback\n{fb_text}\n\n{ckpt_block}{paired_block}"

        if is_pure_mechanical_repair:
            instr = (
                "Apply the mechanical fix above directly and call `validate_workspace`."
            )
        elif not require_diagnosis:
            instr = (
                "Follow-up attempt: inspect only what changed, batch your targeted edits, "
                "and call `validate_workspace`."
            )
        else:
            instr = (
                f"Iteration {self.iteration}: Batch `record_hypotheses` (>=2 hypotheses) with "
                "discriminating evidence/read calls, apply clean edits, then call `validate_workspace`."
            )

        cohort_label = "Baseline" if self.iteration == 1 else "Latest"
        dynamic_suffix = (
            f"{ledger_sec}"
            f"### Workspace Outline\n{ws_outline}\n\n"
            f"{fb_sec}"
            f"### {cohort_label} Telemetry Summary\n"
            f"{_format_cohort_telemetry_summary(active_runs)}\n\n"
            f"### {cohort_label} Cohort\n"
            f"{_format_cohort_table(active_runs, worst_k=8, best_k=2)}\n\n"
            f"{instr}"
        )
        user_content = (
            f"{self._static_prefix}\n<!-- LOX_CACHE_BREAKPOINT -->\n{dynamic_suffix}"
        )
        return [
            {"role": "system", "content": CODER_SYSTEM_PROMPT},
            {"role": "user", "content": user_content},
        ]

    def step(
        self,
        *,
        audit_findings: list[AuditFinding],
        tools: WorkspaceTools,
        latest_runs: list[RunRecord] | None = None,
        base_dev_runs: list[RunRecord] | None = None,
        best_ckpt_banner: str = "",
        revert_fn: Callable[[str], str] | None = None,
        skip_diagnosis_gate: bool = False,
        extra_tool_specs: list[dict[str, Any]] | None = None,
        extra_tool_handlers: dict[str, ExtraToolHandler] | None = None,
    ) -> EditSummary:
        self.iteration += 1
        active_runs = list(latest_runs) if latest_runs is not None else self.base_runs
        pol_before, sk_before = tools.snapshot_workspace()
        hash_before = compute_policy_hash(pol_before, sk_before)

        # Mechanical differential diagnosis gate applies on initial diagnosis or when
        # Auditor surfaces a new verified execution witness; mechanical repairs and
        # follow-up refinement iterations on the same contract miss may edit directly.
        is_pure_mechanical_repair = bool(audit_findings) and all(
            f.kind in ("validation_error", "purify_loc_miss", "turn_limit_recovery")
            for f in audit_findings
        )
        has_new_witness = any(f.kind == "execution_witness" for f in audit_findings)
        require_diagnosis = (
            (not is_pure_mechanical_repair)
            and (not bool(skip_diagnosis_gate))
            and ((not self._diagnosis_completed) or has_new_witness)
        )

        # Full conversation reset per iteration: keeps prompt size O(1) (~6-12k tok)
        # while preserving static KV-cache prefix + rolling Attempt Ledger.
        self._prev_compact = 0
        self.messages = self._build_attempt_messages(
            tools=tools,
            active_runs=active_runs,
            audit_findings=audit_findings,
            base_dev_runs=base_dev_runs,
            best_ckpt_banner=best_ckpt_banner,
            is_pure_mechanical_repair=is_pure_mechanical_repair,
            require_diagnosis=require_diagnosis,
        )

        tool_specs = list(CODER_TOOL_SPECS)
        if extra_tool_specs:
            existing_names = {
                str((t.get("function") or {}).get("name") or "") for t in tool_specs
            }
            for spec in extra_tool_specs:
                nm = str((spec.get("function") or {}).get("name") or "")
                if nm and nm not in existing_names:
                    tool_specs.append(spec)
                    existing_names.add(nm)
        extra_map = dict(extra_tool_handlers or {})

        hypotheses: list[str] = []
        evidence_used: list[str] = []
        changed_files: list[str] = []
        tool_trace: list[dict[str, str]] = []
        final_notes = ""
        turns_used = 0
        hit_turn_limit = True
        t_iter_start = time.monotonic()
        step_mode_tag = (
            "repair"
            if is_pure_mechanical_repair
            else ("diagnosis" if require_diagnosis else "refine")
        )
        ui.phase(
            "CODER",
            f"it={self.iteration} │ mode={step_mode_tag} │ max_turns={self.max_turns_per_step}"
            + (f" │ feedback={len(audit_findings)}" if audit_findings else ""),
            ui.BRIGHT_CYAN,
        )

        for turn in range(self.max_turns_per_step):
            turns_used += 1
            allow_tools = True
            msg_view, self._prev_compact = compact_messages_blockwise(
                self.messages, prev_compact_asst_idx=self._prev_compact
            )
            resp = self.llm_fn(
                msg_view,
                tool_specs,
                allow_tools,
                f"diagnostician_coder_it{self.iteration}",
            )
            content = str(resp.get("content") or "")
            tool_calls = resp.get("tool_calls") or []
            self.messages.append(_build_assistant_message(resp))
            if not tool_calls:
                final_notes = strip_think_tags(content).strip()
                hit_turn_limit = False
                break

            for tc in tool_calls:
                fn_obj = tc.get("function") or {}
                t_name = str(fn_obj.get("name") or "")
                t_args, err = parse_tool_args(fn_obj.get("arguments"))
                t_tc0 = time.monotonic()
                if err is not None:
                    out = err
                else:
                    out = self._handle_coder_tool(
                        t_name=t_name,
                        t_args=t_args,
                        tools=tools,
                        active_runs=active_runs,
                        require_diagnosis=require_diagnosis,
                        hypotheses=hypotheses,
                        evidence_used=evidence_used,
                        changed_files=changed_files,
                        extra_map=extra_map,
                        revert_fn=revert_fn,
                    )
                ui.tool_call(
                    turn + 1,
                    t_name,
                    _fmt_tool_args_for_log(t_name, t_args),
                    _fmt_tool_result_for_log(out),
                    (time.monotonic() - t_tc0) * 1000.0,
                    agent_role=f"coder.it{self.iteration}",
                )
                out_s = str(out)
                low_out = out_s.lower()
                status_tag = (
                    "err"
                    if (
                        low_out.startswith(
                            (
                                "error:",
                                "runtime error",
                                "sandbox",
                                "sql error",
                                "tool_arg_error",
                                "differential_diagnosis_gate_blocked",
                            )
                        )
                        or "ok=false" in low_out[:80]
                    )
                    else "ok"
                )
                trace_entry: dict[str, str] = {"tool": t_name, "status": status_tag}
                if status_tag == "err":
                    trace_entry["preview"] = out_s[:140]
                tool_trace.append(trace_entry)
                self.messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": str(
                            tc.get("id") or f"coder_{self.iteration}_{turn}"
                        ),
                        "name": t_name,
                        "content": out_s,
                    }
                )

            rem_turns = self.max_turns_per_step - 1 - turn
            if not changed_files and rem_turns == 3 and self.max_turns_per_step >= 5:
                self.messages.append(
                    {
                        "role": "user",
                        "content": (
                            "Budget notice: 3 turns remain in this iteration. "
                            "Apply your workspace edits now (`edit_file` / `write_file`) and run `validate_workspace`."
                        ),
                    }
                )
            elif not changed_files and rem_turns == 1 and self.max_turns_per_step >= 3:
                self.messages.append(
                    {
                        "role": "user",
                        "content": (
                            "Final turn: apply your edit right now (`edit_file` / `write_file`) "
                            "or briefly explain why no edit is needed."
                        ),
                    }
                )

        pol_after, sk_after = tools.snapshot_workspace()
        hash_after = compute_policy_hash(pol_after, sk_after)
        changed = hash_after != hash_before
        if len(hypotheses) >= 2 and evidence_used:
            self._diagnosis_completed = True
        elapsed_it = time.monotonic() - t_iter_start
        if changed:
            edited_s = ", ".join(sorted(set(changed_files))[:5]) or "workspace"
            loc_after = len((pol_after or "").splitlines()) + sum(
                len(str(v or "").splitlines()) for v in (sk_after or {}).values()
            )
            loc_before = len((pol_before or "").splitlines()) + sum(
                len(str(v or "").splitlines()) for v in (sk_before or {}).values()
            )
            ui.success(
                f"it={self.iteration} edited [{edited_s}] │ "
                f"hash={hash_before[:6]}->{hash_after[:6]} LOC={loc_before}->{loc_after} │ "
                f"{turns_used}/{self.max_turns_per_step}t ({elapsed_it:.1f}s)"
                + (f" │ {final_notes[:90]}" if final_notes else ""),
                tag="CODER",
            )
        else:
            ui.warn(
                f"[coder it={self.iteration}] exited with no workspace change "
                f"(turns={turns_used}/{self.max_turns_per_step}, hit_limit={hit_turn_limit}, "
                f"hyp={len(hypotheses)}, ev={evidence_used}, {elapsed_it:.1f}s, notes={final_notes[:120]!r})"
            )
        return EditSummary(
            workspace_changed=changed,
            changed_files=sorted(set(changed_files)),
            hypotheses_recorded=hypotheses,
            evidence_tools_used=evidence_used,
            tool_trace=tool_trace,
            notes=final_notes,
            turns_used=turns_used,
            hit_turn_limit=hit_turn_limit,
            policy_hash_before=hash_before,
            policy_hash_after=hash_after,
        )

    def _handle_coder_tool(
        self,
        *,
        t_name: str,
        t_args: dict[str, Any],
        tools: WorkspaceTools,
        active_runs: list[RunRecord],
        require_diagnosis: bool,
        hypotheses: list[str],
        evidence_used: list[str],
        changed_files: list[str],
        extra_map: dict[str, ExtraToolHandler],
        revert_fn: Callable[[str], str] | None = None,
    ) -> str:
        if t_name == "validate_workspace":
            res = tools.validate_now()
            return f"validate_workspace ok={res.ok}\n{res.format_summary()}"

        if t_name == "revert_workspace":
            target = str(t_args.get("target") or "best").strip().lower()
            if revert_fn is None:
                return "Error: `revert_workspace` is unavailable in this session."
            msg = revert_fn(target)
            changed_files.append(f"<reverted:{target}>")
            return msg

        if t_name == "record_hypotheses":
            raw_h = t_args.get("hypotheses")
            if not isinstance(raw_h, list):
                return "Error: `hypotheses` must be a list of >= 2 distinct strings."
            cleaned = [str(x).strip() for x in raw_h if str(x).strip()]
            # Deduplicate preserving order
            unique_h: list[str] = []
            seen_l: set[str] = set()
            for h in cleaned:
                low = h.lower()
                if low not in seen_l:
                    seen_l.add(low)
                    unique_h.append(h)
            if len(unique_h) < 2:
                return (
                    f"Error: Differential diagnosis requires >= 2 distinct hypotheses "
                    f"(got {len(unique_h)})."
                )
            hypotheses.clear()
            hypotheses.extend(unique_h)
            return (
                f"Recorded {len(hypotheses)} hypotheses. Now call a discriminating "
                "evidence tool (`trace_window`, `isolate_minimal_window`, "
                "`audit_belief_consistency`, `inspect_checkpoint`, `run_counterfactual`, "
                "`python_slice_logs`, or `query_runs_sql`) before editing files."
            )

        if t_name in _WRITE_TOOLS:
            if require_diagnosis:
                missing: list[str] = []
                if len(hypotheses) < 2:
                    missing.append(
                        "call `record_hypotheses` with >= 2 competing hypotheses"
                    )
                if not evidence_used:
                    missing.append(
                        "call a discriminating evidence tool (`trace_window`, "
                        "`isolate_minimal_window`, `audit_belief_consistency`, "
                        "`inspect_checkpoint`, `run_counterfactual`, "
                        "`python_slice_logs`, or `query_runs_sql`)"
                    )
                if missing:
                    return (
                        "DIFFERENTIAL_DIAGNOSIS_GATE_BLOCKED: Refusing file edit `"
                        f"{t_name}` until you: " + " AND ".join(missing) + "."
                    )
            path = str(t_args.get("path", ""))
            if t_name == "edit_file":
                res = tools.edit_file(
                    path=path,
                    old_str=str(t_args.get("old_str", "")),
                    new_str=str(t_args.get("new_str", "")),
                )
            elif t_name == "write_file":
                res = tools.write_file(
                    path=path,
                    content=str(t_args.get("content", "")),
                )
            else:
                res = tools.delete_file(path=path)
            if path:
                changed_files.append(path)
            if tools.fast_edit_check:
                suffix = (
                    " (fast per-file check passed; call `validate_workspace` once all edits are in place)"
                    if res.ok
                    else ""
                )
                return f"file_check ok={res.ok}{suffix}\n{res.format_summary()}"
            return f"validate_workspace ok={res.ok}\n{res.format_summary()}"

        if t_name in extra_map:
            if t_name in _EVIDENCE_TOOLS:
                evidence_used.append(t_name)
            return extra_map[t_name](t_args)

        if t_name in _EVIDENCE_TOOLS:
            evidence_used.append(t_name)
        return _dispatch_read_tool(t_name, t_args, tools, active_runs)


# ---------------------------------------------------------------------------
# Role 3 (0.5): Evidence-Gated ExecutionAuditor
# ---------------------------------------------------------------------------


class ExecutionAuditor:
    """
    Lightweight evidence-gated execution auditor (0.5 role) with explicit Default-to-PASS
    prior when `contract_score.passed` is True. Raw findings are always filtered through
    `filter_by_execution_witness` by the caller.
    """

    def __init__(self, llm_fn: LLMCallable, max_turns: int = 6) -> None:
        self.llm_fn = llm_fn
        self.max_turns = max(1, int(max_turns))
        self.last_raw_text: str = ""

    def audit(
        self,
        *,
        contract: GenerationContract,
        contract_score: ContractScore,
        dev_runs: list[RunRecord],
        base_runs: list[RunRecord],
        tools: WorkspaceTools,
    ) -> list[AuditFinding]:
        self.last_raw_text = ""
        dev_mean = (
            float(np.mean([r.primary_metric for r in dev_runs])) if dev_runs else 0.0
        )
        base_mean = (
            float(np.mean([r.primary_metric for r in base_runs])) if base_runs else 0.0
        )
        dev_exc = sum(1 for r in dev_runs if _is_exc_terminal(r.terminal_reason))
        dev_col = sum(1 for r in dev_runs if r.entropy_collapse_step is not None)
        base_col = sum(1 for r in base_runs if r.entropy_collapse_step is not None)
        base_col_rate = (base_col / len(base_runs)) if base_runs else 0.0
        dev_col_rate = (dev_col / len(dev_runs)) if dev_runs else 0.0
        collapse_spike = dev_col >= 2 and (dev_col_rate > base_col_rate + 0.10)
        clean_pass = contract_score.passed and dev_exc == 0 and not collapse_spike
        if clean_pass:
            prior_note = (
                "Contract PASSED with 0 exceptions and no collapse spike: Call `submit_audit(findings=[])` "
                "immediately unless you verify a systemic runtime defect affecting >=5% of `dev_runs`."
            )
        elif contract_score.passed and collapse_spike:
            prior_note = (
                f"Contract passed BUT entropy collapses SPIKED ({base_col}/{len(base_runs)} -> "
                f"{dev_col}/{len(dev_runs)}): inspect a collapsing run via `trace_window` and submit "
                "an execution witness if a systemic stall/livelock defect exists."
            )
        else:
            prior_note = (
                "Contract NOT passed (or exceptions present): Inspect worst/regressed runs and "
                "submit verified execution witnesses."
            )
        # Debiasing (EGDP): omit Strategist prose narrative on clean pass to prevent framing bias.
        brief_line = (
            "" if clean_pass else f"- Objective: {contract.strategic_brief[:240]}\n"
        )
        paired_sec = _format_paired_delta_summary(dev_runs, base_runs)
        paired_line = f"- {paired_sec}\n" if paired_sec else ""
        user_prompt = (
            f"### Audit Context\n"
            f"{brief_line}"
            f"- Contract Passed: **{contract_score.passed}** | score={contract_score.score:.4f} | "
            f"details={contract_score.details}\n"
            f"- Baseline mean primary: {base_mean:.3f} -> Candidate dev mean primary: {dev_mean:.3f} "
            f"(exc={dev_exc}, collapses={dev_col}/{len(dev_runs)} vs base {base_col}/{len(base_runs)})\n"
            f"{paired_line}"
            f"- Prior: {prior_note}\n\n"
            f"### Candidate Telemetry Summary\n"
            f"{_format_cohort_telemetry_summary(dev_runs)}\n\n"
            f"### Candidate Dev Runs (worst-first)\n"
            f"{_format_cohort_table(dev_runs, worst_k=10, best_k=2)}\n\n"
            "Call `submit_audit(findings=...)` directly (or inspect traces first if warranted)."
        )
        t_aud_start = time.monotonic()
        aud_reason = (
            "exceptions"
            if dev_exc > 0
            else ("collapse_spike" if collapse_spike else "contract_pass")
        )
        ui.phase(
            "AUDIT",
            f"auditing dev cohort (trigger={aud_reason}, exc={dev_exc}, collapses={dev_col}/{len(dev_runs)})",
            ui.YELLOW,
        )
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": AUDITOR_SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ]

        prev_compact = 0
        for turn in range(self.max_turns):
            # Keep tools enabled on all turns so submit_audit() is always callable!
            allow_tools = True
            msg_view, prev_compact = compact_messages_blockwise(
                messages, prev_compact_asst_idx=prev_compact
            )
            resp = self.llm_fn(
                msg_view, AUDITOR_TOOL_SPECS, allow_tools, "execution_auditor"
            )
            content = str(resp.get("content") or "")
            self.last_raw_text = content
            tool_calls = resp.get("tool_calls") or []
            messages.append(_build_assistant_message(resp))
            if tool_calls:
                for tc in tool_calls:
                    fn_obj = tc.get("function") or {}
                    t_name = str(fn_obj.get("name") or "")
                    t_args, err = parse_tool_args(fn_obj.get("arguments"))
                    t_tc0 = time.monotonic()
                    if err is not None:
                        out = err
                    elif t_name == "submit_audit":
                        findings = _parse_audit_findings(t_args.get("findings"))
                        ui.tool_call(
                            turn + 1,
                            t_name,
                            _fmt_tool_args_for_log(t_name, t_args),
                            f"{len(findings)} finding(s)",
                            (time.monotonic() - t_tc0) * 1000.0,
                            agent_role="auditor",
                        )
                        elapsed_aud = time.monotonic() - t_aud_start
                        if not findings:
                            ui.success(
                                f"PASS (0 findings, {elapsed_aud:.1f}s)", tag="AUDIT"
                            )
                        else:
                            ui.warn(
                                f"[AUDIT] flagged {len(findings)} raw finding(s) in {elapsed_aud:.1f}s"
                            )
                        return findings
                    else:
                        out = _dispatch_read_tool(t_name, t_args, tools, dev_runs)
                    ui.tool_call(
                        turn + 1,
                        t_name,
                        _fmt_tool_args_for_log(t_name, t_args),
                        _fmt_tool_result_for_log(out),
                        (time.monotonic() - t_tc0) * 1000.0,
                        agent_role="auditor",
                    )
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": str(tc.get("id") or f"aud_{turn}"),
                            "name": t_name,
                            "content": str(out),
                        }
                    )
                if self.max_turns >= 3 and turn == (self.max_turns - 2):
                    messages.append(
                        {
                            "role": "user",
                            "content": "Final turn next: call `submit_audit(findings=...)` now.",
                        }
                    )
                continue

            parsed = _parse_json_object(content)
            if parsed is None:
                _LOG.warning(
                    "ExecutionAuditor returned non-JSON output (%r); treating as no findings.",
                    content[:160],
                )
                return []
            return _parse_audit_findings(parsed.get("findings"))
        self.last_raw_text = (
            self.last_raw_text or "exhausted max_turns without submit_audit"
        )
        return []


__all__ = [
    "AuditFinding",
    "ContractScore",
    "ContractValidationError",
    "DEFAULT_CAPABILITY_CONTRACT_CODE",
    "DEFAULT_PURIFY_CONTRACT_CODE",
    "DiagnosticianCoderSession",
    "EditSummary",
    "ExecutionAuditor",
    "GenerationContract",
    "InnerCheckpoint",
    "LLMCallable",
    "LLMConfig",
    "ProactiveStrategist",
    "UsageLedger",
    "execute_contract",
    "filter_by_execution_witness",
    "validate_contract_callable",
    "wrap_llm_with_usage",
]
