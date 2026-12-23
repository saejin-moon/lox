"""Sandboxed Acceptance Contract Validation & Execution (`lox/author/_contracts.py`)."""

from __future__ import annotations

import ast
import json
import math
import statistics
from dataclasses import dataclass
from typing import Any

from lox.core.records import RunRecord
from lox.engine.phase2_contracts import GateMode
from lox.lang._sandbox_proxies import _SAFE_STDLIB_MODULES, make_safe_module_proxy
from lox.lang.compiler import make_analysis_builtins
from lox.lang.instrument import ExecutionTracer, PolicyInstrumentTransformer
from lox.lang.sandbox import (
    FORBIDDEN_MODULE_ATTRS,
    PolicyValidationError,
    validate_python_code,
)

DEFAULT_CAPABILITY_CONTRACT_CODE = """\
def evaluate_contract(cohort, baseline):
    if not cohort or not baseline:
        return {"passed": False, "score": -1.0, "details": "empty cohort or baseline"}
    mean_c = sum(float(r["primary_metric"]) for r in cohort) / len(cohort)
    mean_b = sum(float(r["primary_metric"]) for r in baseline) / len(baseline)
    exc_c = sum(
        1
        for r in cohort
        if str(r.get("terminal_reason", "")).lower() == "exception"
        or float((r.get("aux_metrics") or {}).get("policy_exceptions", 0.0)) > 0.0
    )
    delta = mean_c - mean_b
    passed = exc_c == 0 and delta > 0.0
    return {
        "passed": passed,
        "score": float(delta),
        "details": f"mean={mean_c:.3f} vs base={mean_b:.3f} (delta={delta:+.3f}, exc={exc_c})",
    }
"""

DEFAULT_PURIFY_CONTRACT_CODE = """\
def evaluate_contract(cohort, baseline):
    if not cohort or not baseline:
        return {"passed": False, "score": -1.0, "details": "empty cohort or baseline"}
    mean_c = sum(float(r["primary_metric"]) for r in cohort) / len(cohort)
    mean_b = sum(float(r["primary_metric"]) for r in baseline) / len(baseline)
    exc_c = sum(
        1
        for r in cohort
        if str(r.get("terminal_reason", "")).lower() == "exception"
        or float((r.get("aux_metrics") or {}).get("policy_exceptions", 0.0)) > 0.0
    )
    delta = mean_c - mean_b
    passed = exc_c == 0 and delta >= -0.25
    return {
        "passed": passed,
        "score": float(delta),
        "details": f"purify mean={mean_c:.3f} vs base={mean_b:.3f} (delta={delta:+.3f}, exc={exc_c})",
    }
"""


class ContractValidationError(ValueError):
    """Raised when an LLM-submitted `evaluate_contract` fails sandbox, signature, or return-schema checks."""


@dataclass(frozen=True)
class ContractScore:
    passed: bool
    score: float
    details: str
    error: str | None = None


@dataclass(frozen=True)
class GenerationContract:
    strategic_brief: str
    target_cliff_id: str
    contract_code: str
    mode: GateMode = "CAPABILITY"
    target_module: str = ""
    target_action: str = ""


def _compile_contract_fn(contract_code: str, max_loop_ticks: int) -> Any:
    src = str(contract_code or "").strip()
    if not src:
        raise ContractValidationError("Empty `contract_code`.")
    try:
        tree = validate_python_code(
            src,
            filename="<contract>",
            extra_allowed_imports=frozenset({"json", "statistics"}),
        )
    except PolicyValidationError as exc:
        raise ContractValidationError(f"Sandbox rejected contract: {exc}") from exc

    inst_tree = PolicyInstrumentTransformer(is_macro_module=False).visit(tree)
    ast.fix_missing_locations(inst_tree)
    code_obj = compile(inst_tree, filename="<contract>", mode="exec")

    tracer = ExecutionTracer(max_loop_ticks=max(1, int(max_loop_ticks)))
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
        "statistics": make_safe_module_proxy(statistics),
        "json": make_safe_module_proxy(
            json, denied_attrs=FORBIDDEN_MODULE_ATTRS.get("json", frozenset())
        ),
    }
    try:
        exec(code_obj, ns)
    except Exception as exc:
        raise ContractValidationError(
            f"Contract module execution failed: {type(exc).__name__}: {exc}"
        ) from exc

    fn = ns.get("evaluate_contract")
    if fn is None or not callable(fn):
        raise ContractValidationError(
            "Contract must define callable `evaluate_contract(cohort, baseline)`."
        )
    return fn


def _validate_contract_result(raw: Any) -> ContractScore:
    if not isinstance(raw, dict):
        raise ContractValidationError(
            f"`evaluate_contract` must return a dict, got {type(raw).__name__}."
        )
    if "passed" not in raw or not isinstance(raw["passed"], bool):
        raise ContractValidationError(
            "`evaluate_contract` dict must contain boolean `passed`."
        )
    raw_score = raw.get("score")
    if (
        raw_score is None
        or isinstance(raw_score, bool)
        or not isinstance(raw_score, (int, float))
    ):
        raise ContractValidationError(
            f"`evaluate_contract` dict must contain numeric `score` (not bool), got {type(raw_score).__name__}."
        )
    score_f = float(raw_score)
    if not math.isfinite(score_f):
        raise ContractValidationError(
            f"`evaluate_contract` returned non-finite `score`: {score_f!r}."
        )
    details = str(raw.get("details") or "")
    return ContractScore(passed=bool(raw["passed"]), score=score_f, details=details)


def validate_contract_callable(
    contract_code: str,
    sample_runs: list[RunRecord],
    max_loop_ticks: int = 100_000,
) -> ContractScore:
    """Validates `contract_code` in the AST sandbox and smoke-tests it on `sample_runs`."""
    fn = _compile_contract_fn(contract_code, max_loop_ticks=max_loop_ticks)
    sample_dicts = [r.to_summary_dict() for r in sample_runs]
    try:
        raw = fn(sample_dicts, sample_dicts)
    except Exception as exc:
        raise ContractValidationError(
            f"Contract execution failed on sample runs: {type(exc).__name__}: {exc}"
        ) from exc
    return _validate_contract_result(raw)


def execute_contract(
    contract_code: str,
    cohort: list[RunRecord],
    baseline: list[RunRecord],
    max_loop_ticks: int = 100_000,
) -> ContractScore:
    """Executes a validated `evaluate_contract(cohort, baseline)` inside the sandbox."""
    fn = _compile_contract_fn(contract_code, max_loop_ticks=max_loop_ticks)
    cohort_dicts = [r.to_summary_dict() for r in cohort]
    base_dicts = [r.to_summary_dict() for r in baseline]
    try:
        raw = fn(cohort_dicts, base_dicts)
        return _validate_contract_result(raw)
    except ContractValidationError:
        raise
    except Exception as exc:
        return ContractScore(
            passed=False,
            score=-1e6,
            details="",
            error=f"{type(exc).__name__}: {exc}",
        )
