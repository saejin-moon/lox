from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from lox.analytics.unsupervised import HazardCliff, TransitionDAG
from lox.author.workspace_tools import WorkspaceTools
from lox.core.records import RunRecord
from lox.engine.archive import ArchivedPolicy
from lox.engine.evalue_gate import GateMode, PolicySnapshot
from lox.lang.validate import ValidationResult

LLMCallable = Callable[
    [list[dict[str, Any]], list[dict[str, Any]], bool, str], dict[str, Any]
]
ExtraToolHandler = Callable[[dict[str, Any]], str]

DEFAULT_CAPABILITY_CONTRACT_CODE: str
DEFAULT_PURIFY_CONTRACT_CODE: str

class ContractValidationError(ValueError): ...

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

@dataclass(frozen=True)
class AuditFinding:
    seed: int | None
    start_step: int
    end_step: int
    observed_behavior: str
    affected_run_fraction: float
    kind: str = "execution_witness"

    @classmethod
    def from_validation_error(cls, val: ValidationResult) -> AuditFinding: ...
    @classmethod
    def from_contract_miss(cls, c_score: ContractScore) -> AuditFinding: ...
    @classmethod
    def from_purify_loc_miss(
        cls,
        *,
        cand_loc: int,
        inc_loc: int,
        min_reduction: float,
    ) -> AuditFinding: ...
    @classmethod
    def from_verification_failure(
        cls,
        *,
        kind: str,
        observed_behavior: str,
        affected_run_fraction: float = 1.0,
    ) -> AuditFinding: ...
    def format_for_prompt(self) -> str: ...

@dataclass(frozen=True)
class EditSummary:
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
    calls: int
    prompt_tokens: int
    completion_tokens: int
    reasoning_tokens: int
    cached_tokens: int
    cost_usd: float
    by_role: dict[str, dict[str, Any]]

    def __init__(self) -> None: ...
    def record(self, role: str, resp: dict[str, Any]) -> None: ...
    def record_failed_usages(self, role: str, usages: list[dict[str, Any]]) -> None: ...
    def to_dict(self) -> dict[str, Any]: ...

def wrap_llm_with_usage(llm_fn: LLMCallable, ledger: UsageLedger) -> LLMCallable: ...

@dataclass(frozen=True)
class InnerCheckpoint:
    iteration: int
    policy: PolicySnapshot
    policy_hash: str
    dev_runs: list[RunRecord]
    contract_score: ContractScore
    mean_primary: float

@dataclass(frozen=True)
class LLMConfig:
    provider: str = "openrouter"
    model: str = "z-ai/glm-5.3-flash:nitro"
    api_key: str | None = None
    base_url: str | None = None
    max_tokens: int = 32768
    reasoning_effort: str = "medium"
    routing: str = ""

    def make_caller(self) -> LLMCallable: ...

def validate_contract_callable(
    contract_code: str,
    sample_runs: list[RunRecord],
    max_loop_ticks: int = 100_000,
) -> ContractScore: ...
def execute_contract(
    contract_code: str,
    cohort: list[RunRecord],
    baseline: list[RunRecord],
    max_loop_ticks: int = 100_000,
) -> ContractScore: ...
def filter_by_execution_witness(
    raw_findings: list[AuditFinding],
    dev_runs: list[RunRecord],
    min_frac: float = 0.05,
) -> list[AuditFinding]: ...

class ProactiveStrategist:
    llm_fn: LLMCallable
    max_turns: int

    def __init__(self, llm_fn: LLMCallable, max_turns: int = 8) -> None: ...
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
    ) -> GenerationContract: ...

class DiagnosticianCoderSession:
    contract: GenerationContract
    base_runs: list[RunRecord]
    llm_fn: LLMCallable
    max_turns_per_step: int
    iteration: int
    attempt_ledger: list[str]
    messages: list[dict[str, Any]]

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
    ) -> None: ...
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
    ) -> None: ...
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
        phase_tag: str = "CODER",
        agent_role_tag: str | None = None,
    ) -> EditSummary: ...

class ExecutionAuditor:
    llm_fn: LLMCallable
    max_turns: int
    last_raw_text: str

    def __init__(self, llm_fn: LLMCallable, max_turns: int = 6) -> None: ...
    @staticmethod
    def should_audit(
        *,
        contract_score: ContractScore,
        dev_runs: list[RunRecord],
        base_runs: list[RunRecord],
        purify_loc_miss: AuditFinding | None = None,
        always_audit_passes: bool = False,
    ) -> tuple[bool, str]: ...
    def audit(
        self,
        *,
        contract: GenerationContract,
        contract_score: ContractScore,
        dev_runs: list[RunRecord],
        base_runs: list[RunRecord],
        tools: WorkspaceTools,
    ) -> list[AuditFinding]: ...

__all__ = [
    "AuditFinding",
    "ContractScore",
    "ContractValidationError",
    "DEFAULT_CAPABILITY_CONTRACT_CODE",
    "DEFAULT_PURIFY_CONTRACT_CODE",
    "DiagnosticianCoderSession",
    "EditSummary",
    "ExecutionAuditor",
    "ExtraToolHandler",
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
