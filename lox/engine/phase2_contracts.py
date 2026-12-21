"""
Typed Domain Contracts, Error Taxonomy, Protocols, and Single-Source Invariant Constants
for LOX Phase 2 Synthesis Control Plane ("Hard Code Nothing", compatibility mode:
`preserve-public-api`).

This module is pure specification: zero implementation bodies and zero game heuristics.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Protocol, TypedDict, runtime_checkable

from lox.core.records import RunRecord

# ---------------------------------------------------------------------------
# Single-Source-of-Truth Phase 2 Constants
# ---------------------------------------------------------------------------

DEFAULT_MAX_POLICY_SLOC: int = 300
DEFAULT_MAX_SKILL_SLOC: int = 300
DEFAULT_MODULARITY_THRESHOLD_SLOC: int = 300

DEFAULT_PILOT_SEEDS_N: int = 8
DEFAULT_BLIND_VERIFY_SEEDS_N: int = 16
MIN_DEV_SEEDS_FOR_SPLIT: int = 12

DEFAULT_PRE_GATE_PROBE_CKPTS: int = 4
DEFAULT_MAX_CONSECUTIVE_GEN_FAILURES: int = 3
DEFAULT_GEN_FAILURE_BACKOFF_SECS: float = 15.0

DEFAULT_BLIND_NON_INFERIORITY_TOL: float = 0.05

# ---------------------------------------------------------------------------
# Domain Type Aliases & Structured Payloads
# ---------------------------------------------------------------------------

GateMode = Literal["CAPABILITY", "PURIFY"]
GateMethod = Literal["gs_t", "ons", "permissive"]
GateStatus = Literal[
    "PROMOTE",
    "REJECT_FUTILITY",
    "REJECT_MAX_N",
    "REJECT_SAFETY",
    "REJECT_PURIFY_LOC",
]
TrackKind = Literal["COLD", "HOT"]

# (incumbent_policy_hash, seed, max_steps) -> cached RunRecord
IncumbentCacheKey = tuple[str, int, int]


class EvalTaskSpec(TypedDict, total=False):
    """Structured task payload consumed by `run_single_episode` and `evaluate_batch`."""

    run_id: str
    seed: int
    role: str
    max_steps: int
    steps_per_dlvl: int
    hard_max_steps: int | None
    policy_code: str
    skills: dict[str, str] | None
    policy_hash: str
    benchmark: str
    store_replay_bytes: bool
    allow_menu_linger: bool | None
    lean_obs: bool
    episode_timeout_secs: float | None
    trace_calls: bool
    compress_replay_ipc: bool


@dataclass(frozen=True)
class PilotCheckResult:
    """Outcome of Tier-1 fast pilot + locked regression floor screening."""

    passed: bool
    pilot_runs: list[RunRecord] = field(default_factory=list)
    exceptions: int = 0
    regression_failures: list[str] = field(default_factory=list)
    reason: str = ""


@dataclass(frozen=True)
class BlindVerifyResult:
    """Outcome of hidden blind-verification seed evaluation (traces withheld from coder)."""

    passed: bool
    blind_runs_count: int
    blind_mean_primary: float
    base_blind_mean_primary: float
    exceptions: int
    reason: str = ""


@dataclass(frozen=True)
class RegressionFloorSnapshot:
    """
    Append-only locked regression suite capturing mastered micro-scenarios
    (from `nethack_scenarios.py`) and pinned `FrontierCheckpoint` IDs.
    """

    locked_scenarios: tuple[str, ...] = ()
    pinned_ckpt_ids: tuple[str, ...] = ()
    last_updated_gen: int = 0


@dataclass(frozen=True)
class RegressionFloorResult:
    """Result of running a candidate against the append-only locked regression floor."""

    passed: bool
    scenarios_checked: int
    scenarios_passed: int
    checkpoints_checked: int
    checkpoints_passed: int
    failures: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class CampaignBudgetState:
    """Cumulative overnight cost and wall-clock budget tracker across `run_campaign`."""

    started_monotonic: float
    total_cost_usd: float = 0.0
    consecutive_failures: int = 0
    generations_completed: int = 0
    stopped_reason: str | None = None


# ---------------------------------------------------------------------------
# Phase 2 Error Taxonomy (No Silent Swallowing)
# ---------------------------------------------------------------------------


class LoxPhase2Error(Exception):
    """Base exception for Phase 2 synthesis control-plane contract violations."""


class BudgetExceededError(LoxPhase2Error):
    """Raised when `max_cost_usd` or `max_wall_hours` budget cap is reached."""


class ModularityCapError(LoxPhase2Error, ValueError):
    """Raised when `policy.py` or a `skills/` module exceeds the SLOC cap."""


class RegressionFloorError(LoxPhase2Error):
    """Raised when a candidate regresses on the append-only locked regression floor."""


class BlindVerificationError(LoxPhase2Error):
    """Raised when a candidate fails hidden blind verification seeds."""


class OvernightFaultError(LoxPhase2Error, RuntimeError):
    """Raised when consecutive generation failures exceed `max_consecutive_gen_failures`."""


# ---------------------------------------------------------------------------
# Internal & Cross-Module Protocols
# ---------------------------------------------------------------------------


@runtime_checkable
class EvalPoolProtocol(Protocol):
    """Minimal cohort evaluation pool contract (satisfied by `PersistentEvalPool` and test stubs)."""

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
    ) -> list[RunRecord]: ...


@runtime_checkable
class BatchEvalPoolProtocol(EvalPoolProtocol, Protocol):
    """Extended pool contract supporting single-barrier mixed-policy batch evaluation."""

    def evaluate_batch(
        self, tasks: Sequence[EvalTaskSpec | dict[str, Any]]
    ) -> list[RunRecord]: ...


@runtime_checkable
class WorkspaceValidatorProtocol(Protocol):
    """Contract for fast in-process file validation and full workspace validation."""

    def validate_file_fast(self, workspace_dir: Path | str, rel_path: str) -> Any: ...

    def validate_workspace(
        self,
        workspace_dir: Path | str,
        smoke_seed: int = 1,
        smoke_steps: int = 200,
        benchmark: str = "nethack",
        role: str = "val-hum-law-fem",
        max_policy_sloc: int = DEFAULT_MAX_POLICY_SLOC,
        max_skill_sloc: int = DEFAULT_MAX_SKILL_SLOC,
        enforce_modularity: bool = True,
    ) -> Any: ...


__all__ = [
    "BatchEvalPoolProtocol",
    "BlindVerificationError",
    "BlindVerifyResult",
    "BudgetExceededError",
    "CampaignBudgetState",
    "DEFAULT_BLIND_NON_INFERIORITY_TOL",
    "DEFAULT_BLIND_VERIFY_SEEDS_N",
    "DEFAULT_GEN_FAILURE_BACKOFF_SECS",
    "DEFAULT_MAX_CONSECUTIVE_GEN_FAILURES",
    "DEFAULT_MAX_POLICY_SLOC",
    "DEFAULT_MAX_SKILL_SLOC",
    "DEFAULT_MODULARITY_THRESHOLD_SLOC",
    "DEFAULT_PILOT_SEEDS_N",
    "DEFAULT_PRE_GATE_PROBE_CKPTS",
    "EvalPoolProtocol",
    "EvalTaskSpec",
    "GateMethod",
    "GateMode",
    "GateStatus",
    "IncumbentCacheKey",
    "LoxPhase2Error",
    "MIN_DEV_SEEDS_FOR_SPLIT",
    "ModularityCapError",
    "OvernightFaultError",
    "PilotCheckResult",
    "RegressionFloorError",
    "RegressionFloorResult",
    "RegressionFloorSnapshot",
    "TrackKind",
    "WorkspaceValidatorProtocol",
]
