from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any

from lox.core.records import RunRecord
from lox.engine.phase2_contracts import (
    GateMethod as GateMethod,
)
from lox.engine.phase2_contracts import (
    GateMode as GateMode,
)
from lox.engine.phase2_contracts import (
    GateStatus as GateStatus,
)
from lox.engine.phase2_contracts import (
    IncumbentCacheKey as IncumbentCacheKey,
)
from lox.runner.pool import PersistentEvalPool

@dataclass(frozen=True)
class PolicySnapshot:
    policy_code: str
    skills: dict[str, str] = field(default_factory=dict)

    @property
    def total_loc(self) -> int: ...
    @property
    def total_sloc(self) -> int: ...

class BettingEProcess:
    max_bet: float
    lam: float
    grad_sq_sum: float
    log_wealth: float
    steps: int

    def __init__(self, max_bet: float = 0.5) -> None: ...
    @property
    def wealth(self) -> float: ...
    def update(self, g_i: float) -> float: ...

@dataclass(frozen=True)
class EValueVerdict:
    status: GateStatus
    wealth: float
    reverse_wealth: float
    n_pairs: int
    wins: int
    losses: int
    ties: int
    mean_delta: float
    cand_mean_primary: float
    inc_mean_primary: float
    cand_exceptions: int
    inc_exceptions: int
    reason: str
    cand_runs: list[RunRecord] = field(default_factory=list)
    inc_runs: list[RunRecord] = field(default_factory=list)

def evaluate_eprocess_deltas(
    deltas: Iterable[float],
    *,
    alpha: float = 0.05,
    beta: float = 0.05,
    scale_r: float | None = None,
    adaptive_scale_floor: float = 1.5,
    adaptive_warmup_pairs: int = 16,
    margin: float = 0.0,
    max_bet: float = 0.75,
) -> tuple[GateStatus, float, float, int]: ...
def evaluate_group_sequential_t(
    deltas: Iterable[float],
    *,
    alpha: float = 0.10,
    beta: float = 0.10,
    looks: Sequence[int] | None = None,
    max_n: int | None = None,
    margin: float = 0.0,
    midcheck_n: int | None = 256,
    midcheck_min_t: float = 0.50,
) -> tuple[GateStatus, float, float, int]: ...
def bounded_branch_survival_score(run: RunRecord) -> float: ...
def paired_progress_delta(
    cand: RunRecord,
    inc: RunRecord,
    *,
    use_tiebreaker: bool = True,
) -> tuple[float, float]: ...
def run_sequential_evalue_gate(
    candidate: PolicySnapshot | tuple[str, dict[str, str]] | Any,
    incumbent: PolicySnapshot | tuple[str, dict[str, str]] | Any,
    harness_pool: PersistentEvalPool,
    unseen_seed_stream: Iterable[int],
    *,
    mode: GateMode = "CAPABILITY",
    gate_method: GateMethod | None = None,
    alpha: float = 0.10,
    beta: float = 0.10,
    batch_size: int = 16,
    max_n: int = 512,
    max_steps: int = 10_000,
    scale_r: float | None = None,
    adaptive_scale_floor: float = 1.5,
    adaptive_warmup_pairs: int = 16,
    max_bet: float = 0.75,
    midcheck_n: int | None = 256,
    midcheck_min_t: float = 0.50,
    non_inferiority_margin: float = 0.25,
    min_purify_loc_reduction: float = 0.20,
    use_tiebreaker: bool = True,
    store_replay_bytes: bool = False,
    incumbent_cache: dict[IncumbentCacheKey, RunRecord] | None = None,
    trace_calls: bool = False,
) -> EValueVerdict: ...

__all__ = [
    "BettingEProcess",
    "EValueVerdict",
    "GateMethod",
    "GateMode",
    "GateStatus",
    "IncumbentCacheKey",
    "PolicySnapshot",
    "bounded_branch_survival_score",
    "evaluate_eprocess_deltas",
    "evaluate_group_sequential_t",
    "paired_progress_delta",
    "run_sequential_evalue_gate",
]
