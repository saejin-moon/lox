from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from lox.author.roles import (
    ExecutionAuditor,
    ExtraToolHandler,
    InnerCheckpoint,
    LLMCallable,
    ProactiveStrategist,
)
from lox.author.workspace_tools import WorkspaceTools
from lox.core.records import RunRecord
from lox.datasets.wiki import DEFAULT_WIKI_DB
from lox.db.run_store import RunStore
from lox.engine.archive import TemperingArchive, TrackKind
from lox.engine.evalue_gate import (
    GateMethod,
    GateMode,
    IncumbentCacheKey,
    PolicySnapshot,
)
from lox.engine.frontier_store import FrontierCheckpointStore
from lox.engine.phase2_contracts import (
    DEFAULT_BLIND_VERIFY_SEEDS_N,
    DEFAULT_GEN_FAILURE_BACKOFF_SECS,
    DEFAULT_MAX_CONSECUTIVE_GEN_FAILURES,
    DEFAULT_MAX_POLICY_SLOC,
    DEFAULT_MAX_SKILL_SLOC,
    DEFAULT_PILOT_SEEDS_N,
    DEFAULT_PRE_GATE_PROBE_CKPTS,
    RegressionFloorSnapshot,
)
from lox.env.base import CheckpointAdapter, EnvHarness
from lox.runner.pool import PersistentEvalPool

def dev_seeds(gen_idx: int, n: int = 32) -> list[int]: ...
def split_diag_and_blind_seeds(
    seeds: list[int], blind_n: int = DEFAULT_BLIND_VERIFY_SEEDS_N
) -> tuple[list[int], list[int]]: ...
def benchmark_seeds(n: int = 128) -> list[int]: ...
def unseen_seeds(gen_idx: int, start_offset: int = 0) -> Iterator[int]: ...
def materialize_policy(policy: PolicySnapshot, workspace_dir: Path) -> None: ...
def select_top_checkpoints(
    checkpoints: list[InnerCheckpoint],
    k: int = 2,
    *,
    mode: GateMode = "CAPABILITY",
    incumbent_loc: int | None = None,
    incumbent_sloc: int | None = None,
    min_purify_loc_reduction: float = 0.20,
) -> list[InnerCheckpoint]: ...

@dataclass(frozen=True)
class OrchestratorConfig:
    max_inner_iters: int = 6
    base_seeds_n: int = 64
    dev_seeds_n: int = 64
    max_steps: int = 10_000
    steps_per_dlvl: int = 2_500
    hard_max_steps: int = 100_000
    evalue_gate_method: GateMethod | None = None
    evalue_alpha: float = 0.10
    evalue_beta: float = 0.10
    evalue_batch_size: int = 16
    evalue_max_n: int = 512
    evalue_midcheck_n: int | None = 256
    evalue_midcheck_min_t: float = 0.50
    evalue_use_tiebreaker: bool = True
    evalue_scale_r: float | None = None
    purify_interval: int = 5
    purify_min_loc_reduction: float = 0.20
    purify_non_inferiority_margin: float = 0.25
    hot_stall_threshold: int = 2
    hot_valley_tolerance: float = 0.50
    hot_reset_after_stalls: int = 6
    benchmark_seeds_n: int = 128
    top_checkpoints_k: int = 2
    auditor_min_frac: float = 0.05
    smoke_seed: int = 1
    smoke_steps: int = 200
    role: str = "val-hum-law-fem"
    wiki_db_path: str = DEFAULT_WIKI_DB
    coder_max_turns_per_step: int = 10
    plateau_patience: int = 3
    max_policy_sloc: int = DEFAULT_MAX_POLICY_SLOC
    max_skill_sloc: int = DEFAULT_MAX_SKILL_SLOC
    pilot_seeds_n: int = DEFAULT_PILOT_SEEDS_N
    blind_verify_seeds_n: int = DEFAULT_BLIND_VERIFY_SEEDS_N
    always_audit_passes: bool = False
    enable_regression_floor: bool | None = None
    pre_gate_probe_ckpts: int = DEFAULT_PRE_GATE_PROBE_CKPTS
    async_frozen_benchmark: bool = False
    max_cost_usd: float | None = None
    max_wall_hours: float | None = None
    max_consecutive_gen_failures: int = DEFAULT_MAX_CONSECUTIVE_GEN_FAILURES
    gen_failure_backoff_secs: float = DEFAULT_GEN_FAILURE_BACKOFF_SECS

@dataclass(frozen=True)
class GenerationSummary:
    gen_idx: int
    mode: GateMode
    track: TrackKind
    parent_hash: str
    baseline_mean_primary: float
    contract_brief: str
    inner_iterations: int
    inner_exit_reason: str
    checkpoints_evaluated: int
    promoted: bool
    hot_updated: bool
    verdicts: list[str] = field(default_factory=list)
    cold_trunk_hash: str = ""
    cold_trunk_primary: float = 0.0
    hot_replica_hash: str = ""
    hot_replica_primary: float = 0.0
    gens_since_promotion: int = 0
    cold_benchmark_primary: float | None = None
    gen0_benchmark_primary: float | None = None
    cold_vs_gen0_delta: float | None = None
    cost_usd: float = 0.0
    elapsed_secs: float = 0.0
    error: str | None = None

class Orchestrator:
    archive: TemperingArchive
    run_store: RunStore
    eval_pool: PersistentEvalPool
    strategist: ProactiveStrategist
    auditor: ExecutionAuditor
    coder_llm_fn: LLMCallable
    workspace_dir: Path
    config: OrchestratorConfig
    frontier_store: FrontierCheckpointStore | None
    checkpoint_adapter: CheckpointAdapter | None
    harness_factory: Callable[[], EnvHarness] | None
    on_runs_ingested: Callable[[list[RunRecord]], None] | None
    frontier_summary_fn: Callable[[], str] | None
    extra_coder_tools_fn: (
        Callable[
            [WorkspaceTools],
            tuple[list[dict[str, Any]], dict[str, ExtraToolHandler]],
        ]
        | None
    )

    def __init__(
        self,
        *,
        archive: TemperingArchive,
        run_store: RunStore,
        eval_pool: PersistentEvalPool,
        strategist: ProactiveStrategist,
        auditor: ExecutionAuditor,
        coder_llm_fn: LLMCallable,
        workspace_dir: Path | str,
        config: OrchestratorConfig | None = None,
        frontier_store: FrontierCheckpointStore | None = None,
        checkpoint_adapter: CheckpointAdapter | None = None,
        harness_factory: Callable[[], EnvHarness] | None = None,
        on_runs_ingested: Callable[[list[RunRecord]], None] | None = None,
        frontier_summary_fn: Callable[[], str] | None = None,
        extra_coder_tools_fn: (
            Callable[
                [WorkspaceTools],
                tuple[list[dict[str, Any]], dict[str, ExtraToolHandler]],
            ]
            | None
        ) = None,
    ) -> None: ...
    @property
    def locked_regression_floor(self) -> RegressionFloorSnapshot: ...
    @property
    def incumbent_eval_cache(self) -> dict[IncumbentCacheKey, RunRecord]: ...
    def _select_mode_and_track(self, gen_idx: int) -> tuple[GateMode, TrackKind]: ...
    def wait_pending_benchmark(self) -> None: ...
    def run_generation(self, gen_idx: int) -> GenerationSummary: ...
    def run_campaign(
        self, start_gen: int = 1, num_generations: int = 10
    ) -> list[GenerationSummary]: ...

__all__ = [
    "GenerationSummary",
    "Orchestrator",
    "OrchestratorConfig",
    "benchmark_seeds",
    "dev_seeds",
    "materialize_policy",
    "select_top_checkpoints",
    "split_diag_and_blind_seeds",
    "unseen_seeds",
]
