"""
LOX Synthesis Control Plane (`lox/engine/orchestrator.py`).

Wires the 2.5-role synthesis loop, 2-tier multi-fidelity inner verification,
append-only locked regression floor, hidden blind-seed verification, pre-outer-gate
counterfactual cliff stress probes, Parallel Tempering Archive, anytime-valid
sequential E-value / group-sequential outer gate, frozen benchmark, and
overnight-safe `run_campaign` fault/budget guards.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, cast

import numpy as np

from lox.analytics.unsupervised import build_transition_dag, compute_hazard_cliffs
from lox.author.roles import (
    DiagnosticianCoderSession,
    ExecutionAuditor,
    ExtraToolHandler,
    GenerationContract,
    InnerCheckpoint,
    LLMCallable,
    ProactiveStrategist,
    UsageLedger,
    wrap_llm_with_usage,
)
from lox.author.tools.frontier_tools import (
    FRONTIER_READ_TOOL_SPECS,
    FrontierToolSurface,
)
from lox.author.workspace_tools import WorkspaceTools
from lox.core.records import RunRecord
from lox.datasets.wiki import DEFAULT_WIKI_DB
from lox.db.run_store import RunStore
from lox.db.schema import connect_db, get_schema_markdown
from lox.engine._benchmark import FrozenBenchmarkRunner, benchmark_seeds
from lox.engine._campaign import run_campaign_loop
from lox.engine._inner_loop import run_inner_loop
from lox.engine._verification import (
    RegressionFloorManager,
    call_eval_pool,
    run_pre_gate_stress_probe,
)
from lox.engine.archive import TemperingArchive, TrackKind
from lox.engine.evalue_gate import (
    EValueVerdict,
    GateMethod,
    GateMode,
    IncumbentCacheKey,
    PolicySnapshot,
    run_sequential_evalue_gate,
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
    MIN_DEV_SEEDS_FOR_SPLIT,
    RegressionFloorSnapshot,
)
from lox.env.base import CheckpointAdapter, EnvHarness
from lox.lang.starter import build_clean_option_a_starter
from lox.runner.pool import PersistentEvalPool
from lox.ui.console import ui

_LOG = logging.getLogger(__name__)


def dev_seeds(gen_idx: int, n: int = 32) -> list[int]:
    """Deterministic per-generation inner dev seed cohort."""
    base = 100_000 + int(gen_idx) * 1_000
    return [base + i for i in range(max(0, int(n)))]


def split_diag_and_blind_seeds(
    seeds: list[int], blind_n: int = DEFAULT_BLIND_VERIFY_SEEDS_N
) -> tuple[list[int], list[int]]:
    """
    Deterministically partitions `seeds` into `(diag_seeds, blind_seeds)` while
    preserving relative order. Small cohorts (`len < MIN_DEV_SEEDS_FOR_SPLIT`)
    keep all seeds in `diag_seeds` for backward compatibility.
    """
    seq = list(seeds)
    if len(seq) < MIN_DEV_SEEDS_FOR_SPLIT or int(blind_n) <= 0:
        return seq, []
    eff_blind = max(1, min(int(blind_n), len(seq) - 1))
    return seq[:-eff_blind], seq[-eff_blind:]


def unseen_seeds(gen_idx: int, start_offset: int = 0) -> Iterator[int]:
    """Infinite deterministic stream of strictly unseen outer-gate seeds per generation."""
    base = 10_000_000 + int(gen_idx) * 100_000 + int(start_offset)
    idx = 0
    while True:
        yield base + idx
        idx += 1


def _normalize_skill_filename(name: str) -> str:
    clean = str(name or "").strip()
    if clean.startswith("skills/"):
        clean = clean[len("skills/") :]
    return clean if clean.endswith(".py") else f"{clean}.py"


def materialize_policy(policy: PolicySnapshot, workspace_dir: Path) -> None:
    """Writes `policy.py` and `skills/*.py` cleanly, removing stale skill modules."""
    ws = Path(workspace_dir)
    ws.mkdir(parents=True, exist_ok=True)
    (ws / "policy.py").write_text(policy.policy_code, encoding="utf-8")

    skills_dir = ws / "skills"
    desired: dict[str, str] = {
        _normalize_skill_filename(k): src for k, src in (policy.skills or {}).items()
    }
    if skills_dir.is_dir():
        for existing in list(skills_dir.rglob("*.py")):
            rel = existing.relative_to(skills_dir).as_posix()
            if rel not in desired:
                existing.unlink()
    if desired:
        skills_dir.mkdir(parents=True, exist_ok=True)
        for rel_name, src in desired.items():
            dst = skills_dir / rel_name
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_text(src, encoding="utf-8")


def _sloc_reduction(
    snap: PolicySnapshot,
    *,
    incumbent_loc: int | None,
    incumbent_sloc: int | None,
) -> float:
    if incumbent_sloc is not None and incumbent_sloc > 0:
        return (int(incumbent_sloc) - snap.total_sloc) / float(incumbent_sloc)
    if incumbent_loc is not None and incumbent_loc > 0:
        return (int(incumbent_loc) - snap.total_loc) / float(incumbent_loc)
    return 1.0


def _ckpt_has_exception(c: InnerCheckpoint) -> bool:
    for r in c.dev_runs:
        if str(r.terminal_reason).lower() == "exception":
            return True
        exc_raw = r.aux_metrics.get("policy_exceptions") if r.aux_metrics else None
        if exc_raw is not None and float(exc_raw) > 0.0:
            return True
    return False


def select_top_checkpoints(
    checkpoints: list[InnerCheckpoint],
    k: int = 2,
    *,
    mode: GateMode = "CAPABILITY",
    incumbent_loc: int | None = None,
    incumbent_sloc: int | None = None,
    min_purify_loc_reduction: float = 0.20,
    baseline_mean: float | None = None,
    min_primary_bypass_delta: float = 0.05,
) -> list[InnerCheckpoint]:
    """Selects top-k unique-hash checkpoints ranked by contract pass, score, and primary metric.

    In `CAPABILITY` mode when `baseline_mean` is supplied, a checkpoint whose custom
    contract returned `passed=False` may still reach the outer gate if it strictly
    improves `mean_primary > baseline_mean + min_primary_bypass_delta` with zero
    exceptions, preventing overly strict custom contracts from hiding real depth gains.
    """
    if not checkpoints or int(k) <= 0:
        return []

    def _rank(c: InnerCheckpoint) -> tuple[int, float, float, int]:
        return (
            1 if c.contract_score.passed else 0,
            float(c.contract_score.score),
            float(c.mean_primary),
            -int(c.iteration),
        )

    def _eligible(c: InnerCheckpoint) -> bool:
        if c.contract_score.passed:
            return True
        if mode == "CAPABILITY" and baseline_mean is not None:
            return (
                float(c.mean_primary)
                > float(baseline_mean) + float(min_primary_bypass_delta)
                and not _ckpt_has_exception(c)
            )
        return False

    best_by_hash: dict[str, InnerCheckpoint] = {}
    for ckpt in checkpoints:
        prev = best_by_hash.get(ckpt.policy_hash)
        if prev is None or _rank(ckpt) > _rank(prev):
            best_by_hash[ckpt.policy_hash] = ckpt

    candidates = [c for c in best_by_hash.values() if _eligible(c)]
    if mode == "PURIFY" and (
        (incumbent_sloc is not None and incumbent_sloc > 0)
        or (incumbent_loc is not None and incumbent_loc > 0)
    ):
        candidates = [
            c
            for c in candidates
            if _sloc_reduction(
                c.policy,
                incumbent_loc=incumbent_loc,
                incumbent_sloc=incumbent_sloc,
            )
            >= float(min_purify_loc_reduction)
        ]

    candidates.sort(key=_rank, reverse=True)
    return candidates[: max(1, int(k))]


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
    purify_min_loc_reduction: float = 0.10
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
    enable_llm_auditor: bool = False
    enable_regression_floor: bool | None = None
    pre_gate_probe_ckpts: int = DEFAULT_PRE_GATE_PROBE_CKPTS
    async_frozen_benchmark: bool = False
    enable_feature_incubation: bool = True
    feature_incubation_gens: int = 3
    feature_stall_trigger: int = 3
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


def _verdict_to_dict(verdict: EValueVerdict, policy_hash: str) -> dict[str, Any]:
    return {
        "policy_hash": policy_hash,
        "status": verdict.status,
        "wealth": float(verdict.wealth),
        "reverse_wealth": float(verdict.reverse_wealth),
        "n_pairs": int(verdict.n_pairs),
        "wins": int(verdict.wins),
        "losses": int(verdict.losses),
        "ties": int(verdict.ties),
        "mean_delta": float(verdict.mean_delta),
        "cand_mean_primary": float(verdict.cand_mean_primary),
        "inc_mean_primary": float(verdict.inc_mean_primary),
        "cand_exceptions": int(verdict.cand_exceptions),
        "inc_exceptions": int(verdict.inc_exceptions),
        "reason": verdict.reason,
    }


def _hot_survives_valley(
    verdict: EValueVerdict, cold_mean: float, tolerance: float
) -> bool:
    if verdict.cand_exceptions > 0:
        return False
    tol = max(0.0, float(tolerance))
    cold = float(cold_mean)
    if cold > 1.0:
        # Floor scales relative to depth gained above NetHack's starting Dlvl 1 baseline (1.0)
        # so broken 1.000 zero-descent policies cannot overwrite hot_replica once cold > 1.0.
        floor = max((1.0 - tol) * cold, 1.0 + (1.0 - tol) * (cold - 1.0))
    elif cold > 0.0:
        floor = (1.0 - tol) * cold
    else:
        floor = cold - tol
    return float(verdict.cand_mean_primary) >= floor


class Orchestrator:
    """End-to-end LOX Phase 2 autonomous policy synthesis orchestrator."""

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
    ) -> None:
        self.archive = archive
        self.run_store = run_store
        self.eval_pool = eval_pool
        self.strategist = strategist
        self.auditor = auditor
        self.coder_llm_fn = coder_llm_fn
        self.workspace_dir = Path(workspace_dir).resolve()
        self.config = config if config is not None else OrchestratorConfig()
        self.frontier_store = frontier_store
        self.checkpoint_adapter = checkpoint_adapter
        self.harness_factory = harness_factory
        self.on_runs_ingested = on_runs_ingested
        self.frontier_summary_fn = frontier_summary_fn
        self.extra_coder_tools_fn = extra_coder_tools_fn

        self._reg_floor_mgr = RegressionFloorManager()
        self._incumbent_cache: dict[IncumbentCacheKey, RunRecord] = {}
        self._benchmark_runner = FrozenBenchmarkRunner()
        self._incubation_action: str = ""
        self._incubation_gens_left: int = 0
        starter_code, starter_skills = build_clean_option_a_starter()
        self._gen0_snapshot = PolicySnapshot(
            policy_code=starter_code, skills=starter_skills
        )

    @property
    def locked_regression_floor(self) -> RegressionFloorSnapshot:
        return self._reg_floor_mgr.snapshot

    @property
    def incumbent_eval_cache(self) -> dict[IncumbentCacheKey, RunRecord]:
        return self._incumbent_cache

    def _select_mode_and_track(self, gen_idx: int) -> tuple[GateMode, TrackKind]:
        _ = gen_idx
        purify_due = (
            self.archive.promotions_since_purify
            >= max(1, int(self.config.purify_interval))
            and float(self.archive.cold_trunk.primary_metric) > 1.5
        )
        if purify_due:
            return "PURIFY", "COLD"
        track: TrackKind = (
            "HOT"
            if self.archive.gens_since_promotion
            >= max(1, int(self.config.hot_stall_threshold))
            else "COLD"
        )
        return "CAPABILITY", track

    def wait_pending_benchmark(self) -> None:
        self._benchmark_runner.wait_pending()

    def _prune_incumbent_cache(self, active_hash: str) -> None:
        if len(self._incumbent_cache) <= 4096:
            return
        self._incumbent_cache = {
            k: v for k, v in self._incumbent_cache.items() if k[0] == active_hash
        }

    def _build_frontier_surface(
        self,
        tools: WorkspaceTools,
        parent_snap: PolicySnapshot,
    ) -> FrontierToolSurface | None:
        if self.frontier_store is None or self.checkpoint_adapter is None:
            return None
        h_fn = self.harness_factory
        if h_fn is None:
            adapter = self.checkpoint_adapter
            make_h = getattr(adapter, "make_harness", None)
            if not callable(make_h):
                return None
            h_fn = cast(
                Callable[[], EnvHarness],
                lambda: make_h(max_steps=self.config.max_steps),
            )
        return FrontierToolSurface(
            store=self.frontier_store,
            adapter=self.checkpoint_adapter,
            harness_factory=h_fn,
            workspace_tools=tools,
            baseline_policy=parent_snap,
        )

    def _resolve_frontier_summary(self) -> str:
        if self.frontier_summary_fn is not None:
            return str(self.frontier_summary_fn() or "")
        if self.frontier_store is not None and self.checkpoint_adapter is not None:
            fp = self.checkpoint_adapter.options_fingerprint(None)  # type: ignore[arg-type]
            return self.frontier_store.format_summary(
                self.checkpoint_adapter.env_id, fp
            )
        return ""

    def run_generation(self, gen_idx: int) -> GenerationSummary:
        t0 = time.monotonic()
        cfg = self.config
        mode, track = self._select_mode_and_track(gen_idx)
        parent_policy = self.archive.get_parent(track)
        parent_snap = parent_policy.to_snapshot()
        parent_hash = parent_policy.policy_hash
        cold_snap = self.archive.cold_trunk.to_snapshot()
        cold_hash = self.archive.cold_trunk.policy_hash

        materialize_policy(parent_snap, self.workspace_dir)
        self.run_store.clear_generation_iterations(gen_idx)

        ledger = UsageLedger()
        orig_strat_llm = self.strategist.llm_fn
        orig_aud_llm = self.auditor.llm_fn
        self.strategist.llm_fn = wrap_llm_with_usage(orig_strat_llm, ledger)
        self.auditor.llm_fn = wrap_llm_with_usage(orig_aud_llm, ledger)
        wrapped_coder_llm = wrap_llm_with_usage(self.coder_llm_fn, ledger)

        enable_reg_floor = (
            bool(cfg.enable_regression_floor)
            if cfg.enable_regression_floor is not None
            else (self.checkpoint_adapter is not None)
        )

        contract: GenerationContract | None = None
        baseline_mean = float(parent_policy.primary_metric)
        inner_iterations = 0
        inner_exit_reason = "NOT_STARTED"
        checkpoints_evaluated = 0
        promoted = False
        hot_updated = False
        verdicts_dicts: list[dict[str, Any]] = []
        verdicts_strs: list[str] = []

        try:
            # Ensure any async frozen benchmark from the previous generation finishes
            # before reusing `eval_pool` or writing to DuckDB.
            self.wait_pending_benchmark()

            # 1. Baseline & paired diagnostic/blind rollouts (disjoint seed bands)
            base_seed_list = [
                50_000 + int(gen_idx) * 1_000 + i
                for i in range(max(1, int(cfg.base_seeds_n)))
            ]
            dev_seed_list = dev_seeds(gen_idx, n=cfg.dev_seeds_n)
            diag_seeds, blind_seeds = split_diag_and_blind_seeds(
                dev_seed_list, blind_n=cfg.blind_verify_seeds_n
            )

            base_runs = call_eval_pool(
                self.eval_pool,
                parent_snap.policy_code,
                base_seed_list,
                skills=parent_snap.skills,
                max_steps=cfg.max_steps,
                cohort_id=f"base_g{gen_idx}_{parent_hash[:8]}",
                store_replay_bytes=True,
                steps_per_dlvl=cfg.steps_per_dlvl,
                hard_max_steps=cfg.hard_max_steps,
                trace_calls=True,
            )
            self.run_store.save_cohort(
                base_runs,
                cohort_id=f"base_g{gen_idx}_{parent_hash[:8]}",
                generation=gen_idx,
                store_replay_bytes=True,
            )
            if base_runs:
                baseline_mean = float(
                    np.mean([float(r.primary_metric) for r in base_runs])
                )
            if track == "COLD" and parent_hash == cold_hash and base_runs:
                self.archive.update_cold_baseline(base_runs, generation=gen_idx)

            base_diag_runs = (
                call_eval_pool(
                    self.eval_pool,
                    parent_snap.policy_code,
                    diag_seeds,
                    skills=parent_snap.skills,
                    max_steps=cfg.max_steps,
                    cohort_id=f"basediag_g{gen_idx}_{parent_hash[:8]}",
                    store_replay_bytes=True,
                    steps_per_dlvl=cfg.steps_per_dlvl,
                    hard_max_steps=cfg.hard_max_steps,
                    trace_calls=True,
                )
                if diag_seeds
                else []
            )
            for dr in base_diag_runs:
                if dr.action_bytes:
                    self.run_store.register_ephemeral_run(dr)

            base_blind_runs = (
                call_eval_pool(
                    self.eval_pool,
                    parent_snap.policy_code,
                    blind_seeds,
                    skills=parent_snap.skills,
                    max_steps=cfg.max_steps,
                    cohort_id=f"baseblind_g{gen_idx}_{parent_hash[:8]}",
                    store_replay_bytes=False,
                    steps_per_dlvl=cfg.steps_per_dlvl,
                    hard_max_steps=cfg.hard_max_steps,
                    trace_calls=False,
                )
                if blind_seeds
                else []
            )

            if enable_reg_floor:
                self._reg_floor_mgr.update_from_incumbent(
                    self.archive.cold_trunk.to_snapshot(),
                    gen_idx=gen_idx,
                    frontier_store=self.frontier_store,
                    checkpoint_adapter=self.checkpoint_adapter,
                    role=cfg.role,
                )

            hazard_cliffs = compute_hazard_cliffs(base_runs)
            transition_dag = build_transition_dag(base_runs)

            if self.frontier_store is not None and self.checkpoint_adapter is not None:
                self.frontier_store.ingest_self_runs(
                    base_runs,
                    self.checkpoint_adapter,
                    gen_idx=gen_idx,
                    hazard_cliffs=hazard_cliffs,
                )

            # 2. Build shared workspace & frontier tool surfaces
            tools = WorkspaceTools(
                workspace_dir=self.workspace_dir,
                run_store=self.run_store,
                eval_pool=self.eval_pool,
                wiki_db_path=cfg.wiki_db_path,
                cohort_runs=base_diag_runs if base_diag_runs else base_runs,
                smoke_seed=cfg.smoke_seed,
                smoke_steps=cfg.smoke_steps,
                role=cfg.role,
                auto_validate=True,
                fast_edit_check=True,
            )
            frontier_surface = self._build_frontier_surface(tools, parent_snap)
            frontier_specs: list[dict[str, Any]] = []
            frontier_handlers: dict[str, Any] = {}
            strat_specs: list[dict[str, Any]] = []
            strat_handlers: dict[str, Any] = {}
            if frontier_surface is not None:
                f_specs, f_handlers = frontier_surface.as_extra_coder_tools()
                frontier_specs = list(f_specs)
                frontier_handlers = dict(f_handlers)
                read_names = {s["function"]["name"] for s in FRONTIER_READ_TOOL_SPECS}
                strat_specs = [
                    s for s in f_specs if s["function"]["name"] in read_names
                ]
                strat_handlers = {
                    k: v for k, v in f_handlers.items() if k in read_names
                }

            recent_history = self.run_store.format_recent_history(limit=10)
            if self.archive.gens_since_promotion >= 2:
                try:
                    cur_d = max(1, int(baseline_mean))
                    con_ex = connect_db(self.run_store.db_path, read_only=True)
                    try:
                        ex_rows = con_ex.execute(
                            """
                            SELECT role, max_depth, turns, score, end_reason,
                                   substr(coalesce(summary_digest,''), 1, 260)
                            FROM expert_runs
                            WHERE source != 'nle_reference'
                              AND run_id NOT LIKE 'nle_ref_trace_%'
                              AND max_depth >= ? AND max_depth <= ?
                            ORDER BY max_depth ASC, score DESC
                            LIMIT 5
                            """,
                            [cur_d + 1, cur_d + 5],
                        ).fetchall()
                    finally:
                        con_ex.close()
                    if ex_rows:
                        ex_lines = [
                            "### Real Human Reference Contrast (stalled >=2 gens; next depth tier)"
                        ]
                        for rl, md, tn, sc, er, dig in ex_rows:
                            ex_lines.append(
                                f"- {rl} depth={md} turns={tn} score={sc} end={er} | {dig.replace(chr(10), ' ')}"
                            )
                        recent_history = (
                            recent_history + "\n\n" + "\n".join(ex_lines)
                        ).strip()
                except Exception as exc:
                    _LOG.warning("Failed loading expert_runs stall contrast: %s", exc)
            archive_summary = self.archive.format_summary()
            frontier_summary = self._resolve_frontier_summary()
            schema_md = get_schema_markdown(db_path=self.run_store.db_path)

            # 3. Role 1: ProactiveStrategist
            ui.phase(
                "STRAT",
                f"Gen {gen_idx} mode={mode} track={track} parent={parent_hash[:8]} base={baseline_mean:.3f}",
            )
            contract = self.strategist.plan(
                mode=mode,
                parent_policy=parent_policy,
                hazard_cliffs=hazard_cliffs,
                transition_dag=transition_dag,
                tools=tools,
                base_runs=base_runs,
                frontier_summary=frontier_summary,
                recent_history=recent_history,
                archive_summary=archive_summary,
                track=track,
                gens_since_promotion=self.archive.gens_since_promotion,
                schema_md=schema_md,
                extra_tool_specs=strat_specs or None,
                extra_tool_handlers=strat_handlers or None,
                base_dev_runs=base_diag_runs if base_diag_runs else None,
            )

            # 4. Role 2 + 0.5: 2-Tier Inner Coder-Auditor Loop
            coder = DiagnosticianCoderSession(
                contract=contract,
                base_runs=base_runs,
                llm_fn=wrapped_coder_llm,
                max_turns_per_step=cfg.coder_max_turns_per_step,
                recent_history=recent_history,
                archive_summary=archive_summary,
                frontier_summary=frontier_summary,
                schema_md=schema_md,
            )
            inner_out = run_inner_loop(
                gen_idx=gen_idx,
                mode=mode,
                parent_snap=parent_snap,
                contract=contract,
                coder=coder,
                auditor=self.auditor,
                tools=tools,
                eval_pool=self.eval_pool,
                run_store=self.run_store,
                workspace_dir=self.workspace_dir,
                diag_seeds=diag_seeds,
                blind_seeds=blind_seeds,
                base_diag_runs=base_diag_runs,
                base_blind_runs=base_blind_runs,
                hazard_cliffs=hazard_cliffs,
                reg_floor_mgr=self._reg_floor_mgr,
                enable_reg_floor=enable_reg_floor,
                frontier_store=self.frontier_store,
                checkpoint_adapter=self.checkpoint_adapter,
                harness_factory=self.harness_factory,
                materialize_fn=materialize_policy,
                max_inner_iters=cfg.max_inner_iters,
                pilot_seeds_n=cfg.pilot_seeds_n,
                max_steps=cfg.max_steps,
                steps_per_dlvl=cfg.steps_per_dlvl,
                hard_max_steps=cfg.hard_max_steps,
                smoke_seed=cfg.smoke_seed,
                smoke_steps=cfg.smoke_steps,
                role=cfg.role,
                max_policy_sloc=cfg.max_policy_sloc,
                max_skill_sloc=cfg.max_skill_sloc,
                purify_min_loc_reduction=cfg.purify_min_loc_reduction,
                auditor_min_frac=cfg.auditor_min_frac,
                always_audit_passes=cfg.always_audit_passes,
                enable_llm_auditor=cfg.enable_llm_auditor,
                plateau_patience=cfg.plateau_patience,
                extra_coder_specs=frontier_specs or None,
                extra_coder_handlers=frontier_handlers or None,
                extra_coder_tools_fn=self.extra_coder_tools_fn,
            )
            inner_iterations = inner_out.iterations
            inner_exit_reason = inner_out.exit_reason

            if self.on_runs_ingested is not None and (
                base_runs or inner_out.all_diag_runs
            ):
                self.on_runs_ingested(base_runs + inner_out.all_diag_runs)

            if (
                self.frontier_store is not None
                and self.checkpoint_adapter is not None
                and inner_out.best_checkpoint is not None
            ):
                self.frontier_store.ingest_self_runs(
                    inner_out.best_checkpoint.dev_runs,
                    self.checkpoint_adapter,
                    gen_idx=gen_idx,
                    hazard_cliffs=hazard_cliffs,
                )

            # 5. Finalist Selection, Pre-Gate Cliff Stress Probe, and Sequential E-Value Outer Gate
            if (
                track == "COLD"
                and inner_exit_reason == "NO_OP"
                and not any(c.contract_score.passed for c in inner_out.checkpoints)
            ):
                top_ckpts = []
            else:
                paired_baseline_mean = (
                    float(np.mean([float(r.primary_metric) for r in base_diag_runs]))
                    if base_diag_runs
                    else baseline_mean
                )
                top_ckpts = select_top_checkpoints(
                    inner_out.checkpoints,
                    k=cfg.top_checkpoints_k,
                    mode=mode,
                    incumbent_loc=self.archive.cold_trunk.total_loc,
                    incumbent_sloc=cold_snap.total_sloc,
                    min_purify_loc_reduction=cfg.purify_min_loc_reduction,
                    baseline_mean=paired_baseline_mean,
                )

            self._prune_incumbent_cache(cold_hash)
            promoted_ckpt: InnerCheckpoint | None = None
            promoted_verdict: EValueVerdict | None = None
            non_promoted: list[tuple[InnerCheckpoint, EValueVerdict]] = []

            n_finalists = max(1, len(top_ckpts))
            per_finalist_alpha = cfg.evalue_alpha / float(n_finalists)
            for finalist_idx, ckpt in enumerate(top_ckpts):
                if (
                    self.frontier_store is not None
                    and self.checkpoint_adapter is not None
                    and cfg.pre_gate_probe_ckpts > 0
                ):
                    probe_ok, probe_msg = run_pre_gate_stress_probe(
                        ckpt.policy,
                        cold_snap,
                        frontier_store=self.frontier_store,
                        checkpoint_adapter=self.checkpoint_adapter,
                        harness_factory=self.harness_factory,
                        run_store=self.run_store,
                        target_cliff_id=contract.target_cliff_id,
                        max_ckpts=cfg.pre_gate_probe_ckpts,
                    )
                    if not probe_ok:
                        ui.warn(
                            f"[pre-gate probe] Finalist `{ckpt.policy_hash[:8]}` blocked: {probe_msg}"
                        )
                        verdicts_strs.append(f"PROBE_REJECT({ckpt.policy_hash[:8]})")
                        continue

                checkpoints_evaluated += 1
                verdict = run_sequential_evalue_gate(
                    ckpt.policy,
                    cold_snap,
                    self.eval_pool,
                    unseen_seeds(
                        gen_idx,
                        start_offset=finalist_idx * max(1, int(cfg.evalue_max_n)),
                    ),
                    mode=mode,
                    gate_method=cfg.evalue_gate_method,
                    alpha=per_finalist_alpha,
                    beta=cfg.evalue_beta,
                    batch_size=cfg.evalue_batch_size,
                    max_n=cfg.evalue_max_n,
                    max_steps=cfg.max_steps,
                    scale_r=cfg.evalue_scale_r,
                    midcheck_n=cfg.evalue_midcheck_n,
                    midcheck_min_t=cfg.evalue_midcheck_min_t,
                    non_inferiority_margin=cfg.purify_non_inferiority_margin,
                    min_purify_loc_reduction=cfg.purify_min_loc_reduction,
                    use_tiebreaker=cfg.evalue_use_tiebreaker,
                    store_replay_bytes=False,
                    incumbent_cache=self._incumbent_cache,
                    trace_calls=False,
                )
                verdicts_dicts.append(_verdict_to_dict(verdict, ckpt.policy_hash))
                verdicts_strs.append(
                    f"{verdict.status}(W={verdict.wealth:.2f},n={verdict.n_pairs},d={verdict.mean_delta:+.3f})"
                )

                if verdict.status == "PROMOTE":
                    promoted_ckpt = ckpt
                    promoted_verdict = verdict
                    break

                self.archive.maybe_insert_diverse_frontier(
                    ckpt.policy, verdict, generation=gen_idx
                )
                non_promoted.append((ckpt, verdict))

            # 6. Parallel Tempering Archive Update + Workspace Sync
            if promoted_ckpt is not None and promoted_verdict is not None:
                self.archive.promote_to_cold_trunk(
                    promoted_ckpt.policy,
                    promoted_verdict,
                    generation=gen_idx,
                    mode=mode,
                )
                promoted = True
                self._incubation_action = ""
                self._incubation_gens_left = 0
                if enable_reg_floor:
                    self._reg_floor_mgr.update_from_incumbent(
                        promoted_ckpt.policy,
                        gen_idx=gen_idx,
                        frontier_store=self.frontier_store,
                        checkpoint_adapter=self.checkpoint_adapter,
                        role=cfg.role,
                    )
                if self.on_runs_ingested is not None and promoted_verdict.cand_runs:
                    self.on_runs_ingested(promoted_verdict.cand_runs)
                ui.success(
                    f"Gen {gen_idx} PROMOTED `{promoted_ckpt.policy_hash[:8]}` "
                    f"({promoted_verdict.cand_mean_primary:.3f} vs {promoted_verdict.inc_mean_primary:.3f})",
                    tag="GATE",
                )
            else:
                if track == "HOT" and non_promoted:
                    cold_mean_now = float(self.archive.cold_trunk.primary_metric)
                    surviving = [
                        (ck, v)
                        for ck, v in non_promoted
                        if _hot_survives_valley(
                            v, cold_mean_now, cfg.hot_valley_tolerance
                        )
                    ]
                    if surviving:
                        best_hot_ckpt, best_hot_v = max(
                            surviving,
                            key=lambda item: (
                                float(item[1].mean_delta),
                                float(item[1].cand_mean_primary),
                            ),
                        )
                        self.archive.update_hot_replica(
                            best_hot_ckpt.policy, best_hot_v, generation=gen_idx
                        )
                        hot_updated = True
                        self._incubation_action = ""
                        self._incubation_gens_left = 0
                # Option B: Protected FEATURE incubation branch for untouched native actions.
                # Lets an orthogonal new capability (e.g. PICKUP, WIELD, PRAY) mature on
                # hot_replica for up to `feature_incubation_gens` gens if it executes the
                # target action cleanly (0 exceptions, no catastrophic collapse).
                incubated = False
                tgt_act = str(getattr(contract, "target_action", "") or "").strip().upper()
                if (
                    not hot_updated
                    and mode == "CAPABILITY"
                    and cfg.enable_feature_incubation
                    and tgt_act
                    and inner_out.checkpoints
                ):
                    if tgt_act != self._incubation_action:
                        self._incubation_action = tgt_act
                        self._incubation_gens_left = max(1, int(cfg.feature_incubation_gens))
                    cold_floor = 0.50 * float(self.archive.cold_trunk.primary_metric)

                    def _uses_target_action(ck: InnerCheckpoint) -> bool:
                        for rr in ck.dev_runs:
                            for ak, av in (rr.action_hist or {}).items():
                                if int(av) <= 0:
                                    continue
                                head = (
                                    ak.split("(", 1)[1].split(",", 1)[0].strip().upper()
                                    if ak.startswith("seq(")
                                    else str(ak).strip().upper()
                                )
                                if head == tgt_act:
                                    return True
                        return False

                    inc_cands = [
                        ck
                        for ck in inner_out.checkpoints
                        if not _ckpt_has_exception(ck)
                        and float(ck.mean_primary) >= cold_floor
                        and _uses_target_action(ck)
                    ]
                    if inc_cands and self._incubation_gens_left > 0:
                        best_inc = max(inc_cands, key=lambda ck: float(ck.mean_primary))
                        inc_verdict = EValueVerdict(
                            status="REJECT_MAX_N",
                            wealth=0.0,
                            reverse_wealth=0.0,
                            n_pairs=len(best_inc.dev_runs),
                            wins=0,
                            losses=0,
                            ties=0,
                            mean_delta=float(best_inc.mean_primary)
                            - float(self.archive.cold_trunk.primary_metric),
                            cand_mean_primary=float(best_inc.mean_primary),
                            inc_mean_primary=float(self.archive.cold_trunk.primary_metric),
                            cand_exceptions=0,
                            inc_exceptions=0,
                            reason=f"FEATURE incubation ({tgt_act}, {self._incubation_gens_left} gen(s) left)",
                            cand_runs=list(best_inc.dev_runs),
                            inc_runs=[],
                        )
                        self.archive.update_hot_replica(
                            best_inc.policy, inc_verdict, generation=gen_idx
                        )
                        hot_updated = True
                        incubated = True
                        self._incubation_gens_left -= 1
                        ui.info(
                            f"[feature incubate] Kept `{best_inc.policy_hash[:8]}` on HOT "
                            f"using `{tgt_act}` (mean={best_inc.mean_primary:.3f}, left={self._incubation_gens_left})"
                        )
                    elif self._incubation_gens_left <= 0:
                        self._incubation_action = ""

                if mode == "PURIFY":
                    self.archive.record_purify_failed(interval=cfg.purify_interval)
                if not incubated:
                    self.archive.record_no_change(
                        generation=gen_idx,
                        hot_reset_after_stalls=cfg.hot_reset_after_stalls,
                    )

            materialize_policy(
                self.archive.cold_trunk.to_snapshot(), self.workspace_dir
            )

            # 7. Frozen Benchmark + Generation Event Persistence
            cold_snap_after = self.archive.cold_trunk.to_snapshot()
            if cfg.async_frozen_benchmark:
                self.run_store.save_generation_event(
                    gen_idx=gen_idx,
                    mode=mode,
                    track=track,
                    parent_hash=parent_hash,
                    baseline_mean_primary=baseline_mean,
                    target_cliff_id=contract.target_cliff_id,
                    strategic_brief=contract.strategic_brief,
                    contract_code=contract.contract_code,
                    inner_iterations=inner_iterations,
                    inner_exit_reason=inner_exit_reason,
                    checkpoints_evaluated=checkpoints_evaluated,
                    promoted=promoted,
                    hot_updated=hot_updated,
                    verdicts=verdicts_dicts,
                    usage_summary=ledger.to_dict(),
                )
                cold_bp, _cold_p95, gen0_bp, _gen0_p95, delta = (
                    self._benchmark_runner.run(
                        gen_idx=gen_idx,
                        promoted=promoted,
                        cold_snap=cold_snap_after,
                        gen0_snap=self._gen0_snapshot,
                        eval_pool=self.eval_pool,
                        run_store=self.run_store,
                        benchmark_seeds_n=cfg.benchmark_seeds_n,
                        max_steps=cfg.max_steps,
                        steps_per_dlvl=cfg.steps_per_dlvl,
                        hard_max_steps=cfg.hard_max_steps,
                        async_mode=True,
                    )
                )
            else:
                cold_bp, cold_p95, gen0_bp, gen0_p95, delta = (
                    self._benchmark_runner.run(
                        gen_idx=gen_idx,
                        promoted=promoted,
                        cold_snap=cold_snap_after,
                        gen0_snap=self._gen0_snapshot,
                        eval_pool=self.eval_pool,
                        run_store=self.run_store,
                        benchmark_seeds_n=cfg.benchmark_seeds_n,
                        max_steps=cfg.max_steps,
                        steps_per_dlvl=cfg.steps_per_dlvl,
                        hard_max_steps=cfg.hard_max_steps,
                        async_mode=False,
                    )
                )
                self.run_store.save_generation_event(
                    gen_idx=gen_idx,
                    mode=mode,
                    track=track,
                    parent_hash=parent_hash,
                    baseline_mean_primary=baseline_mean,
                    target_cliff_id=contract.target_cliff_id,
                    strategic_brief=contract.strategic_brief,
                    contract_code=contract.contract_code,
                    inner_iterations=inner_iterations,
                    inner_exit_reason=inner_exit_reason,
                    checkpoints_evaluated=checkpoints_evaluated,
                    promoted=promoted,
                    hot_updated=hot_updated,
                    verdicts=verdicts_dicts,
                    usage_summary=ledger.to_dict(),
                    cold_benchmark_primary=cold_bp,
                    cold_benchmark_p95=cold_p95,
                    gen0_benchmark_primary=gen0_bp,
                    gen0_benchmark_p95=gen0_p95,
                    cold_vs_gen0_delta=delta,
                )

            return GenerationSummary(
                gen_idx=gen_idx,
                mode=mode,
                track=track,
                parent_hash=parent_hash,
                baseline_mean_primary=baseline_mean,
                contract_brief=contract.strategic_brief,
                inner_iterations=inner_iterations,
                inner_exit_reason=inner_exit_reason,
                checkpoints_evaluated=checkpoints_evaluated,
                promoted=promoted,
                hot_updated=hot_updated,
                verdicts=verdicts_strs,
                cold_trunk_hash=self.archive.cold_trunk.policy_hash,
                cold_trunk_primary=self.archive.cold_trunk.primary_metric,
                hot_replica_hash=self.archive.hot_replica.policy_hash,
                hot_replica_primary=self.archive.hot_replica.primary_metric,
                gens_since_promotion=self.archive.gens_since_promotion,
                cold_benchmark_primary=cold_bp,
                gen0_benchmark_primary=gen0_bp,
                cold_vs_gen0_delta=delta,
                cost_usd=float(ledger.cost_usd),
                elapsed_secs=max(1e-6, time.monotonic() - t0),
                error=None,
            )
        except Exception as exc:
            try:
                self.run_store.save_generation_event(
                    gen_idx=gen_idx,
                    mode=mode,
                    track=track,
                    parent_hash=parent_hash,
                    baseline_mean_primary=baseline_mean,
                    target_cliff_id=contract.target_cliff_id if contract else "",
                    strategic_brief=contract.strategic_brief if contract else "",
                    contract_code=contract.contract_code if contract else "",
                    inner_iterations=inner_iterations,
                    inner_exit_reason=f"ABORTED:{type(exc).__name__}",
                    checkpoints_evaluated=checkpoints_evaluated,
                    promoted=False,
                    hot_updated=False,
                    verdicts=verdicts_dicts,
                    usage_summary=ledger.to_dict(),
                )
            except Exception as persist_exc:
                _LOG.warning(
                    "Failed persisting ABORTED generation %d event: %s",
                    gen_idx,
                    persist_exc,
                )
            raise
        finally:
            self.strategist.llm_fn = orig_strat_llm
            self.auditor.llm_fn = orig_aud_llm

    def run_campaign(
        self, start_gen: int = 1, num_generations: int = 10
    ) -> list[GenerationSummary]:
        return cast(
            list[GenerationSummary],
            run_campaign_loop(
                self, start_gen=start_gen, num_generations=num_generations
            ),
        )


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
