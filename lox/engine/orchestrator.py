"""
LOX Campaign Orchestrator ("Hard Code Nothing").

Implements the 2.5-Role Synthesis Loop + Parallel Tempering Archive + Anytime-Valid
Sequential E-Value Outer Gate:
- Every 5th generation (`gen_idx % 5 == 0`): `PURIFY` (compression & dead-code cleanup).
- When `cold_trunk` stalls for >= 2 generations: `HOT` replica track tolerating `-50%`
  structural valleys across generations without corrupting `cold_trunk`.
- Inner loop (`DiagnosticianCoder` <-> `ExecutionAuditor`) is unconstrained with zero
  promotion gate and mechanical execution-witness filtering + mechanical `SATISFIED` exit.
- Outer gate evaluates only the top `k=2` inner checkpoints on strictly unseen paired seeds
  from `step = 0` using `run_sequential_evalue_gate` (never consuming checkpoints/reference
  trajectories).
- Writes ZERO rows to the legacy `ticks` table.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from lox.analytics.unsupervised import (
    build_transition_dag,
    compute_hazard_cliffs,
)
from lox.author.roles import (
    AuditFinding,
    DiagnosticianCoderSession,
    ExecutionAuditor,
    ExtraToolHandler,
    InnerCheckpoint,
    LLMCallable,
    ProactiveStrategist,
    UsageLedger,
    execute_contract,
    filter_by_execution_witness,
    validate_contract_callable,
    wrap_llm_with_usage,
)
from lox.author.tools.frontier_tools import (
    FRONTIER_READ_TOOL_SPECS,
    FrontierToolSurface,
)
from lox.author.workspace_tools import WorkspaceTools
from lox.core.records import RunRecord, compute_policy_hash
from lox.datasets.wiki import DEFAULT_WIKI_DB
from lox.db.run_store import RunStore
from lox.db.schema import get_schema_markdown
from lox.engine.archive import TemperingArchive, TrackKind
from lox.engine.evalue_gate import (
    EValueVerdict,
    GateMethod,
    GateMode,
    PolicySnapshot,
    run_sequential_evalue_gate,
)
from lox.engine.frontier_store import FrontierCheckpointStore
from lox.env.base import CheckpointAdapter, EnvHarness
from lox.env.nethack.adapter import NetHackCheckpointAdapter
from lox.lang.bundle import write_skills_dir
from lox.lang.validate import validate_workspace
from lox.runner.pool import PersistentEvalPool
from lox.ui.console import ui

_LOG = logging.getLogger(__name__)


def dev_seeds(gen_idx: int, n: int = 32) -> list[int]:
    """Deterministic per-generation dev/baseline seed cohort (strictly disjoint from unseen)."""
    base = 100_000 + int(gen_idx) * 1_000
    return [base + i for i in range(max(1, int(n)))]


def benchmark_seeds(n: int = 128) -> list[int]:
    """Fixed disjoint frozen Gen-0 benchmark seeds (90M range)."""
    return [90_000_000 + i for i in range(max(1, int(n)))]


def unseen_seeds(gen_idx: int, start_offset: int = 0) -> Iterator[int]:
    """Infinite stream of strictly unseen paired seeds for the outer E-value gate."""
    base = 10_000_000 + int(gen_idx) * 100_000 + int(start_offset)
    idx = 0
    while True:
        yield base + idx
        idx += 1


def materialize_policy(policy: PolicySnapshot, workspace_dir: Path) -> None:
    """Writes `policy.py` and synced `skills/` cleanly into `workspace_dir`."""
    workspace_dir.mkdir(parents=True, exist_ok=True)
    pol_text = policy.policy_code.rstrip() + "\n"
    (workspace_dir / "policy.py").write_text(pol_text, encoding="utf-8")
    write_skills_dir(workspace_dir / "skills", policy.skills, sync=True)


def select_top_checkpoints(
    checkpoints: list[InnerCheckpoint],
    k: int = 2,
    *,
    mode: GateMode = "CAPABILITY",
    incumbent_loc: int | None = None,
    incumbent_sloc: int | None = None,
    min_purify_loc_reduction: float = 0.20,
) -> list[InnerCheckpoint]:
    """
    Selects up to `k` distinct-by-hash peak checkpoints from the inner loop:
    1. Best acceptance-contract checkpoint (`passed`, `contract_score.score`, `mean_primary`)
    2. Highest `mean_primary` checkpoint (`mean_primary`, `contract_score.score`)
    In `PURIFY` mode, prefers checkpoints meeting the required LOC & SLOC compression ratio
    when any exist so outer-gate finalists don't automatically bounce off `REJECT_PURIFY_LOC`.
    Never blindly trusts only the final iteration.
    """
    if not checkpoints:
        return []
    k_lim = max(1, int(k))
    # Deduplicate by policy_hash keeping the highest mean_primary entry for each hash
    by_hash: dict[str, InnerCheckpoint] = {}
    for ckpt in checkpoints:
        prev = by_hash.get(ckpt.policy_hash)
        if prev is None or (ckpt.mean_primary, ckpt.contract_score.score) > (
            prev.mean_primary,
            prev.contract_score.score,
        ):
            by_hash[ckpt.policy_hash] = ckpt
    pool = list(by_hash.values())

    if mode == "PURIFY" and incumbent_loc is not None and incumbent_loc > 0:
        safe_inc = max(1, int(incumbent_loc))
        safe_inc_sloc = max(
            1, int(incumbent_sloc) if incumbent_sloc is not None else safe_inc
        )
        eligible = [
            c
            for c in pool
            if min(
                1.0 - (float(c.policy.total_loc) / float(safe_inc)),
                1.0 - (float(c.policy.total_sloc) / float(safe_inc_sloc)),
            )
            >= float(min_purify_loc_reduction)
        ]
        if eligible:
            pool = eligible

    selected: list[InnerCheckpoint] = []
    seen: set[str] = set()

    best_contract = max(
        pool,
        key=lambda c: (
            1 if c.contract_score.passed else 0,
            c.contract_score.score,
            c.mean_primary,
            -c.iteration,
        ),
    )
    selected.append(best_contract)
    seen.add(best_contract.policy_hash)

    if len(selected) < k_lim:
        for cand in sorted(
            pool,
            key=lambda c: (c.mean_primary, c.contract_score.score, -c.iteration),
            reverse=True,
        ):
            if cand.policy_hash not in seen:
                selected.append(cand)
                seen.add(cand.policy_hash)
                if len(selected) >= k_lim:
                    break

    return selected


@dataclass(frozen=True)
class OrchestratorConfig:
    """Runtime hyperparameters for `Orchestrator`."""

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


@dataclass(frozen=True)
class GenerationSummary:
    """Structured telemetry summary emitted at the end of each generation."""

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


class Orchestrator:
    """
    End-to-end LOX Synthesis Orchestrator combining:
    - Parallel Tempering Archive (`cold_trunk`, `hot_replica`, diverse `frontier_archive`)
    - Unsupervised Analytics (`HazardCliff`, `TransitionDAG`)
    - 2.5-Role Loop (`ProactiveStrategist`, `DiagnosticianCoderSession`, `ExecutionAuditor`)
    - Anytime-Valid Sequential E-Value Outer Gate (`run_sequential_evalue_gate`)
    """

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
        self.config = config or OrchestratorConfig()
        self.frontier_store = frontier_store
        self.checkpoint_adapter = checkpoint_adapter
        self.harness_factory = harness_factory
        self.on_runs_ingested = on_runs_ingested
        self.frontier_summary_fn = frontier_summary_fn
        self.extra_coder_tools_fn = extra_coder_tools_fn
        self._gen0_bench_stats: tuple[float, float] | None = None
        self._cold_bench_hash: str = ""
        self._cold_bench_stats: tuple[float, float] | None = None

    def _run_benchmark_cohort(
        self,
        snap: PolicySnapshot,
        seeds: list[int],
        *,
        cohort_id: str,
        gen_idx: int,
        max_steps: int,
    ) -> tuple[float, float]:
        runs = self.eval_pool.evaluate(
            policy_code=snap.policy_code,
            seeds=seeds,
            skills=snap.skills,
            max_steps=max_steps,
            cohort_id=cohort_id,
            store_replay_bytes=False,
        )
        self.run_store.save_cohort(
            runs,
            cohort_id=cohort_id,
            generation=gen_idx,
            store_replay_bytes=False,
        )
        vals = [float(r.primary_metric) for r in runs]
        if not vals:
            return 0.0, 0.0
        return float(np.mean(vals)), float(np.percentile(vals, 95))

    def _update_frozen_benchmark(
        self,
        *,
        gen_idx: int,
        cfg: OrchestratorConfig,
        promoted: bool,
    ) -> tuple[float | None, float | None, float | None, float | None, float | None]:
        n_bench = int(cfg.benchmark_seeds_n)
        if n_bench <= 0:
            return None, None, None, None, None
        from lox.db.schema import connect_db
        from lox.lang.starter import build_clean_option_a_starter

        b_seeds = benchmark_seeds(n_bench)
        # 1. Restore or compute frozen Gen-0 starter benchmark once per DB
        if self._gen0_bench_stats is None:
            existing_gen0 = self.run_store.load_cohort(
                cohort_id="bench_gen0", limit=n_bench
            )
            if len(existing_gen0) >= min(n_bench, 8):
                vals = [float(r.primary_metric) for r in existing_gen0]
                self._gen0_bench_stats = (
                    float(np.mean(vals)),
                    float(np.percentile(vals, 95)),
                )
            else:
                starter_code, starter_skills = build_clean_option_a_starter()
                gen0_snap = PolicySnapshot(
                    policy_code=starter_code, skills=starter_skills
                )
                self._gen0_bench_stats = self._run_benchmark_cohort(
                    gen0_snap,
                    b_seeds,
                    cohort_id="bench_gen0",
                    gen_idx=0,
                    max_steps=cfg.max_steps,
                )

        # 2. Load cached cold benchmark stats for cold_trunk.policy_hash, or re-evaluate if promoted/missing
        cold_snap = self.archive.cold_trunk.to_snapshot()
        cold_hash = self.archive.cold_trunk.policy_hash
        if (not promoted) and self._cold_bench_hash != cold_hash:
            # Try hydrating prior DB benchmark row for this exact cold_trunk policy_hash
            con = connect_db(self.run_store.db_path, read_only=True)
            try:
                row = con.execute(
                    """
                    SELECT cold_benchmark_primary, cold_benchmark_p95
                    FROM generations
                    WHERE cold_benchmark_primary IS NOT NULL
                      AND (parent_hash = ? OR promoted = TRUE)
                    ORDER BY gen_idx DESC
                    LIMIT 1
                    """,
                    [cold_hash],
                ).fetchone()
                if row is not None and row[0] is not None:
                    self._cold_bench_stats = (
                        float(row[0]),
                        float(row[1]) if row[1] is not None else float(row[0]),
                    )
                    self._cold_bench_hash = cold_hash
            except Exception:
                pass
            finally:
                con.close()

        if (
            promoted
            or self._cold_bench_stats is None
            or self._cold_bench_hash != cold_hash
        ):
            self._cold_bench_stats = self._run_benchmark_cohort(
                cold_snap,
                b_seeds,
                cohort_id=f"bench_cold_g{gen_idx}_{cold_hash[:8]}",
                gen_idx=gen_idx,
                max_steps=cfg.max_steps,
            )
            self._cold_bench_hash = cold_hash

        gen0_mean, gen0_p95 = self._gen0_bench_stats
        cold_mean, cold_p95 = self._cold_bench_stats
        delta = cold_mean - gen0_mean
        ui.phase(
            "BENCH",
            f"frozen {n_bench}-seed track │ cold={cold_mean:.3f} (p95={cold_p95:.2f}) "
            f"vs gen0={gen0_mean:.3f} (p95={gen0_p95:.2f}) │ delta={ui.delta_str(delta)}",
            ui.CYAN,
        )
        return cold_mean, cold_p95, gen0_mean, gen0_p95, delta

    def _select_mode_and_track(self, gen_idx: int) -> tuple[GateMode, TrackKind]:
        _ = gen_idx
        interval = max(1, int(self.config.purify_interval))
        # Principled promotion-cadence PURIFY: only trigger after `purify_interval`
        # real capability promotions since the last PURIFY pass (zero arbitrary LOC gates).
        mode: GateMode = (
            "PURIFY"
            if int(self.archive.promotions_since_purify) >= interval
            else "CAPABILITY"
        )
        track: TrackKind = (
            "HOT"
            if (
                self.archive.gens_since_promotion
                >= int(self.config.hot_stall_threshold)
                and mode == "CAPABILITY"
            )
            else "COLD"
        )
        return mode, track

    def run_generation(self, gen_idx: int) -> GenerationSummary:
        cfg = self.config
        mode, track = self._select_mode_and_track(gen_idx)
        parent_policy = self.archive.get_parent(track)
        ledger = UsageLedger()

        # Wrap role LLM callables temporarily for per-generation token/cache/cost tracking
        orig_strat_llm = self.strategist.llm_fn
        orig_aud_llm = self.auditor.llm_fn
        self.strategist.llm_fn = wrap_llm_with_usage(orig_strat_llm, ledger)
        self.auditor.llm_fn = wrap_llm_with_usage(orig_aud_llm, ledger)
        coder_llm_wrapped = wrap_llm_with_usage(self.coder_llm_fn, ledger)
        try:
            return self._run_generation_impl(
                gen_idx=gen_idx,
                cfg=cfg,
                mode=mode,
                track=track,
                parent_policy=parent_policy,
                coder_llm_fn=coder_llm_wrapped,
                ledger=ledger,
            )
        except BaseException as exc:
            u_dict = ledger.to_dict()
            ui.warn(
                f"[lox gen={gen_idx}] aborted ({type(exc).__name__}); "
                f"recorded calls={u_dict['calls']} cost=${u_dict['cost_usd']:.4f}"
            )
            if ledger.calls > 0:
                try:
                    self.run_store.save_generation_event(
                        gen_idx=gen_idx,
                        mode=mode,
                        track=track,
                        parent_hash=parent_policy.policy_hash,
                        baseline_mean_primary=float(parent_policy.primary_metric),
                        target_cliff_id="",
                        strategic_brief="",
                        contract_code="",
                        inner_iterations=0,
                        inner_exit_reason=f"ABORTED:{type(exc).__name__}",
                        checkpoints_evaluated=0,
                        promoted=False,
                        hot_updated=False,
                        verdicts=[],
                        usage_summary=u_dict,
                    )
                except Exception as save_exc:
                    _LOG.warning(
                        "Failed persisting aborted generation telemetry: %s", save_exc
                    )
            raise
        finally:
            self.strategist.llm_fn = orig_strat_llm
            self.auditor.llm_fn = orig_aud_llm

    def _run_generation_impl(
        self,
        *,
        gen_idx: int,
        cfg: OrchestratorConfig,
        mode: GateMode,
        track: TrackKind,
        parent_policy: Any,
        coder_llm_fn: LLMCallable,
        ledger: UsageLedger,
    ) -> GenerationSummary:

        # Clear any stale `iterations` rows left over from an interrupted run of `gen_idx`
        self.run_store.clear_generation_iterations(gen_idx)
        t_gen_start = time.monotonic()

        mode_col = (
            ui.YELLOW
            if mode == "PURIFY"
            else (ui.MAGENTA if track == "HOT" else ui.BRIGHT_CYAN)
        )
        ui.header(f"Gen {gen_idx} │ {ui.style(mode, mode_col)} ({track})")
        parent_snap = parent_policy.to_snapshot()
        ui.phase(
            "BASE",
            f"parent={parent_policy.policy_hash[:10]} │ "
            f"cold={self.archive.cold_trunk.primary_metric:.3f} "
            f"hot={self.archive.hot_replica.primary_metric:.3f} "
            f"stall={self.archive.gens_since_promotion} "
            f"purify_debt={self.archive.promotions_since_purify}/{cfg.purify_interval} │ "
            f"LOC={parent_policy.total_loc} SLOC={parent_snap.total_sloc}",
            ui.CYAN,
        )

        # 1. Baseline cohort (full horizon, zero `ticks` writes) + unsupervised analytics
        t_base0 = time.monotonic()
        base_seed_list = dev_seeds(gen_idx, n=cfg.base_seeds_n)
        base_cohort_id = f"base_g{gen_idx}_{parent_policy.policy_hash[:8]}"
        base_runs = self.eval_pool.evaluate(
            policy_code=parent_policy.policy_code,
            seeds=base_seed_list,
            skills=parent_policy.skills,
            max_steps=cfg.max_steps,
            cohort_id=base_cohort_id,
            store_replay_bytes=True,
        )
        self.run_store.save_cohort(
            base_runs,
            cohort_id=base_cohort_id,
            generation=gen_idx,
            store_replay_bytes=True,
        )
        if track == "COLD":
            self.archive.update_cold_baseline(base_runs, generation=gen_idx)
            parent_policy = self.archive.cold_trunk
        if self.on_runs_ingested is not None:
            self.on_runs_ingested(base_runs)

        base_mean = (
            float(np.mean([r.primary_metric for r in base_runs])) if base_runs else 0.0
        )
        cliffs = compute_hazard_cliffs(base_runs)
        dag = build_transition_dag(base_runs)
        if self.frontier_store is not None and self.checkpoint_adapter is not None:
            self.frontier_store.ingest_self_runs(
                base_runs,
                self.checkpoint_adapter,
                gen_idx=gen_idx,
                hazard_cliffs=cliffs,
            )
        base_vals = [float(r.primary_metric) for r in base_runs]
        base_p95 = float(np.percentile(base_vals, 95)) if base_vals else 0.0
        base_max = max(base_vals) if base_vals else 0.0
        base_steps = float(np.mean([r.steps for r in base_runs])) if base_runs else 0.0
        base_cols = sum(1 for r in base_runs if r.entropy_collapse_step is not None)
        base_excs = sum(
            1 for r in base_runs if "exception" in str(r.terminal_reason or "").lower()
        )
        ui.success(
            f"n={len(base_runs)} │ mean={base_mean:.3f} p95={base_p95:.2f} max={base_max:.1f} │ "
            f"avg_steps={base_steps:.0f} collapses={base_cols} exc={base_excs} ({time.monotonic() - t_base0:.1f}s)",
            tag="BASE",
        )
        if cliffs:
            cliff_str = " │ ".join(
                f"{c.bucket_label} (H={c.hazard_rate:.2f}, {c.events}/{c.at_risk})"
                for c in cliffs[:3]
            )
            ui.detail(f"cliffs: {cliff_str}", branch="├─" if base_runs else "└─")
        dc_counts: dict[str, int] = {}
        for r in base_runs:
            if r.terminal_reason == "win":
                continue
            dc = str(
                (r.penultimate_state or {}).get("death_cause")
                or (r.penultimate_state or {}).get("terminal_message")
                or r.terminal_reason
                or "unknown"
            ).strip()[:52]
            dc_counts[dc] = dc_counts.get(dc, 0) + 1
        if dc_counts:
            top_dc = sorted(dc_counts.items(), key=lambda kv: (-kv[1], kv[0]))[:4]
            ui.detail(
                "deaths: " + " | ".join(f"{cnt}x {k}" for k, cnt in top_dc),
                branch="└─",
            )

        # 2. Materialize parent into workspace & construct shared tool surface
        materialize_policy(parent_policy.to_snapshot(), self.workspace_dir)
        tools = WorkspaceTools(
            workspace_dir=self.workspace_dir,
            run_store=self.run_store,
            eval_pool=self.eval_pool,
            wiki_db_path=cfg.wiki_db_path,
            cohort_runs=base_runs,
            smoke_seed=cfg.smoke_seed,
            smoke_steps=cfg.smoke_steps,
            role=cfg.role,
            auto_validate=True,
            fast_edit_check=True,
        )
        tools.register_policy_source(parent_policy.policy_code, parent_policy.skills)

        dev_seed_list = dev_seeds(gen_idx, n=cfg.dev_seeds_n)
        dev_seed_set = set(dev_seed_list)
        base_dev_runs = [r for r in base_runs if int(r.seed) in dev_seed_set]
        if not base_dev_runs:
            base_dev_runs = list(base_runs[: len(dev_seed_list)])

        recent_history = self.run_store.format_recent_history(limit=5)
        archive_summary = self.archive.format_summary()
        schema_md = get_schema_markdown(self.run_store.db_path)

        # Build frontier tool surface once (read-only subset for Strategist, full set for Coder)
        f_surface: FrontierToolSurface | None = None
        extra_specs: list[dict[str, Any]] = []
        extra_handlers: dict[str, ExtraToolHandler] = {}
        strat_extra_specs: list[dict[str, Any]] = []
        strat_extra_handlers: dict[str, ExtraToolHandler] = {}
        if self.frontier_store is not None and self.checkpoint_adapter is not None:
            h_factory = self.harness_factory
            if h_factory is None and isinstance(
                self.checkpoint_adapter, NetHackCheckpointAdapter
            ):
                nh_adapter = self.checkpoint_adapter
                cf_max_steps = max(cfg.max_steps, cfg.hard_max_steps)

                def _make_cf_harness() -> EnvHarness:
                    return nh_adapter.make_harness(max_steps=cf_max_steps)

                h_factory = _make_cf_harness

            if h_factory is not None:
                cf_workers = max(
                    1, min(4, int(getattr(self.eval_pool, "workers", 1) or 1))
                )
                f_surface = FrontierToolSurface(
                    store=self.frontier_store,
                    adapter=self.checkpoint_adapter,
                    harness_factory=h_factory,
                    workspace_tools=tools,
                    baseline_policy=parent_policy.to_snapshot(),
                    workers=cf_workers,
                )
                f_specs, f_handlers = f_surface.as_extra_coder_tools()
                extra_specs.extend(f_specs)
                extra_handlers.update(f_handlers)
                strat_extra_specs.extend(FRONTIER_READ_TOOL_SPECS)
                for k_nm in ("list_checkpoints", "inspect_checkpoint"):
                    if k_nm in f_handlers:
                        strat_extra_handlers[k_nm] = f_handlers[k_nm]
        if self.extra_coder_tools_fn is not None:
            c_specs, c_handlers = self.extra_coder_tools_fn(tools)
            extra_specs.extend(c_specs)
            extra_handlers.update(c_handlers)

        # 3. Role 1: ProactiveStrategist (called ONCE per generation)
        if self.frontier_summary_fn is not None:
            frontier_summary = self.frontier_summary_fn()
        elif self.frontier_store is not None and self.checkpoint_adapter is not None:
            fp = self.checkpoint_adapter.options_fingerprint(None)  # type: ignore[arg-type]
            frontier_summary = self.frontier_store.format_summary(
                self.checkpoint_adapter.env_id, fp
            )
        else:
            frontier_summary = ""
        contract = self.strategist.plan(
            mode=mode,
            parent_policy=parent_policy,
            hazard_cliffs=cliffs,
            transition_dag=dag,
            tools=tools,
            base_runs=base_runs,
            frontier_summary=frontier_summary,
            recent_history=recent_history,
            archive_summary=archive_summary,
            track=track,
            gens_since_promotion=self.archive.gens_since_promotion,
            schema_md=schema_md,
            extra_tool_specs=strat_extra_specs or None,
            extra_tool_handlers=strat_extra_handlers or None,
            base_dev_runs=base_dev_runs,
        )
        # Fail-fast sanity verification of the strategist's contract
        validate_contract_callable(contract.contract_code, base_dev_runs)

        # 4. Unconstrained Inner Loop (DiagnosticianCoder <-> ExecutionAuditor)
        coder_session = DiagnosticianCoderSession(
            contract=contract,
            base_runs=base_runs,
            llm_fn=coder_llm_fn,
            max_turns_per_step=cfg.coder_max_turns_per_step,
            recent_history=recent_history,
            archive_summary=archive_summary,
            frontier_summary=frontier_summary,
            schema_md=schema_md,
        )

        checkpoints: list[InnerCheckpoint] = []
        evaluated_hashes: dict[str, InnerCheckpoint] = {}
        best_ckpt: InnerCheckpoint | None = None
        audit_feedback: list[AuditFinding] = []
        latest_runs: list[RunRecord] = list(base_runs)
        inner_iters = 0
        exit_reason = "max_iters"
        consecutive_turn_exhaustions = 0
        no_improve_streak = 0
        next_skip_diagnosis = False

        if parent_policy.policy_hash == self.archive.cold_trunk.policy_hash:
            base_c_score = execute_contract(
                contract.contract_code, base_dev_runs, base_dev_runs
            )
            evaluated_hashes[parent_policy.policy_hash] = InnerCheckpoint(
                iteration=0,
                policy=parent_policy.to_snapshot(),
                policy_hash=parent_policy.policy_hash,
                dev_runs=base_dev_runs,
                contract_score=base_c_score,
                mean_primary=base_mean,
            )

        def _revert_workspace(target: str) -> str:
            if target == "best" and best_ckpt is not None:
                materialize_policy(best_ckpt.policy, self.workspace_dir)
                tools.register_current_workspace_policy()
                return (
                    f"Reverted workspace to best inner checkpoint "
                    f"(it={best_ckpt.iteration}, hash={best_ckpt.policy_hash[:10]}, "
                    f"mean_primary={best_ckpt.mean_primary:.3f}, "
                    f"contract_score={best_ckpt.contract_score.score:.4f})."
                )
            materialize_policy(parent_policy.to_snapshot(), self.workspace_dir)
            tools.register_current_workspace_policy()
            return (
                f"Reverted workspace to generation parent "
                f"(hash={parent_policy.policy_hash[:10]}, baseline={base_mean:.3f})."
            )

        for it in range(1, max(1, int(cfg.max_inner_iters)) + 1):
            inner_iters = it
            best_banner = (
                f"Best inner checkpoint so far: it={best_ckpt.iteration} "
                f"(mean_primary={best_ckpt.mean_primary:.3f}, "
                f"contract_passed={best_ckpt.contract_score.passed}, "
                f"contract_score={best_ckpt.contract_score.score:.4f}) — "
                "call `revert_workspace(target='best')` if your latest edit regressed."
                if best_ckpt is not None
                else ""
            )
            edit_summary = coder_session.step(
                audit_findings=audit_feedback,
                tools=tools,
                latest_runs=latest_runs,
                base_dev_runs=base_dev_runs,
                best_ckpt_banner=best_banner,
                revert_fn=_revert_workspace,
                skip_diagnosis_gate=next_skip_diagnosis,
                extra_tool_specs=extra_specs,
                extra_tool_handlers=extra_handlers,
            )
            next_skip_diagnosis = False
            if not edit_summary.workspace_changed:
                self.run_store.save_iteration_event(
                    gen_idx=gen_idx,
                    iteration=it,
                    workspace_changed=False,
                    turns_used=edit_summary.turns_used,
                    policy_hash_before=edit_summary.policy_hash_before,
                    policy_hash_after=edit_summary.policy_hash_after,
                    hypotheses=edit_summary.hypotheses_recorded,
                    evidence_tools=edit_summary.evidence_tools_used,
                    tool_trace=edit_summary.tool_trace,
                    coder_notes=edit_summary.notes,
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
                coder_session.record_attempt_outcome(
                    iteration=it,
                    policy_hash=edit_summary.policy_hash_before,
                    changed_files=edit_summary.changed_files,
                    dev_mean=None,
                    contract_passed=None,
                    contract_score=None,
                    outcome=(
                        "no_change_turn_limit"
                        if edit_summary.hit_turn_limit
                        else "no_change"
                    ),
                    notes=edit_summary.notes,
                )
                if edit_summary.hit_turn_limit and consecutive_turn_exhaustions < 2:
                    consecutive_turn_exhaustions += 1
                    had_diag = bool(
                        len(edit_summary.hypotheses_recorded) >= 2
                        and edit_summary.evidence_tools_used
                    )
                    next_skip_diagnosis = had_diag
                    audit_feedback = [
                        AuditFinding(
                            seed=None,
                            start_step=0,
                            end_step=0,
                            observed_behavior=(
                                "Previous iteration exhausted its turn budget before modifying any file. "
                                "Apply your planned edit directly now without re-reading unchanged files, "
                                "then call `validate_workspace`."
                            ),
                            affected_run_fraction=1.0,
                            kind="turn_limit_recovery",
                        )
                    ]
                    continue
                exit_reason = "no_change"
                break
            consecutive_turn_exhaustions = 0

            val = validate_workspace(
                self.workspace_dir,
                smoke_seed=cfg.smoke_seed,
                smoke_steps=cfg.smoke_steps,
                role=cfg.role,
            )
            if not val.ok:
                self.run_store.save_iteration_event(
                    gen_idx=gen_idx,
                    iteration=it,
                    workspace_changed=True,
                    turns_used=edit_summary.turns_used,
                    policy_hash_before=edit_summary.policy_hash_before,
                    policy_hash_after=edit_summary.policy_hash_after,
                    hypotheses=edit_summary.hypotheses_recorded,
                    evidence_tools=edit_summary.evidence_tools_used,
                    tool_trace=edit_summary.tool_trace,
                    coder_notes=edit_summary.notes,
                    validation_ok=False,
                    validation_error=val.format_summary(),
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
                coder_session.record_attempt_outcome(
                    iteration=it,
                    policy_hash=edit_summary.policy_hash_after,
                    changed_files=edit_summary.changed_files,
                    dev_mean=None,
                    contract_passed=None,
                    contract_score=None,
                    outcome="validation_error",
                    notes=val.format_summary()[:100],
                )
                audit_feedback = [AuditFinding.from_validation_error(val)]
                continue

            cand_code, cand_skills = tools.snapshot_workspace()
            cand_snap = PolicySnapshot(policy_code=cand_code, skills=cand_skills)
            cand_hash = compute_policy_hash(cand_code, cand_skills)
            tools.register_policy_source(cand_code, cand_skills)

            cached_ckpt = evaluated_hashes.get(cand_hash)
            if cached_ckpt is not None:
                no_improve_streak += 1
                self.run_store.save_iteration_event(
                    gen_idx=gen_idx,
                    iteration=it,
                    workspace_changed=True,
                    turns_used=edit_summary.turns_used,
                    policy_hash_before=edit_summary.policy_hash_before,
                    policy_hash_after=cand_hash,
                    hypotheses=edit_summary.hypotheses_recorded,
                    evidence_tools=edit_summary.evidence_tools_used,
                    tool_trace=edit_summary.tool_trace,
                    coder_notes=edit_summary.notes,
                    validation_ok=True,
                    validation_error="",
                    dev_mean_primary=cached_ckpt.mean_primary,
                    dev_collapses=0,
                    contract_passed=cached_ckpt.contract_score.passed,
                    contract_score=cached_ckpt.contract_score.score,
                    contract_details=cached_ckpt.contract_score.details,
                    contract_error=cached_ckpt.contract_score.error or "",
                    auditor_raw_findings=[],
                    auditor_verified_findings=[],
                    auditor_raw_text="(skipped: duplicate policy hash)",
                )
                coder_session.record_attempt_outcome(
                    iteration=it,
                    policy_hash=cand_hash,
                    changed_files=edit_summary.changed_files,
                    dev_mean=cached_ckpt.mean_primary,
                    contract_passed=cached_ckpt.contract_score.passed,
                    contract_score=cached_ckpt.contract_score.score,
                    outcome="duplicate_policy_hash",
                    notes=edit_summary.notes,
                )
                if (
                    int(cfg.plateau_patience) > 0
                    and no_improve_streak >= int(cfg.plateau_patience)
                    and best_ckpt is not None
                ):
                    exit_reason = "PLATEAU"
                    break
                audit_feedback = [
                    AuditFinding(
                        seed=None,
                        start_step=0,
                        end_step=0,
                        observed_behavior=(
                            f"Workspace hash `{cand_hash[:10]}` was already evaluated in this generation "
                            f"(mean={cached_ckpt.mean_primary:.3f}, score={cached_ckpt.contract_score.score:.4f}). "
                            "If you reverted with `revert_workspace`, apply a concrete new edit before finishing your turn."
                        ),
                        affected_run_fraction=1.0,
                        kind="duplicate_policy_hash",
                    )
                ]
                continue

            t_dev0 = time.monotonic()
            dev_cohort_id = f"dev_g{gen_idx}_it{it}_{cand_hash[:8]}"
            ui.phase(
                "DEV",
                f"it={it} rolling out {len(dev_seed_list)} seeds (hash={cand_hash[:8]})...",
                ui.BLUE,
            )
            dev_runs = self.eval_pool.evaluate(
                policy_code=cand_code,
                seeds=dev_seed_list,
                skills=cand_skills,
                max_steps=cfg.max_steps,
                cohort_id=dev_cohort_id,
                store_replay_bytes=True,
            )
            self.run_store.save_cohort(
                dev_runs,
                cohort_id=dev_cohort_id,
                generation=gen_idx,
                store_replay_bytes=True,
            )
            if self.on_runs_ingested is not None:
                self.on_runs_ingested(dev_runs)
            if self.frontier_store is not None and self.checkpoint_adapter is not None:
                self.frontier_store.ingest_self_runs(
                    dev_runs,
                    self.checkpoint_adapter,
                    gen_idx=gen_idx,
                    hazard_cliffs=cliffs,
                )

            latest_runs = list(dev_runs)
            tools.cohort_runs = latest_runs

            c_score = execute_contract(contract.contract_code, dev_runs, base_dev_runs)
            dev_mean = (
                float(np.mean([r.primary_metric for r in dev_runs]))
                if dev_runs
                else 0.0
            )
            new_ckpt = InnerCheckpoint(
                iteration=it,
                policy=cand_snap,
                policy_hash=cand_hash,
                dev_runs=dev_runs,
                contract_score=c_score,
                mean_primary=dev_mean,
            )
            checkpoints.append(new_ckpt)
            evaluated_hashes[cand_hash] = new_ckpt
            improved_best = best_ckpt is None or (
                1 if new_ckpt.contract_score.passed else 0,
                new_ckpt.contract_score.score,
                new_ckpt.mean_primary,
            ) > (
                1 if best_ckpt.contract_score.passed else 0,
                best_ckpt.contract_score.score,
                best_ckpt.mean_primary,
            )
            if improved_best:
                best_ckpt = new_ckpt
                no_improve_streak = 0
            else:
                no_improve_streak += 1

            dev_exc = sum(
                1
                for r in dev_runs
                if (
                    "exception" in str(r.terminal_reason or "").lower()
                    or int(r.aux_metrics.get("policy_exceptions", 0) or 0) > 0
                )
            )
            dev_collapses = sum(
                1 for r in dev_runs if r.entropy_collapse_step is not None
            )
            base_collapses = sum(
                1 for r in base_dev_runs if r.entropy_collapse_step is not None
            )
            base_dev_map = {int(r.seed): r for r in base_dev_runs}
            d_wins = sum(
                1
                for r in dev_runs
                if int(r.seed) in base_dev_map
                and r.primary_metric > base_dev_map[int(r.seed)].primary_metric + 1e-9
            )
            d_losses = sum(
                1
                for r in dev_runs
                if int(r.seed) in base_dev_map
                and r.primary_metric < base_dev_map[int(r.seed)].primary_metric - 1e-9
            )
            d_ties = len(dev_runs) - d_wins - d_losses
            dev_base_mean = (
                float(np.mean([r.primary_metric for r in base_dev_runs]))
                if base_dev_runs
                else base_mean
            )
            dev_max = max((r.primary_metric for r in dev_runs), default=0.0)
            dev_steps = float(np.mean([r.steps for r in dev_runs])) if dev_runs else 0.0
            c_badge = (
                ui.style("PASS", ui.BOLD + ui.GREEN)
                if c_score.passed
                else ui.style("FAIL", ui.RED)
            )
            ui.phase(
                "DEV",
                f"it={it} mean={dev_mean:.3f} ({ui.delta_str(dev_mean - dev_base_mean)}) │ "
                f"{d_wins}W/{d_losses}L/{d_ties}T max={dev_max:.1f} │ "
                f"steps={dev_steps:.0f} col={dev_collapses}/{base_collapses} exc={dev_exc} │ "
                f"{time.monotonic() - t_dev0:.1f}s",
                ui.GREEN if (dev_mean >= dev_base_mean and dev_exc == 0) else ui.YELLOW,
            )
            best_mark = " ★ new best" if improved_best else ""
            ui.detail(
                f"contract={c_badge} (score={c_score.score:+.4f}){best_mark} │ {c_score.details[:95]}",
                branch="└─",
            )
            base_col_rate = (
                (base_collapses / len(base_dev_runs)) if base_dev_runs else 0.0
            )
            dev_col_rate = (dev_collapses / len(dev_runs)) if dev_runs else 0.0
            collapse_spike = dev_collapses >= 2 and (
                dev_col_rate > base_col_rate + 0.10
            )

            purify_loc_miss: AuditFinding | None = None
            if mode == "PURIFY":
                inc_loc = max(1, int(self.archive.cold_trunk.total_loc))
                inc_sloc = max(1, self.archive.cold_trunk.to_snapshot().total_sloc)
                cand_loc = int(cand_snap.total_loc)
                cand_sloc = int(cand_snap.total_sloc)
                reduction = min(
                    1.0 - (float(cand_loc) / float(inc_loc)),
                    1.0 - (float(cand_sloc) / float(inc_sloc)),
                )
                if reduction < float(cfg.purify_min_loc_reduction):
                    purify_loc_miss = AuditFinding.from_purify_loc_miss(
                        cand_loc=min(cand_loc, cand_sloc),
                        inc_loc=inc_loc if cand_loc <= cand_sloc else inc_sloc,
                        min_reduction=float(cfg.purify_min_loc_reduction),
                    )

            # Gate ExecutionAuditor LLM calls strictly to contract passes (after PURIFY LOC
            # cut is met), runtime exceptions, or entropy-collapse spikes.
            if (
                (c_score.passed and purify_loc_miss is None)
                or dev_exc > 0
                or collapse_spike
            ):
                raw_findings = self.auditor.audit(
                    contract=contract,
                    contract_score=c_score,
                    dev_runs=dev_runs,
                    base_runs=base_dev_runs,
                    tools=tools,
                )
                verified_findings = filter_by_execution_witness(
                    raw_findings, dev_runs, min_frac=cfg.auditor_min_frac
                )
                aud_raw_text = self.auditor.last_raw_text
            else:
                raw_findings = []
                verified_findings = []
                aud_raw_text = (
                    "(skipped: purify LOC miss)"
                    if purify_loc_miss is not None
                    else "(skipped: clean contract miss)"
                )
            self.run_store.save_iteration_event(
                gen_idx=gen_idx,
                iteration=it,
                workspace_changed=True,
                turns_used=edit_summary.turns_used,
                policy_hash_before=edit_summary.policy_hash_before,
                policy_hash_after=edit_summary.policy_hash_after,
                hypotheses=edit_summary.hypotheses_recorded,
                evidence_tools=edit_summary.evidence_tools_used,
                tool_trace=edit_summary.tool_trace,
                coder_notes=edit_summary.notes,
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
                    }
                    for f in verified_findings
                ],
                auditor_raw_text=aud_raw_text,
            )

            # Mechanical exit override: contract passed, zero verified execution witnesses,
            # AND in PURIFY mode the candidate actually meets the outer-gate LOC reduction target.

            satisfied = (
                c_score.passed and not verified_findings and purify_loc_miss is None
            )
            coder_session.record_attempt_outcome(
                iteration=it,
                policy_hash=cand_hash,
                changed_files=edit_summary.changed_files,
                dev_mean=dev_mean,
                contract_passed=c_score.passed,
                contract_score=c_score.score,
                outcome=(
                    "SATISFIED"
                    if satisfied
                    else ("best_so_far" if improved_best else "no_improvement")
                ),
                notes=edit_summary.notes,
            )

            if satisfied:
                exit_reason = "SATISFIED"
                ui.success(
                    f"SATISFIED at it={it}/{cfg.max_inner_iters} │ "
                    f"hash={cand_hash[:10]} mean={dev_mean:.3f} score={c_score.score:+.4f}",
                    tag="INNER",
                )
                break

            if (
                int(cfg.plateau_patience) > 0
                and no_improve_streak >= int(cfg.plateau_patience)
                and best_ckpt is not None
            ):
                exit_reason = "PLATEAU"
                ui.warn(
                    f"[INNER] PLATEAU after {no_improve_streak} non-improving iterations "
                    f"(best=it{best_ckpt.iteration} mean={best_ckpt.mean_primary:.3f})"
                )
                break

            next_feedback: list[AuditFinding] = list(verified_findings)
            if not c_score.passed and not next_feedback:
                next_feedback.append(AuditFinding.from_contract_miss(c_score))
            if purify_loc_miss is not None:
                next_feedback.append(purify_loc_miss)
            audit_feedback = next_feedback

        if not checkpoints:
            self.archive.record_no_change(
                gen_idx, hot_reset_after_stalls=cfg.hot_reset_after_stalls
            )
            if mode == "PURIFY":
                self.archive.record_purify_failed(cfg.purify_interval)
            materialize_policy(
                self.archive.cold_trunk.to_snapshot(), self.workspace_dir
            )
            cb_p, cb_p95, g0_p, g0_p95, b_delta = self._update_frozen_benchmark(
                gen_idx=gen_idx, cfg=cfg, promoted=False
            )
            self.run_store.save_generation_event(
                gen_idx=gen_idx,
                mode=mode,
                track=track,
                parent_hash=parent_policy.policy_hash,
                baseline_mean_primary=base_mean,
                target_cliff_id=contract.target_cliff_id,
                strategic_brief=contract.strategic_brief,
                contract_code=contract.contract_code,
                inner_iterations=inner_iters,
                inner_exit_reason=exit_reason,
                checkpoints_evaluated=0,
                promoted=False,
                hot_updated=False,
                verdicts=[],
                usage_summary=ledger.to_dict(),
                cold_benchmark_primary=cb_p,
                cold_benchmark_p95=cb_p95,
                gen0_benchmark_primary=g0_p,
                gen0_benchmark_p95=g0_p95,
                cold_vs_gen0_delta=b_delta,
            )
            return self._build_summary(
                gen_idx=gen_idx,
                mode=mode,
                track=track,
                parent_hash=parent_policy.policy_hash,
                base_mean=base_mean,
                brief=contract.strategic_brief,
                inner_iters=inner_iters,
                exit_reason=exit_reason,
                checkpoints_evaluated=0,
                promoted=False,
                hot_updated=False,
                verdicts=[],
                cold_benchmark_primary=cb_p,
                gen0_benchmark_primary=g0_p,
                cold_vs_gen0_delta=b_delta,
            )

        # 5. Select peak inner checkpoints (never blindly trust only the last iteration)
        incumbent_entry = self.archive.cold_trunk
        finalists = select_top_checkpoints(
            checkpoints,
            k=cfg.top_checkpoints_k,
            mode=mode,
            incumbent_loc=int(incumbent_entry.total_loc),
            incumbent_sloc=incumbent_entry.to_snapshot().total_sloc,
            min_purify_loc_reduction=float(cfg.purify_min_loc_reduction),
        )

        # 6. Outer Gate: Group-Sequential / Anytime-Valid Test on Strictly Unseen Seeds
        incumbent_snap = incumbent_entry.to_snapshot()
        promoted = False
        hot_updated = False
        verdict_tags: list[str] = []
        verdict_dicts: list[dict[str, Any]] = []
        best_hot: tuple[PolicySnapshot, EValueVerdict] | None = None
        best_hot_key: tuple[int, float, float] | None = None

        eff_gate_display = (
            cfg.evalue_gate_method
            if cfg.evalue_gate_method is not None
            else ("ons" if cfg.evalue_scale_r is not None else "gs_t")
        )
        fin_str = ", ".join(
            f"f{i}:{c.policy_hash[:8]}(it{c.iteration},m={c.mean_primary:.2f})"
            for i, c in enumerate(finalists)
        )
        ui.phase(
            "GATE",
            f"{len(finalists)} finalist(s) [{fin_str}] │ method={eff_gate_display} alpha={cfg.evalue_alpha} max_n={cfg.evalue_max_n}",
            ui.BRIGHT_MAGENTA,
        )

        for f_idx, cand in enumerate(finalists):
            t_f0 = time.monotonic()
            ui.info(
                f"[GATE f={f_idx}] testing {cand.policy_hash[:10]} vs incumbent {incumbent_entry.policy_hash[:10]} "
                f"(LOC={cand.policy.total_loc}, SLOC={cand.policy.total_sloc})..."
            )
            seed_iter = unseen_seeds(gen_idx, start_offset=f_idx * 10_000)
            verdict: EValueVerdict = run_sequential_evalue_gate(
                candidate=cand.policy,
                incumbent=incumbent_snap,
                harness_pool=self.eval_pool,
                unseen_seed_stream=seed_iter,
                mode=mode,
                gate_method=cfg.evalue_gate_method,
                alpha=cfg.evalue_alpha,
                beta=cfg.evalue_beta,
                batch_size=cfg.evalue_batch_size,
                max_n=cfg.evalue_max_n,
                max_steps=cfg.max_steps,
                scale_r=cfg.evalue_scale_r,
                midcheck_n=cfg.evalue_midcheck_n,
                midcheck_min_t=cfg.evalue_midcheck_min_t,
                non_inferiority_margin=cfg.purify_non_inferiority_margin,
                use_tiebreaker=cfg.evalue_use_tiebreaker,
                min_purify_loc_reduction=float(cfg.purify_min_loc_reduction),
            )
            verdict_tags.append(
                f"{verdict.status}(W={verdict.wealth:.2f},n={verdict.n_pairs},d={verdict.mean_delta:+.3f})"
            )
            eff_gate_method = (
                cfg.evalue_gate_method
                if cfg.evalue_gate_method is not None
                else ("ons" if cfg.evalue_scale_r is not None else "gs_t")
            )
            v_col = (
                ui.BOLD + ui.GREEN
                if verdict.status == "PROMOTE"
                else (
                    ui.RED
                    if verdict.status in ("REJECT_SAFETY", "REJECT_FUTILITY")
                    else ui.YELLOW
                )
            )
            ui.detail(
                f"verdict={ui.style(verdict.status, v_col)} │ "
                f"n={verdict.n_pairs} d={ui.delta_str(verdict.mean_delta)} "
                f"({verdict.wins}W/{verdict.losses}L/{verdict.ties}T) │ "
                f"W={verdict.wealth:.2f} cand={verdict.cand_mean_primary:.3f} vs inc={verdict.inc_mean_primary:.3f} │ "
                f"{time.monotonic() - t_f0:.1f}s",
                branch="└─",
            )
            verdict_dicts.append(
                {
                    "finalist_idx": f_idx,
                    "policy_hash": cand.policy_hash,
                    "method": eff_gate_method,
                    "status": verdict.status,
                    "wealth": round(verdict.wealth, 4),
                    "reverse_wealth": round(verdict.reverse_wealth, 4),
                    "n_pairs": verdict.n_pairs,
                    "wins": verdict.wins,
                    "losses": verdict.losses,
                    "ties": verdict.ties,
                    "mean_delta": round(verdict.mean_delta, 4),
                    "cand_mean_primary": round(verdict.cand_mean_primary, 4),
                    "inc_mean_primary": round(verdict.inc_mean_primary, 4),
                    "reason": verdict.reason,
                }
            )
            if verdict.cand_runs:
                self.run_store.save_cohort(
                    verdict.cand_runs,
                    cohort_id=f"evalue_g{gen_idx}_f{f_idx}_cand",
                    generation=gen_idx,
                    store_replay_bytes=False,
                )
            if verdict.inc_runs:
                self.run_store.save_cohort(
                    verdict.inc_runs,
                    cohort_id=f"evalue_g{gen_idx}_f{f_idx}_inc",
                    generation=gen_idx,
                    store_replay_bytes=False,
                )

            if verdict.status == "PROMOTE":
                prev_cold = self.archive.cold_trunk.primary_metric
                self.archive.promote_to_cold_trunk(
                    cand.policy, verdict, generation=gen_idx, mode=mode
                )
                ui.success(
                    f"cold_trunk promoted -> {cand.policy_hash[:10]} │ "
                    f"{prev_cold:.3f} -> {verdict.cand_mean_primary:.3f} "
                    f"({ui.delta_str(verdict.mean_delta)}, W={verdict.wealth:.2f}, n={verdict.n_pairs})",
                    tag="PROMOTE",
                )
                promoted = True
                break

            valley_floor = -float(cfg.hot_valley_tolerance) * max(
                1.0, float(incumbent_entry.primary_metric)
            )
            if (
                track == "HOT"
                and verdict.cand_exceptions == 0
                and verdict.mean_delta > valley_floor
            ):
                hot_key = (
                    1 if verdict.status != "REJECT_FUTILITY" else 0,
                    float(verdict.mean_delta),
                    float(verdict.wealth),
                )
                if best_hot_key is None or hot_key > best_hot_key:
                    best_hot_key = hot_key
                    best_hot = (cand.policy, verdict)

            self.archive.maybe_insert_diverse_frontier(
                cand.policy, verdict, generation=gen_idx
            )

        if (not promoted) and best_hot is not None:
            hot_pol, hot_verd = best_hot
            upd_hot = self.archive.update_hot_replica(
                hot_pol, hot_verd, generation=gen_idx
            )
            ui.phase(
                "HOT",
                f"updated hot_replica -> {upd_hot.policy_hash[:10]} "
                f"(primary={upd_hot.primary_metric:.3f}, delta={ui.delta_str(hot_verd.mean_delta)})",
                ui.MAGENTA,
            )
            hot_updated = True

        if not promoted:
            self.archive.record_no_change(
                gen_idx, hot_reset_after_stalls=cfg.hot_reset_after_stalls
            )
            if mode == "PURIFY":
                self.archive.record_purify_failed(cfg.purify_interval)

        cb_p, cb_p95, g0_p, g0_p95, b_delta = self._update_frozen_benchmark(
            gen_idx=gen_idx, cfg=cfg, promoted=promoted
        )

        # Keep workspace_dir clean and synchronized with the authoritative cold_trunk
        materialize_policy(self.archive.cold_trunk.to_snapshot(), self.workspace_dir)
        usage_d = ledger.to_dict()
        self.run_store.save_generation_event(
            gen_idx=gen_idx,
            mode=mode,
            track=track,
            parent_hash=parent_policy.policy_hash,
            baseline_mean_primary=base_mean,
            target_cliff_id=contract.target_cliff_id,
            strategic_brief=contract.strategic_brief,
            contract_code=contract.contract_code,
            inner_iterations=inner_iters,
            inner_exit_reason=exit_reason,
            checkpoints_evaluated=len(finalists),
            promoted=promoted,
            hot_updated=hot_updated,
            verdicts=verdict_dicts,
            usage_summary=usage_d,
            cold_benchmark_primary=cb_p,
            cold_benchmark_p95=cb_p95,
            gen0_benchmark_primary=g0_p,
            gen0_benchmark_p95=g0_p95,
            cold_vs_gen0_delta=b_delta,
        )
        p_tok = int(usage_d.get("prompt_tokens", 0) or 0)
        c_tok = int(usage_d.get("completion_tokens", 0) or 0)
        c_hit = float(usage_d.get("cache_hit_rate", 0.0) or 0.0)
        cost_u = float(usage_d.get("cost_usd", 0.0) or 0.0)
        ui.phase(
            "USAGE",
            f"gen={gen_idx} elapsed={time.monotonic() - t_gen_start:.1f}s │ "
            f"calls={usage_d.get('calls', 0)} tok={p_tok + c_tok:,} (cache={c_hit:.0%}) ${cost_u:.4f}",
            ui.DIM,
        )

        return self._build_summary(
            gen_idx=gen_idx,
            mode=mode,
            track=track,
            parent_hash=parent_policy.policy_hash,
            base_mean=base_mean,
            brief=contract.strategic_brief,
            inner_iters=inner_iters,
            exit_reason=exit_reason,
            checkpoints_evaluated=len(finalists),
            promoted=promoted,
            hot_updated=hot_updated,
            verdicts=verdict_tags,
            cold_benchmark_primary=cb_p,
            gen0_benchmark_primary=g0_p,
            cold_vs_gen0_delta=b_delta,
        )

    def run_campaign(
        self, start_gen: int = 1, num_generations: int = 10
    ) -> list[GenerationSummary]:
        summaries: list[GenerationSummary] = []
        for g in range(int(start_gen), int(start_gen) + max(0, int(num_generations))):
            summary = self.run_generation(g)
            summaries.append(summary)
            prom_s = (
                ui.style("True", ui.BOLD + ui.GREEN) if summary.promoted else "False"
            )
            bench_s = (
                f" bench={summary.cold_benchmark_primary:.3f}({ui.delta_str(summary.cold_vs_gen0_delta or 0.0)})"
                if summary.cold_benchmark_primary is not None
                and summary.cold_vs_gen0_delta is not None
                else ""
            )
            ui.info(
                f"[lox gen={g} done] promoted={prom_s} hot_updated={summary.hot_updated} "
                f"exit={summary.inner_exit_reason} cold={summary.cold_trunk_primary:.3f}{bench_s} "
                f"verdicts={summary.verdicts}"
            )
        return summaries

    def _build_summary(
        self,
        *,
        gen_idx: int,
        mode: GateMode,
        track: TrackKind,
        parent_hash: str,
        base_mean: float,
        brief: str,
        inner_iters: int,
        exit_reason: str,
        checkpoints_evaluated: int,
        promoted: bool,
        hot_updated: bool,
        verdicts: list[str],
        cold_benchmark_primary: float | None = None,
        gen0_benchmark_primary: float | None = None,
        cold_vs_gen0_delta: float | None = None,
    ) -> GenerationSummary:
        return GenerationSummary(
            gen_idx=int(gen_idx),
            mode=mode,
            track=track,
            parent_hash=parent_hash,
            baseline_mean_primary=float(base_mean),
            contract_brief=brief,
            inner_iterations=int(inner_iters),
            inner_exit_reason=exit_reason,
            checkpoints_evaluated=int(checkpoints_evaluated),
            promoted=bool(promoted),
            hot_updated=bool(hot_updated),
            verdicts=list(verdicts),
            cold_trunk_hash=self.archive.cold_trunk.policy_hash,
            cold_trunk_primary=float(self.archive.cold_trunk.primary_metric),
            hot_replica_hash=self.archive.hot_replica.policy_hash,
            hot_replica_primary=float(self.archive.hot_replica.primary_metric),
            gens_since_promotion=int(self.archive.gens_since_promotion),
            cold_benchmark_primary=cold_benchmark_primary,
            gen0_benchmark_primary=gen0_benchmark_primary,
            cold_vs_gen0_delta=cold_vs_gen0_delta,
        )


__all__ = [
    "GenerationSummary",
    "Orchestrator",
    "OrchestratorConfig",
    "benchmark_seeds",
    "dev_seeds",
    "materialize_policy",
    "select_top_checkpoints",
    "unseen_seeds",
]
