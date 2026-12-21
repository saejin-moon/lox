"""
Overnight Campaign Loop with Fault Isolation & Cost/Wall-Clock Budget Caps (`lox/engine/_campaign.py`).
"""

from __future__ import annotations

import logging
import time
from typing import Any

from lox.engine.phase2_contracts import (
    CampaignBudgetState,
    OvernightFaultError,
)
from lox.ui.console import ui

_LOG = logging.getLogger(__name__)


def run_campaign_loop(
    orch: Any,
    *,
    start_gen: int = 1,
    num_generations: int = 10,
) -> list[Any]:
    """
    Executes `num_generations` starting at `start_gen` with:
    - Pre-generation `max_cost_usd` and `max_wall_hours` budget guards.
    - Fatal error immediate rollback + re-raise (`PermissionError`, `KeyboardInterrupt`, `SystemExit`).
    - Transient error workspace rollback to `cold_trunk`, exponential backoff, and
      clean stop at `max_consecutive_gen_failures`.
    - Draining of any pending async frozen benchmark before return.
    """
    from lox.engine.orchestrator import GenerationSummary, materialize_policy

    cfg = orch.config
    budget = CampaignBudgetState(started_monotonic=time.monotonic())
    summaries: list[Any] = []

    try:
        for offset in range(max(0, int(num_generations))):
            gen_idx = int(start_gen) + offset

            if (
                cfg.max_cost_usd is not None
                and budget.total_cost_usd >= float(cfg.max_cost_usd)
            ):
                ui.warn(
                    f"[campaign budget] Reached max_cost_usd=${float(cfg.max_cost_usd):.4f} "
                    f"(spent=${budget.total_cost_usd:.4f}); stopping cleanly."
                )
                break

            elapsed_hours = (time.monotonic() - budget.started_monotonic) / 3600.0
            if (
                cfg.max_wall_hours is not None
                and elapsed_hours >= float(cfg.max_wall_hours)
            ):
                ui.warn(
                    f"[campaign budget] Reached max_wall_hours={float(cfg.max_wall_hours):.2f}h "
                    f"(elapsed={elapsed_hours:.2f}h); stopping cleanly."
                )
                break

            try:
                summary = orch.run_generation(gen_idx)
                summaries.append(summary)
                budget = CampaignBudgetState(
                    started_monotonic=budget.started_monotonic,
                    total_cost_usd=budget.total_cost_usd + float(summary.cost_usd),
                    consecutive_failures=0,
                    generations_completed=budget.generations_completed + 1,
                )
            except (PermissionError, KeyboardInterrupt, SystemExit):
                materialize_policy(
                    orch.archive.cold_trunk.to_snapshot(), orch.workspace_dir
                )
                raise
            except Exception as exc:
                err_name = type(exc).__name__
                err_msg = f"{err_name}: {exc}"
                ui.warn(
                    f"[campaign fault] Gen {gen_idx} failed ({err_msg}); restoring workspace to cold_trunk."
                )
                _LOG.warning("Generation %d transient failure: %s", gen_idx, err_msg)
                materialize_policy(
                    orch.archive.cold_trunk.to_snapshot(), orch.workspace_dir
                )

                consec = budget.consecutive_failures + 1
                summaries.append(
                    GenerationSummary(
                        gen_idx=gen_idx,
                        mode="CAPABILITY",
                        track="COLD",
                        parent_hash=orch.archive.cold_trunk.policy_hash,
                        baseline_mean_primary=orch.archive.cold_trunk.primary_metric,
                        contract_brief="",
                        inner_iterations=0,
                        inner_exit_reason=f"ABORTED:{err_name}",
                        checkpoints_evaluated=0,
                        promoted=False,
                        hot_updated=False,
                        cold_trunk_hash=orch.archive.cold_trunk.policy_hash,
                        cold_trunk_primary=orch.archive.cold_trunk.primary_metric,
                        hot_replica_hash=orch.archive.hot_replica.policy_hash,
                        hot_replica_primary=orch.archive.hot_replica.primary_metric,
                        gens_since_promotion=orch.archive.gens_since_promotion,
                        error=err_msg,
                    )
                )
                budget = CampaignBudgetState(
                    started_monotonic=budget.started_monotonic,
                    total_cost_usd=budget.total_cost_usd,
                    consecutive_failures=consec,
                    generations_completed=budget.generations_completed,
                )

                if consec >= max(1, int(cfg.max_consecutive_gen_failures)):
                    fault_err = OvernightFaultError(
                        f"Stopping campaign after {consec} consecutive generation failures (last: {err_msg})."
                    )
                    ui.error(str(fault_err))
                    break

                backoff = min(
                    120.0, float(cfg.gen_failure_backoff_secs) * float(consec)
                )
                if backoff > 0.0:
                    time.sleep(backoff)
    finally:
        orch.wait_pending_benchmark()

    return summaries
