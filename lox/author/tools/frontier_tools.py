"""
Bounded Agent Tool Surface for Frontier Checkpoints & Paired Counterfactual Branching.

Exposes three domain-agnostic tools for the inner loop (`DiagnosticianCoder`,
`ExecutionAuditor`, and read-only inspection for `ProactiveStrategist`):
- `list_checkpoints(...)`: Compact bucketed summary showing `self` vs `reference` coverage.
- `inspect_checkpoint(ckpt_id, lookback_steps=25)`: Restores checkpoint and renders preceding
  tabular trace + exact state snapshot at the branch point.
- `run_counterfactual(...)`: Samples checkpoints (self-first, reference-fallback), runs paired
  incumbent vs current-workspace continuations, registers `cf:{seq}:{ckpt_id}` in `RunStore`
  for immediate `trace_window()` inspection, and returns W/L/T + `mean_delta_gain` +
  `cold_start_errors`.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Any

from lox.author.parsing import safe_as_int
from lox.author.workspace_tools import WorkspaceTools, render_trace_window
from lox.core.checkpoints import decompress_blob
from lox.core.records import RunRecord, compute_policy_hash, pack_step_offsets
from lox.engine.counterfactual import run_paired_counterfactuals
from lox.engine.evalue_gate import PolicySnapshot
from lox.engine.frontier_store import CheckpointQuery, FrontierCheckpointStore
from lox.env.base import CheckpointAdapter, EnvHarness
from lox.lang.compiler import compile_policy_package

_LOG = logging.getLogger(__name__)


def _fn_spec(
    name: str, description: str, properties: dict[str, Any], required: list[str]
) -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": properties,
                "required": required,
            },
        },
    }


TOOL_LIST_CHECKPOINTS = _fn_spec(
    "list_checkpoints",
    "List verified frontier checkpoints grouped by (primary_bucket, hazard_cluster) with self vs reference counts.",
    {
        "min_primary": {
            "type": "number",
            "description": "Optional min primary_metric.",
        },
        "max_primary": {
            "type": "number",
            "description": "Optional max primary_metric.",
        },
        "hazard_cluster_id": {
            "type": "string",
            "description": "Optional hazard cluster filter.",
        },
        "include_reference": {
            "type": "boolean",
            "description": "Include reference bank (default true).",
        },
        "limit": {"type": "integer", "description": "Max rows (default 20)."},
    },
    [],
)

TOOL_INSPECT_CHECKPOINT = _fn_spec(
    "inspect_checkpoint",
    "Restore ckpt_id and render preceding lookback_steps trace + exact state snapshot at branch point.",
    {
        "ckpt_id": {"type": "string", "description": "Checkpoint ID."},
        "lookback_steps": {
            "type": "integer",
            "description": "Preceding steps to render (default 25, max 60).",
        },
    },
    ["ckpt_id"],
)

TOOL_RUN_COUNTERFACTUAL = _fn_spec(
    "run_counterfactual",
    "Run paired incumbent vs workspace rollouts from frontier checkpoints (self-first, reference-fallback); returns cf_run_id handles for trace_window.",
    {
        "ckpt_ids": {
            "type": "array",
            "items": {"type": "string"},
            "description": "Explicit checkpoint IDs (omit to sample self-first).",
        },
        "min_primary": {
            "type": "number",
            "description": "Optional min primary filter.",
        },
        "max_primary": {
            "type": "number",
            "description": "Optional max primary filter.",
        },
        "hazard_cluster_id": {
            "type": "string",
            "description": "Optional hazard cluster filter.",
        },
        "n_samples": {
            "type": "integer",
            "description": "Checkpoints to evaluate (default 12, max 24).",
        },
        "horizon_steps": {
            "type": "integer",
            "description": "Rollout horizon from branch point (default 500, max 2000).",
        },
        "allow_reference_fallback": {
            "type": "boolean",
            "description": "Allow verified reference fallback when self_count < n_samples (default true).",
        },
    },
    [],
)

FRONTIER_READ_TOOL_SPECS: list[dict[str, Any]] = [
    TOOL_LIST_CHECKPOINTS,
    TOOL_INSPECT_CHECKPOINT,
]

FRONTIER_CODER_TOOL_SPECS: list[dict[str, Any]] = [
    TOOL_LIST_CHECKPOINTS,
    TOOL_INSPECT_CHECKPOINT,
    TOOL_RUN_COUNTERFACTUAL,
]


def _opt_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        return float(val)
    except (TypeError, ValueError):
        return None


class FrontierToolSurface:
    """
    Implements `list_checkpoints`, `inspect_checkpoint`, and `run_counterfactual`
    over a `FrontierCheckpointStore`, `CheckpointAdapter`, and active `WorkspaceTools`.
    """

    def __init__(
        self,
        *,
        store: FrontierCheckpointStore,
        adapter: CheckpointAdapter,
        harness_factory: Callable[[], EnvHarness],
        workspace_tools: WorkspaceTools,
        baseline_policy: PolicySnapshot,
        warm_up_steps: int = 32,
        workers: int = 1,
    ) -> None:
        self.store = store
        self.adapter = adapter
        self.harness_factory = harness_factory
        self.workspace_tools = workspace_tools
        self.baseline_policy = baseline_policy
        self.warm_up_steps = max(0, int(warm_up_steps))
        self.workers = max(1, int(workers))
        self._options_fp = self.adapter.options_fingerprint(None)  # type: ignore[arg-type]
        self._sample_seq: int = 0
        self._cached_base_hash: str = ""
        self._cached_base_compiled: Any = None
        self._cached_cand_hash: str = ""
        self._cached_cand_compiled: Any = None

    def list_checkpoints(
        self,
        min_primary: float | None = None,
        max_primary: float | None = None,
        hazard_cluster_id: str | None = None,
        include_reference: bool = True,
        limit: int = 20,
    ) -> str:
        lim = max(1, min(40, int(limit)))
        self._sample_seq += 1
        summary = self.store.format_summary(
            self.adapter.env_id, self._options_fp, limit=lim
        )
        q = CheckpointQuery(
            env_id=self.adapter.env_id,
            options_fingerprint=self._options_fp,
            min_primary=min_primary,
            max_primary=max_primary,
            hazard_cluster_id=hazard_cluster_id,
            min_samples=lim,
            max_samples=lim,
            allow_reference_fallback=bool(include_reference),
            seed=self._sample_seq,
        )
        sampled = self.store.sample(q)
        if not sampled.checkpoints:
            return f"{summary}\n(no checkpoints match current filter)"
        lines = [
            summary,
            f"Matching sample: self={sampled.self_count}, reference={sampled.reference_count}",
            "ckpt_id|src|label|step|primary|hazard_cluster|novelty",
        ]
        for c in sampled.checkpoints[:lim]:
            hc = c.hazard_cluster_id if c.hazard_cluster_id is not None else "-"
            lines.append(
                f"{c.ckpt_id}|{c.source}|{c.source_label[:12]}|{c.step_idx}|"
                f"{c.primary_metric_at_ckpt:.2f}|{hc}|{c.novelty_key[:24]}"
            )
        return "\n".join(lines)

    def inspect_checkpoint(
        self,
        ckpt_id: str,
        lookback_steps: int = 25,
    ) -> str:
        ckpt = self.store.get_checkpoint(str(ckpt_id))
        if ckpt is None:
            return f"Error: checkpoint `{ckpt_id}` not found."
        lb = max(1, min(60, int(lookback_steps)))

        harness = self.harness_factory()
        try:
            state = self.adapter.restore_checkpoint(harness, ckpt.payload)
            pm = self.adapter.primary_metric_from_state(state)
            snap_parts = [
                f"### Checkpoint `{ckpt.ckpt_id}` (source={ckpt.source}, label={ckpt.source_label}, step={ckpt.step_idx})",
                f"primary={pm:.2f} | turn={getattr(state, 'turn', 0)} | "
                f"pos=({getattr(state, 'y', 0)},{getattr(state, 'x', 0)}) | "
                f"hp={getattr(state, 'hp', 0)}/{getattr(state, 'max_hp', 0)} | "
                f"ac={getattr(state, 'ac', 10)} | msg={str(getattr(state, 'message', '') or '')[:140]}",
            ]
        except Exception as exc:
            return (
                f"Error restoring checkpoint `{ckpt_id}`: {type(exc).__name__}: {exc}"
            )
        finally:
            harness.close()

        # Render preceding lookback trace when prefix-backed with warmup offsets
        if (
            ckpt.payload.kind == "byte_prefix"
            and ckpt.payload.seed is not None
            and len(ckpt.payload.warmup_byte_offsets) >= 2
        ):
            raw_bytes = decompress_blob(ckpt.payload.blob)
            wu = list(ckpt.payload.warmup_byte_offsets)
            # Align offsets up to ckpt.step_idx
            wu_steps = len(wu) - 1
            start_aligned = max(0, ckpt.step_idx - wu_steps)
            full_offsets = ([0] * start_aligned) + wu
            tmp_rec = RunRecord(
                run_id=f"ckpt_preview:{ckpt.ckpt_id}",
                policy_hash=ckpt.source_label,
                seed=int(ckpt.payload.seed),
                primary_metric=float(ckpt.primary_metric_at_ckpt),
                steps=ckpt.step_idx,
                terminal_reason="checkpoint",
                action_bytes=raw_bytes,
                step_byte_offsets=pack_step_offsets(full_offsets),
            )
            s0 = max(start_aligned, ckpt.step_idx - lb)
            s1 = max(s0, ckpt.step_idx - 1)
            trace = render_trace_window(
                tmp_rec,
                start_step=s0,
                end_step=s1,
                include_policy_fn=False,
                role=self.workspace_tools.role,
            )
            snap_parts.append("")
            snap_parts.append(trace)
        return "\n".join(snap_parts)

    def run_counterfactual(
        self,
        ckpt_ids: list[str] | None = None,
        min_primary: float | None = None,
        max_primary: float | None = None,
        hazard_cluster_id: str | None = None,
        n_samples: int = 12,
        horizon_steps: int = 500,
        allow_reference_fallback: bool = True,
    ) -> str:
        n_lim = max(1, min(24, int(n_samples)))
        h_lim = max(10, min(2000, int(horizon_steps)))

        if ckpt_ids:
            chosen = []
            for cid in ckpt_ids[:n_lim]:
                c = self.store.get_checkpoint(str(cid))
                if c is not None and c.replay_verified:
                    chosen.append(c)
            if not chosen:
                return "Error: none of the requested `ckpt_ids` were found or verified."
        else:
            self._sample_seq += 1
            q = CheckpointQuery(
                env_id=self.adapter.env_id,
                options_fingerprint=self._options_fp,
                min_primary=min_primary,
                max_primary=max_primary,
                hazard_cluster_id=hazard_cluster_id,
                min_samples=n_lim,
                max_samples=n_lim,
                allow_reference_fallback=bool(allow_reference_fallback),
                seed=self._sample_seq,
            )
            sampled = self.store.sample(q)
            chosen = sampled.checkpoints
            if not chosen:
                return (
                    "No verified checkpoints available matching the requested filter."
                )

        cand_code, cand_skills = self.workspace_tools.snapshot_workspace()
        cand_hash = compute_policy_hash(cand_code, cand_skills)
        self.workspace_tools.register_policy_source(cand_code, cand_skills)
        base_hash = compute_policy_hash(
            self.baseline_policy.policy_code, self.baseline_policy.skills
        )

        try:
            if (
                self._cached_base_compiled is None
                or self._cached_base_hash != base_hash
            ):
                self._cached_base_compiled = compile_policy_package(
                    self.baseline_policy.policy_code,
                    "",
                    skills=self.baseline_policy.skills,
                )
                self._cached_base_hash = base_hash
            if (
                self._cached_cand_compiled is None
                or self._cached_cand_hash != cand_hash
            ):
                self._cached_cand_compiled = compile_policy_package(
                    cand_code, "", skills=cand_skills
                )
                self._cached_cand_hash = cand_hash
            base_compiled = self._cached_base_compiled
            cand_compiled = self._cached_cand_compiled
        except Exception as exc:
            return f"Error compiling policy for counterfactual: {type(exc).__name__}: {exc}"

        report = run_paired_counterfactuals(
            checkpoints=chosen,
            baseline_policy=base_compiled,
            candidate_policy=cand_compiled,
            adapter=self.adapter,
            harness_factory=self.harness_factory,
            run_store=self.workspace_tools.run_store,
            candidate_policy_hash=cand_hash,
            horizon_steps=h_lim,
            warm_up_steps=self.warm_up_steps,
            workers=self.workers,
            baseline_skills=self.baseline_policy.skills,
            candidate_skills=cand_skills,
        )
        return report.format_summary(max_rows=n_lim)

    def as_extra_coder_tools(
        self,
    ) -> tuple[list[dict[str, Any]], dict[str, Callable[[dict[str, Any]], str]]]:
        """Returns `(tool_specs, tool_handlers)` ready for `DiagnosticianCoderSession.step()`."""

        def _handle_list(args: dict[str, Any]) -> str:
            inc_raw = args.get("include_reference")
            return self.list_checkpoints(
                min_primary=_opt_float(args.get("min_primary")),
                max_primary=_opt_float(args.get("max_primary")),
                hazard_cluster_id=(
                    str(args["hazard_cluster_id"])
                    if args.get("hazard_cluster_id") is not None
                    else None
                ),
                include_reference=True if inc_raw is None else bool(inc_raw),
                limit=safe_as_int(args.get("limit"), 20),
            )

        def _handle_inspect(args: dict[str, Any]) -> str:
            return self.inspect_checkpoint(
                ckpt_id=str(args.get("ckpt_id", "")),
                lookback_steps=safe_as_int(args.get("lookback_steps"), 25),
            )

        def _handle_cf(args: dict[str, Any]) -> str:
            raw_ids = args.get("ckpt_ids")
            ids = (
                [str(x) for x in raw_ids if str(x).strip()]
                if isinstance(raw_ids, list) and raw_ids
                else None
            )
            fb_raw = args.get("allow_reference_fallback")
            return self.run_counterfactual(
                ckpt_ids=ids,
                min_primary=_opt_float(args.get("min_primary")),
                max_primary=_opt_float(args.get("max_primary")),
                hazard_cluster_id=(
                    str(args["hazard_cluster_id"])
                    if args.get("hazard_cluster_id") is not None
                    else None
                ),
                n_samples=safe_as_int(args.get("n_samples"), 12),
                horizon_steps=safe_as_int(args.get("horizon_steps"), 500),
                allow_reference_fallback=True if fb_raw is None else bool(fb_raw),
            )

        return (
            list(FRONTIER_CODER_TOOL_SPECS),
            {
                "list_checkpoints": _handle_list,
                "inspect_checkpoint": _handle_inspect,
                "run_counterfactual": _handle_cf,
            },
        )


__all__ = [
    "FRONTIER_CODER_TOOL_SPECS",
    "FRONTIER_READ_TOOL_SPECS",
    "FrontierToolSurface",
]
