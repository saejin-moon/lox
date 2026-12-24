"""Audit Findings, Execution Witness Filtering & Cohort Telemetry Formatters."""

from __future__ import annotations

import logging
import math
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from lox.core.records import RunRecord
from lox.lang.validate import ValidationResult

_LOG = logging.getLogger(__name__)

if TYPE_CHECKING:
    from lox.author._contracts import ContractScore


@dataclass(frozen=True)
class AuditFinding:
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
            observed_behavior=val.format_summary(),
            affected_run_fraction=1.0,
            kind="validation_error",
        )

    @classmethod
    def from_contract_miss(cls, c_score: ContractScore) -> AuditFinding:
        err_part = f" | error={c_score.error}" if c_score.error else ""
        return cls(
            seed=None,
            start_step=0,
            end_step=0,
            observed_behavior=(
                f"Contract missed (score={c_score.score:.3f}): {c_score.details}{err_part}"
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
        cut = (inc_loc - cand_loc) / float(max(1, inc_loc))
        return cls(
            seed=None,
            start_step=0,
            end_step=0,
            observed_behavior=(
                f"PURIFY LOC reduction target not yet met: "
                f"{cand_loc} vs {inc_loc} ({cut:.1%} < {min_reduction:.1%})."
            ),
            affected_run_fraction=1.0,
            kind="purify_loc_miss",
        )

    @classmethod
    def from_verification_failure(
        cls,
        *,
        kind: str,
        observed_behavior: str,
        affected_run_fraction: float = 1.0,
    ) -> AuditFinding:
        return cls(
            seed=None,
            start_step=0,
            end_step=0,
            observed_behavior=str(observed_behavior),
            affected_run_fraction=float(affected_run_fraction),
            kind=str(kind),
        )

    def format_for_prompt(self) -> str:
        loc = (
            f"seed={self.seed} steps={self.start_step}..{self.end_step} "
            if self.seed is not None
            else ""
        )
        return (
            f"- [{self.kind}] {loc}(affected={self.affected_run_fraction:.1%}): "
            f"{self.observed_behavior}"
        )


def filter_by_execution_witness(
    raw_findings: list[AuditFinding],
    dev_runs: list[RunRecord],
    min_frac: float = 0.05,
) -> list[AuditFinding]:
    """
    Mechanically discards static/hallucinated findings lacking a real seed from `dev_runs`,
    valid step bounds `0 <= start_step <= end_step < run.steps`, or `affected_run_fraction >= min_frac`.
    """
    by_seed: dict[int, list[RunRecord]] = defaultdict(list)
    for r in dev_runs:
        by_seed[int(r.seed)].append(r)

    verified: list[AuditFinding] = []
    for f in raw_findings:
        if f.seed is None:
            continue
        seed_i = int(f.seed)
        matching_runs = by_seed.get(seed_i)
        if not matching_runs:
            continue
        if not math.isfinite(f.affected_run_fraction) or f.affected_run_fraction < float(
            min_frac
        ):
            continue
        if not str(f.observed_behavior or "").strip():
            continue
        s0 = int(f.start_step)
        s1 = int(f.end_step)
        if s0 < 0 or s1 < s0:
            continue
        if not any(s1 < int(r.steps) for r in matching_runs):
            continue
        verified.append(f)
    return verified


def format_cohort_telemetry(
    runs: list[RunRecord],
    *,
    title: str = "Cohort Telemetry Summary",
    max_rows: int = 12,
) -> str:
    """Renders compact domain-agnostic telemetry summary & run table for Strategist/Coder/Auditor."""
    if not runs:
        return f"### {title}\n(no runs)"

    primaries = [float(r.primary_metric) for r in runs]
    mean_p = float(np.mean(primaries))
    p90_p = float(np.percentile(primaries, 90))
    max_p = float(max(primaries))
    min_p = float(min(primaries))

    term_counts: Counter[str] = Counter()
    act_totals: Counter[str] = Counter()
    cause_counts: Counter[str] = Counter()
    hunger_counts: Counter[int] = Counter()
    aux_vals: dict[str, list[float]] = defaultdict(list)
    collapses = 0
    exc_runs = 0
    for r in runs:
        term_counts[str(r.terminal_reason or "unknown")] += 1
        if r.entropy_collapse_step is not None:
            collapses += 1
        if str(r.terminal_reason or "").lower() == "exception" or (
            r.aux_metrics.get("policy_exceptions", 0.0) > 0.0
        ):
            exc_runs += 1
        for act_nm, cnt in (r.action_hist or {}).items():
            act_totals[str(act_nm)] += int(cnt)
        ps = r.penultimate_state or {}
        dc = str(ps.get("death_cause") or "").strip()
        if dc:
            cause_counts[dc] += 1
        hv = ps.get("hunger_state")
        if hv is not None and not isinstance(hv, bool):
            hunger_counts[int(hv)] += 1
        for ak, av in (r.aux_metrics or {}).items():
            if av is not None and math.isfinite(float(av)):
                aux_vals[str(ak)].append(float(av))

    lines: list[str] = [
        f"### {title} (n={len(runs)})",
        f"- primary_metric: mean={mean_p:.3f}, p90={p90_p:.2f}, min={min_p:.2f}, max={max_p:.2f} | "
        f"exceptions={exc_runs}, collapses={collapses}",
        "- terminals: "
        + ", ".join(f"{k}:{v}" for k, v in sorted(term_counts.items())),
    ]
    if cause_counts:
        top_causes = ", ".join(f"{c}:{n}" for c, n in cause_counts.most_common(10))
        lines.append(f"- death_causes: {top_causes}")
    if hunger_counts:
        h_str = ", ".join(f"h{k}:{v}" for k, v in sorted(hunger_counts.items()))
        lines.append(f"- final_hunger_state: {h_str}")
    if act_totals:
        top_acts = ", ".join(f"{a}:{c}" for a, c in act_totals.most_common(12))
        lines.append(f"- actions: {top_acts}")
        # Domain-agnostic coverage diff against the native Action enum
        try:
            from lox.env.actions import Action as _Action

            used_names: set[str] = set()
            for a_key in act_totals:
                if a_key.startswith("seq(") and a_key.endswith(")"):
                    for tok in a_key[4:-1].split(","):
                        nm = tok.strip()
                        if nm:
                            used_names.add(nm)
                else:
                    used_names.add(a_key)
            untouched = sorted(
                m.name
                for m in _Action
                if m.name not in used_names
                and m.name not in ("N", "S", "E", "W", "NE", "NW", "SE", "SW", "MORE", "ESC", "WAIT")
            )
            if untouched:
                lines.append(
                    f"- untouched_actions (diagnostic only — tie any target to an observed bottleneck; {len(untouched)} at 0%): "
                    + ", ".join(untouched)
                )
        except Exception as exc:
            _LOG.warning("Failed computing untouched action coverage: %s", exc)
    if aux_vals:
        aux_parts: list[str] = []
        for ak in sorted(aux_vals.keys()):
            vals = aux_vals[ak]
            aux_parts.append(
                f"{ak}[{min(vals):.1f}..{max(vals):.1f}, avg={float(np.mean(vals)):.1f}]"
            )
        lines.append("- aux: " + ", ".join(aux_parts[:10]))

    lines.append("")
    lines.append("run_id|seed|primary|steps|terminal|collapse_step|top_fns")
    # Prioritize exception/collapse/worst runs then top runs so agents inspect diverse evidence
    ordered = sorted(
        runs,
        key=lambda r: (
            0 if str(r.terminal_reason) == "exception" else 1,
            0 if r.entropy_collapse_step is not None else 1,
            r.primary_metric,
            r.seed,
        ),
    )
    row_limit = max(1, int(max_rows))
    if len(ordered) > row_limit and row_limit >= 4:
        best_k = min(3, max(1, row_limit // 4))
        worst_k = row_limit - best_k
        picked_ids = {r.run_id for r in ordered[:worst_k]}
        best_tail = [
            r
            for r in sorted(
                runs, key=lambda r: (-float(r.primary_metric), -int(r.steps), int(r.seed))
            )
            if r.run_id not in picked_ids
        ][:best_k]
        selected_rows = ordered[:worst_k] + best_tail
    else:
        selected_rows = ordered[:row_limit]
    for r in selected_rows:
        fns = ",".join(
            f"{fn}:{cnt}"
            for fn, cnt in sorted(
                (r.fn_call_counts or {}).items(), key=lambda kv: (-kv[1], kv[0])
            )[:3]
        )
        lines.append(
            f"{r.run_id}|{r.seed}|{r.primary_metric:.2f}|{r.steps}|"
            f"{r.terminal_reason}|{r.entropy_collapse_step}|{fns or '-'}"
        )
    return "\n".join(lines)
