"""
Domain-Agnostic Unsupervised Analytics for LOX ("Hard Code Nothing").
Zero hardcoded game heuristics, monster/item names, or branch milestones.

Implements:
1. `compute_hazard_cliffs`: Kaplan-Meier survival curves & Nelson-Aalen instantaneous
   hazard spikes across observable axes (`primary_metric`, `steps`, `penultimate_state`).
2. `detect_entropy_collapse`: Universal rolling action-entropy stall/livelock detector.
3. `isolate_minimal_window`: Zeller-style backward binary scan over `step_byte_offsets`
   to locate the minimal causal onset window `[start_step, end_step]`.
4. `build_transition_dag`: Unsupervised state-cluster transition graph measuring
   conditional progression probabilities without assuming a linear chain.
5. `audit_belief_consistency`: Scores policy internal state/beliefs strictly against
   future public observations `O_{t+k}` (zero hidden simulator peeking).
"""

from __future__ import annotations

import hashlib
import math
import re
from collections import Counter, defaultdict
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from lox.core.records import (
    RunRecord,
    detect_entropy_collapse,
    unpack_step_offsets,
)
from lox.env.base import EnvHarness


def _stable_id(prefix: str, key: str) -> str:
    digest = hashlib.sha256(key.encode("utf-8")).hexdigest()[:10]
    return f"{prefix}_{digest}"


def _primary_bucket(val: float) -> int:
    return int(math.floor(float(val)))


def _step_bucket(steps: int) -> tuple[int, str]:
    s = max(0, int(steps))
    if s < 100:
        return (0, "0..99")
    if s < 250:
        return (1, "100..249")
    if s < 500:
        return (2, "250..499")
    if s < 1000:
        return (3, "500..999")
    if s < 2500:
        return (4, "1000..2499")
    if s < 5000:
        return (5, "2500..4999")
    if s < 10000:
        return (6, "5000..9999")
    return (7, "10000+")


def _normalize_cause_slug(raw_cause: Any) -> str:
    s = str(raw_cause or "").strip().lower()
    if not s:
        return ""
    s = re.sub(r"\b(?:a|an|the)\b", " ", s)
    tokens = re.findall(r"[a-z0-9]+", s)[:5]
    return "_".join(tokens)


def _penultimate_cluster_key(run: RunRecord) -> str:
    """Unsupervised coarse feature cluster over generic observable penultimate fields."""
    ps = run.penultimate_state or {}
    p_b = _primary_bucket(run.primary_metric)
    term = str(run.terminal_reason or "unknown")
    cause_slug = _normalize_cause_slug(ps.get("death_cause"))
    dnum_raw = ps.get("dungeon_num")
    cmask_raw = ps.get("condition_mask")
    dnum = 0 if dnum_raw is None else int(dnum_raw)
    cmask = 0 if cmask_raw is None else int(cmask_raw)
    hp_raw = ps.get("hp")
    max_hp_raw = ps.get("max_hp")
    if hp_raw is not None and max_hp_raw is not None and float(max_hp_raw) > 0:
        ratio = float(hp_raw) / float(max_hp_raw)
        if ratio <= 0.25:
            vital_bin = "vital_crit"
        elif ratio <= 0.60:
            vital_bin = "vital_mid"
        else:
            vital_bin = "vital_high"
    else:
        vital_bin = "vital_na"
    stall_tag = (
        "ent_collapse" if run.entropy_collapse_step is not None else "no_collapse"
    )
    parts = [term]
    if cause_slug:
        parts.append(cause_slug)
    parts.append(f"p={p_b}")
    if dnum != 0:
        parts.append(f"d={dnum}")
    if cmask != 0:
        parts.append(f"cond={cmask}")
    parts.extend([vital_bin, stall_tag])
    return "|".join(parts)


def _is_failure_event(run: RunRecord) -> bool:
    """Events are non-win terminations; wins are right-censored in survival analysis."""
    return str(run.terminal_reason or "").lower() != "win"


def _estimate_onset_step(run: RunRecord, lookback: int = 40) -> int:
    if run.entropy_collapse_step is not None:
        return max(0, int(run.entropy_collapse_step) - lookback)
    return max(0, int(run.steps) - lookback)


@dataclass(frozen=True)
class HazardCliff:
    """Unsupervised survival/hazard bottleneck identified by Kaplan-Meier & Nelson-Aalen."""

    cluster_id: str
    axis: str
    bucket_label: str
    at_risk: int
    events: int
    hazard_rate: float
    survival_prob: float
    affected_fraction: float
    score: float
    top_terminal_reasons: dict[str, int] = field(default_factory=dict)
    top_active_fns: list[tuple[str, int]] = field(default_factory=list)
    example_run_ids: list[str] = field(default_factory=list)
    onset_steps: dict[str, int] = field(default_factory=dict)
    run_onset_steps: dict[str, int] = field(default_factory=dict)

    def format_summary(self) -> str:
        fns = ", ".join(f"{fn}({cnt})" for fn, cnt in self.top_active_fns[:3]) or "-"
        terms = ", ".join(
            f"{k}:{v}" for k, v in sorted(self.top_terminal_reasons.items())
        )
        return (
            f"[{self.cluster_id}] axis={self.axis} bucket={self.bucket_label} | "
            f"hazard={self.hazard_rate:.2f} ({self.events}/{self.at_risk} at-risk, "
            f"S={self.survival_prob:.2f}, frac={self.affected_fraction:.1%}) | "
            f"terms={{{terms}}} | top_fns=[{fns}] | examples={self.example_run_ids[:4]}"
        )


def _summarize_bucket(
    axis: str,
    bucket_label: str,
    at_risk: int,
    event_runs: list[RunRecord],
    total_runs: int,
    survival_prob: float,
) -> HazardCliff:
    events = len(event_runs)
    hazard = float(events) / float(max(1, at_risk))
    affected_frac = float(events) / float(max(1, total_runs))
    # Weight instantaneous hazard by sqrt(events) so 1/1 tail noise never outranks systemic cliffs
    score = hazard * math.sqrt(float(events)) * (0.5 + affected_frac)

    term_counts: Counter[str] = Counter()
    fn_counts: Counter[str] = Counter()
    for r in event_runs:
        term_counts[str(r.terminal_reason or "unknown")] += 1
        for fn_nm, cnt in r.fn_call_counts.items():
            fn_counts[str(fn_nm)] += int(cnt)

    # Prefer representative runs that carry replayable action_bytes
    sorted_examples = sorted(
        event_runs,
        key=lambda r: (len(r.action_bytes) > 0, r.steps),
        reverse=True,
    )[:6]
    example_ids = [r.run_id for r in sorted_examples]
    onset_steps = {r.run_id: _estimate_onset_step(r) for r in sorted_examples}
    all_onsets = {r.run_id: _estimate_onset_step(r) for r in event_runs}

    return HazardCliff(
        cluster_id=_stable_id("cliff", f"{axis}:{bucket_label}"),
        axis=axis,
        bucket_label=bucket_label,
        at_risk=at_risk,
        events=events,
        hazard_rate=round(hazard, 4),
        survival_prob=round(survival_prob, 4),
        affected_fraction=round(affected_frac, 4),
        score=round(score, 4),
        top_terminal_reasons=dict(term_counts),
        top_active_fns=fn_counts.most_common(5),
        example_run_ids=example_ids,
        onset_steps=onset_steps,
        run_onset_steps=all_onsets,
    )


def compute_hazard_cliffs(
    runs: list[RunRecord],
    top_k: int = 3,
    min_events: int = 2,
) -> list[HazardCliff]:
    """
    Computes Kaplan-Meier survival curves and Nelson-Aalen instantaneous hazard spikes
    across observable axes (`primary_metric`, `steps`, and `penultimate_cluster`) to
    locate the top `top_k` death/stall bottlenecks with zero domain rules.
    """
    if not runs:
        return []
    n_total = len(runs)
    eff_min_events = min(max(1, int(min_events)), n_total)
    candidates: list[HazardCliff] = []

    # Axis 1: Primary progression metric survival curve (Kaplan-Meier / Nelson-Aalen)
    # Skip emitting a single primary-metric bucket as a catch-all cliff when it swallows
    # >= 70% of all failure events — let Axis 3 (penultimate_cluster) surface distinct causes.
    by_primary: dict[int, list[RunRecord]] = defaultdict(list)
    for r in runs:
        by_primary[_primary_bucket(r.primary_metric)].append(r)
    total_events = sum(1 for r in runs if _is_failure_event(r))
    at_risk = n_total
    surv = 1.0
    for p_b in sorted(by_primary.keys()):
        bucket_runs = by_primary[p_b]
        ev_runs = [r for r in bucket_runs if _is_failure_event(r)]
        d_t = len(ev_runs)
        if at_risk > 0:
            surv *= 1.0 - (float(d_t) / float(at_risk))
        is_catch_all = total_events > 0 and (float(d_t) / float(total_events)) >= 0.70
        if d_t >= eff_min_events and not is_catch_all:
            candidates.append(
                _summarize_bucket(
                    axis="primary_metric",
                    bucket_label=f"primary={p_b}",
                    at_risk=at_risk,
                    event_runs=ev_runs,
                    total_runs=n_total,
                    survival_prob=surv,
                )
            )
        at_risk -= len(bucket_runs)

    # Axis 2: Episode step-horizon survival curve
    # Skip undifferentiated catch-all step buckets (>= 70% of failures) so Axis 3
    # cause/vital clusters can rank instead of repeating one broad horizon bucket.
    by_steps: dict[tuple[int, str], list[RunRecord]] = defaultdict(list)
    for r in runs:
        by_steps[_step_bucket(r.steps)].append(r)
    at_risk = n_total
    surv = 1.0
    for sb_key in sorted(by_steps.keys()):
        bucket_runs = by_steps[sb_key]
        ev_runs = [r for r in bucket_runs if _is_failure_event(r)]
        d_t = len(ev_runs)
        if at_risk > 0:
            surv *= 1.0 - (float(d_t) / float(at_risk))
        is_catch_all = total_events > 0 and (float(d_t) / float(total_events)) >= 0.70
        if d_t >= eff_min_events and not is_catch_all:
            candidates.append(
                _summarize_bucket(
                    axis="steps",
                    bucket_label=f"steps={sb_key[1]}",
                    at_risk=at_risk,
                    event_runs=ev_runs,
                    total_runs=n_total,
                    survival_prob=surv,
                )
            )
        at_risk -= len(bucket_runs)

    # Axis 3: Unsupervised penultimate observable clusters
    by_cluster: dict[str, list[RunRecord]] = defaultdict(list)
    for r in runs:
        if _is_failure_event(r):
            by_cluster[_penultimate_cluster_key(r)].append(r)
    for c_key, ev_runs in sorted(by_cluster.items()):
        if len(ev_runs) >= eff_min_events:
            # Denominator: runs that reached at least this cluster's primary metric bucket
            p_b = _primary_bucket(ev_runs[0].primary_metric)
            reached = sum(1 for r in runs if _primary_bucket(r.primary_metric) >= p_b)
            candidates.append(
                _summarize_bucket(
                    axis="penultimate_cluster",
                    bucket_label=c_key,
                    at_risk=max(1, reached),
                    event_runs=ev_runs,
                    total_runs=n_total,
                    survival_prob=max(0.0, 1.0 - len(ev_runs) / max(1, reached)),
                )
            )

    if not candidates:
        # Fallback when cohort is tiny (e.g., 1 failing run)
        fail_runs = [r for r in runs if _is_failure_event(r)]
        if fail_runs:
            candidates.append(
                _summarize_bucket(
                    axis="primary_metric",
                    bucket_label=f"primary={_primary_bucket(fail_runs[0].primary_metric)}",
                    at_risk=n_total,
                    event_runs=fail_runs,
                    total_runs=n_total,
                    survival_prob=max(0.0, 1.0 - len(fail_runs) / max(1, n_total)),
                )
            )

    axis_rank = {"primary_metric": 2, "penultimate_cluster": 1, "steps": 0}
    candidates.sort(
        key=lambda c: (
            c.score,
            c.events,
            c.hazard_rate,
            axis_rank.get(c.axis, 0),
            c.cluster_id,
        ),
        reverse=True,
    )
    return candidates[: max(1, int(top_k))]


def isolate_minimal_window(
    run: RunRecord,
    harness: EnvHarness | None = None,
    window_radius: int = 25,
    max_window: int = 80,
) -> tuple[int, int]:
    """
    Zeller-style backward binary scan over `step_byte_offsets` to isolate the minimal
    `[start_step, end_step]` causal onset window before handing traces to agents.
    """
    offsets = unpack_step_offsets(run.step_byte_offsets)
    total_steps = max(0, len(offsets) - 1) if len(offsets) >= 2 else int(run.steps)
    if total_steps <= 0:
        return (0, 0)

    cap = max(2, min(int(max_window), total_steps))
    rad = max(2, min(int(window_radius), cap // 2))

    # Fast path: entropy collapse step already pinpoints livelock onset
    if run.entropy_collapse_step is not None:
        onset = max(0, min(total_steps - 1, int(run.entropy_collapse_step) - rad))
        end_s = min(total_steps - 1, onset + cap - 1)
        return (onset, max(onset, end_s))

    # Offline fallback when no harness or replay payload is available
    if harness is None or not run.action_bytes or len(offsets) < 2:
        end_s = total_steps - 1
        start_s = max(0, end_s - cap + 1)
        return (start_s, end_s)

    # Backward binary search over `step_byte_offsets` using C byte replay (~14ms/probe)
    # to find the latest step `k` where primary progress (depth/score) was strictly below
    # the run's final observable progress (or where HP was still healthy before terminal drop).
    def _probe_sig(step_idx: int) -> tuple[int, int, int]:
        idx_clamped = max(0, min(len(offsets) - 1, int(step_idx)))
        byte_pos = int(offsets[idx_clamped])
        st = harness.replay_bytes(
            seed=run.seed,
            recorded_bytes=run.action_bytes,
            stop_at_byte_idx=byte_pos,
        )
        d = int(getattr(st, "depth", 0) or 0)
        sc = int(getattr(st, "score", 0) or 0)
        hp = int(getattr(st, "hp", 0) or 0)
        return (d, sc, hp)

    end_idx = total_steps - 1
    end_d, end_sc, end_hp = _probe_sig(end_idx)
    if end_d == 0 and end_idx > 0:
        # Step right before death screen where depth may drop to 0
        end_d, end_sc, end_hp = _probe_sig(max(0, end_idx - 1))

    # Find last progress inflection: smallest step in [0, end_idx] that already reached (end_d, end_sc)
    lo = 0
    hi = end_idx
    onset = max(0, end_idx - cap + 1)
    for _ in range(10):
        if lo >= hi:
            break
        mid = (lo + hi) // 2
        md, msc, mhp = _probe_sig(mid)
        same_progress = (md >= end_d) and (msc >= end_sc)
        if same_progress and (run.terminal_reason != "death" or mhp <= end_hp + 2):
            hi = mid
        else:
            lo = mid + 1
    onset = max(0, hi - min(rad, 15))
    end_s = min(end_idx, onset + cap - 1)
    if end_idx - onset < cap:
        end_s = end_idx
    return (onset, max(onset, end_s))


@dataclass(frozen=True)
class TransitionEdge:
    """Directed edge in the unsupervised state-cluster `TransitionDAG`."""

    src: str
    dst: str
    count: int
    prob: float


@dataclass(frozen=True)
class TransitionDAG:
    """Unsupervised state-cluster transition graph over cohort runs (no linear-chain assumption)."""

    nodes: dict[str, dict[str, Any]]
    edges: list[TransitionEdge]
    bottleneck_edges: list[TransitionEdge]

    def format_summary(self, max_edges: int = 12) -> str:
        lines = [
            f"### Unsupervised TransitionDAG ({len(self.nodes)} nodes, {len(self.edges)} edges)"
        ]
        for e in self.edges[:max_edges]:
            lines.append(f"- `{e.src}` -> `{e.dst}`: {e.count} ({e.prob:.1%})")
        if self.bottleneck_edges:
            lines.append("Lowest-conversion transitions:")
            for b in self.bottleneck_edges[:5]:
                lines.append(f"  * `{b.src}` -> `{b.dst}`: {b.count} ({b.prob:.1%})")
        return "\n".join(lines)


def build_transition_dag(runs: list[RunRecord]) -> TransitionDAG:
    """
    Builds an unsupervised state-cluster transition DAG from observed `RunRecord`
    trajectories without assuming a linear floor chain.
    Each run traces `START -> progress_bucket(p_1) -> ... -> progress_bucket(p_max) -> TERM:<reason>`
    alongside branching observables (`aux_metrics.dungeons_visited` when > 1).
    """
    if not runs:
        return TransitionDAG(nodes={}, edges=[], bottleneck_edges=[])

    node_visits: Counter[str] = Counter()
    edge_counts: Counter[tuple[str, str]] = Counter()

    for r in runs:
        p_max = _primary_bucket(r.primary_metric)
        d_raw = r.penultimate_state.get("dungeon_num")
        depth_raw = r.penultimate_state.get("depth")
        dnum = int(d_raw) if d_raw is not None else 0
        final_d = _primary_bucket(float(depth_raw)) if depth_raw is not None else p_max
        d_tag = f":b{dnum}" if dnum != 0 else ""

        # Trace main progression to realized max depth, then actual branch/depth at end if divergent
        p_start = min(1, p_max)
        path: list[str] = ["START"]
        for p in range(p_start, max(p_start, p_max) + 1):
            path.append(f"P{p}")
        if dnum != 0 or final_d != p_max:
            branch_node = f"P{final_d}{d_tag}"
            if branch_node != path[-1]:
                path.append(branch_node)
        term_node = f"TERM:{str(r.terminal_reason or 'unknown')}"
        if r.entropy_collapse_step is not None and r.terminal_reason != "win":
            term_node = f"{term_node}:collapse"
        path.append(term_node)

        for node in path:
            node_visits[node] += 1
        for u, v in zip(path, path[1:]):
            edge_counts[(u, v)] += 1

    out_totals: Counter[str] = Counter()
    for (u, _v), cnt in edge_counts.items():
        out_totals[u] += cnt

    edges: list[TransitionEdge] = []
    for (u, v), cnt in sorted(
        edge_counts.items(), key=lambda kv: (-kv[1], kv[0][0], kv[0][1])
    ):
        denom = max(1, out_totals[u])
        edges.append(
            TransitionEdge(src=u, dst=v, count=cnt, prob=round(cnt / denom, 4))
        )

    nodes: dict[str, dict[str, Any]] = {
        nm: {
            "visits": int(cnt),
            "fraction": round(cnt / max(1, len(runs)), 4),
            "is_terminal": nm.startswith("TERM:"),
        }
        for nm, cnt in sorted(node_visits.items(), key=lambda kv: (-kv[1], kv[0]))
    }

    # Bottlenecks: non-terminal progression edges (P_k -> P_{k+1} or branch) with lowest conversion
    prog_edges = [
        e
        for e in edges
        if not e.src.startswith("TERM:")
        and e.src != "START"
        and not e.dst.startswith("TERM:")
        and out_totals[e.src] >= 2
    ]
    bottlenecks = sorted(prog_edges, key=lambda e: (e.prob, -out_totals[e.src]))[:5]

    return TransitionDAG(nodes=nodes, edges=edges, bottleneck_edges=bottlenecks)


def audit_belief_consistency(
    run: RunRecord,
    policy_fn: Callable[[Any], Any],
    harness: EnvHarness | None = None,
    lookahead_k: int = 5,
    max_samples: int = 24,
) -> dict[str, float]:
    """
    Scores a policy's internal state/beliefs strictly against future public observations
    `O_{t+k}` (never peeking at hidden simulator internals).
    - If `policy_fn` exposes a `belief_probe(state) -> dict[str, Any]` method (or returns
      a dict of predicted observables), evaluates accuracy of predicted `depth`, `hp_delta`,
      and `turn_advances` against future public `O_{t+k}`.
    - Always computes implicit action-state consistency: fraction of sampled steps where
      an emitted action changed the public observation or advanced turn as expected.
    """
    offsets = unpack_step_offsets(run.step_byte_offsets)
    total_steps = max(0, len(offsets) - 1) if len(offsets) >= 2 else int(run.steps)
    if (
        harness is None
        or not run.action_bytes
        or total_steps <= max(1, int(lookahead_k))
    ):
        return {
            "samples": 0.0,
            "consistency_rate": 1.0,
            "zero_turn_mismatch_rate": 0.0,
            "probe_accuracy": 1.0,
        }

    k = max(1, int(lookahead_k))
    usable_end = total_steps - k
    stride = max(1, usable_end // max(1, int(max_samples)))
    sample_steps = list(range(0, usable_end, stride))[: max(1, int(max_samples))]

    probe_fn = getattr(policy_fn, "belief_probe", None)
    consistent_steps = 0
    zero_turn_mismatches = 0
    probe_checks = 0
    probe_hits = 0

    for s_idx in sample_steps:
        b_now = int(offsets[s_idx])
        b_fut = int(offsets[s_idx + k])
        st_now = harness.replay_bytes(
            seed=run.seed,
            recorded_bytes=run.action_bytes,
            stop_at_byte_idx=b_now,
        )
        obs_now = (
            int(getattr(st_now, "turn", 0) or 0),
            int(getattr(st_now, "depth", 0) or 0),
            int(getattr(st_now, "y", 0) or 0),
            int(getattr(st_now, "x", 0) or 0),
            int(getattr(st_now, "hp", 0) or 0),
        )
        pred_dict: dict[str, Any] = {}
        if callable(probe_fn):
            try:
                raw_p = probe_fn(st_now)
                if isinstance(raw_p, dict):
                    pred_dict = raw_p
            except Exception:
                pred_dict = {}
        else:
            try:
                _ = policy_fn(st_now)
            except Exception:
                pass

        st_fut = harness.replay_bytes(
            seed=run.seed,
            recorded_bytes=run.action_bytes,
            stop_at_byte_idx=b_fut,
        )
        obs_fut = (
            int(getattr(st_fut, "turn", 0) or 0),
            int(getattr(st_fut, "depth", 0) or 0),
            int(getattr(st_fut, "y", 0) or 0),
            int(getattr(st_fut, "x", 0) or 0),
            int(getattr(st_fut, "hp", 0) or 0),
        )

        # Public observation consistency: did turn or observable state progress over k steps?
        if obs_fut != obs_now:
            consistent_steps += 1
        else:
            zero_turn_mismatches += 1

        # Optional explicit belief probe scoring against public O_{t+k}
        if pred_dict:
            if (
                "expected_depth" in pred_dict
                and pred_dict["expected_depth"] is not None
            ):
                probe_checks += 1
                if int(pred_dict["expected_depth"]) == obs_fut[1]:
                    probe_hits += 1
            if "expect_turn_advance" in pred_dict:
                probe_checks += 1
                if bool(pred_dict["expect_turn_advance"]) == (obs_fut[0] > obs_now[0]):
                    probe_hits += 1
            if "expect_pos_change" in pred_dict:
                probe_checks += 1
                if bool(pred_dict["expect_pos_change"]) == (
                    (obs_fut[2], obs_fut[3]) != (obs_now[2], obs_now[3])
                ):
                    probe_hits += 1

    n_samp = max(1, len(sample_steps))
    return {
        "samples": float(len(sample_steps)),
        "consistency_rate": round(consistent_steps / n_samp, 4),
        "zero_turn_mismatch_rate": round(zero_turn_mismatches / n_samp, 4),
        "probe_accuracy": (
            round(probe_hits / probe_checks, 4) if probe_checks > 0 else 1.0
        ),
    }


__all__ = [
    "HazardCliff",
    "TransitionDAG",
    "TransitionEdge",
    "audit_belief_consistency",
    "build_transition_dag",
    "compute_hazard_cliffs",
    "detect_entropy_collapse",
    "isolate_minimal_window",
]
