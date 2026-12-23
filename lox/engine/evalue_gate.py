"""
Anytime-Valid Sequential E-Value & Group-Sequential Outer Gate (`lox/engine/evalue_gate.py`).

Strictly isolated from inner-loop checkpoints, reference banks, and dev seeds:
evaluates candidate vs incumbent from `step = 0` on paired unseen seeds using
either ONS betting e-processes (`ons`) or Bonferroni-adjusted Wallace group-sequential
paired t-tests (`gs_t`) with single-barrier mixed-policy `evaluate_batch` and
per-generation `incumbent_cache`.
"""

from __future__ import annotations

import inspect
import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any

from lox.core.records import RunRecord, compute_policy_hash
from lox.engine.phase2_contracts import (
    GateMethod,
    GateMode,
    GateStatus,
    IncumbentCacheKey,
)
from lox.runner.pool import PersistentEvalPool


def _count_sloc(code: str) -> int:
    return sum(
        1
        for ln in (code or "").splitlines()
        if ln.strip() and not ln.strip().startswith("#")
    )


@dataclass(frozen=True)
class PolicySnapshot:
    policy_code: str
    skills: dict[str, str] = field(default_factory=dict)

    @property
    def total_loc(self) -> int:
        tot = len((self.policy_code or "").splitlines())
        for src in self.skills.values():
            tot += len((src or "").splitlines())
        return tot

    @property
    def total_sloc(self) -> int:
        tot = _count_sloc(self.policy_code)
        for src in self.skills.values():
            tot += _count_sloc(src)
        return tot


def _coerce_snapshot(
    obj: PolicySnapshot | tuple[str, dict[str, str]] | Any,
) -> PolicySnapshot:
    if isinstance(obj, PolicySnapshot):
        return obj
    if isinstance(obj, tuple) and len(obj) == 2:
        return PolicySnapshot(policy_code=str(obj[0] or ""), skills=dict(obj[1] or {}))
    code = getattr(obj, "policy_code", None)
    skills = getattr(obj, "skills", None)
    if code is not None:
        return PolicySnapshot(policy_code=str(code), skills=dict(skills or {}))
    raise TypeError(f"Cannot coerce {type(obj).__name__} to PolicySnapshot.")


class BettingEProcess:
    """
    One-sided ONS betting test supermartingale for bounded payoffs g_i in [-1, 1]
    under H0: E[g_i] <= 0. Enforces predictable lam in [0, max_bet].
    """

    max_bet: float
    lam: float
    grad_sq_sum: float
    log_wealth: float
    steps: int

    def __init__(self, max_bet: float = 0.5) -> None:
        self.max_bet = max(0.01, min(0.95, float(max_bet)))
        self.lam = 0.0
        self.grad_sq_sum = 0.0
        self.log_wealth = 0.0
        self.steps = 0

    @property
    def wealth(self) -> float:
        if self.log_wealth >= 700.0:
            return math.exp(700.0)
        return math.exp(self.log_wealth)

    def update(self, g_i: float) -> float:
        g = max(-1.0, min(1.0, float(g_i)))
        factor = max(1e-12, 1.0 + self.lam * g)
        self.log_wealth += math.log(factor)
        self.steps += 1
        if g != 0.0:
            grad = -g / factor
            self.grad_sq_sum += grad * grad
            eta = 2.0 / (2.0 - math.log(3.0))
            step = eta * grad / (1.0 + self.grad_sq_sum)
            self.lam = max(0.0, min(self.max_bet, self.lam - step))
        return self.wealth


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
) -> tuple[GateStatus, float, float, int]:
    """Evaluates paired deltas sequentially via forward & reverse ONS betting e-processes."""
    eff_alpha = max(1e-6, min(0.5, float(alpha)))
    eff_beta = max(1e-6, min(0.5, float(beta)))
    thresh_win = 1.0 / eff_alpha
    thresh_fut = 1.0 / eff_beta

    fwd = BettingEProcess(max_bet=max_bet)
    rev = BettingEProcess(max_bet=max_bet)
    default_r = max(3.0, float(adaptive_scale_floor))
    prev_max_abs = 0.0
    n_used = 0

    for idx, raw_d in enumerate(deltas):
        d = float(raw_d) + float(margin)
        d_rev = -float(raw_d) - float(margin)
        if scale_r is not None:
            r_cur = max(1e-6, float(scale_r))
        elif idx < int(adaptive_warmup_pairs):
            r_cur = default_r
        else:
            r_cur = max(default_r, prev_max_abs)

        g_fwd = max(-1.0, min(1.0, d / r_cur))
        g_rev = max(-1.0, min(1.0, d_rev / r_cur))
        w = fwd.update(g_fwd)
        rw = rev.update(g_rev)
        n_used += 1

        abs_d = abs(d)
        if abs_d > prev_max_abs:
            prev_max_abs = abs_d

        if w >= thresh_win:
            return "PROMOTE", w, rw, n_used
        if rw >= thresh_fut:
            return "REJECT_FUTILITY", w, rw, n_used

    return "REJECT_MAX_N", fwd.wealth, rev.wealth, n_used


def _wallace_one_sided_p(t_stat: float, df: int) -> float:
    """Conservative Wallace (1959) Student-t upper-tail p-value bound."""
    if df <= 0 or not math.isfinite(t_stat):
        return 1.0
    if t_stat <= 0.0:
        return 0.5
    nu = float(df)
    z = ((8.0 * nu + 1.0) / (8.0 * nu + 3.0)) * math.sqrt(
        nu * math.log1p((t_stat * t_stat) / nu)
    )
    return 0.5 * math.erfc(z / math.sqrt(2.0))


def _default_gs_looks(max_n: int, midcheck_n: int | None) -> list[int]:
    base = [32, 64, 128, 256, 384, 512]
    looks = [x for x in base if x <= max_n]
    if (
        midcheck_n is not None
        and 16 <= int(midcheck_n) <= max_n
        and int(midcheck_n) not in looks
    ):
        looks.append(int(midcheck_n))
    if max_n > 0 and max_n not in looks:
        looks.append(max_n)
    looks.sort()
    return looks or ([max_n] if max_n > 0 else [])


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
) -> tuple[GateStatus, float, float, int]:
    """
    Scale-invariant Group-Sequential Paired t-Test using Bonferroni alpha/K across
    scheduled looks + Wallace Student-t-to-Normal conservative bound, plus reverse
    ONS futility e-process and optional midcheck early stopping.
    """
    delta_list = [float(d) for d in deltas]
    n_total = len(delta_list) if max_n is None else min(len(delta_list), int(max_n))
    if n_total <= 0:
        return "REJECT_MAX_N", 0.0, 1.0, 0

    eff_alpha = max(1e-6, min(0.5, float(alpha)))
    eff_beta = max(1e-6, min(0.5, float(beta)))
    thresh_fut = 1.0 / eff_beta

    if looks is not None:
        sched = sorted({int(x) for x in looks if 2 <= int(x) <= n_total})
        if not sched and n_total >= 2:
            sched = [n_total]
    else:
        sched = _default_gs_looks(n_total, midcheck_n)

    k_looks = max(1, len(sched))
    alpha_per_look = eff_alpha / float(k_looks)
    look_set = set(sched)

    rev_proc = BettingEProcess(max_bet=0.75)
    prev_max_abs = 0.0
    mean_acc = 0.0
    m2_acc = 0.0
    t_stat = 0.0
    p_val = 1.0

    for idx in range(n_total):
        n = idx + 1
        x = delta_list[idx] + float(margin)
        diff = x - mean_acc
        mean_acc += diff / float(n)
        m2_acc += diff * (x - mean_acc)

        r_cur = 3.0 if idx < 16 else max(3.0, prev_max_abs)
        rw = rev_proc.update(max(-1.0, min(1.0, -x / r_cur)))
        if abs(x) > prev_max_abs:
            prev_max_abs = abs(x)

        if n >= 2:
            var = m2_acc / float(n - 1)
            se = math.sqrt(var / float(n)) if var > 0.0 else 0.0
            if se > 1e-12:
                t_stat = mean_acc / se
            elif mean_acc > 1e-12:
                t_stat = 100.0
            elif mean_acc < -1e-12:
                t_stat = -100.0
            else:
                t_stat = 0.0
            p_val = _wallace_one_sided_p(t_stat, n - 1)

        if rw >= thresh_fut and n >= 16:
            return "REJECT_FUTILITY", t_stat, rw, n

        if n in look_set and n >= 2:
            if t_stat > 0.0 and p_val <= alpha_per_look:
                return "PROMOTE", t_stat, p_val, n
            if (
                midcheck_n is not None
                and n == int(midcheck_n)
                and t_stat < float(midcheck_min_t)
            ):
                return "REJECT_MAX_N", t_stat, p_val, n

    return "REJECT_MAX_N", t_stat, p_val, n_total


def bounded_branch_survival_score(run: RunRecord) -> float:
    """Bounded tiebreaker in [0.0, 0.45] rewarding branch exploration, XP, and score (ignoring raw turns)."""
    aux = run.aux_metrics or {}
    raw_dungeons = aux.get("dungeons_visited")
    dungeons = 1.0 if raw_dungeons is None else max(1.0, float(raw_dungeons))
    raw_xp = aux.get("xp_level")
    xp_lvl = 1.0 if raw_xp is None else max(1.0, float(raw_xp))
    raw_score = aux.get("score")
    score = 0.0 if raw_score is None else max(0.0, float(raw_score))

    branch_part = min(0.20, 0.10 * max(0.0, dungeons - 1.0))
    xp_part = min(0.15, 0.03 * max(0.0, xp_lvl - 1.0))
    score_part = min(0.10, 0.10 * (math.log1p(score) / math.log1p(100_000.0)))
    return min(0.45, round(branch_part + xp_part + score_part, 6))


def paired_progress_delta(
    cand: RunRecord,
    inc: RunRecord,
    *,
    use_tiebreaker: bool = True,
) -> tuple[float, float]:
    """Returns `(raw_primary_delta, effective_delta)` with optional bounded tiebreaking on exact primary ties."""
    raw_delta = float(cand.primary_metric) - float(inc.primary_metric)
    if not use_tiebreaker or abs(raw_delta) > 1e-9:
        return raw_delta, raw_delta
    eff_delta = bounded_branch_survival_score(cand) - bounded_branch_survival_score(inc)
    return raw_delta, eff_delta


def _slice_verdict_stats(
    cand_slice: Sequence[RunRecord],
    inc_slice: Sequence[RunRecord],
) -> tuple[int, int, int, float, float, float, int, int]:
    """Computes `(wins, losses, ties, mean_raw, cand_mean, inc_mean, cand_exc, inc_exc)` on matched slices."""
    n = len(cand_slice)
    if n == 0:
        return 0, 0, 0, 0.0, 0.0, 0.0, 0, 0
    s_wins = 0
    s_losses = 0
    s_ties = 0
    s_raw_sum = 0.0
    s_cand_sum = 0.0
    s_inc_sum = 0.0
    s_cand_exc = 0
    s_inc_exc = 0
    for c_r, i_r in zip(cand_slice, inc_slice):
        cp = float(c_r.primary_metric)
        ip = float(i_r.primary_metric)
        raw_d = cp - ip
        s_raw_sum += raw_d
        s_cand_sum += cp
        s_inc_sum += ip
        if raw_d > 1e-9:
            s_wins += 1
        elif raw_d < -1e-9:
            s_losses += 1
        else:
            s_ties += 1
        if _run_has_exception(c_r):
            s_cand_exc += 1
        if _run_has_exception(i_r):
            s_inc_exc += 1
    inv_n = 1.0 / float(n)
    return (
        s_wins,
        s_losses,
        s_ties,
        s_raw_sum * inv_n,
        s_cand_sum * inv_n,
        s_inc_sum * inv_n,
        s_cand_exc,
        s_inc_exc,
    )


def _run_has_exception(r: RunRecord) -> bool:
    if str(r.terminal_reason or "").lower() == "exception":
        return True
    exc_val = r.aux_metrics.get("policy_exceptions") if r.aux_metrics else None
    return exc_val is not None and float(exc_val) > 0.0


def _call_legacy_evaluate(
    pool: Any,
    snap: PolicySnapshot,
    seeds: list[int],
    *,
    max_steps: int,
    cohort_id: str,
    store_replay_bytes: bool,
    trace_calls: bool,
) -> list[RunRecord]:
    sig_params = inspect.signature(pool.evaluate).parameters
    kwargs: dict[str, Any] = {
        "policy_code": snap.policy_code,
        "seeds": seeds,
        "skills": dict(snap.skills),
        "max_steps": max_steps,
        "cohort_id": cohort_id,
        "store_replay_bytes": store_replay_bytes,
    }
    if "trace_calls" in sig_params:
        kwargs["trace_calls"] = trace_calls
    return list(pool.evaluate(**kwargs))


def evaluate_permissive_guard(
    cand_runs: Sequence[RunRecord],
    inc_runs: Sequence[RunRecord],
    *,
    excess_keep_ratio: float = 0.50,
    min_abs_drop: float = 0.15,
    max_drop_below_one: float = 0.25,
    max_stall_increase: float = 0.05,
    require_positive_delta: bool = False,
) -> tuple[bool, str]:
    """
    Fast non-catastrophic guard for `gate_method="permissive"`.
    Allows neutral or modest stepping-stone valleys while blocking:
    - Any candidate runtime exception
    - Catastrophic depth drop relative to progress above Dlvl 1 (`1.0`), with a
      minimum absolute noise margin (`min_abs_drop`) so small-sample 2-seed swings
      near 1.0 are not falsely rejected
    - Stall-rate increases above `max_stall_increase` (and any stall increase on
      exact 0W-0L ties)
    """
    n = len(cand_runs)
    if n == 0 or len(inc_runs) == 0:
        return False, "no paired runs"

    cand_exc = sum(1 for r in cand_runs if _run_has_exception(r))
    if cand_exc > 0:
        return False, f"candidate raised {cand_exc} exception(s)"

    cand_mean = sum(float(r.primary_metric) for r in cand_runs) / float(n)
    inc_mean = sum(float(r.primary_metric) for r in inc_runs) / float(len(inc_runs))
    ratio = max(0.0, min(1.0, float(excess_keep_ratio)))
    if inc_mean > 1.0:
        floor = min(
            inc_mean - max(0.0, float(min_abs_drop)),
            1.0 + ratio * (inc_mean - 1.0),
        )
    else:
        floor = inc_mean - max(0.0, float(max_drop_below_one))

    if require_positive_delta and cand_mean <= inc_mean + 1e-9:
        return (
            False,
            f"non-positive delta ({cand_mean:.3f} <= inc {inc_mean:.3f})",
        )

    if cand_mean < floor - 1e-9:
        return (
            False,
            f"catastrophic drop ({cand_mean:.3f} < floor {floor:.3f} vs inc {inc_mean:.3f})",
        )

    cand_stall = sum(
        1 for r in cand_runs if r.terminal_reason == "zero_turn_stall"
    ) / float(n)
    inc_stall = sum(
        1 for r in inc_runs if r.terminal_reason == "zero_turn_stall"
    ) / float(len(inc_runs))
    if cand_stall > inc_stall + float(max_stall_increase) + 1e-9:
        return (
            False,
            f"stall spike ({cand_stall:.1%} vs inc {inc_stall:.1%}, max +{max_stall_increase:.0%})",
        )

    if len(cand_runs) == len(inc_runs):
        raw_wins = sum(
            1
            for c, inc in zip(cand_runs, inc_runs)
            if float(c.primary_metric) > float(inc.primary_metric) + 1e-9
        )
        raw_losses = sum(
            1
            for c, inc in zip(cand_runs, inc_runs)
            if float(c.primary_metric) < float(inc.primary_metric) - 1e-9
        )
        if raw_wins == 0 and raw_losses == 0:
            if cand_stall > inc_stall + 1e-9:
                return (
                    False,
                    f"tie stall regression ({cand_stall:.1%} vs inc {inc_stall:.1%} on 0W-0L tie)",
                )
            tie_delta = sum(
                bounded_branch_survival_score(c) - bounded_branch_survival_score(inc)
                for c, inc in zip(cand_runs, inc_runs)
            )
            if tie_delta <= 1e-9:
                return (
                    False,
                    f"exact 0W-0L tie without secondary gain (stall={cand_stall:.1%}/{inc_stall:.1%})",
                )

    return (
        True,
        f"ok (cand={cand_mean:.3f}, inc={inc_mean:.3f}, floor={floor:.3f}, stall={cand_stall:.1%}/{inc_stall:.1%})",
    )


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
) -> EValueVerdict:
    """
    Runs the anytime-valid outer gate over strictly unseen paired seeds from `step = 0`.
    Supports single-barrier mixed-policy `evaluate_batch` and `incumbent_cache`.
    """
    cand_snap = _coerce_snapshot(candidate)
    inc_snap = _coerce_snapshot(incumbent)

    if mode == "PURIFY":
        inc_sloc = inc_snap.total_sloc
        cand_sloc = cand_snap.total_sloc
        if inc_sloc > 0:
            cut = (inc_sloc - cand_sloc) / float(inc_sloc)
        elif inc_snap.total_loc > 0:
            cut = (inc_snap.total_loc - cand_snap.total_loc) / float(inc_snap.total_loc)
        else:
            cut = 0.0
        if cut < float(min_purify_loc_reduction):
            return EValueVerdict(
                status="REJECT_PURIFY_LOC",
                wealth=1.0,
                reverse_wealth=1.0,
                n_pairs=0,
                wins=0,
                losses=0,
                ties=0,
                mean_delta=0.0,
                cand_mean_primary=0.0,
                inc_mean_primary=0.0,
                cand_exceptions=0,
                inc_exceptions=0,
                reason=(
                    f"PURIFY SLOC reduction {cut:.1%} < required {min_purify_loc_reduction:.1%} "
                    f"({cand_sloc} vs {inc_sloc} SLOC)."
                ),
            )

    eff_method: GateMethod = (
        gate_method
        if gate_method is not None
        else ("ons" if scale_r is not None else "gs_t")
    )
    eff_margin = float(non_inferiority_margin) if mode == "PURIFY" else 0.0
    cand_hash = compute_policy_hash(cand_snap.policy_code, cand_snap.skills)
    inc_hash = compute_policy_hash(inc_snap.policy_code, inc_snap.skills)
    eff_max_steps = int(max_steps)
    eff_batch = max(1, int(batch_size))
    eff_max_n = max(1, int(max_n))

    has_batch_eval = callable(getattr(harness_pool, "evaluate_batch", None))
    seed_iter = iter(unseen_seed_stream)

    cand_runs: list[RunRecord] = []
    inc_runs: list[RunRecord] = []
    raw_deltas: list[float] = []
    eff_deltas: list[float] = []
    wins = 0
    losses = 0
    ties = 0
    cand_exc_total = 0
    inc_exc_total = 0
    tiebreak_used = False

    scheduled_looks = _default_gs_looks(eff_max_n, midcheck_n)

    while len(cand_runs) < eff_max_n:
        take_n = min(eff_batch, eff_max_n - len(cand_runs))
        batch_seeds: list[int] = []
        for _ in range(take_n):
            try:
                batch_seeds.append(int(next(seed_iter)))
            except StopIteration:
                break
        if not batch_seeds:
            break

        if incumbent_cache is not None:
            inc_missing = [
                s
                for s in batch_seeds
                if (inc_hash, s, eff_max_steps) not in incumbent_cache
            ]
        else:
            inc_missing = list(batch_seeds)

        if has_batch_eval:
            tasks: list[dict[str, Any]] = []
            for s in inc_missing:
                tasks.append(
                    {
                        "run_id": f"gate_inc_{inc_hash[:6]}_{s}",
                        "seed": s,
                        "max_steps": eff_max_steps,
                        "policy_code": inc_snap.policy_code,
                        "skills": dict(inc_snap.skills),
                        "policy_hash": inc_hash,
                        "store_replay_bytes": store_replay_bytes,
                        "trace_calls": trace_calls,
                    }
                )
            for s in batch_seeds:
                tasks.append(
                    {
                        "run_id": f"gate_cand_{cand_hash[:6]}_{s}",
                        "seed": s,
                        "max_steps": eff_max_steps,
                        "policy_code": cand_snap.policy_code,
                        "skills": dict(cand_snap.skills),
                        "policy_hash": cand_hash,
                        "store_replay_bytes": store_replay_bytes,
                        "trace_calls": trace_calls,
                    }
                )
            batch_out = list(harness_pool.evaluate_batch(tasks))
            new_inc = batch_out[: len(inc_missing)]
            new_cand = batch_out[len(inc_missing) :]
        else:
            new_inc = (
                _call_legacy_evaluate(
                    harness_pool,
                    inc_snap,
                    inc_missing,
                    max_steps=eff_max_steps,
                    cohort_id="gate_inc",
                    store_replay_bytes=store_replay_bytes,
                    trace_calls=trace_calls,
                )
                if inc_missing
                else []
            )
            new_cand = _call_legacy_evaluate(
                harness_pool,
                cand_snap,
                batch_seeds,
                max_steps=eff_max_steps,
                cohort_id="gate_cand",
                store_replay_bytes=store_replay_bytes,
                trace_calls=trace_calls,
            )

        inc_by_seed: dict[int, RunRecord] = {int(r.seed): r for r in new_inc}
        if incumbent_cache is not None:
            for r in new_inc:
                incumbent_cache[(inc_hash, int(r.seed), eff_max_steps)] = r
            for s in batch_seeds:
                if s not in inc_by_seed:
                    inc_by_seed[s] = incumbent_cache[(inc_hash, s, eff_max_steps)]

        cand_by_seed: dict[int, RunRecord] = {int(r.seed): r for r in new_cand}

        for s in batch_seeds:
            c_r = cand_by_seed[s]
            i_r = inc_by_seed[s]
            cand_runs.append(c_r)
            inc_runs.append(i_r)
            if _run_has_exception(c_r):
                cand_exc_total += 1
            if _run_has_exception(i_r):
                inc_exc_total += 1

            raw_d, eff_d = paired_progress_delta(
                c_r, i_r, use_tiebreaker=use_tiebreaker
            )
            raw_deltas.append(raw_d)
            eff_deltas.append(eff_d)
            if raw_d > 1e-9:
                wins += 1
            elif raw_d < -1e-9:
                losses += 1
            else:
                ties += 1
                if abs(eff_d) > 1e-9:
                    tiebreak_used = True

        n_cur = len(cand_runs)
        mean_raw = sum(raw_deltas) / float(max(1, n_cur))
        cand_mean = sum(float(r.primary_metric) for r in cand_runs) / float(
            max(1, n_cur)
        )
        inc_mean = sum(float(r.primary_metric) for r in inc_runs) / float(max(1, n_cur))

        if cand_exc_total > 0:
            return EValueVerdict(
                status="REJECT_SAFETY",
                wealth=0.0,
                reverse_wealth=1.0,
                n_pairs=n_cur,
                wins=wins,
                losses=losses,
                ties=ties,
                mean_delta=mean_raw,
                cand_mean_primary=cand_mean,
                inc_mean_primary=inc_mean,
                cand_exceptions=cand_exc_total,
                inc_exceptions=inc_exc_total,
                reason=f"Candidate raised {cand_exc_total} exception(s) on unseen seeds.",
                cand_runs=cand_runs,
                inc_runs=inc_runs,
            )

        if eff_method == "permissive":
            pass
        elif eff_method == "ons":
            st, w, rw, n_used = evaluate_eprocess_deltas(
                eff_deltas,
                alpha=alpha,
                beta=beta,
                scale_r=scale_r,
                adaptive_scale_floor=adaptive_scale_floor,
                adaptive_warmup_pairs=adaptive_warmup_pairs,
                margin=eff_margin,
                max_bet=max_bet,
            )
            if st in ("PROMOTE", "REJECT_FUTILITY"):
                tb_tag = " [tiebreak]" if tiebreak_used else ""
                c_slice = cand_runs[:n_used]
                i_slice = inc_runs[:n_used]
                sw, sl, stie, smean, sc_mean, si_mean, sc_exc, si_exc = (
                    _slice_verdict_stats(c_slice, i_slice)
                )
                return EValueVerdict(
                    status=st,
                    wealth=w,
                    reverse_wealth=rw,
                    n_pairs=n_used,
                    wins=sw,
                    losses=sl,
                    ties=stie,
                    mean_delta=smean,
                    cand_mean_primary=sc_mean,
                    inc_mean_primary=si_mean,
                    cand_exceptions=sc_exc,
                    inc_exceptions=si_exc,
                    reason=f"ONS {st} at n={n_used} (W={w:.2f}, rW={rw:.2f}){tb_tag}",
                    cand_runs=c_slice,
                    inc_runs=i_slice,
                )
        else:
            # Check group-sequential t only when we hit a scheduled look or futility
            st, t_stat, p_or_rw, n_used = evaluate_group_sequential_t(
                eff_deltas,
                alpha=alpha,
                beta=beta,
                looks=scheduled_looks,
                max_n=eff_max_n,
                margin=eff_margin,
                midcheck_n=midcheck_n,
                midcheck_min_t=midcheck_min_t,
            )
            hit_midcheck = (
                midcheck_n is not None
                and n_cur >= int(midcheck_n)
                and n_used == int(midcheck_n)
                and st == "REJECT_MAX_N"
            )
            if st in ("PROMOTE", "REJECT_FUTILITY") or hit_midcheck:
                tb_tag = " [tiebreak]" if tiebreak_used else ""
                w_out = (1.0 / max(1e-9, p_or_rw)) if st == "PROMOTE" else 1.0
                rw_out = p_or_rw if st == "REJECT_FUTILITY" else 1.0
                c_slice = cand_runs[:n_used]
                i_slice = inc_runs[:n_used]
                sw, sl, stie, smean, sc_mean, si_mean, sc_exc, si_exc = (
                    _slice_verdict_stats(c_slice, i_slice)
                )
                return EValueVerdict(
                    status=st,
                    wealth=w_out,
                    reverse_wealth=rw_out,
                    n_pairs=n_used,
                    wins=sw,
                    losses=sl,
                    ties=stie,
                    mean_delta=smean,
                    cand_mean_primary=sc_mean,
                    inc_mean_primary=si_mean,
                    cand_exceptions=sc_exc,
                    inc_exceptions=si_exc,
                    reason=f"GS-t {st} at n={n_used} (t={t_stat:.2f}, p/rw={p_or_rw:.4f}){tb_tag}",
                    cand_runs=c_slice,
                    inc_runs=i_slice,
                )

    n_final = len(cand_runs)
    mean_raw = sum(raw_deltas) / float(max(1, n_final))
    cand_mean = sum(float(r.primary_metric) for r in cand_runs) / float(max(1, n_final))
    inc_mean = sum(float(r.primary_metric) for r in inc_runs) / float(max(1, n_final))
    if eff_method == "permissive":
        ok_perm, perm_msg = evaluate_permissive_guard(
            cand_runs,
            inc_runs,
            require_positive_delta=(mode != "PURIFY"),
        )
        st = "PROMOTE" if ok_perm else "REJECT_FUTILITY"
        w = 1.0 if ok_perm else 0.0
        rw = 1.0 if ok_perm else 1.0
        return EValueVerdict(
            status=st,
            wealth=w,
            reverse_wealth=rw,
            n_pairs=n_final,
            wins=wins,
            losses=losses,
            ties=ties,
            mean_delta=mean_raw,
            cand_mean_primary=cand_mean,
            inc_mean_primary=inc_mean,
            cand_exceptions=cand_exc_total,
            inc_exceptions=inc_exc_total,
            reason=f"PERMISSIVE {st} at n={n_final}: {perm_msg}",
            cand_runs=cand_runs,
            inc_runs=inc_runs,
        )
    if eff_method == "ons":
        st, w, rw, _ = evaluate_eprocess_deltas(
            eff_deltas,
            alpha=alpha,
            beta=beta,
            scale_r=scale_r,
            adaptive_scale_floor=adaptive_scale_floor,
            adaptive_warmup_pairs=adaptive_warmup_pairs,
            margin=eff_margin,
            max_bet=max_bet,
        )
    else:
        st, t_stat, p_or_rw, _ = evaluate_group_sequential_t(
            eff_deltas,
            alpha=alpha,
            beta=beta,
            looks=scheduled_looks,
            max_n=eff_max_n,
            margin=eff_margin,
            midcheck_n=midcheck_n,
            midcheck_min_t=midcheck_min_t,
        )
        w = (1.0 / max(1e-9, p_or_rw)) if st == "PROMOTE" else 1.0
        rw = p_or_rw if st == "REJECT_FUTILITY" else 1.0

    tb_tag = " [tiebreak]" if tiebreak_used else ""
    return EValueVerdict(
        status=st,
        wealth=w,
        reverse_wealth=rw,
        n_pairs=n_final,
        wins=wins,
        losses=losses,
        ties=ties,
        mean_delta=mean_raw,
        cand_mean_primary=cand_mean,
        inc_mean_primary=inc_mean,
        cand_exceptions=cand_exc_total,
        inc_exceptions=inc_exc_total,
        reason=f"{eff_method.upper()} {st} at n={n_final}{tb_tag}",
        cand_runs=cand_runs,
        inc_runs=inc_runs,
    )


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
    "evaluate_permissive_guard",
    "paired_progress_delta",
    "run_sequential_evalue_gate",
]
