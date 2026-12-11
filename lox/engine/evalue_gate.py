"""
Anytime-Valid Betting E-Process Gate for LOX ("Hard Code Nothing").

Implements an Online Newton Step (ONS) betting e-process (Waudby-Smith & Ramdas)
over bounded paired seed payoffs:

    g_i = clip((m_cand(s_i) - m_inc(s_i) + margin) / R, -1, 1)
    W_t = prod_{i=1..t} (1 + lambda_i * g_i)

Because lambda_i in [0, 0.5] is strictly F_{i-1}-predictable, W_t is a nonnegative
supermartingale under H_0: E[g_i] <= 0. By Ville's inequality:

    P_H0(exists t >= 1 : W_t >= 1 / alpha) <= alpha

for ANY stopping time (arbitrary sequential peeking across mini-batches).

STRICT OUTER-GATE BOUNDARY:
`run_sequential_evalue_gate` accepts NO checkpoints or reference bank inputs and
ALWAYS executes full single-pass, zero-rewind episodes on unseen seeds from step = 0.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass, field
from statistics import NormalDist
from typing import Any, Literal

from lox.core.records import RunRecord
from lox.runner.pool import PersistentEvalPool
from lox.ui.console import ui

GateMode = Literal["CAPABILITY", "PURIFY"]
GateMethod = Literal["gs_t", "ons"]
GateStatus = Literal[
    "PROMOTE",
    "REJECT_FUTILITY",
    "REJECT_MAX_N",
    "REJECT_SAFETY",
    "REJECT_PURIFY_LOC",
]

# ONS step size constant 2 / (2 - ln(3)) from Waudby-Smith & Ramdas (2024)
_ONS_ETA: float = 2.0 / (2.0 - math.log(3.0))
_STD_NORMAL = NormalDist(0.0, 1.0)


def _count_sloc(source: str) -> int:
    """Counts non-blank, non-comment source lines to guard PURIFY against comment-only edits."""
    cnt = 0
    for ln in (source or "").splitlines():
        s = ln.strip()
        if s and not s.startswith("#"):
            cnt += 1
    return cnt


@dataclass(frozen=True)
class PolicySnapshot:
    """Immutable `(policy_code, skills)` bundle evaluated by the outer E-value gate."""

    policy_code: str
    skills: dict[str, str] = field(default_factory=dict)

    @property
    def total_loc(self) -> int:
        total = len((self.policy_code or "").splitlines())
        for src in (self.skills or {}).values():
            total += len(str(src or "").splitlines())
        return total

    @property
    def total_sloc(self) -> int:
        total = _count_sloc(self.policy_code)
        for src in (self.skills or {}).values():
            total += _count_sloc(str(src or ""))
        return total


class BettingEProcess:
    """
    Single-sided ONS betting e-process testing H_0: E[g_i] <= 0 for g_i in [-1, 1].
    Maintains log-wealth for numerical stability and strictly predictable lambda_i in [0, max_bet].
    """

    def __init__(self, max_bet: float = 0.5) -> None:
        self.max_bet = max(0.05, min(0.75, float(max_bet)))
        self.lam: float = 0.0
        self.grad_sq_sum: float = 1.0
        self.log_wealth: float = 0.0
        self.steps: int = 0

    @property
    def wealth(self) -> float:
        return math.exp(min(self.log_wealth, 700.0))

    def update(self, g_i: float) -> float:
        """Updates wealth with payoff `g_i` in [-1, 1] using current predictable `self.lam`."""
        g = max(-1.0, min(1.0, float(g_i)))
        factor = 1.0 + self.lam * g
        if factor <= 1e-12:
            self.log_wealth = -700.0
            self.steps += 1
            return self.wealth

        self.log_wealth += math.log(factor)
        self.steps += 1

        # Strictly post-observation ONS update for NEXT step's predictable bet lambda_{i+1}
        z = g / factor
        self.grad_sq_sum += z * z
        next_lam = self.lam + _ONS_ETA * (z / self.grad_sq_sum)
        self.lam = max(0.0, min(self.max_bet, next_lam))
        return self.wealth


@dataclass(frozen=True)
class EValueVerdict:
    """Outcome of the sequential betting e-process outer gate."""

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
    """
    Pure statistical sequential e-process evaluator over paired deltas `d_i = m_cand - m_inc`.
    When `scale_r is None` (default), uses an F_{i-1}-predictable adaptive scale
    `R_i = max(adaptive_scale_floor, max_{j < i} |d_j + margin|)` calibrated over the
    first `adaptive_warmup_pairs` pairs (strictly preserving Ville's-inequality validity).
    Stops immediately on the first pair crossing `W_t >= 1/alpha` (`PROMOTE`) or
    `W_t^rev >= 1/beta` (`REJECT_FUTILITY`). Returns `(status, wealth, reverse_wealth, n_used)`.
    """
    promote_thresh = 1.0 / max(1e-9, float(alpha))
    futility_thresh = 1.0 / max(1e-9, float(beta))
    fixed_r = max(1e-6, float(scale_r)) if scale_r is not None else None
    running_r = max(1e-6, float(adaptive_scale_floor))
    warmup_n = max(0, int(adaptive_warmup_pairs)) if fixed_r is None else 0

    fwd = BettingEProcess(max_bet=max_bet)
    rev = BettingEProcess(max_bet=max_bet)
    n_used = 0

    for d_raw in deltas:
        shifted = float(d_raw) + float(margin)
        n_used += 1
        if n_used <= warmup_n:
            running_r = max(running_r, abs(shifted))
            continue
        eff_r = fixed_r if fixed_r is not None else running_r
        g_i = max(-1.0, min(1.0, shifted / eff_r))
        w_fwd = fwd.update(g_i)
        w_rev = rev.update(-g_i)
        if fixed_r is None:
            running_r = max(running_r, abs(shifted))
        if w_fwd >= promote_thresh:
            return ("PROMOTE", w_fwd, w_rev, n_used)
        if w_rev >= futility_thresh:
            return ("REJECT_FUTILITY", w_fwd, w_rev, n_used)

    return ("REJECT_MAX_N", fwd.wealth, rev.wealth, n_used)


def _resolve_gs_looks(
    max_n: int, looks: Sequence[int] | None = None
) -> tuple[int, ...]:
    cap = max(1, int(max_n))
    raw = (
        [int(x) for x in looks if int(x) > 0]
        if looks is not None
        else [64, 128, 256, 512, 1024]
    )
    sched = sorted({x for x in raw if x < cap})
    sched.append(cap)
    return tuple(sched)


def _t_to_normal_z(t_stat: float, df: int) -> float:
    """Wallace approximation mapping Student's t(df) tail closely to N(0, 1) z-score."""
    if df <= 0:
        return t_stat
    if df >= 60:
        return t_stat
    # Conservative Student-t -> Normal equivalence prevents anti-conservative small-df tail error
    val = (df - 0.5) * math.log1p((t_stat * t_stat) / max(1.0, float(df)))
    return math.copysign(math.sqrt(max(0.0, val)), t_stat)


def _evaluate_gs_t_checkpoint(
    shifted_vals: Sequence[float],
    *,
    k_looks: int,
    final_n: int,
    alpha: float,
    beta: float,
    midcheck_n: int | None,
    midcheck_min_t: float,
) -> tuple[GateStatus | None, float, float, float, str]:
    """
    Evaluates one scheduled look of the scale-invariant Group-Sequential Paired t-Test.
    Returns `(verdict_or_none, wealth_equiv, reverse_wealth_equiv, t_stat, note)`.
    """
    n = len(shifted_vals)
    is_final = n >= final_n
    a_clamped = max(1e-9, min(0.49, float(alpha)))
    b_clamped = max(1e-9, min(0.49, float(beta)))
    k_safe = max(1, int(k_looks))
    z_crit = _STD_NORMAL.inv_cdf(1.0 - a_clamped / k_safe)
    z_fut = _STD_NORMAL.inv_cdf(1.0 - b_clamped / k_safe)

    m = sum(shifted_vals) / max(1, n)
    var = (sum((x - m) ** 2 for x in shifted_vals) / (n - 1)) if n > 1 else 0.0
    sd = math.sqrt(max(0.0, var))

    if sd <= 1e-12:
        if m > 1e-12:
            if n >= min(16, final_n) or is_final:
                return (
                    "PROMOTE",
                    1_000_000.0,
                    0.0,
                    999.0,
                    f"Consistent positive gain mean={m:+.4f} (zero variance) at N={n}.",
                )
            return None, 1.0, 1.0, 999.0, ""
        if m < -1e-12:
            if n >= min(16, final_n) or is_final:
                return (
                    "REJECT_FUTILITY",
                    0.0,
                    1_000_000.0,
                    -999.0,
                    f"Consistent regression mean={m:+.4f} (zero variance) at N={n}.",
                )
            return None, 1.0, 1.0, -999.0, ""
        if is_final:
            return (
                "REJECT_MAX_N",
                1.0,
                1.0,
                0.0,
                f"All {n} pairs tied at 0.0000.",
            )
        if (
            midcheck_n is not None
            and n >= int(midcheck_n)
            and 0.0 < float(midcheck_min_t)
        ):
            return (
                "REJECT_MAX_N",
                1.0,
                1.0,
                0.0,
                f"Stopped at midcheck N={n}/{final_n} (all pairs tied at 0.0000).",
            )
        return None, 1.0, 1.0, 0.0, ""

    se = sd / math.sqrt(n)
    t_stat = m / se
    z_eq = _t_to_normal_z(t_stat, n - 1)
    p_fwd = max(1e-12, 1.0 - _STD_NORMAL.cdf(z_eq))
    p_rev = max(1e-12, _STD_NORMAL.cdf(z_eq))
    w_fwd = min(1_000_000.0, 1.0 / (k_safe * p_fwd))
    w_rev = min(1_000_000.0, 1.0 / (k_safe * p_rev))

    if z_eq >= z_crit:
        return (
            "PROMOTE",
            w_fwd,
            w_rev,
            t_stat,
            f"GS-t crossed alpha={a_clamped:.3f} (t={t_stat:+.2f}, z_eq={z_eq:+.2f} >= {z_crit:.2f}, "
            f"W_eq={w_fwd:.2f}, N={n}/{final_n}).",
        )

    fut_floor = min(final_n, max(32, min(96, final_n // 2)))
    if n >= fut_floor and z_eq <= -z_fut:
        return (
            "REJECT_FUTILITY",
            w_fwd,
            w_rev,
            t_stat,
            f"GS-t futility bound crossed (t={t_stat:+.2f}, z_eq={z_eq:+.2f} <= -{z_fut:.2f}, "
            f"W_rev={w_rev:.2f}, N={n}/{final_n}).",
        )

    if (
        midcheck_n is not None
        and not is_final
        and n >= int(midcheck_n)
        and t_stat < float(midcheck_min_t)
    ):
        return (
            "REJECT_MAX_N",
            w_fwd,
            w_rev,
            t_stat,
            f"Stopped at midcheck N={n}/{final_n} (t={t_stat:+.2f} < {midcheck_min_t:.2f}, W_eq={w_fwd:.2f}).",
        )

    if is_final:
        return (
            "REJECT_MAX_N",
            w_fwd,
            w_rev,
            t_stat,
            f"Reached N={n}/{final_n} (t={t_stat:+.2f}, z_eq={z_eq:+.2f} < {z_crit:.2f}, "
            f"W_eq={w_fwd:.2f}, mean={m:+.4f}).",
        )

    return None, w_fwd, w_rev, t_stat, ""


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
    Pure scale-invariant Group-Sequential Paired t-Test across scheduled look horizons.
    Normalizes by empirical paired standard deviation rather than worst-case max |d|,
    preserving statistical power as outcome scales grow (e.g., deeper NetHack levels)
    while bounding Type-I error <= `alpha` across all scheduled looks.
    """
    delta_list = [float(x) + float(margin) for x in deltas]
    if not delta_list:
        return ("REJECT_MAX_N", 1.0, 1.0, 0)
    cap = int(max_n) if max_n is not None else len(delta_list)
    cap = min(cap, len(delta_list))
    sched = _resolve_gs_looks(cap, looks)
    k_looks = len(sched)

    last_w = 1.0
    last_w_rev = 1.0
    for look_n in sched:
        verdict, w_fwd, w_rev, _t, _note = _evaluate_gs_t_checkpoint(
            delta_list[:look_n],
            k_looks=k_looks,
            final_n=cap,
            alpha=alpha,
            beta=beta,
            midcheck_n=midcheck_n,
            midcheck_min_t=midcheck_min_t,
        )
        last_w, last_w_rev = w_fwd, w_rev
        if verdict is not None:
            return (verdict, w_fwd, w_rev, look_n)
    return ("REJECT_MAX_N", last_w, last_w_rev, cap)


def _coerce_policy(obj: Any) -> PolicySnapshot:
    if isinstance(obj, PolicySnapshot):
        return obj
    if isinstance(obj, tuple) and len(obj) == 2:
        return PolicySnapshot(policy_code=str(obj[0] or ""), skills=dict(obj[1] or {}))
    if isinstance(obj, dict):
        return PolicySnapshot(
            policy_code=str(obj.get("policy_code") or ""),
            skills=dict(obj.get("skills") or {}),
        )
    if hasattr(obj, "policy_code"):
        return PolicySnapshot(
            policy_code=str(getattr(obj, "policy_code") or ""),
            skills=dict(getattr(obj, "skills", None) or {}),
        )
    raise TypeError(f"Unsupported policy representation: {type(obj).__name__}")


def _aux_float(aux: Any, key: str, default: float) -> float:
    if not isinstance(aux, dict):
        return default
    val = aux.get(key)
    if val is None or isinstance(val, bool):
        return default
    try:
        f = float(val)
        return f if math.isfinite(f) else default
    except (TypeError, ValueError):
        return default


def bounded_branch_survival_score(run: RunRecord) -> float:
    """
    Bounded sub-integer progression signal in `[0.0, 0.45]` used ONLY to break
    exact `primary_metric` ties on paired seeds (`< 0.50` so it never overrides a
    1-floor depth difference, and ignores raw `turns`/`steps` to prevent idling).
    """
    aux = run.aux_metrics
    branches = max(0.0, _aux_float(aux, "dungeons_visited", 1.0) - 1.0)
    xp_lvl = max(0.0, _aux_float(aux, "xp_level", 1.0) - 1.0)
    score = max(0.0, _aux_float(aux, "score", 0.0))
    b_branch = 0.06 * min(4.0, branches)
    b_xp = 0.015 * min(10.0, xp_lvl)
    b_score = 0.06 * min(1.0, math.log1p(score) / math.log1p(2500.0))
    return min(0.45, b_branch + b_xp + b_score)


def paired_progress_delta(
    cand: RunRecord,
    inc: RunRecord,
    *,
    use_tiebreaker: bool = True,
) -> tuple[float, float]:
    """
    Returns `(raw_depth_delta, effective_delta)`. When `use_tiebreaker=True` and paired
    runs tie on `primary_metric`, breaks ties cleanly via `bounded_branch_survival_score`.
    """
    raw_d = float(cand.primary_metric) - float(inc.primary_metric)
    if (not use_tiebreaker) or abs(raw_d) > 1e-9:
        return raw_d, raw_d
    return raw_d, bounded_branch_survival_score(cand) - bounded_branch_survival_score(
        inc
    )


def _take_seeds(seed_iter: Iterator[int], count: int) -> list[int]:
    out: list[int] = []
    for _ in range(count):
        try:
            out.append(int(next(seed_iter)))
        except StopIteration:
            break
    return out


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
) -> EValueVerdict:
    """
    Anytime/Group-Sequential outer promotion gate on strictly unseen paired seeds.
    Defaults to scale-invariant Group-Sequential Paired t-Test (`gs_t`), or runs
    the bounded ONS betting e-process (`ons`) when selected or when `scale_r` is passed.
    Always evaluates full single-pass, zero-rewind episodes from `step = 0`.
    """
    eff_method: GateMethod = (
        gate_method
        if gate_method is not None
        else ("ons" if scale_r is not None else "gs_t")
    )
    cand_pkg = _coerce_policy(candidate)
    inc_pkg = _coerce_policy(incumbent)

    # In PURIFY mode, verify >= 20% LOC & SLOC compression BEFORE spending any outer rollouts
    margin = 0.0
    if mode == "PURIFY":
        inc_loc = max(1, inc_pkg.total_loc)
        cand_loc = cand_pkg.total_loc
        loc_reduction = 1.0 - (float(cand_loc) / float(inc_loc))
        inc_sloc = max(1, inc_pkg.total_sloc)
        cand_sloc = cand_pkg.total_sloc
        sloc_reduction = 1.0 - (float(cand_sloc) / float(inc_sloc))
        reduction = min(loc_reduction, sloc_reduction)
        if reduction < float(min_purify_loc_reduction):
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
                    f"PURIFY LOC/SLOC reduction {reduction:.1%} < required "
                    f"{min_purify_loc_reduction:.0%} (LOC {inc_loc}->{cand_loc}, SLOC {inc_sloc}->{cand_sloc})."
                ),
            )
        margin = max(0.0, float(non_inferiority_margin))

    fixed_r = max(1e-6, float(scale_r)) if scale_r is not None else None
    running_r = max(1e-6, float(adaptive_scale_floor))
    warmup_n = max(0, int(adaptive_warmup_pairs)) if fixed_r is None else 0
    promote_thresh = 1.0 / max(1e-9, float(alpha))
    futility_thresh = 1.0 / max(1e-9, float(beta))
    step_bs = max(1, int(batch_size))
    cap_n = max(1, int(max_n))

    fwd = BettingEProcess(max_bet=max_bet)
    rev = BettingEProcess(max_bet=max_bet)
    seed_iter = iter(unseen_seed_stream)

    all_cand: list[RunRecord] = []
    all_inc: list[RunRecord] = []
    deltas: list[float] = []
    shifted_deltas: list[float] = []
    wins = 0
    losses = 0
    ties = 0
    tiebreak_wins = 0
    tiebreak_losses = 0
    cand_exc = 0
    inc_exc = 0

    gs_looks = _resolve_gs_looks(cap_n)
    gs_k_looks = len(gs_looks)
    gs_look_set = set(gs_looks)
    final_wealth = 1.0
    final_rev_wealth = 1.0

    status: GateStatus = "REJECT_MAX_N"
    reason = ""
    stopped = False

    batch_idx = 0
    while len(deltas) < cap_n:
        want = min(step_bs, cap_n - len(deltas))
        batch_seeds = _take_seeds(seed_iter, want)
        if not batch_seeds:
            break
        batch_idx += 1

        inc_batch = harness_pool.evaluate(
            policy_code=inc_pkg.policy_code,
            seeds=batch_seeds,
            skills=inc_pkg.skills,
            max_steps=int(max_steps),
            cohort_id=f"egate_inc_b{batch_idx}",
            store_replay_bytes=store_replay_bytes,
        )
        cand_batch = harness_pool.evaluate(
            policy_code=cand_pkg.policy_code,
            seeds=batch_seeds,
            skills=cand_pkg.skills,
            max_steps=int(max_steps),
            cohort_id=f"egate_cand_b{batch_idx}",
            store_replay_bytes=store_replay_bytes,
        )

        inc_by_seed = {int(r.seed): r for r in inc_batch}
        cand_by_seed = {int(r.seed): r for r in cand_batch}

        stopped = False
        for s in batch_seeds:
            r_inc = inc_by_seed.get(s)
            r_cand = cand_by_seed.get(s)
            if r_inc is None or r_cand is None:
                continue
            all_inc.append(r_inc)
            all_cand.append(r_cand)

            c_e = int(r_cand.aux_metrics.get("policy_exceptions", 0.0))
            if r_cand.terminal_reason == "exception" and c_e == 0:
                c_e = 1
            i_e = int(r_inc.aux_metrics.get("policy_exceptions", 0.0))
            if r_inc.terminal_reason == "exception" and i_e == 0:
                i_e = 1
            cand_exc += c_e
            inc_exc += i_e

            d_i, eff_d_i = paired_progress_delta(
                r_cand, r_inc, use_tiebreaker=bool(use_tiebreaker)
            )
            deltas.append(d_i)
            shifted = eff_d_i + margin
            shifted_deltas.append(shifted)
            if d_i > 1e-9:
                wins += 1
            elif d_i < -1e-9:
                losses += 1
            else:
                ties += 1
                if eff_d_i > 1e-9:
                    tiebreak_wins += 1
                elif eff_d_i < -1e-9:
                    tiebreak_losses += 1

            if cand_exc > 0:
                status = "REJECT_SAFETY"
                reason = f"Candidate raised {cand_exc} policy exception(s) on outer unseen seeds."
                stopped = True
                break

            if eff_method == "gs_t":
                if len(deltas) in gs_look_set:
                    gs_verdict, w_f, w_r, _t_s, gs_note = _evaluate_gs_t_checkpoint(
                        shifted_deltas,
                        k_looks=gs_k_looks,
                        final_n=cap_n,
                        alpha=alpha,
                        beta=beta,
                        midcheck_n=midcheck_n,
                        midcheck_min_t=midcheck_min_t,
                    )
                    final_wealth, final_rev_wealth = w_f, w_r
                    if gs_verdict is not None:
                        status = gs_verdict
                        reason = gs_note
                        stopped = True
                        break
                    look_mean_d = sum(deltas) / len(deltas)
                    look_idx = sorted(gs_look_set).index(len(deltas)) + 1
                    ui.detail(
                        f"look {look_idx}/{gs_k_looks} n={len(deltas)}/{cap_n} │ "
                        f"d={ui.delta_str(look_mean_d)} │ {wins}W/{losses}L/{ties}T │ "
                        f"W={w_f:.2f} (pending)"
                    )
                continue

            if len(deltas) <= warmup_n:
                running_r = max(running_r, abs(shifted))
                continue

            eff_r = fixed_r if fixed_r is not None else running_r
            g_i = max(-1.0, min(1.0, shifted / eff_r))
            w_fwd = fwd.update(g_i)
            w_rev = rev.update(-g_i)
            final_wealth, final_rev_wealth = w_fwd, w_rev
            if fixed_r is None:
                running_r = max(running_r, abs(shifted))

            if w_fwd >= promote_thresh:
                status = "PROMOTE"
                reason = (
                    f"E-process crossed promotion threshold W={w_fwd:.2f} >= {promote_thresh:.1f} "
                    f"at N={len(deltas)} ({wins}W/{losses}L/{ties}T)."
                )
                stopped = True
                break
            if w_rev >= futility_thresh:
                status = "REJECT_FUTILITY"
                reason = (
                    f"Reverse E-process crossed futility threshold W_rev={w_rev:.2f} >= {futility_thresh:.1f} "
                    f"at N={len(deltas)} ({wins}W/{losses}L/{ties}T)."
                )
                stopped = True
                break

        if stopped:
            break

    n_pairs = len(deltas)
    if eff_method == "gs_t" and not stopped and n_pairs > 0:
        gs_verdict, w_f, w_r, _t_s, gs_note = _evaluate_gs_t_checkpoint(
            shifted_deltas,
            k_looks=gs_k_looks,
            final_n=n_pairs,
            alpha=alpha,
            beta=beta,
            midcheck_n=None,
            midcheck_min_t=midcheck_min_t,
        )
        final_wealth, final_rev_wealth = w_f, w_r
        if gs_verdict is not None:
            status = gs_verdict
            reason = gs_note

    mean_d = (sum(deltas) / n_pairs) if n_pairs > 0 else 0.0
    cand_mean = (
        sum(r.primary_metric for r in all_cand) / len(all_cand) if all_cand else 0.0
    )
    inc_mean = sum(r.primary_metric for r in all_inc) / len(all_inc) if all_inc else 0.0
    if not reason:
        tb_note = (
            f" (tiebreak {tiebreak_wins}W/{tiebreak_losses}L)"
            if (tiebreak_wins or tiebreak_losses)
            else ""
        )
        reason = (
            f"Reached N={n_pairs}/{cap_n} without crossing promotion threshold "
            f"(W={final_wealth:.2f} < {promote_thresh:.1f}, W_rev={final_rev_wealth:.2f}, "
            f"{wins}W/{losses}L/{ties}T{tb_note}, mean_delta={mean_d:+.4f})."
        )
    elif tiebreak_wins or tiebreak_losses:
        reason = (
            f"{reason} [tiebreak {tiebreak_wins}W/{tiebreak_losses}L on depth ties]"
        )

    return EValueVerdict(
        status=status,
        wealth=round(final_wealth, 6),
        reverse_wealth=round(final_rev_wealth, 6),
        n_pairs=n_pairs,
        wins=wins,
        losses=losses,
        ties=ties,
        mean_delta=round(mean_d, 6),
        cand_mean_primary=round(cand_mean, 6),
        inc_mean_primary=round(inc_mean, 6),
        cand_exceptions=cand_exc,
        inc_exceptions=inc_exc,
        reason=reason,
        cand_runs=all_cand,
        inc_runs=all_inc,
    )


__all__ = [
    "BettingEProcess",
    "EValueVerdict",
    "GateMethod",
    "GateMode",
    "GateStatus",
    "PolicySnapshot",
    "bounded_branch_survival_score",
    "evaluate_eprocess_deltas",
    "evaluate_group_sequential_t",
    "paired_progress_delta",
    "run_sequential_evalue_gate",
]
