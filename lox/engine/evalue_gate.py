"""
Anytime-Valid Betting E-Process Gate for LOX v2 ("Hard Code Nothing").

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
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from typing import Any, Literal

from lox.core.records import RunRecord
from lox.runner.pool import PersistentEvalPool

GateMode = Literal["CAPABILITY", "PURIFY"]
GateStatus = Literal[
    "PROMOTE",
    "REJECT_FUTILITY",
    "REJECT_MAX_N",
    "REJECT_SAFETY",
    "REJECT_PURIFY_LOC",
]

# ONS step size constant 2 / (2 - ln(3)) from Waudby-Smith & Ramdas (2024)
_ONS_ETA: float = 2.0 / (2.0 - math.log(3.0))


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
    alpha: float = 0.05,
    beta: float = 0.05,
    batch_size: int = 16,
    max_n: int = 256,
    max_steps: int = 10_000,
    scale_r: float | None = None,
    adaptive_scale_floor: float = 1.5,
    adaptive_warmup_pairs: int = 16,
    max_bet: float = 0.75,
    non_inferiority_margin: float = 0.15,
    min_purify_loc_reduction: float = 0.20,
    store_replay_bytes: bool = False,
) -> EValueVerdict:
    """
    Anytime-valid sequential betting E-value promotion gate on strictly unseen seeds.
    Always evaluates full single-pass, zero-rewind episodes from `step = 0`.
    """
    cand_pkg = _coerce_policy(candidate)
    inc_pkg = _coerce_policy(incumbent)

    # In PURIFY mode, verify >= 20% LOC compression BEFORE spending any outer rollouts
    margin = 0.0
    if mode == "PURIFY":
        inc_loc = max(1, inc_pkg.total_loc)
        cand_loc = cand_pkg.total_loc
        reduction = 1.0 - (float(cand_loc) / float(inc_loc))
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
                    f"PURIFY LOC reduction {reduction:.1%} < required "
                    f"{min_purify_loc_reduction:.0%} ({inc_loc} -> {cand_loc} LOC)."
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
    wins = 0
    losses = 0
    ties = 0
    cand_exc = 0
    inc_exc = 0

    status: GateStatus = "REJECT_MAX_N"
    reason = ""

    batch_idx = 0
    while len(deltas) < cap_n:
        want = min(step_bs, cap_n - len(deltas))
        batch_seeds = _take_seeds(seed_iter, want)
        if not batch_seeds:
            break
        batch_idx += 1

        inc_batch = harness_pool.evaluate_v2(
            policy_code=inc_pkg.policy_code,
            seeds=batch_seeds,
            skills=inc_pkg.skills,
            max_steps=int(max_steps),
            cohort_id=f"egate_inc_b{batch_idx}",
            store_replay_bytes=store_replay_bytes,
        )
        cand_batch = harness_pool.evaluate_v2(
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

            d_i = float(r_cand.primary_metric) - float(r_inc.primary_metric)
            deltas.append(d_i)
            if d_i > 1e-9:
                wins += 1
            elif d_i < -1e-9:
                losses += 1
            else:
                ties += 1

            if cand_exc > 0:
                status = "REJECT_SAFETY"
                reason = f"Candidate raised {cand_exc} policy exception(s) on outer unseen seeds."
                stopped = True
                break

            shifted = d_i + margin
            if len(deltas) <= warmup_n:
                running_r = max(running_r, abs(shifted))
                continue

            eff_r = fixed_r if fixed_r is not None else running_r
            g_i = max(-1.0, min(1.0, shifted / eff_r))
            w_fwd = fwd.update(g_i)
            w_rev = rev.update(-g_i)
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
    mean_d = (sum(deltas) / n_pairs) if n_pairs > 0 else 0.0
    cand_mean = (
        sum(r.primary_metric for r in all_cand) / len(all_cand) if all_cand else 0.0
    )
    inc_mean = sum(r.primary_metric for r in all_inc) / len(all_inc) if all_inc else 0.0
    if not reason:
        reason = (
            f"Reached N={n_pairs}/{cap_n} without crossing promotion threshold "
            f"(W={fwd.wealth:.2f} < {promote_thresh:.1f}, W_rev={rev.wealth:.2f}, "
            f"{wins}W/{losses}L/{ties}T, mean_delta={mean_d:+.4f})."
        )

    return EValueVerdict(
        status=status,
        wealth=round(fwd.wealth, 6),
        reverse_wealth=round(rev.wealth, 6),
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
    "GateMode",
    "GateStatus",
    "PolicySnapshot",
    "evaluate_eprocess_deltas",
    "run_sequential_evalue_gate",
]
