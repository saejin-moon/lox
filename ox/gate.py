"""Adaptive 2-stage paired unseen-seed outer gate for OX.

Stage 1 (`screen_n`, default 48): fast screen on strictly unseen paired seeds.
  - Reject immediately on ANY candidate exception, stall spike (> +5%), or clear drop (< -0.15).
Stage 2 (`confirm_n`, default 192): auto-expands promising candidates to kill small-sample noise.
  - `PATCH`/`FEATURE`: requires strictly positive mean_delta AND one-sided paired t p <= alpha.
  - `DISTILL`: requires SLOC cut >= distill_min_cut, zero exceptions, and non-inferiority.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

from ox.pool import EvalPool
from ox.types import EpisodeRecord, PolicyBundle, VectorScore


@dataclass(frozen=True)
class GateVerdict:
    promoted: bool
    status: str
    n_pairs: int
    wins: int
    losses: int
    ties: int
    mean_delta: float
    t_stat: float
    p_value: float
    cand_vec: VectorScore
    inc_vec: VectorScore
    reason: str
    cand_episodes: list[EpisodeRecord] = field(default_factory=list)
    inc_episodes: list[EpisodeRecord] = field(default_factory=list)
    metric: str = "depth"

    def to_dict(self) -> dict[str, Any]:
        return {
            "promoted": self.promoted,
            "status": self.status,
            "metric": self.metric,
            "n_pairs": self.n_pairs,
            "wins": self.wins,
            "losses": self.losses,
            "ties": self.ties,
            "mean_delta": round(self.mean_delta, 4),
            "t_stat": round(self.t_stat, 3),
            "p_value": round(self.p_value, 5),
            "reason": self.reason,
        }


def _one_sided_t_p(deltas: list[float]) -> tuple[float, float, float]:
    n = len(deltas)
    if n < 2:
        return (deltas[0] if n == 1 else 0.0), 0.0, 1.0
    mean_d = sum(deltas) / n
    var = sum((x - mean_d) ** 2 for x in deltas) / (n - 1)
    if var <= 1e-12:
        if mean_d > 0.0:
            return mean_d, 1e6, 0.0
        return mean_d, 0.0, 0.5
    se = math.sqrt(var / n)
    t = mean_d / se
    if t <= 0.0:
        return mean_d, t, 0.5
    # Conservative Wallace Student-t upper-tail bound
    nu = float(n - 1)
    z = ((8.0 * nu + 1.0) / (8.0 * nu + 3.0)) * math.sqrt(
        nu * math.log1p((t * t) / nu)
    )
    p = 0.5 * math.erfc(z / math.sqrt(2.0))
    return mean_d, t, p


def _stats_for_pairs(
    cand: list[EpisodeRecord],
    inc: list[EpisodeRecord],
    *,
    metric: str = "depth",
) -> tuple[int, int, int, list[float]]:
    wins = losses = ties = 0
    deltas: list[float] = []
    for c, i in zip(cand, inc):
        if metric == "score":
            d = float(c.score) - float(i.score)
        elif metric == "xp_level":
            d = float(c.xp_level) - float(i.xp_level)
        else:
            d = float(c.depth) - float(i.depth)
        deltas.append(d)
        if d > 1e-9:
            wins += 1
        elif d < -1e-9:
            losses += 1
        else:
            ties += 1
    return wins, losses, ties, deltas


def run_adaptive_gate(
    candidate: PolicyBundle,
    incumbent: PolicyBundle,
    pool: EvalPool,
    *,
    seed_start: int,
    mode: str = "PATCH",
    screen_n: int = 48,
    confirm_n: int = 192,
    alpha: float = 0.10,
    max_stall_increase: float = 0.05,
    distill_min_cut: float = 0.15,
    distill_margin: float = 0.20,
    inc_cache: dict[tuple[str, int], EpisodeRecord] | None = None,
) -> GateVerdict:
    """Runs the 2-stage paired unseen-seed outer gate from `step=0`."""
    if mode == "DISTILL":
        inc_sloc = incumbent.total_sloc
        cand_sloc = candidate.total_sloc
        cut = (inc_sloc - cand_sloc) / float(max(1, inc_sloc))
        if cut < float(distill_min_cut):
            empty_v = VectorScore(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, cand_sloc, 0)
            return GateVerdict(
                promoted=False,
                status="REJECT_DISTILL_SLOC",
                n_pairs=0,
                wins=0,
                losses=0,
                ties=0,
                mean_delta=0.0,
                t_stat=0.0,
                p_value=1.0,
                cand_vec=empty_v,
                inc_vec=empty_v,
                reason=f"DISTILL SLOC cut {cut:.1%} < required {distill_min_cut:.1%} ({cand_sloc} vs {inc_sloc})",
            )

    def _eval_paired(seeds: list[int]) -> tuple[list[EpisodeRecord], list[EpisodeRecord]]:
        if inc_cache is not None:
            inc_hash = incumbent.policy_hash
            missing = [s for s in seeds if (inc_hash, s) not in inc_cache]
            if missing:
                new_inc = pool.evaluate(incumbent, missing, cohort_id="gate_inc")
                for r in new_inc:
                    inc_cache[(inc_hash, int(r.seed))] = r
            inc_out = [inc_cache[(inc_hash, s)] for s in seeds]
        else:
            inc_out = pool.evaluate(incumbent, seeds, cohort_id="gate_inc")
        cand_out = pool.evaluate(candidate, seeds, cohort_id="gate_cand")
        return cand_out, inc_out

    s1_n = max(4, int(screen_n))
    s2_n = max(s1_n, int(confirm_n))
    s1_seeds = [int(seed_start) + i for i in range(s1_n)]
    cand_eps, inc_eps = _eval_paired(s1_seeds)

    cand_vec = VectorScore.from_episodes(cand_eps, total_sloc=candidate.total_sloc)
    inc_vec = VectorScore.from_episodes(inc_eps, total_sloc=incumbent.total_sloc)
    wins, losses, ties, deltas = _stats_for_pairs(cand_eps, inc_eps)
    mean_d, t_stat, p_val = _one_sided_t_p(deltas)

    if cand_vec.exception_rate > 0.0:
        return GateVerdict(
            False,
            "REJECT_EXCEPTION",
            len(cand_eps),
            wins,
            losses,
            ties,
            mean_d,
            t_stat,
            p_val,
            cand_vec,
            inc_vec,
            f"candidate raised exceptions ({cand_vec.exception_rate:.1%})",
            cand_eps,
            inc_eps,
        )

    if cand_vec.stall_rate > inc_vec.stall_rate + float(max_stall_increase) + 1e-9:
        return GateVerdict(
            False,
            "REJECT_STALL",
            len(cand_eps),
            wins,
            losses,
            ties,
            mean_d,
            t_stat,
            p_val,
            cand_vec,
            inc_vec,
            f"stall spike ({cand_vec.stall_rate:.1%} vs {inc_vec.stall_rate:.1%})",
            cand_eps,
            inc_eps,
        )

    # Fast screen reject on clearly losing candidates (save Stage 2 compute)
    screen_floor = -float(distill_margin) - 0.10 if mode == "DISTILL" else -0.15
    if mean_d < screen_floor:
        return GateVerdict(
            False,
            "REJECT_SCREEN",
            len(cand_eps),
            wins,
            losses,
            ties,
            mean_d,
            t_stat,
            p_val,
            cand_vec,
            inc_vec,
            f"screen reject at n={len(cand_eps)} (d={mean_d:+.3f})",
            cand_eps,
            inc_eps,
        )

    # Expand to Stage 2 confirmation for close or winning candidates
    if s2_n > s1_n:
        s2_seeds = [int(seed_start) + i for i in range(s1_n, s2_n)]
        c2, i2 = _eval_paired(s2_seeds)
        cand_eps.extend(c2)
        inc_eps.extend(i2)
        cand_vec = VectorScore.from_episodes(cand_eps, total_sloc=candidate.total_sloc)
        inc_vec = VectorScore.from_episodes(inc_eps, total_sloc=incumbent.total_sloc)
        wins, losses, ties, deltas = _stats_for_pairs(cand_eps, inc_eps)
        mean_d, t_stat, p_val = _one_sided_t_p(deltas)

        if cand_vec.exception_rate > 0.0:
            return GateVerdict(
                False,
                "REJECT_EXCEPTION",
                len(cand_eps),
                wins,
                losses,
                ties,
                mean_d,
                t_stat,
                p_val,
                cand_vec,
                inc_vec,
                f"candidate raised exceptions in stage-2 ({cand_vec.exception_rate:.1%})",
                cand_eps,
                inc_eps,
            )
        if cand_vec.stall_rate > inc_vec.stall_rate + float(max_stall_increase) + 1e-9:
            return GateVerdict(
                False,
                "REJECT_STALL",
                len(cand_eps),
                wins,
                losses,
                ties,
                mean_d,
                t_stat,
                p_val,
                cand_vec,
                inc_vec,
                f"stall spike in stage-2 ({cand_vec.stall_rate:.1%} vs {inc_vec.stall_rate:.1%})",
                cand_eps,
                inc_eps,
            )

    if mode == "DISTILL":
        ok = mean_d >= -float(distill_margin)
        return GateVerdict(
            ok,
            "PROMOTE" if ok else "REJECT_DISTILL_DROP",
            len(cand_eps),
            wins,
            losses,
            ties,
            mean_d,
            t_stat,
            p_val,
            cand_vec,
            inc_vec,
            f"DISTILL {'ok' if ok else 'dropped'} n={len(cand_eps)} d={mean_d:+.3f} sloc={incumbent.total_sloc}->{candidate.total_sloc}",
            cand_eps,
            inc_eps,
        )

    ok = (mean_d > 0.0) and (p_val <= float(alpha))
    if ok:
        return GateVerdict(
            True,
            "PROMOTE",
            len(cand_eps),
            wins,
            losses,
            ties,
            mean_d,
            t_stat,
            p_val,
            cand_vec,
            inc_vec,
            f"confirm(depth) n={len(cand_eps)} d={mean_d:+.3f} t={t_stat:.2f} p={p_val:.4f} (alpha={alpha:.2f})",
            cand_eps,
            inc_eps,
            metric="depth",
        )

    # Bootstrap tie-breaker: when EVERY unseen pair is strictly tied on depth
    # (e.g., both policies stay on depth=1.0), promote strictly significant paired
    # gains in score or xp_level so OX can climb off a flat starter stub.
    if wins == 0 and losses == 0:
        for tie_metric in ("score", "xp_level"):
            tw, tl, tt, td = _stats_for_pairs(cand_eps, inc_eps, metric=tie_metric)
            t_md, t_st, t_pv = _one_sided_t_p(td)
            if t_md > 0.0 and t_pv <= float(alpha):
                return GateVerdict(
                    True,
                    "PROMOTE",
                    len(cand_eps),
                    tw,
                    tl,
                    tt,
                    t_md,
                    t_st,
                    t_pv,
                    cand_vec,
                    inc_vec,
                    (
                        f"confirm({tie_metric}) n={len(cand_eps)} d={t_md:+.3f} "
                        f"t={t_st:.2f} p={t_pv:.4f} (depth tied, alpha={alpha:.2f})"
                    ),
                    cand_eps,
                    inc_eps,
                    metric=tie_metric,
                )

    return GateVerdict(
        False,
        "REJECT_NO_SIG",
        len(cand_eps),
        wins,
        losses,
        ties,
        mean_d,
        t_stat,
        p_val,
        cand_vec,
        inc_vec,
        f"confirm n={len(cand_eps)} d={mean_d:+.3f} t={t_stat:.2f} p={p_val:.4f} (alpha={alpha:.2f})",
        cand_eps,
        inc_eps,
        metric="depth",
    )
