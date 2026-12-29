"""Lexicographic-Pareto adaptive 2-stage paired unseen-seed outer gate for OX v2.

Strictly evaluates from `step=0` on unseen paired seeds (ZERO snapshot leakage).
- Stage 1 (`screen_n`, default 32): fast screen rejecting exceptions, stall spikes, clear drops.
- Stage 2 (`confirm_n`, default 192): statistical confirmation via Wallace paired Student-t.
- Metric order: `depth` primary; when ALL pairs tie on `depth`, tie-breaks cleanly on
  `dungeons_seen` -> `score` -> `xp_level` (same `p <= alpha`).
- `DISTILL`: requires SLOC cut >= `distill_min_cut`, zero exceptions, depth non-inferiority.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

from ox.pool import EvalPool
from ox.types import BehavioralDescriptor, EpisodeRecord, PolicyBundle, VectorScore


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
    cand_desc: BehavioralDescriptor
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
    nu = float(n - 1)
    z = ((8.0 * nu + 1.0) / (8.0 * nu + 3.0)) * math.sqrt(nu * math.log1p((t * t) / nu))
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
        if metric == "dungeons_seen":
            d = float(c.dungeons_seen) - float(i.dungeons_seen)
        elif metric == "score":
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
    screen_n: int = 32,
    confirm_n: int = 192,
    alpha: float = 0.10,
    max_stall_increase: float = 0.05,
    distill_min_cut: float = 0.15,
    distill_margin: float = 0.20,
    inc_cache: dict[tuple[str, int], EpisodeRecord] | None = None,
) -> GateVerdict:
    empty_v = VectorScore(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, candidate.total_sloc, 0)
    empty_d = BehavioralDescriptor(0.0, 0.0, 0.0, 0.0, candidate.total_sloc)

    if mode == "DISTILL":
        inc_sloc = incumbent.total_sloc
        cand_sloc = candidate.total_sloc
        cut = (inc_sloc - cand_sloc) / float(max(1, inc_sloc))
        if cut < float(distill_min_cut):
            return GateVerdict(
                False,
                "REJECT_DISTILL_SLOC",
                0, 0, 0, 0, 0.0, 0.0, 1.0,
                empty_v, empty_v, empty_d,
                f"DISTILL SLOC cut {cut:.1%} < required {distill_min_cut:.1%} ({inc_sloc}->{cand_sloc})",
            )

    def _eval_paired(seeds: list[int]) -> tuple[list[EpisodeRecord], list[EpisodeRecord]]:
        if inc_cache is not None:
            inc_hash = incumbent.policy_hash
            missing = [s for s in seeds if (inc_hash, s) not in inc_cache]
            if missing:
                new_inc, _ = pool.evaluate(incumbent, missing, cohort_id="gate_inc")
                for r in new_inc:
                    inc_cache[(inc_hash, int(r.seed))] = r
            inc_out = [inc_cache[(inc_hash, s)] for s in seeds]
        else:
            inc_out, _ = pool.evaluate(incumbent, seeds, cohort_id="gate_inc")
        cand_out, _ = pool.evaluate(candidate, seeds, cohort_id="gate_cand")
        return cand_out, inc_out

    s1_n = max(4, int(screen_n))
    s2_n = max(s1_n, int(confirm_n))
    # Sequential paired ladder (32 -> 64 -> 128 -> confirm_n) for fast futility rejection
    # and early confirmation on overwhelming gains without wasting 384-episode dead ties.
    ladder: list[int] = [s1_n]
    for step_n in (64, 128, s2_n):
        if step_n > ladder[-1] and step_n <= s2_n:
            ladder.append(step_n)

    cand_eps: list[EpisodeRecord] = []
    inc_eps: list[EpisodeRecord] = []
    loaded = 0
    screen_floor = -float(distill_margin) - 0.10 if mode == "DISTILL" else -0.15
    early_p = min(float(alpha) * 0.1, 0.01)

    cand_vec = empty_v
    inc_vec = empty_v
    cand_desc = empty_d
    wins = losses = ties = 0
    mean_d = t_stat = 0.0
    p_val = 1.0

    for stage_i, target_n in enumerate(ladder):
        batch_seeds = [int(seed_start) + i for i in range(loaded, target_n)]
        c_b, i_b = _eval_paired(batch_seeds)
        cand_eps.extend(c_b)
        inc_eps.extend(i_b)
        loaded = target_n

        cand_vec = VectorScore.from_episodes(cand_eps, total_sloc=candidate.total_sloc)
        inc_vec = VectorScore.from_episodes(inc_eps, total_sloc=incumbent.total_sloc)
        cand_desc = BehavioralDescriptor.from_episodes(cand_eps, sloc=candidate.total_sloc)
        wins, losses, ties, deltas = _stats_for_pairs(cand_eps, inc_eps)
        mean_d, t_stat, p_val = _one_sided_t_p(deltas)

        if cand_vec.exception_rate > 0.0:
            return GateVerdict(
                False, "REJECT_EXCEPTION", len(cand_eps), wins, losses, ties,
                mean_d, t_stat, p_val, cand_vec, inc_vec, cand_desc,
                f"candidate raised exceptions ({cand_vec.exception_rate:.1%})",
                cand_eps, inc_eps,
            )
        if cand_vec.stall_rate > inc_vec.stall_rate + float(max_stall_increase) + 1e-9:
            return GateVerdict(
                False, "REJECT_STALL", len(cand_eps), wins, losses, ties,
                mean_d, t_stat, p_val, cand_vec, inc_vec, cand_desc,
                f"stall spike ({cand_vec.stall_rate:.1%} vs {inc_vec.stall_rate:.1%})",
                cand_eps, inc_eps,
            )

        is_final = stage_i == len(ladder) - 1
        if not is_final:
            if mean_d < screen_floor:
                return GateVerdict(
                    False, "REJECT_SCREEN", len(cand_eps), wins, losses, ties,
                    mean_d, t_stat, p_val, cand_vec, inc_vec, cand_desc,
                    f"screen reject at n={len(cand_eps)} (d={mean_d:+.3f})",
                    cand_eps, inc_eps,
                )
            # Early futility reject when every pair is flat on depth AND score shows zero lift.
            if mode != "DISTILL" and len(cand_eps) >= 32 and wins == 0 and losses == 0:
                _sw, _sl, _st, s_deltas = _stats_for_pairs(cand_eps, inc_eps, metric="score")
                s_md, s_t, _s_p = _one_sided_t_p(s_deltas)
                if s_md <= 0.0 or s_t < 0.5:
                    return GateVerdict(
                        False, "REJECT_FUTILITY", len(cand_eps), wins, losses, ties,
                        mean_d, t_stat, p_val, cand_vec, inc_vec, cand_desc,
                        f"futility stop at n={len(cand_eps)} (depth tied, score t={s_t:.2f})",
                        cand_eps, inc_eps,
                    )
            # Early promotion on overwhelming depth evidence (Bonferroni-safe threshold).
            if mode != "DISTILL" and len(cand_eps) >= 64 and mean_d > 0.0 and p_val <= early_p:
                return GateVerdict(
                    True, "PROMOTE", len(cand_eps), wins, losses, ties,
                    mean_d, t_stat, p_val, cand_vec, inc_vec, cand_desc,
                    f"early-confirm(depth) n={len(cand_eps)} d={mean_d:+.3f} t={t_stat:.2f} p={p_val:.4f}",
                    cand_eps, inc_eps, metric="depth",
                )

    if mode == "DISTILL":
        ok = mean_d >= -float(distill_margin)
        return GateVerdict(
            ok, "PROMOTE" if ok else "REJECT_DISTILL_DROP", len(cand_eps), wins, losses, ties,
            mean_d, t_stat, p_val, cand_vec, inc_vec, cand_desc,
            f"DISTILL {'ok' if ok else 'dropped'} n={len(cand_eps)} d={mean_d:+.3f} sloc={incumbent.total_sloc}->{candidate.total_sloc}",
            cand_eps, inc_eps,
        )

    if mean_d > 0.0 and p_val <= float(alpha):
        return GateVerdict(
            True, "PROMOTE", len(cand_eps), wins, losses, ties,
            mean_d, t_stat, p_val, cand_vec, inc_vec, cand_desc,
            f"confirm(depth) n={len(cand_eps)} d={mean_d:+.3f} t={t_stat:.2f} p={p_val:.4f} (alpha={alpha:.2f})",
            cand_eps, inc_eps, metric="depth",
        )

    if wins == 0 and losses == 0:
        tie_alpha = min(float(alpha), 0.05)
        for tie_metric in ("dungeons_seen", "score", "xp_level"):
            tw, tl, tt, td = _stats_for_pairs(cand_eps, inc_eps, metric=tie_metric)
            t_md, t_st, t_pv = _one_sided_t_p(td)
            if t_md > 0.0 and t_pv <= tie_alpha:
                return GateVerdict(
                    True, "PROMOTE", len(cand_eps), tw, tl, tt,
                    t_md, t_st, t_pv, cand_vec, inc_vec, cand_desc,
                    f"confirm({tie_metric}) n={len(cand_eps)} d={t_md:+.3f} t={t_st:.2f} p={t_pv:.4f} (depth tied, alpha={tie_alpha:.2f})",
                    cand_eps, inc_eps, metric=tie_metric,
                )

    return GateVerdict(
        False, "REJECT_NO_SIG", len(cand_eps), wins, losses, ties,
        mean_d, t_stat, p_val, cand_vec, inc_vec, cand_desc,
        f"confirm n={len(cand_eps)} d={mean_d:+.3f} t={t_stat:.2f} p={p_val:.4f} (alpha={alpha:.2f})",
        cand_eps, inc_eps, metric="depth",
    )
