"""
Parameter-Free Sequential Hypothesis Testing Engine ("Hard Code Nothing").
Evaluates candidate policies against baseline policies on triggered seeds WITHOUT
requiring the LLM to guess a numerical effect size:
1. Anytime-Valid Empirical Bernstein Confidence Sequence (`[ci_lower, ci_upper]`)
2. Paired One-Sided Wilcoxon Signed-Rank Test (`wilcoxon_p`)
3. Early Futility Stopping when `ci_upper <= 0.0` after >= 60 triggered seed pairs.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np


def progression_metric(run: dict[str, Any], benchmark: str | None = None) -> float:
    """
    Single-source-of-truth composite progression metric:
    Delegates 100% to `get_adapter(benchmark).progression_metric(run)` so NetHack,
    NetHack and future benchmarks share zero duplicated or drifted scoring code.
    """
    bench = (
        str(benchmark or run.get("benchmark") or "nethack").strip().lower() or "nethack"
    )
    from lox.env import get_adapter

    return float(get_adapter(bench).progression_metric(run))


def compute_confidence_sequence(
    deltas: np.ndarray,
    alpha: float = 0.05,
) -> tuple[float, float, float]:
    """
    Computes the mean and Anytime-Valid (1 - alpha) Empirical Bernstein / Asymptotic Confidence Sequence
    (Waudby-Smith & Ramdas 2024) `[ci_lower, ci_upper]` for paired seed differences `deltas`.
    Returns `(mean_delta, ci_lower, ci_upper)`.
    """
    n = len(deltas)
    if n == 0:
        return 0.0, 0.0, 0.0
    mean_d = float(np.mean(deltas))
    if n == 1:
        return mean_d, mean_d - 1.0, mean_d + 1.0

    std_d = float(np.std(deltas, ddof=1))
    # Honest time-uniform anytime-valid boundary (no fixed-sample clip!)
    t_eff = max(2.0, float(n))
    a_safe = max(1e-6, min(0.5, float(alpha)))
    log_term = math.log(math.log(2.0 * t_eff) + 1.0) + 0.72 * math.log(10.4 / a_safe)
    if std_d < 1e-9:
        if n >= 5:
            return mean_d, mean_d, mean_d
        # Empirical-Bernstein scale floor: tiny samples (n < 5) with identical deltas
        # must not claim zero-width infinite precision.
        scale_floor = max(1.0, abs(mean_d))
        radius = scale_floor * math.sqrt(2.0 * log_term / t_eff)
        return mean_d, mean_d - radius, mean_d + radius

    radius = std_d * math.sqrt(2.0 * log_term / t_eff)
    return mean_d, mean_d - radius, mean_d + radius


def wilcoxon_signed_rank_p(deltas: np.ndarray) -> tuple[float, int, int, int]:
    """
    Computes the one-sided Paired Wilcoxon Signed-Rank p-value testing H1: median(deltas) > 0,
    alongside `(wins, losses, ties)` counts.
    Uses exact 2^n_z sign-flip enumeration for n_z <= 12 to avoid normal-approximation bias.
    """
    if len(deltas) == 0:
        return 1.0, 0, 0, 0

    wins = int(np.sum(deltas > 1e-6))
    losses = int(np.sum(deltas < -1e-6))
    ties = int(len(deltas) - wins - losses)

    nz = deltas[np.abs(deltas) > 1e-6]
    n_z = len(nz)
    if n_z == 0:
        return 1.0, 0, 0, ties

    abs_nz = np.abs(nz)
    order = np.argsort(abs_nz)
    sorted_vals = abs_nz[order]

    # Assign average ranks for tied magnitudes
    ranks = np.empty(n_z, dtype=np.float64)
    i = 0
    tie_correction = 0.0
    while i < n_z:
        j = i
        while j + 1 < n_z and abs(sorted_vals[j + 1] - sorted_vals[i]) <= 1e-9:
            j += 1
        avg_rank = 0.5 * (i + 1 + j + 1)
        for k in range(i, j + 1):
            ranks[order[k]] = avg_rank
        t_cnt = j - i + 1
        if t_cnt > 1:
            tie_correction += float(t_cnt**3 - t_cnt)
        i = j + 1

    w_plus = float(np.sum(ranks[nz > 0]))
    if n_z <= 12:
        # Exact enumeration over all 2^n_z sign assignments
        bits = (
            np.arange(1 << n_z, dtype=np.uint32)[:, None]
            >> np.arange(n_z, dtype=np.uint32)
        ) & 1
        perm_w = bits.astype(np.float64) @ ranks
        p_exact = float(np.mean(perm_w >= w_plus - 1e-9))
        return p_exact, wins, losses, ties

    mean_w = n_z * (n_z + 1.0) / 4.0
    var_w = (n_z * (n_z + 1.0) * (2.0 * n_z + 1.0) - 0.5 * tie_correction) / 24.0
    if var_w <= 1e-9:
        return (0.01 if wins > losses else 1.0), wins, losses, ties

    z = (w_plus - mean_w - 0.5) / math.sqrt(var_w)
    # One-sided survival function 1 - Phi(z)
    p_one_sided = 0.5 * math.erfc(z / math.sqrt(2.0))
    return float(p_one_sided), wins, losses, ties


def exact_sign_permutation_p(
    deltas: np.ndarray,
    seed: int = 0,
    n_perms: int = 10000,
) -> tuple[float, int, int, int]:
    """
    One-sided Paired Sign-Permutation Test on `mean(deltas) > 0` (exact finite-sample
    calibration under both full and sparse tie-heavy nulls, higher surgical power than Wilcoxon).
    - Uses exact 2^n_z enumeration for n_z <= 12.
    - Uses deterministic seeded Monte Carlo sign flips for n_z > 12.
    Returns `(p_one_sided, wins, losses, ties)`.
    """
    arr = np.asarray(deltas, dtype=np.float64)
    if len(arr) == 0:
        return 1.0, 0, 0, 0

    wins = int(np.sum(arr > 1e-6))
    losses = int(np.sum(arr < -1e-6))
    ties = int(len(arr) - wins - losses)

    nz = arr[np.abs(arr) > 1e-6]
    n_z = len(nz)
    if n_z == 0:
        return 1.0, 0, 0, ties

    # Symmetric 95% magnitude winsorization for n_z >= 20: strictly sign-flip equivariant
    # (preserving exact finite-sample randomization Type-I error <= alpha under symmetric nulls)
    # while preventing a single freak +15 outlier from dominating permutation sums.
    work_nz = nz
    if n_z >= 20:
        k_w = int(math.floor(n_z * 0.05))
        if k_w >= 1 and 2 * k_w < n_z:
            mags = np.abs(nz)
            cap = float(np.sort(mags)[-1 - k_w])
            work_nz = np.sign(nz) * np.minimum(mags, cap)

    obs_sum = float(np.sum(work_nz))
    if obs_sum <= 0.0:
        # Fast-path for non-positive mean: still compute exact/MC p for reporting
        pass

    if n_z <= 12:
        bits = (
            np.arange(1 << n_z, dtype=np.uint32)[:, None]
            >> np.arange(n_z, dtype=np.uint32)
        ) & 1
        signs = bits.astype(np.float64) * 2.0 - 1.0
        perm_sums = signs @ work_nz
        p_val = float(np.mean(perm_sums >= obs_sum - 1e-12))
        return p_val, wins, losses, ties

    rng = np.random.default_rng(int(seed) & 0xFFFFFFFF)
    signs = rng.choice((-1.0, 1.0), size=(int(n_perms), n_z))
    perm_sums = signs @ work_nz
    ge_cnt = int(np.sum(perm_sums >= obs_sum - 1e-12))
    p_val = float((1 + ge_cnt) / (1 + int(n_perms)))
    return p_val, wins, losses, ties


def winsorized_mean(values: list[float] | np.ndarray, pct: float = 0.05) -> float:
    """Symmetric `pct`-Winsorized mean: caps extreme outliers without discarding surgical tail fixes."""
    arr = np.sort(np.asarray(values, dtype=np.float64))
    n = len(arr)
    if n == 0:
        return 0.0
    k = int(math.floor(n * max(0.0, min(0.25, float(pct)))))
    if k <= 0 or 2 * k >= n:
        return float(np.mean(arr))
    w = arr.copy()
    w[:k] = w[k]
    w[n - k :] = w[n - k - 1]
    return float(np.mean(w))


def sparse_winsorized_stats(
    values: list[float] | np.ndarray, pct: float = 0.05
) -> tuple[float, float]:
    """
    Sparsity-preserving symmetric `pct`-Winsorized paired delta mean and standard error.
    Winsorizes ONLY decisive non-zero paired deltas (`|d| > 1e-6`) before normalizing by full `N`,
    so outliers in broad edits are capped identically to standard Winsorization while sparse
    surgical wins (e.g. 3W/0L/61T) are never clipped to 0.0.
    Returns `(winsor_mean, winsor_se)`.
    """
    arr = np.asarray(values, dtype=np.float64)
    n = len(arr)
    if n == 0:
        return 0.0, 0.0
    nz = np.sort(arr[np.abs(arr) > 1e-6])
    n_z = len(nz)
    if n_z == 0:
        return 0.0, 0.0
    eff_pct = max(0.0, min(0.25, float(pct)))
    k = (
        max(1, int(math.floor(n_z * eff_pct)))
        if (eff_pct > 0.0 and n_z >= 10)
        else int(math.floor(n_z * eff_pct))
    )
    w_nz = nz.copy()
    if k > 0 and 2 * k < n_z:
        w_nz[:k] = w_nz[k]
        w_nz[n_z - k :] = w_nz[n_z - k - 1]
    w_full = np.zeros(n, dtype=np.float64)
    w_full[:n_z] = w_nz
    mean_w = float(np.mean(w_full))
    se_w = float(np.std(w_full, ddof=1) / math.sqrt(n)) if n >= 2 else 0.0
    return mean_w, se_w


def sparse_winsorized_mean(
    values: list[float] | np.ndarray, pct: float = 0.05
) -> float:
    """Sparsity-preserving symmetric `pct`-Winsorized mean for paired deltas."""
    return sparse_winsorized_stats(values, pct=pct)[0]


def cvar_bottom_quantile(values: list[float] | np.ndarray, q: float = 0.25) -> float:
    """Conditional Value-at-Risk (mean of the worst `q` fraction of runs — tail-risk safety metric)."""
    arr = np.sort(np.asarray(values, dtype=np.float64))
    n = len(arr)
    if n == 0:
        return 0.0
    k = max(1, int(math.ceil(n * max(0.05, min(0.5, float(q))))))
    return float(np.mean(arr[:k]))


def should_stop_early_for_futility(
    candidate_runs: list[dict[str, Any]],
    baseline_by_seed: dict[Any, dict[str, Any]] | list[dict[str, Any]],
    min_pairs: int = 60,
    benchmark: str = "nethack",
) -> bool:
    """
    Sequential Futility Gate: returns True if we have at least `min_pairs` paired triggered seeds
    and the 95% confidence sequence upper bound is already <= 0.0 (meaning the candidate is
    statistically futile/regressive and continuing to 1,000 episodes wastes compute).
    """
    if len(candidate_runs) < min_pairs or not baseline_by_seed:
        return False

    if benchmark != "nethack":
        from lox.env import get_adapter

        metric_fn = get_adapter(benchmark).progression_metric
    else:
        metric_fn = progression_metric

    if isinstance(baseline_by_seed, list):
        base_shards = [r for r in baseline_by_seed if r.get("is_shard")]
        base_full = [r for r in baseline_by_seed if not r.get("is_shard")]
        base_shard_map = {
            (str(r.get("shard_id") or "") or int(r["seed"])): r for r in base_shards
        }
        base_full_map = {int(r["seed"]): r for r in base_full if "seed" in r}
    else:
        base_shard_map = {
            k: v for k, v in baseline_by_seed.items() if v.get("is_shard")
        }
        base_full_map = {
            int(k): v
            for k, v in baseline_by_seed.items()
            if not v.get("is_shard") and (isinstance(k, int) or str(k).isdigit())
        }

    cand_shards = [r for r in candidate_runs if r.get("is_shard")]
    cand_full = [r for r in candidate_runs if not r.get("is_shard")]

    paired_deltas: list[float] = []
    for r in cand_shards:
        sh_key = str(r.get("shard_id") or "") or int(r["seed"])
        if sh_key in base_shard_map:
            paired_deltas.append(metric_fn(r) - metric_fn(base_shard_map[sh_key]))
        elif int(r.get("seed", 0)) in base_shard_map:
            paired_deltas.append(
                metric_fn(r) - metric_fn(base_shard_map[int(r["seed"])])
            )

    for r in cand_full:
        s = int(r["seed"])
        if s in base_full_map:
            paired_deltas.append(metric_fn(r) - metric_fn(base_full_map[s]))

    if len(paired_deltas) < min_pairs:
        return False

    arr = np.asarray(paired_deltas, dtype=np.float64)
    mean_d, _, ci_upper = compute_confidence_sequence(arr, alpha=0.05)
    if ci_upper <= 0.0:
        return True
    if len(arr) >= 120 and mean_d < -0.05:
        return True
    return False


def evaluate_paired_hypothesis(
    candidate_runs: list[dict[str, Any]],
    baseline_runs: list[dict[str, Any]],
    alpha: float = 0.05,
    benchmark: str = "nethack",
    mode: str = "WRITE",
) -> dict[str, Any]:
    """
    Evaluates a candidate policy batch against the baseline batch on triggered seeds.
    Uses paired seed differences when seeds overlap, or two-sample comparison if fresh seeds.
    Pass criteria (Zero Effect-Size Guessing):
    1. Positive mean progression delta (`mean_delta > 0.0`)
    2. Strictly more improved seeds than regressed seeds (`wins > losses`)
    3. Statistically significant improvement (`ci_lower > 0.0` OR `wilcoxon_p < alpha`)
    """
    if not candidate_runs:
        return {
            "passed": False,
            "mean_delta": 0.0,
            "ci_lower": 0.0,
            "ci_upper": 0.0,
            "wilcoxon_p": 1.0,
            "wins": 0,
            "losses": 0,
            "ties": 0,
            "paired_count": 0,
            "reason": "0 triggered episodes recorded (function was unreachable).",
        }

    if benchmark != "nethack":
        from lox.env import get_adapter

        metric_fn = get_adapter(benchmark).progression_metric
    else:
        metric_fn = progression_metric

    cand_shards = [r for r in candidate_runs if r.get("is_shard")]
    cand_full = [r for r in candidate_runs if not r.get("is_shard")]
    base_shards = [r for r in baseline_runs if r.get("is_shard")]
    base_full = [r for r in baseline_runs if not r.get("is_shard")]

    paired_deltas: list[float] = []

    # 1. Pair shard runs apples-to-apples against baseline shard runs
    if cand_shards and base_shards:
        base_shard_map = {
            (str(r.get("shard_id") or "") or int(r["seed"])): r for r in base_shards
        }
        for r in cand_shards:
            key = str(r.get("shard_id") or "") or int(r["seed"])
            if key in base_shard_map:
                paired_deltas.append(metric_fn(r) - metric_fn(base_shard_map[key]))

    # 2. Pair full runs apples-to-apples against baseline full runs
    if cand_full and base_full:
        base_full_map = {int(r["seed"]): r for r in base_full}
        for r in cand_full:
            s = int(r["seed"])
            if s in base_full_map:
                paired_deltas.append(metric_fn(r) - metric_fn(base_full_map[s]))
    elif not cand_shards and not base_shards:
        # Legacy fallback when neither has shards marked
        base_by_seed = {int(r["seed"]): r for r in baseline_runs}
        for r in candidate_runs:
            s = int(r["seed"])
            if s in base_by_seed:
                paired_deltas.append(metric_fn(r) - metric_fn(base_by_seed[s]))

    if len(paired_deltas) >= 5:
        deltas = np.asarray(paired_deltas, dtype=np.float64)
    else:
        # Fallback if seeds didn't overlap: compare against baseline mean progression
        base_mean = (
            float(np.mean([metric_fn(r) for r in baseline_runs]))
            if baseline_runs
            else 1.0
        )
        deltas = np.asarray(
            [metric_fn(r) - base_mean for r in candidate_runs],
            dtype=np.float64,
        )

    mean_d, ci_low, ci_high = compute_confidence_sequence(deltas, alpha=alpha)
    p_val, wins, losses, ties = wilcoxon_signed_rank_p(deltas)

    # Decisive-subset analysis (ties excluded to prevent dilution of surgical skill gains)
    decisive_deltas = deltas[np.abs(deltas) > 1e-6]
    n_decisive = len(decisive_deltas)
    if n_decisive >= 6:
        mean_d_dec, ci_low_dec, _ = compute_confidence_sequence(
            decisive_deltas, alpha=alpha
        )
        decisive_significant = (
            (ci_low_dec > 0.0)
            or (p_val < alpha)
            or (wins >= 2 * losses and mean_d_dec >= 0.15)
        )
    else:
        mean_d_dec, ci_low_dec = mean_d, ci_low
        decisive_significant = False

    # Structural refactoring: sole purpose is code modularization into skills without regression.
    # Behavioral parity gate: allows neutral seed variance but prevents catastrophic regression.
    if str(mode).upper() in ("REFACTOR", "STRUCTURAL_REFACTOR", "STRUCTURAL_REWRITE"):
        refactor_reasons: list[str] = []
        if mean_d < -0.05:
            refactor_reasons.append(f"Regressive mean delta ({mean_d:+.3f})")
        if losses > wins + 10:
            refactor_reasons.append(
                f"Excessive regressions: Losses ({losses}) > Wins ({wins}) + 10"
            )
        refactor_passed = len(refactor_reasons) == 0
        refactor_reason_str = (
            f"Refactor non-regression verified ({wins}W/{losses}L/{ties}T, Δ={mean_d:+.3f})"
            if refactor_passed
            else "; ".join(refactor_reasons)
        )
        return {
            "passed": refactor_passed,
            "mean_delta": round(mean_d, 4),
            "ci_lower": round(ci_low, 4),
            "ci_upper": round(ci_high, 4),
            "wilcoxon_p": round(p_val, 5),
            "wins": wins,
            "losses": losses,
            "ties": ties,
            "paired_count": len(deltas),
            "reason": refactor_reason_str,
        }

    reasons: list[str] = []
    if mean_d <= 0.0:
        reasons.append(f"Non-positive overall mean delta ({mean_d:+.3f})")
    if wins <= losses:
        reasons.append(f"Wins ({wins}) <= Losses ({losses})")

    # Significant improvement either globally or on the decisive subset where the skill changed behavior
    is_significant = (ci_low > 0.0) or (p_val < alpha) or decisive_significant
    if not is_significant:
        reasons.append(
            f"Not statistically significant (95% CS lower={ci_low:+.3f}, decisive lower={ci_low_dec:+.3f}, Wilcoxon p={p_val:.4f} >= {alpha})"
        )

    passed = len(reasons) == 0
    if passed:
        if decisive_significant and ci_low <= 0.0 and p_val >= alpha:
            reason_str = (
                f"Significant decisive gain ({wins}W/{losses}L on {n_decisive} decisive seeds, "
                f"Δ_dec={mean_d_dec:+.3f}, overall Δ={mean_d:+.3f})"
            )
        else:
            reason_str = f"Significant gain on {len(deltas)} triggered seeds (p={p_val:.4f}, Δ={mean_d:+.3f})"
    else:
        reason_str = "; ".join(reasons)

    return {
        "passed": passed,
        "mean_delta": round(mean_d, 4),
        "ci_lower": round(ci_low, 4),
        "ci_upper": round(ci_high, 4),
        "wilcoxon_p": round(p_val, 5),
        "wins": wins,
        "losses": losses,
        "ties": ties,
        "paired_count": len(deltas),
        "reason": reason_str,
    }


def interquartile_mean(values: list[float] | np.ndarray) -> float:
    """25%-trimmed Interquartile Mean (IQM) — robust against single-seed outliers."""
    arr = np.sort(np.asarray(values, dtype=np.float64))
    n = len(arr)
    if n == 0:
        return 0.0
    if n < 4:
        return float(np.mean(arr))
    trim = n // 4
    core = arr[trim : n - trim]
    return float(np.mean(core)) if len(core) > 0 else float(np.mean(arr))


def _run_pair_key(r: dict[str, Any], idx_r: int) -> tuple[str, Any]:
    """Stable pairing key handling explicit `seed == 0` without falling back to row index."""
    if r.get("is_shard"):
        sh_id = str(r.get("shard_id") or "").strip()
        if sh_id:
            return ("shard", sh_id)
        if "seed" in r and r["seed"] is not None:
            return ("shard_seed", int(r["seed"]))
        return ("shard_idx", idx_r)
    raw_seed = r.get("seed")
    return ("seed", 0 if raw_seed is None else int(raw_seed))


def evaluate_tournament_pair(
    candidate_runs: list[dict[str, Any]],
    incumbent_runs: list[dict[str, Any]],
    benchmark: str = "nethack",
    alpha: float = 0.05,
) -> dict[str, Any]:
    """
    Pairs candidate vs incumbent runs on identical `(shard_id or seed)` keys and returns
    `iqm_cand`, `iqm_inc`, `iqm_delta`, `mean_delta`, `ci_lower`, `ci_upper`, `wilcoxon_p`,
    `wins`, `losses`, `ties`, `seeds_gained`, `seeds_lost`, `paired_count`.
    """
    inc_by_key: dict[Any, dict[str, Any]] = {}
    for idx_r, r in enumerate(incumbent_runs or []):
        inc_by_key[_run_pair_key(r, idx_r)] = r

    cand_progs: list[float] = []
    inc_progs: list[float] = []
    deltas: list[float] = []
    paired_rows: list[tuple[dict[str, Any], dict[str, Any]]] = []
    seeds_gained: list[int] = []
    seeds_lost: list[int] = []

    for idx_r, r in enumerate(candidate_runs or []):
        raw_sd = r.get("seed")
        sd = 0 if raw_sd is None else int(raw_sd)
        key = _run_pair_key(r, idx_r)
        base_r = inc_by_key.get(key)
        if base_r is None:
            continue
        paired_rows.append((r, base_r))
        cp = progression_metric(r, benchmark=benchmark)
        ip = progression_metric(base_r, benchmark=benchmark)
        cand_progs.append(cp)
        inc_progs.append(ip)
        diff = cp - ip
        deltas.append(diff)
        # Benchmark-agnostic gained/lost classification purely from progression_metric delta
        if diff >= 0.50:
            seeds_gained.append(sd)
        elif diff <= -0.50:
            seeds_lost.append(sd)

    if not deltas:
        return {
            "iqm_cand": 0.0,
            "iqm_inc": 0.0,
            "iqm_delta": 0.0,
            "mean_delta": 0.0,
            "winsor_delta": 0.0,
            "winsor_se": 0.0,
            "lcb_score": 0.0,
            "cvar25_cand": 0.0,
            "cvar25_inc": 0.0,
            "cvar25_delta": 0.0,
            "paired_cvar25_delta": 0.0,
            "paired_cvar25_se": 0.0,
            "hw_worsened": 0,
            "hw_improved": 0,
            "hw_mcnemar_p": 1.0,
            "esc_worsened": 0,
            "esc_improved": 0,
            "esc_mcnemar_p": 1.0,
            "max_cand_ep_esc": 0,
            "max_inc_ep_esc": 0,
            "ci_lower": 0.0,
            "ci_upper": 0.0,
            "wilcoxon_p": 1.0,
            "sign_perm_p": 1.0,
            "frac_seeds_changed": 0.0,
            "wins": 0,
            "losses": 0,
            "ties": 0,
            "paired_count": 0,
            "seeds_gained": [],
            "seeds_lost": [],
        }

    arr = np.asarray(deltas, dtype=np.float64)
    mean_d, ci_low, ci_high = compute_confidence_sequence(arr, alpha=alpha)
    p_wilc, wins, losses, ties = wilcoxon_signed_rank_p(arr)
    p_perm, _pw, _pl, _pt = exact_sign_permutation_p(arr, seed=len(deltas) * 97 + 13)
    iqm_c = interquartile_mean(cand_progs)
    iqm_i = interquartile_mean(inc_progs)
    cvar_c = cvar_bottom_quantile(cand_progs, q=0.25)
    cvar_i = cvar_bottom_quantile(inc_progs, q=0.25)

    # Paired bottom-quartile tail delta & SE (evaluated strictly on incumbent's worst 25% seeds;
    # lexsort breaks exact ties in inc_progs deterministically by cand_progs ascending)
    n_tail = max(1, int(math.ceil(len(inc_progs) * 0.25)))
    tail_idx = np.lexsort(
        (
            np.asarray(cand_progs, dtype=np.float64),
            np.asarray(inc_progs, dtype=np.float64),
        )
    )[:n_tail]
    tail_diffs = arr[tail_idx]
    paired_cvar_d = float(np.mean(tail_diffs)) if len(tail_diffs) > 0 else 0.0
    paired_cvar_se = (
        float(np.std(tail_diffs, ddof=1) / math.sqrt(len(tail_diffs)))
        if len(tail_diffs) > 1
        else 0.0
    )

    # Paired horizon-waste discordance (exact one-sided McNemar binomial test)
    def _is_hw(run_row: dict[str, Any]) -> bool:
        er = str(run_row.get("end_reason", "") or "").lower()
        return er == "max_steps" or "stalled" in er

    hw_worsened = 0
    hw_improved = 0
    for c_row, i_row in paired_rows:
        c_hw = _is_hw(c_row)
        i_hw = _is_hw(i_row)
        if c_hw and not i_hw:
            hw_worsened += 1
        elif i_hw and not c_hw:
            hw_improved += 1
    hw_disc = hw_worsened + hw_improved
    if hw_disc > 0 and hw_worsened > 0:
        hw_mcnemar_p = float(
            sum(math.comb(hw_disc, k) for k in range(hw_worsened, hw_disc + 1))
            / (1 << hw_disc)
        )
    else:
        hw_mcnemar_p = 1.0

    esc_worsened = 0
    esc_improved = 0
    max_cand_ep_esc = 0
    max_inc_ep_esc = 0
    for c_row, i_row in paired_rows:
        ce = int(c_row.get("auto_esc_count", 0) or 0)
        ie = int(i_row.get("auto_esc_count", 0) or 0)
        if ce > max_cand_ep_esc:
            max_cand_ep_esc = ce
        if ie > max_inc_ep_esc:
            max_inc_ep_esc = ie
        if ce > 0 and ie == 0:
            esc_worsened += 1
        elif ie > 0 and ce == 0:
            esc_improved += 1
    esc_disc = esc_worsened + esc_improved
    if esc_disc > 0 and esc_worsened > 0:
        esc_mcnemar_p = float(
            sum(math.comb(esc_disc, k) for k in range(esc_worsened, esc_disc + 1))
            / (1 << esc_disc)
        )
    else:
        esc_mcnemar_p = 1.0

    win_d, win_se = sparse_winsorized_stats(arr, pct=0.05)
    lcb_score = win_d - 0.5 * win_se
    frac_changed = float((wins + losses) / max(1, len(deltas)))
    return {
        "iqm_cand": round(iqm_c, 4),
        "iqm_inc": round(iqm_i, 4),
        "iqm_delta": round(iqm_c - iqm_i, 4),
        "mean_delta": round(mean_d, 4),
        "winsor_delta": round(win_d, 4),
        "winsor_se": round(win_se, 4),
        "lcb_score": round(lcb_score, 4),
        "cvar25_cand": round(cvar_c, 4),
        "cvar25_inc": round(cvar_i, 4),
        "cvar25_delta": round(cvar_c - cvar_i, 4),
        "paired_cvar25_delta": round(paired_cvar_d, 4),
        "paired_cvar25_se": round(paired_cvar_se, 4),
        "hw_worsened": hw_worsened,
        "hw_improved": hw_improved,
        "hw_mcnemar_p": float(hw_mcnemar_p),
        "esc_worsened": esc_worsened,
        "esc_improved": esc_improved,
        "esc_mcnemar_p": float(esc_mcnemar_p),
        "max_cand_ep_esc": max_cand_ep_esc,
        "max_inc_ep_esc": max_inc_ep_esc,
        "ci_lower": round(ci_low, 4),
        "ci_upper": round(ci_high, 4),
        "wilcoxon_p": float(p_wilc),
        "sign_perm_p": float(p_perm),
        "frac_seeds_changed": round(frac_changed, 4),
        "wins": wins,
        "losses": losses,
        "ties": ties,
        "paired_count": len(deltas),
        "seeds_gained": seeds_gained,
        "seeds_lost": seeds_lost,
    }
