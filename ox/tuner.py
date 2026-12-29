"""0-token black-box parameter tuner for OX v2 (`PARAMS` optimization over EvalPool)."""

from __future__ import annotations

import random
from dataclasses import dataclass

from ox.options import ParamSpec, resolve_params
from ox.pool import EvalPool
from ox.sandbox import extract_param_specs
from ox.types import PolicyBundle, VectorScore


@dataclass(frozen=True)
class TuneResult:
    improved: bool
    evals: int
    base_score: float
    best_score: float
    best_bundle: PolicyBundle
    best_params: dict[str, float | int]


def _scalar_objective(vec: VectorScore) -> float:
    if vec.exception_rate > 0.0:
        return -1e6
    return (
        vec.mean_depth * 100.0
        + vec.p90_depth * 10.0
        + vec.mean_dungeons * 25.0
        + vec.mean_xp * 5.0
        + vec.mean_score * 0.05
        - vec.stall_rate * 80.0
        - vec.osc_rate * 40.0
    )


def _sample_neighbor(
    cur: dict[str, float | int],
    specs: dict[str, ParamSpec],
    rng: random.Random,
    *,
    scale: float,
) -> dict[str, float | int]:
    out = dict(cur)
    keys = list(specs.keys())
    if not keys:
        return out
    # Perturb 1–2 parameters per step (adaptive coordinate + coupled exploration).
    n_mut = 1 if len(keys) == 1 else rng.choice([1, min(2, len(keys))])
    for k in rng.sample(keys, k=n_mut):
        sp = specs[k]
        span = max(1e-6, sp.hi - sp.lo)
        step = rng.gauss(0.0, span * scale)
        out[k] = sp.clamp(float(cur[k]) + step)
    return out


def tune_bundle_params(
    bundle: PolicyBundle,
    pool: EvalPool,
    dev_seeds: list[int],
    *,
    budget_evals: int = 12,
    seed: int = 42,
    base_vec: VectorScore | None = None,
    max_steps: int | None = None,
) -> TuneResult:
    """Runs bounded 0-token black-box search over declared `PARAMS`."""
    try:
        specs = extract_param_specs(bundle)
    except Exception:
        return TuneResult(False, 0, 0.0, 0.0, bundle, dict(bundle.params))

    if not specs or budget_evals <= 0 or not dev_seeds:
        return TuneResult(False, 0, 0.0, 0.0, bundle, dict(bundle.params))

    rng = random.Random(int(seed))
    cur_params = resolve_params(specs, bundle.params)
    cur_bundle = PolicyBundle(policy_code=bundle.policy_code, skills=bundle.skills, params=cur_params)

    if base_vec is None:
        base_eps, _ = pool.evaluate(cur_bundle, dev_seeds, cohort_id="tune_base", store_replay=False, max_steps=max_steps)
        base_vec = VectorScore.from_episodes(base_eps, total_sloc=cur_bundle.total_sloc)
    base_score = _scalar_objective(base_vec)
    best_score = base_score
    best_params = dict(cur_params)
    best_bundle = cur_bundle
    seen: set[tuple[tuple[str, float | int], ...]] = {tuple(sorted(cur_params.items()))}
    evals_done = 0

    for i in range(int(budget_evals)):
        # Gradually tighten perturbation scale across the budget.
        frac = i / float(max(1, int(budget_evals)))
        scale = 0.35 * (1.0 - 0.65 * frac)
        cand_params = _sample_neighbor(best_params, specs, rng, scale=scale)
        sig = tuple(sorted(cand_params.items()))
        if sig in seen:
            continue
        seen.add(sig)
        cand_bundle = PolicyBundle(
            policy_code=bundle.policy_code, skills=bundle.skills, params=cand_params
        )
        c_eps, _ = pool.evaluate(cand_bundle, dev_seeds, cohort_id=f"tune_{i}", store_replay=False, max_steps=max_steps)
        evals_done += 1
        c_vec = VectorScore.from_episodes(c_eps, total_sloc=cand_bundle.total_sloc)
        if c_vec.exception_rate > 0.0 or c_vec.stall_rate > base_vec.stall_rate + 0.05 + 1e-9:
            continue
        sc = _scalar_objective(c_vec)
        if sc > best_score + 1e-6:
            best_score = sc
            best_params = cand_params
            best_bundle = cand_bundle

    improved = best_bundle.policy_hash != cur_bundle.policy_hash and best_score > base_score + 1e-6
    return TuneResult(
        improved=improved,
        evals=evals_done,
        base_score=base_score,
        best_score=best_score,
        best_bundle=best_bundle,
        best_params=best_params,
    )
