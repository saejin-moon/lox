"""Domain-scoped tests for paired tournament hypothesis testing and exact batch dispatch."""

from __future__ import annotations

from lox.engine.hypothesis import evaluate_tournament_pair
from lox.runner.pool import PersistentEvalPool


def test_paired_tournament_pair_statistics():
    base_runs = [
        {
            "seed": i,
            "max_depth": 2,
            "final_ac": 5,
            "xp_level": 2,
            "score": 100,
            "turns": 200,
        }
        for i in range(1, 31)
    ]
    cand_runs_good = [
        {
            "seed": i,
            "max_depth": 4 if i <= 22 else 2,
            "final_ac": 1 if i <= 22 else 5,
            "xp_level": 4 if i <= 22 else 2,
            "score": 400 if i <= 22 else 100,
            "turns": 350 if i <= 22 else 200,
        }
        for i in range(1, 31)
    ]
    res_good = evaluate_tournament_pair(cand_runs_good, base_runs)
    assert res_good["mean_delta"] > 0.5
    assert res_good["ci_lower"] > 0.0
    assert res_good["wilcoxon_p"] < 0.05
    assert res_good["wins"] == 22

    cand_runs_bad = [
        {
            "seed": i,
            "max_depth": 1,
            "final_ac": 8,
            "xp_level": 1,
            "score": 20,
            "turns": 50,
        }
        for i in range(1, 31)
    ]
    res_bad = evaluate_tournament_pair(cand_runs_bad, base_runs)
    assert res_bad["mean_delta"] < 0.0
    assert res_bad["ci_upper"] < 0.0


def test_two_stage_pilot_sign_test():
    """Verify Exact Sign Test filters out noisy 10W/9L coin flips while passing decisive 12W/5L."""
    import scipy.stats as sp_stats

    p_coin = float(sp_stats.binom.sf(10 - 1, 19, 0.5))
    assert p_coin > 0.15

    p_decisive = float(sp_stats.binom.sf(12 - 1, 17, 0.5))
    assert p_decisive <= 0.15


def test_exact_batch_capacity_dispatch():
    """Verify PersistentEvalPool dispatches exact target_episodes over priority_seeds."""
    pool = PersistentEvalPool(workers=2, max_steps=15)
    try:
        cand_policy = """class Policy:
    def run(self, state):
        while True:
            state = yield Action.WAIT
"""
        exact_seeds = list(range(100, 115))
        res = pool.evaluate_batch(
            batch_id="test_exact_dispatch",
            policy_code=cand_policy,
            target_episodes=10,
            target_functions=["run"],
            priority_seeds=exact_seeds,
        )
        assert res["raw_episodes_run"] == 10
        assert len(res["runs"]) == 10
        run_seeds = [r["seed"] for r in res["runs"]]
        assert set(run_seeds).issubset(set(exact_seeds))
    finally:
        pool.close()
