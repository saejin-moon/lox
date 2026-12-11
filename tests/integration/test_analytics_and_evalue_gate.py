"""Unit, statistical Monte Carlo, and live NLE tests for unsupervised analytics and the E-value gate."""

from __future__ import annotations

import inspect
from typing import Any

import numpy as np

from lox.analytics.unsupervised import (
    audit_belief_consistency,
    build_transition_dag,
    compute_hazard_cliffs,
    detect_entropy_collapse,
    isolate_minimal_window,
)
from lox.core.records import RunRecord, pack_step_offsets
from lox.engine.evalue_gate import (
    BettingEProcess,
    PolicySnapshot,
    bounded_branch_survival_score,
    evaluate_eprocess_deltas,
    evaluate_group_sequential_t,
    paired_progress_delta,
    run_sequential_evalue_gate,
)
from lox.env.actions import Action
from lox.env.harness import NetHackHarness
from lox.runner.pool import PersistentEvalPool


def _make_run(
    run_id: str,
    seed: int,
    primary: float,
    steps: int = 400,
    terminal: str = "death",
    hp: int = 0,
    max_hp: int = 20,
    dungeon_num: int = 0,
    ent_step: int | None = None,
    fn_name: str = "explore",
    exc_cnt: int = 0,
) -> RunRecord:
    return RunRecord(
        run_id=run_id,
        policy_hash="abc123",
        seed=seed,
        primary_metric=float(primary),
        aux_metrics={
            "turns": float(steps),
            "score": float(primary * 100),
            "policy_exceptions": float(exc_cnt),
        },
        steps=steps,
        terminal_reason=terminal,
        penultimate_state={
            "depth": int(primary),
            "dungeon_num": dungeon_num,
            "hp": hp,
            "max_hp": max_hp,
        },
        action_hist={"SEARCH": steps},
        fn_call_counts={fn_name: steps},
        entropy_collapse_step=ent_step,
        action_bytes=b"s" * min(steps, 10),
        step_byte_offsets=pack_step_offsets(list(range(min(steps, 10) + 1))),
    )


def test_hazard_cliffs_kaplan_meier_and_transition_dag() -> None:
    """compute_hazard_cliffs ranks systemic cliffs above single-run tail noise; TransitionDAG sums to 1."""
    assert compute_hazard_cliffs([]) == []
    empty_dag = build_transition_dag([])
    assert empty_dag.nodes == {} and empty_dag.edges == []

    runs: list[RunRecord] = []
    # 5 runs die at primary=1
    for i in range(5):
        runs.append(_make_run(f"r_d1_{i}", i, primary=1.0, steps=120, fn_name="early"))
    # 25 runs hit a severe cliff at primary=3 (25/35 at-risk = 0.714 hazard!)
    for i in range(25):
        runs.append(
            _make_run(
                f"r_d3_{i}",
                100 + i,
                primary=3.0,
                steps=650,
                hp=2,
                max_hp=24,
                ent_step=580 if i < 10 else None,
                fn_name="combat_cliff",
            )
        )
    # 9 runs reach primary=5 (3 enter branch dungeon_num=2), 1 reaches primary=9 tail
    for i in range(9):
        runs.append(
            _make_run(
                f"r_d5_{i}",
                200 + i,
                primary=5.0,
                steps=1800,
                dungeon_num=2 if i < 3 else 0,
                terminal="win" if i == 0 else "death",
                fn_name="deep_nav",
            )
        )
    runs.append(_make_run("r_tail", 999, primary=9.0, steps=4000, fn_name="tail_fn"))

    cliffs = compute_hazard_cliffs(runs, top_k=3)
    assert len(cliffs) == 3
    # The systemic primary=3 cliff must beat single-run primary=9 tail (1/1=1.0)
    top = cliffs[0]
    assert top.events >= 15
    assert "3" in top.bucket_label
    assert "combat_cliff" in top.format_summary()

    # Verify exact Kaplan-Meier & Nelson-Aalen math on primary=3 bucket
    p3_cliffs = [
        c
        for c in cliffs
        if c.axis == "primary_metric" and c.bucket_label == "primary=3"
    ]
    assert len(p3_cliffs) == 1
    assert p3_cliffs[0].at_risk == 35
    assert p3_cliffs[0].events == 25
    assert abs(p3_cliffs[0].hazard_rate - (25.0 / 35.0)) < 1e-3

    # TransitionDAG captures branch `:b2`, has valid outgoing probabilities, and finds bottlenecks
    dag = build_transition_dag(runs)
    assert "START" in dag.nodes
    assert "P5:b2" in dag.nodes
    assert "P3" in dag.nodes
    p3_out = [e for e in dag.edges if e.src == "P3"]
    assert abs(sum(e.prob for e in p3_out) - 1.0) < 1e-2
    assert any(e.src == "P3" and e.dst == "P4" for e in dag.bottleneck_edges)
    assert "TransitionDAG" in dag.format_summary()


def test_isolate_minimal_window_and_audit_belief_consistency_live_nle() -> None:
    """Verifies backward binary scan over step_byte_offsets and public-observation belief audit."""
    h = NetHackHarness(max_steps=80)
    try:
        st = h.reset(seed=42)
        acts = [Action.SEARCH, Action.E, Action.W, Action.N, Action.S]
        act_seq: list[str] = []
        for i in range(45):
            a = acts[i % len(acts)]
            st, done, info = h.step(a)
            act_seq.append(str(info["action_name"]))
            if done:
                break
        rec = RunRecord(
            run_id="live_42",
            policy_hash="test",
            seed=42,
            primary_metric=float(max(1, st.depth)),
            steps=int(h.step_count),
            terminal_reason="horizon",
            action_bytes=bytes(h.action_bytes),
            step_byte_offsets=pack_step_offsets(list(h.step_byte_offsets)),
            entropy_collapse_step=detect_entropy_collapse(act_seq, window=40),
        )

        # 1. Binary scan window isolation with live harness
        s0, s1 = isolate_minimal_window(rec, harness=h, window_radius=10, max_window=20)
        assert 0 <= s0 <= s1 < rec.steps
        assert (s1 - s0 + 1) <= 20

        # 2. Fast-path entropy collapse window isolation (no harness required)
        rec_ent = RunRecord(
            run_id="ent_1",
            policy_hash="test",
            seed=42,
            primary_metric=1.0,
            steps=200,
            terminal_reason="horizon",
            entropy_collapse_step=120,
        )
        es0, es1 = isolate_minimal_window(
            rec_ent, harness=None, window_radius=20, max_window=60
        )
        assert es0 == 100
        assert es1 == 159

        # 3. Belief consistency audit strictly against public observations O_{t+k}
        class _ProbedPolicy:
            def __call__(self, state: Any) -> Any:
                return Action.SEARCH

            def belief_probe(self, state: Any) -> dict[str, Any]:
                return {
                    "expected_depth": int(state.depth),
                    "expect_turn_advance": True,
                }

        audit = audit_belief_consistency(
            rec, _ProbedPolicy(), harness=h, lookahead_k=3, max_samples=6
        )
        assert audit["samples"] >= 3.0
        assert 0.0 <= audit["consistency_rate"] <= 1.0
        assert 0.0 <= audit["probe_accuracy"] <= 1.0
        assert audit["probe_accuracy"] >= 0.5
    finally:
        h.close()


def test_evalue_gate_type1_error_under_null_and_power_under_alternative() -> None:
    """
    Monte Carlo verification of Ville's inequality: Type-I error <= alpha (0.05) across
    2,000 sequential peeking trials under 3 distinct null distributions, plus high power
    on true improvements and early futility abort on regressions.
    """
    rng = np.random.default_rng(2026)
    alpha = 0.05
    n_trials = 2000
    max_n = 256

    # Null 1: Symmetric discrete depth differences (mean = 0)
    fp_sym = 0
    for _ in range(n_trials):
        deltas = rng.choice([-2.0, -1.0, 0.0, 1.0, 2.0], size=max_n)
        st, _, _, _ = evaluate_eprocess_deltas(
            deltas, alpha=alpha, beta=0.05, scale_r=5.0
        )
        if st == "PROMOTE":
            fp_sym += 1
    assert fp_sym / n_trials <= alpha + 0.005, (
        f"Symmetric null FPR too high: {fp_sym}/{n_trials}"
    )

    # Null 2: Skewed heavy-tailed zero-mean null (-1 w.p. 0.75, +3 w.p. 0.25 -> E[d] = 0)
    fp_skew = 0
    for _ in range(n_trials):
        deltas = rng.choice([-1.0, 3.0], size=max_n, p=[0.75, 0.25])
        st, _, _, _ = evaluate_eprocess_deltas(
            deltas, alpha=alpha, beta=0.05, scale_r=5.0
        )
        if st == "PROMOTE":
            fp_skew += 1
    assert fp_skew / n_trials <= alpha + 0.005, (
        f"Skewed null FPR too high: {fp_skew}/{n_trials}"
    )

    # Null 3: Tie-heavy zero-inflated null (0 w.p. 0.80, +1 w.p. 0.10, -1 w.p. 0.10)
    fp_ties = 0
    for _ in range(n_trials):
        deltas = rng.choice([-1.0, 0.0, 1.0], size=max_n, p=[0.10, 0.80, 0.10])
        st, _, _, _ = evaluate_eprocess_deltas(
            deltas, alpha=alpha, beta=0.05, scale_r=5.0
        )
        if st == "PROMOTE":
            fp_ties += 1
    assert fp_ties / n_trials <= alpha + 0.005, (
        f"Tie-heavy null FPR too high: {fp_ties}/{n_trials}"
    )

    # Alternative (true gain): high promotion power + early stopping
    tp = 0
    stop_ns: list[int] = []
    for _ in range(200):
        deltas = rng.normal(loc=0.8, scale=1.2, size=max_n)
        st, _, _, n_used = evaluate_eprocess_deltas(
            deltas, alpha=alpha, beta=0.05, scale_r=5.0
        )
        if st == "PROMOTE":
            tp += 1
            stop_ns.append(n_used)
    assert tp / 200 >= 0.90, f"Low power on true gain: {tp}/200"
    assert float(np.mean(stop_ns)) < 120.0

    # Regression: early futility abort via symmetric reverse e-process
    futile = 0
    futile_ns: list[int] = []
    for _ in range(200):
        deltas = rng.normal(loc=-0.8, scale=1.2, size=max_n)
        st, _, _, n_used = evaluate_eprocess_deltas(
            deltas, alpha=alpha, beta=0.05, scale_r=5.0
        )
        if st == "REJECT_FUTILITY":
            futile += 1
            futile_ns.append(n_used)
    assert futile / 200 >= 0.90
    assert float(np.mean(futile_ns)) < 120.0

    # Boundary: BettingEProcess handles exact 0.0 and extreme -1.0/+1.0 safely
    ep = BettingEProcess(max_bet=0.5)
    assert ep.update(0.0) == 1.0
    assert ep.update(1.0) >= 1.0
    assert ep.update(-1.0) > 0.0

    # Default calibration (scale_r=3.0, max_bet=0.75): left-skewed null stays <= alpha
    # AND sparse early-gen wins (15/256 seeds +1..+3 depth, 0 losses) promote cleanly
    fp_left = 0
    for _ in range(n_trials):
        deltas = rng.choice([1.0, -3.0], size=max_n, p=[0.75, 0.25])
        st, _, _, _ = evaluate_eprocess_deltas(deltas, alpha=alpha, beta=0.05)
        if st == "PROMOTE":
            fp_left += 1
    assert fp_left / n_trials <= alpha + 0.005, (
        f"Left-skewed null FPR too high: {fp_left}/{n_trials}"
    )
    sparse_wins = [0.0] * 256
    for idx in range(0, 256, 17):
        sparse_wins[idx] = 1.0 if (idx % 34 == 0) else 2.0
    st_sp, w_sp, _, n_sp = evaluate_eprocess_deltas(sparse_wins, alpha=alpha, beta=0.05)
    assert st_sp == "PROMOTE"
    assert w_sp >= 20.0
    assert n_sp <= 256


def test_sequential_evalue_gate_modes_safety_and_zero_outer_leakage() -> None:
    """Verifies zero checkpoint/reference params, CAPABILITY/PURIFY/SAFETY verdicts, and live NLE pool."""
    # Invariant: zero outer-gate leakage of checkpoints or reference trajectories
    sig_params = set(inspect.signature(run_sequential_evalue_gate).parameters.keys())
    for forbidden in (
        "checkpoint",
        "checkpoints",
        "ckpt",
        "ckpt_id",
        "reference",
        "frontier",
    ):
        assert all(forbidden not in p.lower() for p in sig_params), (
            f"Outer gate signature must not accept `{forbidden}` parameters: {sig_params}"
        )

    class _StubPool:
        def __init__(self, primary_by_tag: dict[str, float], exc_tag: str = "") -> None:
            self.primary_by_tag = primary_by_tag
            self.exc_tag = exc_tag
            self.calls: list[list[int]] = []

        def evaluate(
            self,
            policy_code: str,
            seeds: list[int],
            skills: dict[str, str] | None = None,
            max_steps: int = 10_000,
            cohort_id: str = "cohort",
            store_replay_bytes: bool = False,
            allow_menu_linger: bool | None = None,
        ) -> list[RunRecord]:
            self.calls.append(list(seeds))
            tag = "cand" if "CAND" in policy_code else "inc"
            base_p = self.primary_by_tag[tag]
            is_exc = tag == self.exc_tag
            return [
                _make_run(
                    f"{cohort_id}_{s}",
                    seed=s,
                    primary=base_p + ((s % 3) - 1) * 0.1,
                    terminal="exception" if is_exc else "death",
                    exc_cnt=1 if is_exc else 0,
                )
                for s in seeds
            ]

    inc_pol = PolicySnapshot("\n".join(["# INC"] + [f"x_{i} = {i}" for i in range(40)]))
    cand_big = PolicySnapshot(
        "\n".join(["# CAND"] + [f"x_{i} = {i}" for i in range(38)])
    )
    cand_small = PolicySnapshot(
        "\n".join(["# CAND"] + [f"x_{i} = {i}" for i in range(20)])
    )

    # 1. CAPABILITY promotes strong improvement early (< max_n)
    pool_win = _StubPool({"inc": 2.0, "cand": 4.0})
    v_win = run_sequential_evalue_gate(
        cand_big,
        inc_pol,
        pool_win,  # type: ignore[arg-type]
        range(10_000, 10_300),
        mode="CAPABILITY",
        alpha=0.05,
        beta=0.05,
        batch_size=8,
        max_n=128,
        scale_r=5.0,
    )
    assert v_win.status == "PROMOTE"
    assert v_win.n_pairs < 128
    assert v_win.wealth >= 20.0

    # 2. CAPABILITY aborts early on regression via reverse e-process
    pool_lose = _StubPool({"inc": 4.0, "cand": 2.0})
    v_lose = run_sequential_evalue_gate(
        cand_big,
        inc_pol,
        pool_lose,  # type: ignore[arg-type]
        range(20_000, 20_300),
        mode="CAPABILITY",
        alpha=0.05,
        beta=0.05,
        batch_size=8,
        max_n=128,
        scale_r=5.0,
    )
    assert v_lose.status == "REJECT_FUTILITY"
    assert v_lose.n_pairs < 128
    assert v_lose.reverse_wealth >= 20.0

    # 3. SAFETY rejects immediately on candidate exception
    pool_exc = _StubPool({"inc": 2.0, "cand": 5.0}, exc_tag="cand")
    v_exc = run_sequential_evalue_gate(
        cand_big,
        inc_pol,
        pool_exc,  # type: ignore[arg-type]
        range(30_000, 30_100),
        mode="CAPABILITY",
        batch_size=4,
        max_n=32,
    )
    assert v_exc.status == "REJECT_SAFETY"
    assert v_exc.cand_exceptions >= 1

    # 4. PURIFY rejects without rollouts if LOC cut < 20%
    pool_noop = _StubPool({"inc": 3.0, "cand": 3.0})
    v_pur_loc = run_sequential_evalue_gate(
        cand_big,
        inc_pol,
        pool_noop,  # type: ignore[arg-type]
        range(40_000, 40_100),
        mode="PURIFY",
        min_purify_loc_reduction=0.20,
    )
    assert v_pur_loc.status == "REJECT_PURIFY_LOC"
    assert v_pur_loc.n_pairs == 0
    assert len(pool_noop.calls) == 0

    # 5. PURIFY promotes when LOC cut >= 20% AND non-inferiority holds
    pool_eq = _StubPool({"inc": 3.0, "cand": 3.0})
    v_pur_ok = run_sequential_evalue_gate(
        cand_small,
        inc_pol,
        pool_eq,  # type: ignore[arg-type]
        range(50_000, 50_300),
        mode="PURIFY",
        alpha=0.05,
        batch_size=16,
        max_n=256,
        scale_r=1.0,
        non_inferiority_margin=0.25,
        min_purify_loc_reduction=0.20,
    )
    assert v_pur_ok.status == "PROMOTE"
    assert v_pur_ok.wealth >= 20.0

    # 6. Live NLE smoke execution from step=0 through real PersistentEvalPool
    pol_wait = PolicySnapshot(
        "from lox.env.actions import Action\nclass Policy:\n    def step(self, s):\n        return Action.WAIT\n"
    )
    live_pool = PersistentEvalPool(workers=1, max_steps=15)
    try:
        v_live = run_sequential_evalue_gate(
            pol_wait,
            pol_wait,
            live_pool,
            range(101, 105),
            mode="CAPABILITY",
            batch_size=2,
            max_n=4,
            max_steps=15,
        )
        assert v_live.status == "REJECT_MAX_N"
        assert v_live.n_pairs == 4
        assert v_live.ties == 4
    finally:
        live_pool.close()


def test_group_sequential_t_null_validity_and_outlier_resilience() -> None:
    """
    Verifies scale-invariant Group-Sequential Paired t-Test (`gs_t`):
    - Controls Type-I error <= alpha across symmetric, right/left-skewed, and +-20 outlier nulls
    - Preserves high promotion power (> 70%) on incremental +0.25 gains & outlier-heavy regimes
    - Stops flat/weak candidates early at midcheck_n=256 and regressions via futility
    """
    rng = np.random.default_rng(2027)
    alpha = 0.10
    n_trials = 600

    for label, dist_fn in (
        ("sym", lambda n: rng.choice([-2.0, -1.0, 0.0, 1.0, 2.0], size=n)),
        ("right_skew", lambda n: rng.choice([-1.0, 3.0], size=n, p=[0.75, 0.25])),
        ("left_skew", lambda n: rng.choice([1.0, -3.0], size=n, p=[0.75, 0.25])),
        (
            "outlier_20",
            lambda n: np.where(
                rng.random(n) < 0.04,
                rng.choice([-20.0, 20.0], size=n),
                rng.normal(0.0, 2.0, size=n),
            ),
        ),
    ):
        fp = sum(
            1
            for _ in range(n_trials)
            if evaluate_group_sequential_t(
                dist_fn(512),
                alpha=alpha,
                beta=0.10,
                midcheck_n=256,
                midcheck_min_t=0.50,
            )[0]
            == "PROMOTE"
        )
        assert fp / n_trials <= alpha + 0.015, f"{label} null FPR={fp}/{n_trials}"

    # Incremental +0.25 dlvl gain promotes with strong power despite max_n=512 / midcheck=256
    tp_small = sum(
        1
        for _ in range(300)
        if evaluate_group_sequential_t(
            np.round(rng.normal(0.25, 1.9, size=512)),
            alpha=alpha,
            beta=0.10,
            midcheck_n=256,
            midcheck_min_t=0.50,
        )[0]
        == "PROMOTE"
    )
    assert tp_small / 300 >= 0.70, f"Low GS-t power on +0.25 gain: {tp_small}/300"

    # Down-the-line outlier regime: +0.50 mean gain with +-20 tail outliers keeps >= 60% power
    tp_out = sum(
        1
        for _ in range(300)
        if evaluate_group_sequential_t(
            np.where(
                rng.random(512) < 0.04,
                rng.choice([-20.0, 20.0], size=512),
                rng.normal(0.50, 2.0, size=512),
            ),
            alpha=alpha,
            beta=0.10,
            midcheck_n=256,
            midcheck_min_t=0.50,
        )[0]
        == "PROMOTE"
    )
    assert tp_out / 300 >= 0.60, f"Low GS-t power under +-20 outliers: {tp_out}/300"

    # Flat/negative candidate stops early at midcheck_n=256 instead of running all 512 pairs
    st_mid, _, _, n_mid = evaluate_group_sequential_t(
        [0.0] * 512, alpha=alpha, beta=0.10, midcheck_n=256, midcheck_min_t=0.50
    )
    assert st_mid == "REJECT_MAX_N"
    assert n_mid == 256

    # Regression aborts early with REJECT_FUTILITY
    st_fut, _, w_rev, n_fut = evaluate_group_sequential_t(
        rng.normal(-0.8, 1.2, size=512), alpha=alpha, beta=0.10, midcheck_n=256
    )
    assert st_fut == "REJECT_FUTILITY"
    assert n_fut <= 128
    assert w_rev >= 10.0


def test_bounded_branch_survival_tiebreaker() -> None:
    """
    Verifies the bounded branch/XP/score tiebreaker:
    - Bounded strictly in [0.0, 0.45] and ignores raw turns/steps (zero idle gaming)
    - Never overrides even a 1-floor depth difference
    - Breaks exact primary_metric ties cleanly inside `run_sequential_evalue_gate`
    """
    idle_run = _make_run("idle", seed=1, primary=4.0)
    idle_run.aux_metrics.update(
        {
            "turns": 9999.0,
            "dungeons_visited": 1.0,
            "xp_level": 1.0,
            "score": 0.0,
        }
    )
    assert bounded_branch_survival_score(idle_run) == 0.0

    maxed_run = _make_run("maxed", seed=1, primary=3.0)
    maxed_run.aux_metrics.update(
        {
            "dungeons_visited": 99.0,
            "xp_level": 99.0,
            "score": 9_999_999.0,
        }
    )
    assert bounded_branch_survival_score(maxed_run) == 0.45

    # Deeper depth beats extreme aux on a shallower floor
    assert paired_progress_delta(maxed_run, idle_run, use_tiebreaker=True) == (
        -1.0,
        -1.0,
    )

    # Equal depth breaks cleanly by branch/XP/score unless disabled
    rich_eq = _make_run("rich_eq", seed=1, primary=4.0)
    rich_eq.aux_metrics.update(
        {"dungeons_visited": 2.0, "xp_level": 4.0, "score": 1200.0}
    )
    raw_d, eff_d = paired_progress_delta(rich_eq, idle_run, use_tiebreaker=True)
    assert raw_d == 0.0
    assert 0.10 < eff_d <= 0.45
    assert paired_progress_delta(rich_eq, idle_run, use_tiebreaker=False) == (0.0, 0.0)

    class _TieBreakPool:
        def evaluate(
            self,
            policy_code: str,
            seeds: list[int],
            skills: dict[str, str] | None = None,
            max_steps: int = 10_000,
            cohort_id: str = "cohort",
            store_replay_bytes: bool = False,
            allow_menu_linger: bool | None = None,
        ) -> list[RunRecord]:
            is_cand = "CAND" in policy_code
            out: list[RunRecord] = []
            for s in seeds:
                rec = _make_run(f"{cohort_id}_{s}", seed=s, primary=4.0)
                rec.aux_metrics.update(
                    {
                        "dungeons_visited": 2.0 + float(s % 2),
                        "xp_level": 4.0,
                        "score": 800.0 + float(s % 50),
                    }
                    if is_cand
                    else {"dungeons_visited": 1.0, "xp_level": 2.0, "score": 150.0}
                )
                out.append(rec)
            return out

    pool = _TieBreakPool()
    inc_pol = PolicySnapshot("# INC\nx = 1\n")
    cand_pol = PolicySnapshot("# CAND\nx = 2\n")

    v_on = run_sequential_evalue_gate(
        cand_pol,
        inc_pol,
        pool,  # type: ignore[arg-type]
        range(1000, 1256),
        batch_size=16,
        max_n=128,
        use_tiebreaker=True,
    )
    assert v_on.status == "PROMOTE"
    assert v_on.ties == v_on.n_pairs
    assert v_on.mean_delta == 0.0
    assert "tiebreak" in v_on.reason

    v_off = run_sequential_evalue_gate(
        cand_pol,
        inc_pol,
        pool,  # type: ignore[arg-type]
        range(2000, 2256),
        batch_size=16,
        max_n=128,
        use_tiebreaker=False,
    )
    assert v_off.status == "REJECT_MAX_N"


def test_stratified_hazard_cliffs_purify_sloc_and_frozen_benchmark(tmp_path) -> None:
    """Verifies death_cause HazardCliff stratification, SLOC PURIFY guard, and frozen Gen-0 benchmark persistence."""
    from lox.author.roles import (
        ExecutionAuditor,
        ProactiveStrategist,
    )
    from lox.db.run_store import RunStore
    from lox.engine.archive import TemperingArchive
    from lox.engine.orchestrator import Orchestrator, OrchestratorConfig

    # 1. Stratified HazardCliffs separate different death_causes on same primary_metric=1.0
    runs = []
    for i in range(6):
        r1 = _make_run(f"k_{i}", seed=i, primary=1.0, terminal="death")
        r1.penultimate_state["death_cause"] = "Killed by a gnome king."
        runs.append(r1)
        r2 = _make_run(f"s_{i}", seed=100 + i, primary=1.0, terminal="death")
        r2.penultimate_state["death_cause"] = "Died of starvation."
        runs.append(r2)
    cliffs = compute_hazard_cliffs(runs, top_k=6, min_events=2)
    labels = [c.bucket_label for c in cliffs]
    assert any("killed_by_gnome_king" in lb for lb in labels)
    assert any("died_of_starvation" in lb for lb in labels)
    assert all(c.run_onset_steps for c in cliffs)

    # 2. PURIFY rejects comment/blank-line-only deletion that keeps SLOC above compression cut
    inc_code = "\n".join(["# comment"] * 20 + [f"x_{i} = {i}" for i in range(20)])
    cand_comment_strip = "\n".join([f"x_{i} = {i}" for i in range(20)])

    class _BenchPool:
        def evaluate(
            self,
            policy_code: str,
            seeds: list[int],
            skills: dict[str, str] | None = None,
            max_steps: int = 10_000,
            cohort_id: str = "cohort",
            store_replay_bytes: bool = False,
            allow_menu_linger: bool | None = None,
        ) -> list[RunRecord]:
            return [_make_run(f"{cohort_id}_{s}", seed=s, primary=2.0) for s in seeds]

    b_pool = _BenchPool()
    v_sloc = run_sequential_evalue_gate(
        PolicySnapshot(cand_comment_strip),
        PolicySnapshot(inc_code),
        b_pool,  # type: ignore[arg-type]
        range(1, 32),
        mode="PURIFY",
        min_purify_loc_reduction=0.20,
    )
    assert v_sloc.status == "REJECT_PURIFY_LOC"

    # 3. Frozen 16-seed benchmark tracks cold_trunk vs Gen-0 across generations cleanly
    db_path = str(tmp_path / "bench.duckdb")
    ws_dir = tmp_path / "ws"
    store = RunStore(db_path=db_path)
    init_pol = PolicySnapshot(
        "from lox.env.actions import Action\nclass Policy:\n    def step(self, s): return Action.WAIT\n"
    )
    arch = TemperingArchive(init_pol, db_path=db_path, load_existing=False)

    def _strat_llm(*_a):
        return {
            "tool_calls": [
                {
                    "id": "sc",
                    "name": "submit_contract",
                    "arguments": {
                        "strategic_brief": "no-op",
                        "target_cliff_id": "",
                        "contract_code": "def evaluate_contract(c, b): return {'passed': False, 'score': 0.0, 'details': 'noop'}",
                    },
                }
            ]
        }

    orch = Orchestrator(
        archive=arch,
        run_store=store,
        eval_pool=b_pool,  # type: ignore[arg-type]
        strategist=ProactiveStrategist(_strat_llm),
        auditor=ExecutionAuditor(lambda *a: {"content": '{"findings": []}'}),
        coder_llm_fn=lambda *a: {"content": "no change"},
        workspace_dir=ws_dir,
        config=OrchestratorConfig(
            max_inner_iters=1,
            base_seeds_n=4,
            dev_seeds_n=4,
            benchmark_seeds_n=16,
            smoke_steps=10,
        ),
    )
    summary = orch.run_generation(1)
    assert summary.gen0_benchmark_primary == 2.0
    assert summary.cold_benchmark_primary == 2.0
    assert summary.cold_vs_gen0_delta == 0.0
    assert len(store.load_cohort(cohort_id="bench_gen0", limit=32)) == 16
