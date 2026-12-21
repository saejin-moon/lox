"""Stage 1B Blind Property-Based Tests (PBT Gate) for LOX Phase 2.

Deterministic, multi-seed property-based tests derived strictly from
`SPEC_PHASE2.md`, `lox/engine/phase2_contracts.py`, and the locked `.pyi`
boundary contracts.

Seed control:
- When `LOX_PBT_SEED` is set, runs with that single integer seed.
- When unset, sweeps `DEFAULT_PBT_SEEDS = (101, 202, 303, 404, 505)`.

Import rule (Stage 1):
- `lox.engine.orchestrator`, `lox.engine.evalue_gate`, `lox.author.roles`,
  `lox.runner.pool`, `lox.lang.validate`, and `lox.lang.compiler` are imported
  lazily inside test functions/helpers so collection & static checks succeed
  independently of Stage 2 module internals.
"""

from __future__ import annotations

import inspect
import json
import math
import os
import random
import subprocess
import time
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import pytest

if TYPE_CHECKING:
    from lox.core.records import RunRecord

DEFAULT_PBT_SEEDS: tuple[int, ...] = (101, 202, 303, 404, 505)


def _get_pbt_seeds() -> list[int]:
    raw = os.environ.get("LOX_PBT_SEED")
    if raw is not None and raw.strip() != "":
        return [int(raw.strip())]
    return list(DEFAULT_PBT_SEEDS)


PBT_SEEDS: list[int] = _get_pbt_seeds()


# ---------------------------------------------------------------------------
# Pure Deterministic Test Fixtures & Synthetic Pool Oracles
# ---------------------------------------------------------------------------


def _make_synthetic_run(
    *,
    run_id: str,
    policy_hash: str,
    seed: int,
    primary_metric: float,
    steps: int = 100,
    exc_cnt: int = 0,
    ent_step: int | None = None,
    fn_name: str = "step",
) -> RunRecord:
    from lox.core.records import RunRecord, pack_step_offsets

    terminal = "exception" if exc_cnt > 0 else "death"
    return RunRecord(
        run_id=run_id,
        policy_hash=policy_hash,
        seed=int(seed),
        primary_metric=float(primary_metric),
        aux_metrics={
            "turns": float(steps),
            "score": float(round(primary_metric * 100.0, 4)),
            "policy_exceptions": float(exc_cnt),
        },
        steps=int(steps),
        terminal_reason=terminal,
        penultimate_state={
            "depth": int(max(1.0, primary_metric)),
            "dungeon_num": 0,
            "hp": 0 if exc_cnt == 0 else 12,
            "max_hp": 16,
        },
        action_hist={"WAIT": max(1, int(steps))},
        fn_call_counts={fn_name: max(1, int(steps))},
        entropy_collapse_step=ent_step,
        action_bytes=b".",
        step_byte_offsets=pack_step_offsets([0, 1]),
    )


class _DeterministicPoolBase:
    """Deterministic seed-keyed synthetic pool with zero shared mutable RNG."""

    def __init__(
        self,
        payoff_table: dict[tuple[str, int], tuple[float, int, int]],
        *,
        inc_hash: str = "",
        default_max_steps: int = 200,
    ) -> None:
        self._payoff_table = payoff_table
        self._inc_hash = inc_hash
        self.max_steps = default_max_steps
        self.evaluate_calls: int = 0
        self.evaluate_batch_calls: int = 0
        self.inc_eval_count: int = 0
        self.cand_eval_count: int = 0
        self.calls_log: list[tuple[str, str, tuple[int, ...]]] = []

    def _run_one(
        self,
        policy_code: str,
        skills: dict[str, str] | None,
        seed: int,
        policy_hash: str | None = None,
        run_id_prefix: str = "syn",
    ) -> RunRecord:
        from lox.core.records import compute_policy_hash

        p_hash = policy_hash or compute_policy_hash(policy_code, skills)
        if p_hash == self._inc_hash:
            self.inc_eval_count += 1
        else:
            self.cand_eval_count += 1
        primary, steps, exc_cnt = self._payoff_table.get(
            (p_hash, int(seed)), (1.0, 50, 0)
        )
        return _make_synthetic_run(
            run_id=f"{run_id_prefix}_{p_hash[:6]}_{seed}",
            policy_hash=p_hash,
            seed=int(seed),
            primary_metric=primary,
            steps=steps,
            exc_cnt=exc_cnt,
        )

    def evaluate(
        self,
        policy_code: str,
        seeds: list[int],
        skills: dict[str, str] | None = None,
        max_steps: int | None = None,
        cohort_id: str = "cohort",
        store_replay_bytes: bool = True,
        allow_menu_linger: bool | None = None,
        steps_per_dlvl: int | None = None,
        hard_max_steps: int | None = None,
        trace_calls: bool = True,
    ) -> list[RunRecord]:
        from lox.core.records import compute_policy_hash

        _ = (
            max_steps,
            store_replay_bytes,
            allow_menu_linger,
            steps_per_dlvl,
            hard_max_steps,
            trace_calls,
        )
        self.evaluate_calls += 1
        p_hash = compute_policy_hash(policy_code, skills)
        self.calls_log.append((cohort_id, p_hash, tuple(int(s) for s in seeds)))
        return [
            self._run_one(
                policy_code,
                skills,
                int(s),
                policy_hash=p_hash,
                run_id_prefix=cohort_id,
            )
            for s in seeds
        ]


class _DeterministicBatchPool(_DeterministicPoolBase):
    """Pool supporting `evaluate_batch` single-barrier mixed-policy dispatch."""

    def evaluate_batch(self, tasks: Sequence[dict[str, Any]]) -> list[RunRecord]:
        from lox.core.records import compute_policy_hash

        self.evaluate_batch_calls += 1
        out: list[RunRecord] = []
        for idx, task in enumerate(tasks):
            p_code = str(task.get("policy_code", ""))
            skills = task.get("skills")
            p_hash = str(
                task.get("policy_hash") or compute_policy_hash(p_code, skills)
            )
            seed = int(task["seed"])
            rid = str(task.get("run_id") or f"batch_{idx}_{seed}")
            out.append(
                self._run_one(
                    p_code,
                    skills,
                    seed,
                    policy_hash=p_hash,
                    run_id_prefix=rid,
                )
            )
        return out


class _DeterministicEvalOnlyPool(_DeterministicPoolBase):
    """Pool intentionally lacking `evaluate_batch` to test fallback compatibility."""


def _make_n_sloc_module(
    rng: random.Random,
    target_sloc: int,
    *,
    class_name: str | None = "Policy",
    helper_name: str = "helper_fn",
    include_skill_import: str | None = None,
) -> str:
    """Builds an AST-valid, sandbox-valid module with exact SLOC = `target_sloc`."""
    lines: list[str] = []
    if include_skill_import is not None:
        lines.append(f"from skills.{include_skill_import} import compute_dir")
    lines.append("from lox.env.actions import Action")

    if class_name is not None:
        lines.extend(
            [
                f"class {class_name}:",
                "    def observe_only(self, state):",
                "        _ = state",
                "    def step(self, state):",
                "        if state.waiting_for_space:",
                "            return Action.MORE",
            ]
        )
        if include_skill_import is not None:
            lines.append("        _ = compute_dir(state)")
        lines.append("        return Action.WAIT")

        # Measure current SLOC
        cur_sloc = sum(1 for ln in lines if ln.strip() and not ln.strip().startswith("#"))
        needed = max(0, target_sloc - cur_sloc)
        if needed > 0:
            lines.append(f"    def {helper_name}(self, x):")
            needed -= 1
            for i in range(max(0, needed - 1)):
                if rng.random() < 0.25:
                    lines.append("")
                if rng.random() < 0.25:
                    lines.append(f"        # synthetic comment {i}")
                lines.append(f"        x = x + {i % 7}")
            if needed >= 1:
                lines.append("        return x")
    else:
        lines.append("def compute_dir(state):")
        lines.append("    _ = state")
        cur_sloc = sum(1 for ln in lines if ln.strip() and not ln.strip().startswith("#"))
        needed = max(0, target_sloc - cur_sloc)
        if needed <= 1:
            lines.append("    return Action.WAIT")
        else:
            lines.append("    acc = 0")
            for i in range(needed - 2):
                if rng.random() < 0.25:
                    lines.append("")
                if rng.random() < 0.25:
                    lines.append(f"    # skill comment {i}")
                lines.append(f"    acc += {i % 5}")
            lines.append("    return Action.WAIT if acc >= 0 else Action.SEARCH")

    code = "\n".join(lines) + "\n"
    actual_sloc = sum(
        1 for ln in code.splitlines() if ln.strip() and not ln.strip().startswith("#")
    )
    assert actual_sloc == target_sloc, f"Expected {target_sloc} SLOC, got {actual_sloc}"
    return code


def _build_dummy_policy_with_loc(loc_count: int, tag: str) -> str:
    """Generates a valid starter-like policy with exact total line count `loc_count`."""
    base = [
        "from lox.env.actions import Action",
        "class Policy:",
        "    def step(self, state):",
        f"        # {tag}",
        "        if state.waiting_for_space:",
        "            return Action.MORE",
        "        return Action.WAIT",
    ]
    while len(base) < loc_count:
        base.append(f"# pad_{tag}_{len(base)}")
    return "\n".join(base[:loc_count]) + "\n"


def _make_strategist_llm(
    brief: str = "pbt brief",
    contract_code: str | None = None,
    cost: float = 0.0,
) -> Any:
    from lox.author.roles import DEFAULT_CAPABILITY_CONTRACT_CODE

    c_code = contract_code or DEFAULT_CAPABILITY_CONTRACT_CODE

    def _llm(
        messages: list[dict[str, Any]],
        tool_specs: list[dict[str, Any]],
        allow_tools: bool,
        agent_role: str,
    ) -> dict[str, Any]:
        _ = (messages, tool_specs, allow_tools, agent_role)
        return {
            "content": "",
            "_usage": {"prompt_tokens": 50, "completion_tokens": 20, "cost": cost},
            "tool_calls": [
                {
                    "id": "sc1",
                    "function": {
                        "name": "submit_contract",
                        "arguments": json.dumps(
                            {
                                "strategic_brief": brief,
                                "target_cliff_id": "",
                                "contract_code": c_code,
                            }
                        ),
                    },
                }
            ],
        }

    return _llm


def _make_stateless_coder_llm(
    candidate_code_fn: Any,
    *,
    cost: float = 0.0,
    observed_messages_sink: list[list[dict[str, Any]]] | None = None,
) -> Any:
    """Stateless mock coder satisfying Differential Diagnosis Gate + write_file."""

    def _llm(
        messages: list[dict[str, Any]],
        tool_specs: list[dict[str, Any]],
        allow_tools: bool,
        agent_role: str,
    ) -> dict[str, Any]:
        _ = (tool_specs, allow_tools, agent_role)
        if observed_messages_sink is not None:
            observed_messages_sink.append(list(messages))

        called_tools: set[str] = set()
        for msg in messages:
            if msg.get("role") == "tool" and msg.get("name"):
                called_tools.add(str(msg["name"]))
            for tc in msg.get("tool_calls") or ():
                fn = tc.get("function", {})
                if fn.get("name"):
                    called_tools.add(str(fn["name"]))

        if "record_hypotheses" not in called_tools:
            return {
                "content": "",
                "_usage": {"prompt_tokens": 80, "completion_tokens": 30, "cost": cost},
                "tool_calls": [
                    {
                        "id": "hyp_1",
                        "function": {
                            "name": "record_hypotheses",
                            "arguments": json.dumps(
                                {
                                    "hypotheses": [
                                        "H1: wait loop stalls progress",
                                        "H2: prompt handling blocks movement",
                                    ]
                                }
                            ),
                        },
                    },
                    {
                        "id": "slice_1",
                        "function": {
                            "name": "python_slice_logs",
                            "arguments": json.dumps({"code": "print(len(runs))"}),
                        },
                    },
                ],
            }
        if "write_file" not in called_tools:
            code_str = (
                candidate_code_fn()
                if callable(candidate_code_fn)
                else str(candidate_code_fn)
            )
            return {
                "content": "",
                "_usage": {"prompt_tokens": 80, "completion_tokens": 40, "cost": cost},
                "tool_calls": [
                    {
                        "id": "wf_1",
                        "function": {
                            "name": "write_file",
                            "arguments": json.dumps(
                                {"path": "policy.py", "content": code_str}
                            ),
                        },
                    }
                ],
            }
        return {
            "content": "Done editing.",
            "_usage": {"prompt_tokens": 30, "completion_tokens": 10, "cost": cost},
        }

    return _llm


# ---------------------------------------------------------------------------
# Property 1: Outer-Gate Incumbent Cache & Single-Barrier Exact Equivalence
# ---------------------------------------------------------------------------


@pytest.mark.unit
@pytest.mark.parametrize("pbt_seed", PBT_SEEDS)
def test_pbt_outer_gate_incumbent_cache_and_single_barrier_equivalence(
    pbt_seed: int,
) -> None:
    """SPEC_PHASE2 §3.2.1 & §4.1:
    - `run_sequential_evalue_gate` parameter list contains no checkpoint/reference/frontier leakage.
    - `incumbent_cache` + single-barrier `evaluate_batch` and fallback `evaluate`
      produce bit-identical verdicts to `incumbent_cache=None` across win-heavy,
      loss-heavy, tie-heavy, exception-injected, `gs_t`/`ons`, `CAPABILITY`/`PURIFY`.
    - Sharing `incumbent_cache` across sequential finalists cuts incumbent evals.
    """
    from lox.core.records import compute_policy_hash
    from lox.engine.evalue_gate import PolicySnapshot, run_sequential_evalue_gate
    from lox.engine.phase2_contracts import (
        GateMethod,
        GateMode,
        IncumbentCacheKey,
    )

    # Zero outer-gate leakage invariant
    sig_params = [
        p.lower() for p in inspect.signature(run_sequential_evalue_gate).parameters
    ]
    for forbidden in ("checkpoint", "ckpt", "reference", "frontier"):
        assert all(forbidden not in p for p in sig_params), (
            f"Forbidden outer-gate parameter name matching {forbidden!r}: {sig_params}"
        )

    incumbent = PolicySnapshot(policy_code=_build_dummy_policy_with_loc(50, "inc"))
    inc_hash = compute_policy_hash(incumbent.policy_code, incumbent.skills)

    # Build diverse sequential finalists covering all regimes
    finalists: list[tuple[str, PolicySnapshot]] = [
        ("win_heavy", PolicySnapshot(policy_code=_build_dummy_policy_with_loc(32, "win"))),
        ("loss_heavy", PolicySnapshot(policy_code=_build_dummy_policy_with_loc(34, "loss"))),
        ("tie_heavy", PolicySnapshot(policy_code=_build_dummy_policy_with_loc(36, "tie"))),
        ("exc_injected", PolicySnapshot(policy_code=_build_dummy_policy_with_loc(38, "exc"))),
        ("purify_small", PolicySnapshot(policy_code=_build_dummy_policy_with_loc(30, "psmall"))),
        ("purify_bloated", PolicySnapshot(policy_code=_build_dummy_policy_with_loc(48, "pbloat"))),
    ]

    seeds = [pbt_seed * 100_000 + i for i in range(96)]

    # Precompute pure deterministic payoff table from an isolated RNG
    payoff_rng = random.Random(pbt_seed ^ 0x9E3779B9)
    payoff_table: dict[tuple[str, int], tuple[float, int, int]] = {}
    for s in seeds:
        inc_p = round(payoff_rng.uniform(1.0, 4.0), 3)
        inc_steps = payoff_rng.randint(40, 150)
        payoff_table[(inc_hash, s)] = (inc_p, inc_steps, 0)

        for label, snap in finalists:
            ch = compute_policy_hash(snap.policy_code, snap.skills)
            if label == "win_heavy":
                delta = payoff_rng.choice([0.5, 1.0, 1.5, 0.0])
                exc = 0
            elif label == "loss_heavy":
                delta = payoff_rng.choice([-1.5, -1.0, -0.5, 0.0])
                exc = 0
            elif label == "tie_heavy":
                delta = payoff_rng.choice([0.0, 0.0, 0.0, 0.5, -0.5])
                exc = 0
            elif label == "exc_injected":
                delta = 1.0
                exc = 1 if payoff_rng.random() < 0.2 else 0
            elif label == "purify_small":
                delta = payoff_rng.choice([0.0, 0.25, -0.1])
                exc = 0
            else:
                delta = 1.0
                exc = 0
            cand_p = max(0.0, round(inc_p + delta, 3))
            cand_steps = max(10, inc_steps + payoff_rng.randint(-15, 15))
            payoff_table[(ch, s)] = (cand_p, cand_steps, exc)

    combos: list[tuple[GateMethod, GateMode]] = [
        ("ons", "CAPABILITY"),
        ("gs_t", "CAPABILITY"),
        ("ons", "PURIFY"),
        ("gs_t", "PURIFY"),
    ]

    for method, mode in combos:
        pool_uncached = _DeterministicEvalOnlyPool(
            payoff_table, inc_hash=inc_hash, default_max_steps=200
        )
        pool_batch = _DeterministicBatchPool(
            payoff_table, inc_hash=inc_hash, default_max_steps=200
        )
        pool_fallback = _DeterministicEvalOnlyPool(
            payoff_table, inc_hash=inc_hash, default_max_steps=200
        )

        cache_batch: dict[IncumbentCacheKey, RunRecord] = {}
        cache_fallback: dict[IncumbentCacheKey, RunRecord] = {}

        uncached_verdicts = []
        batch_verdicts = []
        fallback_verdicts = []

        for _label, cand_snap in finalists:
            v_unc = run_sequential_evalue_gate(
                cand_snap,
                incumbent,
                cast(Any, pool_uncached),
                iter(seeds),
                mode=mode,
                gate_method=method,
                alpha=0.10,
                beta=0.10,
                batch_size=16,
                max_n=96,
                max_steps=200,
                incumbent_cache=None,
                trace_calls=False,
            )
            v_bat = run_sequential_evalue_gate(
                cand_snap,
                incumbent,
                cast(Any, pool_batch),
                iter(seeds),
                mode=mode,
                gate_method=method,
                alpha=0.10,
                beta=0.10,
                batch_size=16,
                max_n=96,
                max_steps=200,
                incumbent_cache=cache_batch,
                trace_calls=False,
            )
            v_fb = run_sequential_evalue_gate(
                cand_snap,
                incumbent,
                cast(Any, pool_fallback),
                iter(seeds),
                mode=mode,
                gate_method=method,
                alpha=0.10,
                beta=0.10,
                batch_size=16,
                max_n=96,
                max_steps=200,
                incumbent_cache=cache_fallback,
                trace_calls=False,
            )
            uncached_verdicts.append(v_unc)
            batch_verdicts.append(v_bat)
            fallback_verdicts.append(v_fb)

            key_tuple_unc = (
                v_unc.status,
                v_unc.wealth,
                v_unc.reverse_wealth,
                v_unc.n_pairs,
                v_unc.wins,
                v_unc.losses,
                v_unc.ties,
                v_unc.mean_delta,
                v_unc.cand_mean_primary,
                v_unc.inc_mean_primary,
                v_unc.cand_exceptions,
                v_unc.inc_exceptions,
            )
            key_tuple_bat = (
                v_bat.status,
                v_bat.wealth,
                v_bat.reverse_wealth,
                v_bat.n_pairs,
                v_bat.wins,
                v_bat.losses,
                v_bat.ties,
                v_bat.mean_delta,
                v_bat.cand_mean_primary,
                v_bat.inc_mean_primary,
                v_bat.cand_exceptions,
                v_bat.inc_exceptions,
            )
            key_tuple_fb = (
                v_fb.status,
                v_fb.wealth,
                v_fb.reverse_wealth,
                v_fb.n_pairs,
                v_fb.wins,
                v_fb.losses,
                v_fb.ties,
                v_fb.mean_delta,
                v_fb.cand_mean_primary,
                v_fb.inc_mean_primary,
                v_fb.cand_exceptions,
                v_fb.inc_exceptions,
            )
            assert key_tuple_bat == key_tuple_unc
            assert key_tuple_fb == key_tuple_unc

        # Monotonic incumbent evaluation savings across overlapping finalists
        max_pairs_seen = max((v.n_pairs for v in uncached_verdicts), default=0)
        assert pool_batch.inc_eval_count <= max_pairs_seen
        assert pool_fallback.inc_eval_count <= max_pairs_seen
        if sum(v.n_pairs for v in uncached_verdicts) > max_pairs_seen:
            assert pool_batch.inc_eval_count < pool_uncached.inc_eval_count
            assert pool_fallback.inc_eval_count < pool_uncached.inc_eval_count

        # Single-barrier batch pool must use evaluate_batch rather than double evaluate()
        if any(v.n_pairs > 0 for v in batch_verdicts):
            assert pool_batch.evaluate_batch_calls >= 1
            assert pool_batch.evaluate_calls == 0


# ---------------------------------------------------------------------------
# Property 2: Type-I Error & Supermartingale Bound
# ---------------------------------------------------------------------------


@pytest.mark.unit
@pytest.mark.parametrize("pbt_seed", PBT_SEEDS)
def test_pbt_type1_error_and_supermartingale_invariants(pbt_seed: int) -> None:
    """SPEC_PHASE2 §4.1:
    - Under symmetric zero-mean null payoffs drawn from isolated RNGs,
      `BettingEProcess`, `evaluate_eprocess_deltas`, and `evaluate_group_sequential_t`
      respect empirical Type-I error <= alpha and non-negative supermartingale invariants.
    """
    from lox.engine.evalue_gate import (
        BettingEProcess,
        evaluate_eprocess_deltas,
        evaluate_group_sequential_t,
    )

    alpha = 0.10
    n_trials = 250
    horizon = 128

    # Algebraic invariants on BettingEProcess
    proc0 = BettingEProcess(max_bet=0.5)
    assert proc0.wealth == 1.0
    for _ in range(5):
        w = proc0.update(0.0)
        assert w == 1.0
        assert math.isclose(w, math.exp(proc0.log_wealth), rel_tol=0.0, abs_tol=1e-12)
    assert proc0.steps == 5

    # Null Type-I error across stopping times (3 symmetric zero-mean distributions)
    rng_null = random.Random(pbt_seed + 1001)
    false_martingale_hits = 0
    false_eproc_promotes = 0
    false_gst_promotes = 0

    for t_idx in range(n_trials):
        dist_kind = t_idx % 3
        deltas: list[float] = []
        proc = BettingEProcess(max_bet=0.75)
        hit_threshold = False
        for _ in range(horizon):
            if dist_kind == 0:
                g = -1.0 if rng_null.random() < 0.5 else 1.0
            elif dist_kind == 1:
                g = rng_null.uniform(-1.0, 1.0)
            else:
                g = rng_null.choice([-1.0, 0.0, 0.0, 1.0])
            deltas.append(g)
            w = proc.update(g)
            assert w >= 0.0
            assert math.isfinite(w)
            if w >= 1.0 / alpha:
                hit_threshold = True

        if hit_threshold:
            false_martingale_hits += 1

        st_e, w_e, rw_e, n_e = evaluate_eprocess_deltas(
            deltas, alpha=alpha, beta=0.10, scale_r=1.0
        )
        assert w_e > 0.0 and rw_e > 0.0 and 0 <= n_e <= horizon
        if st_e == "PROMOTE":
            assert w_e >= 1.0 / alpha
            false_eproc_promotes += 1

        st_t, stat_t, p_t, n_t = evaluate_group_sequential_t(
            deltas, alpha=alpha, beta=0.10, looks=[32, 64, 128], max_n=horizon
        )
        assert math.isfinite(stat_t) and math.isfinite(p_t) and 0 <= n_t <= horizon
        assert st_t in ("PROMOTE", "REJECT_FUTILITY", "REJECT_MAX_N")
        if st_t == "PROMOTE":
            false_gst_promotes += 1

    assert (false_martingale_hits / n_trials) <= alpha
    assert (false_eproc_promotes / n_trials) <= alpha
    assert (false_gst_promotes / n_trials) <= alpha

    # Alternative power & negative rejection consistency
    rng_alt = random.Random(pbt_seed + 2002)
    pos_deltas = [0.6 + rng_alt.uniform(-0.2, 0.2) for _ in range(256)]
    neg_deltas = [-0.6 + rng_alt.uniform(-0.2, 0.2) for _ in range(256)]

    st_pos_e, _, _, _ = evaluate_eprocess_deltas(pos_deltas, alpha=0.10, beta=0.10)
    st_pos_t, _, _, _ = evaluate_group_sequential_t(pos_deltas, alpha=0.10, beta=0.10)
    assert st_pos_e == "PROMOTE"
    assert st_pos_t == "PROMOTE"

    st_neg_e, _, _, _ = evaluate_eprocess_deltas(neg_deltas, alpha=0.10, beta=0.10)
    st_neg_t, _, _, _ = evaluate_group_sequential_t(neg_deltas, alpha=0.10, beta=0.10)
    assert st_neg_e != "PROMOTE"
    assert st_neg_t != "PROMOTE"


# ---------------------------------------------------------------------------
# Property 3: `trace_calls=False` Equivalence & Watchdogs
# ---------------------------------------------------------------------------


@pytest.mark.gym
@pytest.mark.integration
@pytest.mark.parametrize("pbt_seed", PBT_SEEDS)
def test_pbt_trace_calls_false_equivalence_and_watchdogs(pbt_seed: int) -> None:
    """SPEC_PHASE2 §3.2.3 & §4.2:
    - `compile_policy_package(..., trace_calls=False)` and
      `PersistentEvalPool.evaluate(..., trace_calls=False)` produce bit-identical
      rollout outputs vs `trace_calls=True` for starter and multi-module policies.
    - `trace_calls=False` still enforces `PolicyLoopError` and exception counters.
    """
    from lox.env.harness import NetHackHarness
    from lox.lang.compiler import compile_policy_package, reseed_episode_rng
    from lox.lang.instrument import PolicyLoopError
    from lox.lang.starter import build_clean_option_a_starter
    from lox.runner.pool import PersistentEvalPool

    rng = random.Random(pbt_seed + 3003)
    starter_code, starter_skills = build_clean_option_a_starter()

    # Build randomized multi-module skill package with loops, observe_only & generator
    action_cycle = [
        "Action.WAIT",
        "Action.SEARCH",
        "Action.MOVE_E",
        "Action.MOVE_W",
    ]
    rng.shuffle(action_cycle)
    skill_code = f"""
from lox.env.actions import Action, key

def handle_prompts(state):
    if state.waiting_for_space:
        return Action.MORE
    if state.in_menu or state.in_text_prompt or state.in_getobj_prompt or state.in_getdir_prompt:
        return Action.ESC
    if state.in_yn_prompt:
        return key("n")
    return None

def choose_fallback(step_idx):
    opts = [{", ".join(action_cycle)}]
    acc = 0
    for i in range(4):
        acc += i
    return opts[(step_idx + acc) % len(opts)]
"""
    multi_policy_code = """
from skills.nav import choose_fallback, handle_prompts

class Policy:
    def __init__(self):
        self.seen = 0

    def observe_only(self, state):
        _ = state.step_count
        self.seen += 1

    def run(self, state):
        while True:
            p_act = handle_prompts(state)
            if p_act is not None:
                state = yield p_act
                continue
            act = choose_fallback(state.step_count)
            state = yield act
"""
    multi_skills = {"nav.py": skill_code}

    # 1. Direct NetHackHarness equivalence for starter + multi-module
    ep_seed = pbt_seed * 17 + 3
    for p_code, p_skills in (
        (starter_code, starter_skills),
        (multi_policy_code, multi_skills),
    ):
        c_true = compile_policy_package(p_code, skills=p_skills, trace_calls=True)
        c_false = compile_policy_package(p_code, skills=p_skills, trace_calls=False)

        def _rollout_direct(compiled: Any, s: int) -> tuple[bytes, int, bool, int]:
            reseed_episode_rng(s)
            harness = NetHackHarness(max_steps=50, allow_menu_linger=True)
            try:
                state = harness.reset(seed=s)
                runner = compiled.create_runner()
                while not harness.done and harness.step_count < 50:
                    act, _ = runner.next_action(state)
                    state, _, _ = harness.step(act)
                return (
                    bytes(harness.action_bytes),
                    int(harness.step_count),
                    bool(harness.done),
                    int(runner.policy_exceptions),
                )
            finally:
                harness.close()

        res_true = _rollout_direct(c_true, ep_seed)
        res_false = _rollout_direct(c_false, ep_seed)
        assert res_false == res_true

    # 2. PersistentEvalPool equivalence (workers=2 tests IPC replay compression parity too)
    pool_seeds = [pbt_seed * 17 + 3, pbt_seed * 17 + 9]
    pool = PersistentEvalPool(workers=2, max_steps=50)
    try:
        for idx, (p_code, p_skills) in enumerate(
            ((starter_code, starter_skills), (multi_policy_code, multi_skills))
        ):
            runs_true = pool.evaluate(
                p_code,
                pool_seeds,
                skills=p_skills,
                max_steps=50,
                cohort_id=f"tc_t_{idx}",
                store_replay_bytes=True,
                trace_calls=True,
            )
            runs_false = pool.evaluate(
                p_code,
                pool_seeds,
                skills=p_skills,
                max_steps=50,
                cohort_id=f"tc_f_{idx}",
                store_replay_bytes=True,
                trace_calls=False,
            )
            by_seed_t = {r.seed: r for r in runs_true}
            by_seed_f = {r.seed: r for r in runs_false}
            assert set(by_seed_t.keys()) == set(pool_seeds)
            assert set(by_seed_f.keys()) == set(pool_seeds)
            for s in pool_seeds:
                rt = by_seed_t[s]
                rf = by_seed_f[s]
                assert rf.primary_metric == rt.primary_metric
                assert rf.aux_metrics == rt.aux_metrics
                assert rf.steps == rt.steps
                assert rf.terminal_reason == rt.terminal_reason
                assert rf.action_bytes == rt.action_bytes
                assert rf.step_byte_offsets == rt.step_byte_offsets
    finally:
        pool.close()

    # 3. Watchdog & exception capture under trace_calls=False
    loop_code = """
from lox.env.actions import Action
class Policy:
    def run(self, state):
        while True:
            x = 1 + 1
        yield Action.WAIT
"""
    exc_code = """
from lox.env.actions import Action
class Policy:
    def step(self, state):
        _ = 1 // 0
        return Action.WAIT
"""
    h = NetHackHarness(max_steps=10, allow_menu_linger=True)
    try:
        st = h.reset(seed=ep_seed)
        c_loop = compile_policy_package(loop_code, max_loop_ticks=40, trace_calls=False)
        r_loop = c_loop.create_runner()
        with pytest.raises(PolicyLoopError):
            r_loop.next_action(st)

        c_exc = compile_policy_package(exc_code, trace_calls=False)
        r_exc = c_exc.create_runner()
        _act, _ = r_exc.next_action(st)
        assert r_exc.policy_exceptions >= 1
    finally:
        h.close()


# ---------------------------------------------------------------------------
# Property 4: Modularity SLOC Cap & Subprocess-Free `validate_file_fast`
# ---------------------------------------------------------------------------


@pytest.mark.gym
@pytest.mark.integration
@pytest.mark.parametrize("pbt_seed", PBT_SEEDS)
def test_pbt_modularity_sloc_cap_and_fast_validation_subprocess_free(
    pbt_seed: int,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """SPEC_PHASE2 §3.1 & §4.3:
    - `check_workspace_modularity` enforces per-file SLOC caps iff
      `total_workspace_sloc > activation_threshold_sloc`.
    - `validate_workspace` rejects over-cap single-file > 300 SLOC and accepts
      modular multi-file splits > 300 total SLOC when each file <= 300 SLOC.
    - `validate_file_fast` executes 0 subprocess calls.
    """
    from lox.lang.validate import (
        check_workspace_modularity,
        close_smoke_harness_cache,
        validate_file_fast,
        validate_workspace,
    )

    rng = random.Random(pbt_seed + 4004)
    max_p = 300
    max_s = 300
    thresh = 300

    # 1. Randomized single-file and multi-file SLOC sweep (50..450 SLOC)
    for trial in range(18):
        p_sloc = rng.randint(50, 450)
        use_skill = (trial % 2 == 1)
        if use_skill:
            s_sloc = rng.randint(50, 400)
            skill_src = _make_n_sloc_module(rng, s_sloc, class_name=None)
            pol_src = _make_n_sloc_module(
                rng, p_sloc, class_name="Policy", include_skill_import="mod_a"
            )
            skills: dict[str, str] = {"mod_a.py": skill_src}
            total_sloc = p_sloc + s_sloc
            expected_violation = total_sloc > thresh and (
                p_sloc > max_p or s_sloc > max_s
            )
        else:
            pol_src = _make_n_sloc_module(rng, p_sloc, class_name="Policy")
            skills = {}
            total_sloc = p_sloc
            expected_violation = total_sloc > thresh and (p_sloc > max_p)

        errs = check_workspace_modularity(
            pol_src,
            skills,
            max_policy_sloc=max_p,
            max_skill_sloc=max_s,
            activation_threshold_sloc=thresh,
        )
        if expected_violation:
            assert len(errs) >= 1
        else:
            assert errs == []

    # 2. Full `validate_workspace` enforcement + cached smoke harness + `validate_file_fast`
    try:
        # Case A: Over-cap single-file (e.g., 325 SLOC) -> rejected with Modularity errors
        ws_over = tmp_path / "ws_over"
        ws_over.mkdir(parents=True, exist_ok=True)
        over_code = _make_n_sloc_module(rng, 325, class_name="Policy")
        (ws_over / "policy.py").write_text(over_code, encoding="utf-8")

        res_over = validate_workspace(
            ws_over,
            smoke_seed=1,
            smoke_steps=20,
            max_policy_sloc=max_p,
            max_skill_sloc=max_s,
            enforce_modularity=True,
        )
        assert res_over.ok is False
        assert len(res_over.modularity_errors) >= 1
        assert "Modularity errors:" in res_over.format_summary()

        # Disabling enforce_modularity clears modularity rejection
        res_unforced = validate_workspace(
            ws_over,
            smoke_seed=1,
            smoke_steps=20,
            max_policy_sloc=max_p,
            max_skill_sloc=max_s,
            enforce_modularity=False,
        )
        assert res_unforced.modularity_errors == []
        assert res_unforced.ok is True

        # Case B: Modular >300 total SLOC (180 + 180 = 360) with each <= 300 -> accepted
        ws_mod = tmp_path / "ws_mod"
        (ws_mod / "skills").mkdir(parents=True, exist_ok=True)
        mod_skill = _make_n_sloc_module(rng, 180, class_name=None)
        mod_policy = _make_n_sloc_module(
            rng, 180, class_name="Policy", include_skill_import="mod_a"
        )
        (ws_mod / "skills" / "mod_a.py").write_text(mod_skill, encoding="utf-8")
        (ws_mod / "policy.py").write_text(mod_policy, encoding="utf-8")

        res_mod = validate_workspace(
            ws_mod,
            smoke_seed=1,
            smoke_steps=20,
            max_policy_sloc=max_p,
            max_skill_sloc=max_s,
            enforce_modularity=True,
        )
        assert res_mod.modularity_errors == []
        assert res_mod.ok is True

        # 3. `validate_file_fast` MUST perform 0 subprocess calls
        def _forbid_subprocess(*_a: Any, **_kw: Any) -> Any:
            raise AssertionError("Subprocess call is forbidden inside validate_file_fast")

        monkeypatch.setattr(subprocess, "run", _forbid_subprocess)
        monkeypatch.setattr(subprocess, "Popen", _forbid_subprocess)

        v_ok = validate_file_fast(ws_mod, "policy.py")
        assert v_ok.ok is True
        v_skill_ok = validate_file_fast(ws_mod, "skills/mod_a.py")
        assert v_skill_ok.ok is True

        # Catch syntax/sandbox error in-process without subprocesses
        (ws_mod / "skills" / "bad.py").write_text(
            "def f():\n    eval('1+1')\n", encoding="utf-8"
        )
        v_bad = validate_file_fast(ws_mod, "skills/bad.py")
        assert v_bad.ok is False
        assert len(v_bad.sandbox_errors) >= 1
    finally:
        close_smoke_harness_cache()


# ---------------------------------------------------------------------------
# Property 5: Seed-Split Disjointness, Tier-1 Pilot Abort & Auditor Gating
# ---------------------------------------------------------------------------


@pytest.mark.integration
@pytest.mark.parametrize("pbt_seed", PBT_SEEDS)
def test_pbt_seed_split_disjointness_and_multi_fidelity_abort(
    pbt_seed: int,
    tmp_path: Path,
) -> None:
    """SPEC_PHASE2 §3.2.2, §3.2.6 & §4.4:
    - `split_diag_and_blind_seeds` preserves partition disjointness, union, and
      `MIN_DEV_SEEDS_FOR_SPLIT = 12` threshold.
    - Tier-1 pilot exception aborts immediately with 0 Tier-2 or blind calls.
    - `ExecutionAuditor.should_audit` skips clean passes unless `always_audit_passes=True`.
    """
    from lox.author.roles import ContractScore, ExecutionAuditor, ProactiveStrategist
    from lox.core.records import compute_policy_hash
    from lox.db.run_store import RunStore
    from lox.engine.archive import TemperingArchive
    from lox.engine.evalue_gate import PolicySnapshot
    from lox.engine.orchestrator import (
        Orchestrator,
        OrchestratorConfig,
        materialize_policy,
        split_diag_and_blind_seeds,
    )
    from lox.engine.phase2_contracts import MIN_DEV_SEEDS_FOR_SPLIT
    from lox.lang.starter import build_clean_option_a_starter

    rng = random.Random(pbt_seed + 5005)

    # 1. Seed-split disjointness & order preservation sweep (1..128)
    for _ in range(30):
        n_dev = rng.randint(1, 128)
        base_offset = rng.randint(1, 10_000)
        seeds = [base_offset + i * 3 for i in range(n_dev)]
        blind_n = rng.choice([0, 1, 4, 16, 32, n_dev, n_dev + 5])

        diag_s, blind_s = split_diag_and_blind_seeds(seeds, blind_n=blind_n)
        assert set(diag_s).isdisjoint(set(blind_s))
        assert set(diag_s) | set(blind_s) == set(seeds)
        assert len(diag_s) + len(blind_s) == len(seeds)

        # Relative order preserved
        pos_map = {s: idx for idx, s in enumerate(seeds)}
        assert [pos_map[s] for s in diag_s] == sorted(pos_map[s] for s in diag_s)
        assert [pos_map[s] for s in blind_s] == sorted(pos_map[s] for s in blind_s)

        if n_dev < MIN_DEV_SEEDS_FOR_SPLIT or blind_n <= 0:
            assert blind_s == []
            assert diag_s == seeds
        else:
            assert len(diag_s) >= 1
            assert len(blind_s) >= 1

    # 2. Tier-1 pilot abort guarantees 0 Tier-2 or blind calls
    db_path = str(tmp_path / "pilot_abort.duckdb")
    ws_dir = tmp_path / "ws_pilot"
    starter_code, starter_skills = build_clean_option_a_starter()
    base_snap = PolicySnapshot(policy_code=starter_code, skills=starter_skills)
    base_hash = compute_policy_hash(base_snap.policy_code, base_snap.skills)
    materialize_policy(base_snap, ws_dir)

    cand_code = starter_code + "\n# pilot_exc_candidate\n"
    cand_hash = compute_policy_hash(cand_code, starter_skills)

    pilot_payoffs: dict[tuple[str, int], tuple[float, int, int]] = {}

    class _PilotSpyPool(_DeterministicEvalOnlyPool):
        def _run_one(
            self,
            policy_code: str,
            skills: dict[str, str] | None,
            seed: int,
            policy_hash: str | None = None,
            run_id_prefix: str = "syn",
        ) -> RunRecord:
            p_hash = policy_hash or compute_policy_hash(policy_code, skills)
            if p_hash == cand_hash:
                return _make_synthetic_run(
                    run_id=f"{run_id_prefix}_{p_hash[:6]}_{seed}",
                    policy_hash=p_hash,
                    seed=int(seed),
                    primary_metric=0.5,
                    steps=25,
                    exc_cnt=1,
                )
            return _make_synthetic_run(
                run_id=f"{run_id_prefix}_{p_hash[:6]}_{seed}",
                policy_hash=p_hash,
                seed=int(seed),
                primary_metric=1.0,
                steps=50,
                exc_cnt=0,
            )

    spy_pool = _PilotSpyPool(pilot_payoffs, inc_hash=base_hash)
    store = RunStore(db_path=db_path)
    arch = TemperingArchive(base_snap, db_path=db_path)

    orch = Orchestrator(
        archive=arch,
        run_store=store,
        eval_pool=cast(Any, spy_pool),
        strategist=ProactiveStrategist(_make_strategist_llm()),
        auditor=ExecutionAuditor(lambda *a: {"content": '{"findings": []}'}),
        coder_llm_fn=_make_stateless_coder_llm(cand_code),
        workspace_dir=ws_dir,
        config=OrchestratorConfig(
            max_inner_iters=1,
            coder_max_turns_per_step=4,
            base_seeds_n=24,
            dev_seeds_n=24,
            pilot_seeds_n=6,
            blind_verify_seeds_n=6,
            evalue_batch_size=8,
            evalue_max_n=16,
            smoke_steps=15,
            enable_regression_floor=False,
            pre_gate_probe_ckpts=0,
        ),
    )
    orch.run_generation(1)

    cand_calls = [c for c in spy_pool.calls_log if c[1] == cand_hash]
    assert len(cand_calls) == 1
    assert len(cand_calls[0][2]) == 6  # strictly pilot_seeds_n, zero Tier-2 or blind calls

    # 3. Anomaly-gated ExecutionAuditor.should_audit
    clean_base = [
        _make_synthetic_run(
            run_id=f"b_{i}", policy_hash="b", seed=i, primary_metric=1.0, steps=50
        )
        for i in range(8)
    ]
    clean_dev = [
        _make_synthetic_run(
            run_id=f"d_{i}", policy_hash="d", seed=i, primary_metric=2.0, steps=60
        )
        for i in range(8)
    ]
    pass_score = ContractScore(passed=True, score=1.0, details="ok")
    do_audit, _ = ExecutionAuditor.should_audit(
        contract_score=pass_score,
        dev_runs=clean_dev,
        base_runs=clean_base,
        purify_loc_miss=None,
        always_audit_passes=False,
    )
    assert do_audit is False

    do_audit_always, _ = ExecutionAuditor.should_audit(
        contract_score=pass_score,
        dev_runs=clean_dev,
        base_runs=clean_base,
        purify_loc_miss=None,
        always_audit_passes=True,
    )
    assert do_audit_always is True

    exc_dev = [
        _make_synthetic_run(
            run_id="d_exc",
            policy_hash="d",
            seed=1,
            primary_metric=2.0,
            steps=20,
            exc_cnt=1,
        )
    ] + clean_dev[1:]
    do_audit_exc, _ = ExecutionAuditor.should_audit(
        contract_score=pass_score,
        dev_runs=exc_dev,
        base_runs=clean_base,
        purify_loc_miss=None,
        always_audit_passes=False,
    )
    assert do_audit_exc is True


# ---------------------------------------------------------------------------
# Property 6: Blind Seed Withholding & Append-Only Regression Floor
# ---------------------------------------------------------------------------


@pytest.mark.integration
@pytest.mark.parametrize("pbt_seed", PBT_SEEDS)
def test_pbt_blind_seed_withholding_and_regression_floor_monotonicity(
    pbt_seed: int,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """SPEC_PHASE2 §3.3.1, §3.3.2 & §4.4:
    - Blind verification seeds never appear in `DiagnosticianCoderSession` prompts
      or `WorkspaceTools.cohort_runs`.
    - `locked_regression_floor.locked_scenarios` grows monotonically across
      generations (`set(before) <= set(after)`).
    """
    from lox.author.roles import ExecutionAuditor, ProactiveStrategist
    from lox.core.records import compute_policy_hash
    from lox.db.run_store import RunStore
    from lox.engine.archive import TemperingArchive
    from lox.engine.evalue_gate import PolicySnapshot
    from lox.engine.orchestrator import (
        Orchestrator,
        OrchestratorConfig,
        dev_seeds,
        materialize_policy,
        split_diag_and_blind_seeds,
    )
    from lox.env.benchmarks import nethack_scenarios
    from lox.env.benchmarks.nethack_scenarios import ALL_SCENARIOS
    from lox.lang.starter import build_clean_option_a_starter

    rng = random.Random(pbt_seed + 6006)
    db_path = str(tmp_path / "floor_mono.duckdb")
    ws_dir = tmp_path / "ws_floor"
    starter_code, starter_skills = build_clean_option_a_starter()
    base_snap = PolicySnapshot(policy_code=starter_code, skills=starter_skills)
    base_hash = compute_policy_hash(base_snap.policy_code, base_snap.skills)
    materialize_policy(base_snap, ws_dir)

    gen_counter = {"g": 0}
    coder_messages_seen: list[list[dict[str, Any]]] = []
    scenario_outcomes_by_gen: dict[int, set[str]] = {}
    for g in range(1, 5):
        k = rng.randint(1, min(4, len(ALL_SCENARIOS)))
        scenario_outcomes_by_gen[g] = set(rng.sample(list(ALL_SCENARIOS), k=k))

    def _fake_scenario_gate(
        compiled: Any,
        *,
        scenarios: Sequence[str] | None = None,
        seed: int = 42,
        max_steps: int = 120,
        role: str = "val-hum-law-fem",
        policy_code: str = "",
        skills: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        _ = (compiled, seed, max_steps, role, skills)
        p_hash = compute_policy_hash(policy_code, skills)
        target_list = list(scenarios or ALL_SCENARIOS)
        passing = scenario_outcomes_by_gen.get(gen_counter["g"], set())
        results = []
        passed_cnt = 0
        for sc in target_list:
            # Incumbent passes its random subset; candidates pass everything already locked
            ok = (sc in passing) or (p_hash != base_hash)
            if ok:
                passed_cnt += 1
            results.append(
                {
                    "scenario": sc,
                    "seed": seed,
                    "passed": ok,
                    "steps": 10,
                    "depth": 1,
                    "exceptions": 0,
                    "livelocked": False,
                    "prompt_aborts": 0,
                    "end_reason": "max_steps",
                }
            )
        return {
            "passed_count": passed_cnt,
            "total_count": len(target_list),
            "pass_rate": passed_cnt / max(1, len(target_list)),
            "exceptions": 0,
            "prompt_livelocks": 0,
            "scenario_results": results,
        }

    monkeypatch.setattr(nethack_scenarios, "run_scenario_gate", _fake_scenario_gate)

    class _ImprovementPool(_DeterministicEvalOnlyPool):
        def _run_one(
            self,
            policy_code: str,
            skills: dict[str, str] | None,
            seed: int,
            policy_hash: str | None = None,
            run_id_prefix: str = "syn",
        ) -> RunRecord:
            p_hash = policy_hash or compute_policy_hash(policy_code, skills)
            metric = 1.0 if p_hash == base_hash else 2.5
            return _make_synthetic_run(
                run_id=f"{run_id_prefix}_{p_hash[:6]}_{seed}",
                policy_hash=p_hash,
                seed=int(seed),
                primary_metric=metric,
                steps=50,
                exc_cnt=0,
            )

    pool = _ImprovementPool({}, inc_hash=base_hash)
    store = RunStore(db_path=db_path)
    arch = TemperingArchive(base_snap, db_path=db_path)

    cand_ver = {"i": 0}

    def _next_cand_code() -> str:
        cand_ver["i"] += 1
        return starter_code + f"\n# cand_v{cand_ver['i']}\n"

    orch = Orchestrator(
        archive=arch,
        run_store=store,
        eval_pool=cast(Any, pool),
        strategist=ProactiveStrategist(_make_strategist_llm()),
        auditor=ExecutionAuditor(lambda *a: {"content": '{"findings": []}'}),
        coder_llm_fn=_make_stateless_coder_llm(
            _next_cand_code, observed_messages_sink=coder_messages_seen
        ),
        workspace_dir=ws_dir,
        config=OrchestratorConfig(
            max_inner_iters=1,
            coder_max_turns_per_step=4,
            base_seeds_n=24,
            dev_seeds_n=24,
            pilot_seeds_n=6,
            blind_verify_seeds_n=6,
            evalue_batch_size=8,
            evalue_max_n=16,
            smoke_steps=15,
            enable_regression_floor=True,
            pre_gate_probe_ckpts=0,
        ),
    )

    all_blind_seeds: set[int] = set()
    for g in range(1, 5):
        gen_counter["g"] = g
        before_floor = orch.locked_regression_floor
        _, g_blind = split_diag_and_blind_seeds(dev_seeds(g, 24), blind_n=6)
        all_blind_seeds.update(g_blind)

        msg_start_idx = len(coder_messages_seen)
        orch.run_generation(g)
        after_floor = orch.locked_regression_floor

        # Monotonicity of append-only regression floor
        assert set(before_floor.locked_scenarios) <= set(after_floor.locked_scenarios)
        assert len(after_floor.locked_scenarios) >= len(before_floor.locked_scenarios)
        assert set(before_floor.pinned_ckpt_ids) <= set(after_floor.pinned_ckpt_ids)

        # Blind verification seeds must never leak into coder prompt messages
        for msg_batch in coder_messages_seen[msg_start_idx:]:
            joined = "\n".join(str(m.get("content", "")) for m in msg_batch)
            for b_seed in g_blind:
                assert f"seed={b_seed}" not in joined
                assert f"_{b_seed}" not in joined


# ---------------------------------------------------------------------------
# Property 7: Overnight Budget Caps & Per-Generation Fault Isolation
# ---------------------------------------------------------------------------


@pytest.mark.integration
@pytest.mark.parametrize("pbt_seed", PBT_SEEDS)
def test_pbt_overnight_budget_stop_and_fault_isolation(
    pbt_seed: int,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """SPEC_PHASE2 §3.4 & §4.5:
    - Reaches `max_cost_usd` or `max_wall_hours` and stops with 0 extra generations.
    - Isolates transient errors in `run_generation` during `run_campaign`,
      restoring `workspace_dir` to `cold_trunk` before the next generation.
    """
    from lox.author.roles import ExecutionAuditor, ProactiveStrategist
    from lox.core.records import compute_policy_hash
    from lox.db.run_store import RunStore
    from lox.engine.archive import TemperingArchive
    from lox.engine.evalue_gate import PolicySnapshot
    from lox.engine.orchestrator import (
        GenerationSummary,
        Orchestrator,
        OrchestratorConfig,
        materialize_policy,
    )
    from lox.engine.phase2_contracts import OvernightFaultError
    from lox.lang.starter import build_clean_option_a_starter

    rng = random.Random(pbt_seed + 7007)
    starter_code, starter_skills = build_clean_option_a_starter()
    base_snap = PolicySnapshot(policy_code=starter_code, skills=starter_skills)

    def _build_orch(subdir: str, **cfg_kwargs: Any) -> Orchestrator:
        db_p = str(tmp_path / f"{subdir}.duckdb")
        ws_p = tmp_path / f"ws_{subdir}"
        materialize_policy(base_snap, ws_p)
        pool = _DeterministicEvalOnlyPool({}, inc_hash=compute_policy_hash(starter_code))
        return Orchestrator(
            archive=TemperingArchive(base_snap, db_path=db_p),
            run_store=RunStore(db_path=db_p),
            eval_pool=cast(Any, pool),
            strategist=ProactiveStrategist(_make_strategist_llm()),
            auditor=ExecutionAuditor(lambda *a: {"content": '{"findings": []}'}),
            coder_llm_fn=_make_stateless_coder_llm(starter_code),
            workspace_dir=ws_p,
            config=OrchestratorConfig(
                max_inner_iters=1,
                coder_max_turns_per_step=3,
                base_seeds_n=4,
                dev_seeds_n=4,
                evalue_batch_size=8,
                evalue_max_n=16,
                smoke_steps=10,
                enable_regression_floor=False,
                pre_gate_probe_ckpts=0,
                gen_failure_backoff_secs=0.0,
                **cfg_kwargs,
            ),
        )

    # 1. Exact max_cost_usd budget stop with 0 extra generations
    per_gen_costs = [round(rng.uniform(0.20, 0.50), 4) for _ in range(6)]
    stop_k_cost = rng.randint(1, 4)
    cum_before = sum(per_gen_costs[: stop_k_cost - 1])
    cum_at_k = sum(per_gen_costs[:stop_k_cost])
    cost_cap = round((cum_before + cum_at_k) / 2.0, 4)
    if cost_cap <= cum_before:
        cost_cap = cum_at_k

    orch_cost = _build_orch("cost", max_cost_usd=cost_cap)
    cost_calls: list[int] = []

    def _fake_gen_cost(gen_idx: int) -> GenerationSummary:
        cost_calls.append(gen_idx)
        c = per_gen_costs[len(cost_calls) - 1]
        return GenerationSummary(
            gen_idx=gen_idx,
            mode="CAPABILITY",
            track="COLD",
            parent_hash=orch_cost.archive.cold_trunk.policy_hash,
            baseline_mean_primary=1.0,
            contract_brief="cost test",
            inner_iterations=1,
            inner_exit_reason="NO_OP",
            checkpoints_evaluated=0,
            promoted=False,
            hot_updated=False,
            cost_usd=c,
            elapsed_secs=0.1,
        )

    monkeypatch.setattr(orch_cost, "run_generation", _fake_gen_cost)
    cost_summaries = orch_cost.run_campaign(start_gen=1, num_generations=6)
    assert len(cost_summaries) == stop_k_cost
    assert len(cost_calls) == stop_k_cost

    # 2. Exact max_wall_hours budget stop with 0 extra generations
    clock = {"t": 1000.0}
    monkeypatch.setattr(time, "monotonic", lambda: clock["t"])
    per_gen_secs = [rng.uniform(600.0, 1200.0) for _ in range(6)]
    stop_k_wall = rng.randint(1, 4)
    wall_before = sum(per_gen_secs[: stop_k_wall - 1])
    wall_at_k = sum(per_gen_secs[:stop_k_wall])
    max_wall_hours = ((wall_before + wall_at_k) / 2.0) / 3600.0

    orch_wall = _build_orch("wall", max_wall_hours=max_wall_hours)
    wall_calls: list[int] = []

    def _fake_gen_wall(gen_idx: int) -> GenerationSummary:
        wall_calls.append(gen_idx)
        dur = per_gen_secs[len(wall_calls) - 1]
        clock["t"] += dur
        return GenerationSummary(
            gen_idx=gen_idx,
            mode="CAPABILITY",
            track="COLD",
            parent_hash=orch_wall.archive.cold_trunk.policy_hash,
            baseline_mean_primary=1.0,
            contract_brief="wall test",
            inner_iterations=1,
            inner_exit_reason="NO_OP",
            checkpoints_evaluated=0,
            promoted=False,
            hot_updated=False,
            cost_usd=0.0,
            elapsed_secs=dur,
        )

    monkeypatch.setattr(orch_wall, "run_generation", _fake_gen_wall)
    wall_summaries = orch_wall.run_campaign(start_gen=1, num_generations=6)
    assert len(wall_summaries) == stop_k_wall
    assert len(wall_calls) == stop_k_wall

    # 3. Transient fault isolation & byte-for-byte workspace rollback
    orch_fault = _build_orch("fault", max_consecutive_gen_failures=3)
    observed_ws_before_gen: dict[int, str] = {}

    def _faulty_gen(gen_idx: int) -> GenerationSummary:
        observed_ws_before_gen[gen_idx] = (
            orch_fault.workspace_dir / "policy.py"
        ).read_text(encoding="utf-8")
        if gen_idx == 2:
            (orch_fault.workspace_dir / "policy.py").write_text(
                "# CORRUPTED BY TRANSIENT CRASH\n", encoding="utf-8"
            )
            raise RuntimeError("transient LLM network drop")
        return GenerationSummary(
            gen_idx=gen_idx,
            mode="CAPABILITY",
            track="COLD",
            parent_hash=orch_fault.archive.cold_trunk.policy_hash,
            baseline_mean_primary=1.0,
            contract_brief="fault test",
            inner_iterations=1,
            inner_exit_reason="NO_OP",
            checkpoints_evaluated=0,
            promoted=False,
            hot_updated=False,
        )

    monkeypatch.setattr(orch_fault, "run_generation", _faulty_gen)
    fault_summaries = orch_fault.run_campaign(start_gen=1, num_generations=4)
    assert [s.gen_idx for s in fault_summaries] == [1, 2, 3, 4]
    assert fault_summaries[1].inner_exit_reason == "ABORTED:RuntimeError"
    assert fault_summaries[1].error is not None
    assert (
        observed_ws_before_gen[3] == orch_fault.archive.cold_trunk.policy_code
    )

    # 4. Fatal non-transient error restores workspace & re-raises immediately
    orch_fatal = _build_orch("fatal")

    def _fatal_gen(gen_idx: int) -> GenerationSummary:
        _ = gen_idx
        (orch_fatal.workspace_dir / "policy.py").write_text(
            "# CORRUPTED BEFORE FATAL\n", encoding="utf-8"
        )
        raise PermissionError("read-only disk")

    monkeypatch.setattr(orch_fatal, "run_generation", _fatal_gen)
    with pytest.raises(PermissionError, match="read-only disk"):
        orch_fatal.run_campaign(start_gen=1, num_generations=3)
    assert (orch_fatal.workspace_dir / "policy.py").read_text(
        encoding="utf-8"
    ) == orch_fatal.archive.cold_trunk.policy_code

    # 5. Consecutive transient failure cap halts campaign cleanly without extra generations
    orch_consec = _build_orch("consec", max_consecutive_gen_failures=2)
    consec_calls: list[int] = []

    def _always_fail_gen(gen_idx: int) -> GenerationSummary:
        consec_calls.append(gen_idx)
        raise RuntimeError(f"boom_{gen_idx}")

    monkeypatch.setattr(orch_consec, "run_generation", _always_fail_gen)
    try:
        consec_summaries = orch_consec.run_campaign(start_gen=1, num_generations=5)
        assert len(consec_summaries) == 2
    except OvernightFaultError:
        pass
    assert len(consec_calls) == 2
