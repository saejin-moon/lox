"""
Roles & Orchestrator Integration and Adversarial Tests:
- Parallel Tempering Archive (`cold_trunk`, `hot_replica`, diverse `frontier_archive`, DuckDB persistence)
- Sandboxed Acceptance Contract validation & execution (security + boundary tests)
- Mechanical Differential Diagnosis Gate in `DiagnosticianCoderSession`
- Mechanical Execution Witness Filter + Default-to-PASS / SATISFIED exit override
- `select_top_checkpoints` peak selection
- End-to-End `Orchestrator` across `CAPABILITY`, `HOT` valley survival, `PURIFY`, and live NLE (zero `ticks` writes)
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from lox.author.roles import (
    DEFAULT_CAPABILITY_CONTRACT_CODE,
    AuditFinding,
    ContractScore,
    ContractValidationError,
    DiagnosticianCoderSession,
    ExecutionAuditor,
    GenerationContract,
    InnerCheckpoint,
    ProactiveStrategist,
    execute_contract,
    filter_by_execution_witness,
    validate_contract_callable,
)
from lox.author.workspace_tools import WorkspaceTools
from lox.core.records import RunRecord, compute_policy_hash, pack_step_offsets
from lox.db.run_store import RunStore
from lox.db.schema import connect_db
from lox.engine.archive import TemperingArchive
from lox.engine.evalue_gate import EValueVerdict, PolicySnapshot
from lox.engine.orchestrator import (
    Orchestrator,
    OrchestratorConfig,
    materialize_policy,
    select_top_checkpoints,
)
from lox.runner.pool import PersistentEvalPool

POLICY_BASE = """\
from lox.env.actions import Action


class Policy:
    def step(self, state):
        if state.waiting_for_space:
            return Action.MORE
        return Action.WAIT
"""

POLICY_BETTER = """\
from lox.env.actions import Action


class Policy:
    def step(self, state):
        if state.waiting_for_space:
            return Action.MORE
        # Stronger exploration step
        return Action.EAST if (state.step_count % 2 == 0) else Action.SOUTH
"""

POLICY_BLOATED = """\
from lox.env.actions import Action


class Policy:
    def _unused_helper_a(self):
        x = 1
        y = 2
        return x + y

    def _unused_helper_b(self):
        a = 10
        b = 20
        return a + b

    def step(self, state):
        if state.waiting_for_space:
            return Action.MORE
        return Action.WAIT
"""

POLICY_PURIFIED = """\
from lox.env.actions import Action


class Policy:
    def step(self, state):
        return Action.MORE if state.waiting_for_space else Action.WAIT
"""


def _make_run(
    *,
    run_id: str,
    seed: int,
    primary_metric: float,
    steps: int = 100,
    policy_hash: str = "abc",
    terminal_reason: str = "death",
) -> RunRecord:
    return RunRecord(
        run_id=run_id,
        seed=seed,
        policy_hash=policy_hash,
        primary_metric=float(primary_metric),
        steps=int(steps),
        terminal_reason=terminal_reason,
        penultimate_state={"hp": 5, "max_hp": 14},
        action_bytes=b"." * max(1, steps),
        step_byte_offsets=pack_step_offsets(list(range(max(1, steps) + 1))),
    )


class _SyntheticEvalPool:
    """Deterministic fast pool mapping policy code tags to known primary metrics."""

    def __init__(self, score_fn: Any) -> None:
        self.score_fn = score_fn

    def evaluate(
        self,
        policy_code: str,
        seeds: list[int],
        skills: dict[str, str] | None = None,
        max_steps: int = 10_000,
        cohort_id: str = "",
        store_replay_bytes: bool = True,
    ) -> list[RunRecord]:
        _ = (max_steps, store_replay_bytes)
        p_hash = compute_policy_hash(policy_code, skills)
        out: list[RunRecord] = []
        for s in seeds:
            pm = float(self.score_fn(policy_code, int(s)))
            out.append(
                _make_run(
                    run_id=f"{cohort_id}_{s}",
                    seed=int(s),
                    primary_metric=pm,
                    steps=120,
                    policy_hash=p_hash,
                )
            )
        return out


# ---------------------------------------------------------------------------
# 1. Parallel Tempering Archive Tests
# ---------------------------------------------------------------------------


def test_tempering_archive_cold_hot_frontier_and_persistence(tmp_path: Path) -> None:
    db_path = str(tmp_path / "arch.duckdb")
    base_snap = PolicySnapshot(policy_code=POLICY_BLOATED)
    arch = TemperingArchive(
        base_snap, db_path=db_path, initial_primary=4.0, initial_p95=6.0
    )
    assert arch.cold_trunk.primary_metric == 4.0
    assert arch.hot_replica.policy_hash == arch.cold_trunk.policy_hash
    assert arch.gens_since_promotion == 0

    # Hot replica survives a valley (-25% drop) without touching cold_trunk
    hot_snap = PolicySnapshot(policy_code=POLICY_BETTER)
    hot_verdict = EValueVerdict(
        status="REJECT_FUTILITY",
        wealth=0.2,
        reverse_wealth=25.0,
        n_pairs=32,
        wins=4,
        losses=28,
        ties=0,
        mean_delta=-1.0,
        cand_mean_primary=3.0,
        inc_mean_primary=4.0,
        cand_exceptions=0,
        inc_exceptions=0,
        reason="futility",
        cand_runs=[_make_run(run_id="h1", seed=1, primary_metric=3.0)],
    )
    arch.update_hot_replica(hot_snap, hot_verdict, generation=2)
    arch.record_no_change(generation=2)
    assert arch.cold_trunk.policy_hash == compute_policy_hash(POLICY_BLOATED)
    assert arch.hot_replica.policy_hash == compute_policy_hash(POLICY_BETTER)
    assert arch.gens_since_promotion == 1

    # Diverse frontier accepts compact low-LOC policy and deep-p95 policy (cap M=5), rejects crashes
    compact_snap = PolicySnapshot(policy_code=POLICY_PURIFIED)
    compact_verdict = EValueVerdict(
        status="REJECT_MAX_N",
        wealth=1.5,
        reverse_wealth=1.2,
        n_pairs=32,
        wins=12,
        losses=14,
        ties=6,
        mean_delta=-0.2,
        cand_mean_primary=3.8,
        inc_mean_primary=4.0,
        cand_exceptions=0,
        inc_exceptions=0,
        reason="max_n",
        cand_runs=[_make_run(run_id="c1", seed=2, primary_metric=3.8)],
    )
    assert arch.maybe_insert_diverse_frontier(
        compact_snap, compact_verdict, generation=2
    )

    crash_verdict = EValueVerdict(
        status="REJECT_SAFETY",
        wealth=0.0,
        reverse_wealth=100.0,
        n_pairs=16,
        wins=0,
        losses=16,
        ties=0,
        mean_delta=-4.0,
        cand_mean_primary=0.0,
        inc_mean_primary=4.0,
        cand_exceptions=1,
        inc_exceptions=0,
        reason="safety",
    )
    assert not arch.maybe_insert_diverse_frontier(
        PolicySnapshot(policy_code="class Policy:\n    def step(self, s): return 1\n"),
        crash_verdict,
        generation=2,
    )

    # Round-trip reload from DuckDB
    reloaded = TemperingArchive(base_snap, db_path=db_path, load_existing=True)
    assert reloaded.cold_trunk.policy_hash == arch.cold_trunk.policy_hash
    assert reloaded.hot_replica.policy_hash == arch.hot_replica.policy_hash
    assert reloaded.gens_since_promotion == 1
    assert any(
        e.policy_hash == compute_policy_hash(POLICY_PURIFIED)
        for e in reloaded.frontier_archive
    )

    # Promotion updates cold_trunk, re-syncs hot_replica, resets gens_since_promotion
    win_verdict = EValueVerdict(
        status="PROMOTE",
        wealth=25.0,
        reverse_wealth=0.1,
        n_pairs=32,
        wins=30,
        losses=2,
        ties=0,
        mean_delta=2.0,
        cand_mean_primary=6.0,
        inc_mean_primary=4.0,
        cand_exceptions=0,
        inc_exceptions=0,
        reason="promoted",
        cand_runs=[_make_run(run_id="w1", seed=3, primary_metric=6.0)],
    )
    reloaded.promote_to_cold_trunk(hot_snap, win_verdict, generation=3)
    assert reloaded.cold_trunk.policy_hash == compute_policy_hash(POLICY_BETTER)
    assert reloaded.hot_replica.policy_hash == reloaded.cold_trunk.policy_hash
    assert reloaded.gens_since_promotion == 0


# ---------------------------------------------------------------------------
# 2. Sandboxed Contract Validation & Execution Tests
# ---------------------------------------------------------------------------


def test_contract_sandbox_validation_and_adversarial_escapes() -> None:
    sample = [_make_run(run_id="r1", seed=1, primary_metric=2.0)]
    ok = validate_contract_callable(DEFAULT_CAPABILITY_CONTRACT_CODE, sample)
    assert ok.passed is False
    assert ok.score == 0.0  # Exact 0.0 preserved

    # Positive improvement passes
    better = [_make_run(run_id="r2", seed=1, primary_metric=3.5)]
    scored = execute_contract(DEFAULT_CAPABILITY_CONTRACT_CODE, better, sample)
    assert scored.passed is True
    assert scored.score == pytest.approx(1.5)

    # Adversarial OS import rejected
    with pytest.raises(ContractValidationError):
        validate_contract_callable(
            "import os\ndef evaluate_contract(c, b): return {'passed': True, 'score': 1.0}",
            sample,
        )

    # Infinite loop caught by watchdog
    with pytest.raises(ContractValidationError):
        validate_contract_callable(
            "def evaluate_contract(c, b):\n    while True:\n        pass\n",
            sample,
            max_loop_ticks=500,
        )

    # Malformed return schema (bool score or NaN) rejected
    with pytest.raises(ContractValidationError):
        validate_contract_callable(
            "def evaluate_contract(c, b): return {'passed': True, 'score': float('nan')}",
            sample,
        )
    with pytest.raises(ContractValidationError):
        validate_contract_callable(
            "def evaluate_contract(c, b): return {'passed': 'yes', 'score': 1.0}",
            sample,
        )


# ---------------------------------------------------------------------------
# 3. Mechanical Execution Witness Filter Tests
# ---------------------------------------------------------------------------


def test_execution_witness_filter_strips_static_and_preserves_zero_boundaries() -> None:
    dev_runs = [
        _make_run(run_id="r0", seed=0, primary_metric=1.0, steps=50),
        _make_run(run_id="r1", seed=42, primary_metric=2.0, steps=100),
    ]
    raw = [
        # Static-only (no seed) -> stripped
        AuditFinding(
            seed=None,
            start_step=0,
            end_step=10,
            observed_behavior="Variable name could be cleaner",
            affected_run_fraction=0.50,
        ),
        # Hallucinated seed -> stripped
        AuditFinding(
            seed=999,
            start_step=0,
            end_step=10,
            observed_behavior="Stuck in corridor",
            affected_run_fraction=0.20,
        ),
        # Out-of-range step -> stripped
        AuditFinding(
            seed=0,
            start_step=10,
            end_step=50,  # >= run.steps (50)
            observed_behavior="Out of bounds",
            affected_run_fraction=0.20,
        ),
        # Below 5% incidence -> stripped
        AuditFinding(
            seed=42,
            start_step=10,
            end_step=20,
            observed_behavior="Rare edge case",
            affected_run_fraction=0.049,
        ),
        # Valid boundary case: seed == 0, start_step == 0, exact 0.05 fraction -> KEPT
        AuditFinding(
            seed=0,
            start_step=0,
            end_step=49,
            observed_behavior="Repeatedly bumps closed door at (5,10)",
            affected_run_fraction=0.05,
        ),
    ]
    verified = filter_by_execution_witness(raw, dev_runs, min_frac=0.05)
    assert len(verified) == 1
    assert verified[0].seed == 0
    assert verified[0].start_step == 0
    assert verified[0].end_step == 49


# ---------------------------------------------------------------------------
# 4. Mechanical Differential Diagnosis Gate Tests
# ---------------------------------------------------------------------------


def test_coder_differential_diagnosis_gate_blocks_premature_edits(
    tmp_path: Path,
) -> None:
    db_path = str(tmp_path / "gate.duckdb")
    ws_dir = tmp_path / "ws"
    materialize_policy(PolicySnapshot(policy_code=POLICY_BASE), ws_dir)
    store = RunStore(db_path=db_path)
    base_runs = [_make_run(run_id="b1", seed=1, primary_metric=1.0, steps=60)]
    tools = WorkspaceTools(
        workspace_dir=ws_dir,
        run_store=store,
        cohort_runs=base_runs,
        smoke_steps=20,
        auto_validate=True,
    )

    turn_counter = {"n": 0}
    observed_tool_replies: list[str] = []

    def fake_coder_llm(
        messages: list[dict[str, Any]],
        tool_specs: list[dict[str, Any]],
        allow_tools: bool,
        agent_role: str,
    ) -> dict[str, Any]:

        _ = (tool_specs, allow_tools, agent_role)
        # Capture any tool responses from previous turn
        for m in messages:
            if m.get("role") == "tool":
                observed_tool_replies.append(str(m.get("content") or ""))
        turn_counter["n"] += 1
        t = turn_counter["n"]
        if t == 1:
            # Premature edit BEFORE hypotheses/evidence -> must be blocked!
            return {
                "content": "",
                "tool_calls": [
                    {
                        "id": "tc1",
                        "function": {
                            "name": "write_file",
                            "arguments": json.dumps(
                                {"path": "policy.py", "content": POLICY_BETTER}
                            ),
                        },
                    }
                ],
            }
        if t == 2:
            # Only 1 hypothesis -> must be rejected!
            return {
                "content": "",
                "tool_calls": [
                    {
                        "id": "tc2",
                        "function": {
                            "name": "record_hypotheses",
                            "arguments": json.dumps({"hypotheses": ["Only one"]}),
                        },
                    }
                ],
            }
        if t == 3:
            # Proper >= 2 hypotheses + evidence tool
            return {
                "content": "",
                "tool_calls": [
                    {
                        "id": "tc3",
                        "function": {
                            "name": "record_hypotheses",
                            "arguments": json.dumps(
                                {
                                    "hypotheses": [
                                        "H1: WAIT loop never explores",
                                        "H2: Prompt handling fails",
                                    ]
                                }
                            ),
                        },
                    },
                    {
                        "id": "tc4",
                        "function": {
                            "name": "python_slice_logs",
                            "arguments": json.dumps(
                                {"code": "print(len(runs), runs[0]['primary_metric'])"}
                            ),
                        },
                    },
                ],
            }
        if t == 4:
            # Now write_file MUST succeed!
            return {
                "content": "",
                "tool_calls": [
                    {
                        "id": "tc5",
                        "function": {
                            "name": "write_file",
                            "arguments": json.dumps(
                                {"path": "policy.py", "content": POLICY_BETTER}
                            ),
                        },
                    }
                ],
            }
        return {"content": "Implemented exploration step."}

    contract = GenerationContract(
        strategic_brief="Replace WAIT with movement.",
        target_cliff_id="c1",
        contract_code=DEFAULT_CAPABILITY_CONTRACT_CODE,
    )
    session = DiagnosticianCoderSession(contract, base_runs, fake_coder_llm)
    summary = session.step(audit_findings=[], tools=tools)

    assert any(
        "DIFFERENTIAL_DIAGNOSIS_GATE_BLOCKED" in r for r in observed_tool_replies
    )
    assert any("requires >= 2 distinct hypotheses" in r for r in observed_tool_replies)
    assert summary.workspace_changed is True
    assert len(summary.hypotheses_recorded) == 2
    assert "python_slice_logs" in summary.evidence_tools_used
    assert "Action.EAST" in (ws_dir / "policy.py").read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# 5. Peak Checkpoint Selection Tests
# ---------------------------------------------------------------------------


def test_select_top_checkpoints_picks_peak_not_just_final() -> None:
    c1 = InnerCheckpoint(
        iteration=1,
        policy=PolicySnapshot(policy_code=POLICY_BASE),
        policy_hash="h1",
        dev_runs=[],
        contract_score=ContractScore(passed=True, score=0.9, details="best contract"),
        mean_primary=3.0,
    )
    c2 = InnerCheckpoint(
        iteration=2,
        policy=PolicySnapshot(policy_code=POLICY_BETTER),
        policy_hash="h2",
        dev_runs=[],
        contract_score=ContractScore(
            passed=False, score=0.4, details="highest primary"
        ),
        mean_primary=5.5,
    )
    c3 = InnerCheckpoint(
        iteration=3,
        policy=PolicySnapshot(policy_code=POLICY_PURIFIED),
        policy_hash="h3",
        dev_runs=[],
        contract_score=ContractScore(
            passed=False, score=-1.0, details="regressed final"
        ),
        mean_primary=1.0,
    )
    top = select_top_checkpoints([c1, c2, c3], k=2)
    # Without baseline_mean, failing checkpoints (c2, c3) are strictly excluded
    assert [c.policy_hash for c in top] == ["h1"]

    # With baseline_mean in CAPABILITY mode, a strictly improved, exception-free
    # checkpoint (c2: 5.5 > 1.4 + 0.05) bypasses an overly strict custom contract,
    # while regressed c3 (1.0) and exception-bearing checkpoints remain blocked.
    c4_exc = InnerCheckpoint(
        iteration=4,
        policy=PolicySnapshot(policy_code=POLICY_BETTER),
        policy_hash="h4",
        dev_runs=[
            _make_run(
                run_id="exc_bypass",
                seed=1,
                primary_metric=6.0,
                steps=20,
                terminal_reason="exception",
            )
        ],
        contract_score=ContractScore(passed=False, score=0.5, details="has exc"),
        mean_primary=6.0,
    )
    top_bypass = select_top_checkpoints([c1, c2, c3, c4_exc], k=2, baseline_mean=1.4)
    assert [c.policy_hash for c in top_bypass] == ["h1", "h2"]


# ---------------------------------------------------------------------------
# 6. End-to-End Orchestrator: CAPABILITY, HOT Valley, PURIFY
# ---------------------------------------------------------------------------


def test_orchestrator_capability_hot_valley_and_purify(tmp_path: Path) -> None:
    db_path = str(tmp_path / "orch.duckdb")
    ws_dir = tmp_path / "ws"
    store = RunStore(db_path=db_path)

    # Score policies deterministically by marker
    def score_fn(code: str, seed: int) -> float:
        jitter = (seed % 5) * 0.05
        if "HOT_VALLEY_MARKER" in code:
            return (
                2.8 + jitter
            )  # -30% valley from 4.0 -> survives HOT (-50% floor = -2.0)
        if "Action.EAST" in code:
            return 6.0 + jitter  # +2.0 clear promotion winner
        return 4.0 + jitter  # Baseline & Purified (non-inferior)

    pool = _SyntheticEvalPool(score_fn)
    arch = TemperingArchive(
        PolicySnapshot(policy_code=POLICY_BLOATED),
        db_path=db_path,
        initial_primary=4.0,
    )

    def strategist_llm(
        messages: list[dict[str, Any]],
        tool_specs: list[dict[str, Any]],
        allow_tools: bool,
        agent_role: str,
    ) -> dict[str, Any]:
        from lox.author.roles import DEFAULT_PURIFY_CONTRACT_CODE

        _ = (tool_specs, allow_tools, agent_role)
        joined = "\n".join(str(m.get("content") or "") for m in messages)
        c_code = (
            DEFAULT_PURIFY_CONTRACT_CODE
            if "Mode: `PURIFY`" in joined
            else DEFAULT_CAPABILITY_CONTRACT_CODE
        )
        return {
            "content": json.dumps(
                {
                    "strategic_brief": "Target structural improvement.",
                    "target_cliff_id": "cliff_1",
                    "contract_code": c_code,
                }
            )
        }

    # Auditor returns ONLY a static-only complaint (seed=None) -> must be stripped -> SATISFIED!
    def auditor_llm(
        messages: list[dict[str, Any]],
        tool_specs: list[dict[str, Any]],
        allow_tools: bool,
        agent_role: str,
    ) -> dict[str, Any]:
        _ = (messages, tool_specs, allow_tools, agent_role)
        return {
            "content": json.dumps(
                {
                    "findings": [
                        {
                            "seed": None,
                            "start_step": 0,
                            "end_step": 5,
                            "observed_behavior": "Static style nit",
                            "affected_run_fraction": 0.9,
                        }
                    ]
                }
            )
        }

    target_policy_box = {"code": POLICY_BETTER}

    def make_coder_llm() -> Any:
        state = {"step": 0}

        def _llm(
            messages: list[dict[str, Any]],
            tool_specs: list[dict[str, Any]],
            allow_tools: bool,
            agent_role: str,
        ) -> dict[str, Any]:
            _ = (messages, tool_specs, allow_tools, agent_role)
            state["step"] += 1
            s = state["step"]
            if s == 1:
                return {
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "h",
                            "function": {
                                "name": "record_hypotheses",
                                "arguments": json.dumps(
                                    {
                                        "hypotheses": [
                                            "H1: static wait",
                                            "H2: menu stall",
                                        ]
                                    }
                                ),
                            },
                        },
                        {
                            "id": "e",
                            "function": {
                                "name": "python_slice_logs",
                                "arguments": json.dumps({"code": "print(len(runs))"}),
                            },
                        },
                    ],
                }
            if s == 2:
                return {
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "w",
                            "function": {
                                "name": "write_file",
                                "arguments": json.dumps(
                                    {
                                        "path": "policy.py",
                                        "content": target_policy_box["code"],
                                    }
                                ),
                            },
                        }
                    ],
                }
            return {"content": "Done editing."}

        return _llm

    cfg = OrchestratorConfig(
        max_inner_iters=2,
        base_seeds_n=8,
        dev_seeds_n=8,
        max_steps=200,
        evalue_batch_size=16,
        evalue_max_n=32,
        smoke_steps=20,
    )

    # --- Case A: Gen 1 CAPABILITY promotion + SATISFIED mechanical exit ---
    orch = Orchestrator(
        archive=arch,
        run_store=store,
        eval_pool=pool,  # type: ignore[arg-type]
        strategist=ProactiveStrategist(strategist_llm),
        auditor=ExecutionAuditor(auditor_llm),
        coder_llm_fn=make_coder_llm(),
        workspace_dir=ws_dir,
        config=cfg,
    )
    sum1 = orch.run_generation(1)
    assert sum1.mode == "CAPABILITY"
    assert sum1.track == "COLD"
    assert sum1.inner_exit_reason == "SATISFIED"
    assert sum1.promoted is True
    assert arch.cold_trunk.policy_hash == compute_policy_hash(POLICY_BETTER)
    assert arch.gens_since_promotion == 0

    # --- Case B: Stall 2 gens -> Gen 2 enters HOT track and survives -30% valley ---
    arch.gens_since_promotion = 2
    arch.cold_trunk = (
        arch.cold_trunk
    )  # primary ~ 6.1, let's reset cold to POLICY_BLOATED (4.0)
    arch2 = TemperingArchive(
        PolicySnapshot(policy_code=POLICY_BLOATED),
        db_path=str(tmp_path / "orch_hot.duckdb"),
        initial_primary=4.0,
    )
    arch2.gens_since_promotion = 2
    hot_valley_code = POLICY_BASE + "\n# HOT_VALLEY_MARKER\n"
    target_policy_box["code"] = hot_valley_code
    orch_hot = Orchestrator(
        archive=arch2,
        run_store=RunStore(db_path=str(tmp_path / "orch_hot.duckdb")),
        eval_pool=pool,  # type: ignore[arg-type]
        strategist=ProactiveStrategist(strategist_llm),
        auditor=ExecutionAuditor(auditor_llm),
        coder_llm_fn=make_coder_llm(),
        workspace_dir=tmp_path / "ws_hot",
        config=OrchestratorConfig(
            max_inner_iters=1,
            base_seeds_n=8,
            dev_seeds_n=8,
            max_steps=200,
            evalue_batch_size=32,
            evalue_max_n=256,
            purify_interval=1,
            smoke_steps=20,
        ),
    )
    sum_hot = orch_hot.run_generation(2)
    assert sum_hot.track == "HOT"
    assert sum_hot.promoted is False
    # Strict contract-pass gate prevents unpassed valley checkpoints from reaching outer gate
    assert sum_hot.hot_updated is False
    assert arch2.cold_trunk.policy_hash == compute_policy_hash(POLICY_BLOATED)

    # --- Case C1: Gen 5 skips PURIFY if cold_trunk is still unpromoted Gen 0 (generation == 0) ---
    arch_gen0 = TemperingArchive(
        PolicySnapshot(policy_code=POLICY_BLOATED),
        db_path=str(tmp_path / "orch_gen0_g5.duckdb"),
        initial_primary=4.0,
    )
    assert arch_gen0.cold_trunk.generation == 0
    target_policy_box["code"] = POLICY_BETTER
    orch_gen0_g5 = Orchestrator(
        archive=arch_gen0,
        run_store=RunStore(db_path=str(tmp_path / "orch_gen0_g5.duckdb")),
        eval_pool=pool,  # type: ignore[arg-type]
        strategist=ProactiveStrategist(strategist_llm),
        auditor=ExecutionAuditor(auditor_llm),
        coder_llm_fn=make_coder_llm(),
        workspace_dir=tmp_path / "ws_gen0_g5",
        config=OrchestratorConfig(
            max_inner_iters=1,
            base_seeds_n=8,
            dev_seeds_n=8,
            max_steps=200,
            evalue_batch_size=32,
            evalue_max_n=256,
            purify_interval=1,
            smoke_steps=20,
        ),
    )
    sum_gen0_g5 = orch_gen0_g5.run_generation(5)
    assert sum_gen0_g5.mode == "CAPABILITY"

    # --- Case C2: Gen 5 triggers PURIFY when cold_trunk has prior promotions & preserves stronger hot_replica ---
    arch_purify = TemperingArchive(
        PolicySnapshot(policy_code=POLICY_BLOATED),
        db_path=str(tmp_path / "orch_purify.duckdb"),
        initial_primary=4.0,
    )
    arch_purify.promote_to_cold_trunk(
        PolicySnapshot(policy_code=POLICY_BLOATED),
        EValueVerdict(
            status="PROMOTE",
            wealth=25.0,
            reverse_wealth=0.1,
            n_pairs=32,
            wins=25,
            losses=0,
            ties=7,
            mean_delta=1.0,
            cand_mean_primary=4.0,
            inc_mean_primary=3.0,
            cand_exceptions=0,
            inc_exceptions=0,
            reason="prior capability win",
        ),
        generation=3,
    )
    strong_hot = PolicySnapshot(policy_code=POLICY_BETTER)
    arch_purify.update_hot_replica(
        strong_hot,
        EValueVerdict(
            status="REJECT_MAX_N",
            wealth=5.0,
            reverse_wealth=1.0,
            n_pairs=64,
            wins=15,
            losses=0,
            ties=49,
            mean_delta=2.0,
            cand_mean_primary=6.0,
            inc_mean_primary=4.0,
            cand_exceptions=0,
            inc_exceptions=0,
            reason="strong hot exploration branch",
        ),
        generation=4,
    )
    target_policy_box["code"] = POLICY_PURIFIED
    orch_purify = Orchestrator(
        archive=arch_purify,
        run_store=RunStore(db_path=str(tmp_path / "orch_purify.duckdb")),
        eval_pool=pool,  # type: ignore[arg-type]
        strategist=ProactiveStrategist(strategist_llm),
        auditor=ExecutionAuditor(auditor_llm),
        coder_llm_fn=make_coder_llm(),
        workspace_dir=tmp_path / "ws_purify",
        config=OrchestratorConfig(
            max_inner_iters=1,
            base_seeds_n=8,
            dev_seeds_n=8,
            max_steps=200,
            evalue_batch_size=32,
            evalue_max_n=256,
            purify_interval=1,
            smoke_steps=20,
        ),
    )
    sum_purify = orch_purify.run_generation(5)
    assert sum_purify.mode == "PURIFY"
    assert sum_purify.track == "COLD"
    assert sum_purify.promoted is True
    assert arch_purify.cold_trunk.policy_hash == compute_policy_hash(POLICY_PURIFIED)
    assert arch_purify.cold_trunk.total_loc < PolicySnapshot(POLICY_BLOATED).total_loc
    # PURIFY syncs hot_replica onto the purified cold_trunk so HOT never re-debugs pre-PURIFY bloat.
    assert arch_purify.hot_replica.policy_hash == compute_policy_hash(POLICY_PURIFIED)


# ---------------------------------------------------------------------------
# 7. Live NLE End-to-End Orchestrator Smoke (Zero `ticks` Table Writes)
# ---------------------------------------------------------------------------


def test_orchestrator_live_nle_zero_ticks_written(tmp_path: Path) -> None:
    db_path = str(tmp_path / "live_lox.duckdb")
    ws_dir = tmp_path / "live_ws"
    store = RunStore(db_path=db_path)
    arch = TemperingArchive(PolicySnapshot(policy_code=POLICY_BASE), db_path=db_path)

    def strat_llm(
        messages: list[dict[str, Any]],
        tool_specs: list[dict[str, Any]],
        allow_tools: bool,
        agent_role: str,
    ) -> dict[str, Any]:
        _ = (messages, tool_specs, allow_tools, agent_role)
        return {
            "content": json.dumps(
                {
                    "strategic_brief": "Smoke test live NLE loop.",
                    "target_cliff_id": "",
                    "contract_code": DEFAULT_CAPABILITY_CONTRACT_CODE,
                }
            )
        }

    def aud_llm(
        messages: list[dict[str, Any]],
        tool_specs: list[dict[str, Any]],
        allow_tools: bool,
        agent_role: str,
    ) -> dict[str, Any]:
        _ = (messages, tool_specs, allow_tools, agent_role)
        return {"content": json.dumps({"findings": []})}

    coder_turn = {"n": 0}

    def coder_llm(
        messages: list[dict[str, Any]],
        tool_specs: list[dict[str, Any]],
        allow_tools: bool,
        agent_role: str,
    ) -> dict[str, Any]:
        _ = (messages, tool_specs, allow_tools, agent_role)
        coder_turn["n"] += 1
        if coder_turn["n"] == 1:
            return {
                "content": "",
                "tool_calls": [
                    {
                        "id": "h1",
                        "function": {
                            "name": "record_hypotheses",
                            "arguments": json.dumps(
                                {"hypotheses": ["H1: idle wait", "H2: stuck prompt"]}
                            ),
                        },
                    },
                    {
                        "id": "e1",
                        "function": {
                            "name": "python_slice_logs",
                            "arguments": json.dumps({"code": "print(len(runs))"}),
                        },
                    },
                ],
            }
        if coder_turn["n"] == 2:
            return {
                "content": "",
                "tool_calls": [
                    {
                        "id": "w1",
                        "function": {
                            "name": "write_file",
                            "arguments": json.dumps(
                                {"path": "policy.py", "content": POLICY_BETTER}
                            ),
                        },
                    }
                ],
            }
        return {"content": "Applied movement policy."}

    pool = PersistentEvalPool(workers=1)
    try:
        orch = Orchestrator(
            archive=arch,
            run_store=store,
            eval_pool=pool,
            strategist=ProactiveStrategist(strat_llm),
            auditor=ExecutionAuditor(aud_llm),
            coder_llm_fn=coder_llm,
            workspace_dir=ws_dir,
            config=OrchestratorConfig(
                max_inner_iters=1,
                base_seeds_n=2,
                dev_seeds_n=2,
                max_steps=40,
                evalue_batch_size=2,
                evalue_max_n=2,
                smoke_steps=20,
            ),
        )
        summary = orch.run_generation(1)
        assert summary.checkpoints_evaluated in (0, 1)
        assert summary.inner_iterations == 1
    finally:
        pool.close()

    con = connect_db(db_path, read_only=True)
    try:
        tables = {str(r[0]) for r in con.execute("SHOW TABLES").fetchall()}
        runs_cnt = con.execute("SELECT COUNT(*) FROM runs").fetchone()
        arch_cnt = con.execute("SELECT COUNT(*) FROM archive").fetchone()
        assert "ticks" not in tables
        assert runs_cnt is not None and int(runs_cnt[0]) >= 4
        assert arch_cnt is not None and int(arch_cnt[0]) >= 2
        gen_cnt = con.execute("SELECT COUNT(*) FROM generations").fetchone()
        it_cnt = con.execute("SELECT COUNT(*) FROM iterations").fetchone()
        assert gen_cnt is not None and int(gen_cnt[0]) == 1
        assert it_cnt is not None and int(it_cnt[0]) == 1
    finally:
        con.close()


# ---------------------------------------------------------------------------
# 8. Prompt API Contract, Compaction Prefix Stability & Terminal Tool Tests
# ---------------------------------------------------------------------------


def test_prompts_gamestate_and_runrecord_contracts() -> None:
    import re

    from lox.author.prompts import (
        AUDITOR_TOOL_SPECS,
        LOX_POLICY_API_BRIEF,
        STRATEGIST_SYSTEM_PROMPT,
    )

    # Verify every `.attr` documented in LOX_POLICY_API_BRIEF exists on a live GameState,
    # WorldMemory, and Action enum.
    from lox.env.actions import Action
    from lox.env.harness import NetHackHarness

    h = NetHackHarness(max_steps=40)
    try:
        st = h.reset(seed=1)
        brief_lines = LOX_POLICY_API_BRIEF.splitlines()
        state_idx = next(
            i for i, ln in enumerate(brief_lines) if "`state` (`GameState`)" in ln
        )
        mem_idx = next(i for i, ln in enumerate(brief_lines) if "`state.mem`" in ln)
        state_block = "\n".join(
            ln
            for ln in brief_lines[state_idx:mem_idx]
            if not ln.strip().startswith("- `.visible_monsters")
            and not ln.strip().startswith("- `.visible_objects")
            and not ln.strip().startswith("- `.inventory")
            and not ln.strip().startswith("- Static C lookups")
        )
        documented_attrs = re.findall(
            r"`\.([a-zA-Z_][a-zA-Z0-9_]*)(?:\([^)]*\))?`", state_block
        )
        assert len(documented_attrs) >= 30
        missing = [a for a in documented_attrs if not hasattr(st, a)]
        assert not missing, f"Documented GameState attributes missing: {missing}"

        # Also verify documented entity/C-table fields exist on their dataclass types
        from lox.env.types import (
            InventoryItem,
            MonsterInfo,
            ObjectInfo,
            VisibleMonster,
            VisibleObject,
        )

        for cls, expected_fields in (
            (
                VisibleMonster,
                (
                    "y",
                    "x",
                    "name",
                    "char",
                    "is_pet",
                    "is_statue",
                    "is_invisible",
                    "info",
                ),
            ),
            (
                MonsterInfo,
                (
                    "level",
                    "difficulty",
                    "speed",
                    "ac",
                    "mr",
                    "nutrition",
                    "is_poisonous",
                    "is_acidic",
                    "is_undead",
                    "is_domestic",
                    "conveys_fire_res",
                    "conveys_poison_res",
                ),
            ),
            (
                VisibleObject,
                ("y", "x", "name", "char", "is_corpse", "corpse_monster", "info"),
            ),
            (
                ObjectInfo,
                (
                    "name",
                    "oclass",
                    "oclass_name",
                    "char",
                    "weight",
                    "cost",
                    "delay",
                    "oprop",
                ),
            ),
            (
                InventoryItem,
                (
                    "letter",
                    "name",
                    "char",
                    "oclass",
                    "oclass_name",
                    "quantity",
                    "is_food",
                    "is_corpse",
                    "is_weapon",
                    "is_armor",
                    "is_potion",
                    "is_scroll",
                    "is_wand",
                    "is_ring",
                    "is_tool",
                    "is_worn",
                    "is_wielded",
                    "is_quivered",
                    "is_blessed",
                    "is_uncursed",
                    "is_cursed",
                    "is_for_sale",
                    "enchantment",
                    "info",
                    "corpse_monster",
                ),
            ),
        ):
            for fld in expected_fields:
                assert hasattr(cls, fld), (
                    f"{cls.__name__} missing documented field `{fld}`"
                )

        mem_line = brief_lines[mem_idx]
        mem_attrs = re.findall(r"`\.([a-zA-Z_][a-zA-Z0-9_]*)`", mem_line)
        assert len(mem_attrs) >= 10
        missing_mem = [a for a in mem_attrs if not hasattr(st.mem, a)]
        assert not missing_mem, (
            f"Documented WorldMemory attributes missing: {missing_mem}"
        )

        act_line = [ln for ln in brief_lines if "Common `Action`" in ln][0]
        act_names = re.findall(r"`([A-Z_]+)`", act_line)
        assert len(act_names) >= 20
        missing_act = [a for a in act_names if not hasattr(Action, a)]
        assert not missing_act, f"Documented Action members missing: {missing_act}"
    finally:
        h.close()

    # Verify every RunRecord.to_summary_dict() key documented in STRATEGIST_SYSTEM_PROMPT exists
    sample_keys = set(
        _make_run(run_id="r", seed=1, primary_metric=1.0).to_summary_dict().keys()
    )
    for k in sample_keys:
        assert f"`{k}`" in STRATEGIST_SYSTEM_PROMPT

    # Verify Auditor has ZERO static code inspection tools (prevents static nitpicking)
    aud_names = {t["function"]["name"] for t in AUDITOR_TOOL_SPECS}
    assert "read_file" not in aud_names
    assert "grep_code" not in aud_names
    assert "submit_audit" in aud_names


def test_compact_messages_blockwise_preserves_frozen_prefix_and_masks_superseded_reads() -> (
    None
):
    from lox.author.llm_client import compact_messages_blockwise

    msgs: list[dict[str, Any]] = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "init"},
    ]
    # Add 7 turns where turn 0 reads policy.py and turn 5 writes policy.py
    for t in range(7):
        if t == 0:
            fn_name = "read_file"
            fn_args = json.dumps({"path": "policy.py"})
            tool_out = "old policy contents " + ("a" * 900)
        elif t == 5:
            fn_name = "write_file"
            fn_args = json.dumps({"path": "policy.py", "content": "new"})
            tool_out = "ok"
        else:
            fn_name = "trace_window"
            fn_args = json.dumps({"run_id": f"r{t}", "start_step": 0, "end_step": 40})
            tool_out = "header\n" + ("row\n" * 300)
        msgs.append(
            {
                "role": "assistant",
                "content": f"step {t}",
                "reasoning_content": f"secret chain {t}",
                "tool_calls": [
                    {
                        "id": f"tc_{t}",
                        "type": "function",
                        "function": {"name": fn_name, "arguments": fn_args},
                    }
                ],
            }
        )
        msgs.append(
            {
                "role": "tool",
                "tool_call_id": f"tc_{t}",
                "name": fn_name,
                "content": tool_out,
            }
        )

    m1, anchor1 = compact_messages_blockwise(
        msgs, block_turns=6, keep_recent_turns=2, prev_compact_asst_idx=0
    )
    assert anchor1 == 5
    # Turn 0 read_file was superseded by turn 5 write_file -> masked cleanly!
    assert "superseded read_file `policy.py`" in m1[3]["content"]
    # Old reasoning_content stripped before anchor, kept on recent turns
    assert "reasoning_content" not in m1[2]
    assert m1[-2].get("reasoning_content") == "secret chain 6"

    # Append 1 more turn (between block boundaries): previously compacted prefix MUST stay
    # compacted byte-for-byte (never revert to raw uncompacted history!)
    msgs.append({"role": "assistant", "content": "step 7"})
    msgs.append({"role": "user", "content": "next"})
    m2, anchor2 = compact_messages_blockwise(
        msgs, block_turns=6, keep_recent_turns=2, prev_compact_asst_idx=anchor1
    )
    assert anchor2 == anchor1
    assert "superseded read_file `policy.py`" in m2[3]["content"]
    assert m2[: len(m1) - 4] == m1[: len(m1) - 4]


def test_submit_contract_submit_audit_and_no_consecutive_user_messages(
    tmp_path: Path,
) -> None:
    db_path = str(tmp_path / "submit.duckdb")
    ws_dir = tmp_path / "ws"
    materialize_policy(PolicySnapshot(policy_code=POLICY_BASE), ws_dir)
    store = RunStore(db_path=db_path)
    base_runs = [_make_run(run_id="r1", seed=7, primary_metric=2.0, steps=80)]
    tools = WorkspaceTools(
        workspace_dir=ws_dir,
        run_store=store,
        cohort_runs=base_runs,
        auto_validate=False,
    )

    # 1. Strategist uses submit_contract: first invalid -> gets error -> second succeeds
    strat_turns = {"n": 0}

    def strat_llm(
        messages: list[dict[str, Any]],
        tool_specs: list[dict[str, Any]],
        allow_tools: bool,
        agent_role: str,
    ) -> dict[str, Any]:
        _ = (messages, tool_specs, allow_tools, agent_role)
        strat_turns["n"] += 1
        if strat_turns["n"] == 1:
            return {
                "content": "",
                "tool_calls": [
                    {
                        "id": "sc1",
                        "function": {
                            "name": "submit_contract",
                            "arguments": json.dumps(
                                {
                                    "strategic_brief": "Bad contract",
                                    "target_cliff_id": "",
                                    "contract_code": "import os\ndef evaluate_contract(c, b): return {'passed': True, 'score': 1.0}",
                                }
                            ),
                        },
                    }
                ],
            }
        return {
            "content": "",
            "tool_calls": [
                {
                    "id": "sc2",
                    "function": {
                        "name": "submit_contract",
                        "arguments": json.dumps(
                            {
                                "strategic_brief": "Valid contract via tool",
                                "target_cliff_id": "cliff_x",
                                "contract_code": DEFAULT_CAPABILITY_CONTRACT_CODE,
                            }
                        ),
                    },
                }
            ],
        }

    from lox.analytics.unsupervised import build_transition_dag, compute_hazard_cliffs
    from lox.engine.archive import ArchivedPolicy

    arch_pol = ArchivedPolicy.from_snapshot(PolicySnapshot(policy_code=POLICY_BASE))
    contract = ProactiveStrategist(strat_llm).plan(
        mode="CAPABILITY",
        parent_policy=arch_pol,
        hazard_cliffs=compute_hazard_cliffs(base_runs),
        transition_dag=build_transition_dag(base_runs),
        tools=tools,
        base_runs=base_runs,
    )
    assert contract.strategic_brief == "Valid contract via tool"
    assert contract.target_cliff_id == "cliff_x"
    assert strat_turns["n"] == 2

    # 2. ExecutionAuditor uses submit_audit tool
    def aud_llm(
        messages: list[dict[str, Any]],
        tool_specs: list[dict[str, Any]],
        allow_tools: bool,
        agent_role: str,
    ) -> dict[str, Any]:
        _ = (messages, tool_specs, allow_tools, agent_role)
        return {
            "content": "",
            "tool_calls": [
                {
                    "id": "sa1",
                    "function": {
                        "name": "submit_audit",
                        "arguments": json.dumps(
                            {
                                "findings": [
                                    {
                                        "seed": 7,
                                        "start_step": 10,
                                        "end_step": 25,
                                        "observed_behavior": "Stuck oscillating",
                                        "affected_run_fraction": 0.25,
                                    }
                                ]
                            }
                        ),
                    },
                }
            ],
        }

    findings = ExecutionAuditor(aud_llm).audit(
        contract=contract,
        contract_score=ContractScore(passed=False, score=-0.5, details="miss"),
        dev_runs=base_runs,
        base_runs=base_runs,
        tools=tools,
    )
    assert len(findings) == 1
    assert findings[0].seed == 7

    # 3. Coder Iteration 1 must NOT send two consecutive `role="user"` messages
    seen_roles: list[str] = []

    def inspect_coder_llm(
        messages: list[dict[str, Any]],
        tool_specs: list[dict[str, Any]],
        allow_tools: bool,
        agent_role: str,
    ) -> dict[str, Any]:

        _ = (tool_specs, allow_tools, agent_role)
        seen_roles.extend(str(m.get("role")) for m in messages)
        return {"content": "No edits needed."}

    sess = DiagnosticianCoderSession(contract, base_runs, inspect_coder_llm)
    sess.step(audit_findings=[], tools=tools)
    assert seen_roles == ["system", "user"]


def test_validate_workspace_catches_invalid_action_and_worldmemory_attrs(
    tmp_path: Path,
) -> None:
    from lox.lang.validate import validate_workspace

    ws = tmp_path / "bad_api_ws"
    ws.mkdir(parents=True, exist_ok=True)
    (ws / "policy.py").write_text(
        """\
from lox.env.actions import Action


class Policy:
    def step(self, state):
        if state.mem.stairs_down_mask is not None:
            return Action.key(">")
        return Action.WAIT
""",
        encoding="utf-8",
    )
    res = validate_workspace(ws, smoke_steps=5)
    assert not res.ok
    joined = "\n".join(res.sandbox_errors)
    assert "Action.key" in joined
    assert "state.mem.stairs_down_mask" in joined


def test_strategist_receives_cohort_telemetry_summary(tmp_path: Path) -> None:
    from lox.analytics.unsupervised import build_transition_dag, compute_hazard_cliffs
    from lox.engine.archive import ArchivedPolicy

    db_path = str(tmp_path / "strat_tel.duckdb")
    ws_dir = tmp_path / "ws"
    materialize_policy(PolicySnapshot(policy_code=POLICY_BASE), ws_dir)
    store = RunStore(db_path=db_path)
    runs = [
        RunRecord(
            run_id=f"r{i}",
            seed=i + 1,
            policy_hash="abc",
            primary_metric=1.0,
            aux_metrics={
                "turns": float(1000 + 100 * i),
                "unique_tiles": float(40 + 20 * i),
            },
            steps=500,
            terminal_reason="death",
            action_hist={"SEARCH": 300, "E": 100, "W": 100},
            action_bytes=b".",
            step_byte_offsets=pack_step_offsets([0, 1]),
        )
        for i in range(4)
    ]
    tools = WorkspaceTools(
        workspace_dir=ws_dir,
        run_store=store,
        cohort_runs=runs,
        auto_validate=False,
    )
    captured_prompts: list[str] = []

    def strat_llm(
        messages: list[dict[str, Any]],
        tool_specs: list[dict[str, Any]],
        allow_tools: bool,
        agent_role: str,
    ) -> dict[str, Any]:

        _ = (tool_specs, allow_tools, agent_role)
        captured_prompts.append(str(messages[-1].get("content") or ""))
        return {
            "content": "",
            "tool_calls": [
                {
                    "id": "sc_tel",
                    "function": {
                        "name": "submit_contract",
                        "arguments": json.dumps(
                            {
                                "strategic_brief": "Telemetry test",
                                "target_cliff_id": "",
                                "contract_code": DEFAULT_CAPABILITY_CONTRACT_CODE,
                            }
                        ),
                    },
                }
            ],
        }

    ProactiveStrategist(strat_llm).plan(
        mode="CAPABILITY",
        parent_policy=ArchivedPolicy.from_snapshot(
            PolicySnapshot(policy_code=POLICY_BASE)
        ),
        hazard_cliffs=compute_hazard_cliffs(runs),
        transition_dag=build_transition_dag(runs),
        tools=tools,
        base_runs=runs,
    )
    assert captured_prompts
    prompt = captured_prompts[0]
    assert "### Cohort Telemetry Summary" in prompt
    assert "SEARCH:1200" in prompt
    assert "unique_tiles[" in prompt
    assert "turns[" in prompt


def test_purify_inner_loop_enforces_loc_target_and_clears_stale_iterations(
    tmp_path: Path,
) -> None:
    db_path = str(tmp_path / "purify_gate.duckdb")
    ws_dir = tmp_path / "ws"
    store = RunStore(db_path=db_path)

    # Seed bloated promoted cold_trunk (generation=1 so gen=5 enters PURIFY)
    bloated_snap = PolicySnapshot(policy_code=POLICY_BLOATED)
    archive = TemperingArchive(db_path=db_path, initial_policy=bloated_snap)
    archive.promote_to_cold_trunk(
        bloated_snap,
        EValueVerdict(
            status="PROMOTE",
            wealth=25.0,
            reverse_wealth=1.0,
            n_pairs=16,
            wins=16,
            losses=0,
            ties=0,
            mean_delta=1.0,
            cand_mean_primary=2.0,
            inc_mean_primary=1.0,
            cand_exceptions=0,
            inc_exceptions=0,
            reason="init",
        ),
        generation=1,
    )

    # Insert a stale ghost iteration row for gen=5 (it=9) to verify cleanup on start
    store.save_iteration_event(
        gen_idx=5,
        iteration=9,
        workspace_changed=True,
        turns_used=1,
        policy_hash_before="old",
        policy_hash_after="old2",
        hypotheses=[],
        evidence_tools=[],
        tool_trace=[],
        coder_notes="stale ghost row",
        validation_ok=True,
        validation_error="",
        dev_mean_primary=1.0,
        dev_collapses=0,
        contract_passed=False,
        contract_score=0.0,
        contract_details="",
        contract_error="",
        auditor_raw_findings=[],
        auditor_verified_findings=[],
        auditor_raw_text="",
    )

    # Half-trimmed policy: only ~6% smaller (<20%), then fully purified policy (>50% smaller)
    half_trimmed = POLICY_BLOATED.replace(
        "        y = 2\n        return x + y\n", "        return x + 2\n"
    )

    def strat_llm(
        messages: list[dict[str, Any]],
        tool_specs: list[dict[str, Any]],
        allow_tools: bool,
        agent_role: str,
    ) -> dict[str, Any]:
        _ = (messages, tool_specs, allow_tools, agent_role)
        return {
            "content": "",
            "tool_calls": [
                {
                    "id": "sc_p",
                    "function": {
                        "name": "submit_contract",
                        "arguments": json.dumps(
                            {
                                "strategic_brief": "Purify dead helpers",
                                "target_cliff_id": "",
                                "contract_code": (
                                    "def evaluate_contract(cohort, baseline):\n"
                                    "    return {'passed': True, 'score': 1.0, 'details': 'ok'}\n"
                                ),
                            }
                        ),
                    },
                }
            ],
        }

    def aud_llm(
        messages: list[dict[str, Any]],
        tool_specs: list[dict[str, Any]],
        allow_tools: bool,
        agent_role: str,
    ) -> dict[str, Any]:
        _ = (messages, tool_specs, allow_tools, agent_role)
        return {
            "content": "",
            "tool_calls": [
                {
                    "id": "sa_p",
                    "function": {
                        "name": "submit_audit",
                        "arguments": '{"findings": []}',
                    },
                }
            ],
        }

    coder_state = {"calls": 0, "saw_loc_feedback": False}

    def coder_llm(
        messages: list[dict[str, Any]],
        tool_specs: list[dict[str, Any]],
        allow_tools: bool,
        agent_role: str,
    ) -> dict[str, Any]:

        _ = (tool_specs, allow_tools, agent_role)
        coder_state["calls"] += 1
        last_user = str(messages[-1].get("content") or "")
        if "PURIFY LOC reduction target not yet met" in last_user:
            coder_state["saw_loc_feedback"] = True
        if coder_state["calls"] == 1:
            return {
                "content": "",
                "tool_calls": [
                    {
                        "id": "h1",
                        "function": {
                            "name": "record_hypotheses",
                            "arguments": json.dumps(
                                {
                                    "hypotheses": [
                                        "Unused helper A is dead code",
                                        "Unused helper B is dead code",
                                    ],
                                    "discriminating_check": "python_slice_logs",
                                }
                            ),
                        },
                    },
                    {
                        "id": "e1",
                        "function": {
                            "name": "python_slice_logs",
                            "arguments": json.dumps({"code": "result = len(runs)"}),
                        },
                    },
                ],
            }
        if coder_state["calls"] == 2:
            # Iteration 1 edit: small trim (<20% LOC reduction) -> must NOT stop as SATISFIED
            return {
                "content": "",
                "tool_calls": [
                    {
                        "id": "w1",
                        "function": {
                            "name": "write_file",
                            "arguments": json.dumps(
                                {"path": "policy.py", "content": half_trimmed}
                            ),
                        },
                    }
                ],
            }
        if coder_state["calls"] == 3:
            return {"content": "Trimmed helper A slightly."}
        if coder_state["calls"] == 4:
            # Iteration 2 edit: full trim (>50% LOC reduction) -> MUST pass SATISFIED & PROMOTE
            return {
                "content": "",
                "tool_calls": [
                    {
                        "id": "w2",
                        "function": {
                            "name": "write_file",
                            "arguments": json.dumps(
                                {"path": "policy.py", "content": POLICY_PURIFIED}
                            ),
                        },
                    }
                ],
            }
        return {"content": "Removed both dead helpers."}

    pool = _SyntheticEvalPool(lambda _code, _seed: 2.0)
    orch = Orchestrator(
        archive=archive,
        run_store=store,
        eval_pool=pool,  # type: ignore[arg-type]
        strategist=ProactiveStrategist(strat_llm),
        auditor=ExecutionAuditor(aud_llm),
        coder_llm_fn=coder_llm,
        workspace_dir=ws_dir,
        config=OrchestratorConfig(
            max_inner_iters=4,
            base_seeds_n=4,
            dev_seeds_n=4,
            evalue_batch_size=8,
            evalue_max_n=128,
            purify_interval=1,
            smoke_steps=10,
        ),
    )
    summary = orch.run_generation(5)
    assert summary.mode == "PURIFY"
    assert summary.inner_iterations == 2
    assert summary.inner_exit_reason == "SATISFIED"
    assert coder_state["saw_loc_feedback"] is True
    assert summary.promoted is True

    # Stale ghost iteration 9 from before restart MUST be gone
    con = connect_db(db_path, read_only=True)
    try:
        it_rows = [
            int(r[0])
            for r in con.execute(
                "SELECT iteration FROM iterations WHERE gen_idx = 5 ORDER BY iteration"
            ).fetchall()
        ]
        assert it_rows == [1, 2]
    finally:
        con.close()


def test_fail_fast_validation_broad_except_getattr_and_fast_edit_check(
    tmp_path: Path,
) -> None:
    from lox.lang.validate import validate_file_fast, validate_workspace

    ws = tmp_path / "strict_ws"
    ws.mkdir(parents=True, exist_ok=True)
    # 1. Broad `except Exception:` swallowing & speculative `getattr(mem, ...)` must fail
    (ws / "policy.py").write_text(
        """\
from lox.env.actions import Action


class Policy:
    def step(self, state):
        try:
            _ = getattr(state.mem, "stairs_down_mask", None)
            _ = getattr(state, "nonexistent_attr", None)
        except Exception:
            return Action.WAIT
        return Action.WAIT
""",
        encoding="utf-8",
    )
    res_fast = validate_file_fast(ws, "policy.py")
    assert not res_fast.ok
    joined = "\n".join(res_fast.sandbox_errors)
    assert "stairs_down_mask" in joined
    assert "nonexistent_attr" in joined
    assert "Broad `except` swallowing" in joined

    # 2. Narrow exception catch (KeyError) + valid GameState attribute must pass
    (ws / "policy.py").write_text(
        """\
from lox.env.actions import Action


class Policy:
    def step(self, state):
        _ = state.stairs_down_pos
        d = {}
        try:
            _ = d["x"]
        except KeyError:
            return Action.WAIT
        return Action.WAIT
""",
        encoding="utf-8",
    )
    res_ok = validate_workspace(ws, smoke_steps=10)
    assert res_ok.ok, res_ok.format_summary()

    # 3. WorkspaceTools blocks `__init__.py` writes and supports fast_edit_check + validate_now
    store = RunStore(db_path=str(tmp_path / "wt.duckdb"))
    tools = WorkspaceTools(
        workspace_dir=ws, run_store=store, auto_validate=True, fast_edit_check=True
    )
    bad_init = tools.write_file("skills/goals/__init__.py", "x = 1\n")
    assert not bad_init.ok
    assert "__init__.py" in bad_init.format_summary()
    assert all("__init__.py" not in f for f in tools.list_files())
    assert tools.validate_now().ok


def test_trace_window_map_inventory_warmup_and_runrecord_enrichment(
    tmp_path: Path,
) -> None:
    from lox.author.workspace_tools import render_trace_window
    from lox.runner.pool import run_single_episode

    pol = """\
from lox.env.actions import Action


class Policy:
    def __init__(self):
        self.seen = 0

    def observe_only(self, state):
        _ = state
        self.seen += 1

    def active_after_warmup(self):
        return Action.SEARCH

    def step(self, state):
        self.observe_only(state)
        if self.seen >= 5:
            return self.active_after_warmup()
        return Action.WAIT
"""
    rec = run_single_episode(
        {
            "seed": 42,
            "run_id": "enrich_42",
            "max_steps": 15,
            "policy_code": pol,
            "store_replay_bytes": True,
        }
    )
    assert isinstance(rec.penultimate_state.get("inventory"), list)
    assert len(rec.penultimate_state["inventory"]) >= 1
    assert "last_messages" in rec.penultimate_state
    assert "terminal_message" in rec.penultimate_state

    # Replay window starting at step 8: shadow_runner MUST warm up so `self.seen >= 5`
    # and attributes `active_after_warmup` (not cold-start `step`) + renders map & inventory!
    trace = render_trace_window(
        rec, start_step=8, end_step=12, include_policy_fn=True, policy_code=pol
    )
    assert "Local Map rows=" in trace
    assert "Inventory@8:" in trace
    assert "| flags |" in trace
    assert "active_after_warmup" in trace


def test_archive_generation_preservation_promotion_cadence_purify_and_frontier_hot(
    tmp_path: Path,
) -> None:
    db_path = str(tmp_path / "arch_cadence.duckdb")
    base = PolicySnapshot(policy_code=POLICY_BASE)
    arch = TemperingArchive(base, db_path=db_path, initial_primary=1.0)
    assert arch.cold_trunk.generation == 0
    assert arch.promotions_since_purify == 0

    # 1. update_cold_baseline MUST NOT overwrite cold_trunk.generation
    arch.update_cold_baseline(
        [_make_run(run_id="b1", seed=1, primary_metric=1.1)], generation=4
    )
    assert arch.cold_trunk.generation == 0
    assert arch.promotions_since_purify == 0

    # 2. With 0 promotions, gen 5 stays CAPABILITY (never premature PURIFY)
    store = RunStore(db_path=db_path)
    pool = _SyntheticEvalPool(lambda _c, _s: 1.0)
    orch = Orchestrator(
        archive=arch,
        run_store=store,
        eval_pool=pool,  # type: ignore[arg-type]
        strategist=ProactiveStrategist(lambda *a: {"content": "{}"}),
        auditor=ExecutionAuditor(lambda *a: {"content": '{"findings": []}'}),
        coder_llm_fn=lambda *a: {"content": "done"},
        workspace_dir=tmp_path / "ws_cad",
        config=OrchestratorConfig(purify_interval=2),
    )
    mode_g5, _ = orch._select_mode_and_track(5)
    assert mode_g5 == "CAPABILITY"

    # 3. After 2 capability promotions, mode switches to PURIFY regardless of gen_idx
    v_prom = EValueVerdict(
        status="PROMOTE",
        wealth=25.0,
        reverse_wealth=1.0,
        n_pairs=16,
        wins=16,
        losses=0,
        ties=0,
        mean_delta=1.0,
        cand_mean_primary=2.0,
        inc_mean_primary=1.0,
        cand_exceptions=0,
        inc_exceptions=0,
        reason="ok",
    )
    arch.promote_to_cold_trunk(PolicySnapshot(POLICY_BETTER), v_prom, generation=1)
    assert arch.promotions_since_purify == 1
    assert orch._select_mode_and_track(2)[0] == "CAPABILITY"

    arch.promote_to_cold_trunk(PolicySnapshot(POLICY_BLOATED), v_prom, generation=2)
    assert arch.promotions_since_purify == 2
    assert orch._select_mode_and_track(3)[0] == "PURIFY"

    # Persisted reload preserves promotions_since_purify
    reloaded = TemperingArchive(base, db_path=db_path, load_existing=True)
    assert reloaded.promotions_since_purify == 2

    # 4. Active frontier_archive seeds stalled HOT exploration (stall >= 4, even)
    reloaded.record_purify_completed()
    assert reloaded.promotions_since_purify == 0
    v_front = EValueVerdict(
        status="REJECT_MAX_N",
        wealth=2.0,
        reverse_wealth=1.0,
        n_pairs=16,
        wins=8,
        losses=8,
        ties=0,
        mean_delta=0.0,
        cand_mean_primary=2.5,
        inc_mean_primary=2.0,
        cand_exceptions=0,
        inc_exceptions=0,
        reason="diverse",
        cand_runs=[_make_run(run_id="f1", seed=9, primary_metric=6.0)],
    )
    reloaded.maybe_insert_diverse_frontier(
        PolicySnapshot(POLICY_PURIFIED), v_front, generation=3
    )
    reloaded.gens_since_promotion = 4
    hot_parent = reloaded.get_parent("HOT")
    assert hot_parent.policy_hash == compute_policy_hash(POLICY_PURIFIED)


def test_strategist_rejects_trivial_capability_contract_and_coder_recovers_turn_limit(
    tmp_path: Path,
) -> None:
    db_path = str(tmp_path / "recov.duckdb")
    ws_dir = tmp_path / "ws_recov"
    store = RunStore(db_path=db_path)
    base_snap = PolicySnapshot(policy_code=POLICY_BASE)
    arch = TemperingArchive(base_snap, db_path=db_path)

    # Strategist first submits a trivial CAPABILITY contract that passes on baseline,
    # gets rejected with CONTRACT_VALIDATION_ERROR, then submits a valid contract.
    strat_calls = {"n": 0, "saw_rejection": False}

    def strat_llm(
        messages: list[dict[str, Any]],
        tool_specs: list[dict[str, Any]],
        allow_tools: bool,
        agent_role: str,
    ) -> dict[str, Any]:

        _ = (tool_specs, allow_tools, agent_role)
        strat_calls["n"] += 1
        if any(
            "already returns `passed=True`" in str(m.get("content", ""))
            for m in messages
        ):
            strat_calls["saw_rejection"] = True
        code = (
            "def evaluate_contract(c, b): return {'passed': True, 'score': 1.0, 'details': 'trivial'}"
            if strat_calls["n"] == 1
            else DEFAULT_CAPABILITY_CONTRACT_CODE
        )
        return {
            "content": "",
            "tool_calls": [
                {
                    "id": f"sc_{strat_calls['n']}",
                    "function": {
                        "name": "submit_contract",
                        "arguments": json.dumps(
                            {
                                "strategic_brief": "Improve primary metric",
                                "target_cliff_id": "",
                                "contract_code": code,
                            }
                        ),
                    },
                }
            ],
        }

    # Coder exhausts max_turns_per_step=2 on Iteration 1 without editing, then edits on Iteration 2!
    coder_calls = {"n": 0}

    def coder_llm(
        messages: list[dict[str, Any]],
        tool_specs: list[dict[str, Any]],
        allow_tools: bool,
        agent_role: str,
    ) -> dict[str, Any]:
        _ = (messages, tool_specs, allow_tools, agent_role)
        coder_calls["n"] += 1
        if coder_calls["n"] == 1:
            return {
                "content": "",
                "tool_calls": [
                    {
                        "id": "rh1",
                        "function": {
                            "name": "record_hypotheses",
                            "arguments": json.dumps(
                                {"hypotheses": ["H1: idle", "H2: nav"]}
                            ),
                        },
                    },
                    {
                        "id": "ps1",
                        "function": {
                            "name": "python_slice_logs",
                            "arguments": json.dumps({"code": "print(len(runs))"}),
                        },
                    },
                ],
            }
        if coder_calls["n"] == 2:
            # Exhausts turn 2/2 with a read_file instead of editing -> hit_turn_limit=True!
            return {
                "content": "",
                "tool_calls": [
                    {
                        "id": "rf1",
                        "function": {
                            "name": "read_file",
                            "arguments": json.dumps({"path": "policy.py"}),
                        },
                    }
                ],
            }
        if coder_calls["n"] == 3:
            # Recovery iteration: skips re-hypothesizing and writes directly!
            return {
                "content": "",
                "tool_calls": [
                    {
                        "id": "wf1",
                        "function": {
                            "name": "write_file",
                            "arguments": json.dumps(
                                {"path": "policy.py", "content": POLICY_BETTER}
                            ),
                        },
                    }
                ],
            }
        return {"content": "Applied fix on recovery iteration."}

    pool = _SyntheticEvalPool(lambda code, _seed: 3.0 if "Action.EAST" in code else 1.0)
    orch = Orchestrator(
        archive=arch,
        run_store=store,
        eval_pool=pool,  # type: ignore[arg-type]
        strategist=ProactiveStrategist(strat_llm),
        auditor=ExecutionAuditor(lambda *a: {"content": '{"findings": []}'}),
        coder_llm_fn=coder_llm,
        workspace_dir=ws_dir,
        config=OrchestratorConfig(
            max_inner_iters=3,
            coder_max_turns_per_step=2,
            base_seeds_n=4,
            dev_seeds_n=4,
            evalue_batch_size=8,
            evalue_max_n=64,
            smoke_steps=10,
        ),
    )
    summary = orch.run_generation(1)
    assert strat_calls["saw_rejection"] is True
    assert summary.inner_iterations == 2
    assert summary.inner_exit_reason == "SATISFIED"
    assert summary.promoted is True


def test_call_llm_api_reasoning_exhausted_caps_retries_and_bills_ledger(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import httpx

    from lox.author.llm_client import ReasoningExhaustedError, call_llm_api
    from lox.author.roles import UsageLedger, wrap_llm_with_usage

    sent_efforts: list[str] = []
    responses: list[dict[str, Any]] = []

    class _FakeResp:
        status_code: int = 200

        def __init__(self, payload: dict[str, Any]) -> None:
            self._payload = payload

        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict[str, Any]:
            return self._payload

    class _FakeClient:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            pass

        def __enter__(self) -> "_FakeClient":
            return self

        def __exit__(self, *args: Any) -> None:
            return None

        def post(
            self, url: str, headers: dict[str, str], json: dict[str, Any]
        ) -> _FakeResp:
            reasoning = json.get("reasoning")
            effort = (
                str(reasoning.get("effort"))
                if isinstance(reasoning, dict) and reasoning.get("effort") is not None
                else "none"
            )
            sent_efforts.append(effort)
            return _FakeResp(responses.pop(0))

    monkeypatch.setattr(httpx, "Client", _FakeClient)

    # Case 1: One reasoning exhaustion on medium retries once at low and succeeds,
    # billing both attempts into UsageLedger via _retry_usages.
    responses.extend(
        [
            {
                "choices": [
                    {
                        "finish_reason": "length",
                        "message": {"content": None, "reasoning": "thinking..."},
                    }
                ],
                "usage": {
                    "prompt_tokens": 100,
                    "completion_tokens": 200,
                    "completion_tokens_details": {"reasoning_tokens": 180},
                },
            },
            {
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {"content": "ok"},
                    }
                ],
                "usage": {
                    "prompt_tokens": 110,
                    "completion_tokens": 50,
                    "completion_tokens_details": {"reasoning_tokens": 20},
                },
            },
        ]
    )
    ledger = UsageLedger()
    wrapped = wrap_llm_with_usage(
        lambda msgs, tools, allow_tools, role: call_llm_api(
            provider="openrouter",
            model="test-model",
            api_key="test-key",
            base_url=None,
            max_tokens=1024,
            reasoning_effort="medium",
            routing="nitro",
            agent_role=role,
            messages=msgs,
            allow_tools=allow_tools,
            tool_specs=tools,
        ),
        ledger,
    )
    out = wrapped([{"role": "user", "content": "hi"}], [], True, "coder")
    assert out["content"] == "ok"
    assert sent_efforts == ["medium", "low"]
    assert ledger.prompt_tokens == 210
    assert ledger.completion_tokens == 250
    assert ledger.reasoning_tokens == 200

    # Case 2: Double exhaustion raises after max 2 attempts (never 5x) and still bills failed usage.
    sent_efforts.clear()
    responses.extend(
        [
            {
                "choices": [
                    {
                        "finish_reason": "length",
                        "message": {"content": "", "reasoning": "cap 1"},
                    }
                ],
                "usage": {
                    "prompt_tokens": 300,
                    "completion_tokens": 400,
                    "completion_tokens_details": {"reasoning_tokens": 390},
                },
            },
            {
                "choices": [
                    {
                        "finish_reason": "length",
                        "message": {"content": "", "reasoning": "cap 2"},
                    }
                ],
                "usage": {
                    "prompt_tokens": 310,
                    "completion_tokens": 120,
                    "completion_tokens_details": {"reasoning_tokens": 115},
                },
            },
        ]
    )
    ledger2 = UsageLedger()
    wrapped2 = wrap_llm_with_usage(
        lambda msgs, tools, allow_tools, role: call_llm_api(
            provider="openrouter",
            model="test-model",
            api_key="test-key",
            base_url=None,
            max_tokens=1024,
            reasoning_effort="high",
            routing="nitro",
            agent_role=role,
            messages=msgs,
            allow_tools=allow_tools,
            tool_specs=tools,
        ),
        ledger2,
    )
    with pytest.raises(ReasoningExhaustedError):
        wrapped2([{"role": "user", "content": "plan"}], [], True, "strategist")
    assert sent_efforts == ["high", "low"]
    assert ledger2.prompt_tokens == 610
    assert ledger2.completion_tokens == 520
    assert ledger2.reasoning_tokens == 505


def test_coder_session_resets_messages_per_iteration_with_attempt_ledger(
    tmp_path: Path,
) -> None:
    db_path = str(tmp_path / "reset.duckdb")
    ws_dir = tmp_path / "ws"
    materialize_policy(PolicySnapshot(policy_code=POLICY_BASE), ws_dir)
    store = RunStore(db_path=db_path)
    base_runs = [_make_run(run_id="b1", seed=1, primary_metric=1.0, steps=60)]
    tools = WorkspaceTools(
        workspace_dir=ws_dir,
        run_store=store,
        cohort_runs=base_runs,
        smoke_steps=0,
        auto_validate=False,
    )
    contract = GenerationContract(
        strategic_brief="Replace WAIT with movement.",
        target_cliff_id="c1",
        contract_code=DEFAULT_CAPABILITY_CONTRACT_CODE,
    )

    observed_start_lengths: list[int] = []
    observed_user_prompts: list[str] = []
    iter_turn: dict[str, int] = {"it": 0, "turn": 0}

    def coder_llm(
        messages: list[dict[str, Any]],
        _tool_specs: list[dict[str, Any]],
        _allow_tools: bool,
        _agent_role: str,
    ) -> dict[str, Any]:
        # First turn of each step() has only [system, user].
        if len(messages) == 2:
            iter_turn["it"] += 1
            iter_turn["turn"] = 0
            observed_start_lengths.append(len(messages))
            assert any(
                "<!-- LOX_CACHE_BREAKPOINT -->" in str(m.get("content", ""))
                for m in messages[:2]
            )
            observed_user_prompts.append(str(messages[1].get("content", "")))
        iter_turn["turn"] += 1
        it = iter_turn["it"]
        t = iter_turn["turn"]

        if it == 1 and t == 1:
            return {
                "content": "",
                "tool_calls": [
                    {
                        "id": "h1",
                        "function": {
                            "name": "record_hypotheses",
                            "arguments": json.dumps(
                                {"hypotheses": ["H1: stuck", "H2: idle"]}
                            ),
                        },
                    },
                    {
                        "id": "e1",
                        "function": {
                            "name": "python_slice_logs",
                            "arguments": json.dumps({"code": "print(len(runs))"}),
                        },
                    },
                ],
            }
        if it == 1 and t == 2:
            return {
                "content": "",
                "tool_calls": [
                    {
                        "id": "w1",
                        "function": {
                            "name": "write_file",
                            "arguments": json.dumps(
                                {"path": "policy.py", "content": POLICY_BETTER}
                            ),
                        },
                    }
                ],
            }
        if it == 2 and t == 1:
            # Direct refinement edit on iteration 2 without repeating record_hypotheses.
            return {
                "content": "",
                "tool_calls": [
                    {
                        "id": "w2",
                        "function": {
                            "name": "write_file",
                            "arguments": json.dumps(
                                {
                                    "path": "policy.py",
                                    "content": POLICY_BETTER + "\n# iter 2\n",
                                }
                            ),
                        },
                    }
                ],
            }
        if it == 3 and t == 1:
            return {
                "content": "",
                "tool_calls": [
                    {
                        "id": "w3",
                        "function": {
                            "name": "write_file",
                            "arguments": json.dumps(
                                {
                                    "path": "policy.py",
                                    "content": POLICY_BETTER + "\n# iter 3\n",
                                }
                            ),
                        },
                    }
                ],
            }
        return {"content": "done"}

    session = DiagnosticianCoderSession(
        contract=contract,
        base_runs=base_runs,
        llm_fn=coder_llm,
        max_turns_per_step=4,
    )

    out1 = session.step(audit_findings=[], tools=tools)
    assert out1.workspace_changed is True
    session.record_attempt_outcome(
        iteration=1,
        policy_hash="hash_1",
        changed_files=out1.changed_files,
        dev_mean=1.0,
        contract_passed=False,
        contract_score=-1.0,
        outcome="contract_miss",
        notes="mean=1.00 < 2.00",
    )

    out2 = session.step(audit_findings=[], tools=tools, latest_runs=base_runs)
    assert out2.workspace_changed is True
    session.record_attempt_outcome(
        iteration=2,
        policy_hash="hash_2",
        changed_files=out2.changed_files,
        dev_mean=1.2,
        contract_passed=False,
        contract_score=-0.8,
        outcome="contract_miss",
        notes="mean=1.20 < 2.00",
    )

    out3 = session.step(audit_findings=[], tools=tools, latest_runs=base_runs)
    assert out3.workspace_changed is True

    assert observed_start_lengths == [2, 2, 2]
    assert "### Attempt Ledger" in observed_user_prompts[1]
    assert "contract_miss" in observed_user_prompts[1]
    assert "mean=1.20 < 2.00" in observed_user_prompts[2]


def test_orchestrator_skips_auditor_on_clean_contract_miss_and_stops_on_plateau(
    tmp_path: Path,
) -> None:
    db_path = str(tmp_path / "plateau.duckdb")
    ws_dir = tmp_path / "ws_plateau"
    base_snap = PolicySnapshot(policy_code=POLICY_BASE)
    materialize_policy(base_snap, ws_dir)
    store = RunStore(db_path=db_path)
    arch = TemperingArchive(base_snap, db_path=db_path)

    unreachable_contract = """
def evaluate_contract(cohort_runs, base_runs):
    mean_r = sum(float(r['primary_metric']) for r in cohort_runs) / max(1, len(cohort_runs))
    return {'score': mean_r - 99.0, 'passed': mean_r >= 99.0, 'details': f'mean={mean_r:.2f}'}
""".strip()

    def strat_llm(
        _messages: list[dict[str, Any]],
        _tool_specs: list[dict[str, Any]],
        _allow_tools: bool,
        _agent_role: str,
    ) -> dict[str, Any]:
        return {
            "content": "",
            "tool_calls": [
                {
                    "id": "sc1",
                    "function": {
                        "name": "submit_contract",
                        "arguments": json.dumps(
                            {
                                "strategic_brief": "plateau check",
                                "target_cliff_id": "",
                                "contract_code": unreachable_contract,
                            }
                        ),
                    },
                }
            ],
        }

    aud_calls = {"n": 0}

    def aud_llm(
        _messages: list[dict[str, Any]],
        _tool_specs: list[dict[str, Any]],
        _allow_tools: bool,
        _agent_role: str,
    ) -> dict[str, Any]:
        aud_calls["n"] += 1
        return {
            "content": "",
            "tool_calls": [
                {
                    "id": "au1",
                    "function": {
                        "name": "submit_audit",
                        "arguments": json.dumps({"findings": [], "summary": "ok"}),
                    },
                }
            ],
        }

    coder_iters = {"n": 0}

    def coder_llm(
        messages: list[dict[str, Any]],
        _tool_specs: list[dict[str, Any]],
        _allow_tools: bool,
        _agent_role: str,
    ) -> dict[str, Any]:
        if len(messages) == 2:
            coder_iters["n"] += 1
            it = coder_iters["n"]
            if it == 1:
                return {
                    "content": "",
                    "tool_calls": [
                        {
                            "id": f"h_{it}",
                            "function": {
                                "name": "record_hypotheses",
                                "arguments": json.dumps(
                                    {"hypotheses": ["H1: nav", "H2: idle"]}
                                ),
                            },
                        },
                        {
                            "id": f"ev_{it}",
                            "function": {
                                "name": "python_slice_logs",
                                "arguments": json.dumps({"code": "print(len(runs))"}),
                            },
                        },
                    ],
                }
            return {
                "content": "",
                "tool_calls": [
                    {
                        "id": f"wf_{it}",
                        "function": {
                            "name": "write_file",
                            "arguments": json.dumps(
                                {
                                    "path": "policy.py",
                                    "content": POLICY_BETTER + f"\n# attempt {it}\n",
                                }
                            ),
                        },
                    }
                ],
            }
        # Follow-up turn within iteration 1 writes policy.py; subsequent turns finish.
        if coder_iters["n"] == 1 and len(messages) >= 3:
            return {
                "content": "",
                "tool_calls": [
                    {
                        "id": "wf_1",
                        "function": {
                            "name": "write_file",
                            "arguments": json.dumps(
                                {"path": "policy.py", "content": POLICY_BETTER}
                            ),
                        },
                    }
                ],
            }
        return {"content": "done"}

    pool = _SyntheticEvalPool(lambda _code, _seed: 1.0)
    orch = Orchestrator(
        archive=arch,
        run_store=store,
        eval_pool=pool,  # type: ignore[arg-type]
        strategist=ProactiveStrategist(strat_llm),
        auditor=ExecutionAuditor(aud_llm),
        coder_llm_fn=coder_llm,
        workspace_dir=ws_dir,
        config=OrchestratorConfig(
            max_inner_iters=6,
            plateau_patience=2,
            coder_max_turns_per_step=3,
            base_seeds_n=4,
            dev_seeds_n=4,
            evalue_batch_size=8,
            evalue_max_n=32,
            smoke_steps=10,
        ),
    )
    summary = orch.run_generation(1)
    assert aud_calls["n"] == 0
    assert summary.inner_exit_reason == "PLATEAU"
    assert summary.inner_iterations < 6
    assert summary.promoted is False


def test_aborted_generation_persists_usage_and_does_not_advance_auto_resume(
    tmp_path: Path,
) -> None:
    from scripts.run_lox import _resolve_start_gen

    db_path = str(tmp_path / "aborted.duckdb")
    ws_dir = tmp_path / "ws_abort"
    base_snap = PolicySnapshot(policy_code=POLICY_BASE)
    materialize_policy(base_snap, ws_dir)
    store = RunStore(db_path=db_path)
    arch = TemperingArchive(base_snap, db_path=db_path)

    def strat_llm(
        _messages: list[dict[str, Any]],
        _tool_specs: list[dict[str, Any]],
        _allow_tools: bool,
        _agent_role: str,
    ) -> dict[str, Any]:
        return {
            "content": "",
            "_usage": {"prompt_tokens": 120, "completion_tokens": 30},
            "tool_calls": [
                {
                    "id": "sc1",
                    "function": {
                        "name": "submit_contract",
                        "arguments": json.dumps(
                            {
                                "strategic_brief": "abort test",
                                "target_cliff_id": "",
                                "contract_code": DEFAULT_CAPABILITY_CONTRACT_CODE,
                            }
                        ),
                    },
                }
            ],
        }

    def exploding_coder(
        _messages: list[dict[str, Any]],
        _tool_specs: list[dict[str, Any]],
        _allow_tools: bool,
        _agent_role: str,
    ) -> dict[str, Any]:
        raise RuntimeError("synthetic LLM crash")

    pool = _SyntheticEvalPool(lambda _code, _seed: 1.0)
    orch = Orchestrator(
        archive=arch,
        run_store=store,
        eval_pool=pool,  # type: ignore[arg-type]
        strategist=ProactiveStrategist(strat_llm),
        auditor=ExecutionAuditor(lambda *a: {"content": '{"findings": []}'}),
        coder_llm_fn=exploding_coder,
        workspace_dir=ws_dir,
        config=OrchestratorConfig(
            max_inner_iters=2,
            coder_max_turns_per_step=2,
            base_seeds_n=4,
            dev_seeds_n=4,
            evalue_batch_size=8,
            evalue_max_n=32,
            smoke_steps=10,
        ),
    )

    with pytest.raises(RuntimeError, match="synthetic LLM crash"):
        orch.run_generation(1)

    with connect_db(db_path, read_only=True) as con:
        row = con.execute(
            "SELECT inner_exit_reason, usage_json FROM generations WHERE gen_idx = 1"
        ).fetchone()
    assert row is not None
    assert str(row[0]) == "ABORTED:RuntimeError"
    usage = json.loads(str(row[1]))
    assert int(usage.get("prompt_tokens", 0)) >= 120
    assert int(usage.get("completion_tokens", 0)) >= 30
    assert _resolve_start_gen(db_path, None, False) == 1


def test_polystrata_url_normalization_and_localhost_auth_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import httpx

    from lox.author.llm_client import (
        call_llm_api,
        probe_openai_compat_models,
        resolve_api_key,
        resolve_chat_completions_url,
    )

    monkeypatch.delenv("POLYSTRATA_BASE_URL", raising=False)
    monkeypatch.delenv("STRATA_BASE_URL", raising=False)
    monkeypatch.delenv("POLYSTRATA_API_KEY", raising=False)
    monkeypatch.delenv("STRATA_API_KEY", raising=False)
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-secret")

    # Polystrata must not inherit unrelated OPENROUTER_API_KEY
    assert resolve_api_key("polystrata") == ""
    assert (
        resolve_chat_completions_url("polystrata")
        == "http://127.0.0.1:8080/v1/chat/completions"
    )
    assert (
        resolve_chat_completions_url("polystrata", "http://127.0.0.1:9000/v1")
        == "http://127.0.0.1:9000/v1/chat/completions"
    )
    assert (
        resolve_chat_completions_url("polystrata", "http://localhost:8082")
        == "http://localhost:8082/v1/chat/completions"
    )
    assert (
        resolve_chat_completions_url(
            "polystrata", "http://127.0.0.1:8080/v1/chat/completions"
        )
        == "http://127.0.0.1:8080/v1/chat/completions"
    )

    captured: list[dict[str, Any]] = []

    class _FakeResp:
        status_code: int = 200
        text: str = ""

        def __init__(self, payload: dict[str, Any]) -> None:
            self._payload = payload

        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict[str, Any]:
            return self._payload

    class _FakeClient:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            pass

        def __enter__(self) -> "_FakeClient":
            return self

        def __exit__(self, *args: Any) -> None:
            return None

        def post(
            self, url: str, headers: dict[str, str], json: dict[str, Any]
        ) -> _FakeResp:
            captured.append({"url": url, "headers": headers, "json": json})
            return _FakeResp(
                {
                    "choices": [{"message": {"content": "hello local"}}],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 5},
                }
            )

        def get(self, url: str, headers: dict[str, str]) -> _FakeResp:
            captured.append({"get_url": url, "headers": headers})
            return _FakeResp({"data": [{"id": "Qwen4-35B-A3B"}]})

    monkeypatch.setattr(httpx, "Client", _FakeClient)

    out = call_llm_api(
        provider="polystrata",
        model="Qwen4-35B-A3B",
        api_key="",
        base_url="http://127.0.0.1:8080/v1",
        max_tokens=2048,
        reasoning_effort="none",
        routing="",
        agent_role="coder",
        messages=[{"role": "user", "content": "hi"}],
        allow_tools=False,
    )
    assert out["content"] == "hello local"
    assert captured[0]["url"] == "http://127.0.0.1:8080/v1/chat/completions"
    assert captured[0]["headers"]["Authorization"] == "Bearer polystrata-local"
    assert captured[0]["json"]["reasoning_effort"] == "off"

    models = probe_openai_compat_models("polystrata", "http://127.0.0.1:8080/v1")
    assert models == ["Qwen4-35B-A3B"]
    assert captured[1]["get_url"] == "http://127.0.0.1:8080/v1/models"


def test_polystrata_think_tag_stripping_and_reasoning_effort_stepdown(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import httpx

    from lox.author.llm_client import call_llm_api

    sent_payloads: list[dict[str, Any]] = []
    responses: list[tuple[int, dict[str, Any]]] = [
        # Attempt 1: truncated inside unclosed <think> -> ReasoningExhaustedError, retry at low!
        (
            200,
            {
                "choices": [
                    {
                        "finish_reason": "length",
                        "message": {"content": "<think>deep thought without end..."},
                    }
                ],
                "usage": {"prompt_tokens": 50, "completion_tokens": 100},
            },
        ),
        # Attempt 2: retried at low, emits <think>...</think> + clean answer
        (
            200,
            {
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {
                            "content": '<think>concise check</think>\n\n{"ok": true}'
                        },
                    }
                ],
                "usage": {"prompt_tokens": 55, "completion_tokens": 30},
            },
        ),
    ]

    class _FakeResp:
        def __init__(self, status_code: int, payload: dict[str, Any]) -> None:
            self.status_code = status_code
            self._payload = payload
            self.text = json.dumps(payload)

        def raise_for_status(self) -> None:
            if self.status_code >= 400:
                raise httpx.HTTPStatusError(
                    "err",
                    request=httpx.Request(
                        "POST", "http://127.0.0.1:8080/v1/chat/completions"
                    ),
                    response=httpx.Response(self.status_code),
                )

        def json(self) -> dict[str, Any]:
            return self._payload

    class _FakeClient:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            pass

        def __enter__(self) -> "_FakeClient":
            return self

        def __exit__(self, *args: Any) -> None:
            return None

        def post(
            self, _url: str, headers: dict[str, str], json: dict[str, Any]
        ) -> _FakeResp:
            _ = headers
            sent_payloads.append(dict(json))
            code, body = responses.pop(0)
            return _FakeResp(code, body)

    monkeypatch.setattr(httpx, "Client", _FakeClient)

    out = call_llm_api(
        provider="polystrata",
        model="Qwen4-35B-A3B",
        api_key="",
        base_url=None,
        max_tokens=2048,
        reasoning_effort="high",
        routing="",
        agent_role="coder",
        messages=[{"role": "user", "content": "check"}],
        allow_tools=False,
    )
    assert [p.get("reasoning_effort") for p in sent_payloads] == ["high", "low"]
    assert out["content"] == '{"ok": true}'
    assert out["_reasoning"] == "concise check"
    assert len(out["_retry_usages"]) == 1


def test_context_window_compaction_and_polystrata_400_recovery(
    tmp_path: Path, monkeypatch: Any
) -> None:
    """Verifies max_prompt_chars budget enforcement, SQL char cap, and context-400 message shrinkage without altering max_tokens."""
    import httpx

    from lox.author.llm_client import call_llm_api, compact_messages_blockwise

    # 1. compact_messages_blockwise enforces max_prompt_chars even inside <10 turns
    msgs: list[dict[str, Any]] = [
        {"role": "system", "content": "SYS"},
        {"role": "user", "content": "TASK"},
    ]
    for i in range(4):
        tc_id = f"tc_{i}"
        msgs.append(
            {
                "role": "assistant",
                "content": "",
                "reasoning_content": "R" * 20_000,
                "tool_calls": [
                    {
                        "id": tc_id,
                        "type": "function",
                        "function": {"name": "query_wiki", "arguments": "{}"},
                    }
                ],
            }
        )
        msgs.append(
            {
                "role": "tool",
                "tool_call_id": tc_id,
                "name": "query_wiki",
                "content": f"WIKI_{i}_" + ("X" * 30_000),
            }
        )
    comp, _anchor = compact_messages_blockwise(msgs, max_prompt_chars=40_000)
    total_chars = sum(
        len(str(m.get("content") or "")) + len(str(m.get("reasoning_content") or ""))
        for m in comp
    )
    assert total_chars <= 40_000
    assert comp[0]["content"] == "SYS"
    assert comp[1]["content"] == "TASK"

    # 2. call_llm_api recovers from PolyStrata 400 context overflow by compacting messages ONLY (max_tokens unchanged)
    sent_payloads: list[dict[str, Any]] = []
    responses = [
        (
            400,
            {
                "error": {
                    "message": "request exceeds the context window: the prompt (130575 tokens) leaves 489 of the 131072-token context"
                }
            },
        ),
        (
            200,
            {
                "choices": [{"message": {"role": "assistant", "content": "fixed"}}],
                "usage": {"prompt_tokens": 2000, "completion_tokens": 10},
            },
        ),
    ]

    class _FakeResp:
        def __init__(self, code: int, body: dict[str, Any]) -> None:
            self.status_code = code
            self._body = body
            self.text = json.dumps(body)

        def json(self) -> dict[str, Any]:
            return self._body

        def raise_for_status(self) -> None:
            if self.status_code >= 400:
                raise httpx.HTTPStatusError(
                    f"HTTP {self.status_code}",
                    request=httpx.Request(
                        "POST", "http://127.0.0.1:8080/v1/chat/completions"
                    ),
                    response=self,  # type: ignore[arg-type]
                )

    class _FakeClient:
        def __init__(self, timeout: Any = None) -> None:
            _ = timeout

        def __enter__(self) -> _FakeClient:
            return self

        def __exit__(self, *args: Any) -> None:
            return None

        def post(
            self, url: str, headers: Any = None, json: dict[str, Any] = {}
        ) -> _FakeResp:  # noqa: B006
            _ = url, headers
            sent_payloads.append(dict(json))
            code, body = responses.pop(0)
            return _FakeResp(code, body)

    monkeypatch.setattr(httpx, "Client", _FakeClient)
    out = call_llm_api(
        provider="polystrata",
        model="Qwen4-35B-A3B",
        api_key="",
        base_url=None,
        max_tokens=32768,
        reasoning_effort="medium",
        routing="",
        agent_role="diagnostician_coder_it4",
        messages=msgs,
        allow_tools=True,
    )
    assert out["content"] == "fixed"
    assert len(sent_payloads) == 2
    # max_tokens MUST remain untouched across context-overflow recovery
    assert sent_payloads[0]["max_tokens"] == 32768
    assert sent_payloads[1]["max_tokens"] == 32768
    assert len(json.dumps(sent_payloads[1]["messages"])) < len(
        json.dumps(sent_payloads[0]["messages"])
    )

    # 3. RunStore.query_sql bounds oversized result sets cleanly
    db_path = str(tmp_path / "sqlcap.duckdb")
    store = RunStore(db_path=db_path)
    big_runs = [
        _make_run(run_id=f"r_{i}", seed=i, primary_metric=2.0) for i in range(40)
    ]
    for r in big_runs:
        r.penultimate_state["huge"] = "Z" * 1000
    store.save_cohort(big_runs, cohort_id="c", generation=1)
    sql_res = store.query_sql(
        "SELECT run_id, penultimate_state_json FROM runs ORDER BY seed LIMIT 40",
        max_rows=50,
    )
    assert len(sql_res) <= 13_000
    assert "capped at 12000 chars" in sql_res or "truncated" in sql_res


def test_run_lox_parse_args_hybrid_provider_overrides() -> None:
    from scripts.run_lox import build_role_llm_configs, parse_args

    args = parse_args(
        [
            "--provider",
            "polystrata",
            "--model",
            "Qwen4-35B-A3B",
            "--base-url",
            "http://127.0.0.1:8080/v1",
            "--strategist-provider",
            "openrouter",
            "--strategist-model",
            "z-ai/glm-5.3-flash",
            "--routing",
            "nitro",
        ]
    )
    coder_cfg, strat_cfg, aud_cfg = build_role_llm_configs(args)
    assert coder_cfg.provider == "polystrata"
    assert coder_cfg.model == "Qwen4-35B-A3B"
    assert coder_cfg.base_url == "http://127.0.0.1:8080/v1"
    assert strat_cfg.provider == "openrouter"
    assert strat_cfg.model == "z-ai/glm-5.3-flash"
    # Hybrid override must not leak local PolyStrata base_url onto OpenRouter strategist.
    assert strat_cfg.base_url is None
    assert strat_cfg.routing == "nitro"
    assert aud_cfg.provider == "polystrata"
    assert aud_cfg.base_url == "http://127.0.0.1:8080/v1"


def test_eval_pool_reseed_makes_random_policy_deterministic() -> None:
    random_policy = """
import random
from lox.env.actions import Action

class Policy:
    def __init__(self):
        self._bias = random.randint(0, 100)

    def step(self, state):
        return random.choice([Action.NORTH, Action.SOUTH, Action.EAST, Action.WEST])
""".strip()
    noise_policy = """
import random
from lox.env.actions import Action

class Policy:
    def step(self, state):
        for _ in range(17):
            random.random()
        return Action.WAIT
""".strip()

    pool = PersistentEvalPool(workers=1, max_steps=15)
    try:
        seeds = [101, 102, 103, 104]
        run_a = pool.evaluate(
            policy_code=random_policy,
            seeds=seeds,
            max_steps=15,
            cohort_id="det_a",
            store_replay_bytes=True,
        )
        # Perturb worker global RNG in between
        pool.evaluate(
            policy_code=noise_policy,
            seeds=[901, 902, 903],
            max_steps=15,
            cohort_id="det_noise",
            store_replay_bytes=False,
        )
        run_b = pool.evaluate(
            policy_code=random_policy,
            seeds=list(reversed(seeds)),
            max_steps=15,
            cohort_id="det_b",
            store_replay_bytes=True,
        )
        by_seed_a = {r.seed: r for r in run_a}
        by_seed_b = {r.seed: r for r in run_b}
        for s in seeds:
            assert by_seed_a[s].action_bytes == by_seed_b[s].action_bytes
            assert by_seed_a[s].steps == by_seed_b[s].steps
            assert by_seed_a[s].primary_metric == by_seed_b[s].primary_metric
    finally:
        pool.close()


def test_orchestrator_skips_duplicate_hash_eval_and_picks_best_hot_finalist(
    tmp_path: Path,
) -> None:
    db_path = str(tmp_path / "hot_dedup.duckdb")
    ws_dir = tmp_path / "ws_hot_dedup"
    base_snap = PolicySnapshot(policy_code=POLICY_BASE)
    materialize_policy(base_snap, ws_dir)
    store = RunStore(db_path=db_path)
    arch = TemperingArchive(base_snap, db_path=db_path, initial_primary=4.0)
    # Trigger HOT track immediately
    arch.gens_since_promotion = 2

    pol_ok = POLICY_BASE + "\n# marker_ok\n"
    pol_bad = POLICY_BASE + "\n# marker_bad\n"

    def score_fn(code: str, _seed: int) -> float:
        if "marker_ok" in code:
            return 3.9  # d = -0.10 vs 4.0 (REJECT_MAX_N, mild negative)
        if "marker_bad" in code:
            return 3.0  # d = -1.00 vs 4.0 (REJECT_FUTILITY, worse finalist)
        return 4.0

    pool = _SyntheticEvalPool(score_fn)

    # Contract picks pol_bad as contract-score winner (f_idx=0) and pol_ok as higher mean (f_idx=1);
    # HOT must still choose pol_ok (-0.10) over pol_bad (-1.00).
    unreach_contract = """
def evaluate_contract(cohort, baseline):
    mean_c = sum(float(r['primary_metric']) for r in cohort) / max(1, len(cohort))
    return {'passed': mean_c >= 99.0, 'score': 5.0 if abs(mean_c - 3.0) < 0.05 else mean_c, 'details': 'unreach'}
""".strip()

    def strat_llm_2(*_a: Any) -> dict[str, Any]:
        return {
            "content": "",
            "tool_calls": [
                {
                    "id": "sc1",
                    "function": {
                        "name": "submit_contract",
                        "arguments": json.dumps(
                            {
                                "strategic_brief": "hot dedup",
                                "target_cliff_id": "",
                                "contract_code": unreach_contract,
                            }
                        ),
                    },
                }
            ],
        }

    iters = {"n": 0}
    saw_dup_finding = {"ok": False}

    def coder_llm(
        messages: list[dict[str, Any]],
        _ts: list[dict[str, Any]],
        _at: bool,
        _role: str,
    ) -> dict[str, Any]:
        if len(messages) == 2:
            iters["n"] += 1
            if (
                "duplicate policy hash" in str(messages[1].get("content", "")).lower()
                or "already evaluated" in str(messages[1].get("content", "")).lower()
            ):
                saw_dup_finding["ok"] = True
            it = iters["n"]
            if it == 1:
                return {
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "h1",
                            "function": {
                                "name": "record_hypotheses",
                                "arguments": json.dumps(
                                    {"hypotheses": ["H1: a", "H2: b"]}
                                ),
                            },
                        },
                        {
                            "id": "ev1",
                            "function": {
                                "name": "python_slice_logs",
                                "arguments": json.dumps({"code": "print(len(runs))"}),
                            },
                        },
                    ],
                }
            if it == 2:
                return {
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "w2",
                            "function": {
                                "name": "write_file",
                                "arguments": json.dumps(
                                    {"path": "policy.py", "content": pol_bad}
                                ),
                            },
                        }
                    ],
                }
            if it == 3:
                # Re-writes exact pol_ok hash (simulating revert without new edit) -> must NOT re-eval!
                return {
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "w3",
                            "function": {
                                "name": "write_file",
                                "arguments": json.dumps(
                                    {"path": "policy.py", "content": pol_ok}
                                ),
                            },
                        }
                    ],
                }
            return {"content": "done"}
        if iters["n"] == 1 and len(messages) >= 3:
            return {
                "content": "",
                "tool_calls": [
                    {
                        "id": "w1",
                        "function": {
                            "name": "write_file",
                            "arguments": json.dumps(
                                {"path": "policy.py", "content": pol_ok}
                            ),
                        },
                    }
                ],
            }
        return {"content": "done"}

    dev_eval_calls = {"n": 0}
    orig_eval = pool.evaluate

    def tracked_eval(**kwargs: Any) -> list[RunRecord]:
        cid = str(kwargs.get("cohort_id", ""))
        if cid.startswith("dev_"):
            dev_eval_calls["n"] += 1
        return orig_eval(**kwargs)

    pool.evaluate = tracked_eval  # type: ignore[method-assign]

    orch = Orchestrator(
        archive=arch,
        run_store=store,
        eval_pool=pool,  # type: ignore[arg-type]
        strategist=ProactiveStrategist(strat_llm_2),
        auditor=ExecutionAuditor(lambda *a: {"content": '{"findings": []}'}),
        coder_llm_fn=coder_llm,
        workspace_dir=ws_dir,
        config=OrchestratorConfig(
            max_inner_iters=4,
            plateau_patience=3,
            coder_max_turns_per_step=3,
            base_seeds_n=4,
            dev_seeds_n=4,
            evalue_gate_method="gs_t",
            evalue_batch_size=16,
            evalue_max_n=64,
            smoke_steps=10,
        ),
    )
    summary = orch.run_generation(1)
    assert summary.track == "HOT"
    # Only it1 (pol_ok) and it2 (pol_bad) evaluated; it3 duplicate skipped!
    assert dev_eval_calls["n"] == 2
    assert saw_dup_finding["ok"] is True
    assert summary.hot_updated is False


def test_strategist_turn_budget_nudge_and_hot_excess_floor(tmp_path: Path) -> None:
    from lox.analytics.unsupervised import build_transition_dag, compute_hazard_cliffs
    from lox.author.roles import DEFAULT_CAPABILITY_CONTRACT_CODE, ProactiveStrategist
    from lox.db.run_store import RunStore
    from lox.engine.archive import ArchivedPolicy
    from lox.engine.evalue_gate import EValueVerdict
    from lox.engine.orchestrator import _hot_survives_valley

    ws_dir = tmp_path / "ws_strat_nudge"
    materialize_policy(PolicySnapshot(policy_code=POLICY_BASE), ws_dir)
    store = RunStore(db_path=str(tmp_path / "strat_nudge.duckdb"))
    base_runs = [_make_run(run_id="r1", seed=7, primary_metric=1.5, steps=80)]
    tools = WorkspaceTools(
        workspace_dir=ws_dir,
        run_store=store,
        cohort_runs=base_runs,
        auto_validate=False,
    )

    seen_turn_tools: list[list[str]] = []
    seen_notices: list[str] = []

    def strat_llm(
        messages: list[dict[str, Any]],
        tool_specs: list[dict[str, Any]],
        _allow_tools: bool,
        _agent_role: str,
    ) -> dict[str, Any]:
        for i in range(1, len(messages)):
            assert not (
                messages[i - 1].get("role") == "user"
                and messages[i].get("role") == "user"
            )
        t_names = [str((s.get("function") or {}).get("name") or "") for s in tool_specs]
        seen_turn_tools.append(t_names)
        last_content = str(messages[-1].get("content") or "")
        if "Final turn:" in last_content or "Budget notice:" in last_content:
            seen_notices.append(last_content)
        turn_idx = len(seen_turn_tools)
        if turn_idx < 4:
            return {
                "content": "",
                "tool_calls": [
                    {
                        "id": f"lf_{turn_idx}",
                        "function": {"name": "list_files", "arguments": "{}"},
                    }
                ],
            }
        return {
            "content": "",
            "tool_calls": [
                {
                    "id": "sc_final",
                    "function": {
                        "name": "submit_contract",
                        "arguments": json.dumps(
                            {
                                "strategic_brief": "Target door opening.",
                                "target_cliff_id": "",
                                "contract_code": DEFAULT_CAPABILITY_CONTRACT_CODE,
                            }
                        ),
                    },
                }
            ],
        }

    arch_pol = ArchivedPolicy.from_snapshot(PolicySnapshot(policy_code=POLICY_BASE))
    contract = ProactiveStrategist(strat_llm, max_turns=4).plan(
        mode="CAPABILITY",
        parent_policy=arch_pol,
        hazard_cliffs=compute_hazard_cliffs(base_runs),
        transition_dag=build_transition_dag(base_runs),
        tools=tools,
        base_runs=base_runs,
    )
    assert contract.strategic_brief == "Target door opening."
    assert len(seen_turn_tools) == 4
    assert seen_turn_tools[-1] == ["submit_contract"]
    assert any("Budget notice:" in n for n in seen_notices)
    assert any("Final turn:" in n for n in seen_notices)

    def _verdict(cand_p: float) -> EValueVerdict:
        return EValueVerdict(
            status="REJECT_FUTILITY",
            wealth=1.0,
            reverse_wealth=10.0,
            n_pairs=32,
            wins=0,
            losses=5,
            ties=27,
            mean_delta=cand_p - 1.42,
            cand_mean_primary=cand_p,
            inc_mean_primary=1.42,
            cand_exceptions=0,
            inc_exceptions=0,
            reason="test",
        )

    assert _hot_survives_valley(_verdict(1.0), 1.42, 0.50) is False
    assert _hot_survives_valley(_verdict(1.25), 1.42, 0.50) is True
    assert _hot_survives_valley(_verdict(2.8), 4.0, 0.50) is True


def test_permissive_gate_allows_stepping_stones_and_blocks_catastrophic_drops() -> None:
    from lox.engine.evalue_gate import evaluate_permissive_guard

    def _cohort(prim: float, n: int = 32, stalls: int = 0) -> list[RunRecord]:
        return [
            _make_run(
                run_id=f"r_{i}",
                seed=i + 1,
                primary_metric=prim,
                steps=50,
                terminal_reason="zero_turn_stall" if i < stalls else "death",
            )
            for i in range(n)
        ]

    # Modest valley passes; exact 0W-0L tie without secondary gain is blocked
    ok, _ = evaluate_permissive_guard(_cohort(1.30), _cohort(1.40))
    assert ok is True
    ok, msg = evaluate_permissive_guard(_cohort(1.40), _cohort(1.40))
    assert ok is False
    assert "0W-0L tie" in msg

    # Small 2-seed swing near 1.0 (1.02 vs 1.06) is NOT a catastrophic drop
    ok, _ = evaluate_permissive_guard(_cohort(1.02), _cohort(1.06))
    assert ok is True

    # Exact 0W-0L tie with increased stall rate fails (blocks g09-style drift)
    ok, msg = evaluate_permissive_guard(
        _cohort(1.00, n=24, stalls=4), _cohort(1.00, n=24, stalls=0)
    )
    assert ok is False
    assert "stall" in msg

    # Catastrophic collapse below excess-depth floor (min(1.40-0.15, 1.0 + 0.5*0.4) = 1.2) fails
    ok, msg = evaluate_permissive_guard(_cohort(1.00), _cohort(1.40))
    assert ok is False
    assert "catastrophic drop" in msg

    # Big zero_turn_stall spike (> +5%) fails even if depth holds
    ok, msg = evaluate_permissive_guard(
        _cohort(1.40, n=20, stalls=8), _cohort(1.40, n=20, stalls=2)
    )
    assert ok is False
    assert "stall spike" in msg

    # Any exception fails
    bad_exc = _cohort(2.00, n=10)
    bad_exc[0] = _make_run(
        run_id="exc_0",
        seed=99,
        primary_metric=2.0,
        steps=10,
        terminal_reason="exception",
    )
    ok, msg = evaluate_permissive_guard(bad_exc, _cohort(1.40, n=10))
    assert ok is False
    assert "exception" in msg


def test_feature_incubation_and_scoped_focus_inlining(tmp_path: Path) -> None:
    from lox.author.workspace_tools import WorkspaceTools
    from lox.db.run_store import RunStore
    from lox.engine.orchestrator import Orchestrator, OrchestratorConfig

    ws = tmp_path / "ws_focus"
    sk_dir = ws / "skills"
    sk_dir.mkdir(parents=True)
    # Create >600 LOC across 3 files so full inline cap is exceeded
    (ws / "policy.py").write_text(
        "from skills.a import fn_a\nclass Policy:\n    def step(self, s):\n        return fn_a(s)\n",
        encoding="utf-8",
    )
    (sk_dir / "a.py").write_text(
        "def fn_a(s):\n    return 0\n" + ("\n# pad a" * 350),
        encoding="utf-8",
    )
    (sk_dir / "b.py").write_text(
        "def fn_b_unused():\n    return 1\n" + ("\n# pad b" * 350),
        encoding="utf-8",
    )
    store = RunStore(db_path=str(tmp_path / "focus.duckdb"))
    tools = WorkspaceTools(workspace_dir=ws, run_store=store)
    desc = tools.describe_workspace(focus_files={"skills/a.py"})
    assert "```python:policy.py" in desc
    assert "```python:skills/a.py" in desc
    assert "```python:skills/b.py" not in desc
    assert "fn_b_unused" in desc

    # Verify FEATURE incubation keeps an exception-free PICKUP candidate on HOT
    pol_feat = POLICY_BASE + "\n# PICKUP_FEAT\n"
    arch = TemperingArchive(
        PolicySnapshot(policy_code=POLICY_BASE),
        db_path=str(tmp_path / "inc.duckdb"),
        initial_primary=2.0,
    )
    arch.gens_since_promotion = 2

    class _FakePool:
        def evaluate(
            self,
            policy_code: str,
            seeds: list[int],
            skills: dict[str, str] | None = None,
            max_steps: int = 100,
            cohort_id: str = "",
            store_replay_bytes: bool = False,
            **_: Any,
        ) -> list[RunRecord]:
            is_feat = "PICKUP_FEAT" in policy_code
            return [
                RunRecord(
                    run_id=f"{cohort_id}_{s}",
                    policy_hash="feat" if is_feat else "base",
                    seed=s,
                    primary_metric=1.6 if is_feat else 2.0,
                    steps=40,
                    terminal_reason="death",
                    action_hist={"PICKUP": 3} if is_feat else {"WAIT": 10},
                )
                for s in seeds
            ]

    def strat_llm(*_: Any) -> dict[str, Any]:
        return {
            "content": "",
            "tool_calls": [
                {
                    "id": "sc1",
                    "function": {
                        "name": "submit_contract",
                        "arguments": json.dumps(
                            {
                                "strategic_brief": "Incubate PICKUP capability.",
                                "target_cliff_id": "",
                                "target_module": "skills/forage.py",
                                "target_action": "PICKUP",
                                "contract_code": DEFAULT_CAPABILITY_CONTRACT_CODE,
                            }
                        ),
                    },
                }
            ],
        }

    step_n = {"n": 0}

    def coder_llm(*_: Any) -> dict[str, Any]:
        step_n["n"] += 1
        if step_n["n"] == 1:
            return {
                "content": "",
                "tool_calls": [
                    {
                        "id": "h1",
                        "function": {
                            "name": "record_hypotheses",
                            "arguments": json.dumps({"hypotheses": ["H1: a", "H2: b"]}),
                        },
                    },
                    {
                        "id": "e1",
                        "function": {
                            "name": "python_slice_logs",
                            "arguments": json.dumps({"code": "print(len(runs))"}),
                        },
                    },
                    {
                        "id": "w1",
                        "function": {
                            "name": "write_file",
                            "arguments": json.dumps({"path": "policy.py", "content": pol_feat}),
                        },
                    },
                ],
            }
        return {"content": "Done."}

    orch = Orchestrator(
        archive=arch,
        run_store=store,
        eval_pool=_FakePool(),  # type: ignore[arg-type]
        strategist=ProactiveStrategist(strat_llm),
        auditor=ExecutionAuditor(lambda *a: {"content": '{"findings": []}'}),
        coder_llm_fn=coder_llm,
        workspace_dir=tmp_path / "ws_inc",
        config=OrchestratorConfig(
            max_inner_iters=1,
            base_seeds_n=4,
            dev_seeds_n=4,
            evalue_gate_method="permissive",
            evalue_batch_size=8,
            evalue_max_n=8,
            smoke_steps=10,
            feature_incubation_gens=2,
        ),
    )
    summary = orch.run_generation(1)
    assert summary.promoted is False
    assert summary.hot_updated is True
    assert arch.hot_replica.policy_hash == compute_policy_hash(pol_feat)
    assert arch.cold_trunk.policy_hash == compute_policy_hash(POLICY_BASE)
    assert orch._incubation_gens_left == 1


def test_pilot_exception_msg_and_hot_frontier_quality_floor(tmp_path: Path) -> None:
    from lox.engine._verification import build_pilot_failure_finding

    exc_run = RunRecord(
        run_id="p_exc_1",
        policy_hash="abc",
        seed=105001,
        primary_metric=1.0,
        steps=12,
        terminal_reason="exception",
        penultimate_state={"exception_msg": "ValueError: bad mask truth value"},
    )
    finding = build_pilot_failure_finding(pilot_runs=[exc_run], reg_result=None)
    assert finding.kind == "pilot_exception"
    assert "ValueError: bad mask truth value" in finding.observed_behavior
    assert "105001" in finding.observed_behavior

    # Verify HOT frontier fallback refuses Gen 0 or <0.75 * cold_trunk slots
    arch = TemperingArchive(
        PolicySnapshot(policy_code=POLICY_BASE),
        db_path=str(tmp_path / "floor.duckdb"),
        initial_primary=3.2,
    )
    low_pol = PolicySnapshot(policy_code=POLICY_BASE + "\n# LOW_FRONTIER\n")
    arch.maybe_insert_diverse_frontier(
        low_pol,
        EValueVerdict(
            status="REJECT_MAX_N",
            wealth=0.0,
            reverse_wealth=0.0,
            n_pairs=10,
            wins=0,
            losses=0,
            ties=10,
            mean_delta=-1.4,
            cand_mean_primary=1.8,
            inc_mean_primary=3.2,
            cand_exceptions=0,
            inc_exceptions=0,
            reason="old gen1",
        ),
        generation=1,
    )
    arch.gens_since_promotion = 4
    assert arch.get_parent("HOT").policy_hash == arch.hot_replica.policy_hash

    good_pol = PolicySnapshot(policy_code=POLICY_BASE + "\n# GOOD_FRONTIER\n")
    arch.maybe_insert_diverse_frontier(
        good_pol,
        EValueVerdict(
            status="REJECT_MAX_N",
            wealth=0.0,
            reverse_wealth=0.0,
            n_pairs=10,
            wins=0,
            losses=0,
            ties=10,
            mean_delta=-0.2,
            cand_mean_primary=2.8,
            inc_mean_primary=3.2,
            cand_exceptions=0,
            inc_exceptions=0,
            reason="strong alt",
        ),
        generation=3,
    )
    assert arch.get_parent("HOT").policy_hash == compute_policy_hash(good_pol.policy_code)
