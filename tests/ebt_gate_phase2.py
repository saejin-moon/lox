"""Stage 1A Blind Example-Based Test (EBT) Gate for Phase 2 LOX Control Plane.

Covers every boundary condition, error variant, performance optimization invariant,
verification floor, and overnight-safety guard in `SPEC_PHASE2.md` using only
`SPEC_PHASE2.md`, `lox/engine/phase2_contracts.py`, `.pyi` boundary stubs, and
untouched sibling modules.

All imports of the 6 Phase 2 target modules (`orchestrator`, `evalue_gate`, `roles`,
`pool`, `validate`, `compiler`) and `workspace_tools` are intentionally deferred
inside test functions/helpers so `ruff`, `pyright`, and `pytest --collect-only`
succeed cleanly in Stage 1.
"""

from __future__ import annotations

import inspect
import json
import subprocess
import time
from pathlib import Path
from typing import Any

import pytest

# ---------------------------------------------------------------------------
# Shared Synthetic Policy Fixtures & Helpers
# ---------------------------------------------------------------------------

_POLICY_MINIMAL = """\
from lox.env.actions import Action, key


class Policy:
    def observe_only(self, state):
        _ = state

    def step(self, state):
        if state.waiting_for_space:
            return Action.MORE
        if (
            state.in_menu
            or state.in_text_prompt
            or state.in_getobj_prompt
            or state.in_getdir_prompt
        ):
            return Action.ESC
        if state.in_yn_prompt:
            return key("n")
        return Action.WAIT
"""

_POLICY_BETTER = """\
from lox.env.actions import Action, key


class Policy:
    def observe_only(self, state):
        _ = state

    def step(self, state):
        if state.waiting_for_space:
            return Action.MORE
        if (
            state.in_menu
            or state.in_text_prompt
            or state.in_getobj_prompt
            or state.in_getdir_prompt
        ):
            return Action.ESC
        if state.in_yn_prompt:
            return key("n")
        # MARKER_BETTER
        return Action.EAST if (state.step_count % 2 == 0) else Action.WAIT
"""


def _build_sloc_policy(
    n_body_sloc: int,
    *,
    marker: str = "",
    comment_lines: int = 0,
    blank_lines: int = 0,
) -> str:
    """Build a valid single-file Policy with controlled SLOC and optional comments/blanks."""
    lines = [
        "from lox.env.actions import Action, key",
        "",
        "class Policy:",
        "    def step(self, state):",
    ]
    if marker:
        lines.append(f"        # {marker}")
    for i in range(comment_lines):
        lines.append(f"        # comment line {i}")
    for _ in range(blank_lines):
        lines.append("")

    prelude_sloc = 3  # from..., class..., def...
    tail_sloc = 7  # lines 106..112 appended below
    pad_count = max(0, n_body_sloc - prelude_sloc - tail_sloc)
    for i in range(pad_count):
        lines.append(f"        _v_{i} = {i}")

    lines.extend(
        [
            "        if state.waiting_for_space:",
            "            return Action.MORE",
            "        if state.in_menu or state.in_text_prompt:",
            "            return Action.ESC",
            "        if state.in_yn_prompt:",
            "            return key('n')",
            "        return Action.WAIT",
        ]
    )
    return "\n".join(lines) + "\n"


def _build_sloc_skill(n_sloc: int, fn_name: str = "choose_action") -> str:
    """Build a valid skills module with approximately `n_sloc` non-blank/comment lines."""
    lines = [
        "from lox.env.actions import Action",
        "",
        f"def {fn_name}(state):",
    ]
    pad_count = max(0, n_sloc - 4)
    for i in range(pad_count):
        lines.append(f"    _s_{i} = {i}")
    lines.extend(
        [
            "    _ = state",
            "    return Action.WAIT",
        ]
    )
    return "\n".join(lines) + "\n"


def _make_run(
    *,
    run_id: str,
    seed: int,
    primary_metric: float,
    policy_hash: str = "hash_default",
    steps: int = 80,
    terminal_reason: str = "death",
    aux_metrics: dict[str, float] | None = None,
    entropy_collapse_step: int | None = None,
) -> Any:
    from lox.core.records import RunRecord, pack_step_offsets

    return RunRecord(
        run_id=run_id,
        policy_hash=policy_hash,
        seed=int(seed),
        primary_metric=float(primary_metric),
        aux_metrics=dict(aux_metrics or {}),
        steps=int(steps),
        terminal_reason=terminal_reason,
        penultimate_state={"hp": 10, "max_hp": 14, "depth": 1},
        action_bytes=b"." * max(1, int(steps)),
        step_byte_offsets=pack_step_offsets(list(range(max(1, int(steps)) + 1))),
        entropy_collapse_step=entropy_collapse_step,
    )


class _RecordingPool:
    """Deterministic pool supporting `evaluate` (without `evaluate_batch`)."""

    def __init__(
        self,
        score_fn: Any,
        *,
        terminal_fn: Any | None = None,
        exc_fn: Any | None = None,
        collapse_fn: Any | None = None,
    ) -> None:
        self._score_fn = score_fn
        self._terminal_fn = terminal_fn
        self._exc_fn = exc_fn
        self._collapse_fn = collapse_fn
        self.evaluate_calls: list[dict[str, Any]] = []
        self.evaluate_batch_calls: list[list[dict[str, Any]]] = []
        self.evaluated_seeds_by_hash: dict[str, list[int]] = {}

    def _eval_one(
        self,
        policy_code: str,
        seed: int,
        skills: dict[str, str] | None,
        cohort_id: str,
    ) -> Any:
        from lox.core.records import compute_policy_hash

        p_hash = compute_policy_hash(policy_code, skills)
        self.evaluated_seeds_by_hash.setdefault(p_hash, []).append(int(seed))
        pm = float(self._score_fn(policy_code, int(seed), skills))
        term = (
            str(self._terminal_fn(policy_code, int(seed), skills))
            if self._terminal_fn is not None
            else "death"
        )
        exc_cnt = (
            int(self._exc_fn(policy_code, int(seed), skills))
            if self._exc_fn is not None
            else 0
        )
        collapse = (
            self._collapse_fn(policy_code, int(seed), skills)
            if self._collapse_fn is not None
            else None
        )
        aux = {"policy_exceptions": float(exc_cnt)} if exc_cnt > 0 else {}
        if exc_cnt > 0 and term == "death":
            term = "exception"
        return _make_run(
            run_id=f"{cohort_id}_{p_hash[:6]}_{seed}",
            seed=int(seed),
            primary_metric=pm,
            policy_hash=p_hash,
            terminal_reason=term,
            aux_metrics=aux,
            entropy_collapse_step=collapse,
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
    ) -> list[Any]:
        self.evaluate_calls.append(
            {
                "policy_code": policy_code,
                "seeds": list(seeds),
                "cohort_id": cohort_id,
                "max_steps": max_steps,
                "store_replay_bytes": store_replay_bytes,
                "trace_calls": trace_calls,
                "allow_menu_linger": allow_menu_linger,
                "steps_per_dlvl": steps_per_dlvl,
                "hard_max_steps": hard_max_steps,
            }
        )
        return [self._eval_one(policy_code, int(s), skills, cohort_id) for s in seeds]


class _BatchRecordingPool(_RecordingPool):
    """Deterministic pool supporting single-barrier `evaluate_batch`."""

    def evaluate_batch(self, tasks: list[dict[str, Any]]) -> list[Any]:
        self.evaluate_batch_calls.append([dict(t) for t in tasks])
        out: list[Any] = []
        for t in tasks:
            out.append(
                self._eval_one(
                    str(t["policy_code"]),
                    int(t["seed"]),
                    t.get("skills"),
                    str(t.get("run_id", "batch")),
                )
            )
        return out


class _LegacyStubPool:
    """Minimal Phase-1-compatible pool lacking `evaluate_batch` and `trace_calls`."""

    def __init__(self, score_fn: Any) -> None:
        self._score_fn = score_fn
        self.evaluate_calls: list[dict[str, Any]] = []
        self.evaluated_seeds_by_hash: dict[str, list[int]] = {}

    def evaluate(
        self,
        policy_code: str,
        seeds: list[int],
        skills: dict[str, str] | None = None,
        max_steps: int = 10_000,
        cohort_id: str = "",
        store_replay_bytes: bool = True,
    ) -> list[Any]:
        from lox.core.records import compute_policy_hash

        _ = (max_steps, store_replay_bytes)
        p_hash = compute_policy_hash(policy_code, skills)
        self.evaluate_calls.append({"policy_hash": p_hash, "seeds": list(seeds)})
        self.evaluated_seeds_by_hash.setdefault(p_hash, []).extend(
            int(s) for s in seeds
        )
        return [
            _make_run(
                run_id=f"{cohort_id}_{s}",
                seed=int(s),
                primary_metric=float(self._score_fn(policy_code, int(s), skills)),
                policy_hash=p_hash,
            )
            for s in seeds
        ]


def _make_strategist_llm(
    *,
    contract_code: str | None = None,
    brief: str = "Phase 2 test contract",
    cost: float = 0.0,
    on_call: Any | None = None,
) -> Any:
    def _llm(
        messages: list[dict[str, Any]],
        tool_specs: list[dict[str, Any]],
        allow_tools: bool,
        agent_role: str,
    ) -> dict[str, Any]:
        from lox.author.roles import DEFAULT_CAPABILITY_CONTRACT_CODE

        _ = (messages, tool_specs, allow_tools, agent_role)
        if on_call is not None:
            on_call()
        code = contract_code or DEFAULT_CAPABILITY_CONTRACT_CODE
        resp: dict[str, Any] = {
            "content": "",
            "tool_calls": [
                {
                    "id": "sc_1",
                    "function": {
                        "name": "submit_contract",
                        "arguments": json.dumps(
                            {
                                "strategic_brief": brief,
                                "target_cliff_id": "cliff_test",
                                "contract_code": code,
                            }
                        ),
                    },
                }
            ],
        }
        if cost > 0.0:
            resp["_usage"] = {
                "prompt_tokens": 100,
                "completion_tokens": 40,
                "cost": cost,
            }
        return resp

    return _llm


def _make_single_edit_coder_llm(
    target_policy_code: str,
    *,
    skills_to_write: dict[str, str] | None = None,
    files_to_delete: list[str] | None = None,
    cost: float = 0.0,
    captured_messages: list[list[dict[str, Any]]] | None = None,
) -> Any:
    """Returns a coder LLM that passes the diagnosis gate and writes `target_policy_code`."""
    state = {"turn": 0}

    def _llm(
        messages: list[dict[str, Any]],
        tool_specs: list[dict[str, Any]],
        allow_tools: bool,
        agent_role: str,
    ) -> dict[str, Any]:
        _ = (tool_specs, allow_tools, agent_role)
        if captured_messages is not None:
            captured_messages.append([dict(m) for m in messages])
        state["turn"] += 1
        t = state["turn"]
        usage = (
            {"prompt_tokens": 150, "completion_tokens": 60, "cost": cost}
            if cost > 0.0
            else None
        )
        if t == 1:
            resp: dict[str, Any] = {
                "content": "",
                "tool_calls": [
                    {
                        "id": "hyp_1",
                        "function": {
                            "name": "record_hypotheses",
                            "arguments": json.dumps(
                                {
                                    "hypotheses": [
                                        "H1: Baseline stalls on passive wait loop",
                                        "H2: Movement or skill split improves coverage",
                                    ]
                                }
                            ),
                        },
                    },
                    {
                        "id": "slice_1",
                        "function": {
                            "name": "python_slice_logs",
                            "arguments": json.dumps(
                                {"code": "print('count=', len(runs))"}
                            ),
                        },
                    },
                ],
            }
            if usage is not None:
                resp["_usage"] = usage
            return resp
        if t == 2:
            calls: list[dict[str, Any]] = []
            for idx, (s_name, s_code) in enumerate((skills_to_write or {}).items()):
                calls.append(
                    {
                        "id": f"ws_{idx}",
                        "function": {
                            "name": "write_file",
                            "arguments": json.dumps(
                                {"path": f"skills/{s_name}.py", "content": s_code}
                            ),
                        },
                    }
                )
            for idx, del_path in enumerate(files_to_delete or ()):
                calls.append(
                    {
                        "id": f"del_{idx}",
                        "function": {
                            "name": "delete_file",
                            "arguments": json.dumps({"path": del_path}),
                        },
                    }
                )
            calls.append(
                {
                    "id": "wp_1",
                    "function": {
                        "name": "write_file",
                        "arguments": json.dumps(
                            {"path": "policy.py", "content": target_policy_code}
                        ),
                    },
                }
            )
            resp2: dict[str, Any] = {"content": "", "tool_calls": calls}
            if usage is not None:
                resp2["_usage"] = usage
            return resp2
        # Reset turn counter for subsequent iterations in same generation
        state["turn"] = 0
        resp3: dict[str, Any] = {"content": "Updated workspace policy."}
        if usage is not None:
            resp3["_usage"] = usage
        return resp3

    return _llm


def _make_clean_auditor_llm(call_counter: list[int] | None = None) -> Any:
    def _llm(
        messages: list[dict[str, Any]],
        tool_specs: list[dict[str, Any]],
        allow_tools: bool,
        agent_role: str,
    ) -> dict[str, Any]:
        _ = (messages, tool_specs, allow_tools, agent_role)
        if call_counter is not None:
            call_counter[0] += 1
        return {
            "content": "",
            "tool_calls": [
                {
                    "id": "aud_1",
                    "function": {
                        "name": "submit_audit",
                        "arguments": json.dumps({"findings": []}),
                    },
                }
            ],
        }

    return _llm


# ===========================================================================
# 1. Mechanical Modularization SLOC Cap & Fast File Check (`validate.py`)
# ===========================================================================


@pytest.mark.unit
def test_validate_modularity_under_and_at_threshold_allows_single_file(
    tmp_path: Path,
) -> None:
    from lox.lang.validate import (
        check_workspace_modularity,
        close_smoke_harness_cache,
        validate_workspace,
    )

    try:
        # 250 SLOC single file -> allowed
        pol_250 = _build_sloc_policy(250)
        assert check_workspace_modularity(pol_250, {}) == []

        # Exact boundary 300 SLOC -> allowed (only triggers when total > 300)
        pol_300 = _build_sloc_policy(300)
        assert check_workspace_modularity(pol_300, {}) == []

        # 250 SLOC + 100 comment/blank lines (350 raw LOC, <= 300 SLOC) -> allowed
        pol_commented = _build_sloc_policy(250, comment_lines=60, blank_lines=40)
        assert len(pol_commented.splitlines()) > 300
        assert check_workspace_modularity(pol_commented, {}) == []

        ws = tmp_path / "ws_under"
        ws.mkdir()
        (ws / "policy.py").write_text(pol_commented, encoding="utf-8")
        res = validate_workspace(ws, smoke_steps=5)
        assert res.ok is True
        assert res.modularity_errors == []
    finally:
        close_smoke_harness_cache()


@pytest.mark.unit
def test_validate_modularity_rejects_oversized_policy_and_passes_when_split(
    tmp_path: Path,
) -> None:
    from lox.lang.validate import (
        check_workspace_modularity,
        close_smoke_harness_cache,
        validate_workspace,
    )

    try:
        oversized_pol = _build_sloc_policy(325)
        errs = check_workspace_modularity(oversized_pol, {})
        assert len(errs) >= 1
        assert any("policy.py" in e for e in errs)

        ws = tmp_path / "ws_split"
        ws.mkdir()
        (ws / "policy.py").write_text(oversized_pol, encoding="utf-8")

        res_bad = validate_workspace(ws, smoke_steps=5)
        assert res_bad.ok is False
        assert len(res_bad.modularity_errors) >= 1
        summary = res_bad.format_summary()
        assert "Modularity errors:" in summary
        assert "policy.py" in summary

        # Split into policy.py (170 SLOC) + skills/nav.py (170 SLOC) -> total > 300, each <= 300 -> PASS
        skill_code = _build_sloc_skill(170, fn_name="nav_step")
        split_pol = "import skills.nav as nav\n" + _build_sloc_policy(165).replace(
            "        return Action.WAIT", "        return nav.nav_step(state)"
        )
        assert check_workspace_modularity(split_pol, {"nav": skill_code}) == []

        (ws / "skills").mkdir()
        (ws / "skills" / "nav.py").write_text(skill_code, encoding="utf-8")
        (ws / "policy.py").write_text(split_pol, encoding="utf-8")

        res_ok = validate_workspace(ws, smoke_steps=5)
        assert res_ok.ok is True
        assert res_ok.modularity_errors == []
    finally:
        close_smoke_harness_cache()


@pytest.mark.unit
def test_validate_modularity_rejects_oversized_skill_and_respects_flags(
    tmp_path: Path,
) -> None:
    from lox.lang.validate import (
        check_workspace_modularity,
        close_smoke_harness_cache,
        validate_workspace,
    )

    try:
        small_pol = "import skills.combat as combat\n" + _POLICY_MINIMAL.replace(
            "        return Action.WAIT", "        return combat.fight(state)"
        )
        big_skill = _build_sloc_skill(320, fn_name="fight")
        errs = check_workspace_modularity(small_pol, {"combat": big_skill})
        assert len(errs) >= 1
        assert any("combat.py" in e for e in errs)

        ws = tmp_path / "ws_big_skill"
        ws.mkdir()
        (ws / "skills").mkdir()
        (ws / "policy.py").write_text(small_pol, encoding="utf-8")
        (ws / "skills" / "combat.py").write_text(big_skill, encoding="utf-8")

        res_bad = validate_workspace(ws, smoke_steps=5)
        assert res_bad.ok is False
        assert any("combat.py" in e for e in res_bad.modularity_errors)

        res_relaxed = validate_workspace(ws, smoke_steps=5, max_skill_sloc=400)
        assert res_relaxed.ok is True
        assert res_relaxed.modularity_errors == []

        res_disabled = validate_workspace(ws, smoke_steps=5, enforce_modularity=False)
        assert res_disabled.ok is True
        assert res_disabled.modularity_errors == []
    finally:
        close_smoke_harness_cache()


@pytest.mark.unit
def test_validate_file_fast_executes_zero_subprocesses(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from lox.lang.validate import validate_file_fast

    def _forbid_subprocess(*args: Any, **kwargs: Any) -> Any:
        _ = (args, kwargs)
        raise AssertionError("validate_file_fast MUST NOT invoke subprocess")

    monkeypatch.setattr(subprocess, "run", _forbid_subprocess)
    monkeypatch.setattr(subprocess, "Popen", _forbid_subprocess)

    ws = tmp_path / "ws_fast"
    ws.mkdir()
    (ws / "policy.py").write_text(_POLICY_MINIMAL, encoding="utf-8")
    res_ok = validate_file_fast(ws, "policy.py")
    assert res_ok.ok is True
    assert res_ok.sandbox_errors == []
    assert res_ok.ruff_errors == []

    # Disallowed import rejected purely in-process
    (ws / "policy.py").write_text(
        "import os\n" + _POLICY_MINIMAL,
        encoding="utf-8",
    )
    res_sandbox = validate_file_fast(ws, "policy.py")
    assert res_sandbox.ok is False
    assert len(res_sandbox.sandbox_errors) >= 1

    # Syntax error rejected purely in-process
    (ws / "policy.py").write_text(
        "class Policy:\n    def step(self, :\n", encoding="utf-8"
    )
    res_syntax = validate_file_fast(ws, "policy.py")
    assert res_syntax.ok is False
    assert len(res_syntax.sandbox_errors) >= 1


@pytest.mark.unit
def test_close_smoke_harness_cache_and_phase2_error_taxonomy(tmp_path: Path) -> None:
    from lox.engine.phase2_contracts import (
        BlindVerificationError,
        BudgetExceededError,
        LoxPhase2Error,
        ModularityCapError,
        OvernightFaultError,
        RegressionFloorError,
    )
    from lox.lang.validate import close_smoke_harness_cache, validate_workspace

    for exc_cls in (
        BudgetExceededError,
        ModularityCapError,
        RegressionFloorError,
        BlindVerificationError,
        OvernightFaultError,
    ):
        assert issubclass(exc_cls, LoxPhase2Error)
    assert issubclass(ModularityCapError, ValueError)
    assert issubclass(OvernightFaultError, RuntimeError)

    ws = tmp_path / "ws_cache"
    ws.mkdir()
    (ws / "policy.py").write_text(_POLICY_MINIMAL, encoding="utf-8")
    res1 = validate_workspace(ws, smoke_steps=5)
    res2 = validate_workspace(ws, smoke_steps=5)
    assert res1.ok is True and res2.ok is True
    close_smoke_harness_cache()
    close_smoke_harness_cache()


@pytest.mark.integration
def test_purify_mode_rejects_oversized_monolith_despite_loc_reduction(
    tmp_path: Path,
) -> None:
    from lox.author.roles import (
        DEFAULT_PURIFY_CONTRACT_CODE,
        ExecutionAuditor,
        ProactiveStrategist,
    )
    from lox.db.run_store import RunStore
    from lox.engine.archive import TemperingArchive
    from lox.engine.evalue_gate import PolicySnapshot
    from lox.engine.orchestrator import Orchestrator, OrchestratorConfig
    from lox.lang.validate import close_smoke_harness_cache

    try:
        db_path = str(tmp_path / "purify.duckdb")
        ws_dir = tmp_path / "ws_purify"
        store = RunStore(db_path=db_path)

        # Incumbent has 270 SLOC policy + 270 SLOC skill = 540 total SLOC (valid modular package)
        inc_skill = _build_sloc_skill(270, fn_name="helper_wait")
        inc_pol = "import skills.helper as helper\n" + _build_sloc_policy(265).replace(
            "        return Action.WAIT", "        return helper.helper_wait(state)"
        )
        inc_snap = PolicySnapshot(policy_code=inc_pol, skills={"helper": inc_skill})
        arch = TemperingArchive(inc_snap, db_path=db_path, initial_primary=4.0)
        # Force PURIFY mode at gen 1 when purify_interval=1
        arch.promotions_since_purify = 1

        # Candidate collapses into 330-SLOC monolith (>300 SLOC) even though total LOC drops ~38%
        monolith_pol = _build_sloc_policy(330, marker="MONOLITH_PURIFY")

        pool = _RecordingPool(
            lambda code, seed, skills: 4.5 if "MONOLITH_PURIFY" in code else 4.0
        )
        strategist = ProactiveStrategist(
            _make_strategist_llm(contract_code=DEFAULT_PURIFY_CONTRACT_CODE)
        )
        auditor = ExecutionAuditor(_make_clean_auditor_llm())
        coder_llm = _make_single_edit_coder_llm(
            monolith_pol, files_to_delete=["skills/helper.py"]
        )

        cfg = OrchestratorConfig(
            max_inner_iters=1,
            base_seeds_n=4,
            dev_seeds_n=4,
            pilot_seeds_n=4,
            evalue_max_n=8,
            evalue_batch_size=4,
            purify_interval=1,
            purify_min_loc_reduction=0.20,
            smoke_steps=5,
            enable_regression_floor=False,
        )
        orch = Orchestrator(
            archive=arch,
            run_store=store,
            eval_pool=pool,  # type: ignore[arg-type]
            strategist=strategist,
            auditor=auditor,
            coder_llm_fn=coder_llm,
            workspace_dir=ws_dir,
            config=cfg,
        )
        summary = orch.run_generation(1)
        assert summary.mode == "PURIFY"
        assert summary.promoted is False
        assert summary.cold_trunk_hash == arch.cold_trunk.policy_hash
    finally:
        close_smoke_harness_cache()


# ===========================================================================
# 2. Incumbent Cache & Single-Barrier Outer Gate (`evalue_gate.py`)
# ===========================================================================


@pytest.mark.unit
def test_outer_gate_zero_leakage_parameter_names() -> None:
    from lox.engine.evalue_gate import run_sequential_evalue_gate

    forbidden_substrings = ("checkpoint", "ckpt", "reference", "frontier")
    params = list(inspect.signature(run_sequential_evalue_gate).parameters.keys())
    for p_name in params:
        low = p_name.lower()
        for bad in forbidden_substrings:
            assert bad not in low, f"Leaky parameter {p_name!r} matched {bad!r}"


@pytest.mark.unit
def test_incumbent_cache_reuse_and_bit_identical_equivalence() -> None:
    from lox.core.records import compute_policy_hash
    from lox.engine.evalue_gate import (
        IncumbentCacheKey,
        PolicySnapshot,
        run_sequential_evalue_gate,
    )

    inc = PolicySnapshot(policy_code=_POLICY_MINIMAL)
    cand_a = PolicySnapshot(policy_code=_POLICY_BETTER)
    cand_b = PolicySnapshot(
        policy_code=_POLICY_BETTER.replace("MARKER_BETTER", "MARKER_FINALIST_2")
    )
    inc_hash = compute_policy_hash(inc.policy_code, inc.skills)

    def _score(code: str, seed: int, skills: dict[str, str] | None) -> float:
        _ = skills
        base = 2.0 + (seed % 7) * 0.25
        if "MARKER_BETTER" in code:
            return base + 3.0
        if "MARKER_FINALIST_2" in code:
            return base + 2.5
        return base

    seeds_1 = list(range(10_000, 10_064))
    pool_nocache = _BatchRecordingPool(_score)
    verdict_nocache_a = run_sequential_evalue_gate(
        cand_a,
        inc,
        pool_nocache,  # type: ignore[arg-type]
        iter(seeds_1),
        batch_size=16,
        max_n=64,
        max_steps=500,
        incumbent_cache=None,
    )

    cache: dict[IncumbentCacheKey, Any] = {}
    pool_cached = _BatchRecordingPool(_score)
    verdict_cached_a = run_sequential_evalue_gate(
        cand_a,
        inc,
        pool_cached,  # type: ignore[arg-type]
        iter(seeds_1),
        batch_size=16,
        max_n=64,
        max_steps=500,
        incumbent_cache=cache,
    )

    # Bit-identical verdict fields vs incumbent_cache=None
    fields_to_compare = (
        "status",
        "wealth",
        "reverse_wealth",
        "n_pairs",
        "wins",
        "losses",
        "ties",
        "mean_delta",
        "cand_mean_primary",
        "inc_mean_primary",
    )
    for fname in fields_to_compare:
        assert getattr(verdict_cached_a, fname) == getattr(verdict_nocache_a, fname)

    # Cache populated for evaluated incumbent seeds
    assert len(cache) == verdict_cached_a.n_pairs
    for r in verdict_cached_a.inc_runs:
        assert (inc_hash, r.seed, 500) in cache

    # Finalist 2 on same unseen stream hits incumbent_cache 100% (0 incumbent evals!)
    inc_evals_before = len(pool_cached.evaluated_seeds_by_hash.get(inc_hash, []))
    verdict_cached_b = run_sequential_evalue_gate(
        cand_b,
        inc,
        pool_cached,  # type: ignore[arg-type]
        iter(seeds_1),
        batch_size=16,
        max_n=64,
        max_steps=500,
        incumbent_cache=cache,
    )
    inc_evals_after = len(pool_cached.evaluated_seeds_by_hash.get(inc_hash, []))
    assert inc_evals_after == inc_evals_before

    verdict_nocache_b = run_sequential_evalue_gate(
        cand_b,
        inc,
        _BatchRecordingPool(_score),  # type: ignore[arg-type]
        iter(seeds_1),
        batch_size=16,
        max_n=64,
        max_steps=500,
        incumbent_cache=None,
    )
    for fname in fields_to_compare:
        assert getattr(verdict_cached_b, fname) == getattr(verdict_nocache_b, fname)


@pytest.mark.unit
def test_single_barrier_evaluate_batch_and_legacy_fallback() -> None:
    from lox.core.records import compute_policy_hash
    from lox.engine.evalue_gate import (
        IncumbentCacheKey,
        PolicySnapshot,
        run_sequential_evalue_gate,
    )

    inc = PolicySnapshot(policy_code=_POLICY_MINIMAL)
    cand = PolicySnapshot(policy_code=_POLICY_BETTER)
    inc_hash = compute_policy_hash(inc.policy_code, inc.skills)

    def _score(code: str, seed: int, skills: dict[str, str] | None) -> float:
        _ = skills
        return (6.0 if "MARKER_BETTER" in code else 1.0) + (seed % 3) * 0.1

    seeds = list(range(20_000, 20_032))
    batch_pool = _BatchRecordingPool(_score)
    cache: dict[IncumbentCacheKey, Any] = {}
    v_batch = run_sequential_evalue_gate(
        cand,
        inc,
        batch_pool,  # type: ignore[arg-type]
        iter(seeds),
        batch_size=16,
        max_n=32,
        max_steps=400,
        incumbent_cache=cache,
    )
    # Single-barrier: evaluate() never called; evaluate_batch() called once per mini-batch
    assert len(batch_pool.evaluate_calls) == 0
    expected_batches = (v_batch.n_pairs + 15) // 16
    assert len(batch_pool.evaluate_batch_calls) == expected_batches
    # First mini-batch combines 16 inc_missing + 16 cand = 32 tasks in one call
    assert len(batch_pool.evaluate_batch_calls[0]) == 32

    # Second run with warm cache submits only candidate tasks (16 per batch)
    batch_pool.evaluate_batch_calls.clear()
    v_warm = run_sequential_evalue_gate(
        cand,
        inc,
        batch_pool,  # type: ignore[arg-type]
        iter(seeds),
        batch_size=16,
        max_n=32,
        max_steps=400,
        incumbent_cache=cache,
    )
    assert len(batch_pool.evaluate_batch_calls[0]) == 16
    assert all(t["policy_hash"] != inc_hash for t in batch_pool.evaluate_batch_calls[0])
    assert v_warm.mean_delta == v_batch.mean_delta

    # Legacy stub pool lacking `evaluate_batch` and `trace_calls` falls back cleanly
    legacy_pool = _LegacyStubPool(_score)
    legacy_cache: dict[IncumbentCacheKey, Any] = {}
    v_legacy = run_sequential_evalue_gate(
        cand,
        inc,
        legacy_pool,  # type: ignore[arg-type]
        iter(seeds),
        batch_size=16,
        max_n=32,
        max_steps=400,
        incumbent_cache=legacy_cache,
    )
    assert v_legacy.status == v_batch.status
    assert v_legacy.n_pairs == v_batch.n_pairs
    assert v_legacy.mean_delta == v_batch.mean_delta
    assert len(legacy_cache) == v_legacy.n_pairs


@pytest.mark.unit
def test_eprocess_group_sequential_t_and_policy_snapshot_sloc() -> None:
    from lox.engine.evalue_gate import (
        BettingEProcess,
        PolicySnapshot,
        evaluate_eprocess_deltas,
        evaluate_group_sequential_t,
    )

    snap = PolicySnapshot(
        policy_code=_build_sloc_policy(20, comment_lines=10, blank_lines=5),
        skills={"nav": _build_sloc_skill(15)},
    )
    assert snap.total_loc > snap.total_sloc

    bp = BettingEProcess(max_bet=0.5)
    assert bp.wealth == 1.0
    for _ in range(25):
        bp.update(0.8)
    assert bp.wealth > 20.0

    st_pos, w_pos, _, n_pos = evaluate_eprocess_deltas(
        [1.0] * 64, alpha=0.05, beta=0.05, scale_r=1.5
    )
    assert st_pos == "PROMOTE"
    assert w_pos >= 20.0
    assert n_pos <= 64

    st_neg, _, rw_neg, _ = evaluate_eprocess_deltas(
        [-1.0] * 64, alpha=0.05, beta=0.05, scale_r=1.5
    )
    assert st_neg == "REJECT_FUTILITY"
    assert rw_neg >= 20.0

    st_gs_pos, _, _, _ = evaluate_group_sequential_t(
        [0.8 + (i % 3) * 0.1 for i in range(64)], alpha=0.10, max_n=64
    )
    assert st_gs_pos == "PROMOTE"


# ===========================================================================
# 3. `trace_calls=False` Fast Execution & IPC Compression (`compiler.py`, `pool.py`)
# ===========================================================================


@pytest.mark.gym
def test_trace_calls_false_bit_identical_execution_and_loop_watchdog() -> None:
    from lox.env.harness import NetHackHarness
    from lox.lang.compiler import (
        CompiledPolicy,
        compile_policy_and_macros,
        compile_policy_package,
        reseed_episode_rng,
    )
    from lox.lang.instrument import PolicyLoopError

    skills = {
        "nav": """\
from lox.env.actions import Action

def choose_move(state):
    for d in (Action.EAST, Action.SOUTH, Action.WEST, Action.NORTH):
        if (state.step_count % 4) == 0:
            return d
    return Action.WAIT
"""
    }
    pol_code = """\
import skills.nav as nav
from lox.env.actions import Action, key

class Policy:
    def __init__(self):
        self.last_active_goal = ""

    def run(self, state):
        while True:
            self.last_active_goal = "nav"
            if state.waiting_for_space:
                state = yield Action.MORE
            elif state.in_menu or state.in_text_prompt:
                state = yield Action.ESC
            elif state.in_yn_prompt:
                state = yield key("n")
            else:
                state = yield nav.choose_move(state)
"""

    def _run_episode(trace_calls: bool) -> tuple[list[int], bytes, tuple[int, ...]]:
        reseed_episode_rng(17)
        compiled = compile_policy_package(
            pol_code, "", skills=skills, trace_calls=trace_calls
        )
        assert compiled.trace_calls is trace_calls
        runner = compiled.create_runner()
        assert runner.trace_calls is trace_calls

        h = NetHackHarness(max_steps=40, allow_menu_linger=True)
        actions: list[int] = []
        try:
            st = h.reset(seed=17)
            for _ in range(30):
                act, _fn = runner.next_action(st)
                actions.append(int(act))
                st, done, _ = h.step(act)
                if done:
                    break
            return actions, bytes(h.action_bytes), tuple(h.step_byte_offsets)
        finally:
            h.close()

    res_traced = _run_episode(True)
    res_fast = _run_episode(False)
    assert res_fast == res_traced

    # Direct constructor & compile_policy_and_macros accept trace_calls=False
    c_direct = CompiledPolicy(pol_code, skills=skills, trace_calls=False)
    assert c_direct.trace_calls is False
    c_macros = compile_policy_and_macros(
        pol_code, skills_tuple=(("nav", skills["nav"]),), trace_calls=False
    )
    assert c_macros.trace_calls is False

    # Loop watchdog MUST still catch infinite loops when trace_calls=False
    loop_pol = """\
class Policy:
    def step(self, state):
        _ = state
        x = 0
        while True:
            x += 1
        return 0
"""
    c_loop = compile_policy_package(loop_pol, max_loop_ticks=150, trace_calls=False)
    h_loop = NetHackHarness(max_steps=10)
    try:
        st_loop = h_loop.reset(seed=3)
        r_loop = c_loop.create_runner()
        with pytest.raises(PolicyLoopError, match="Infinite zero-yield loop"):
            r_loop.next_action(st_loop)
    finally:
        h_loop.close()

    # Runtime exceptions MUST still increment runner.policy_exceptions when trace_calls=False
    err_pol = """\
from lox.env.actions import Action
class Policy:
    def step(self, state):
        _ = state
        return 1 // 0
"""
    c_err = compile_policy_package(err_pol, trace_calls=False)
    h_err = NetHackHarness(max_steps=10)
    try:
        st_err = h_err.reset(seed=4)
        r_err = c_err.create_runner()
        _act, _fn = r_err.next_action(st_err)
        assert r_err.policy_exceptions == 1
        assert "ZeroDivisionError" in r_err.last_exception_msg
    finally:
        h_err.close()


@pytest.mark.gym
def test_eval_pool_trace_calls_false_and_replay_ipc_compression_parity() -> None:
    from lox.core.records import _REPLAY_ZLIB_MAGIC, compute_policy_hash
    from lox.runner.pool import PersistentEvalPool, run_single_episode

    p_hash = compute_policy_hash(_POLICY_BETTER, {})
    direct_rec = run_single_episode(
        {
            "run_id": "direct_7",
            "seed": 7,
            "role": "val-hum-law-fem",
            "max_steps": 30,
            "policy_code": _POLICY_BETTER,
            "skills": {},
            "policy_hash": p_hash,
            "store_replay_bytes": True,
            "allow_menu_linger": True,
            "trace_calls": False,
            "compress_replay_ipc": False,
        }
    )
    assert len(direct_rec.action_bytes) > 0
    assert not direct_rec.action_bytes.startswith(_REPLAY_ZLIB_MAGIC)

    direct_ipc_compressed = run_single_episode(
        {
            "run_id": "direct_7_ipc",
            "seed": 7,
            "role": "val-hum-law-fem",
            "max_steps": 30,
            "policy_code": _POLICY_BETTER,
            "skills": {},
            "policy_hash": p_hash,
            "store_replay_bytes": True,
            "allow_menu_linger": True,
            "trace_calls": False,
            "compress_replay_ipc": True,
        }
    )
    assert direct_ipc_compressed.steps == direct_rec.steps

    pool = PersistentEvalPool(workers=2, max_steps=30)
    try:
        pool_recs = pool.evaluate(
            _POLICY_BETTER,
            [7, 8],
            skills={},
            max_steps=30,
            cohort_id="ipc_test",
            store_replay_bytes=True,
            trace_calls=False,
        )
        assert len(pool_recs) == 2
        r7 = pool_recs[0]
        assert r7.seed == 7
        assert not r7.action_bytes.startswith(_REPLAY_ZLIB_MAGIC)
        assert r7.action_bytes == direct_rec.action_bytes
        assert r7.step_byte_offsets == direct_rec.step_byte_offsets
        assert r7.steps == direct_rec.steps
        assert r7.terminal_reason == direct_rec.terminal_reason
        assert r7.primary_metric == direct_rec.primary_metric
        assert r7.aux_metrics == direct_rec.aux_metrics

        # Mixed-policy evaluate_batch preserves ordering & replay flags
        mixed = pool.evaluate_batch(
            [
                {
                    "run_id": "m0",
                    "seed": 7,
                    "role": "val-hum-law-fem",
                    "max_steps": 30,
                    "policy_code": _POLICY_MINIMAL,
                    "skills": {},
                    "policy_hash": compute_policy_hash(_POLICY_MINIMAL, {}),
                    "store_replay_bytes": False,
                    "trace_calls": False,
                },
                {
                    "run_id": "m1",
                    "seed": 7,
                    "role": "val-hum-law-fem",
                    "max_steps": 30,
                    "policy_code": _POLICY_BETTER,
                    "skills": {},
                    "policy_hash": p_hash,
                    "store_replay_bytes": True,
                    "trace_calls": True,
                },
            ]
        )
        assert len(mixed) == 2
        assert mixed[0].action_bytes == b""
        assert mixed[1].action_bytes == direct_rec.action_bytes
    finally:
        pool.close()


# ===========================================================================
# 4. 2-Tier Inner Eval, Blind Split, Regression Floor, Probes (`orchestrator.py`, `roles.py`)
# ===========================================================================


@pytest.mark.unit
def test_split_diag_and_blind_seeds_threshold_and_determinism() -> None:
    from lox.engine.orchestrator import split_diag_and_blind_seeds

    # Below MIN_DEV_SEEDS_FOR_SPLIT (12): all seeds remain in diag_seeds
    for n in (2, 4, 8, 11):
        seeds = list(range(100, 100 + n))
        diag, blind = split_diag_and_blind_seeds(seeds, blind_n=16)
        assert diag == seeds
        assert blind == []

    # At/above 12: deterministic disjoint split
    for n, b_n in ((12, 4), (32, 8), (64, 16)):
        seeds = list(range(1000, 1000 + n))
        d1, b1 = split_diag_and_blind_seeds(seeds, blind_n=b_n)
        d2, b2 = split_diag_and_blind_seeds(seeds, blind_n=b_n)
        assert (d1, b1) == (d2, b2)
        assert len(b1) > 0
        assert set(d1).isdisjoint(set(b1))
        assert set(d1) | set(b1) == set(seeds)
        assert len(d1) + len(b1) == n

    d64, b64 = split_diag_and_blind_seeds(list(range(64)), blind_n=16)
    assert len(b64) == 16
    assert len(d64) == 48


@pytest.mark.integration
def test_two_tier_pilot_early_abort_zero_tier2_and_zero_blind_rollouts(
    tmp_path: Path,
) -> None:
    from lox.author.roles import ExecutionAuditor, ProactiveStrategist
    from lox.core.records import compute_policy_hash
    from lox.db.run_store import RunStore
    from lox.engine.archive import TemperingArchive
    from lox.engine.evalue_gate import PolicySnapshot
    from lox.engine.orchestrator import (
        Orchestrator,
        OrchestratorConfig,
        dev_seeds,
        split_diag_and_blind_seeds,
    )
    from lox.lang.validate import close_smoke_harness_cache

    try:
        db_path = str(tmp_path / "pilot_abort.duckdb")
        ws_dir = tmp_path / "ws_pilot"
        store = RunStore(db_path=db_path)

        crash_pol = _POLICY_MINIMAL.replace(
            "        return Action.WAIT",
            "        # CRASH_IN_POOL\n        return Action.WAIT",
        )
        crash_hash = compute_policy_hash(crash_pol, {})

        pool = _RecordingPool(
            lambda code, seed, skills: 4.0,
            exc_fn=lambda code, seed, skills: 1 if "CRASH_IN_POOL" in code else 0,
        )
        arch = TemperingArchive(
            PolicySnapshot(policy_code=_POLICY_MINIMAL),
            db_path=db_path,
            initial_primary=4.0,
        )
        cfg = OrchestratorConfig(
            max_inner_iters=1,
            base_seeds_n=8,
            dev_seeds_n=24,
            pilot_seeds_n=6,
            blind_verify_seeds_n=8,
            evalue_max_n=16,
            evalue_batch_size=8,
            smoke_steps=5,
            enable_regression_floor=False,
        )
        all_dev = dev_seeds(1, n=24)
        diag_seeds, blind_seeds = split_diag_and_blind_seeds(all_dev, blind_n=8)
        assert len(diag_seeds) == 16 and len(blind_seeds) == 8

        orch = Orchestrator(
            archive=arch,
            run_store=store,
            eval_pool=pool,  # type: ignore[arg-type]
            strategist=ProactiveStrategist(_make_strategist_llm()),
            auditor=ExecutionAuditor(_make_clean_auditor_llm()),
            coder_llm_fn=_make_single_edit_coder_llm(crash_pol),
            workspace_dir=ws_dir,
            config=cfg,
        )
        summary = orch.run_generation(1)
        assert summary.promoted is False

        cand_seeds = pool.evaluated_seeds_by_hash.get(crash_hash, [])
        assert len(cand_seeds) == 6
        # Tier-2 diag_seeds[6:] and blind_seeds must receive 0 rollouts
        assert set(cand_seeds).issubset(set(diag_seeds[:6]) | set(diag_seeds))
        assert set(cand_seeds).isdisjoint(set(blind_seeds))
    finally:
        close_smoke_harness_cache()


@pytest.mark.integration
def test_blind_verification_gate_blocks_satisfied_and_hides_blind_seeds(
    tmp_path: Path,
) -> None:
    from lox.author.roles import ExecutionAuditor, ProactiveStrategist
    from lox.core.records import compute_policy_hash
    from lox.db.run_store import RunStore
    from lox.engine.archive import TemperingArchive
    from lox.engine.evalue_gate import PolicySnapshot
    from lox.engine.orchestrator import (
        Orchestrator,
        OrchestratorConfig,
        dev_seeds,
        split_diag_and_blind_seeds,
    )
    from lox.lang.validate import close_smoke_harness_cache

    try:
        db_path = str(tmp_path / "blind_gate.duckdb")
        ws_dir = tmp_path / "ws_blind"
        store = RunStore(db_path=db_path)

        cfg = OrchestratorConfig(
            max_inner_iters=2,
            base_seeds_n=8,
            dev_seeds_n=24,
            pilot_seeds_n=4,
            blind_verify_seeds_n=8,
            evalue_max_n=16,
            evalue_batch_size=8,
            smoke_steps=5,
            enable_regression_floor=False,
        )
        all_dev = dev_seeds(1, n=24)
        diag_seeds, blind_seeds = split_diag_and_blind_seeds(all_dev, blind_n=8)
        blind_set = set(blind_seeds)

        overfit_pol = _POLICY_BETTER.replace("MARKER_BETTER", "OVERFIT_DIAG_ONLY")
        overfit_hash = compute_policy_hash(overfit_pol, {})

        def _score(code: str, seed: int, skills: dict[str, str] | None) -> float:
            _ = skills
            if "OVERFIT_DIAG_ONLY" in code:
                # Passes diag_seeds strongly (+4.0), fails blind_seeds severely (0.2 vs 4.0)
                return 0.2 if int(seed) in blind_set else 8.0
            return 4.0

        pool = _RecordingPool(_score)
        arch = TemperingArchive(
            PolicySnapshot(policy_code=_POLICY_MINIMAL),
            db_path=db_path,
            initial_primary=4.0,
        )

        observed_cohort_runs: list[list[Any]] = []
        captured_coder_msgs: list[list[dict[str, Any]]] = []

        def _extra_tools(tools: Any) -> tuple[list[dict[str, Any]], dict[str, Any]]:
            observed_cohort_runs.append(list(tools.cohort_runs))
            return [], {}

        coder_turns = {"n": 0}

        def _coder_llm(
            messages: list[dict[str, Any]],
            tool_specs: list[dict[str, Any]],
            allow_tools: bool,
            agent_role: str,
        ) -> dict[str, Any]:
            _ = (tool_specs, allow_tools, agent_role)
            captured_coder_msgs.append([dict(m) for m in messages])
            coder_turns["n"] += 1
            t = coder_turns["n"]
            if t == 1:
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
                                            "H1: Wait stalls",
                                            "H2: Step improves",
                                        ]
                                    }
                                ),
                            },
                        },
                        {
                            "id": "s1",
                            "function": {
                                "name": "python_slice_logs",
                                "arguments": json.dumps({"code": "print(len(runs))"}),
                            },
                        },
                    ],
                }
            if t == 2:
                return {
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "w1",
                            "function": {
                                "name": "write_file",
                                "arguments": json.dumps(
                                    {"path": "policy.py", "content": overfit_pol}
                                ),
                            },
                        }
                    ],
                }
            return {"content": "No further edits."}

        orch = Orchestrator(
            archive=arch,
            run_store=store,
            eval_pool=pool,  # type: ignore[arg-type]
            strategist=ProactiveStrategist(_make_strategist_llm()),
            auditor=ExecutionAuditor(_make_clean_auditor_llm()),
            coder_llm_fn=_coder_llm,
            workspace_dir=ws_dir,
            config=cfg,
            extra_coder_tools_fn=_extra_tools,
        )
        summary = orch.run_generation(1)

        # Must NOT exit SATISFIED after iter 1; iter 2 runs with blind_verify_failure feedback
        assert summary.inner_exit_reason != "SATISFIED"
        assert summary.inner_iterations == 2
        assert overfit_hash in pool.evaluated_seeds_by_hash
        assert blind_set.issubset(set(pool.evaluated_seeds_by_hash[overfit_hash]))

        # Zero leakage: blind_verify_seeds must never appear in tools.cohort_runs for candidate
        for snapshot_runs in observed_cohort_runs:
            for r in snapshot_runs:
                if r.policy_hash == overfit_hash:
                    assert r.seed not in blind_set
                assert not str(r.run_id).startswith("blind_")

        # Coder iter 2 prompt receives blind verification failure notice without raw blind seed IDs
        iter2_text = "\n".join(
            str(m.get("content", "")) for m in captured_coder_msgs[-1]
        )
        assert "blind_verify_failure" in iter2_text or "blind" in iter2_text.lower()
        for bs in blind_seeds:
            assert f"seed={bs}" not in iter2_text
            assert f"blind_g1_it1_{overfit_hash[:6]}_{bs}" not in iter2_text
        _ = diag_seeds
    finally:
        close_smoke_harness_cache()


@pytest.mark.gym
def test_locked_regression_floor_monotonic_and_blocks_regression(
    tmp_path: Path,
) -> None:
    from lox.author.roles import ExecutionAuditor, ProactiveStrategist
    from lox.db.run_store import RunStore
    from lox.engine.archive import TemperingArchive
    from lox.engine.evalue_gate import PolicySnapshot
    from lox.engine.orchestrator import Orchestrator, OrchestratorConfig
    from lox.lang.validate import close_smoke_harness_cache

    try:
        db_path = str(tmp_path / "reg_floor.duckdb")
        ws_dir = tmp_path / "ws_reg"
        store = RunStore(db_path=db_path)

        # Candidate works on step 0..10 (passes smoke_steps=5) and scores high in synthetic pool,
        # but raises ZeroDivisionError when encountering a NetHack prompt in nethack_scenarios!
        prompt_crash_pol = """\
from lox.env.actions import Action, key

class Policy:
    def step(self, state):
        if state.in_yn_prompt or state.in_text_prompt or state.in_menu:
            return 1 // 0
        if state.waiting_for_space:
            return Action.MORE
        # MARKER_PROMPT_CRASH
        return Action.WAIT
"""
        pool = _RecordingPool(
            lambda code, seed, skills: 8.0 if "MARKER_PROMPT_CRASH" in code else 4.0
        )
        arch = TemperingArchive(
            PolicySnapshot(policy_code=_POLICY_MINIMAL),
            db_path=db_path,
            initial_primary=4.0,
        )
        cfg = OrchestratorConfig(
            max_inner_iters=1,
            base_seeds_n=4,
            dev_seeds_n=4,
            pilot_seeds_n=4,
            evalue_max_n=8,
            evalue_batch_size=4,
            smoke_steps=5,
            enable_regression_floor=True,
            pre_gate_probe_ckpts=0,
        )
        orch = Orchestrator(
            archive=arch,
            run_store=store,
            eval_pool=pool,  # type: ignore[arg-type]
            strategist=ProactiveStrategist(_make_strategist_llm()),
            auditor=ExecutionAuditor(_make_clean_auditor_llm()),
            coder_llm_fn=_make_single_edit_coder_llm(prompt_crash_pol),
            workspace_dir=ws_dir,
            config=cfg,
        )
        floor_before = orch.locked_regression_floor
        assert floor_before.locked_scenarios == ()

        summary = orch.run_generation(1)
        floor_after = orch.locked_regression_floor

        # Baseline cold_trunk mastered scenarios are locked monotonically
        assert len(floor_after.locked_scenarios) >= 1
        assert set(floor_before.locked_scenarios) <= set(floor_after.locked_scenarios)

        # Prompt-crashing candidate regressed on locked scenarios -> blocked from SATISFIED & promotion
        assert summary.inner_exit_reason != "SATISFIED"
        assert summary.promoted is False
    finally:
        close_smoke_harness_cache()


@pytest.mark.unit
def test_execution_auditor_should_audit_anomaly_gating(tmp_path: Path) -> None:
    from lox.author.roles import ContractScore, ExecutionAuditor, ProactiveStrategist
    from lox.db.run_store import RunStore
    from lox.engine.archive import TemperingArchive
    from lox.engine.evalue_gate import PolicySnapshot
    from lox.engine.orchestrator import Orchestrator, OrchestratorConfig
    from lox.lang.validate import close_smoke_harness_cache

    base_runs = [
        _make_run(run_id=f"b{i}", seed=i, primary_metric=4.0) for i in range(4)
    ]
    clean_dev = [
        _make_run(run_id=f"d{i}", seed=i, primary_metric=6.0) for i in range(4)
    ]
    exc_dev = [
        _make_run(
            run_id="e0",
            seed=0,
            primary_metric=6.0,
            terminal_reason="exception",
            aux_metrics={"policy_exceptions": 1.0},
        ),
        *clean_dev[1:],
    ]
    collapse_dev = [
        _make_run(
            run_id=f"c{i}",
            seed=i,
            primary_metric=6.0,
            entropy_collapse_step=45,
        )
        for i in range(4)
    ]

    pass_score = ContractScore(passed=True, score=1.0, details="ok")
    miss_score = ContractScore(passed=False, score=0.2, details="miss")

    # Clean pass skipped unless always_audit_passes=True
    do_clean, _ = ExecutionAuditor.should_audit(
        contract_score=pass_score,
        dev_runs=clean_dev,
        base_runs=base_runs,
        always_audit_passes=False,
    )
    assert do_clean is False

    do_forced, _ = ExecutionAuditor.should_audit(
        contract_score=pass_score,
        dev_runs=clean_dev,
        base_runs=base_runs,
        always_audit_passes=True,
    )
    assert do_forced is True

    # Exceptions & collapse spikes always audited
    do_exc, _ = ExecutionAuditor.should_audit(
        contract_score=pass_score,
        dev_runs=exc_dev,
        base_runs=base_runs,
    )
    assert do_exc is True

    do_col, _ = ExecutionAuditor.should_audit(
        contract_score=pass_score,
        dev_runs=collapse_dev,
        base_runs=base_runs,
    )
    assert do_col is True

    # Clean contract miss skipped
    do_miss, _ = ExecutionAuditor.should_audit(
        contract_score=miss_score,
        dev_runs=clean_dev,
        base_runs=base_runs,
    )
    assert do_miss is False

    # Verify inside Orchestrator: clean pass invokes Auditor 0 times when always_audit_passes=False
    try:
        auditor_calls = [0]
        db_path = str(tmp_path / "audit_skip.duckdb")
        ws_dir = tmp_path / "ws_audit"
        store = RunStore(db_path=db_path)
        pool = _RecordingPool(
            lambda code, seed, skills: 8.0 if "MARKER_BETTER" in code else 4.0
        )
        arch = TemperingArchive(
            PolicySnapshot(policy_code=_POLICY_MINIMAL),
            db_path=db_path,
            initial_primary=4.0,
        )
        orch = Orchestrator(
            archive=arch,
            run_store=store,
            eval_pool=pool,  # type: ignore[arg-type]
            strategist=ProactiveStrategist(_make_strategist_llm()),
            auditor=ExecutionAuditor(_make_clean_auditor_llm(auditor_calls)),
            coder_llm_fn=_make_single_edit_coder_llm(_POLICY_BETTER),
            workspace_dir=ws_dir,
            config=OrchestratorConfig(
                max_inner_iters=2,
                base_seeds_n=4,
                dev_seeds_n=4,
                pilot_seeds_n=4,
                evalue_max_n=8,
                evalue_batch_size=4,
                smoke_steps=5,
                always_audit_passes=False,
                enable_regression_floor=False,
            ),
        )
        s = orch.run_generation(1)
        assert s.inner_exit_reason == "SATISFIED"
        assert auditor_calls[0] == 0
    finally:
        close_smoke_harness_cache()


@pytest.mark.integration
def test_async_frozen_benchmark_and_wait_pending_benchmark(tmp_path: Path) -> None:
    from lox.author.roles import ExecutionAuditor, ProactiveStrategist
    from lox.db.run_store import RunStore
    from lox.engine.archive import TemperingArchive
    from lox.engine.evalue_gate import PolicySnapshot
    from lox.engine.orchestrator import Orchestrator, OrchestratorConfig
    from lox.lang.validate import close_smoke_harness_cache

    try:
        db_path = str(tmp_path / "async_bench.duckdb")
        ws_dir = tmp_path / "ws_async"
        store = RunStore(db_path=db_path)
        pool = _RecordingPool(
            lambda code, seed, skills: 8.0 if "MARKER_BETTER" in code else 4.0
        )
        arch = TemperingArchive(
            PolicySnapshot(policy_code=_POLICY_MINIMAL),
            db_path=db_path,
            initial_primary=4.0,
        )
        orch = Orchestrator(
            archive=arch,
            run_store=store,
            eval_pool=pool,  # type: ignore[arg-type]
            strategist=ProactiveStrategist(_make_strategist_llm()),
            auditor=ExecutionAuditor(_make_clean_auditor_llm()),
            coder_llm_fn=_make_single_edit_coder_llm(_POLICY_BETTER),
            workspace_dir=ws_dir,
            config=OrchestratorConfig(
                max_inner_iters=1,
                base_seeds_n=4,
                dev_seeds_n=4,
                pilot_seeds_n=4,
                benchmark_seeds_n=4,
                evalue_max_n=8,
                evalue_batch_size=4,
                smoke_steps=5,
                async_frozen_benchmark=True,
                enable_regression_floor=False,
            ),
        )
        summaries = orch.run_campaign(start_gen=1, num_generations=1)
        orch.wait_pending_benchmark()
        assert len(summaries) == 1
        bench_calls = [
            c
            for c in pool.evaluate_calls
            if "bench" in str(c.get("cohort_id", "")).lower()
        ]
        assert len(bench_calls) >= 1
        for bc in bench_calls:
            assert bc["trace_calls"] is False
            assert bc["store_replay_bytes"] is False
    finally:
        close_smoke_harness_cache()


@pytest.mark.gym
def test_pre_gate_counterfactual_stress_probe_blocks_crashing_finalist(
    tmp_path: Path,
) -> None:
    from lox.author.roles import ExecutionAuditor, ProactiveStrategist
    from lox.core.checkpoints import FrontierCheckpoint
    from lox.core.records import compute_policy_hash
    from lox.db.run_store import RunStore
    from lox.engine.archive import TemperingArchive
    from lox.engine.evalue_gate import PolicySnapshot
    from lox.engine.frontier_store import FrontierCheckpointStore
    from lox.engine.orchestrator import Orchestrator, OrchestratorConfig
    from lox.env.actions import Action
    from lox.env.nethack.adapter import NetHackCheckpointAdapter
    from lox.lang.validate import close_smoke_harness_cache

    try:
        db_path = str(tmp_path / "stress_probe.duckdb")
        ws_dir = tmp_path / "ws_probe"
        store = RunStore(db_path=db_path)
        fstore = FrontierCheckpointStore(db_path=db_path)
        adapter = NetHackCheckpointAdapter(max_steps=100)

        # Record a real FrontierCheckpoint at step 15 on seed=1
        h = adapter.make_harness(max_steps=100)
        try:
            st = h.reset(seed=1)
            for _ in range(18):
                act = Action.MORE if st.waiting_for_space else Action.WAIT
                st, done, _ = h.step(act)
                if done:
                    break
            payload = adapter.extract_payload(h, 15)
            ckpt = FrontierCheckpoint(
                ckpt_id="ckpt_self_probe_15",
                source="self",
                source_label="base",
                source_run_id="run_probe_1",
                payload=payload,
                primary_metric_at_ckpt=1.0,
                step_idx=15,
                novelty_key="p1:root:probe",
                hazard_cluster_id="cliff_test",
                created_gen=0,
                replay_verified=True,
            )
            fstore.upsert_checkpoint(ckpt)
        finally:
            h.close()

        # Candidate passes smoke_steps=5 (turn <= 6) and diag/blind in synthetic pool,
        # but hits an infinite loop at step 15+ when stress-probed from ckpt_self_probe_15!
        cliff_crash_pol = """\
from lox.env.actions import Action, key

class Policy:
    def observe_only(self, state):
        _ = state

    def step(self, state):
        if state.turn >= 12:
            x = 0
            while True:
                x += 1
        if state.waiting_for_space:
            return Action.MORE
        if state.in_menu or state.in_text_prompt:
            return Action.ESC
        if state.in_yn_prompt:
            return key("n")
        # MARKER_CLIFF_CRASH
        return Action.WAIT
"""
        cand_hash = compute_policy_hash(cliff_crash_pol, {})

        pool = _BatchRecordingPool(
            lambda code, seed, skills: 8.0 if "MARKER_CLIFF_CRASH" in code else 4.0
        )
        arch = TemperingArchive(
            PolicySnapshot(policy_code=_POLICY_MINIMAL),
            db_path=db_path,
            initial_primary=4.0,
        )
        orch = Orchestrator(
            archive=arch,
            run_store=store,
            eval_pool=pool,  # type: ignore[arg-type]
            strategist=ProactiveStrategist(_make_strategist_llm()),
            auditor=ExecutionAuditor(_make_clean_auditor_llm()),
            coder_llm_fn=_make_single_edit_coder_llm(cliff_crash_pol),
            workspace_dir=ws_dir,
            frontier_store=fstore,
            checkpoint_adapter=adapter,
            harness_factory=lambda: adapter.make_harness(max_steps=100),
            config=OrchestratorConfig(
                max_inner_iters=1,
                base_seeds_n=4,
                dev_seeds_n=4,
                pilot_seeds_n=4,
                evalue_max_n=16,
                evalue_batch_size=8,
                smoke_steps=5,
                pre_gate_probe_ckpts=2,
                enable_regression_floor=False,
            ),
        )
        summary = orch.run_generation(1)
        assert summary.promoted is False
        # Candidate crashing in cliff stress probe must NOT enter outer E-value gate batch eval
        outer_gate_cand_tasks = [
            t
            for batch in pool.evaluate_batch_calls
            for t in batch
            if t.get("policy_hash") == cand_hash
        ]
        assert outer_gate_cand_tasks == []
    finally:
        close_smoke_harness_cache()


# ===========================================================================
# 5. Overnight Fault Isolation & Cost/Wall Budget Caps (`orchestrator.py`)
# ===========================================================================


@pytest.mark.integration
def test_run_generation_still_raises_on_error_and_persists_aborted(
    tmp_path: Path,
) -> None:
    from lox.author.roles import ExecutionAuditor, ProactiveStrategist
    from lox.db.run_store import RunStore
    from lox.db.schema import connect_db
    from lox.engine.archive import TemperingArchive
    from lox.engine.evalue_gate import PolicySnapshot
    from lox.engine.orchestrator import Orchestrator, OrchestratorConfig
    from lox.lang.validate import close_smoke_harness_cache

    try:
        db_path = str(tmp_path / "abort_gen.duckdb")
        ws_dir = tmp_path / "ws_abort"
        store = RunStore(db_path=db_path)
        pool = _RecordingPool(lambda code, seed, skills: 4.0)
        arch = TemperingArchive(
            PolicySnapshot(policy_code=_POLICY_MINIMAL),
            db_path=db_path,
            initial_primary=4.0,
        )

        def _exploding_coder(*args: Any, **kwargs: Any) -> dict[str, Any]:
            _ = (args, kwargs)
            raise RuntimeError("transient LLM outage")

        orch = Orchestrator(
            archive=arch,
            run_store=store,
            eval_pool=pool,  # type: ignore[arg-type]
            strategist=ProactiveStrategist(_make_strategist_llm()),
            auditor=ExecutionAuditor(_make_clean_auditor_llm()),
            coder_llm_fn=_exploding_coder,
            workspace_dir=ws_dir,
            config=OrchestratorConfig(
                max_inner_iters=1,
                base_seeds_n=4,
                dev_seeds_n=4,
                pilot_seeds_n=4,
                smoke_steps=5,
                enable_regression_floor=False,
            ),
        )
        with pytest.raises(RuntimeError, match="transient LLM outage"):
            orch.run_generation(1)

        con = connect_db(db_path, read_only=True)
        try:
            row = con.execute(
                "SELECT inner_exit_reason FROM generations WHERE gen_idx = 1"
            ).fetchone()
            assert row is not None
            assert row[0] == "ABORTED:RuntimeError"
        finally:
            con.close()
    finally:
        close_smoke_harness_cache()


@pytest.mark.integration
def test_run_campaign_transient_error_restores_cold_trunk_backs_off_and_continues(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from lox.author.roles import ExecutionAuditor, ProactiveStrategist
    from lox.db.run_store import RunStore
    from lox.engine.archive import TemperingArchive
    from lox.engine.evalue_gate import PolicySnapshot
    from lox.engine.orchestrator import Orchestrator, OrchestratorConfig
    from lox.lang.validate import close_smoke_harness_cache

    sleeps: list[float] = []
    monkeypatch.setattr(time, "sleep", lambda secs: sleeps.append(float(secs)))

    try:
        db_path = str(tmp_path / "recover.duckdb")
        ws_dir = tmp_path / "ws_recover"
        store = RunStore(db_path=db_path)
        pool = _RecordingPool(
            lambda code, seed, skills: 8.0 if "MARKER_BETTER" in code else 4.0
        )
        arch = TemperingArchive(
            PolicySnapshot(policy_code=_POLICY_MINIMAL),
            db_path=db_path,
            initial_primary=4.0,
        )

        gen_counter = {"n": 0}
        dirty_observed_in_gen2 = {"clean": False}

        def _strat_on_call() -> None:
            gen_counter["n"] += 1
            if gen_counter["n"] == 2:
                # Before gen 2 runs, workspace MUST be restored byte-for-byte to cold_trunk
                cur = (ws_dir / "policy.py").read_text(encoding="utf-8")
                dirty_observed_in_gen2["clean"] = cur == arch.cold_trunk.policy_code

        coder_call = {"n": 0}
        gen2_coder = _make_single_edit_coder_llm(_POLICY_BETTER)

        def _flaky_coder(
            messages: list[dict[str, Any]],
            tool_specs: list[dict[str, Any]],
            allow_tools: bool,
            agent_role: str,
        ) -> dict[str, Any]:
            _ = (messages, tool_specs, allow_tools, agent_role)
            coder_call["n"] += 1
            if gen_counter["n"] == 1:
                # Dirty workspace then raise transient RuntimeError
                (ws_dir / "policy.py").write_text("# DIRTY_STATE\n", encoding="utf-8")
                raise RuntimeError("API 503 overloaded")
            # Gen 2 succeeds cleanly
            return gen2_coder(messages, tool_specs, allow_tools, agent_role)

        orch = Orchestrator(
            archive=arch,
            run_store=store,
            eval_pool=pool,  # type: ignore[arg-type]
            strategist=ProactiveStrategist(
                _make_strategist_llm(on_call=_strat_on_call)
            ),
            auditor=ExecutionAuditor(_make_clean_auditor_llm()),
            coder_llm_fn=_flaky_coder,
            workspace_dir=ws_dir,
            config=OrchestratorConfig(
                max_inner_iters=1,
                base_seeds_n=4,
                dev_seeds_n=4,
                pilot_seeds_n=4,
                evalue_max_n=8,
                evalue_batch_size=4,
                smoke_steps=5,
                gen_failure_backoff_secs=2.5,
                max_consecutive_gen_failures=3,
                enable_regression_floor=False,
            ),
        )
        summaries = orch.run_campaign(start_gen=1, num_generations=2)
        assert len(summaries) == 2
        assert summaries[0].inner_exit_reason == "ABORTED:RuntimeError"
        assert summaries[0].error is not None
        assert dirty_observed_in_gen2["clean"] is True
        assert summaries[1].promoted is True
        assert any(s >= 2.5 for s in sleeps)
    finally:
        close_smoke_harness_cache()


@pytest.mark.integration
def test_run_campaign_stops_at_max_consecutive_gen_failures(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from lox.author.roles import ExecutionAuditor, ProactiveStrategist
    from lox.db.run_store import RunStore
    from lox.engine.archive import TemperingArchive
    from lox.engine.evalue_gate import PolicySnapshot
    from lox.engine.orchestrator import Orchestrator, OrchestratorConfig
    from lox.engine.phase2_contracts import OvernightFaultError
    from lox.lang.validate import close_smoke_harness_cache

    monkeypatch.setattr(time, "sleep", lambda _secs: None)

    try:
        db_path = str(tmp_path / "max_fail.duckdb")
        ws_dir = tmp_path / "ws_max_fail"
        store = RunStore(db_path=db_path)
        pool = _RecordingPool(lambda code, seed, skills: 4.0)
        arch = TemperingArchive(
            PolicySnapshot(policy_code=_POLICY_MINIMAL),
            db_path=db_path,
            initial_primary=4.0,
        )

        attempted_gens: list[int] = []

        def _always_fail_coder(*args: Any, **kwargs: Any) -> dict[str, Any]:
            _ = (args, kwargs)
            attempted_gens.append(1)
            raise TimeoutError("gateway timeout")

        orch = Orchestrator(
            archive=arch,
            run_store=store,
            eval_pool=pool,  # type: ignore[arg-type]
            strategist=ProactiveStrategist(_make_strategist_llm()),
            auditor=ExecutionAuditor(_make_clean_auditor_llm()),
            coder_llm_fn=_always_fail_coder,
            workspace_dir=ws_dir,
            config=OrchestratorConfig(
                max_inner_iters=1,
                base_seeds_n=4,
                dev_seeds_n=4,
                pilot_seeds_n=4,
                smoke_steps=5,
                max_consecutive_gen_failures=2,
                gen_failure_backoff_secs=0.5,
                enable_regression_floor=False,
            ),
        )
        try:
            summaries = orch.run_campaign(start_gen=1, num_generations=5)
            assert len(summaries) == 2
        except OvernightFaultError:
            pass
        assert len(attempted_gens) == 2
        assert (ws_dir / "policy.py").read_text(
            encoding="utf-8"
        ) == arch.cold_trunk.policy_code
    finally:
        close_smoke_harness_cache()


@pytest.mark.integration
def test_run_campaign_fatal_permission_error_reraises_immediately(
    tmp_path: Path,
) -> None:
    from lox.author.roles import ExecutionAuditor, ProactiveStrategist
    from lox.db.run_store import RunStore
    from lox.engine.archive import TemperingArchive
    from lox.engine.evalue_gate import PolicySnapshot
    from lox.engine.orchestrator import Orchestrator, OrchestratorConfig
    from lox.lang.validate import close_smoke_harness_cache

    try:
        db_path = str(tmp_path / "perm_err.duckdb")
        ws_dir = tmp_path / "ws_perm"
        store = RunStore(db_path=db_path)
        pool = _RecordingPool(lambda code, seed, skills: 4.0)
        arch = TemperingArchive(
            PolicySnapshot(policy_code=_POLICY_MINIMAL),
            db_path=db_path,
            initial_primary=4.0,
        )

        def _perm_coder(*args: Any, **kwargs: Any) -> dict[str, Any]:
            _ = (args, kwargs)
            (ws_dir / "policy.py").write_text("# DIRTY_BEFORE_PERM\n", encoding="utf-8")
            raise PermissionError("read-only filesystem")

        orch = Orchestrator(
            archive=arch,
            run_store=store,
            eval_pool=pool,  # type: ignore[arg-type]
            strategist=ProactiveStrategist(_make_strategist_llm()),
            auditor=ExecutionAuditor(_make_clean_auditor_llm()),
            coder_llm_fn=_perm_coder,
            workspace_dir=ws_dir,
            config=OrchestratorConfig(
                max_inner_iters=1,
                base_seeds_n=4,
                dev_seeds_n=4,
                pilot_seeds_n=4,
                smoke_steps=5,
                enable_regression_floor=False,
            ),
        )
        with pytest.raises(PermissionError, match="read-only filesystem"):
            orch.run_campaign(start_gen=1, num_generations=3)

        assert (ws_dir / "policy.py").read_text(
            encoding="utf-8"
        ) == arch.cold_trunk.policy_code
    finally:
        close_smoke_harness_cache()


@pytest.mark.integration
def test_run_campaign_max_cost_usd_cap_stops_cleanly(tmp_path: Path) -> None:
    from lox.author.roles import ExecutionAuditor, ProactiveStrategist
    from lox.db.run_store import RunStore
    from lox.engine.archive import TemperingArchive
    from lox.engine.evalue_gate import PolicySnapshot
    from lox.engine.orchestrator import Orchestrator, OrchestratorConfig
    from lox.lang.validate import close_smoke_harness_cache

    try:
        db_path = str(tmp_path / "cost_cap.duckdb")
        ws_dir = tmp_path / "ws_cost"
        store = RunStore(db_path=db_path)
        pool = _RecordingPool(lambda code, seed, skills: 4.0)
        arch = TemperingArchive(
            PolicySnapshot(policy_code=_POLICY_MINIMAL),
            db_path=db_path,
            initial_primary=4.0,
        )

        gens_started = [0]

        def _count_gen() -> None:
            gens_started[0] += 1

        # Each generation bills 0.60 via strategist -> Gen 1 (0.60 < 1.00), Gen 2 (1.20 >= 1.00) -> stop
        orch = Orchestrator(
            archive=arch,
            run_store=store,
            eval_pool=pool,  # type: ignore[arg-type]
            strategist=ProactiveStrategist(
                _make_strategist_llm(cost=0.60, on_call=_count_gen)
            ),
            auditor=ExecutionAuditor(_make_clean_auditor_llm()),
            coder_llm_fn=_make_single_edit_coder_llm(_POLICY_MINIMAL),
            workspace_dir=ws_dir,
            config=OrchestratorConfig(
                max_inner_iters=1,
                base_seeds_n=4,
                dev_seeds_n=4,
                pilot_seeds_n=4,
                evalue_max_n=8,
                evalue_batch_size=4,
                smoke_steps=5,
                max_cost_usd=1.00,
                enable_regression_floor=False,
            ),
        )
        summaries = orch.run_campaign(start_gen=1, num_generations=5)
        assert len(summaries) == 2
        assert gens_started[0] == 2
        assert sum(s.cost_usd for s in summaries) >= 1.00
    finally:
        close_smoke_harness_cache()


@pytest.mark.integration
def test_run_campaign_max_wall_hours_cap_stops_cleanly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from lox.author.roles import ExecutionAuditor, ProactiveStrategist
    from lox.db.run_store import RunStore
    from lox.engine.archive import TemperingArchive
    from lox.engine.evalue_gate import PolicySnapshot
    from lox.engine.orchestrator import Orchestrator, OrchestratorConfig
    from lox.lang.validate import close_smoke_harness_cache

    fake_clock = [1000.0]
    monkeypatch.setattr(time, "monotonic", lambda: fake_clock[0])

    try:
        db_path = str(tmp_path / "wall_cap.duckdb")
        ws_dir = tmp_path / "ws_wall"
        store = RunStore(db_path=db_path)
        pool = _RecordingPool(lambda code, seed, skills: 4.0)
        arch = TemperingArchive(
            PolicySnapshot(policy_code=_POLICY_MINIMAL),
            db_path=db_path,
            initial_primary=4.0,
        )

        gens_started = [0]

        def _advance_clock() -> None:
            gens_started[0] += 1
            fake_clock[0] += 2000.0  # +0.556h per generation

        orch = Orchestrator(
            archive=arch,
            run_store=store,
            eval_pool=pool,  # type: ignore[arg-type]
            strategist=ProactiveStrategist(
                _make_strategist_llm(on_call=_advance_clock)
            ),
            auditor=ExecutionAuditor(_make_clean_auditor_llm()),
            coder_llm_fn=_make_single_edit_coder_llm(_POLICY_MINIMAL),
            workspace_dir=ws_dir,
            config=OrchestratorConfig(
                max_inner_iters=1,
                base_seeds_n=4,
                dev_seeds_n=4,
                pilot_seeds_n=4,
                evalue_max_n=8,
                evalue_batch_size=4,
                smoke_steps=5,
                max_wall_hours=1.0,
                enable_regression_floor=False,
            ),
        )
        summaries = orch.run_campaign(start_gen=1, num_generations=5)
        # Gen 1 -> 0.556h (<1.0h), Gen 2 -> 1.111h (>=1.0h) -> stop cleanly before Gen 3
        assert len(summaries) == 2
        assert gens_started[0] == 2
        assert summaries[0].elapsed_secs > 0.0
    finally:
        close_smoke_harness_cache()
