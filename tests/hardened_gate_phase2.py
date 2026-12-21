"""Stage 3B Blind Hardened Gate Tests for LOX Phase 2.

Targets all 13 surviving boundary, contract, replay, verification, budget, and
async-concurrency mutants (M01, M02, M06, M10, M13, M14, M17, M18, M19, M21,
M22, M26, M27) strictly through public Phase 2 contracts (`SPEC_PHASE2.md`,
`lox/engine/phase2_contracts.py`, `.pyi` stubs, and untouched supporting fixtures).
"""

from __future__ import annotations

import json
import sys
import threading
import time
from pathlib import Path
from typing import Any

import pytest

# ---------------------------------------------------------------------------
# Deterministic Policy & Pool Fixtures (Zero Shared Mutable RNG)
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

_POLICY_BETTER = _POLICY_MINIMAL.replace(
    "        return Action.WAIT",
    "        # MARKER_BETTER\n        return Action.EAST if (state.step_count % 2 == 0) else Action.WAIT",
)


def _build_exact_sloc_policy(target_sloc: int, *, marker: str = "") -> str:
    """Builds a valid single-file Policy with exact SLOC == `target_sloc` and zero blank/comment lines."""
    lines = [
        "from lox.env.actions import Action, key",
        "class Policy:",
        "    def step(self, state):",
    ]
    if marker:
        lines.append(f'        _marker = "{marker}"')
    prelude_count = len(lines)
    tail = [
        "        if state.waiting_for_space:",
        "            return Action.MORE",
        "        if state.in_menu or state.in_text_prompt:",
        "            return Action.ESC",
        "        if state.in_yn_prompt:",
        "            return key('n')",
        "        return Action.WAIT",
    ]
    pad_count = target_sloc - prelude_count - len(tail)
    assert pad_count >= 0, f"target_sloc={target_sloc} too small"
    for i in range(pad_count):
        lines.append(f"        _v_{i} = {i}")
    lines.extend(tail)
    code = "\n".join(lines) + "\n"
    actual_sloc = sum(
        1 for ln in code.splitlines() if ln.strip() and not ln.strip().startswith("#")
    )
    assert actual_sloc == target_sloc, f"Expected {target_sloc} SLOC, got {actual_sloc}"
    assert len(code.splitlines()) == target_sloc
    return code


def _build_exact_sloc_skill(target_sloc: int, fn_name: str = "helper_step") -> str:
    """Builds a valid skills module with exact SLOC == `target_sloc` and zero blank/comment lines."""
    lines = [
        "from lox.env.actions import Action",
        f"def {fn_name}(state):",
        "    _ = state",
    ]
    tail = ["    return Action.WAIT"]
    pad_count = target_sloc - len(lines) - len(tail)
    assert pad_count >= 0, f"target_sloc={target_sloc} too small"
    for i in range(pad_count):
        lines.append(f"    _s_{i} = {i}")
    lines.extend(tail)
    code = "\n".join(lines) + "\n"
    actual_sloc = sum(
        1 for ln in code.splitlines() if ln.strip() and not ln.strip().startswith("#")
    )
    assert actual_sloc == target_sloc, f"Expected {target_sloc} SLOC, got {actual_sloc}"
    assert len(code.splitlines()) == target_sloc
    return code


def _make_run(
    *,
    run_id: str,
    seed: int,
    primary_metric: float,
    policy_hash: str,
    steps: int = 40,
    exc_cnt: int = 0,
) -> Any:
    from lox.core.records import RunRecord, pack_step_offsets

    terminal = "exception" if exc_cnt > 0 else "death"
    aux = {"policy_exceptions": float(exc_cnt)} if exc_cnt > 0 else {}
    return RunRecord(
        run_id=run_id,
        policy_hash=policy_hash,
        seed=int(seed),
        primary_metric=float(primary_metric),
        aux_metrics=aux,
        steps=int(steps),
        terminal_reason=terminal,
        penultimate_state={"hp": 10, "max_hp": 14, "depth": 1},
        action_bytes=b"." * max(1, int(steps)),
        step_byte_offsets=pack_step_offsets(list(range(max(1, int(steps)) + 1))),
    )


class _DeterministicPool:
    """Deterministic seed-keyed eval pool supporting `evaluate` and `evaluate_batch`."""

    def __init__(
        self,
        score_fn: Any,
        *,
        exc_fn: Any | None = None,
        on_bench_eval: Any | None = None,
    ) -> None:
        self._score_fn = score_fn
        self._exc_fn = exc_fn
        self._on_bench_eval = on_bench_eval
        self.evaluate_calls: list[dict[str, Any]] = []

    def _eval_one(
        self,
        policy_code: str,
        seed: int,
        skills: dict[str, str] | None,
        cohort_id: str,
    ) -> Any:
        from lox.core.records import compute_policy_hash

        p_hash = compute_policy_hash(policy_code, skills)
        pm = float(self._score_fn(policy_code, int(seed), skills))
        exc_cnt = (
            int(self._exc_fn(policy_code, int(seed), skills))
            if self._exc_fn is not None
            else 0
        )
        return _make_run(
            run_id=f"{cohort_id}_{p_hash[:6]}_{seed}",
            seed=int(seed),
            primary_metric=pm,
            policy_hash=p_hash,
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
    ) -> list[Any]:
        if "bench" in str(cohort_id).lower() and self._on_bench_eval is not None:
            self._on_bench_eval(cohort_id, list(seeds))
        self.evaluate_calls.append(
            {
                "cohort_id": cohort_id,
                "seeds": list(seeds),
                "max_steps": max_steps,
                "store_replay_bytes": store_replay_bytes,
                "allow_menu_linger": allow_menu_linger,
                "steps_per_dlvl": steps_per_dlvl,
                "hard_max_steps": hard_max_steps,
                "trace_calls": trace_calls,
            }
        )
        return [self._eval_one(policy_code, int(s), skills, cohort_id) for s in seeds]

    def evaluate_batch(self, tasks: list[dict[str, Any]]) -> list[Any]:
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


def _make_strategist_llm(
    *,
    contract_code: str | None = None,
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
                                "strategic_brief": "Hardened gate contract",
                                "target_cliff_id": "cliff_hardened",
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
                "completion_tokens": 30,
                "cost": cost,
            }
        return resp

    return _llm


def _make_scripted_coder_llm(edits_by_gen_or_iter: list[str | None]) -> Any:
    """Writes `edits_by_gen_or_iter[idx]` on each step that requests edits; None => no edit."""
    idx = {"n": 0}

    def _llm(
        messages: list[dict[str, Any]],
        tool_specs: list[dict[str, Any]],
        allow_tools: bool,
        agent_role: str,
    ) -> dict[str, Any]:
        _ = (tool_specs, allow_tools, agent_role)
        called_tools: set[str] = set()
        for msg in messages:
            if msg.get("role") == "tool" and msg.get("name"):
                called_tools.add(str(msg["name"]))
            for tc in msg.get("tool_calls") or ():
                fn = tc.get("function", {})
                if fn.get("name"):
                    called_tools.add(str(fn["name"]))

        cur_idx = idx["n"]
        target_code = (
            edits_by_gen_or_iter[cur_idx]
            if cur_idx < len(edits_by_gen_or_iter)
            else None
        )
        if target_code is None:
            idx["n"] += 1
            return {"content": "No edits needed."}

        if "record_hypotheses" not in called_tools:
            return {
                "content": "",
                "tool_calls": [
                    {
                        "id": "hyp_1",
                        "function": {
                            "name": "record_hypotheses",
                            "arguments": json.dumps(
                                {
                                    "hypotheses": [
                                        "H1: Wait loop limits progress",
                                        "H2: Movement policy improves score",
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
            return {
                "content": "",
                "tool_calls": [
                    {
                        "id": "wf_1",
                        "function": {
                            "name": "write_file",
                            "arguments": json.dumps(
                                {"path": "policy.py", "content": target_code}
                            ),
                        },
                    }
                ],
            }
        idx["n"] += 1
        return {"content": "Applied workspace edit."}

    return _llm


def _make_clean_auditor_llm() -> Any:
    def _llm(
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
                    "id": "aud_1",
                    "function": {
                        "name": "submit_audit",
                        "arguments": json.dumps({"findings": []}),
                    },
                }
            ],
        }

    return _llm


# ---------------------------------------------------------------------------
# M01 & M02: Modularity Boundary Conditions (`validate.py`)
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_m01_modularity_activation_exact_threshold_with_smaller_per_file_cap(
    tmp_path: Path,
) -> None:
    """Kills M01: total_sloc == activation_threshold_sloc MUST NOT trigger per-file cap."""
    from lox.lang.validate import (
        check_workspace_modularity,
        close_smoke_harness_cache,
        validate_workspace,
    )

    try:
        # Case A: policy=260 + skill=40 -> total_sloc == 300 == activation_threshold_sloc,
        # while max_policy_sloc=200 < 260. Must pass since total <= threshold.
        pol_260 = _build_exact_sloc_policy(260)
        skill_40 = _build_exact_sloc_skill(40, fn_name="aux_step")
        assert (
            check_workspace_modularity(
                pol_260,
                {"aux": skill_40},
                max_policy_sloc=200,
                max_skill_sloc=200,
                activation_threshold_sloc=300,
            )
            == []
        )

        # Crossing threshold by 1 SLOC (301 > 300) MUST trigger the cap!
        pol_261 = _build_exact_sloc_policy(261)
        errs_301 = check_workspace_modularity(
            pol_261,
            {"aux": skill_40},
            max_policy_sloc=200,
            max_skill_sloc=200,
            activation_threshold_sloc=300,
        )
        assert len(errs_301) == 1
        assert "policy.py" in errs_301[0]

        # Case B: Single-file policy=300 with max_policy_sloc=250 in validate_workspace
        pol_300 = _build_exact_sloc_policy(300)
        assert (
            check_workspace_modularity(
                pol_300,
                {},
                max_policy_sloc=250,
                max_skill_sloc=250,
                activation_threshold_sloc=300,
            )
            == []
        )
        ws = tmp_path / "ws_m01"
        ws.mkdir()
        (ws / "policy.py").write_text(pol_300, encoding="utf-8")
        res = validate_workspace(ws, smoke_steps=5, max_policy_sloc=250)
        assert res.ok is True
        assert res.modularity_errors == []
    finally:
        close_smoke_harness_cache()


@pytest.mark.unit
def test_m02_modularity_allows_policy_at_exact_max_cap_above_threshold(
    tmp_path: Path,
) -> None:
    """Kills M02: pol_sloc == max_policy_sloc with total_sloc > threshold MUST pass."""
    from lox.lang.validate import (
        check_workspace_modularity,
        close_smoke_harness_cache,
        validate_workspace,
    )

    try:
        # policy=300 (== max_policy_sloc) + skill=10 -> total_sloc=310 (> 300 threshold)
        pol_300 = _build_exact_sloc_policy(300)
        skill_10 = _build_exact_sloc_skill(10, fn_name="tiny_helper")
        assert (
            check_workspace_modularity(
                pol_300,
                {"tiny": skill_10},
                max_policy_sloc=300,
                max_skill_sloc=300,
                activation_threshold_sloc=300,
            )
            == []
        )

        ws = tmp_path / "ws_m02"
        ws.mkdir()
        (ws / "skills").mkdir()
        (ws / "policy.py").write_text(pol_300, encoding="utf-8")
        (ws / "skills" / "tiny.py").write_text(skill_10, encoding="utf-8")

        res_ok = validate_workspace(
            ws, smoke_steps=5, max_policy_sloc=300, max_skill_sloc=300
        )
        assert res_ok.ok is True
        assert res_ok.modularity_errors == []

        # One line over cap (301 > 300) MUST fail
        pol_301 = _build_exact_sloc_policy(301)
        errs = check_workspace_modularity(
            pol_301,
            {"tiny": skill_10},
            max_policy_sloc=300,
            max_skill_sloc=300,
            activation_threshold_sloc=300,
        )
        assert len(errs) == 1
        assert "policy.py" in errs[0]
    finally:
        close_smoke_harness_cache()


# ---------------------------------------------------------------------------
# M06: `trace_calls=True` Call Attribution (`compiler.py`)
# ---------------------------------------------------------------------------


@pytest.mark.gym
def test_m06_trace_calls_true_records_policy_fn_calls_and_stack_attribution() -> None:
    """Kills M06: compile_policy_package(..., trace_calls=True) MUST populate fn_calls & active_fn."""
    from lox.env.harness import NetHackHarness
    from lox.lang.compiler import compile_policy_package, reseed_episode_rng

    pol_code = """\
from lox.env.actions import Action, key


def leaf_score(step_idx):
    return step_idx % 2


class Policy:
    def decide(self, state):
        _ = leaf_score(state.step_count)
        if state.waiting_for_space:
            return Action.MORE
        if state.in_menu or state.in_text_prompt:
            return Action.ESC
        if state.in_yn_prompt:
            return key("n")
        return Action.WAIT

    def step(self, state):
        return self.decide(state)
"""
    reseed_episode_rng(42)
    compiled_traced = compile_policy_package(pol_code, trace_calls=True)
    runner_traced = compiled_traced.create_runner()

    h = NetHackHarness(max_steps=15, allow_menu_linger=True)
    try:
        st = h.reset(seed=42)
        seen_active_fns: list[str] = []
        for _ in range(5):
            act, active_fn = runner_traced.next_action(st)
            seen_active_fns.append(active_fn)
            st, done, _ = h.step(act)
            if done:
                break

        assert runner_traced.tracer.fn_calls.get("step", 0) >= 1
        assert runner_traced.tracer.fn_calls.get("decide", 0) >= 1
        assert runner_traced.tracer.fn_calls.get("leaf_score", 0) >= 1
        assert runner_traced.tracer.fn_turns.get("decide", 0) >= 1
        assert all(fn == "decide" for fn in seen_active_fns)

        # Contrast with trace_calls=False
        reseed_episode_rng(42)
        compiled_fast = compile_policy_package(pol_code, trace_calls=False)
        runner_fast = compiled_fast.create_runner()
        st2 = h.reset(seed=42)
        _act2, active_fn2 = runner_fast.next_action(st2)
        assert runner_fast.tracer.fn_calls == {}
        assert active_fn2 != "decide"
    finally:
        h.close()


# ---------------------------------------------------------------------------
# M10: Worker-Side IPC Replay Compression (`pool.py`)
# ---------------------------------------------------------------------------


@pytest.mark.gym
def test_m10_run_single_episode_compress_replay_ipc_true_returns_compressed_blobs() -> (
    None
):
    """Kills M10: compress_replay_ipc=True MUST return LOXZ-compressed action_bytes & offsets."""
    from lox.core.records import (
        _REPLAY_ZLIB_MAGIC,
        compute_policy_hash,
        decompress_replay_blob,
    )
    from lox.runner.pool import run_single_episode

    p_hash = compute_policy_hash(_POLICY_BETTER, {})
    base_task: dict[str, Any] = {
        "run_id": "m10_raw",
        "seed": 11,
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
    raw_rec = run_single_episode(base_task)
    assert len(raw_rec.action_bytes) > 0
    assert len(raw_rec.step_byte_offsets) > 0
    assert not raw_rec.action_bytes.startswith(_REPLAY_ZLIB_MAGIC)
    assert not raw_rec.step_byte_offsets.startswith(_REPLAY_ZLIB_MAGIC)

    comp_task = dict(base_task, run_id="m10_ipc", compress_replay_ipc=True)
    comp_rec = run_single_episode(comp_task)
    assert comp_rec.action_bytes.startswith(_REPLAY_ZLIB_MAGIC)
    assert comp_rec.step_byte_offsets.startswith(_REPLAY_ZLIB_MAGIC)
    assert decompress_replay_blob(comp_rec.action_bytes) == raw_rec.action_bytes
    assert (
        decompress_replay_blob(comp_rec.step_byte_offsets) == raw_rec.step_byte_offsets
    )


# ---------------------------------------------------------------------------
# M13 & M14: Outer Gate PURIFY Exact Threshold & Safety Gate (`evalue_gate.py`)
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_m13_outer_gate_purify_allows_exact_min_loc_reduction_boundary() -> None:
    """Kills M13: exact cut == min_purify_loc_reduction (0.20, 100 -> 80) MUST NOT reject with REJECT_PURIFY_LOC."""
    from lox.engine.evalue_gate import PolicySnapshot, run_sequential_evalue_gate

    inc = PolicySnapshot(policy_code=_build_exact_sloc_policy(100, marker="INC_100"))
    cand_80 = PolicySnapshot(policy_code=_build_exact_sloc_policy(80, marker="CAND_80"))
    cand_81 = PolicySnapshot(policy_code=_build_exact_sloc_policy(81, marker="CAND_81"))

    assert inc.total_loc == 100 and inc.total_sloc == 100
    assert cand_80.total_loc == 80 and cand_80.total_sloc == 80
    assert cand_81.total_loc == 81 and cand_81.total_sloc == 81

    def _score(code: str, seed: int, skills: dict[str, str] | None) -> float:
        _ = skills
        base = 2.0 + (seed % 5) * 0.1
        if "CAND_80" in code or "CAND_81" in code:
            return base + 0.5
        return base

    pool = _DeterministicPool(_score)
    seeds = list(range(30_000, 30_064))

    verdict_exact = run_sequential_evalue_gate(
        cand_80,
        inc,
        pool,  # type: ignore[arg-type]
        iter(seeds),
        mode="PURIFY",
        min_purify_loc_reduction=0.20,
        alpha=0.10,
        beta=0.10,
        batch_size=8,
        max_n=64,
        max_steps=200,
    )
    assert verdict_exact.status != "REJECT_PURIFY_LOC"
    assert verdict_exact.status == "PROMOTE"

    verdict_short = run_sequential_evalue_gate(
        cand_81,
        inc,
        pool,  # type: ignore[arg-type]
        iter(seeds),
        mode="PURIFY",
        min_purify_loc_reduction=0.20,
        alpha=0.10,
        beta=0.10,
        batch_size=8,
        max_n=64,
        max_steps=200,
    )
    assert verdict_short.status == "REJECT_PURIFY_LOC"


@pytest.mark.unit
@pytest.mark.parametrize("gate_method", ["ons", "gs_t"])
def test_m14_outer_gate_rejects_safety_immediately_on_candidate_exception(
    gate_method: Any,
) -> None:
    """Kills M14: any candidate exception on unseen seeds MUST return REJECT_SAFETY even with high score."""
    from lox.engine.evalue_gate import PolicySnapshot, run_sequential_evalue_gate

    inc = PolicySnapshot(policy_code=_POLICY_MINIMAL)
    cand = PolicySnapshot(policy_code=_POLICY_BETTER)
    seeds = list(range(40_000, 40_064))
    fault_seed = seeds[3]

    pool = _DeterministicPool(
        lambda code, seed, skills: 10.0 if "MARKER_BETTER" in code else 1.0,
        exc_fn=lambda code, seed, skills: (
            1 if ("MARKER_BETTER" in code and int(seed) == fault_seed) else 0
        ),
    )

    verdict = run_sequential_evalue_gate(
        cand,
        inc,
        pool,  # type: ignore[arg-type]
        iter(seeds),
        mode="CAPABILITY",
        gate_method=gate_method,
        alpha=0.10,
        beta=0.10,
        batch_size=8,
        max_n=64,
        max_steps=200,
    )
    assert verdict.status == "REJECT_SAFETY"
    assert verdict.cand_exceptions >= 1


# ---------------------------------------------------------------------------
# M17: Selective Replay Blob Storage (`_inner_loop.py`)
# ---------------------------------------------------------------------------


@pytest.mark.integration
def test_m17_inner_loop_skips_duckdb_replay_bytes_for_non_peak_non_satisfied_iter(
    tmp_path: Path,
) -> None:
    """Kills M17: non-peak, non-satisfied iterations MUST persist empty action_bytes in DuckDB while trace_window works."""
    from lox.author.roles import ExecutionAuditor, ProactiveStrategist
    from lox.core.records import compute_policy_hash
    from lox.db.run_store import RunStore
    from lox.engine.archive import TemperingArchive
    from lox.engine.evalue_gate import PolicySnapshot
    from lox.engine.orchestrator import Orchestrator, OrchestratorConfig
    from lox.lang.validate import close_smoke_harness_cache

    try:
        db_path = str(tmp_path / "m17_replay.duckdb")
        ws_dir = tmp_path / "ws_m17"
        store = RunStore(db_path=db_path)

        pol_it1 = _POLICY_BETTER.replace("MARKER_BETTER", "ITER1_PEAK")
        pol_it2 = _POLICY_BETTER.replace("MARKER_BETTER", "ITER2_WORSE")
        hash_it1 = compute_policy_hash(pol_it1, {})
        hash_it2 = compute_policy_hash(pol_it2, {})

        # Contract requires mean >= 10.0 so neither iter 1 (6.0) nor iter 2 (1.0) is SATISFIED.
        high_bar_contract = """\
def evaluate_contract(cohort, baseline):
    _ = baseline
    mean_p = sum(float(r["primary_metric"]) for r in cohort) / max(1, len(cohort))
    return {"passed": mean_p >= 10.0, "score": mean_p, "details": f"mean={mean_p:.2f}"}
"""

        def _score(code: str, seed: int, skills: dict[str, str] | None) -> float:
            _ = (seed, skills)
            if "ITER1_PEAK" in code:
                return 6.0
            if "ITER2_WORSE" in code:
                return 1.0
            return 4.0

        pool = _DeterministicPool(_score)
        arch = TemperingArchive(
            PolicySnapshot(policy_code=_POLICY_MINIMAL),
            db_path=db_path,
            initial_primary=4.0,
        )

        # On iter 3, WorkspaceTools should still be able to inspect iter 2 runs via in-memory latest_runs.
        it3_trace_checks: list[str] = []

        def _extra_tools(tools: Any) -> tuple[list[dict[str, Any]], dict[str, Any]]:
            if tools.cohort_runs and tools.cohort_runs[0].policy_hash == hash_it2:
                out = tools.trace_window(
                    tools.cohort_runs[0].run_id, start_step=0, end_step=5
                )
                it3_trace_checks.append(out)
            return [], {}

        orch = Orchestrator(
            archive=arch,
            run_store=store,
            eval_pool=pool,  # type: ignore[arg-type]
            strategist=ProactiveStrategist(
                _make_strategist_llm(contract_code=high_bar_contract)
            ),
            auditor=ExecutionAuditor(_make_clean_auditor_llm()),
            coder_llm_fn=_make_scripted_coder_llm([pol_it1, pol_it2, None]),
            workspace_dir=ws_dir,
            config=OrchestratorConfig(
                max_inner_iters=3,
                base_seeds_n=4,
                dev_seeds_n=4,
                pilot_seeds_n=4,
                evalue_max_n=8,
                evalue_batch_size=4,
                smoke_steps=5,
                enable_regression_floor=False,
                pre_gate_probe_ckpts=0,
            ),
            extra_coder_tools_fn=_extra_tools,
        )
        summary = orch.run_generation(1)
        assert summary.inner_exit_reason != "SATISFIED"

        rows_it1 = store.load_cohort(cohort_id=f"dev_g1_it1_{hash_it1[:8]}")
        rows_it2 = store.load_cohort(cohort_id=f"dev_g1_it2_{hash_it2[:8]}")
        assert len(rows_it1) == 4
        assert len(rows_it2) == 4

        # Iter 1 was peak -> action_bytes persisted
        assert all(len(r.action_bytes) > 0 for r in rows_it1)
        # Iter 2 was neither peak nor satisfied -> DuckDB replay blobs MUST be empty
        assert all(r.action_bytes == b"" for r in rows_it2)
        assert all(r.step_byte_offsets == b"" for r in rows_it2)
        # Ephemeral / in-memory latest_runs still served trace_window in iter 3
        assert len(it3_trace_checks) >= 1
    finally:
        close_smoke_harness_cache()


# ---------------------------------------------------------------------------
# M18 & M19: Blind Exception Safety & Append-Only Regression Floor (`_verification.py`)
# ---------------------------------------------------------------------------


@pytest.mark.integration
def test_m18_blind_verification_rejects_blind_exceptions_despite_high_mean(
    tmp_path: Path,
) -> None:
    """Kills M18: candidate with cand_mean >= floor MUST fail blind verification if exc_cnt > 0."""
    from lox.author.roles import ExecutionAuditor, ProactiveStrategist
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
        db_path = str(tmp_path / "m18_blind_exc.duckdb")
        ws_dir = tmp_path / "ws_m18"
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
            pre_gate_probe_ckpts=0,
        )
        all_dev = dev_seeds(1, n=24)
        _diag_seeds, blind_seeds = split_diag_and_blind_seeds(all_dev, blind_n=8)
        blind_fault_seed = blind_seeds[0]

        cand_pol = _POLICY_BETTER.replace("MARKER_BETTER", "BLIND_EXC_HIGH_MEAN")
        pool = _DeterministicPool(
            lambda code, seed, skills: (
                8.0 if "BLIND_EXC_HIGH_MEAN" in code else 4.0
            ),
            exc_fn=lambda code, seed, skills: (
                1
                if ("BLIND_EXC_HIGH_MEAN" in code and int(seed) == blind_fault_seed)
                else 0
            ),
        )
        arch = TemperingArchive(
            PolicySnapshot(policy_code=_POLICY_MINIMAL),
            db_path=db_path,
            initial_primary=4.0,
        )

        captured_coder_msgs: list[list[dict[str, Any]]] = []
        base_coder = _make_scripted_coder_llm([cand_pol, None])

        def _capturing_coder(
            messages: list[dict[str, Any]],
            tool_specs: list[dict[str, Any]],
            allow_tools: bool,
            agent_role: str,
        ) -> dict[str, Any]:
            captured_coder_msgs.append([dict(m) for m in messages])
            return base_coder(messages, tool_specs, allow_tools, agent_role)

        orch = Orchestrator(
            archive=arch,
            run_store=store,
            eval_pool=pool,  # type: ignore[arg-type]
            strategist=ProactiveStrategist(_make_strategist_llm()),
            auditor=ExecutionAuditor(_make_clean_auditor_llm()),
            coder_llm_fn=_capturing_coder,
            workspace_dir=ws_dir,
            config=cfg,
        )
        summary = orch.run_generation(1)
        assert summary.inner_exit_reason != "SATISFIED"
        assert summary.inner_iterations == 2
        iter2_text = "\n".join(
            str(m.get("content", "")) for m in captured_coder_msgs[-1]
        )
        assert "blind_verify_failure" in iter2_text or "blind" in iter2_text.lower()
    finally:
        close_smoke_harness_cache()


@pytest.mark.integration
def test_m19_locked_regression_floor_is_strictly_append_only_across_generations(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Kills M19: if S1 locks in Gen 1, Gen 2 failing S1 and passing S2 MUST keep S1 locked."""
    from lox.author.roles import ExecutionAuditor, ProactiveStrategist
    from lox.db.run_store import RunStore
    from lox.engine.archive import TemperingArchive
    from lox.engine.evalue_gate import PolicySnapshot
    from lox.engine.orchestrator import Orchestrator, OrchestratorConfig
    from lox.env.benchmarks import nethack_scenarios
    from lox.lang.validate import close_smoke_harness_cache

    s1 = nethack_scenarios.SCENARIO_ARCHETYPES[0]
    s2 = nethack_scenarios.SCENARIO_ARCHETYPES[1]
    phase = {"gen": 1}

    def _fake_scenario_gate(
        policy_code: str,
        skills: dict[str, str] | None = None,
        *,
        seed: int = 42,
        max_steps: int = 80,
        scenarios: list[str] | tuple[str, ...] | None = None,
        include_archetypes: bool = True,
        include_prompt_torture: bool = True,
    ) -> dict[str, Any]:
        _ = (policy_code, skills, max_steps, include_archetypes, include_prompt_torture)
        target_list = list(scenarios) if scenarios is not None else [s1, s2]
        active_scenario = s1 if phase["gen"] == 1 else s2
        res = [
            {
                "scenario": sc,
                "seed": seed + i,
                "passed": (sc == active_scenario),
                "steps": 10,
                "depth": 1,
                "exceptions": 0,
                "livelocked": False,
                "prompt_aborts": 0,
                "end_reason": "max_steps",
            }
            for i, sc in enumerate(target_list)
        ]
        passed_cnt = sum(1 for r in res if r["passed"])
        return {
            "passed_count": passed_cnt,
            "total_count": len(res),
            "pass_rate": passed_cnt / max(1, len(res)),
            "exceptions": 0,
            "prompt_livelocks": 0,
            "scenario_results": res,
        }

    orig_gate = nethack_scenarios.run_scenario_gate
    monkeypatch.setattr(nethack_scenarios, "run_scenario_gate", _fake_scenario_gate)
    for mod_name, mod in list(sys.modules.items()):
        if mod_name.startswith("lox.") and mod is not None:
            for attr_name, val in list(vars(mod).items()):
                if val is orig_gate:
                    monkeypatch.setattr(mod, attr_name, _fake_scenario_gate)

    try:
        db_path = str(tmp_path / "m19_floor.duckdb")
        ws_dir = tmp_path / "ws_m19"
        store = RunStore(db_path=db_path)
        pool = _DeterministicPool(lambda code, seed, skills: 4.0)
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
            coder_llm_fn=_make_scripted_coder_llm([None, None]),
            workspace_dir=ws_dir,
            config=OrchestratorConfig(
                max_inner_iters=1,
                base_seeds_n=4,
                dev_seeds_n=4,
                pilot_seeds_n=4,
                evalue_max_n=8,
                evalue_batch_size=4,
                smoke_steps=5,
                enable_regression_floor=True,
                pre_gate_probe_ckpts=0,
            ),
        )

        phase["gen"] = 1
        orch.run_generation(1)
        floor_g1 = orch.locked_regression_floor
        assert s1 in floor_g1.locked_scenarios
        assert s2 not in floor_g1.locked_scenarios

        phase["gen"] = 2
        orch.run_generation(2)
        floor_g2 = orch.locked_regression_floor
        assert s1 in floor_g2.locked_scenarios
        assert s2 in floor_g2.locked_scenarios
    finally:
        close_smoke_harness_cache()


# ---------------------------------------------------------------------------
# M21 & M22: Exact Campaign Budget Boundary Caps (`_campaign.py`)
# ---------------------------------------------------------------------------


@pytest.mark.integration
def test_m21_campaign_stops_at_exact_max_cost_usd_boundary(tmp_path: Path) -> None:
    """Kills M21: cumulative cost_usd == max_cost_usd (1.00 == 1.00) MUST stop before next gen."""
    from lox.author.roles import ExecutionAuditor, ProactiveStrategist
    from lox.db.run_store import RunStore
    from lox.engine.archive import TemperingArchive
    from lox.engine.evalue_gate import PolicySnapshot
    from lox.engine.orchestrator import Orchestrator, OrchestratorConfig
    from lox.lang.validate import close_smoke_harness_cache

    try:
        db_path = str(tmp_path / "m21_cost.duckdb")
        ws_dir = tmp_path / "ws_m21"
        store = RunStore(db_path=db_path)
        pool = _DeterministicPool(lambda code, seed, skills: 4.0)
        arch = TemperingArchive(
            PolicySnapshot(policy_code=_POLICY_MINIMAL),
            db_path=db_path,
            initial_primary=4.0,
        )
        gens_started = {"n": 0}

        def _on_gen() -> None:
            gens_started["n"] += 1

        # Exact binary-representable costs: 0.50 + 0.50 == 1.00 == max_cost_usd
        orch = Orchestrator(
            archive=arch,
            run_store=store,
            eval_pool=pool,  # type: ignore[arg-type]
            strategist=ProactiveStrategist(
                _make_strategist_llm(cost=0.50, on_call=_on_gen)
            ),
            auditor=ExecutionAuditor(_make_clean_auditor_llm()),
            coder_llm_fn=_make_scripted_coder_llm([None, None, None, None]),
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
                pre_gate_probe_ckpts=0,
            ),
        )
        summaries = orch.run_campaign(start_gen=1, num_generations=4)
        assert len(summaries) == 2
        assert gens_started["n"] == 2
        assert sum(s.cost_usd for s in summaries) == 1.00
    finally:
        close_smoke_harness_cache()


@pytest.mark.integration
def test_m22_campaign_stops_at_exact_max_wall_hours_boundary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Kills M22: elapsed_hours == max_wall_hours (1.0 == 1.0) MUST stop before next gen."""
    from lox.author.roles import ExecutionAuditor, ProactiveStrategist
    from lox.db.run_store import RunStore
    from lox.engine.archive import TemperingArchive
    from lox.engine.evalue_gate import PolicySnapshot
    from lox.engine.orchestrator import Orchestrator, OrchestratorConfig
    from lox.lang.validate import close_smoke_harness_cache

    fake_clock = [1000.0]
    monkeypatch.setattr(time, "monotonic", lambda: fake_clock[0])

    try:
        db_path = str(tmp_path / "m22_wall.duckdb")
        ws_dir = tmp_path / "ws_m22"
        store = RunStore(db_path=db_path)
        pool = _DeterministicPool(lambda code, seed, skills: 4.0)
        arch = TemperingArchive(
            PolicySnapshot(policy_code=_POLICY_MINIMAL),
            db_path=db_path,
            initial_primary=4.0,
        )
        gens_started = {"n": 0}

        def _advance_half_hour() -> None:
            gens_started["n"] += 1
            fake_clock[0] += 1800.0  # exactly 0.5 hours per generation

        orch = Orchestrator(
            archive=arch,
            run_store=store,
            eval_pool=pool,  # type: ignore[arg-type]
            strategist=ProactiveStrategist(
                _make_strategist_llm(on_call=_advance_half_hour)
            ),
            auditor=ExecutionAuditor(_make_clean_auditor_llm()),
            coder_llm_fn=_make_scripted_coder_llm([None, None, None, None]),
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
                pre_gate_probe_ckpts=0,
            ),
        )
        summaries = orch.run_campaign(start_gen=1, num_generations=4)
        assert len(summaries) == 2
        assert gens_started["n"] == 2
    finally:
        close_smoke_harness_cache()


# ---------------------------------------------------------------------------
# M26 & M27: Async Frozen Benchmark Draining (`_campaign.py`, `_benchmark.py`)
# ---------------------------------------------------------------------------


@pytest.mark.integration
def test_m26_run_campaign_drains_pending_async_benchmark_before_returning(
    tmp_path: Path,
) -> None:
    """Kills M26: run_campaign MUST drain async benchmark before returning (without external wait)."""
    from lox.author.roles import ExecutionAuditor, ProactiveStrategist
    from lox.db.run_store import RunStore
    from lox.engine.archive import TemperingArchive
    from lox.engine.evalue_gate import PolicySnapshot
    from lox.engine.orchestrator import Orchestrator, OrchestratorConfig
    from lox.lang.validate import close_smoke_harness_cache

    bench_finished = threading.Event()
    bench_calls = {"n": 0}

    def _on_bench(cohort_id: str, seeds: list[int]) -> None:
        _ = (cohort_id, seeds)
        bench_calls["n"] += 1
        time.sleep(0.15)
        bench_finished.set()

    orch: Orchestrator | None = None
    try:
        db_path = str(tmp_path / "m26_drain.duckdb")
        ws_dir = tmp_path / "ws_m26"
        store = RunStore(db_path=db_path)
        pool = _DeterministicPool(
            lambda code, seed, skills: 8.0 if "MARKER_BETTER" in code else 4.0,
            on_bench_eval=_on_bench,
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
            coder_llm_fn=_make_scripted_coder_llm([_POLICY_BETTER]),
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
                pre_gate_probe_ckpts=0,
            ),
        )
        summaries = orch.run_campaign(start_gen=1, num_generations=1)
        # MUST already be finished at return time without calling wait_pending_benchmark()
        assert bench_finished.is_set() is True
        assert bench_calls["n"] >= 1
        assert len(summaries) == 1
        assert summaries[0].promoted is True
    finally:
        if orch is not None:
            orch.wait_pending_benchmark()
        close_smoke_harness_cache()


@pytest.mark.integration
def test_m27_back_to_back_run_generation_serializes_async_frozen_benchmark(
    tmp_path: Path,
) -> None:
    """Kills M27: back-to-back async frozen benchmarks MUST wait for prior pending thread."""
    from lox.author.roles import ExecutionAuditor, ProactiveStrategist
    from lox.db.run_store import RunStore
    from lox.engine.archive import TemperingArchive
    from lox.engine.evalue_gate import PolicySnapshot
    from lox.engine.orchestrator import Orchestrator, OrchestratorConfig
    from lox.lang.validate import close_smoke_harness_cache

    lock = threading.Lock()
    state = {"active": 0, "max_active": 0, "total_calls": 0}

    def _on_bench(cohort_id: str, seeds: list[int]) -> None:
        _ = (cohort_id, seeds)
        with lock:
            state["active"] += 1
            state["total_calls"] += 1
            if state["active"] > state["max_active"]:
                state["max_active"] = state["active"]
        try:
            time.sleep(0.25)
        finally:
            with lock:
                state["active"] -= 1

    orch: Orchestrator | None = None
    try:
        db_path = str(tmp_path / "m27_serial.duckdb")
        ws_dir = tmp_path / "ws_m27"
        store = RunStore(db_path=db_path)

        pol_g1 = _POLICY_BETTER.replace("MARKER_BETTER", "PROMOTE_G1")
        pol_g2 = _POLICY_BETTER.replace("MARKER_BETTER", "PROMOTE_G2")

        def _score(code: str, seed: int, skills: dict[str, str] | None) -> float:
            _ = (seed, skills)
            if "PROMOTE_G2" in code:
                return 12.0
            if "PROMOTE_G1" in code:
                return 8.0
            return 4.0

        pool = _DeterministicPool(_score, on_bench_eval=_on_bench)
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
            coder_llm_fn=_make_scripted_coder_llm([pol_g1, pol_g2]),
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
                pre_gate_probe_ckpts=0,
            ),
        )
        s1 = orch.run_generation(1)
        s2 = orch.run_generation(2)
        orch.wait_pending_benchmark()

        assert s1.promoted is True
        assert s2.promoted is True
        assert state["total_calls"] >= 2
        assert state["max_active"] == 1
    finally:
        if orch is not None:
            orch.wait_pending_benchmark()
        close_smoke_harness_cache()
