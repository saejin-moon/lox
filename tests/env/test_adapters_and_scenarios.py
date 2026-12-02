"""Domain-scoped tests for NetHack adapters and scenarios."""

from __future__ import annotations

from lox.env import (
    NetHackHarness,
    get_adapter,
)
from lox.env.actions import Action
from lox.env.base import BenchmarkAdapter, EnvHarness
from lox.env.benchmarks.nethack_scenarios import (
    ALL_SCENARIOS,
    PROMPT_TORTURE_SUITES,
    SCENARIO_ARCHETYPES,
    NetHackScenarioHarness,
    run_scenario_gate,
)
from lox.env.nethack.adapter import NetHackAdapter
from lox.lang.validator import smart_dedent


def test_benchmark_adapter_protocol_and_nethack():
    adapter = get_adapter("nethack")
    assert isinstance(adapter, BenchmarkAdapter)
    assert adapter.name == "nethack"

    harness = adapter.create_harness(max_steps=50)
    assert isinstance(harness, EnvHarness)
    assert isinstance(harness, NetHackHarness)

    state = harness.reset(seed=123)
    assert state is not None
    next_s, _done, _info = harness.step(Action.SEARCH)
    assert next_s is not None
    assert harness.step_count == 1
    harness.close()

    docs = adapter.get_api_docs()
    assert isinstance(docs, str) and len(docs) > 100


def test_nethack_adapter_methods() -> None:
    """NetHackAdapter raw_progress_metrics & search_knowledge_base."""
    adapter = NetHackAdapter()
    pm, aux = adapter.raw_progress_metrics({"max_depth": 4, "score": 120, "turns": 350})
    assert pm == 4.0
    assert aux["score"] == 120.0

    kb_res = adapter.search_knowledge_base("door")
    assert isinstance(kb_res, str)
    assert len(kb_res) > 0


def test_nethack_scenario_contracts_and_ast_fixes():
    # Scenario harness reset/replay_bytes + run_scenario_gate
    sh = NetHackScenarioHarness(scenario="prompt_torture_fountain", max_steps=15)
    try:
        sh.reset(seed=11)
        sh.step(Action.ESC)
        s1 = sh.replay_bytes(seed=11, recorded_bytes=sh.action_bytes)
        assert s1 is not None
        assert len(sh.mem.pos_history) >= 1
    finally:
        sh.close()

    sg = run_scenario_gate(
        "class Policy:\n    def step(self, s):\n        return Action.ESC if (s.in_yn_prompt or s.in_text_prompt) else Action.WAIT\n",
        scenarios=["prompt_torture_fountain"],
        max_steps=15,
    )
    assert sg["total_count"] == 1
    assert sg["scenario_results"][0]["end_reason"] != "running"

    # AST validator fixes
    assert "\t" not in smart_dedent("\tdef f():\n\t\treturn 1\n")


def test_phase5_scenarios_and_prompt_handling():
    assert len(SCENARIO_ARCHETYPES) == 7
    assert len(PROMPT_TORTURE_SUITES) == 4
    assert len(ALL_SCENARIOS) == 11

    adapter = get_adapter("nethack_scenarios")
    assert adapter.name == "nethack_scenarios"

    # Prompt-aware policy resolves text/yn/getobj/getdir/menu prompts cleanly with 0 aborts/exceptions
    clean_pol = """class Policy:
    def run(self, state):
        while True:
            if (
                state.in_text_prompt
                or state.in_yn_prompt
                or state.in_getobj_prompt
                or state.in_getdir_prompt
                or state.in_menu
            ):
                state = yield Action.ESC
            else:
                state = yield Action.S
"""
    res = run_scenario_gate(clean_pol, max_steps=25)
    assert res["exceptions"] == 0
    assert res["prompt_livelocks"] == 0
    assert res["passed_count"] == len(ALL_SCENARIOS)
