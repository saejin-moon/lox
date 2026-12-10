"""Domain-scoped tests for LOX."""

from __future__ import annotations

import pytest

from lox.env.actions import Action
from lox.env.harness import NetHackHarness
from lox.lang.compiler import compile_policy_and_macros
from lox.lang.instrument import PolicyLoopError
from lox.lang.validator import (
    PolicyValidationError,
    validate_python_code,
)


def test_full_python_311_features_supported():
    code = """
@dataclass
class Target:
    y: int
    x: int
    priority: float

def helper_score(d: int) -> float:
    return 1.0 / max(1, d)

class Policy:
    def __init__(self):
        self.visited = set()
        self.history = deque(maxlen=10)
        self.flee_hp = 0.30

    def combat(self, state):
        for m in state.visible_monsters():
            match m.char:
                case 'e':
                    state = yield Action.WAIT
                    return state
                case _:
                    if abs(m.y - state.y) <= 1 and abs(m.x - state.x) <= 1:
                        state = yield DIR_DELTAS.get((m.y - state.y, m.x - state.x), Action.WAIT)
                        return state
        state = yield Action.SEARCH
        return state

    def run(self, state):
        while True:
            self.visited.add((state.y, state.x))
            self.history.append(state.turn)
            scores = {k: helper_score(k) for k in range(1, 4)}
            t = Target(y=state.y, x=state.x, priority=scores[1])
            if state.hp / max(1, state.max_hp) < self.flee_hp:
                state = yield Action.WAIT
            else:
                state = yield from self.combat(state)
"""
    validate_python_code(code)
    compiled = compile_policy_and_macros(code)
    fn_names = compiled.policy_function_names
    assert "combat" in fn_names
    assert "run" in fn_names
    assert "helper_score" in fn_names

    harness = NetHackHarness(max_steps=50)
    try:
        st = harness.reset(seed=101)
        runner = compiled.create_runner()
        for _ in range(10):
            act, active_fn = runner.next_action(st)
            st, done, _ = harness.step(act)
            if done:
                break

        # Verify ExecutionTracer tracked function calls and active turns
        assert runner.tracer.call_counts.get("run", 0) == 1
        assert runner.tracer.call_counts.get("combat", 0) >= 1
        assert runner.tracer.call_counts.get("helper_score", 0) >= 1
        assert runner.tracer.active_turns.get("combat", 0) >= 1
    finally:
        harness.close()


def test_sandbox_blocks_unsafe_constructs():
    with pytest.raises(PolicyValidationError, match="forbidden in policy sandbox"):
        validate_python_code(
            "import os\nclass Policy:\n    def run(self, state):\n        yield Action.WAIT"
        )

    with pytest.raises(PolicyValidationError, match="forbidden in policy sandbox"):
        validate_python_code(
            "class Policy:\n    def run(self, state):\n        eval('1+1')\n        yield Action.WAIT"
        )

    with pytest.raises(PolicyValidationError, match="forbidden in policy sandbox"):
        validate_python_code(
            "class Policy:\n    def run(self, state):\n        x = ().__class__.__base__\n        yield Action.WAIT"
        )


def test_infinite_zero_yield_loop_watchdog():
    bad_code = """
class Policy:
    def run(self, state):
        while True:
            x = 1 + 1
        yield Action.WAIT
"""
    compiled = compile_policy_and_macros(bad_code)
    harness = NetHackHarness(max_steps=20)
    try:
        st = harness.reset(seed=7)
        runner = compiled.create_runner()
        with pytest.raises(PolicyLoopError, match="Infinite zero-yield loop"):
            runner.next_action(st)
    finally:
        harness.close()


def test_call_stack_attribution_and_caller_splice_filtering():
    # 1. Verify that when specialist `handle_combat` calls leaf helper `get_passable_mask`,
    # the turn is attributed to `handle_combat` rather than getting stuck on `get_passable_mask`.
    code = """
class Policy:
    def get_passable_mask(self, state):
        return state.chars == ord('.')

    def handle_combat(self, state):
        _ = self.get_passable_mask(state)
        return Action.SEARCH

    def run(self, state):
        while True:
            act = self.handle_combat(state)
            state = yield act
"""
    compiled = compile_policy_and_macros(code)
    harness = NetHackHarness(max_steps=10)
    try:
        st = harness.reset(seed=55)
        runner = compiled.create_runner()
        act, active_fn = runner.next_action(st)
        assert active_fn == "handle_combat"
        assert runner.tracer.fn_turns.get("handle_combat", 0) == 1
        assert runner.tracer.fn_turns.get("get_passable_mask", 0) == 0
    finally:
        harness.close()


def test_subgenerator_skills_and_emergency_interrupt():
    code = """
class Policy:
    def __init__(self):
        self.flee_hp_ratio = 0.50

    def breach_door(self, state):
        yield seq(Action.OPEN, Action.EAST)
        yield seq(Action.KICK, Action.EAST)
        yield seq(Action.KICK, Action.EAST)

    def run(self, state):
        while True:
            if state.hp / max(1, state.max_hp) < self.flee_hp_ratio:
                state = yield Action.WAIT
                continue
            # Return subgenerator directly
            state = yield from self.breach_door(state)
"""
    compiled = compile_policy_and_macros(code, "")
    runner = compiled.create_runner()

    harness = NetHackHarness(max_steps=50)
    st = harness.reset(seed=42)

    act1, fn1 = runner.next_action(st)
    act2, fn2 = runner.next_action(st)
    act3, fn3 = runner.next_action(st)

    assert act1 is not None
    assert act2 is not None
    assert act3 is not None


def test_v3_tracer_primitive_fastpath_and_leaf_subfunction_attribution():
    """Verifies qualified skill tracing, None-returning invocation counts, and leaf subfunction attribution."""
    from lox.lang.compiler import compile_policy_package

    skills = {
        "goals/explore": '''"""Explore skill calling leaf helpers."""
from lox.env.actions import Action


def _is_blocked(y, x):
    return (y + x) < 0


def _noop_check(state):
    _ = state
    return None


def _open_adjacent_door(state):
    if _is_blocked(state.y, state.x):
        return None
    _noop_check(state)
    return Action.SEARCH


def explore_step(state):
    return _open_adjacent_door(state)
'''
    }
    pol2 = (
        "import skills.goals.explore as explore\n\n"
        "class Policy:\n"
        "    def __init__(self):\n"
        "        self.last_active_goal = ''\n\n"
        "    def step(self, state):\n"
        "        self.last_active_goal = 'explore'\n"
        "        return explore.explore_step(state)\n"
    )
    compiled = compile_policy_package(pol2, "", skills=skills)
    runner = compiled.create_runner()
    h = NetHackHarness(max_steps=10)
    try:
        st = h.reset(seed=42)
        act, fn = runner.next_action(st)
        assert act == Action.SEARCH
        # Unmasks qualified leaf sub-function under goal wrapper and counts None-returning calls too
        assert fn == "explore.goals.explore._open_adjacent_door", fn
        assert runner.tracer.fn_calls.get("goals.explore._is_blocked", 0) >= 1
        assert runner.tracer.fn_calls.get("goals.explore._noop_check", 0) >= 1
        assert (
            runner.tracer.fn_calls.get("explore.goals.explore._open_adjacent_door", 0)
            >= 1
        )
        assert (
            runner.tracer.fn_turns.get("explore.goals.explore._open_adjacent_door", 0)
            >= 1
        )
    finally:
        h.close()


def test_guarded_range_256_fastpath_and_tracer_proxy():
    """Verifies guarded_range n<=256 fast path, loop watchdog enforcement at 257+, and read-only _TracerProxy."""
    from lox.lang.instrument import ExecutionTracer, _TracerProxy

    tracer = ExecutionTracer(max_loop_ticks=300)
    assert list(tracer.guarded_range(range(256))) == list(range(256))
    assert tracer.loop_ticks == 256

    tracer2 = ExecutionTracer(max_loop_ticks=256)
    with pytest.raises(PolicyLoopError):
        list(tracer2.guarded_range(range(257)))

    proxy = _TracerProxy(tracer)
    assert callable(proxy.guarded_range)
    with pytest.raises(AttributeError):
        proxy.tick_loop = lambda: None  # type: ignore[misc]
