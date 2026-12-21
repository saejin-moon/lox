from __future__ import annotations

import types
from typing import Any

from lox.env.state import GameState
from lox.lang.instrument import ExecutionTracer

SAFE_BUILTINS: dict[str, Any]
_SAFE_STDLIB_MODULES: dict[str, types.ModuleType]

def prewarm_numpy_internals() -> None: ...
def reseed_episode_rng(seed: int) -> None: ...
def make_analysis_builtins() -> dict[str, Any]: ...

class PolicyRunner:
    instance: Any
    tracer: ExecutionTracer
    trace_calls: bool
    auto_esc_count: int
    subgen_preemptions: int
    policy_exceptions: int
    last_exception_msg: str

    def __init__(
        self,
        policy_instance: Any,
        tracer: ExecutionTracer,
        trace_calls: bool = True,
    ) -> None: ...
    def next_action(self, state: GameState) -> tuple[Any, str]: ...
    def observe_only(self, state: Any) -> None: ...

class CompiledPolicy:
    policy_code: str
    macros_code: str
    max_loop_ticks: int
    trace_calls: bool
    skills: dict[str, str]
    skill_function_names: dict[str, list[str]]
    macro_function_names: list[str]
    policy_function_names: list[str]

    def __init__(
        self,
        policy_code: str,
        macros_code: str = "",
        skills: dict[str, str] | None = None,
        max_loop_ticks: int = 250000,
        trace_calls: bool = True,
    ) -> None: ...
    def create_runner(self) -> PolicyRunner: ...

def compile_policy_and_macros(
    policy_code: str,
    macros_code: str = "",
    skills_tuple: tuple[tuple[str, str], ...] = (),
    max_loop_ticks: int = 250000,
    trace_calls: bool = True,
) -> CompiledPolicy: ...
def compile_policy_package(
    policy_code: str,
    macros_code: str = "",
    skills: dict[str, str] | None = None,
    max_loop_ticks: int = 250000,
    trace_calls: bool = True,
) -> CompiledPolicy: ...

__all__ = [
    "CompiledPolicy",
    "PolicyRunner",
    "SAFE_BUILTINS",
    "compile_policy_and_macros",
    "compile_policy_package",
    "make_analysis_builtins",
    "prewarm_numpy_internals",
    "reseed_episode_rng",
]
