from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from lox.core.records import RunRecord
from lox.engine.phase2_contracts import EvalTaskSpec

def compute_adaptive_step_budget(
    base_max_steps: int,
    *,
    max_depth: int,
    dungeons_visited: int = 1,
    steps_per_dlvl: int = 0,
    hard_max_steps: int | None = None,
) -> int: ...
def run_single_episode(task: EvalTaskSpec | dict[str, Any]) -> RunRecord: ...

class PersistentEvalPool:
    workers: int
    role: str
    max_steps: int
    benchmark: str
    steps_per_dlvl: int
    hard_max_steps: int | None
    lean_obs: bool
    episode_timeout_secs: float | None

    def __init__(
        self,
        workers: int | None = None,
        role: str = "val-hum-law-fem",
        max_steps: int = 10_000,
        benchmark: str = "nethack",
        steps_per_dlvl: int = 0,
        hard_max_steps: int | None = None,
        lean_obs: bool = True,
        episode_timeout_secs: float | None = 180.0,
    ) -> None: ...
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
    ) -> list[RunRecord]: ...
    def evaluate_batch(
        self,
        tasks: Sequence[EvalTaskSpec | dict[str, Any]],
    ) -> list[RunRecord]: ...
    def close(self) -> None: ...

__all__ = [
    "PersistentEvalPool",
    "compute_adaptive_step_budget",
    "run_single_episode",
]
