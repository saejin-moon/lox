from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from lox.engine.phase2_contracts import (
    DEFAULT_MAX_POLICY_SLOC as DEFAULT_MAX_POLICY_SLOC,
)
from lox.engine.phase2_contracts import (
    DEFAULT_MAX_SKILL_SLOC as DEFAULT_MAX_SKILL_SLOC,
)
from lox.engine.phase2_contracts import (
    DEFAULT_MODULARITY_THRESHOLD_SLOC as DEFAULT_MODULARITY_THRESHOLD_SLOC,
)

@dataclass
class ValidationResult:
    ok: bool
    ruff_errors: list[dict[str, Any]] = field(default_factory=list)
    sandbox_errors: list[str] = field(default_factory=list)
    smoke_error: str | None = None
    modularity_errors: list[str] = field(default_factory=list)

    def format_summary(self) -> str: ...

def _run_ruff_check(
    target_path: Path,
    timeout_sec: float = 10.0,
    *,
    rel_root: Path | None = None,
    use_cache: bool = True,
) -> list[dict[str, Any]]: ...
def check_workspace_modularity(
    policy_code: str,
    skills: dict[str, str] | None = None,
    *,
    max_policy_sloc: int = DEFAULT_MAX_POLICY_SLOC,
    max_skill_sloc: int = DEFAULT_MAX_SKILL_SLOC,
    activation_threshold_sloc: int = DEFAULT_MODULARITY_THRESHOLD_SLOC,
) -> list[str]: ...
def validate_file_fast(
    workspace_dir: Path | str, rel_path: str
) -> ValidationResult: ...
def validate_workspace(
    workspace_dir: Path | str,
    smoke_seed: int = 1,
    smoke_steps: int = 200,
    benchmark: str = "nethack",
    role: str = "val-hum-law-fem",
    max_policy_sloc: int = DEFAULT_MAX_POLICY_SLOC,
    max_skill_sloc: int = DEFAULT_MAX_SKILL_SLOC,
    enforce_modularity: bool = True,
) -> ValidationResult: ...
def close_smoke_harness_cache() -> None: ...

__all__ = [
    "DEFAULT_MAX_POLICY_SLOC",
    "DEFAULT_MAX_SKILL_SLOC",
    "DEFAULT_MODULARITY_THRESHOLD_SLOC",
    "ValidationResult",
    "check_workspace_modularity",
    "close_smoke_harness_cache",
    "validate_file_fast",
    "validate_workspace",
]
