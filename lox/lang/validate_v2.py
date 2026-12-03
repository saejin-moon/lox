"""
Fast Mechanical Validation Layer for LOX v2 (`ruff` + Minimal Sandbox + 200-Step Smoke Test).
Replaces policy-time `pyright` stub checks and AST splicing with whole-file/exact-diff
workspace validation.
"""

from __future__ import annotations

import ast
import json
import shutil
import subprocess
import sys
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from lox.env import get_adapter
from lox.env.actions import Action
from lox.env.memory import WorldMemory
from lox.lang.bundle import load_skills_dir
from lox.lang.compiler import compile_policy_package
from lox.lang.sandbox import PolicyValidationError, validate_python_code

_WORLD_MEMORY_PUBLIC_ATTRS: frozenset[str] = frozenset(
    a for a in dir(WorldMemory()) if not a.startswith("_")
)


def _check_api_attributes(source: str, filename: str) -> list[str]:
    """
    Fast AST check catching hallucinated `Action.<attr>` (e.g. `Action.key`) and
    non-existent `state.mem.<attr>` (e.g. `state.mem.stairs_down_mask`) before smoke execution.
    """
    try:
        tree = ast.parse(source, filename=filename)
    except SyntaxError:
        return []

    action_aliases: set[str] = set()
    redefined_action = False
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module == "lox.env.actions":
            for alias in node.names:
                if alias.name == "Action":
                    action_aliases.add(alias.asname or "Action")
        elif isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            if node.name == "Action":
                redefined_action = True
    if not redefined_action and "Action" not in action_aliases:
        action_aliases.add("Action")

    errors: list[str] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Attribute) or node.attr.startswith("_"):
            continue
        # 1. Catch invalid `Action.<attr>` (e.g. `Action.key`)
        if (
            isinstance(node.value, ast.Name)
            and node.value.id in action_aliases
            and not hasattr(Action, node.attr)
        ):
            hint = (
                " Use top-level `from lox.env.actions import key` instead of `Action.key`."
                if node.attr == "key"
                else " Check valid `Action` enum members (e.g. `Action.DOWN`, `Action.OPEN`, `Action.EAT`, `Action.WAIT`)."
            )
            errors.append(
                f"{filename}:{node.lineno}: Invalid Action attribute `{node.value.id}.{node.attr}`.{hint}"
            )
        # 2. Catch invalid `state.mem.<attr>` / `st.mem.<attr>`
        elif (
            isinstance(node.value, ast.Attribute)
            and node.value.attr == "mem"
            and isinstance(node.value.value, ast.Name)
            and node.value.value.id in ("state", "st")
            and node.attr not in _WORLD_MEMORY_PUBLIC_ATTRS
        ):
            errors.append(
                f"{filename}:{node.lineno}: Invalid WorldMemory attribute "
                f"`{node.value.value.id}.mem.{node.attr}`. Available attributes include: "
                "level_exits, remembered_chars, remembered_glyphs, passable_mask, "
                "safe_passable_mask, door_mask, locked_doors, visited, visit_count, "
                "searched_counts, stair_graph, consecutive_stalls, is_oscillating."
            )
    return errors


@dataclass
class ValidationResult:
    """Outcome of mechanical validation (`ruff` + sandbox AST + live smoke rollout)."""

    ok: bool
    ruff_errors: list[dict[str, Any]] = field(default_factory=list)
    sandbox_errors: list[str] = field(default_factory=list)
    smoke_error: str | None = None

    def format_summary(self) -> str:
        if self.ok:
            return "Validation PASSED (ruff + sandbox + smoke)."
        parts: list[str] = ["Validation FAILED:"]
        if self.ruff_errors:
            parts.append("Ruff errors:")
            for err in self.ruff_errors[:20]:
                fn = str(err.get("filename") or "")
                loc = err.get("location") or {}
                row = loc.get("row", 0)
                col = loc.get("column", 0)
                code = str(err.get("code") or "")
                msg = str(err.get("message") or "")
                parts.append(f"  - {fn}:{row}:{col} [{code}] {msg}")
        if self.sandbox_errors:
            parts.append("Sandbox errors:")
            for se in self.sandbox_errors[:20]:
                parts.append(f"  - {se}")
        if self.smoke_error:
            parts.append(f"Smoke error:\n{self.smoke_error}")
        return "\n".join(parts)


def _find_ruff_bin() -> str | None:
    found = shutil.which("ruff")
    if found:
        return found
    sibling = Path(sys.executable).resolve().parent / "ruff"
    if sibling.is_file():
        return str(sibling)
    return None


def _run_ruff_check(
    workspace_dir: Path, timeout_sec: float = 10.0
) -> list[dict[str, Any]]:
    ruff_bin = _find_ruff_bin()
    if not ruff_bin:
        return []
    cmd = [
        ruff_bin,
        "check",
        "--isolated",
        "--no-cache",
        "--select",
        "E,F,B",
        "--ignore",
        "E501",
        "--output-format",
        "json",
        str(workspace_dir),
    ]
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout_sec,
        )
    except Exception as exc:
        return [
            {
                "filename": str(workspace_dir),
                "code": "RUFF_EXEC",
                "message": f"Failed to execute ruff: {type(exc).__name__}: {exc}",
                "location": {"row": 0, "column": 0},
            }
        ]
    raw_out = (proc.stdout or "").strip()
    if not raw_out:
        if proc.returncode not in (0, 1):
            return [
                {
                    "filename": str(workspace_dir),
                    "code": "RUFF_ERR",
                    "message": (
                        proc.stderr or f"ruff exited with {proc.returncode}"
                    ).strip(),
                    "location": {"row": 0, "column": 0},
                }
            ]
        return []
    try:
        parsed = json.loads(raw_out)
    except Exception as exc:
        return [
            {
                "filename": str(workspace_dir),
                "code": "RUFF_JSON",
                "message": f"Could not parse ruff JSON output: {exc}",
                "location": {"row": 0, "column": 0},
            }
        ]
    if not isinstance(parsed, list):
        return []
    ws_resolved = workspace_dir.resolve()
    cleaned: list[dict[str, Any]] = []
    for item in parsed:
        if not isinstance(item, dict):
            continue
        fname = str(item.get("filename") or "")
        try:
            rel = str(Path(fname).resolve().relative_to(ws_resolved)).replace("\\", "/")
        except Exception:
            rel = fname
        cleaned.append(
            {
                "filename": rel,
                "code": item.get("code"),
                "message": str(item.get("message") or ""),
                "location": item.get("location") or {},
                "end_location": item.get("end_location") or {},
            }
        )
    return cleaned


def validate_workspace(
    workspace_dir: Path | str,
    smoke_seed: int = 1,
    smoke_steps: int = 200,
    benchmark: str = "nethack",
    role: str = "val-hum-law-fem",
) -> ValidationResult:
    """
    Validates a policy workspace directory (`policy.py` + `skills/`):
    1. `ruff check --isolated --select E,F,B --ignore E501 --output-format json`
    2. Stripped AST sandbox import/builtin guard across `policy.py` and all `skills/**/*.py`
    3. Compiles package and runs a live `smoke_steps`-step smoke test on `smoke_seed`.
    """
    ws = Path(workspace_dir)
    policy_path = ws / "policy.py"
    if not policy_path.is_file():
        return ValidationResult(
            ok=False,
            sandbox_errors=[f"Missing required entrypoint: {policy_path}"],
        )

    # 1. Fast mechanical lint/syntax/undefined-name check via `ruff`
    ruff_errors = _run_ruff_check(ws)

    # 2. Stripped AST sandbox guard (restricted imports / banned builtins / dunder escapes)
    sandbox_errors: list[str] = []
    policy_code = policy_path.read_text(encoding="utf-8")
    skills_dir = ws / "skills"
    skills = load_skills_dir(skills_dir) if skills_dir.is_dir() else {}

    try:
        validate_python_code(policy_code, filename="policy.py")
    except (PolicyValidationError, SyntaxError) as exc:
        sandbox_errors.append(f"policy.py: {exc}")
    else:
        sandbox_errors.extend(_check_api_attributes(policy_code, "policy.py"))

    for sk_key, sk_src in sorted(skills.items()):
        rel_fn = f"skills/{sk_key}.py"
        try:
            validate_python_code(sk_src, filename=rel_fn)
        except (PolicyValidationError, SyntaxError) as exc:
            sandbox_errors.append(f"{rel_fn}: {exc}")
        else:
            sandbox_errors.extend(_check_api_attributes(sk_src, rel_fn))

    if ruff_errors or sandbox_errors:
        return ValidationResult(
            ok=False,
            ruff_errors=ruff_errors,
            sandbox_errors=sandbox_errors,
            smoke_error=None,
        )

    # 3. Compile & execute live `smoke_steps`-step smoke test
    try:
        compiled = compile_policy_package(policy_code, "", skills=skills)
        runner = compiled.create_runner()
    except Exception as exc:
        return ValidationResult(
            ok=False,
            smoke_error=f"CompileError ({type(exc).__name__}): {exc}",
        )

    adapter = get_adapter(benchmark)
    h_kwargs: dict[str, Any] = {"max_steps": int(smoke_steps)}
    if benchmark == "nethack":
        h_kwargs["role"] = role
        h_kwargs["allow_menu_linger"] = True
    harness = adapter.create_harness(**h_kwargs)
    try:
        state = harness.reset(seed=int(smoke_seed))
        for _ in range(int(smoke_steps)):
            act, _active_fn = runner.next_action(state)
            state, done, _info = harness.step(act)
            if done:
                break
        exc_cnt = int(getattr(runner, "policy_exceptions", 0) or 0)
        if exc_cnt > 0:
            last_msg = str(
                getattr(runner, "last_exception_msg", "") or "policy exception"
            )
            return ValidationResult(
                ok=False,
                smoke_error=f"Runtime policy exception(s) ({exc_cnt}) on seed {smoke_seed}: {last_msg}",
            )
    except Exception as exc:
        tb = traceback.format_exc(limit=-6)
        return ValidationResult(
            ok=False,
            smoke_error=f"Smoke runtime error ({type(exc).__name__}): {exc}\n{tb}",
        )
    finally:
        harness.close()

    return ValidationResult(ok=True)


__all__ = ["ValidationResult", "validate_workspace"]
