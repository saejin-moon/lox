"""
Mechanical Workspace & File Validator (`lox/lang/validate.py`).
Provides:
- Pure in-process `validate_file_fast` (zero subprocess calls).
- Per-file SLOC modularity enforcement (`check_workspace_modularity`).
- Full `validate_workspace`: persistent-cache `ruff`, AST sandbox + API/except
  checks, cross-module contract checks, and pooled reusable `NetHackHarness` smoke check.
"""

from __future__ import annotations

import ast
import json
import logging
import shutil
import subprocess
import sys
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from lox.engine.phase2_contracts import (
    DEFAULT_MAX_POLICY_SLOC,
    DEFAULT_MAX_SKILL_SLOC,
    DEFAULT_MODULARITY_THRESHOLD_SLOC,
)
from lox.env.actions import Action
from lox.env.harness import NetHackHarness
from lox.env.memory import WorldMemory
from lox.env.state import GameState
from lox.lang.bundle import load_skills_dir
from lox.lang.compiler import compile_policy_package
from lox.lang.contracts_check import validate_cross_module_contracts
from lox.lang.sandbox import (
    PolicyValidationError,
    normalize_skill_key,
    skill_key_to_relpath,
    validate_python_code,
)

_LOG = logging.getLogger(__name__)

_ACTION_ATTRS: frozenset[str] = frozenset(Action.__members__.keys()) | frozenset(
    {"name", "value"}
)
_GAMESTATE_ATTRS: frozenset[str] = frozenset(
    a for a in dir(GameState) if not a.startswith("_")
) | frozenset(getattr(GameState, "__slots__", ()))
_WORLDMEMORY_ATTRS: frozenset[str] = frozenset(
    a
    for a in (set(dir(WorldMemory)) | set(dir(WorldMemory())))
    if not a.startswith("_")
)

_SMOKE_CACHE_LOCK = threading.Lock()
_SMOKE_HARNESS_CACHE: dict[tuple[str, str, int], NetHackHarness] = {}


@dataclass
class ValidationResult:
    ok: bool
    ruff_errors: list[dict[str, Any]] = field(default_factory=list)
    sandbox_errors: list[str] = field(default_factory=list)
    smoke_error: str | None = None
    modularity_errors: list[str] = field(default_factory=list)

    def format_summary(self) -> str:
        if self.ok:
            return "Validation PASSED (ok=True)."
        parts: list[str] = ["Validation FAILED (ok=False):"]
        if self.modularity_errors:
            parts.append("Modularity errors:")
            for err in self.modularity_errors:
                parts.append(f"  - {err}")
        if self.sandbox_errors:
            parts.append("Sandbox/contract errors:")
            for err in self.sandbox_errors:
                parts.append(f"  - {err}")
        if self.ruff_errors:
            parts.append("Ruff lint errors:")
            for err in self.ruff_errors[:15]:
                fn = err.get("filename", "?")
                loc = err.get("location") or {}
                row = loc.get("row", "?")
                code = err.get("code", "")
                msg = err.get("message", "")
                parts.append(f"  - {fn}:{row} [{code}] {msg}")
        if self.smoke_error:
            parts.append(f"Smoke test error:\n  - {self.smoke_error}")
        return "\n".join(parts)


def _count_sloc(code: str) -> int:
    return sum(
        1
        for ln in (code or "").splitlines()
        if ln.strip() and not ln.strip().startswith("#")
    )


def check_workspace_modularity(
    policy_code: str,
    skills: dict[str, str] | None = None,
    *,
    max_policy_sloc: int = DEFAULT_MAX_POLICY_SLOC,
    max_skill_sloc: int = DEFAULT_MAX_SKILL_SLOC,
    activation_threshold_sloc: int = DEFAULT_MODULARITY_THRESHOLD_SLOC,
) -> list[str]:
    """Enforces per-file SLOC caps once total workspace SLOC exceeds `activation_threshold_sloc`."""
    norm_skills: dict[str, str] = {}
    for raw_k, raw_v in (skills or {}).items():
        if not str(raw_v or "").strip():
            continue
        try:
            nk = normalize_skill_key(str(raw_k))
        except PolicyValidationError:
            nk = str(raw_k).strip()
        if nk:
            norm_skills[nk] = str(raw_v)

    pol_sloc = _count_sloc(policy_code)
    skill_slocs: dict[str, int] = {}
    for sk_key, sk_src in sorted(norm_skills.items()):
        rel = (
            skill_key_to_relpath(sk_key)
            if "/" in sk_key or not sk_key.endswith(".py")
            else f"skills/{sk_key}"
        )
        skill_slocs[rel] = _count_sloc(sk_src)

    total_sloc = pol_sloc + sum(skill_slocs.values())
    if total_sloc <= int(activation_threshold_sloc):
        return []

    errors: list[str] = []
    if pol_sloc > int(max_policy_sloc):
        errors.append(
            f"policy.py has {pol_sloc} SLOC (cap {max_policy_sloc}; total workspace {total_sloc} SLOC > {activation_threshold_sloc}). "
            "Extract cohesive subsystems into `skills/<domain>.py`."
        )
    for rel, s_sloc in sorted(skill_slocs.items()):
        if s_sloc > int(max_skill_sloc):
            errors.append(
                f"{rel} has {s_sloc} SLOC (cap {max_skill_sloc}; total workspace {total_sloc} SLOC > {activation_threshold_sloc}). "
                "Split into smaller skill modules."
            )
    return errors


def _is_state_mem_expr(expr: ast.AST) -> bool:
    if isinstance(expr, ast.Name) and expr.id == "mem":
        return True
    if (
        isinstance(expr, ast.Attribute)
        and expr.attr == "mem"
        and isinstance(expr.value, ast.Name)
        and expr.value.id == "state"
    ):
        return True
    return False


def _check_api_attributes(tree: ast.AST, filename: str) -> list[str]:
    errors: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute):
            ln = getattr(node, "lineno", "?")
            if isinstance(node.value, ast.Name) and node.value.id == "Action":
                if node.attr not in _ACTION_ATTRS:
                    errors.append(
                        f"{filename}:{ln}: Invalid Action attribute `Action.{node.attr}` "
                        "(note: `key(ch)` is a top-level function from `lox.env.actions`)."
                    )
            elif _is_state_mem_expr(node.value):
                if node.attr not in _WORLDMEMORY_ATTRS:
                    errors.append(
                        f"{filename}:{ln}: Invalid WorldMemory attribute `state.mem.{node.attr}`."
                    )
            elif isinstance(node.value, ast.Name) and node.value.id == "state":
                if node.attr not in _GAMESTATE_ATTRS:
                    errors.append(
                        f"{filename}:{ln}: Invalid GameState attribute `state.{node.attr}`."
                    )
        elif (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "getattr"
            and len(node.args) >= 2
            and isinstance(node.args[1], ast.Constant)
            and isinstance(node.args[1].value, str)
        ):
            attr_name = node.args[1].value
            ln = getattr(node, "lineno", "?")
            target_obj = node.args[0]
            if _is_state_mem_expr(target_obj) and attr_name not in _WORLDMEMORY_ATTRS:
                errors.append(
                    f"{filename}:{ln}: Speculative `getattr(state.mem, {attr_name!r})` targets nonexistent WorldMemory attribute."
                )
            elif (
                isinstance(target_obj, ast.Name)
                and target_obj.id == "state"
                and attr_name not in _GAMESTATE_ATTRS
            ):
                errors.append(
                    f"{filename}:{ln}: Speculative `getattr(state, {attr_name!r})` targets nonexistent GameState attribute."
                )
    return errors


def _is_broad_exception_type(exc_type: ast.AST | None) -> bool:
    if exc_type is None:
        return True
    if isinstance(exc_type, ast.Name) and exc_type.id in ("Exception", "BaseException"):
        return True
    if isinstance(exc_type, ast.Tuple):
        return any(_is_broad_exception_type(elt) for elt in exc_type.elts)
    return False


def _handler_reraises(body: list[ast.stmt]) -> bool:
    for stmt in body:
        for node in ast.walk(stmt):
            if isinstance(node, ast.Raise):
                return True
    return False


def _check_unused_imports(tree: ast.AST, filename: str) -> list[str]:
    """Fast pure-AST F401 unused-import check (0 subprocesses) to catch stale imports immediately."""
    imported: list[tuple[int, str, str]] = []
    used: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "*":
                    continue
                bound = alias.asname or alias.name.split(".", 1)[0]
                if not bound.startswith("_"):
                    imported.append(
                        (int(getattr(node, "lineno", 0)), bound, alias.name)
                    )
        elif isinstance(node, ast.ImportFrom):
            for alias in node.names:
                if alias.name == "*":
                    continue
                bound = alias.asname or alias.name
                if not bound.startswith("_"):
                    imported.append(
                        (int(getattr(node, "lineno", 0)), bound, alias.name)
                    )
        elif isinstance(node, ast.Name):
            used.add(node.id)
        elif isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
            used.add(node.value.id)
    errors: list[str] = []
    for ln, bound, raw_name in imported:
        if bound not in used:
            errors.append(
                f"{filename}:{ln}: Unused import `{raw_name}` (`{bound}` is never referenced; remove it)."
            )
    return errors


def _check_broad_except_swallowing(tree: ast.AST, filename: str) -> list[str]:
    errors: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ExceptHandler):
            if _is_broad_exception_type(node.type) and not _handler_reraises(node.body):
                ln = getattr(node, "lineno", "?")
                errors.append(
                    f"{filename}:{ln}: Broad `except` swallowing is forbidden; catch specific exception types or let errors fail fast."
                )
    return errors


def _resolve_ruff_cmd() -> list[str]:
    exe = shutil.which("ruff")
    if exe:
        return [exe]
    sibling = Path(sys.executable).with_name("ruff")
    if sibling.is_file():
        return [str(sibling)]
    return [sys.executable, "-m", "ruff"]


def _run_ruff_check(
    target_path: Path,
    timeout_sec: float = 10.0,
    *,
    rel_root: Path | None = None,
    use_cache: bool = True,
) -> list[dict[str, Any]]:
    cmd = _resolve_ruff_cmd() + [
        "check",
        "--isolated",
        "--select",
        "E,F,B",
        "--ignore",
        "E501,B905,F401,F841,B007",
        "--output-format",
        "json",
    ]
    if not use_cache:
        cmd.append("--no-cache")
    cmd.append(str(target_path))

    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout_sec,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        _LOG.warning("ruff invocation failed on %s: %s", target_path, exc)
        return [
            {
                "code": "RUFF_ERR",
                "message": f"ruff failed: {exc}",
                "filename": str(target_path),
            }
        ]

    raw = (proc.stdout or "").strip()
    if not raw:
        return []
    try:
        parsed = json.loads(raw)
    except ValueError as exc:
        _LOG.warning("Failed parsing ruff JSON output: %s", exc)
        return []
    if not isinstance(parsed, list):
        return []

    out: list[dict[str, Any]] = []
    for item in parsed:
        if not isinstance(item, dict):
            continue
        entry = dict(item)
        if rel_root is not None and entry.get("filename"):
            try:
                entry["filename"] = str(
                    Path(str(entry["filename"]))
                    .resolve()
                    .relative_to(rel_root.resolve())
                ).replace("\\", "/")
            except ValueError:
                pass
        out.append(entry)
    return out


def validate_file_fast(workspace_dir: Path | str, rel_path: str) -> ValidationResult:
    """Pure in-process file validation (syntax, AST sandbox, API attrs, broad except). Zero subprocesses."""
    ws = Path(workspace_dir).resolve()
    target = (ws / rel_path).resolve()
    try:
        target.relative_to(ws)
    except ValueError:
        return ValidationResult(
            ok=False, sandbox_errors=[f"Path escapes workspace boundary: {rel_path}"]
        )
    if not target.is_file():
        return ValidationResult(
            ok=False, sandbox_errors=[f"File `{rel_path}` does not exist."]
        )

    src = target.read_text(encoding="utf-8")
    errors: list[str] = []
    try:
        tree = validate_python_code(src, filename=rel_path)
    except PolicyValidationError as exc:
        return ValidationResult(ok=False, sandbox_errors=[str(exc)])

    errors.extend(_check_api_attributes(tree, rel_path))
    errors.extend(_check_broad_except_swallowing(tree, rel_path))
    return ValidationResult(ok=len(errors) == 0, sandbox_errors=errors)


def _get_or_create_smoke_harness(
    benchmark: str, role: str, max_steps: int
) -> NetHackHarness:
    key_tuple = (str(benchmark), str(role), int(max_steps))
    with _SMOKE_CACHE_LOCK:
        cached = _SMOKE_HARNESS_CACHE.get(key_tuple)
        if cached is not None and cached.nh is not None:
            return cached
        harness = NetHackHarness(
            role=role,
            max_steps=max_steps,
            allow_menu_linger=True,
        )
        _SMOKE_HARNESS_CACHE[key_tuple] = harness
        return harness


def close_smoke_harness_cache() -> None:
    """Closes and clears all persistent reusable smoke harnesses."""
    with _SMOKE_CACHE_LOCK:
        items = list(_SMOKE_HARNESS_CACHE.items())
        _SMOKE_HARNESS_CACHE.clear()
    for key_tuple, harness in items:
        try:
            harness.close()
        except Exception as exc:
            _LOG.warning("Failed closing cached smoke harness %s: %s", key_tuple, exc)


def validate_workspace(
    workspace_dir: Path | str,
    smoke_seed: int = 1,
    smoke_steps: int = 200,
    benchmark: str = "nethack",
    role: str = "val-hum-law-fem",
    max_policy_sloc: int = DEFAULT_MAX_POLICY_SLOC,
    max_skill_sloc: int = DEFAULT_MAX_SKILL_SLOC,
    enforce_modularity: bool = True,
) -> ValidationResult:
    """Full mechanical workspace validation: cached ruff + AST sandbox + modularity + pooled smoke."""
    ws = Path(workspace_dir).resolve()
    pol_path = ws / "policy.py"
    if not pol_path.is_file():
        return ValidationResult(ok=False, sandbox_errors=["Missing `policy.py`."])

    pol_code = pol_path.read_text(encoding="utf-8")
    if not pol_code.strip():
        return ValidationResult(ok=False, sandbox_errors=["`policy.py` is empty."])

    skills_dir = ws / "skills"
    skills = load_skills_dir(skills_dir) if skills_dir.is_dir() else {}

    ruff_errors = _run_ruff_check(ws, rel_root=ws, use_cache=True)
    sandbox_errors: list[str] = []

    files_to_check: list[tuple[str, str]] = [("policy.py", pol_code)] + [
        (skill_key_to_relpath(k), v) for k, v in sorted(skills.items())
    ]
    for rel_fn, src in files_to_check:
        try:
            tree = validate_python_code(src, filename=rel_fn)
        except PolicyValidationError as exc:
            sandbox_errors.append(str(exc))
            continue
        sandbox_errors.extend(_check_api_attributes(tree, rel_fn))
        sandbox_errors.extend(_check_broad_except_swallowing(tree, rel_fn))

    if not sandbox_errors:
        try:
            validate_cross_module_contracts(pol_code, skills)
        except PolicyValidationError as exc:
            sandbox_errors.append(str(exc))

    modularity_errors: list[str] = []
    if enforce_modularity:
        modularity_errors = check_workspace_modularity(
            pol_code,
            skills,
            max_policy_sloc=max_policy_sloc,
            max_skill_sloc=max_skill_sloc,
        )

    smoke_error: str | None = None
    if (
        int(smoke_steps) > 0
        and not ruff_errors
        and not sandbox_errors
        and not modularity_errors
    ):
        try:
            compiled = compile_policy_package(pol_code, "", skills=skills)
            eff_steps = max(1, int(smoke_steps))
            harness = _get_or_create_smoke_harness(benchmark, role, max(eff_steps, 50))
            with _SMOKE_CACHE_LOCK:
                st = harness.reset(seed=int(smoke_seed))
                runner = compiled.create_runner()
                for _ in range(eff_steps):
                    act, _fn = runner.next_action(st)
                    st, done, _info = harness.step(act)
                    if runner.policy_exceptions > 0:
                        smoke_error = (
                            f"Runtime policy exception ({runner.policy_exceptions}): "
                            f"{runner.last_exception_msg}"
                        )
                        break
                    if done:
                        break
        except Exception as exc:
            smoke_error = f"Smoke check error: {type(exc).__name__}: {exc}"

    ok = (
        not ruff_errors
        and not sandbox_errors
        and not modularity_errors
        and smoke_error is None
    )
    return ValidationResult(
        ok=ok,
        ruff_errors=ruff_errors,
        sandbox_errors=sandbox_errors,
        smoke_error=smoke_error,
        modularity_errors=modularity_errors,
    )


__all__ = [
    "DEFAULT_MAX_POLICY_SLOC",
    "DEFAULT_MAX_SKILL_SLOC",
    "DEFAULT_MODULARITY_THRESHOLD_SLOC",
    "ValidationResult",
    "_run_ruff_check",
    "check_workspace_modularity",
    "close_smoke_harness_cache",
    "validate_file_fast",
    "validate_workspace",
]
