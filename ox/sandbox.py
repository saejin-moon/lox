"""AST sandbox, isolated Ruff lint, Option/PARAMS compiler, and 200-step NLE smoke check."""

from __future__ import annotations

import ast
import bisect
import collections
import copy
import dataclasses
import enum
import functools
import heapq
import itertools
import json
import math
import operator
import random
import re
import subprocess
import sys
import traceback
import types
import typing
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from ox.actions import DIR_DELTAS, Action, extcmd, key, seq
from ox.env import NetHackEnv, bfs_distances, path_step
from ox.options import (
    LegacyPolicyAdapter,
    OptionScheduler,
    ParamSpec,
    parse_param_specs,
    resolve_params,
)
from ox.types import PolicyBundle, count_sloc

_NUMPY_DENIED_ATTRS: frozenset[str] = frozenset(
    {
        "loadtxt",
        "savetxt",
        "load",
        "save",
        "savez",
        "savez_compressed",
        "fromfile",
        "tofile",
        "genfromtxt",
        "memmap",
        "DataSource",
        "recfromtxt",
        "recfromcsv",
    }
)


def make_safe_numpy() -> Any:
    """Compute-only proxy over numpy with all filesystem I/O removed."""
    attrs = {
        k: getattr(np, k)
        for k in dir(np)
        if not k.startswith("_") and k not in _NUMPY_DENIED_ATTRS
    }
    return types.SimpleNamespace(**attrs)


_SAFE_NP = make_safe_numpy()

# Pre-warm NumPy's lazy internal imports (arrayprint, etc.) outside the sandbox
# so policy code calling str(arr), repr(arr), or ndarray ops never hits _safe_import.
_ = str(np.zeros((1, 1), dtype=np.int32))
_ = repr(np.zeros((1, 1), dtype=bool))
_ = np.argwhere(np.ones((1, 1), dtype=bool))


def _safe_getattr(obj: Any, name: str, *default: Any) -> Any:
    if isinstance(name, str) and name.startswith("__") and name.endswith("__"):
        raise AttributeError(f"Access to dunder attribute `{name}` is forbidden in OX sandbox")
    return getattr(obj, name, *default)


def _safe_hasattr(obj: Any, name: str) -> bool:
    if isinstance(name, str) and name.startswith("__") and name.endswith("__"):
        return False
    return hasattr(obj, name)


ALLOWED_STDLIB: dict[str, Any] = {
    "math": math,
    "collections": collections,
    "heapq": heapq,
    "itertools": itertools,
    "functools": functools,
    "re": re,
    "enum": enum,
    "dataclasses": dataclasses,
    "typing": typing,
    "random": random,
    "operator": operator,
    "bisect": bisect,
    "copy": copy,
    "numpy": _SAFE_NP,
    "np": _SAFE_NP,
}

SAFE_BUILTIN_NAMES: frozenset[str] = frozenset(
    {
        "__build_class__",
        "object",
        "super",
        "staticmethod",
        "classmethod",
        "property",
        "abs",
        "all",
        "any",
        "bool",
        "dict",
        "enumerate",
        "filter",
        "float",
        "frozenset",
        "getattr",
        "hasattr",
        "int",
        "isinstance",
        "issubclass",
        "iter",
        "len",
        "list",
        "map",
        "max",
        "min",
        "next",
        "ord",
        "chr",
        "pow",
        "range",
        "repr",
        "reversed",
        "round",
        "set",
        "setattr",
        "slice",
        "sorted",
        "str",
        "sum",
        "tuple",
        "zip",
        "ValueError",
        "TypeError",
        "KeyError",
        "IndexError",
        "AttributeError",
        "StopIteration",
        "RuntimeError",
        "ZeroDivisionError",
        "Exception",
    }
)

FORBIDDEN_ATTRS: frozenset[str] = frozenset(
    {
        "__subclasses__",
        "__bases__",
        "__mro__",
        "__globals__",
        "__builtins__",
        "__code__",
        "__closure__",
        "__dict__",
        "__import__",
    }
)

STARTER_POLICY = """\
\"\"\"Clean zero-heuristic Option/PARAMS starter policy for OX v2.\"\"\"

from ox.actions import Action

# Declarative numeric parameters tuned automatically by the 0-token Tuner.
PARAMS = {}


class PromptOption:
    name = "prompt"

    def can_run(self, obs, mem):
        return bool(
            obs.waiting_for_space
            or obs.in_menu
            or obs.in_text_prompt
            or obs.in_getobj_prompt
            or obs.in_getdir_prompt
            or obs.in_yn_prompt
        )

    def score(self, obs, mem):
        return 100.0

    def step(self, obs, mem):
        if obs.waiting_for_space:
            return Action.MORE
        return Action.ESC


class WaitOption:
    name = "wait"

    def can_run(self, obs, mem):
        return True

    def score(self, obs, mem):
        return 0.0

    def step(self, obs, mem):
        return Action.WAIT


OPTIONS = [PromptOption(), WaitOption()]
"""


@dataclass(frozen=True)
class ValidationResult:
    ok: bool
    errors: list[str] = field(default_factory=list)

    def format(self) -> str:
        if self.ok:
            return "Validation PASSED (ok=True)."
        return "Validation FAILED (ok=False):\n" + "\n".join(f"- {e}" for e in self.errors)


def _check_ast(src: str, filename: str, skill_names: set[str]) -> list[str]:
    errs: list[str] = []
    try:
        tree = ast.parse(src, filename=filename)
    except SyntaxError as exc:
        return [f"SyntaxError in {filename}:{exc.lineno}: {exc.msg}"]

    prefixes = {
        ".".join(s.split(".")[:i])
        for s in skill_names
        for i in range(1, len(s.split(".")))
    }
    top_names = {s.split(".", 1)[0] for s in skill_names}

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for al in node.names:
                root = al.name.split(".", 1)[0]
                if root not in ALLOWED_STDLIB and root not in ("ox", "skills"):
                    errs.append(f"{filename}:{node.lineno}: disallowed import `{al.name}`")
                elif root == "numpy" and "." in al.name:
                    errs.append(
                        f"{filename}:{node.lineno}: import `numpy` (not `{al.name}`); access submodules via `np.<attr>`"
                    )
        elif isinstance(node, ast.ImportFrom):
            mod = str(node.module or "")
            root = mod.split(".", 1)[0]
            if node.level > 0:
                errs.append(f"{filename}:{node.lineno}: relative imports are forbidden")
                continue
            if root in ("ox", "skills"):
                if root == "skills" and mod.startswith("skills."):
                    sub = mod[len("skills.") :]
                    if sub not in skill_names and sub not in prefixes:
                        errs.append(f"{filename}:{node.lineno}: missing skill module `{mod}`")
                elif root == "skills" and mod == "skills":
                    for al in node.names:
                        if al.name != "*" and al.name not in top_names:
                            errs.append(f"{filename}:{node.lineno}: missing skill module `skills.{al.name}`")
            elif root not in ALLOWED_STDLIB:
                errs.append(f"{filename}:{node.lineno}: disallowed import from `{mod}`")
            elif root == "numpy" and "." in mod:
                errs.append(
                    f"{filename}:{node.lineno}: import from `numpy` (not `{mod}`); access submodules via `np.<attr>`"
                )
        elif isinstance(node, ast.Attribute) and node.attr in FORBIDDEN_ATTRS:
            errs.append(f"{filename}:{node.lineno}: forbidden attribute `{node.attr}`")
        elif isinstance(node, ast.ExceptHandler):
            if node.type is None:
                errs.append(f"{filename}:{node.lineno}: bare `except:` is forbidden")
            elif (
                len(node.body) == 1
                and isinstance(node.body[0], ast.Pass)
                and (
                    (isinstance(node.type, ast.Name) and node.type.id in ("Exception", "BaseException"))
                    or (
                        isinstance(node.type, ast.Tuple)
                        and any(
                            isinstance(el, ast.Name) and el.id in ("Exception", "BaseException")
                            for el in node.type.elts
                        )
                    )
                )
            ):
                errs.append(f"{filename}:{node.lineno}: silent `except Exception: pass` is forbidden")
    return errs


def _run_ruff(ws_dir: Path) -> list[str]:
    try:
        proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "ruff",
                "check",
                "--select",
                "E,F,B",
                "--ignore",
                "E501",
                "--output-format",
                "concise",
                str(ws_dir),
            ],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return [f"ruff invocation error: {exc}"]
    if proc.returncode == 0:
        return []
    out = (proc.stdout or proc.stderr or "").strip()
    return [ln.strip() for ln in out.splitlines()[:15] if ln.strip()]


def load_bundle_from_dir(ws_dir: Path) -> PolicyBundle:
    pol_path = ws_dir / "policy.py"
    pol_code = pol_path.read_text(encoding="utf-8") if pol_path.is_file() else ""
    skills: dict[str, str] = {}
    sk_dir = ws_dir / "skills"
    if sk_dir.is_dir():
        for p in sorted(sk_dir.rglob("*.py")):
            if "__pycache__" in p.parts or p.name == "__init__.py":
                continue
            rel = p.relative_to(sk_dir).as_posix()[:-3].replace("/", ".")
            skills[rel] = p.read_text(encoding="utf-8")
    params: dict[str, float | int] = {}
    p_path = ws_dir / "params.json"
    if p_path.is_file():
        try:
            raw = json.loads(p_path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                for k, v in raw.items():
                    if isinstance(v, (int, float)) and not isinstance(v, bool):
                        params[str(k)] = v
        except json.JSONDecodeError:
            pass
    return PolicyBundle(policy_code=pol_code, skills=skills, params=params)


def materialize_bundle(bundle: PolicyBundle, ws_dir: Path) -> None:
    ws_dir.mkdir(parents=True, exist_ok=True)
    (ws_dir / "policy.py").write_text(bundle.policy_code, encoding="utf-8")
    sk_dir = ws_dir / "skills"
    desired: dict[str, str] = {}
    for k, src in (bundle.skills or {}).items():
        clean = k.strip().removeprefix("skills/").removesuffix(".py").replace(".", "/")
        desired[f"{clean}.py"] = src
    if sk_dir.is_dir():
        for existing in list(sk_dir.rglob("*.py")):
            if existing.relative_to(sk_dir).as_posix() not in desired:
                existing.unlink()
    if desired:
        sk_dir.mkdir(parents=True, exist_ok=True)
        for rel, src in desired.items():
            dst = sk_dir / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_text(src, encoding="utf-8")
    p_path = ws_dir / "params.json"
    if bundle.params:
        p_path.write_text(json.dumps(bundle.params, sort_keys=True, indent=2), encoding="utf-8")
    elif p_path.is_file():
        p_path.unlink()


_SAFE_NUMPY_INTERNALS: frozenset[str] = frozenset(
    {
        "numpy._core._methods",
        "numpy._core.fromnumeric",
        "numpy._core.arrayprint",
        "numpy._core.numeric",
        "numpy._core.umath",
        "numpy._core.multiarray",
        "numpy._core.overrides",
        "numpy._core._multiarray_umath",
        "numpy.core._methods",
        "numpy.core.fromnumeric",
        "numpy.core.arrayprint",
        "numpy.core.numeric",
        "numpy.core.umath",
        "numpy.core.multiarray",
        "numpy.core.overrides",
        "numpy.core._multiarray_umath",
    }
)


def _make_builtins(
    skill_modules: dict[str, Any],
    skill_packages: dict[str, Any],
    skills_pkg: Any,
) -> dict[str, Any]:
    import builtins as _builtins

    ox_actions = types.SimpleNamespace(
        Action=Action,
        DIR_DELTAS=DIR_DELTAS,
        key=key,
        seq=seq,
        extcmd=extcmd,
    )
    ox_env = types.SimpleNamespace(bfs_distances=bfs_distances, path_step=path_step)
    ox_pkg = types.SimpleNamespace(actions=ox_actions, env=ox_env)

    def _safe_import(
        name: str,
        globals_: Any = None,
        locals_: Any = None,
        fromlist: tuple[str, ...] = (),
        level: int = 0,
    ) -> Any:
        _ = (globals_, locals_)
        if level > 0:
            raise ImportError("Relative imports are not allowed in OX policy sandbox")
        if name == "ox":
            return ox_pkg
        if name == "ox.actions":
            return ox_actions if fromlist else ox_pkg
        if name == "ox.env":
            return ox_env if fromlist else ox_pkg
        if name == "skills":
            return skills_pkg
        if name.startswith("skills."):
            sub = name[len("skills.") :]
            target = skill_modules.get(sub)
            if target is None:
                target = skill_packages.get(sub)
            if target is not None:
                return target if fromlist else skills_pkg
            raise ImportError(f"Unknown skill module `{name}`")
        if name in ALLOWED_STDLIB:
            return ALLOWED_STDLIB[name]
        # Allow CPython's internal C-extension hooks triggered by ndarray methods
        # (e.g., arr.any(), arr.sum(), arr.mean(), str(arr)) ONLY for pre-loaded
        # compute-only submodules — AST check still blocks user code from importing them.
        if name in _SAFE_NUMPY_INTERNALS and name in sys.modules:
            return sys.modules[name]
        raise ImportError(f"Import `{name}` is not allowed in OX policy sandbox")

    ns: dict[str, Any] = {
        nm: getattr(_builtins, nm)
        for nm in SAFE_BUILTIN_NAMES
        if hasattr(_builtins, nm)
    }
    ns["getattr"] = _safe_getattr
    ns["hasattr"] = _safe_hasattr
    ns["__import__"] = _safe_import
    return ns


def compile_bundle(bundle: PolicyBundle) -> tuple[OptionScheduler | LegacyPolicyAdapter, dict[str, ParamSpec], dict[str, float | int]]:
    """Compiles `bundle` inside the OX sandbox and returns `(runner, param_specs, resolved_params)`."""
    skill_modules: dict[str, Any] = {}
    skill_packages: dict[str, Any] = {}
    skills_pkg = types.ModuleType("skills")
    skills_pkg.__path__ = []  # type: ignore[attr-defined]
    safe_builtins = _make_builtins(skill_modules, skill_packages, skills_pkg)

    def _ensure_parents(clean: str) -> Any:
        parts = clean.split(".")
        parent: Any = skills_pkg
        for i in range(len(parts) - 1):
            pkg_key = ".".join(parts[: i + 1])
            pkg = skill_packages.get(pkg_key)
            if pkg is None:
                pkg = types.ModuleType(f"skills.{pkg_key}")
                pkg.__path__ = []  # type: ignore[attr-defined]
                skill_packages[pkg_key] = pkg
                setattr(parent, parts[i], pkg)
            parent = pkg
        return parent

    for mod_key in (bundle.skills or {}):
        clean = mod_key.removeprefix("skills/").removesuffix(".py").replace("/", ".")
        _ensure_parents(clean)

    pending = dict(bundle.skills or {})
    last_err: Exception | None = None
    for _ in range(max(1, len(pending) + 1)):
        if not pending:
            break
        progressed = False
        for mod_key in list(pending.keys()):
            clean = mod_key.removeprefix("skills/").removesuffix(".py").replace("/", ".")
            mod = types.ModuleType(f"skills.{clean}")
            mod.__dict__["__builtins__"] = safe_builtins
            try:
                exec(compile(pending[mod_key], f"skills/{clean}.py", "exec"), mod.__dict__)
                skill_modules[clean] = mod
                parent = _ensure_parents(clean)
                setattr(parent, clean.split(".")[-1], mod)
                del pending[mod_key]
                progressed = True
            except ImportError as exc:
                last_err = exc
        if not progressed:
            break
    if pending:
        raise ImportError(f"Could not resolve skill modules {sorted(pending)}: {last_err}")

    pol_ns: dict[str, Any] = {"__builtins__": safe_builtins, "__name__": "policy"}
    exec(compile(bundle.policy_code, "policy.py", "exec"), pol_ns)

    param_specs = parse_param_specs(pol_ns.get("PARAMS"))
    # Merge module-level PARAMS declared inside skills/*.py too (policy.py wins on collisions).
    for mod in skill_modules.values():
        sk_specs = parse_param_specs(getattr(mod, "PARAMS", None))
        for k, sp in sk_specs.items():
            param_specs.setdefault(k, sp)
    resolved = resolve_params(param_specs, bundle.params)

    raw_opts = pol_ns.get("OPTIONS")
    if isinstance(raw_opts, (list, tuple)) and raw_opts:
        return OptionScheduler(list(raw_opts), params=resolved), param_specs, resolved

    cls = pol_ns.get("Policy")
    if cls is not None:
        return LegacyPolicyAdapter(cls(), params=resolved), param_specs, resolved

    raise ValueError("policy.py must define `OPTIONS = [...]` (preferred) or `class Policy` with `step(self, obs)`.")


def extract_param_specs(bundle: PolicyBundle) -> dict[str, ParamSpec]:
    """Extracts declared `PARAMS` schema safely without failing if runtime state is missing."""
    _runner, specs, _resolved = compile_bundle(bundle)
    return specs


def compile_policy(bundle: PolicyBundle) -> OptionScheduler | LegacyPolicyAdapter:
    """Convenience wrapper returning the executable scheduler/adapter."""
    runner, _specs, _resolved = compile_bundle(bundle)
    return runner


def validate_workspace(
    ws_dir: Path,
    *,
    smoke_seed: int = 1,
    smoke_steps: int = 200,
    max_file_sloc: int = 350,
    role: str = "val-hum-law-fem",
    run_smoke: bool = True,
) -> ValidationResult:
    """Mechanical validation: AST sandbox + isolated ruff + per-Option SLOC cap + live NLE smoke check."""
    bundle = load_bundle_from_dir(ws_dir)
    if not bundle.policy_code.strip():
        return ValidationResult(ok=False, errors=["policy.py is missing or empty."])

    skill_names = {
        k.removeprefix("skills/").removesuffix(".py").replace("/", ".")
        for k in bundle.skills
    }
    errors: list[str] = []
    errors.extend(_check_ast(bundle.policy_code, "policy.py", skill_names))
    for k, src in sorted(bundle.skills.items()):
        errors.extend(_check_ast(src, f"skills/{k}.py", skill_names))

    if bundle.total_sloc > 400:
        pol_s = count_sloc(bundle.policy_code)
        if pol_s > max_file_sloc:
            errors.append(f"policy.py has {pol_s} SLOC (cap {max_file_sloc}). Split into skills/*.py Options.")
        for k, src in sorted(bundle.skills.items()):
            ks = count_sloc(src)
            if ks > max_file_sloc:
                errors.append(f"skills/{k}.py has {ks} SLOC (cap {max_file_sloc}). Split into smaller Options.")

    if errors:
        return ValidationResult(ok=False, errors=errors)

    ruff_errs = _run_ruff(ws_dir)
    if ruff_errs:
        return ValidationResult(ok=False, errors=["Ruff errors:"] + ruff_errs)

    if not run_smoke:
        return ValidationResult(ok=True)

    try:
        runner = compile_policy(bundle)
    except Exception as exc:
        tb = traceback.format_exc(limit=3).strip().splitlines()[-1]
        return ValidationResult(ok=False, errors=[f"Compile error: {type(exc).__name__}: {exc} ({tb})"])

    env = NetHackEnv(role=role, max_steps=max(10, int(smoke_steps)))
    try:
        obs = env.reset(seed=int(smoke_seed))
        for _ in range(int(smoke_steps)):
            act = runner.step(obs)
            obs, done, _info = env.step(act)
            if done:
                break
    except Exception as exc:
        tb_lines = [ln.strip() for ln in traceback.format_exc().splitlines() if ln.strip()]
        loc = tb_lines[-2] if len(tb_lines) >= 2 else ""
        return ValidationResult(
            ok=False,
            errors=[f"Smoke error at step {env.step_count}: {type(exc).__name__}: {exc} | {loc}"],
        )
    finally:
        env.close()

    return ValidationResult(ok=True)
