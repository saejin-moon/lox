"""Strict AST sandbox & compiler for synthesized MOX experts, macros, and value functions."""

from __future__ import annotations

import ast
import builtins
import math
from dataclasses import dataclass
from typing import Any

import numpy as np

_ALLOWED_IMPORTS = frozenset(
    {
        "math",
        "collections",
        "heapq",
        "itertools",
        "functools",
        "re",
        "dataclasses",
        "typing",
        "operator",
        "bisect",
        "copy",
        "random",
        "numpy",
    }
)
_BANNED_CALLS = frozenset(
    {"eval", "exec", "compile", "open", "input", "__import__", "breakpoint", "globals", "locals", "vars"}
)
_BANNED_DUNDERS = frozenset(
    {"__subclasses__", "__bases__", "__mro__", "__globals__", "__builtins__", "__code__", "__class__"}
)


def _make_safe_numpy() -> Any:
    import types

    mod = types.ModuleType("numpy")
    for k in (
        "array", "asarray", "zeros", "ones", "full", "empty", "arange", "linspace",
        "where", "nonzero", "argwhere", "argmax", "argmin", "argsort", "clip",
        "abs", "sqrt", "exp", "log", "minimum", "maximum", "sum", "mean", "std",
        "min", "max", "any", "all", "stack", "concatenate", "reshape", "rint",
        "bool_", "int8", "int16", "int32", "int64", "uint8", "float16", "float32", "float64",
        "ndarray", "inf", "nan", "pi",
    ):
        if hasattr(np, k):
            setattr(mod, k, getattr(np, k))
    return mod


_SAFE_NUMPY = _make_safe_numpy()
_SAFE_NUMPY_INTERNALS = frozenset(
    {
        "numpy._core._methods",
        "numpy._core.arrayprint",
        "numpy._core.fromnumeric",
        "numpy._core.multiarray",
        "numpy._core.numeric",
        "numpy._core.umath",
        "numpy.core._methods",
        "numpy.core.arrayprint",
        "numpy.core.fromnumeric",
        "numpy.core.multiarray",
        "numpy.core.numeric",
        "numpy.core.umath",
    }
)
_SAFE_BUILTINS: dict[str, Any] = {
    k: getattr(builtins, k)
    for k in (
        "abs", "all", "any", "bool", "dict", "enumerate", "float", "frozenset",
        "getattr", "hasattr", "int", "isinstance", "len", "list", "max", "min",
        "range", "reversed", "round", "set", "sorted", "str", "sum", "tuple", "zip",
        "True", "False", "None", "ValueError", "TypeError", "KeyError", "IndexError",
    )
}


def check_ast(code: str, *, filename: str = "<mox>") -> list[str]:
    """Validates synthesized Python code against MOX's minimal AST sandbox."""
    errs: list[str] = []
    if not str(code or "").strip():
        return [f"{filename}: code is empty."]
    try:
        tree = ast.parse(code, filename=filename)
    except SyntaxError as exc:
        return [f"{filename}:{exc.lineno}: SyntaxError: {exc.msg}"]

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".", 1)[0]
                if root not in _ALLOWED_IMPORTS or ("." in alias.name):
                    errs.append(f"{filename}:{node.lineno}: disallowed import '{alias.name}'.")
        elif isinstance(node, ast.ImportFrom):
            if node.level > 0:
                errs.append(f"{filename}:{node.lineno}: relative imports are disallowed.")
            mod = (node.module or "").split(".", 1)[0]
            if mod not in _ALLOWED_IMPORTS:
                errs.append(f"{filename}:{node.lineno}: disallowed import from '{node.module}'.")
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in _BANNED_CALLS:
                errs.append(f"{filename}:{node.lineno}: banned call '{node.func.id}()'.")
        elif isinstance(node, ast.Attribute):
            if node.attr in _BANNED_DUNDERS or (node.attr.startswith("__") and node.attr.endswith("__")):
                errs.append(f"{filename}:{node.lineno}: disallowed dunder attribute '{node.attr}'.")
        elif isinstance(node, ast.ExceptHandler):
            if node.type is None:
                errs.append(f"{filename}:{node.lineno}: bare 'except:' is forbidden.")
            if len(node.body) == 1 and isinstance(node.body[0], ast.Pass):
                errs.append(f"{filename}:{node.lineno}: silent 'except: pass' is forbidden.")
    return errs


def _restricted_import(name: str, globals_: Any = None, locals_: Any = None, fromlist: Any = (), level: int = 0) -> Any:
    _ = (globals_, locals_, fromlist)
    if level > 0:
        raise ImportError("Relative imports are forbidden.")
    if name in _SAFE_NUMPY_INTERNALS:
        return __import__(name)
    if name == "numpy":
        return _SAFE_NUMPY
    if name in _ALLOWED_IMPORTS:
        return __import__(name)
    raise ImportError(f"Import '{name}' is not allowed in MOX sandbox.")


@dataclass(frozen=True)
class CompiledModule:
    name: str
    code: str
    namespace: dict[str, Any]


def compile_sandboxed(code: str, *, name: str = "module") -> tuple[CompiledModule | None, list[str]]:
    """Checks AST and executes synthesized code in a tight sandboxed namespace."""
    errs = check_ast(code, filename=f"{name}.py")
    if errs:
        return None, errs
    safe_b = dict(_SAFE_BUILTINS)
    safe_b["__import__"] = _restricted_import
    ns: dict[str, Any] = {"__builtins__": safe_b, "__name__": name, "math": math, "np": _SAFE_NUMPY}
    try:
        exec(compile(code, f"{name}.py", "exec"), ns)
    except Exception as exc:
        return None, [f"{name}.py: runtime load error: {type(exc).__name__}: {exc}"]
    return CompiledModule(name=name, code=code, namespace=ns), []
