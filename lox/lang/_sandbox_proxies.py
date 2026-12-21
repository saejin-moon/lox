"""Sandboxed builtins, safe stdlib/NumPy module proxies, and loop-only AST transformer."""

from __future__ import annotations

import ast
import bisect
import builtins as _py_builtins
import collections
import collections.abc
import copy
import dataclasses
import enum
import functools
import heapq
import itertools
import logging
import math
import operator
import random
import re
import sys
import types
import typing
from typing import Any

import numpy as np

from lox.env.actions import DIR_DELTAS, Action, extcmd, key, repeat, seq
from lox.env.state import GameState
from lox.lang.instrument import PolicyInstrumentTransformer
from lox.lang.sandbox import (
    ALLOWED_DUNDERS,
    FORBIDDEN_DUNDERS,
    FORBIDDEN_IMPORT_NAMES,
    FORBIDDEN_MODULE_ATTRS,
    SAFE_BUILTINS_NAMES,
)

_LOG = logging.getLogger(__name__)

_STRICT_ATTR_BLOCK = frozenset(
    {
        "gi_frame",
        "gi_code",
        "gi_yieldfrom",
        "cr_frame",
        "cr_code",
        "cr_await",
        "ag_frame",
        "ag_code",
        "ag_await",
        "tb_frame",
        "tb_next",
        "f_back",
        "f_globals",
        "f_builtins",
        "f_locals",
        "f_code",
        "co_consts",
        "co_code",
        "co_names",
        "func_globals",
        "func_code",
        "func_closure",
        "tofile",
        "dump",
        "dumps",
    }
)


def _is_attr_blocked(name: str) -> bool:
    if name in FORBIDDEN_DUNDERS or name in _STRICT_ATTR_BLOCK or name in FORBIDDEN_IMPORT_NAMES:
        return True
    if name.startswith("__") and name not in ALLOWED_DUNDERS:
        return True
    return False


def safe_getattr(obj: Any, name: str, *default: Any) -> Any:
    """Sandbox-safe `getattr` blocking dunder and frame/module escape attributes."""
    attr = str(name)
    if _is_attr_blocked(attr):
        raise AttributeError(f"Access to attribute '{attr}' is forbidden in policy sandbox.")
    if default:
        return _py_builtins.getattr(obj, attr, default[0])
    return _py_builtins.getattr(obj, attr)


def safe_hasattr(obj: Any, name: str) -> bool:
    """Sandbox-safe `hasattr` blocking dunder and frame/module escape attributes."""
    attr = str(name)
    if _is_attr_blocked(attr):
        return False
    return _py_builtins.hasattr(obj, attr)


def safe_setattr(obj: Any, name: str, value: Any) -> None:
    """Sandbox-safe `setattr` blocking dunder and tracer tampering."""
    attr = str(name)
    if _is_attr_blocked(attr) or attr.startswith("_lox_"):
        raise AttributeError(f"Mutation of attribute '{attr}' is forbidden in policy sandbox.")
    _py_builtins.setattr(obj, attr, value)


def make_safe_module_proxy(
    mod: types.ModuleType,
    *,
    denied_attrs: frozenset[str] = frozenset(),
    extra_attrs: dict[str, Any] | None = None,
) -> types.ModuleType:
    """Creates a shallow read-only proxy `ModuleType` filtering denied/private attributes."""
    proxy = types.ModuleType(mod.__name__)
    for attr_name in dir(mod):
        if attr_name.startswith("_") or attr_name in denied_attrs or attr_name in FORBIDDEN_IMPORT_NAMES:
            continue
        try:
            val = getattr(mod, attr_name)
        except (AttributeError, ImportError, RuntimeError) as exc:
            _LOG.debug("Skipping unavailable attribute %s.%s: %s", mod.__name__, attr_name, exc)
            continue
        setattr(proxy, attr_name, val)
    if extra_attrs:
        for k, v in extra_attrs.items():
            setattr(proxy, k, v)
    return proxy


def safe_dataclass(_cls: Any = None, /, **kwargs: Any) -> Any:
    """Wrapper around `dataclasses.dataclass` ensuring `cls.__module__` resolves in `sys.modules`."""

    def _wrap(cls: Any) -> Any:
        mod_name = getattr(cls, "__module__", None)
        added = False
        if isinstance(mod_name, str) and mod_name and mod_name not in sys.modules:
            dummy = types.ModuleType(mod_name)
            sys.modules[mod_name] = dummy
            added = True
        try:
            return dataclasses.dataclass(**kwargs)(cls)
        finally:
            if added and isinstance(mod_name, str):
                sys.modules.pop(mod_name, None)

    if _cls is None:
        return _wrap
    return _wrap(_cls)


def _build_safe_stdlib_modules() -> dict[str, types.ModuleType]:
    np_denied = FORBIDDEN_MODULE_ATTRS.get("numpy", frozenset())
    np_submods = {
        "linalg": make_safe_module_proxy(np.linalg, denied_attrs=np_denied),
        "random": make_safe_module_proxy(np.random, denied_attrs=np_denied),
        "fft": make_safe_module_proxy(np.fft, denied_attrs=np_denied),
        "ma": make_safe_module_proxy(np.ma, denied_attrs=np_denied),
        "exceptions": make_safe_module_proxy(np.exceptions, denied_attrs=np_denied),
    }
    np_proxy = make_safe_module_proxy(np, denied_attrs=np_denied, extra_attrs=np_submods)

    coll_abc_proxy = make_safe_module_proxy(collections.abc)
    coll_proxy = make_safe_module_proxy(collections, extra_attrs={"abc": coll_abc_proxy})

    actions_proxy = types.ModuleType("lox.env.actions")
    actions_proxy.Action = Action  # type: ignore[attr-defined]
    actions_proxy.DIR_DELTAS = DIR_DELTAS  # type: ignore[attr-defined]
    actions_proxy.key = key  # type: ignore[attr-defined]
    actions_proxy.seq = seq  # type: ignore[attr-defined]
    actions_proxy.repeat = repeat  # type: ignore[attr-defined]
    actions_proxy.extcmd = extcmd  # type: ignore[attr-defined]

    state_proxy = types.ModuleType("lox.env.state")
    state_proxy.GameState = GameState  # type: ignore[attr-defined]

    env_proxy = types.ModuleType("lox.env")
    env_proxy.actions = actions_proxy  # type: ignore[attr-defined]
    env_proxy.state = state_proxy  # type: ignore[attr-defined]

    lox_proxy = types.ModuleType("lox")
    lox_proxy.env = env_proxy  # type: ignore[attr-defined]

    mods: dict[str, types.ModuleType] = {
        "math": make_safe_module_proxy(math),
        "collections": coll_proxy,
        "collections.abc": coll_abc_proxy,
        "heapq": make_safe_module_proxy(heapq),
        "itertools": make_safe_module_proxy(itertools),
        "functools": make_safe_module_proxy(functools),
        "re": make_safe_module_proxy(re),
        "enum": make_safe_module_proxy(enum),
        "dataclasses": make_safe_module_proxy(
            dataclasses, extra_attrs={"dataclass": safe_dataclass}
        ),
        "typing": make_safe_module_proxy(
            typing, denied_attrs=FORBIDDEN_MODULE_ATTRS.get("typing", frozenset())
        ),
        "numpy": np_proxy,
        "np": np_proxy,
        "numpy.linalg": np_submods["linalg"],
        "numpy.random": np_submods["random"],
        "numpy.fft": np_submods["fft"],
        "numpy.ma": np_submods["ma"],
        "numpy.exceptions": np_submods["exceptions"],
        "random": make_safe_module_proxy(random),
        "operator": make_safe_module_proxy(
            operator, denied_attrs=FORBIDDEN_MODULE_ATTRS.get("operator", frozenset())
        ),
        "bisect": make_safe_module_proxy(bisect),
        "copy": make_safe_module_proxy(copy),
        "lox": lox_proxy,
        "lox.env": env_proxy,
        "lox.env.actions": actions_proxy,
        "lox.env.state": state_proxy,
    }
    return mods


_SAFE_STDLIB_MODULES: dict[str, types.ModuleType] = _build_safe_stdlib_modules()


def make_safe_importer(
    extra_modules: dict[str, types.ModuleType] | None = None,
) -> Any:
    """Builds a sandboxed `__import__` resolving safe stdlib, `lox.env.*`, and per-runner `skills.*`."""
    extra = extra_modules or {}

    def _safe_import(
        name: str,
        globals: dict[str, Any] | None = None,  # noqa: A002
        locals: dict[str, Any] | None = None,  # noqa: A002
        fromlist: tuple[str, ...] | list[str] | None = (),
        level: int = 0,
    ) -> types.ModuleType:
        _ = (globals, locals)
        if level != 0:
            raise ImportError("Relative imports are forbidden in policy sandbox.")
        mod_name = str(name or "").strip()
        if not mod_name:
            raise ImportError("Empty module import is forbidden.")

        if mod_name == "__future__":
            fut = types.ModuleType("__future__")
            fut.annotations = None  # type: ignore[attr-defined]
            return fut

        flist = tuple(fromlist or ())
        if mod_name in extra or mod_name == "skills" or mod_name.startswith("skills."):
            if mod_name not in extra:
                raise ImportError(f"Unknown skill module '{mod_name}' in policy sandbox.")
            if flist:
                mod_obj = extra[mod_name]
                for sym in flist:
                    if sym == "*":
                        continue
                    if not hasattr(mod_obj, sym):
                        sub_key = f"{mod_name}.{sym}"
                        if sub_key in extra:
                            setattr(mod_obj, sym, extra[sub_key])
                return mod_obj
            root_key = mod_name.split(".", 1)[0]
            return extra[root_key]

        if mod_name in _SAFE_STDLIB_MODULES:
            if flist:
                mod_obj = _SAFE_STDLIB_MODULES[mod_name]
                for sym in flist:
                    if sym == "*":
                        continue
                    sub_key = f"{mod_name}.{sym}"
                    if not hasattr(mod_obj, sym) and sub_key in _SAFE_STDLIB_MODULES:
                        setattr(mod_obj, sym, _SAFE_STDLIB_MODULES[sub_key])
                return mod_obj
            root_key = mod_name.split(".", 1)[0]
            return _SAFE_STDLIB_MODULES.get(root_key, _SAFE_STDLIB_MODULES[mod_name])

        raise ImportError(f"Import of '{mod_name}' is forbidden in policy sandbox.")

    return _safe_import


def _build_safe_builtins() -> dict[str, Any]:
    out: dict[str, Any] = {}
    for name in SAFE_BUILTINS_NAMES:
        if name == "getattr":
            out[name] = safe_getattr
        elif name == "hasattr":
            out[name] = safe_hasattr
        elif name == "setattr":
            out[name] = safe_setattr
        elif name == "__import__":
            out[name] = make_safe_importer()
        elif _py_builtins.hasattr(_py_builtins, name):
            out[name] = _py_builtins.getattr(_py_builtins, name)
    return out


SAFE_BUILTINS: dict[str, Any] = _build_safe_builtins()


class LoopGuardOnlyTransformer(PolicyInstrumentTransformer):
    """
    AST transformer used when `trace_calls=False`: omits `enter_fn`/`exit_fn`/
    `on_return`/`on_yield` call-stack wrappers while keeping loop-watchdog guards
    (`tick_loop`, `guarded_range`, `guarded_iter`) intact.
    """

    def visit_Return(self, node: ast.Return) -> ast.Return:
        self.generic_visit(node)
        return node

    def visit_Yield(self, node: ast.Yield) -> ast.AST:
        self.generic_visit(node)
        return node

    def visit_YieldFrom(self, node: ast.YieldFrom) -> ast.AST:
        self.generic_visit(node)
        return node

    def _visit_fn_like(self, node: Any) -> Any:
        _, _, shadows_range = self._scan_fn_flags(node)
        prev_shadow = self._range_shadowed
        self._range_shadowed = prev_shadow or shadows_range
        self.generic_visit(node)
        self._range_shadowed = prev_shadow
        return node
