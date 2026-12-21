"""
Policy Sandbox Compiler & Instrumented Runtime Runner (`lox/lang/compiler.py`).
Compiles single-file and modular `skills/` packages into isolated `CompiledPolicy`
objects supporting `trace_calls=True` (full call-stack attribution) and
`trace_calls=False` (loop-watchdog + exception-capture only).
"""

from __future__ import annotations

import ast
import collections
import dataclasses
import enum
import functools
import inspect
import json
import logging
import statistics
import textwrap
import types
from collections import deque
from typing import Any, Optional

import numpy as np

from lox.env.actions import DIR_DELTAS, Action, extcmd, key, repeat, seq
from lox.env.state import GameState
from lox.lang._sandbox_proxies import (
    _SAFE_STDLIB_MODULES,
    SAFE_BUILTINS,
    LoopGuardOnlyTransformer,
    make_safe_importer,
    make_safe_module_proxy,
    safe_dataclass,
)
from lox.lang.bundle import extract_skill_imports
from lox.lang.contracts_check import validate_cross_module_contracts
from lox.lang.instrument import (
    ExecutionTracer,
    PolicyInstrumentTransformer,
    PolicyLoopError,
)
from lox.lang.sandbox import (
    FORBIDDEN_MODULE_ATTRS,
    PolicyValidationError,
    expand_leading_tabs,
    normalize_skill_key,
    skill_key_to_module,
    skill_key_to_relpath,
    smart_dedent,
    validate_python_code,
)

_LOG = logging.getLogger(__name__)
_NUMPY_PREWARMED = False


def prewarm_numpy_internals() -> None:
    """Eagerly initializes NumPy C-ufuncs and formatters before sandboxed code executes."""
    global _NUMPY_PREWARMED
    if _NUMPY_PREWARMED:
        return
    arr = np.array([1, 2, 3], dtype=np.int32)
    _ = (
        arr.sum(),
        arr.mean(),
        arr.min(),
        arr.max(),
        arr.std(),
        arr.var(),
        arr.prod(),
        arr.any(),
        arr.all(),
        arr.clip(0, 2),
        str(arr),
        repr(arr),
    )
    _NUMPY_PREWARMED = True


def reseed_episode_rng(seed: int) -> None:
    """Deterministically reseeds Python `random` and legacy `numpy.random` for episode parity."""
    import random

    s = int(seed)
    random.seed(s)
    np.random.seed(s & 0xFFFFFFFF)


def make_analysis_builtins() -> dict[str, Any]:
    """Builds sandboxed builtins for read-only log slicing and acceptance contracts."""
    b = dict(SAFE_BUILTINS)
    extra_mods = {
        "json": make_safe_module_proxy(
            json, denied_attrs=FORBIDDEN_MODULE_ATTRS.get("json", frozenset())
        ),
        "statistics": make_safe_module_proxy(statistics),
    }
    b["__import__"] = make_safe_importer(extra_modules=extra_mods)
    return b


def _extract_fn_names(tree: ast.Module) -> list[str]:
    names: list[str] = []
    seen: set[str] = set()
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if node.name != "__init__" and node.name not in seen:
                names.append(node.name)
                seen.add(node.name)
        elif isinstance(node, ast.ClassDef) and node.name in ("Policy", "Agent"):
            for item in node.body:
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    if item.name != "__init__" and item.name not in seen:
                        names.append(item.name)
                        seen.add(item.name)
    return names


def _topo_sort_skills(
    skills_trees: dict[str, ast.Module],
) -> list[str]:
    """Topologically sorts normalized skill keys in deterministic dependency order."""
    known = set(skills_trees.keys())
    if not known:
        return []
    pkgs = {k.split("/", 1)[0] for k in known if "/" in k}
    deps: dict[str, set[str]] = {k: set() for k in known}
    for k, tree in skills_trees.items():
        info = extract_skill_imports(tree, known, pkg_names=pkgs)
        for rk in info.referenced_keys:
            if rk in known and rk != k:
                deps[k].add(rk)

    ordered: list[str] = []
    remaining = {k: set(v) for k, v in deps.items()}
    while remaining:
        ready = sorted(k for k, d in remaining.items() if not d)
        if not ready:
            # Break cycle deterministically
            ready = [sorted(remaining.keys())[0]]
        for k in ready:
            ordered.append(k)
            del remaining[k]
            for d in remaining.values():
                d.discard(k)
    return ordered


class PolicyRunner:
    """Stateful per-episode policy runner wrapping `Policy` instance + `ExecutionTracer`."""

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
    ) -> None:
        self.instance = policy_instance
        self.tracer = tracer
        self.trace_calls = bool(trace_calls)
        self.auto_esc_count = 0
        self.subgen_preemptions = 0
        self.policy_exceptions = 0
        self.last_exception_msg = ""
        self._gen: Any = None
        self._has_run_attr = hasattr(policy_instance, "run") and callable(
            policy_instance.run
        )
        self._has_step_attr = hasattr(policy_instance, "step") and callable(
            policy_instance.step
        )

    def _close_gen(self) -> None:
        gen = self._gen
        self._gen = None
        if gen is not None and hasattr(gen, "close"):
            try:
                gen.close()
            except Exception as exc:
                _LOG.warning("Failed closing policy generator cleanly: %s", exc)

    def _resolve_fast_active_fn(self) -> str:
        pref = getattr(self.instance, "last_active_goal", None)
        if isinstance(pref, str):
            p = pref.strip()
            if p:
                return p
        return "root"

    def observe_only(self, state: Any) -> None:
        obs_fn = getattr(self.instance, "observe_only", None)
        if callable(obs_fn):
            self.tracer.loop_ticks = 0
            obs_fn(state)
            self.tracer.loop_ticks = 0

    def next_action(self, state: GameState) -> tuple[Any, str]:
        self.tracer.loop_ticks = 0
        try:
            if self._has_run_attr:
                if self._gen is None:
                    res = self.instance.run(state)
                    if inspect.isgenerator(res):
                        self._gen = res
                        raw_act = next(self._gen)
                    else:
                        raw_act = res
                else:
                    try:
                        raw_act = self._gen.send(state)
                    except StopIteration:
                        self._gen = None
                        res = self.instance.run(state)
                        if inspect.isgenerator(res):
                            self._gen = res
                            raw_act = next(self._gen)
                        else:
                            raw_act = res
            elif self._has_step_attr:
                raw_act = self.instance.step(state)
            elif callable(self.instance):
                raw_act = self.instance(state)
            else:
                raise AttributeError("Policy instance defines neither `step` nor `run`.")
        except PolicyLoopError:
            self._close_gen()
            raise
        except Exception as exc:
            self._close_gen()
            self.policy_exceptions += 1
            self.last_exception_msg = f"{type(exc).__name__}: {exc}"
            self.tracer.call_stack.clear()
            self.tracer.loop_ticks = 0
            self.tracer._turn_fn_locked = False
            return Action.WAIT, "exception"

        act = Action.WAIT if raw_act is None else raw_act
        if self.trace_calls:
            pref = getattr(self.instance, "last_active_goal", None)
            active_fn = self.tracer.record_turn_yield(
                preferred_fn=pref if isinstance(pref, str) else None
            )
        else:
            self.tracer.loop_ticks = 0
            self.tracer.total_turns += 1
            active_fn = self._resolve_fast_active_fn()
        return act, active_fn


class CompiledPolicy:
    """Validated, sandbox-instrumented, and precompiled `(policy.py, skills/)` package."""

    policy_code: str
    macros_code: str
    max_loop_ticks: int
    trace_calls: bool
    skills: dict[str, str]
    skill_function_names: dict[str, list[str]]
    macro_function_names: list[str]
    policy_function_names: list[str]
    _skill_order: list[str]

    def __init__(
        self,
        policy_code: str,
        macros_code: str = "",
        skills: dict[str, str] | None = None,
        max_loop_ticks: int = 250000,
        trace_calls: bool = True,
    ) -> None:
        self.policy_code = str(policy_code or "")
        self.macros_code = str(macros_code or "")
        self.max_loop_ticks = max(1, int(max_loop_ticks))
        self.trace_calls = bool(trace_calls)

        norm_skills: dict[str, str] = {}
        for raw_k, raw_v in (skills or {}).items():
            nk = normalize_skill_key(str(raw_k))
            if nk and str(raw_v or "").strip():
                norm_skills[nk] = str(raw_v)
        self.skills = norm_skills

        if self.policy_code.strip():
            validate_cross_module_contracts(self.policy_code, self.skills)

        skill_trees: dict[str, ast.Module] = {}
        self.skill_function_names = {}
        for sk_key, sk_src in sorted(self.skills.items()):
            cleaned_sk = smart_dedent(expand_leading_tabs(sk_src)).strip()
            sk_tree = validate_python_code(
                cleaned_sk, filename=skill_key_to_relpath(sk_key)
            )
            skill_trees[sk_key] = sk_tree
            self.skill_function_names[sk_key] = _extract_fn_names(sk_tree)

        self._skill_order = _topo_sort_skills(skill_trees)
        self._skill_code_objs: dict[str, types.CodeType] = {}
        for sk_key in self._skill_order:
            prefix = sk_key.replace("/", ".")
            transformer = (
                PolicyInstrumentTransformer(is_macro_module=False, module_prefix=prefix)
                if self.trace_calls
                else LoopGuardOnlyTransformer(is_macro_module=False, module_prefix=prefix)
            )
            inst_tree = transformer.visit(skill_trees[sk_key])
            ast.fix_missing_locations(inst_tree)
            self._skill_code_objs[sk_key] = compile(
                inst_tree, filename=skill_key_to_relpath(sk_key), mode="exec"
            )

        self._macro_code_obj: types.CodeType | None = None
        self.macro_function_names = []
        if self.macros_code.strip():
            cleaned_m = textwrap.dedent(expand_leading_tabs(self.macros_code)).strip()
            m_tree = validate_python_code(cleaned_m, filename="<macros>")
            self.macro_function_names = _extract_fn_names(m_tree)
            m_trans = (
                PolicyInstrumentTransformer(is_macro_module=True)
                if self.trace_calls
                else LoopGuardOnlyTransformer(is_macro_module=True)
            )
            inst_m = m_trans.visit(m_tree)
            ast.fix_missing_locations(inst_m)
            self._macro_code_obj = compile(inst_m, filename="<macros>", mode="exec")

        cleaned_pol = textwrap.dedent(expand_leading_tabs(self.policy_code)).strip()
        p_tree = validate_python_code(cleaned_pol, filename="policy.py")
        self.policy_function_names = _extract_fn_names(p_tree)
        p_trans = (
            PolicyInstrumentTransformer(is_macro_module=False)
            if self.trace_calls
            else LoopGuardOnlyTransformer(is_macro_module=False)
        )
        inst_p = p_trans.visit(p_tree)
        ast.fix_missing_locations(inst_p)
        self._policy_code_obj: types.CodeType = compile(
            inst_p, filename="policy.py", mode="exec"
        )

    @property
    def source_code(self) -> str:
        return self.policy_code

    def _build_base_namespace(
        self,
        tracer: ExecutionTracer,
        skills_pkg: types.ModuleType,
        skills_registry: dict[str, types.ModuleType],
    ) -> dict[str, Any]:
        builtins_ns = dict(SAFE_BUILTINS)
        builtins_ns["__import__"] = make_safe_importer(extra_modules=skills_registry)
        ns: dict[str, Any] = {
            "__builtins__": builtins_ns,
            "_lox_tracer": tracer.make_proxy(),
            "skills": skills_pkg,
            "Action": Action,
            "DIR_DELTAS": DIR_DELTAS,
            "key": key,
            "seq": seq,
            "repeat": repeat,
            "extcmd": extcmd,
            "GameState": GameState,
            "dataclass": safe_dataclass,
            "field": dataclasses.field,
            "deque": deque,
            "Counter": collections.Counter,
            "defaultdict": collections.defaultdict,
            "Enum": enum.Enum,
            "IntEnum": enum.IntEnum,
            "Any": Any,
            "Optional": Optional,
        }
        for mod_name, mod_proxy in _SAFE_STDLIB_MODULES.items():
            if "." not in mod_name:
                ns[mod_name] = mod_proxy
        return ns

    def create_runner(self) -> PolicyRunner:
        prewarm_numpy_internals()
        tracer = ExecutionTracer(max_loop_ticks=self.max_loop_ticks)
        skills_pkg = types.ModuleType("skills")
        skills_pkg.__path__ = []  # type: ignore[attr-defined]
        skills_registry: dict[str, types.ModuleType] = {"skills": skills_pkg}

        # Pre-create skill sub-packages & modules in registry so cross-skill imports resolve
        for sk_key in self._skill_order:
            mod_full = skill_key_to_module(sk_key)
            if "/" in sk_key:
                pkg_part, leaf_part = sk_key.split("/", 1)
                pkg_full = f"skills.{pkg_part}"
                if pkg_full not in skills_registry:
                    sub_pkg = types.ModuleType(pkg_full)
                    sub_pkg.__path__ = []  # type: ignore[attr-defined]
                    skills_registry[pkg_full] = sub_pkg
                    setattr(skills_pkg, pkg_part, sub_pkg)
                parent_pkg = skills_registry[pkg_full]
                mod_obj = types.ModuleType(mod_full)
                skills_registry[mod_full] = mod_obj
                setattr(parent_pkg, leaf_part, mod_obj)
            else:
                mod_obj = types.ModuleType(mod_full)
                skills_registry[mod_full] = mod_obj
                setattr(skills_pkg, sk_key, mod_obj)

        for sk_key in self._skill_order:
            mod_full = skill_key_to_module(sk_key)
            mod_obj = skills_registry[mod_full]
            sk_ns = self._build_base_namespace(tracer, skills_pkg, skills_registry)
            sk_ns["__name__"] = mod_full
            sk_ns["__package__"] = mod_full.rsplit(".", 1)[0]
            mod_obj.__dict__.update(sk_ns)
            exec(self._skill_code_objs[sk_key], mod_obj.__dict__)

        pol_ns = self._build_base_namespace(tracer, skills_pkg, skills_registry)
        pol_ns["__name__"] = "lox_policy"
        if self._macro_code_obj is not None:
            exec(self._macro_code_obj, pol_ns)
        exec(self._policy_code_obj, pol_ns)

        cls = pol_ns.get("Policy") or pol_ns.get("Agent")
        if cls is None or not callable(cls):
            raise PolicyValidationError("policy.py must define `class Policy:`.")
        policy_instance = cls()
        return PolicyRunner(policy_instance, tracer, trace_calls=self.trace_calls)


@functools.lru_cache(maxsize=128)
def compile_policy_and_macros(
    policy_code: str,
    macros_code: str = "",
    skills_tuple: tuple[tuple[str, str], ...] = (),
    max_loop_ticks: int = 250000,
    trace_calls: bool = True,
) -> CompiledPolicy:
    skills_dict = {k: v for k, v in skills_tuple}
    return CompiledPolicy(
        policy_code=policy_code,
        macros_code=macros_code,
        skills=skills_dict,
        max_loop_ticks=max_loop_ticks,
        trace_calls=trace_calls,
    )


def compile_policy_package(
    policy_code: str,
    macros_code: str = "",
    skills: dict[str, str] | None = None,
    max_loop_ticks: int = 250000,
    trace_calls: bool = True,
) -> CompiledPolicy:
    norm_items: list[tuple[str, str]] = []
    for raw_k, raw_v in (skills or {}).items():
        nk = normalize_skill_key(str(raw_k))
        if nk and str(raw_v or "").strip():
            norm_items.append((nk, str(raw_v)))
    norm_items.sort(key=lambda kv: kv[0])
    return compile_policy_and_macros(
        policy_code=policy_code,
        macros_code=macros_code,
        skills_tuple=tuple(norm_items),
        max_loop_ticks=max_loop_ticks,
        trace_calls=trace_calls,
    )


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
