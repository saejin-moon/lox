"""AST sandbox & fast JIT contract verifiers for synthesized JAX RL hooks."""

from __future__ import annotations

import ast
import builtins
import math
from dataclasses import dataclass
from typing import Any, cast

import numpy as np

from mox.rl.ppo import (
    AdvantageFn,
    LossFn,
    ShapingFn,
    default_advantage_fn,
    default_loss_fn,
    default_shaping_fn,
)

DEFAULT_SHAPING_CODE = """\
import jax.numpy as jnp

def compute_shaping_reward(obs, next_obs, reward, done):
    return jnp.zeros_like(reward, dtype=jnp.float32)
"""

DEFAULT_ADVANTAGE_CODE = """\
import jax
import jax.numpy as jnp

def compute_advantages(rewards, values, last_value, dones, gamma, gae_lambda):
    def _body(carry, tr):
        gae, nv = carry
        r, v, d = tr
        nd = 1.0 - d
        delta = r + gamma * nv * nd - v
        gae = delta + gamma * gae_lambda * nd * gae
        return (gae, v), gae
    _, adv = jax.lax.scan(_body, (jnp.zeros_like(last_value), last_value), (rewards, values, dones), reverse=True)
    return adv, adv + values
"""

DEFAULT_LOSS_CODE = """\
import jax.numpy as jnp

def compute_policy_loss(log_probs, old_log_probs, advantages, entropy, values, returns, clip_eps, vf_coef, ent_coef):
    adv_n = (advantages - jnp.mean(advantages)) / (jnp.std(advantages) + 1e-8)
    ratio = jnp.exp(jnp.clip(log_probs - old_log_probs, -10.0, 10.0))
    pg = jnp.mean(jnp.maximum(-adv_n * ratio, -adv_n * jnp.clip(ratio, 1.0 - clip_eps, 1.0 + clip_eps)))
    vf = 0.5 * jnp.mean((returns - values) ** 2)
    ent = jnp.mean(entropy)
    return pg + vf_coef * vf - ent_coef * ent, {"pg_loss": pg, "vf_loss": vf, "entropy": ent}
"""

_ALLOWED_ROOTS = frozenset({"jax", "numpy", "math", "functools"})
_BANNED_CALLS = frozenset({"eval", "exec", "compile", "open", "input", "__import__", "breakpoint", "globals", "locals"})


@dataclass
class RLHooks:
    shaping_code: str = DEFAULT_SHAPING_CODE
    advantage_code: str = DEFAULT_ADVANTAGE_CODE
    loss_code: str = DEFAULT_LOSS_CODE
    shaping_fn: ShapingFn = default_shaping_fn
    advantage_fn: AdvantageFn = default_advantage_fn
    loss_fn: LossFn = default_loss_fn


def _check_rl_ast(code: str, filename: str) -> list[str]:
    if not str(code or "").strip():
        return [f"{filename}: code is empty."]
    try:
        tree = ast.parse(code, filename=filename)
    except SyntaxError as exc:
        return [f"{filename}:{exc.lineno}: SyntaxError: {exc.msg}"]
    errs: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                if a.name.split(".", 1)[0] not in _ALLOWED_ROOTS:
                    errs.append(f"{filename}:{node.lineno}: disallowed import '{a.name}'.")
        elif isinstance(node, ast.ImportFrom):
            if node.level > 0 or (node.module or "").split(".", 1)[0] not in _ALLOWED_ROOTS:
                errs.append(f"{filename}:{node.lineno}: disallowed import from '{node.module}'.")
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _BANNED_CALLS:
            errs.append(f"{filename}:{node.lineno}: banned call '{node.func.id}()'.")
        elif isinstance(node, ast.Attribute) and node.attr.startswith("__") and node.attr.endswith("__"):
            errs.append(f"{filename}:{node.lineno}: disallowed dunder '{node.attr}'.")
        elif isinstance(node, ast.ExceptHandler):
            if node.type is None or (len(node.body) == 1 and isinstance(node.body[0], ast.Pass)):
                errs.append(f"{filename}:{node.lineno}: bare/silent except forbidden.")
    return errs


def _exec_rl_module(code: str, filename: str) -> tuple[dict[str, Any] | None, list[str]]:
    import jax
    import jax.numpy as jnp

    errs = _check_rl_ast(code, filename)
    if errs:
        return None, errs
    safe_b = {
        k: getattr(builtins, k)
        for k in ("abs", "all", "any", "bool", "dict", "enumerate", "float", "int", "len", "list", "max", "min", "range", "round", "str", "sum", "tuple", "zip", "True", "False", "None")
    }

    def _imp(name: str, g: Any = None, l_: Any = None, fl: Any = (), lvl: int = 0) -> Any:
        _ = (g, l_, fl)
        if lvl > 0 or name.split(".", 1)[0] not in _ALLOWED_ROOTS:
            raise ImportError(f"Import '{name}' forbidden.")
        return __import__(name, fromlist=fl)

    safe_b["__import__"] = _imp
    ns: dict[str, Any] = {"__builtins__": safe_b, "jax": jax, "jnp": jnp, "math": math, "np": np}
    try:
        exec(compile(code, filename, "exec"), ns)
    except Exception as exc:
        return None, [f"{filename}: load error: {type(exc).__name__}: {exc}"]
    return ns, []


def verify_shaping_code(code: str, *, obs_dim: int) -> tuple[ShapingFn | None, list[str]]:
    import jax
    import jax.numpy as jnp

    ns, errs = _exec_rl_module(code, "shaping.py")
    if ns is None:
        return None, errs
    fn: Any = ns.get("compute_shaping_reward")
    if not callable(fn):
        return None, ["shaping.py must define `compute_shaping_reward(obs, next_obs, reward, done)`."]
    try:
        o = jnp.zeros((8, int(obs_dim)), dtype=jnp.float32)
        no = jnp.ones((8, int(obs_dim)), dtype=jnp.float32) * 0.1
        r = jnp.zeros((8,), dtype=jnp.float32)
        d = jnp.zeros((8,), dtype=jnp.float32)
        out = jax.jit(fn)(o, no, r, d)
        if out.shape != (8,):
            return None, [f"compute_shaping_reward returned shape {out.shape}, expected (8,)."]
        if not bool(jnp.all(jnp.isfinite(out))):
            return None, ["compute_shaping_reward returned NaN or Inf."]
    except Exception as exc:
        return None, [f"shaping.py JIT check failed: {type(exc).__name__}: {exc}"]
    return cast(ShapingFn, fn), []


def verify_advantage_code(code: str) -> tuple[AdvantageFn | None, list[str]]:
    import jax
    import jax.numpy as jnp

    ns, errs = _exec_rl_module(code, "advantage.py")
    if ns is None:
        return None, errs
    fn: Any = ns.get("compute_advantages")
    if not callable(fn):
        return None, ["advantage.py must define `compute_advantages(rewards, values, last_value, dones, gamma, gae_lambda)`."]
    try:
        rw = jnp.ones((6, 8), dtype=jnp.float32) * 0.1
        vl = jnp.zeros((6, 8), dtype=jnp.float32)
        lv = jnp.zeros((8,), dtype=jnp.float32)
        dn = jnp.zeros((6, 8), dtype=jnp.float32)
        adv, ret = jax.jit(fn)(rw, vl, lv, dn, 0.99, 0.95)
        if adv.shape != (6, 8) or ret.shape != (6, 8):
            return None, [f"compute_advantages returned shapes {adv.shape}, {ret.shape}; expected (6, 8)."]
        if not (bool(jnp.all(jnp.isfinite(adv))) and bool(jnp.all(jnp.isfinite(ret)))):
            return None, ["compute_advantages returned NaN or Inf."]
    except Exception as exc:
        return None, [f"advantage.py JIT check failed: {type(exc).__name__}: {exc}"]
    return cast(AdvantageFn, fn), []


def verify_loss_code(code: str) -> tuple[LossFn | None, list[str]]:
    import jax
    import jax.numpy as jnp

    ns, errs = _exec_rl_module(code, "loss.py")
    if ns is None:
        return None, errs
    fn: Any = ns.get("compute_policy_loss")
    if not callable(fn):
        return None, ["loss.py must define `compute_policy_loss(log_probs, old_log_probs, advantages, entropy, values, returns, clip_eps, vf_coef, ent_coef)`."]
    try:
        x = jnp.zeros((16,), dtype=jnp.float32)
        adv = jnp.linspace(-1.0, 1.0, 16, dtype=jnp.float32)
        loss, metrics = jax.jit(fn)(x, x, adv, jnp.ones((16,)), x, adv, 0.2, 0.5, 0.01)
        if loss.shape != () or not bool(jnp.isfinite(loss)):
            return None, [f"compute_policy_loss returned invalid loss shape={loss.shape} val={loss}."]
        if not isinstance(metrics, dict) or not all(k in metrics for k in ("pg_loss", "vf_loss", "entropy")):
            return None, ["metrics dict must contain 'pg_loss', 'vf_loss', 'entropy'."]
    except Exception as exc:
        return None, [f"loss.py JIT check failed: {type(exc).__name__}: {exc}"]
    return cast(LossFn, fn), []
