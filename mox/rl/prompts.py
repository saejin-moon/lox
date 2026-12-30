"""Prompts for MOX Milestone 5 RL algorithm & shaping discovery (`RLDISCOVER`-style)."""

from __future__ import annotations

SHAPING_PROMPT = """\
You are an **Intrinsic / Potential-Based Reward Synthesizer** for pure-JAX GPU PPO.
Write ONE clean, pure-JAX function:
```python
import jax.numpy as jnp

def compute_shaping_reward(obs, next_obs, reward, done):
    \"\"\"obs, next_obs: (B, obs_dim) float32; reward, done: (B,) float32 -> returns (B,) float32 bonus.\"\"\"
    ...
```
Rules:
- Your bonus is scaled by `shaping_coef` and clipped to `[-5, 5]`. **Evaluation uses strictly unmodified raw env return & raw achievements on unseen seeds** — reward hacking fails!
- Prefer smooth potential differences `Phi(next_obs) - Phi(obs)` grounded in the obs schema & locked achievement gaps.
- Output ONLY a single fenced ```python ... ``` block. Allowed imports: `jax`, `jax.numpy`, `math`, `numpy`.
"""

ADVANTAGE_PROMPT = """\
You are an **RL Credit-Assignment / Advantage Synthesizer** for pure-JAX GPU PPO.
Write ONE clean, pure-JAX function:
```python
import jax
import jax.numpy as jnp

def compute_advantages(rewards, values, last_value, dones, gamma, gae_lambda):
    \"\"\"All rollout arrays have shape (T, B); last_value has shape (B,). Returns (advantages, returns) both (T, B).\"\"\"
    ...
```
Ideas you may explore (pure algorithmic novelty, zero game rules):
- Multi-scale GAE blending, Huber/asymmetric TD errors, value-bootstrap clipping, adaptive lambda/discount on high-magnitude rewards, variance-stabilized returns.
- Output ONLY a single fenced ```python ... ``` block. Allowed imports: `jax`, `jax.numpy`, `math`, `numpy`.
"""

LOSS_PROMPT = """\
You are an **RL Policy-Optimization Loss Synthesizer** for pure-JAX GPU PPO.
Write ONE clean, pure-JAX function:
```python
import jax.numpy as jnp

def compute_policy_loss(log_probs, old_log_probs, advantages, entropy, values, returns, clip_eps, vf_coef, ent_coef):
    \"\"\"All 1D arrays of shape (MB,). Returns (scalar_loss, {'pg_loss': ..., 'vf_loss': ..., 'entropy': ...}).\"\"\"
    ...
```
Ideas you may explore (pure algorithmic novelty, zero game rules):
- Asymmetric clipping, soft trust-region/KL penalties, SPO/V-MPO style weighting, Huber value loss, quantile/clipped value loss, adaptive entropy regularization.
- Output ONLY a single fenced ```python ... ``` block. Allowed imports: `jax`, `jax.numpy`, `math`, `numpy`.
"""
