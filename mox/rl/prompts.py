"""Prompts for MOX Milestone 5 RL algorithm & shaping discovery (`RLDISCOVER`-style)."""

from __future__ import annotations

SHAPING_PROMPT = """\
You are an **Intrinsic / Potential-Based Reward Synthesizer** for pure-JAX GPU PPO.
Write ONE clean, pure-JAX function:
```python
import jax.numpy as jnp

def compute_shaping_reward(obs, next_obs, reward, done, gamma):
    \"\"\"obs, next_obs: (B, obs_dim) float32; reward, done: (B,) float32; gamma: float -> returns (B,) float32 bonus.\"\"\"
    ...
```
Rules:
- Your output is applied as `shaped_reward = reward + cur_coef * clip(bonus, -5.0, 5.0) * (1.0 - trunc)` where `cur_coef` anneals from `shaping_coef` toward `0` over training (when annealing is enabled).
- **Exact PBRS terminal boundary:** on true death (`done == 1.0`), the trainer replaces `next_obs` with all zeros (`0.0`) so `gamma * Phi(next_obs) - Phi(obs)` correctly pays **`-Phi(obs)`** (do NOT put a constant offset in `Phi`; keep `Phi(0) == 0`!). Timeout truncations are masked automatically.
- **Pay attention to scale!** Follow the exact scaling in the Obs Layout below: in `Craftax-Classic` inventory/intrinsics are `/10.0` (`+1` item = `+0.1`), whereas in full `Craftax` resource counts & potions are `sqrt(count)/10.0` (`0->1` = `+0.100`, `1->2` = `+0.041`, `4->5` = `+0.024`), `books/2`, `pickaxe/4`, `sword/4`, `armour/2`, and intrinsics `/10.0`. Size your weights deliberately using the `shaping_coef` shown in the prompt.
- **STOP repeating flat linear dot products over inventory scalars!** Explore genuinely distinct, high-leverage mechanisms:
  - Spatial egocentric map features (channel presence, proximity/center-weighted resource/ladder/water/table/furnace/mob counts, light-mask coverage),
  - **Tool/state-gated potentials** (rewarding visibility or proximity of a resource/portal *only* when the enabling tool or prerequisite is held),
  - **Non-linear / saturating survival floors** (penalize critically low health/food/drink/energy sharply without drowning normal ticks in linear hunger noise),
  - **Milestone / floor progression** & avoiding lighting biases that penalize caves/sleep!
- **Read the Last Attempt Per-Achievement Diff** carefully: if a previous proposal boosted one achievement while crushing survival (`mean_len`, `EAT_COW`, `COLLECT_DRINK`, `WAKE_UP`), fix that trade-off directly!
- **Evaluation uses strictly unmodified raw env return & raw achievements on unseen seeds** — reward hacking or farming loops fails!
- Never call `numpy` on traced JAX arrays inside the function.
- Output ONLY a single fenced ```python ... ``` block. Allowed imports: `jax`, `jax.numpy`, `math`, `numpy`, `functools`.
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
Rules:
- Pure algorithmic novelty (zero game rules). Study the **Attempt History**, `survival_rate`, `last_vf_loss`, and `last_entropy` before editing.
- Ideas you may explore: multi-scale GAE blending, Huber/asymmetric TD errors, value-bootstrap clipping, adaptive lambda on high-magnitude rewards, variance-stabilized returns, truncated importance / V-trace style corrections.
- Never call `numpy` on traced JAX arrays inside the function. Ensure finite outputs on `dones == 1.0` and large rewards.
- Output ONLY a single fenced ```python ... ``` block. Allowed imports: `jax`, `jax.numpy`, `math`, `numpy`, `functools`.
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
Rules:
- Pure algorithmic novelty (zero game rules). Study the **Attempt History**, `last_pg_loss`, `last_vf_loss`, and `last_entropy` before editing.
- Ideas you may explore: asymmetric clipping, soft trust-region/KL penalties, SPO/V-MPO style weighting, Huber or clipped value loss, adaptive entropy regularization.
- Gradients w.r.t. `log_probs` and `values` MUST be finite everywhere (guard `sqrt`/`log`/denominators with `1e-8`).
- Output ONLY a single fenced ```python ... ``` block. Allowed imports: `jax`, `jax.numpy`, `math`, `numpy`, `functools`.
"""
