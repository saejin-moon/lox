"""MOX Milestone 5: Pure-JAX GPU PPO with LLM-synthesized shaping, advantage, and loss rules."""

from __future__ import annotations

from mox.rl.ppo import (
    PPOConfig,
    PPOResult,
    default_advantage_fn,
    default_loss_fn,
    default_shaping_fn,
    train_ppo,
    train_ppo_multi,
)
from mox.rl.spec import (
    DEFAULT_ADVANTAGE_CODE,
    DEFAULT_LOSS_CODE,
    DEFAULT_SHAPING_CODE,
    RLHooks,
    verify_advantage_code,
    verify_loss_code,
    verify_shaping_code,
)

__all__ = [
    "DEFAULT_ADVANTAGE_CODE",
    "DEFAULT_LOSS_CODE",
    "DEFAULT_SHAPING_CODE",
    "PPOConfig",
    "PPOResult",
    "RLHooks",
    "default_advantage_fn",
    "default_loss_fn",
    "default_shaping_fn",
    "train_ppo",
    "train_ppo_multi",
    "verify_advantage_code",
    "verify_loss_code",
    "verify_shaping_code",
]
