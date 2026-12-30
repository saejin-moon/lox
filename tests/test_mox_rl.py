"""Unit & live Craftax smoke tests for MOX Milestone 5 (pure-JAX GPU PPO + evolvable hooks)."""

from __future__ import annotations

from pathlib import Path

from mox.rl import (
    DEFAULT_ADVANTAGE_CODE,
    DEFAULT_LOSS_CODE,
    DEFAULT_SHAPING_CODE,
    PPOConfig,
    train_ppo,
    verify_advantage_code,
    verify_loss_code,
    verify_shaping_code,
)
from mox.rl.loop import MoxRLEngine


def test_rl_zero_legacy_imports_and_sandbox() -> None:
    root = Path(__file__).resolve().parent.parent / "mox" / "rl"
    for p in root.rglob("*.py"):
        txt = p.read_text(encoding="utf-8")
        assert "import lox" not in txt and "from lox" not in txt, p
        assert "import ox" not in txt and "from ox" not in txt, p

    # Sandbox rejects unsafe code and bad shapes
    assert verify_shaping_code("import os\ndef compute_shaping_reward(o,no,r,d): return r\n", obs_dim=16)[0] is None
    assert verify_shaping_code("import jax.numpy as jnp\ndef compute_shaping_reward(o,no,r,d): return jnp.ones((3,))\n", obs_dim=16)[0] is None
    assert verify_shaping_code("import jax.numpy as jnp\ndef compute_shaping_reward(o,no,r,d): return r * float('nan')\n", obs_dim=16)[0] is None
    assert verify_shaping_code(DEFAULT_SHAPING_CODE, obs_dim=16)[0] is not None
    assert verify_advantage_code(DEFAULT_ADVANTAGE_CODE)[0] is not None
    assert verify_loss_code(DEFAULT_LOSS_CODE)[0] is not None


def test_ppo_and_rl_engine_smoke(tmp_path: Path) -> None:
    cfg = PPOConfig(
        env_name="Craftax-Classic-Symbolic-v1",
        num_envs=8,
        rollout_len=8,
        num_updates=2,
        update_epochs=1,
        num_minibatches=2,
        hidden_dim=32,
        eval_envs=4,
        eval_max_steps=15,
        seed=0,
    )
    res = train_ppo(cfg, eval_seed=123)
    assert res.total_env_steps == 128
    assert res.steps_per_sec > 0.0
    assert len(res.achievement_rates) == 22

    # MoxRLEngine runs Gen 0 (vanilla baseline) + Gen 1 (synthesized shaping hook) cleanly into DuckDB
    def _fake_llm(sys_p: str, usr_p: str, role: str) -> str:
        _ = (sys_p, usr_p, role)
        return (
            "```python\n"
            "import jax.numpy as jnp\n"
            "def compute_shaping_reward(obs, next_obs, reward, done):\n"
            "    return (next_obs[:, 1323] - obs[:, 1323]) * 2.0\n"
            "```"
        )

    eng = MoxRLEngine(db_path=str(tmp_path / "mox_rl.duckdb"), ppo_cfg=cfg, llm=_fake_llm)
    r0 = eng.run_generation(0)
    assert r0.axis == "baseline" and r0.promoted is True
    r1 = eng.run_generation(1)
    assert r1.axis == "shaping" and r1.result.total_env_steps == 128
