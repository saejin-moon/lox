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
from mox.rl.loop import MoxRLEngine, should_promote
from mox.rl.ppo import PPOResult
from mox.synth import LLMAbortError


def test_rl_zero_legacy_imports_and_sandbox() -> None:
    root = Path(__file__).resolve().parent.parent / "mox" / "rl"
    for p in root.rglob("*.py"):
        txt = p.read_text(encoding="utf-8")
        assert "import lox" not in txt and "from lox" not in txt, p
        assert "import ox" not in txt and "from ox" not in txt, p

    # Sandbox rejects unsafe code, bad shapes, zero-only shaping (when required), and NaN gradients
    assert verify_shaping_code("import os\ndef compute_shaping_reward(o,no,r,d,g): return r\n", obs_dim=16)[0] is None
    assert verify_shaping_code("import jax.numpy as jnp\ndef compute_shaping_reward(o,no,r,d,g): return jnp.ones((3,))\n", obs_dim=16)[0] is None
    assert verify_shaping_code("import jax.numpy as jnp\ndef compute_shaping_reward(o,no,r,d,g): return r * float('nan')\n", obs_dim=16)[0] is None
    assert verify_shaping_code(DEFAULT_SHAPING_CODE, obs_dim=16, require_nontrivial=False)[0] is not None
    assert verify_shaping_code(DEFAULT_SHAPING_CODE, obs_dim=16, require_nontrivial=True)[0] is None
    assert verify_shaping_code(
        "import jax.numpy as jnp\ndef compute_shaping_reward(o,no,r,d,g): return g * no[:,0] - o[:,0]\n",
        obs_dim=16,
        require_nontrivial=True,
    )[0] is not None

    assert verify_advantage_code(DEFAULT_ADVANTAGE_CODE)[0] is not None
    assert verify_advantage_code("import jax.numpy as jnp\ndef compute_advantages(r,v,lv,d,g,l): return jnp.zeros_like(r), v\n")[0] is None

    assert verify_loss_code(DEFAULT_LOSS_CODE)[0] is not None
    # sqrt(0) gives finite forward pass 0.0 but NaN backward gradient
    bad_grad_loss = """\
import jax.numpy as jnp
def compute_policy_loss(lp, old_lp, adv, ent, v, ret, clip_eps, vf_coef, ent_coef):
    z = jnp.mean(jnp.sqrt(v * v))
    pg = jnp.mean(-adv * lp)
    vf = 0.5 * jnp.mean((ret - v) ** 2)
    em = jnp.mean(ent)
    return pg + vf_coef * vf + z - ent_coef * em, {"pg_loss": pg, "vf_loss": vf, "entropy": em}
"""
    assert verify_loss_code(bad_grad_loss)[0] is None


def test_should_promote_tiebreak() -> None:
    assert should_promote(5.5, 4.0, 5.4, 9.0) is True
    assert should_promote(5.4, 4.7, 5.4, 4.6) is True
    assert should_promote(5.4, 4.6, 5.4, 4.6) is False
    assert should_promote(5.3, 9.0, 5.4, 1.0) is False


def test_ppo_and_rl_engine_smoke_and_resume(tmp_path: Path) -> None:
    cfg = PPOConfig(
        env_name="Craftax-Classic-Symbolic-v1",
        num_envs=8,
        rollout_len=8,
        num_updates=2,
        update_epochs=1,
        num_minibatches=2,
        hidden_dim=32,
        separate_trunks=True,
        shaping_anneal="cosine",
        rnd_coef=0.05,
        rnd_dim=16,
        eval_envs=4,
        eval_max_steps=15,
        seed=0,
    )
    res = train_ppo(cfg, eval_seed=123)
    assert isinstance(res, PPOResult)
    assert res.total_env_steps == 128
    assert res.steps_per_sec > 0.0
    assert res.mean_rnd_bonus >= 0.0
    assert len(res.achievement_rates) == 22
    _u, _p, zero = res.achievement_breakdown()
    assert len(zero) > 0

    seen_prompts: list[str] = []

    def _fake_llm(sys_p: str, usr_p: str, role: str) -> str:
        _ = (sys_p, role)
        seen_prompts.append(usr_p)
        return (
            "```python\n"
            "import jax.numpy as jnp\n"
            "def compute_shaping_reward(obs, next_obs, reward, done, gamma):\n"
            "    return (gamma * next_obs[:, 1323] - obs[:, 1323]) * 5.0\n"
            "```"
        )

    db_path = tmp_path / "mox_rl.duckdb"
    eng = MoxRLEngine(db_path=str(db_path), ppo_cfg=cfg, llm=_fake_llm, train_seeds=(0, 1))
    r0 = eng.run_generation(0)
    assert r0.axis == "baseline" and r0.promoted is True and r0.result is not None
    assert r0.result.n_seeds == 2
    assert (tmp_path / "mox_rl_ckpt" / "best_params.npz").exists()

    r1 = eng.run_generation(1)
    assert r1.axis == "shaping" and r1.status == "ok" and r1.result is not None
    assert r1.result.mean_shaping_abs > 0.0
    # Prompt must expose Zero/Stuck achievements, Attempt History, and shaping_coef
    assert "Zero / Stuck (0%)" in seen_prompts[0]
    assert "Attempt History" in seen_prompts[0]
    assert f"shaping_coef={cfg.shaping_coef}" in seen_prompts[0]

    # G2 prompt includes Last Attempt Per-Achievement Diff
    r2_diff_prompt_check = eng._last_diff_md()
    assert "Last Attempt Per-Achievement Diff" in r2_diff_prompt_check

    # Aborted LLM call records explicit status='aborted' with result=None (never clones incumbent)
    def _abort_llm(sys_p: str, usr_p: str, role: str) -> str:
        _ = (sys_p, usr_p, role)
        raise LLMAbortError("timeout test")

    eng.llm = _abort_llm
    r2 = eng.run_generation(2)
    assert r2.status == "aborted" and r2.result is None and r2.promoted is False

    # Resume picks up cleanly at gen 3 with incumbent restored
    eng2 = MoxRLEngine(db_path=str(db_path), ppo_cfg=cfg, llm=_fake_llm, train_seeds=(0, 1), resume=True)
    assert eng2.start_gen == 3
    assert eng2.best_result is not None
