"""Pure-JAX GPU Actor-Critic PPO with evolvable shaping, advantage, and loss hooks.

Zero Python step loops during training or evaluation — everything fuses via `jax.lax.scan`
and runs natively on RTX 3080 Ti (or CPU for fast unit tests).
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np

ShapingFn = Callable[[Any, Any, Any, Any], Any]
AdvantageFn = Callable[[Any, Any, Any, Any, float, float], tuple[Any, Any]]
LossFn = Callable[[Any, Any, Any, Any, Any, Any, float, float, float], tuple[Any, dict[str, Any]]]


def default_shaping_fn(obs: Any, next_obs: Any, reward: Any, done: Any) -> Any:
    """Default zero shaping (pure unmodified environment reward)."""
    import jax.numpy as jnp

    _ = (obs, next_obs, done)
    return jnp.zeros_like(reward, dtype=jnp.float32)


def default_advantage_fn(
    rewards: Any,
    values: Any,
    last_value: Any,
    dones: Any,
    gamma: float,
    gae_lambda: float,
) -> tuple[Any, Any]:
    """Standard Generalized Advantage Estimation (GAE-lambda)."""
    import jax
    import jax.numpy as jnp

    def _scan_body(carry: Any, transition: Any) -> Any:
        gae, next_val = carry
        rew, val, done = transition
        not_done = 1.0 - done
        delta = rew + gamma * next_val * not_done - val
        gae = delta + gamma * gae_lambda * not_done * gae
        return (gae, val), gae

    init_gae = jnp.zeros_like(last_value)
    _, advantages = jax.lax.scan(
        _scan_body,
        (init_gae, last_value),
        (rewards, values, dones),
        reverse=True,
    )
    returns = advantages + values
    return advantages, returns


def default_loss_fn(
    log_probs: Any,
    old_log_probs: Any,
    advantages: Any,
    entropy: Any,
    values: Any,
    returns: Any,
    clip_eps: float,
    vf_coef: float,
    ent_coef: float,
) -> tuple[Any, dict[str, Any]]:
    """Standard clipped PPO objective."""
    import jax.numpy as jnp

    adv_norm = (advantages - jnp.mean(advantages)) / (jnp.std(advantages) + 1e-8)
    ratio = jnp.exp(jnp.clip(log_probs - old_log_probs, -10.0, 10.0))
    pg1 = -adv_norm * ratio
    pg2 = -adv_norm * jnp.clip(ratio, 1.0 - clip_eps, 1.0 + clip_eps)
    pg_loss = jnp.mean(jnp.maximum(pg1, pg2))
    vf_loss = 0.5 * jnp.mean((returns - values) ** 2)
    ent_mean = jnp.mean(entropy)
    total = pg_loss + vf_coef * vf_loss - ent_coef * ent_mean
    return total, {"pg_loss": pg_loss, "vf_loss": vf_loss, "entropy": ent_mean}


@dataclass(frozen=True)
class PPOConfig:
    env_name: str = "Craftax-Classic-Symbolic-v1"
    num_envs: int = 256
    rollout_len: int = 64
    num_updates: int = 60
    update_epochs: int = 4
    num_minibatches: int = 4
    hidden_dim: int = 256
    lr: float = 2.5e-4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_eps: float = 0.2
    vf_coef: float = 0.5
    ent_coef: float = 0.01
    max_grad_norm: float = 0.5
    shaping_coef: float = 0.10
    eval_envs: int = 128
    eval_max_steps: int = 1000
    seed: int = 42


@dataclass(frozen=True)
class PPOResult:
    mean_return: float
    p90_return: float
    mean_achievements: float
    max_achievements: int
    mean_length: float
    survival_rate: float
    total_env_steps: int
    steps_per_sec: float
    elapsed_secs: float
    last_pg_loss: float
    last_vf_loss: float
    last_entropy: float
    achievement_rates: dict[str, float] = field(default_factory=dict)

    def top_achievements_str(self, *, top_k: int = 8) -> str:
        nz = [(k, v) for k, v in self.achievement_rates.items() if v > 0.0]
        nz.sort(key=lambda kv: -kv[1])
        return ", ".join(f"{k}:{v:.0%}" for k, v in nz[:top_k]) or "(none)"


def _init_ac_params(jax: Any, jnp: Any, key: Any, obs_dim: int, act_dim: int, hidden: int) -> dict[str, Any]:
    keys = jax.random.split(key, 6)

    def _ortho(k: Any, shape: tuple[int, int], scale: float) -> Any:
        mat = jax.random.normal(k, shape, dtype=jnp.float32)
        if shape[0] >= shape[1]:
            q, _ = jnp.linalg.qr(mat)
            return q * scale
        q, _ = jnp.linalg.qr(mat.T)
        return q.T * scale

    s_h = float(np.sqrt(2.0))
    return {
        "w1": _ortho(keys[0], (obs_dim, hidden), s_h),
        "b1": jnp.zeros((hidden,), dtype=jnp.float32),
        "w2": _ortho(keys[1], (hidden, hidden), s_h),
        "b2": jnp.zeros((hidden,), dtype=jnp.float32),
        "pi_w": _ortho(keys[2], (hidden, act_dim), 0.01),
        "pi_b": jnp.zeros((act_dim,), dtype=jnp.float32),
        "v_w": _ortho(keys[3], (hidden, 1), 1.0),
        "v_b": jnp.zeros((1,), dtype=jnp.float32),
    }


def _ac_forward(jnp: Any, params: dict[str, Any], x: Any) -> tuple[Any, Any]:
    h = jnp.tanh(x @ params["w1"] + params["b1"])
    h = jnp.tanh(h @ params["w2"] + params["b2"])
    logits = h @ params["pi_w"] + params["pi_b"]
    value = (h @ params["v_w"] + params["v_b"]).squeeze(-1)
    return logits, value


def _categorical_logprob_entropy(jax: Any, jnp: Any, logits: Any, action: Any) -> tuple[Any, Any]:
    log_probs_all = jax.nn.log_softmax(logits, axis=-1)
    probs = jnp.exp(log_probs_all)
    lp = jnp.take_along_axis(log_probs_all, action[..., None], axis=-1).squeeze(-1)
    ent = -jnp.sum(probs * log_probs_all, axis=-1)
    return lp, ent


def train_ppo(
    cfg: PPOConfig,
    *,
    shaping_fn: ShapingFn | None = None,
    advantage_fn: AdvantageFn | None = None,
    loss_fn: LossFn | None = None,
    eval_seed: int = 999_001,
) -> PPOResult:
    """Runs fully fused JAX GPU PPO and evaluates on strictly unmodified unseen-seed episodes."""
    import jax
    import jax.numpy as jnp
    import optax
    from craftax.craftax_env import make_craftax_env_from_name

    s_fn = shaping_fn if shaping_fn is not None else default_shaping_fn
    a_fn = advantage_fn if advantage_fn is not None else default_advantage_fn
    l_fn = loss_fn if loss_fn is not None else default_loss_fn

    t0 = time.monotonic()
    env: Any = make_craftax_env_from_name(cfg.env_name, auto_reset=True)
    env_params = env.default_params
    v_reset = jax.vmap(env.reset, in_axes=(0, None))
    v_step = jax.vmap(env.step, in_axes=(0, 0, 0, None))

    obs_shape = env.observation_space(env_params).shape
    obs_dim = int(np.prod(obs_shape))
    act_dim = int(env.action_space(env_params).n)

    rng = jax.random.PRNGKey(int(cfg.seed))
    rng, k_init, k_reset = jax.random.split(rng, 3)
    params = _init_ac_params(jax, jnp, k_init, obs_dim, act_dim, int(cfg.hidden_dim))

    total_opt_steps = int(cfg.num_updates) * int(cfg.update_epochs) * int(cfg.num_minibatches)
    lr_sched = optax.linear_schedule(init_value=float(cfg.lr), end_value=float(cfg.lr) * 0.1, transition_steps=max(1, total_opt_steps))
    tx = optax.chain(optax.clip_by_global_norm(float(cfg.max_grad_norm)), optax.adam(lr_sched, eps=1e-5))
    opt_state = tx.init(params)

    obs0, st0 = v_reset(jax.random.split(k_reset, int(cfg.num_envs)), env_params)
    obs0 = obs0.reshape(int(cfg.num_envs), obs_dim).astype(jnp.float32)

    shaping_coef = float(cfg.shaping_coef)
    gamma = float(cfg.gamma)
    gae_lambda = float(cfg.gae_lambda)
    clip_eps = float(cfg.clip_eps)
    vf_coef = float(cfg.vf_coef)
    ent_coef = float(cfg.ent_coef)
    batch_size = int(cfg.num_envs) * int(cfg.rollout_len)
    n_mb = max(1, min(int(cfg.num_minibatches), batch_size))
    mb_size = batch_size // n_mb

    def _update_step(carry: Any, _unused: Any) -> Any:
        cur_params, cur_opt, cur_obs, cur_st, cur_rng = carry

        def _env_step(step_carry: Any, _t: Any) -> Any:
            p, o, st, r_key = step_carry
            r_key, k_act, k_env = jax.random.split(r_key, 3)
            logits, val = _ac_forward(jnp, p, o)
            act = jax.random.categorical(k_act, logits, axis=-1).astype(jnp.int32)
            lp, _ = _categorical_logprob_entropy(jax, jnp, logits, act)
            nxt_o, nxt_st, rew, done, _info = v_step(jax.random.split(k_env, int(cfg.num_envs)), st, act, env_params)
            nxt_o_f = nxt_o.reshape(int(cfg.num_envs), obs_dim).astype(jnp.float32)
            done_f = done.astype(jnp.float32)
            rew_f = rew.astype(jnp.float32)
            bonus = jnp.nan_to_num(s_fn(o, nxt_o_f, rew_f, done_f), nan=0.0, posinf=0.0, neginf=0.0)
            bonus = jnp.clip(bonus, -5.0, 5.0) * (1.0 - done_f)
            shaped_r = rew_f + shaping_coef * bonus
            return (p, nxt_o_f, nxt_st, r_key), (o, act, lp, val, shaped_r, done_f)

        (_, last_obs, last_st, cur_rng), traj = jax.lax.scan(
            _env_step, (cur_params, cur_obs, cur_st, cur_rng), None, int(cfg.rollout_len)
        )
        obs_b, act_b, old_lp_b, val_b, rew_b, done_b = traj
        _, last_val = _ac_forward(jnp, cur_params, last_obs)
        adv_b, ret_b = a_fn(rew_b, val_b, last_val, done_b, gamma, gae_lambda)
        adv_b = jnp.nan_to_num(adv_b, nan=0.0, posinf=0.0, neginf=0.0)
        ret_b = jnp.nan_to_num(ret_b, nan=0.0, posinf=0.0, neginf=0.0)

        flat_obs = obs_b.reshape(batch_size, obs_dim)
        flat_act = act_b.reshape(batch_size)
        flat_old_lp = old_lp_b.reshape(batch_size)
        flat_adv = adv_b.reshape(batch_size)
        flat_ret = ret_b.reshape(batch_size)

        def _epoch(ep_carry: Any, _e: Any) -> Any:
            p, os_, rk = ep_carry
            rk, k_perm = jax.random.split(rk)
            perm = jax.random.permutation(k_perm, batch_size)[: n_mb * mb_size].reshape(n_mb, mb_size)

            def _mb_step(mb_carry: Any, idx: Any) -> Any:
                mp, mos = mb_carry
                mo = flat_obs[idx]
                ma = flat_act[idx]
                mlp_old = flat_old_lp[idx]
                madv = flat_adv[idx]
                mret = flat_ret[idx]

                def _loss_wrap(pp: Any) -> Any:
                    lg, v = _ac_forward(jnp, pp, mo)
                    lp, ent = _categorical_logprob_entropy(jax, jnp, lg, ma)
                    return l_fn(lp, mlp_old, madv, ent, v, mret, clip_eps, vf_coef, ent_coef)

                (loss_v, metrics), grads = jax.value_and_grad(_loss_wrap, has_aux=True)(mp)
                updates, mos2 = tx.update(grads, mos, mp)
                mp2 = optax.apply_updates(mp, updates)
                return (mp2, mos2), (loss_v, metrics)

            (p2, os2), (_ls, met) = jax.lax.scan(_mb_step, (p, os_), perm)
            return (p2, os2, rk), {k: jnp.mean(v) for k, v in met.items()}

        (new_params, new_opt, cur_rng), ep_met = jax.lax.scan(
            _epoch, (cur_params, cur_opt, cur_rng), None, int(cfg.update_epochs)
        )
        return (new_params, new_opt, last_obs, last_st, cur_rng), {k: jnp.mean(v) for k, v in ep_met.items()}

    train_scan = jax.jit(lambda p, os_, o, st, rk: jax.lax.scan(_update_step, (p, os_, o, st, rk), None, int(cfg.num_updates)))
    (trained_params, _, _, _, _), all_met = train_scan(params, opt_state, obs0, st0, rng)
    jax.block_until_ready(trained_params)
    train_elapsed = max(1e-6, time.monotonic() - t0)
    total_steps = int(cfg.num_envs) * int(cfg.rollout_len) * int(cfg.num_updates)

    # Strictly unmodified unseen-seed evaluation (never uses shaping_fn!)
    ach_keys = [k for k in sorted(env.reset(jax.random.PRNGKey(0), env_params)[1].achievements.shape[0] * [""])]
    _ = ach_keys

    def _eval_unseen(ev_params: Any) -> tuple[Any, Any, Any, Any, Any]:
        e_n = int(cfg.eval_envs)
        ek = jax.random.PRNGKey(int(eval_seed))
        ek, ek_rst = jax.random.split(ek)
        eo, est = v_reset(jax.random.split(ek_rst, e_n), env_params)
        eo = eo.reshape(e_n, obs_dim).astype(jnp.float32)
        active = jnp.ones((e_n,), dtype=bool)
        ep_ret = jnp.zeros((e_n,), dtype=jnp.float32)
        ep_len = jnp.zeros((e_n,), dtype=jnp.int32)
        ach_dim = int(est.achievements.shape[-1])
        ep_ach = jnp.zeros((e_n, ach_dim), dtype=jnp.float32)

        def _ev_body(carry: Any, _t: Any) -> Any:
            o, st, act_m, ret, elen, ach, rk = carry
            rk, k_a, k_e = jax.random.split(rk, 3)
            logits, _ = _ac_forward(jnp, ev_params, o)
            a = jax.random.categorical(k_a, logits, axis=-1).astype(jnp.int32)
            no, nst, r, d, _info = v_step(jax.random.split(k_e, e_n), st, a, env_params)
            no_f = no.reshape(e_n, obs_dim).astype(jnp.float32)
            # Capture achievements just before auto-reset wipes them using st (pre-step!) + nst (non-done)
            pre_a = st.achievements.astype(jnp.float32)
            live_a = jnp.where(d[:, None], pre_a, nst.achievements.astype(jnp.float32))
            ach2 = jnp.where(act_m[:, None], jnp.maximum(ach, live_a), ach)
            ret2 = ret + jnp.where(act_m, r.astype(jnp.float32), 0.0)
            elen2 = elen + act_m.astype(jnp.int32)
            act_m2 = act_m & (~d)
            return (no_f, nst, act_m2, ret2, elen2, ach2, rk), None

        (_, _, act_end, ret_end, len_end, ach_end, _), _ = jax.lax.scan(
            _ev_body, (eo, est, active, ep_ret, ep_len, ep_ach, ek), None, int(cfg.eval_max_steps)
        )
        return ret_end, len_end, act_end, ach_end, jnp.mean(ach_end, axis=0)

    ev_ret, ev_len, ev_act, ev_ach, ev_ach_mean = jax.jit(_eval_unseen)(trained_params)
    ret_np = np.asarray(ev_ret, dtype=np.float32)
    len_np = np.asarray(ev_len, dtype=np.float32)
    act_np = np.asarray(ev_act, dtype=np.float32)
    ach_np = np.asarray(ev_ach, dtype=np.float32)
    ach_mean_np = np.asarray(ev_ach_mean, dtype=np.float32)

    # Pull canonical achievement names cleanly from constants when available
    ach_names: list[str]
    if "Classic" in cfg.env_name:
        from craftax.craftax_classic.constants import Achievement as _CAch

        ach_names = [str(a.name) for a in _CAch]
    else:
        ach_names = [f"ACH_{i}" for i in range(int(ach_mean_np.shape[0]))]
    ach_rates = {ach_names[i]: float(ach_mean_np[i]) for i in range(min(len(ach_names), len(ach_mean_np)))}
    ach_counts = ach_np.sum(axis=-1)

    return PPOResult(
        mean_return=float(ret_np.mean()),
        p90_return=float(np.percentile(ret_np, 90)),
        mean_achievements=float(ach_counts.mean()),
        max_achievements=int(ach_counts.max()),
        mean_length=float(len_np.mean()),
        survival_rate=float(act_np.mean()),
        total_env_steps=total_steps,
        steps_per_sec=float(total_steps) / train_elapsed,
        elapsed_secs=time.monotonic() - t0,
        last_pg_loss=float(np.asarray(all_met["pg_loss"])[-1]),
        last_vf_loss=float(np.asarray(all_met["vf_loss"])[-1]),
        last_entropy=float(np.asarray(all_met["entropy"])[-1]),
        achievement_rates=ach_rates,
    )
