"""Pure-JAX GPU Actor-Critic PPO with evolvable shaping, advantage, and loss hooks.

Zero Python step loops during training or evaluation — everything fuses via `jax.lax.scan`
and runs natively on RTX 3080 Ti (or CPU for fast unit tests).
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np

ShapingFn = Callable[[Any, Any, Any, Any, float], Any]
AdvantageFn = Callable[[Any, Any, Any, Any, float, float], tuple[Any, Any]]
LossFn = Callable[[Any, Any, Any, Any, Any, Any, float, float, float], tuple[Any, dict[str, Any]]]

_SHAPING_CLIP = 5.0


def default_shaping_fn(obs: Any, next_obs: Any, reward: Any, done: Any, gamma: float) -> Any:
    """Default zero shaping (pure unmodified environment reward)."""
    import jax.numpy as jnp

    _ = (obs, next_obs, done, gamma)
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
    num_envs: int = 1024
    rollout_len: int = 64
    num_updates: int = 160
    update_epochs: int = 4
    num_minibatches: int = 8
    hidden_dim: int = 512
    separate_trunks: bool = True
    activation: str = "tanh"
    lr: float = 2e-4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_eps: float = 0.2
    vf_coef: float = 0.5
    ent_coef: float = 0.01
    max_grad_norm: float = 0.5
    shaping_coef: float = 0.25
    shaping_anneal: str = "cosine"
    rnd_coef: float = 0.0
    rnd_dim: int = 64
    eval_envs: int = 256
    eval_max_steps: int = 2000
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
    mean_shaping_abs: float = 0.0
    shaping_clip_frac: float = 0.0
    mean_rnd_bonus: float = 0.0
    ach_se: float = 0.0
    ret_se: float = 0.0
    n_seeds: int = 1

    def top_achievements_str(self, *, top_k: int = 8) -> str:
        nz = [(k, v) for k, v in self.achievement_rates.items() if v > 0.0]
        nz.sort(key=lambda kv: -kv[1])
        return ", ".join(f"{k}:{v:.0%}" for k, v in nz[:top_k]) or "(none)"

    def achievement_breakdown(self) -> tuple[list[tuple[str, float]], list[tuple[str, float]], list[str]]:
        """Returns `(unlocked>=80%, partial 0<r<80%, zero==0%)` sorted descending by rate."""
        unlocked: list[tuple[str, float]] = []
        partial: list[tuple[str, float]] = []
        zero: list[str] = []
        for k, v in sorted(self.achievement_rates.items(), key=lambda kv: (-kv[1], kv[0])):
            if v >= 0.80:
                unlocked.append((k, v))
            elif v > 0.0:
                partial.append((k, v))
            else:
                zero.append(k)
        return unlocked, partial, zero


def _load_achievement_names(env_name: str, ach_dim: int) -> list[str]:
    if "Classic" in env_name:
        from craftax.craftax_classic.constants import Achievement as _CAch

        return [str(a.name) for a in _CAch]
    try:
        from craftax.craftax.constants import Achievement as _FAch

        return [str(a.name) for a in _FAch]
    except Exception:
        return [f"ACH_{i}" for i in range(int(ach_dim))]


def _ortho(jax: Any, jnp: Any, key: Any, shape: tuple[int, int], scale: float) -> Any:
    mat = jax.random.normal(key, shape, dtype=jnp.float32)
    if shape[0] >= shape[1]:
        q, _ = jnp.linalg.qr(mat)
        return q * scale
    q, _ = jnp.linalg.qr(mat.T)
    return q.T * scale


def _init_ac_params(
    jax: Any,
    jnp: Any,
    key: Any,
    obs_dim: int,
    act_dim: int,
    hidden: int,
    separate_trunks: bool,
) -> dict[str, Any]:
    s_h = float(np.sqrt(2.0))
    if separate_trunks:
        keys = jax.random.split(key, 6)
        return {
            "pi_w1": _ortho(jax, jnp, keys[0], (obs_dim, hidden), s_h),
            "pi_b1": jnp.zeros((hidden,), dtype=jnp.float32),
            "pi_w2": _ortho(jax, jnp, keys[1], (hidden, hidden), s_h),
            "pi_b2": jnp.zeros((hidden,), dtype=jnp.float32),
            "pi_w": _ortho(jax, jnp, keys[2], (hidden, act_dim), 0.01),
            "pi_b": jnp.zeros((act_dim,), dtype=jnp.float32),
            "v_w1": _ortho(jax, jnp, keys[3], (obs_dim, hidden), s_h),
            "v_b1": jnp.zeros((hidden,), dtype=jnp.float32),
            "v_w2": _ortho(jax, jnp, keys[4], (hidden, hidden), s_h),
            "v_b2": jnp.zeros((hidden,), dtype=jnp.float32),
            "v_w": _ortho(jax, jnp, keys[5], (hidden, 1), 1.0),
            "v_b": jnp.zeros((1,), dtype=jnp.float32),
        }
    keys = jax.random.split(key, 4)
    return {
        "w1": _ortho(jax, jnp, keys[0], (obs_dim, hidden), s_h),
        "b1": jnp.zeros((hidden,), dtype=jnp.float32),
        "w2": _ortho(jax, jnp, keys[1], (hidden, hidden), s_h),
        "b2": jnp.zeros((hidden,), dtype=jnp.float32),
        "pi_w": _ortho(jax, jnp, keys[2], (hidden, act_dim), 0.01),
        "pi_b": jnp.zeros((act_dim,), dtype=jnp.float32),
        "v_w": _ortho(jax, jnp, keys[3], (hidden, 1), 1.0),
        "v_b": jnp.zeros((1,), dtype=jnp.float32),
    }


def _apply_act(jax: Any, jnp: Any, x: Any, activation: str) -> Any:
    if activation == "relu":
        return jax.nn.relu(x)
    if activation == "silu":
        return jax.nn.silu(x)
    return jnp.tanh(x)


def _ac_forward(
    jax: Any,
    jnp: Any,
    params: dict[str, Any],
    x: Any,
    *,
    separate_trunks: bool,
    activation: str,
) -> tuple[Any, Any]:
    if separate_trunks:
        hp = _apply_act(jax, jnp, x @ params["pi_w1"] + params["pi_b1"], activation)
        hp = _apply_act(jax, jnp, hp @ params["pi_w2"] + params["pi_b2"], activation)
        hv = _apply_act(jax, jnp, x @ params["v_w1"] + params["v_b1"], activation)
        hv = _apply_act(jax, jnp, hv @ params["v_w2"] + params["v_b2"], activation)
        logits = hp @ params["pi_w"] + params["pi_b"]
        value = (hv @ params["v_w"] + params["v_b"]).squeeze(-1)
        return logits, value
    h = _apply_act(jax, jnp, x @ params["w1"] + params["b1"], activation)
    h = _apply_act(jax, jnp, h @ params["w2"] + params["b2"], activation)
    logits = h @ params["pi_w"] + params["pi_b"]
    value = (h @ params["v_w"] + params["v_b"]).squeeze(-1)
    return logits, value


def _init_rnd_params(jax: Any, jnp: Any, key: Any, obs_dim: int, rnd_dim: int) -> tuple[dict[str, Any], dict[str, Any]]:
    k1, k2, k3, k4 = jax.random.split(key, 4)
    hid = max(64, int(rnd_dim) * 2)
    s = float(np.sqrt(2.0))
    target = {
        "w1": _ortho(jax, jnp, k1, (obs_dim, hid), s),
        "b1": jnp.zeros((hid,), dtype=jnp.float32),
        "w2": _ortho(jax, jnp, k2, (hid, rnd_dim), 1.0),
        "b2": jnp.zeros((rnd_dim,), dtype=jnp.float32),
    }
    pred = {
        "w1": _ortho(jax, jnp, k3, (obs_dim, hid), s),
        "b1": jnp.zeros((hid,), dtype=jnp.float32),
        "w2": _ortho(jax, jnp, k4, (hid, rnd_dim), 1.0),
        "b2": jnp.zeros((rnd_dim,), dtype=jnp.float32),
    }
    return target, pred


def _rnd_fwd(jax: Any, jnp: Any, p: dict[str, Any], x: Any) -> Any:
    return jax.nn.relu(x @ p["w1"] + p["b1"]) @ p["w2"] + p["b2"]


def _shaping_schedule(jnp: Any, base: float, upd_idx: Any, total_updates: int, mode: str) -> Any:
    m = str(mode).strip().lower()
    if m == "none" or total_updates <= 1:
        return jnp.float32(base)
    prog = jnp.clip(upd_idx.astype(jnp.float32) / float(max(1, total_updates - 1)), 0.0, 1.0)
    if m == "linear":
        return jnp.float32(base) * (1.0 - prog)
    # Default: cosine decay to 0 so late training optimizes pure raw return & survival
    return jnp.float32(base) * 0.5 * (1.0 + jnp.cos(jnp.float32(np.pi) * prog))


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
    return_params: bool = False,
) -> PPOResult | tuple[PPOResult, dict[str, np.ndarray]]:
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
    max_ts = int(getattr(env_params, "max_timesteps", 1000))
    eval_steps = max_ts if int(cfg.eval_max_steps) <= 0 else min(int(cfg.eval_max_steps), max_ts)

    sep = bool(cfg.separate_trunks)
    act_name = str(cfg.activation).strip().lower() or "tanh"

    rng = jax.random.PRNGKey(int(cfg.seed))
    rng, k_init, k_reset, k_rnd = jax.random.split(rng, 4)
    params = _init_ac_params(jax, jnp, k_init, obs_dim, act_dim, int(cfg.hidden_dim), sep)

    total_opt_steps = int(cfg.num_updates) * int(cfg.update_epochs) * int(cfg.num_minibatches)
    lr_sched = optax.linear_schedule(
        init_value=float(cfg.lr),
        end_value=float(cfg.lr) * 0.1,
        transition_steps=max(1, total_opt_steps),
    )
    tx = optax.chain(optax.clip_by_global_norm(float(cfg.max_grad_norm)), optax.adam(lr_sched, eps=1e-5))
    opt_state = tx.init(params)

    use_rnd = float(cfg.rnd_coef) > 0.0
    rnd_coef = float(cfg.rnd_coef)
    rnd_target, rnd_pred = _init_rnd_params(jax, jnp, k_rnd, obs_dim, int(cfg.rnd_dim))
    rnd_tx = optax.adam(float(cfg.lr), eps=1e-5)
    rnd_opt_state = rnd_tx.init(rnd_pred)
    rnd_var_ema = jnp.float32(1.0)

    obs0, st0 = v_reset(jax.random.split(k_reset, int(cfg.num_envs)), env_params)
    obs0 = obs0.reshape(int(cfg.num_envs), obs_dim).astype(jnp.float32)

    shaping_coef = float(cfg.shaping_coef)
    shaping_anneal = str(cfg.shaping_anneal)
    n_updates = int(cfg.num_updates)
    gamma = float(cfg.gamma)
    gae_lambda = float(cfg.gae_lambda)
    clip_eps = float(cfg.clip_eps)
    vf_coef = float(cfg.vf_coef)
    ent_coef = float(cfg.ent_coef)
    batch_size = int(cfg.num_envs) * int(cfg.rollout_len)
    n_mb = max(1, min(int(cfg.num_minibatches), batch_size))
    mb_size = batch_size // n_mb

    ach_dim = int(st0.achievements.shape[-1])
    ach_names = _load_achievement_names(cfg.env_name, ach_dim)
    info_ach_keys = [f"Achievements/{n.lower()}" for n in ach_names]

    def _fwd(pp: Any, x: Any) -> tuple[Any, Any]:
        return _ac_forward(jax, jnp, pp, x, separate_trunks=sep, activation=act_name)

    def _update_step(carry: Any, upd_idx: Any) -> Any:
        cur_params, cur_opt, cur_obs, cur_st, cur_rng, cur_rnd_p, cur_rnd_opt, cur_rnd_var = carry
        cur_s_coef = _shaping_schedule(jnp, shaping_coef, upd_idx, n_updates, shaping_anneal)

        def _env_step(step_carry: Any, _t: Any) -> Any:
            p, o, st, r_key = step_carry
            r_key, k_act, k_env = jax.random.split(r_key, 3)
            logits, val = _fwd(p, o)
            act = jax.random.categorical(k_act, logits, axis=-1).astype(jnp.int32)
            lp, _ = _categorical_logprob_entropy(jax, jnp, logits, act)
            nxt_o, nxt_st, rew, done, info = v_step(jax.random.split(k_env, int(cfg.num_envs)), st, act, env_params)
            nxt_o_f = nxt_o.reshape(int(cfg.num_envs), obs_dim).astype(jnp.float32)
            done_f = done.astype(jnp.float32)
            # Distinguish true death (discount=0) vs timeout truncation (discount=1) when available
            if isinstance(info, dict) and "discount" in info:
                term_f = (1.0 - info["discount"].astype(jnp.float32)) * done_f
            else:
                term_f = done_f
            trunc_f = done_f * (1.0 - term_f)
            rew_f = rew.astype(jnp.float32)
            # True Ng-et-al PBRS terminal boundary: on death replace reset next_obs with 0.0
            # so gamma*Phi(0)-Phi(s) = -Phi(s) pays the terminal drop; mask only timeout resets.
            next_for_shap = jnp.where(term_f[:, None] > 0.5, jnp.zeros_like(nxt_o_f), nxt_o_f)
            raw_bonus = jnp.nan_to_num(s_fn(o, next_for_shap, rew_f, term_f, gamma), nan=0.0, posinf=0.0, neginf=0.0)
            clipped_bonus = jnp.clip(raw_bonus, -_SHAPING_CLIP, _SHAPING_CLIP) * (1.0 - trunc_f)
            shaped_r = rew_f + cur_s_coef * clipped_bonus
            if use_rnd:
                t_feat = jax.lax.stop_gradient(_rnd_fwd(jax, jnp, rnd_target, next_for_shap))
                p_feat = _rnd_fwd(jax, jnp, cur_rnd_p, next_for_shap)
                err = jnp.mean((p_feat - t_feat) ** 2, axis=-1)
                rnd_r = jnp.clip(err / jnp.sqrt(cur_rnd_var + 1e-6), 0.0, 5.0) * (1.0 - done_f)
                shaped_r = shaped_r + rnd_coef * rnd_r
            else:
                rnd_r = jnp.zeros_like(rew_f)
            shap_abs = jnp.mean(jnp.abs(clipped_bonus)) * cur_s_coef
            clip_frac = jnp.mean((jnp.abs(raw_bonus) >= _SHAPING_CLIP).astype(jnp.float32) * (1.0 - trunc_f))
            rnd_mean = jnp.mean(rnd_r) * rnd_coef
            return (p, nxt_o_f, nxt_st, r_key), (o, act, lp, val, shaped_r, term_f, shap_abs, clip_frac, rnd_mean)

        (_, last_obs, last_st, cur_rng), traj = jax.lax.scan(
            _env_step, (cur_params, cur_obs, cur_st, cur_rng), None, int(cfg.rollout_len)
        )
        obs_b, act_b, old_lp_b, val_b, rew_b, term_b, shap_abs_b, clip_frac_b, rnd_b = traj
        _, last_val = _fwd(cur_params, last_obs)
        adv_b, ret_b = a_fn(rew_b, val_b, last_val, term_b, gamma, gae_lambda)
        adv_b = jnp.nan_to_num(adv_b, nan=0.0, posinf=0.0, neginf=0.0)
        ret_b = jnp.nan_to_num(ret_b, nan=0.0, posinf=0.0, neginf=0.0)

        flat_obs = obs_b.reshape(batch_size, obs_dim)
        flat_act = act_b.reshape(batch_size)
        flat_old_lp = old_lp_b.reshape(batch_size)
        flat_adv = adv_b.reshape(batch_size)
        flat_ret = ret_b.reshape(batch_size)

        if use_rnd:
            cur_rng, k_rnd_mb = jax.random.split(cur_rng)
            rnd_idx = jax.random.permutation(k_rnd_mb, batch_size)[: min(batch_size, 2048)]
            rnd_obs = flat_obs[rnd_idx]
            rnd_tgt_f = jax.lax.stop_gradient(_rnd_fwd(jax, jnp, rnd_target, rnd_obs))

            def _rnd_loss(rp: Any) -> Any:
                pf = _rnd_fwd(jax, jnp, rp, rnd_obs)
                errs = jnp.mean((pf - rnd_tgt_f) ** 2, axis=-1)
                return jnp.mean(errs), jnp.var(errs)

            (_rl, rnd_batch_var), rnd_grads = jax.value_and_grad(_rnd_loss, has_aux=True)(cur_rnd_p)
            r_upd, new_rnd_opt = rnd_tx.update(rnd_grads, cur_rnd_opt, cur_rnd_p)
            new_rnd_p = optax.apply_updates(cur_rnd_p, r_upd)
            new_rnd_var = 0.99 * cur_rnd_var + 0.01 * jnp.maximum(rnd_batch_var, 1e-6)
        else:
            new_rnd_p, new_rnd_opt, new_rnd_var = cur_rnd_p, cur_rnd_opt, cur_rnd_var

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
                    lg, v = _fwd(pp, mo)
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
        out_met = {k: jnp.mean(v) for k, v in ep_met.items()}
        out_met["shap_abs"] = jnp.mean(shap_abs_b)
        out_met["clip_frac"] = jnp.mean(clip_frac_b)
        out_met["rnd_bonus"] = jnp.mean(rnd_b)
        return (new_params, new_opt, last_obs, last_st, cur_rng, new_rnd_p, new_rnd_opt, new_rnd_var), out_met

    train_scan = jax.jit(
        lambda p, os_, o, st, rk, rp, ros, rv: jax.lax.scan(
            _update_step,
            (p, os_, o, st, rk, rp, ros, rv),
            jnp.arange(n_updates),
        )
    )
    (trained_params, _, _, _, _, _, _, _), all_met = train_scan(
        params, opt_state, obs0, st0, rng, rnd_pred, rnd_opt_state, rnd_var_ema
    )
    jax.block_until_ready(trained_params)
    train_elapsed = max(1e-6, time.monotonic() - t0)
    total_steps = int(cfg.num_envs) * int(cfg.rollout_len) * int(cfg.num_updates)

    # Strictly unmodified unseen-seed evaluation (never uses shaping_fn!)
    def _eval_unseen(ev_params: Any) -> tuple[Any, Any, Any, Any, Any]:
        e_n = int(cfg.eval_envs)
        ek = jax.random.PRNGKey(int(eval_seed))
        ek, ek_rst = jax.random.split(ek)
        eo, est = v_reset(jax.random.split(ek_rst, e_n), env_params)
        eo = eo.reshape(e_n, obs_dim).astype(jnp.float32)
        active = jnp.ones((e_n,), dtype=bool)
        ep_ret = jnp.zeros((e_n,), dtype=jnp.float32)
        ep_len = jnp.zeros((e_n,), dtype=jnp.int32)
        ep_ach = jnp.zeros((e_n, ach_dim), dtype=jnp.float32)

        def _ev_body(carry: Any, _t: Any) -> Any:
            o, st, act_m, ret, elen, ach, rk = carry
            rk, k_a, k_e = jax.random.split(rk, 3)
            logits, _ = _fwd(ev_params, o)
            a = jax.random.categorical(k_a, logits, axis=-1).astype(jnp.int32)
            no, nst, r, d, info = v_step(jax.random.split(k_e, e_n), st, a, env_params)
            no_f = no.reshape(e_n, obs_dim).astype(jnp.float32)
            pre_a = st.achievements.astype(jnp.float32)
            if isinstance(info, dict) and all(k in info for k in info_ach_keys):
                info_a = jnp.stack([info[k].astype(jnp.float32) for k in info_ach_keys], axis=-1) / 100.0
                term_a = jnp.maximum(pre_a, info_a)
            else:
                term_a = pre_a
            live_a = jnp.where(d[:, None], term_a, nst.achievements.astype(jnp.float32))
            ach2 = jnp.where(act_m[:, None], jnp.maximum(ach, live_a), ach)
            ret2 = ret + jnp.where(act_m, r.astype(jnp.float32), 0.0)
            elen2 = elen + act_m.astype(jnp.int32)
            act_m2 = act_m & (~d)
            return (no_f, nst, act_m2, ret2, elen2, ach2, rk), None

        (_, _, act_end, ret_end, len_end, ach_end, _), _ = jax.lax.scan(
            _ev_body, (eo, est, active, ep_ret, ep_len, ep_ach, ek), None, eval_steps
        )
        return ret_end, len_end, act_end, ach_end, jnp.mean(ach_end, axis=0)

    ev_ret, ev_len, ev_act, ev_ach, ev_ach_mean = jax.jit(_eval_unseen)(trained_params)
    ret_np = np.asarray(ev_ret, dtype=np.float32)
    len_np = np.asarray(ev_len, dtype=np.float32)
    act_np = np.asarray(ev_act, dtype=np.float32)
    ach_np = np.asarray(ev_ach, dtype=np.float32)
    ach_mean_np = np.asarray(ev_ach_mean, dtype=np.float32)

    ach_rates = {ach_names[i]: float(ach_mean_np[i]) for i in range(min(len(ach_names), len(ach_mean_np)))}
    ach_counts = ach_np.sum(axis=-1)
    n_ev = max(1, len(ret_np))

    result = PPOResult(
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
        mean_shaping_abs=float(np.asarray(all_met["shap_abs"]).mean()),
        shaping_clip_frac=float(np.asarray(all_met["clip_frac"]).mean()),
        mean_rnd_bonus=float(np.asarray(all_met["rnd_bonus"]).mean()),
        ach_se=float(ach_counts.std(ddof=0) / np.sqrt(n_ev)),
        ret_se=float(ret_np.std(ddof=0) / np.sqrt(n_ev)),
        n_seeds=1,
    )
    if return_params:
        host_params = {k: np.asarray(v) for k, v in trained_params.items()}
        return result, host_params
    return result


def train_ppo_multi(
    cfg: PPOConfig,
    *,
    seeds: tuple[int, ...],
    shaping_fn: ShapingFn | None = None,
    advantage_fn: AdvantageFn | None = None,
    loss_fn: LossFn | None = None,
    eval_seed_base: int = 999_001,
    return_best_params: bool = False,
) -> tuple[PPOResult, list[PPOResult], dict[str, np.ndarray] | None]:
    """Runs PPO across multiple training seeds sequentially and aggregates unbiased SE metrics."""
    if not seeds:
        seeds = (int(cfg.seed),)
    per_seed: list[PPOResult] = []
    best_p: dict[str, np.ndarray] | None = None
    best_ach = -1.0
    for i, sd in enumerate(seeds):
        sub_cfg = PPOConfig(
            env_name=cfg.env_name,
            num_envs=cfg.num_envs,
            rollout_len=cfg.rollout_len,
            num_updates=cfg.num_updates,
            update_epochs=cfg.update_epochs,
            num_minibatches=cfg.num_minibatches,
            hidden_dim=cfg.hidden_dim,
            separate_trunks=cfg.separate_trunks,
            activation=cfg.activation,
            lr=cfg.lr,
            gamma=cfg.gamma,
            gae_lambda=cfg.gae_lambda,
            clip_eps=cfg.clip_eps,
            vf_coef=cfg.vf_coef,
            ent_coef=cfg.ent_coef,
            max_grad_norm=cfg.max_grad_norm,
            shaping_coef=cfg.shaping_coef,
            shaping_anneal=cfg.shaping_anneal,
            rnd_coef=cfg.rnd_coef,
            rnd_dim=cfg.rnd_dim,
            eval_envs=cfg.eval_envs,
            eval_max_steps=cfg.eval_max_steps,
            seed=int(sd),
        )
        out = train_ppo(
            sub_cfg,
            shaping_fn=shaping_fn,
            advantage_fn=advantage_fn,
            loss_fn=loss_fn,
            eval_seed=int(eval_seed_base) + i * 10_000,
            return_params=return_best_params,
        )
        if return_best_params:
            assert isinstance(out, tuple)
            r, p = out
            if r.mean_achievements > best_ach:
                best_ach = r.mean_achievements
                best_p = p
        else:
            assert isinstance(out, PPOResult)
            r = out
        per_seed.append(r)

    n = len(per_seed)
    ach_vals = np.array([r.mean_achievements for r in per_seed], dtype=np.float64)
    ret_vals = np.array([r.mean_return for r in per_seed], dtype=np.float64)
    all_keys = sorted({k for r in per_seed for k in r.achievement_rates})
    agg_ach = {k: float(np.mean([r.achievement_rates.get(k, 0.0) for r in per_seed])) for k in all_keys}
    ach_se = float(ach_vals.std(ddof=1) / np.sqrt(n)) if n > 1 else per_seed[0].ach_se
    ret_se = float(ret_vals.std(ddof=1) / np.sqrt(n)) if n > 1 else per_seed[0].ret_se

    agg = PPOResult(
        mean_return=float(ret_vals.mean()),
        p90_return=float(np.mean([r.p90_return for r in per_seed])),
        mean_achievements=float(ach_vals.mean()),
        max_achievements=max(r.max_achievements for r in per_seed),
        mean_length=float(np.mean([r.mean_length for r in per_seed])),
        survival_rate=float(np.mean([r.survival_rate for r in per_seed])),
        total_env_steps=sum(r.total_env_steps for r in per_seed),
        steps_per_sec=float(np.mean([r.steps_per_sec for r in per_seed])),
        elapsed_secs=float(sum(r.elapsed_secs for r in per_seed)),
        last_pg_loss=float(np.mean([r.last_pg_loss for r in per_seed])),
        last_vf_loss=float(np.mean([r.last_vf_loss for r in per_seed])),
        last_entropy=float(np.mean([r.last_entropy for r in per_seed])),
        achievement_rates=agg_ach,
        mean_shaping_abs=float(np.mean([r.mean_shaping_abs for r in per_seed])),
        shaping_clip_frac=float(np.mean([r.shaping_clip_frac for r in per_seed])),
        mean_rnd_bonus=float(np.mean([r.mean_rnd_bonus for r in per_seed])),
        ach_se=ach_se,
        ret_se=ret_se,
        n_seeds=n,
    )
    return agg, per_seed, best_p
