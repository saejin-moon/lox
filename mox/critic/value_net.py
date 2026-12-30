"""Phase 2: Tiny JAX MLP Value Critic V_theta(s) trained via TD(0) on ReplayBuffer (GPU-fast, zero game rules)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class CriticMetrics:
    steps: int
    start_loss: float
    end_loss: float
    mean_pred: float
    std_pred: float


class JaxValueCritic:
    """Lightweight 2-layer MLP critic (`state_dim -> 64 -> 64 -> 1`) trained purely with JAX + optax."""

    def __init__(
        self,
        *,
        fields: tuple[str, ...],
        hidden_dim: int = 64,
        gamma: float = 0.97,
        lr: float = 3e-3,
        seed: int = 0,
    ) -> None:
        import jax
        import jax.numpy as jnp
        import optax

        self._jax = jax
        self._jnp = jnp
        self._optax = optax
        self.fields = fields
        self.state_dim = len(fields)
        self.hidden_dim = int(hidden_dim)
        self.gamma = float(gamma)
        self._mean = np.zeros((self.state_dim,), dtype=np.float32)
        self._std = np.ones((self.state_dim,), dtype=np.float32)

        rng = jax.random.PRNGKey(int(seed))
        k1, k2, k3 = jax.random.split(rng, 3)
        h = self.hidden_dim
        self.params: dict[str, Any] = {
            "w1": jax.random.normal(k1, (self.state_dim, h)) * np.sqrt(2.0 / max(1, self.state_dim)),
            "b1": jnp.zeros((h,)),
            "w2": jax.random.normal(k2, (h, h)) * np.sqrt(2.0 / max(1, h)),
            "b2": jnp.zeros((h,)),
            "w3": jax.random.normal(k3, (h, 1)) * 0.05,
            "b3": jnp.zeros((1,)),
        }
        self._opt = optax.adam(float(lr))
        self._opt_state = self._opt.init(self.params)

        def _forward(params: dict[str, Any], x: Any) -> Any:
            h1 = jnp.tanh(x @ params["w1"] + params["b1"])
            h2 = jnp.tanh(h1 @ params["w2"] + params["b2"])
            return (h2 @ params["w3"] + params["b3"]).squeeze(-1)

        self._forward = jax.jit(_forward)

        def _loss_fn(params: dict[str, Any], target_params: dict[str, Any], s: Any, ns: Any, r: Any, d: Any) -> Any:
            v = _forward(params, s)
            nv = jax.lax.stop_gradient(_forward(target_params, ns))
            tgt = r + self.gamma * nv * (1.0 - d)
            return jnp.mean((v - tgt) ** 2)

        def _train_step(params: dict[str, Any], target_params: dict[str, Any], opt_state: Any, s: Any, ns: Any, r: Any, d: Any) -> Any:
            loss, grads = jax.value_and_grad(_loss_fn)(params, target_params, s, ns, r, d)
            updates, new_opt_state = self._opt.update(grads, opt_state, params)
            new_params = optax.apply_updates(params, updates)
            # Polyak soft target update (tau=0.05) for stable TD(0)
            new_tgt = jax.tree_util.tree_map(lambda tp, p: 0.95 * tp + 0.05 * p, target_params, new_params)
            return new_params, new_tgt, new_opt_state, loss

        self._train_step = jax.jit(_train_step)
        self._target_params = jax.tree_util.tree_map(lambda x: x, self.params)
        self._host_params: tuple[np.ndarray, ...] | None = None
        self._sync_host_params()

    def _sync_host_params(self) -> None:
        self._host_params = tuple(
            np.asarray(self.params[k], dtype=np.float32) for k in ("w1", "b1", "w2", "b2", "w3", "b3")
        )

    def fit(
        self,
        *,
        states: np.ndarray,
        next_states: np.ndarray,
        rewards: np.ndarray,
        dones: np.ndarray,
        steps: int = 250,
        batch_size: int = 256,
        seed: int = 0,
    ) -> CriticMetrics:
        n = int(states.shape[0])
        if n < 16 or steps <= 0:
            return CriticMetrics(0, 0.0, 0.0, 0.0, 0.0)
        # Update running normalization cleanly from training buffer
        self._mean = states.mean(axis=0).astype(np.float32)
        self._std = np.maximum(1e-3, states.std(axis=0)).astype(np.float32)
        sn = ((states - self._mean) / self._std).astype(np.float32)
        nsn = ((next_states - self._mean) / self._std).astype(np.float32)
        rw = rewards.astype(np.float32)
        dn = dones.astype(np.float32)

        # Balance non-zero reward transitions (crucial for sparse Craftax achievements!)
        nz_idx = np.nonzero(np.abs(rw) > 1e-4)[0]
        rng = np.random.default_rng(int(seed))
        bs = min(int(batch_size), n)
        losses: list[float] = []
        jnp = self._jnp
        for _ in range(int(steps)):
            if len(nz_idx) >= 8:
                n_nz = min(len(nz_idx), bs // 4)
                i_nz = rng.choice(nz_idx, size=n_nz, replace=True)
                i_all = rng.integers(0, n, size=bs - n_nz)
                idx = np.concatenate([i_nz, i_all])
            else:
                idx = rng.integers(0, n, size=bs)
            self.params, self._target_params, self._opt_state, loss = self._train_step(
                self.params,
                self._target_params,
                self._opt_state,
                jnp.asarray(sn[idx]),
                jnp.asarray(nsn[idx]),
                jnp.asarray(rw[idx]),
                jnp.asarray(dn[idx]),
            )
            losses.append(float(loss))
        self._sync_host_params()
        sample_p = np.asarray(self._forward(self.params, jnp.asarray(sn[: min(512, n)])))
        return CriticMetrics(
            steps=int(steps),
            start_loss=float(losses[0]),
            end_loss=float(losses[-1]),
            mean_pred=float(sample_p.mean()),
            std_pred=float(sample_p.std()),
        )

    def predict_state(self, state: dict[str, float]) -> float:
        """Fast pure-NumPy single-state forward pass for `CausalPlanner` (zero JAX dispatch overhead!)."""
        assert self._host_params is not None
        w1, b1, w2, b2, w3, b3 = self._host_params
        x = np.fromiter((float(state.get(fn, 0.0)) for fn in self.fields), dtype=np.float32, count=self.state_dim)
        x = (x - self._mean) / self._std
        h1 = np.tanh(x @ w1 + b1)
        h2 = np.tanh(h1 @ w2 + b2)
        return float((h2 @ w3 + b3)[0])
