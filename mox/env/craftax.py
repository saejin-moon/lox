"""Pure vectorized JAX adapter for Craftax-Classic-Symbolic-v1 (zero game heuristics)."""

from __future__ import annotations

from typing import Any

import numpy as np

from mox.env.protocol import ActionSpec, ObsSchema, TransitionBatch

# Pure observation-tensor constants mirrored directly from craftax_classic.constants / renderer.
VIEW_H = 7
VIEW_W = 9
NUM_BLOCK_TYPES = 17
NUM_MOB_TYPES = 4
VIEW_FLAT_END = VIEW_H * VIEW_W * (NUM_BLOCK_TYPES + NUM_MOB_TYPES)  # 1323
INV_SLICE = slice(VIEW_FLAT_END, VIEW_FLAT_END + 12)
INTRINSICS_SLICE = slice(VIEW_FLAT_END + 12, VIEW_FLAT_END + 16)
DIR_SLICE = slice(VIEW_FLAT_END + 16, VIEW_FLAT_END + 20)
LIGHT_IDX = VIEW_FLAT_END + 20
SLEEP_IDX = VIEW_FLAT_END + 21

# Craftax-Classic direction index (one-hot at dir-1): 0=LEFT, 1=RIGHT, 2=UP, 3=DOWN
_DIR_DELTAS = ((0, -1), (0, 1), (-1, 0), (1, 0))

_INV_NAMES: tuple[str, ...] = (
    "wood",
    "stone",
    "coal",
    "iron",
    "diamond",
    "sapling",
    "wood_pickaxe",
    "stone_pickaxe",
    "iron_pickaxe",
    "wood_sword",
    "stone_sword",
    "iron_sword",
)
_INTRINSIC_NAMES: tuple[str, ...] = ("health", "food", "drink", "energy")
_SENSOR_NAMES: tuple[str, ...] = (
    "facing",
    "light_level",
    "is_sleeping",
    "front_block",
    "front_mob",
    "under_block",
    "adj_zombie",
    "adj_cow",
    "adj_skeleton",
    "adj_arrow",
    "adj_water",
    "adj_tree",
    "adj_stone",
    "adj_coal",
    "adj_iron",
    "adj_diamond",
    "adj_table",
    "adj_furnace",
    "adj_lava",
    "adj_ripe_plant",
    "vis_table",
    "vis_furnace",
    "vis_tree",
    "vis_stone",
    "vis_water",
    "vis_cow",
    "vis_zombie",
    "vis_skeleton",
    "vis_coal",
    "vis_iron",
    "vis_diamond",
    "vis_ripe_plant",
)
SCALAR_FIELDS: tuple[str, ...] = _INV_NAMES + _INTRINSIC_NAMES + _SENSOR_NAMES
FIELD_IDX: dict[str, int] = {k: i for i, k in enumerate(SCALAR_FIELDS)}


def decode_craftax_classic_obs(raw_obs: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Decodes batched `(N, 1345)` Craftax-Classic symbolic obs into `(states, blocks, mobs)`.

    Contains ZERO game rules/heuristics — pure structural decoding of the published tensor layout.
    """
    arr = np.asarray(raw_obs, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr[None, :]
    n = int(arr.shape[0])
    view_all = arr[:, :VIEW_FLAT_END].reshape(n, VIEW_H, VIEW_W, NUM_BLOCK_TYPES + NUM_MOB_TYPES)
    blocks = np.argmax(view_all[..., :NUM_BLOCK_TYPES], axis=-1).astype(np.uint8)
    mobs = (view_all[..., NUM_BLOCK_TYPES:] > 0.5).astype(np.uint8)

    cy, cx = VIEW_H // 2, VIEW_W // 2
    facing = np.argmax(arr[:, DIR_SLICE], axis=-1).astype(np.int32)
    # Vectorized facing tile lookup
    dy = np.array([d[0] for d in _DIR_DELTAS], dtype=np.int32)[facing]
    dx = np.array([d[1] for d in _DIR_DELTAS], dtype=np.int32)[facing]
    idx_n = np.arange(n, dtype=np.int32)
    fy = cy + dy
    fx = cx + dx
    front_block = blocks[idx_n, fy, fx].astype(np.float32)
    front_mob_vec = mobs[idx_n, fy, fx]  # (N, 4)
    # -1 if none, else 0..3 mob channel
    has_fm = front_mob_vec.any(axis=-1)
    front_mob = np.where(has_fm, np.argmax(front_mob_vec, axis=-1), -1).astype(np.float32)
    under_block = blocks[:, cy, cx].astype(np.float32)

    # Pure 4-neighbor adjacency counts (up/down/left/right around center)
    adj_b = np.stack(
        [blocks[:, cy - 1, cx], blocks[:, cy + 1, cx], blocks[:, cy, cx - 1], blocks[:, cy, cx + 1]],
        axis=-1,
    )
    adj_m = np.stack(
        [mobs[:, cy - 1, cx], mobs[:, cy + 1, cx], mobs[:, cy, cx - 1], mobs[:, cy, cx + 1]],
        axis=-2,
    )  # (N, 4, 4)

    inv = np.rint(arr[:, INV_SLICE] * 10.0).astype(np.float32)
    intr = np.rint(arr[:, INTRINSICS_SLICE] * 10.0).astype(np.float32)
    light = arr[:, LIGHT_IDX].astype(np.float32)
    sleep = arr[:, SLEEP_IDX].astype(np.float32)

    # BlockType enum values mirrored directly: WATER=3, STONE=4, TREE=5, COAL=8, IRON=9, DIAMOND=10,
    # CRAFTING_TABLE=11, FURNACE=12, LAVA=14, RIPE_PLANT=16
    def _adj_blk(bid: int) -> np.ndarray:
        return (adj_b == bid).sum(axis=-1).astype(np.float32)

    def _vis_blk(bid: int) -> np.ndarray:
        return (blocks == bid).sum(axis=(1, 2)).astype(np.float32)

    def _vis_mob(mid: int) -> np.ndarray:
        return mobs[..., mid].sum(axis=(1, 2)).astype(np.float32)

    sensors = np.stack(
        [
            facing.astype(np.float32),
            light,
            sleep,
            front_block,
            front_mob,
            under_block,
            adj_m[..., 0].sum(axis=-1).astype(np.float32),
            adj_m[..., 1].sum(axis=-1).astype(np.float32),
            adj_m[..., 2].sum(axis=-1).astype(np.float32),
            adj_m[..., 3].sum(axis=-1).astype(np.float32),
            _adj_blk(3),
            _adj_blk(5),
            _adj_blk(4),
            _adj_blk(8),
            _adj_blk(9),
            _adj_blk(10),
            _adj_blk(11),
            _adj_blk(12),
            _adj_blk(14),
            _adj_blk(16),
            _vis_blk(11),
            _vis_blk(12),
            _vis_blk(5),
            _vis_blk(4),
            _vis_blk(3),
            _vis_mob(1),
            _vis_mob(0),
            _vis_mob(2),
            _vis_blk(8),
            _vis_blk(9),
            _vis_blk(10),
            _vis_blk(16),
        ],
        axis=-1,
    )
    states = np.concatenate([inv, intr, sensors], axis=-1).astype(np.float32)
    return states, blocks, mobs


class CraftaxClassicAdapter:
    """Fast JAX-vmap adapter for `Craftax-Classic-Symbolic-v1` (GPU-ready on RTX 3080 Ti)."""

    def __init__(self, *, env_name: str = "Craftax-Classic-Symbolic-v1") -> None:
        import jax
        import jax.numpy as jnp
        from craftax.craftax_classic import constants as cc
        from craftax.craftax_env import make_craftax_env_from_name

        self._jax = jax
        self._jnp = jnp
        self.env_name = env_name
        self._env = make_craftax_env_from_name(env_name, auto_reset=True)
        self._params = self._env.default_params
        self._v_reset = jax.jit(jax.vmap(self._env.reset, in_axes=(0, None)))
        self._v_step = jax.jit(jax.vmap(self._env.step, in_axes=(0, 0, 0, None)))
        self._scan_cache: dict[tuple[int, int], Any] = {}

        acts = tuple(ActionSpec(int(a.value), str(a.name)) for a in cc.Action)
        blks = tuple(str(b.name) for b in cc.BlockType)
        achs = tuple(str(a.name) for a in cc.Achievement)
        self._schema = ObsSchema(
            env_name=env_name,
            scalar_fields=SCALAR_FIELDS,
            action_specs=acts,
            view_shape=(VIEW_H, VIEW_W),
            block_names=blks,
            mob_names=("ZOMBIE", "COW", "SKELETON", "ARROW"),
            achievement_names=achs,
            notes=(
                "facing: 0=LEFT(dx=-1), 1=RIGHT(dx=+1), 2=UP(dy=-1), 3=DOWN(dy=+1). "
                "front_mob=-1 means no mob directly ahead. Intrinsics/inventory are exact integer counts (0..9+)."
            ),
        )

    @property
    def schema(self) -> ObsSchema:
        return self._schema

    def _run_random_scan(self, *, num_envs: int, num_steps: int, seed: int) -> TransitionBatch:
        jax = self._jax
        jnp = self._jnp
        n_act = self._schema.num_actions
        env_step = self._v_step

        cache_key = (int(num_envs), int(num_steps))
        scan_fn = self._scan_cache.get(cache_key)
        if scan_fn is None:
            def _body(carry: Any, step_key: Any) -> Any:
                obs, state = carry
                ka, ke = jax.random.split(step_key)
                act = jax.random.randint(ka, (num_envs,), 0, n_act, dtype=jnp.int32)
                step_keys = jax.random.split(ke, num_envs)
                next_obs, next_state, reward, done, _info = env_step(step_keys, state, act, self._params)
                return (next_obs, next_state), (obs, act, next_obs, reward, done)

            scan_fn = jax.jit(lambda init_obs, init_st, keys: jax.lax.scan(_body, (init_obs, init_st), keys))
            self._scan_cache[cache_key] = scan_fn
        rng = jax.random.PRNGKey(int(seed))
        k_reset, k_scan = jax.random.split(rng)
        obs0, st0 = self._v_reset(jax.random.split(k_reset, num_envs), self._params)
        step_keys = jax.random.split(k_scan, int(num_steps))
        _final, (o_seq, a_seq, no_seq, r_seq, d_seq) = scan_fn(obs0, st0, step_keys)

        o_np = np.asarray(o_seq).reshape(-1, o_seq.shape[-1])
        no_np = np.asarray(no_seq).reshape(-1, no_seq.shape[-1])
        a_np = np.asarray(a_seq, dtype=np.int32).reshape(-1)
        r_np = np.asarray(r_seq, dtype=np.float32).reshape(-1)
        d_np = np.asarray(d_seq, dtype=bool).reshape(-1)

        s_np, v_np, m_np = decode_craftax_classic_obs(o_np)
        ns_np, nv_np, nm_np = decode_craftax_classic_obs(no_np)
        return TransitionBatch(
            states=s_np,
            next_states=ns_np,
            actions=a_np,
            rewards=r_np,
            dones=d_np,
            views=v_np,
            next_views=nv_np,
            mobs=m_np,
            next_mobs=nm_np,
        )

    def collect_transitions(
        self,
        *,
        num_envs: int,
        num_steps: int,
        seed: int,
        action_fn: Any | None = None,
    ) -> TransitionBatch:
        if action_fn is None:
            return self._run_random_scan(num_envs=num_envs, num_steps=num_steps, seed=seed)

        jax = self._jax
        jnp = self._jnp
        rng = jax.random.PRNGKey(int(seed))
        k_reset, k_loop = jax.random.split(rng)
        obs, state = self._v_reset(jax.random.split(k_reset, num_envs), self._params)

        s_list: list[np.ndarray] = []
        ns_list: list[np.ndarray] = []
        a_list: list[np.ndarray] = []
        r_list: list[np.ndarray] = []
        d_list: list[np.ndarray] = []
        v_list: list[np.ndarray] = []
        nv_list: list[np.ndarray] = []
        m_list: list[np.ndarray] = []
        nm_list: list[np.ndarray] = []

        obs_np = np.asarray(obs)
        cur_s, cur_v, cur_m = decode_craftax_classic_obs(obs_np)
        for _ in range(int(num_steps)):
            k_loop, k_env = jax.random.split(k_loop)
            actions_np = np.asarray(action_fn(cur_s, cur_v, cur_m), dtype=np.int32).reshape(num_envs)
            next_obs, state, reward, done, _info = self._v_step(
                jax.random.split(k_env, num_envs), state, jnp.asarray(actions_np), self._params
            )
            nxt_s, nxt_v, nxt_m = decode_craftax_classic_obs(np.asarray(next_obs))
            s_list.append(cur_s)
            ns_list.append(nxt_s)
            a_list.append(actions_np)
            r_list.append(np.asarray(reward, dtype=np.float32))
            d_list.append(np.asarray(done, dtype=bool))
            v_list.append(cur_v)
            nv_list.append(nxt_v)
            m_list.append(cur_m)
            nm_list.append(nxt_m)
            cur_s, cur_v, cur_m = nxt_s, nxt_v, nxt_m

        return TransitionBatch(
            states=np.concatenate(s_list, axis=0),
            next_states=np.concatenate(ns_list, axis=0),
            actions=np.concatenate(a_list, axis=0),
            rewards=np.concatenate(r_list, axis=0),
            dones=np.concatenate(d_list, axis=0),
            views=np.concatenate(v_list, axis=0),
            next_views=np.concatenate(nv_list, axis=0),
            mobs=np.concatenate(m_list, axis=0),
            next_mobs=np.concatenate(nm_list, axis=0),
        )

    def evaluate_policy(
        self,
        *,
        step_fn: Any,
        num_envs: int,
        max_steps: int,
        seed: int,
    ) -> dict[str, Any]:
        """Runs paired unseen-seed evaluation returning return, Craftax score, and per-achievement rates."""
        jax = self._jax
        jnp = self._jnp
        rng = jax.random.PRNGKey(int(seed))
        k_reset, k_loop = jax.random.split(rng)
        obs, state = self._v_reset(jax.random.split(k_reset, num_envs), self._params)

        active = np.ones(num_envs, dtype=bool)
        ep_return = np.zeros(num_envs, dtype=np.float32)
        ep_len = np.zeros(num_envs, dtype=np.int32)
        ep_ach = np.zeros((num_envs, len(self._schema.achievement_names)), dtype=np.float32)
        act_counts = np.zeros(self._schema.num_actions, dtype=np.int64)

        cur_s, cur_v, cur_m = decode_craftax_classic_obs(np.asarray(obs))
        for _ in range(int(max_steps)):
            if not active.any():
                break
            k_loop, k_env = jax.random.split(k_loop)
            actions_np = np.asarray(step_fn(cur_s, cur_v, cur_m), dtype=np.int32).reshape(num_envs)
            actions_np = np.clip(actions_np, 0, self._schema.num_actions - 1)
            for a_id in actions_np[active].tolist():
                act_counts[int(a_id)] += 1
            next_obs, state, reward, done, info = self._v_step(
                jax.random.split(k_env, num_envs), state, jnp.asarray(actions_np), self._params
            )
            r_np = np.asarray(reward, dtype=np.float32)
            d_np = np.asarray(done, dtype=bool)
            ep_return += np.where(active, r_np, 0.0)
            ep_len += active.astype(np.int32)
            # Capture achievements on finishing step (auto_reset clears state.achievements after done!)
            # Note: Craftax emits info["Achievements/*"] scaled 0..100, while state.achievements is 0..1.
            for ai, aname in enumerate(self._schema.achievement_names):
                key = f"Achievements/{aname.lower()}"
                if key in info:
                    vals = np.asarray(info[key], dtype=np.float32)
                    if float(vals.max()) > 1.0:
                        vals = vals / 100.0
                    ep_ach[:, ai] = np.where(active & d_np, vals, ep_ach[:, ai])
            # Also record live achievements for episodes that reach max_steps without dying
            live_ach = np.asarray(state.achievements, dtype=np.float32)
            still = active & (~d_np)
            ep_ach = np.where(still[:, None], np.maximum(ep_ach, live_ach), ep_ach)
            active &= ~d_np
            cur_s, cur_v, cur_m = decode_craftax_classic_obs(np.asarray(next_obs))

        ach_rates = {
            aname: float(ep_ach[:, ai].mean())
            for ai, aname in enumerate(self._schema.achievement_names)
        }
        ach_count = ep_ach.sum(axis=-1)
        tot_acts = max(1, int(act_counts.sum()))
        act_shares = {
            self._schema.action_name(i): float(act_counts[i]) / float(tot_acts)
            for i in range(self._schema.num_actions)
            if act_counts[i] > 0
        }
        return {
            "n_envs": int(num_envs),
            "mean_return": float(ep_return.mean()),
            "p90_return": float(np.percentile(ep_return, 90)),
            "mean_achievements": float(ach_count.mean()),
            "max_achievements": int(ach_count.max()),
            "mean_length": float(ep_len.mean()),
            "survival_rate": float(active.mean()),
            "achievement_rates": ach_rates,
            "action_shares": dict(sorted(act_shares.items(), key=lambda kv: -kv[1])),
            "ep_returns": ep_return.tolist(),
        }
