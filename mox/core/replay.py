"""Compact CPU/RAM transition replay buffer with train/holdout split & surprise sampling."""

from __future__ import annotations

import numpy as np

from mox.env.protocol import TransitionBatch


class ReplayBuffer:
    """Stores transitions strictly in CPU RAM (preserves GPU VRAM for JAX JIT & critics)."""

    def __init__(self, *, max_size: int = 200_000, state_dim: int) -> None:
        self.max_size = max(1_000, int(max_size))
        self.state_dim = int(state_dim)
        self.states = np.zeros((self.max_size, self.state_dim), dtype=np.float32)
        self.next_states = np.zeros((self.max_size, self.state_dim), dtype=np.float32)
        self.actions = np.zeros((self.max_size,), dtype=np.int32)
        self.rewards = np.zeros((self.max_size,), dtype=np.float32)
        self.dones = np.zeros((self.max_size,), dtype=bool)
        self.surprise = np.zeros((self.max_size,), dtype=np.float32)
        self._ptr = 0
        self._size = 0

    def __len__(self) -> int:
        return self._size

    def add(self, batch: TransitionBatch) -> int:
        """Appends non-terminal transitions (ignores auto-reset jumps where `done=True` for dynamics)."""
        keep = ~batch.dones
        n = int(keep.sum())
        if n == 0:
            return 0
        s = batch.states[keep]
        ns = batch.next_states[keep]
        a = batch.actions[keep]
        r = batch.rewards[keep]
        d = batch.dones[keep]
        if n >= self.max_size:
            s, ns, a, r, d = s[-self.max_size :], ns[-self.max_size :], a[-self.max_size :], r[-self.max_size :], d[-self.max_size :]
            n = self.max_size
        end = self._ptr + n
        if end <= self.max_size:
            sl = slice(self._ptr, end)
            self.states[sl] = s
            self.next_states[sl] = ns
            self.actions[sl] = a
            self.rewards[sl] = r
            self.dones[sl] = d
            self.surprise[sl] = 0.0
        else:
            first = self.max_size - self._ptr
            second = n - first
            self.states[self._ptr :] = s[:first]
            self.next_states[self._ptr :] = ns[:first]
            self.actions[self._ptr :] = a[:first]
            self.rewards[self._ptr :] = r[:first]
            self.dones[self._ptr :] = d[:first]
            self.surprise[self._ptr :] = 0.0
            self.states[:second] = s[first:]
            self.next_states[:second] = ns[first:]
            self.actions[:second] = a[first:]
            self.rewards[:second] = r[first:]
            self.dones[:second] = d[first:]
            self.surprise[:second] = 0.0
        self._ptr = end % self.max_size
        self._size = min(self.max_size, self._size + n)
        return n

    def split_indices(
        self,
        *,
        holdout_frac: float = 0.25,
        seed: int = 0,
        max_train: int = 16_000,
        max_holdout: int = 8_000,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Deterministic disjoint train/holdout split (zero leakage during expert grading)."""
        if self._size < 4:
            idx = np.arange(self._size, dtype=np.int32)
            return idx, idx
        rng = np.random.default_rng(int(seed))
        perm = rng.permutation(self._size).astype(np.int32)
        n_ho = max(1, min(int(max_holdout), int(self._size * float(holdout_frac))))
        ho = perm[:n_ho]
        tr = perm[n_ho : n_ho + int(max_train)]
        if len(tr) == 0:
            tr = ho
        return tr, ho

    def slice(self, indices: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        return (
            self.states[indices],
            self.next_states[indices],
            self.actions[indices],
            self.rewards[indices],
        )

    def event_balanced_indices(
        self,
        indices: np.ndarray,
        *,
        field_indices: list[int] | None = None,
        limit: int = 4_000,
        seed: int = 0,
    ) -> np.ndarray:
        """Balances non-zero delta events with unchanged transitions for sharp sparse-mechanic grading."""
        if len(indices) == 0:
            return indices
        deltas = self.next_states[indices] - self.states[indices]
        if field_indices:
            deltas = deltas[:, field_indices]
        changed = np.abs(deltas).sum(axis=-1) > 1e-4
        pos = indices[changed]
        neg = indices[~changed]
        rng = np.random.default_rng(int(seed))
        half = max(1, int(limit) // 2)
        if len(pos) > half:
            pos = rng.choice(pos, size=half, replace=False)
        n_neg = min(len(neg), max(half, int(limit) - len(pos)))
        if len(neg) > n_neg:
            neg = rng.choice(neg, size=n_neg, replace=False)
        return np.concatenate([pos, neg]).astype(np.int32)
