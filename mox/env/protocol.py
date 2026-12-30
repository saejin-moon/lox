"""Domain-agnostic environment protocol for MOX (portable across Craftax, StS, BALROG, NetHack)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol

import numpy as np


@dataclass(frozen=True)
class ActionSpec:
    id: int
    name: str


@dataclass(frozen=True)
class ObsSchema:
    env_name: str
    scalar_fields: tuple[str, ...]
    action_specs: tuple[ActionSpec, ...]
    view_shape: tuple[int, int]
    block_names: tuple[str, ...] = ()
    mob_names: tuple[str, ...] = ()
    achievement_names: tuple[str, ...] = ()
    notes: str = ""

    @property
    def num_actions(self) -> int:
        return len(self.action_specs)

    def action_name(self, action_id: int) -> str:
        if 0 <= action_id < len(self.action_specs):
            return self.action_specs[action_id].name
        return f"ACT_{action_id}"

    def to_markdown(self) -> str:
        acts = ", ".join(f"{a.id}={a.name}" for a in self.action_specs)
        lines = [
            f"### Env Schema: `{self.env_name}`",
            f"- **Actions ({len(self.action_specs)})**: {acts}",
            f"- **Scalar state fields ({len(self.scalar_fields)})**: {', '.join(self.scalar_fields)}",
            f"- **Local view shape**: `{self.view_shape}` (player at center `({self.view_shape[0]//2}, {self.view_shape[1]//2})`)",
        ]
        if self.block_names:
            lines.append(f"- **Block IDs**: {', '.join(f'{i}={n}' for i, n in enumerate(self.block_names))}")
        if self.mob_names:
            lines.append(f"- **Mob channels**: {', '.join(f'{i}={n}' for i, n in enumerate(self.mob_names))}")
        if self.achievement_names:
            lines.append(f"- **Achievements ({len(self.achievement_names)})**: {', '.join(self.achievement_names)}")
        if self.notes:
            lines.append(f"- **Notes**: {self.notes}")
        return "\n".join(lines)


@dataclass
class TransitionBatch:
    """Compact NumPy transition batch stored on CPU/RAM (zero VRAM bloat)."""

    states: np.ndarray        # (N, F) float32
    next_states: np.ndarray   # (N, F) float32
    actions: np.ndarray       # (N,) int32
    rewards: np.ndarray       # (N,) float32
    dones: np.ndarray         # (N,) bool
    views: np.ndarray | None = None        # (N, H, W) uint8
    next_views: np.ndarray | None = None   # (N, H, W) uint8
    mobs: np.ndarray | None = None         # (N, H, W, M) uint8
    next_mobs: np.ndarray | None = None    # (N, H, W, M) uint8
    episode_meta: dict[str, Any] = field(default_factory=dict)

    def __len__(self) -> int:
        return int(self.states.shape[0])


class BatchedEnvAdapter(Protocol):
    """Domain-agnostic batched simulator interface."""

    @property
    def schema(self) -> ObsSchema: ...

    def collect_transitions(
        self,
        *,
        num_envs: int,
        num_steps: int,
        seed: int,
        action_fn: Any | None = None,
    ) -> TransitionBatch: ...

    def evaluate_policy(
        self,
        *,
        step_fn: Any,
        num_envs: int,
        max_steps: int,
        seed: int,
    ) -> dict[str, Any]: ...
