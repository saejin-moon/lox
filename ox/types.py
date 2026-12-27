"""Core adapter-agnostic data structures for OX."""

from __future__ import annotations

import hashlib
import json
import struct
import zlib
from dataclasses import dataclass, field
from typing import Any

REPLAY_MAGIC = b"OXZ1"


def hash_policy(policy_code: str, skills: dict[str, str] | None = None) -> str:
    """Deterministic SHA-256 hex digest (16 chars) of a policy bundle."""
    h = hashlib.sha256()
    h.update((policy_code or "").encode("utf-8"))
    for name in sorted((skills or {}).keys()):
        h.update(b"\x00")
        h.update(name.encode("utf-8"))
        h.update(b"\x00")
        h.update((skills or {})[name].encode("utf-8"))
    return h.hexdigest()[:16]


def count_sloc(code: str) -> int:
    """Non-blank, non-comment Python source lines."""
    return sum(
        1
        for line in (code or "").splitlines()
        if line.strip() and not line.strip().startswith("#")
    )


def pack_offsets(offsets: list[int]) -> bytes:
    if not offsets:
        return b""
    return struct.pack(f"<{len(offsets)}I", *[int(x) for x in offsets])


def unpack_offsets(raw: bytes) -> list[int]:
    if not raw:
        return []
    n = len(raw) // 4
    if n == 0:
        return []
    return list(struct.unpack(f"<{n}I", raw[: n * 4]))


def compress_blob(raw: bytes) -> bytes:
    if not raw:
        return b""
    return REPLAY_MAGIC + zlib.compress(raw, level=3)


def decompress_blob(raw: bytes) -> bytes:
    if not raw:
        return b""
    if raw.startswith(REPLAY_MAGIC):
        return zlib.decompress(raw[len(REPLAY_MAGIC) :])
    return raw


@dataclass(frozen=True)
class PolicyBundle:
    """Immutable snapshot of a workspace policy and its `skills/*.py` modules."""

    policy_code: str
    skills: dict[str, str] = field(default_factory=dict)

    @property
    def policy_hash(self) -> str:
        return hash_policy(self.policy_code, self.skills)

    @property
    def total_sloc(self) -> int:
        return count_sloc(self.policy_code) + sum(
            count_sloc(src) for src in self.skills.values()
        )

    @property
    def total_loc(self) -> int:
        return len((self.policy_code or "").splitlines()) + sum(
            len((src or "").splitlines()) for src in self.skills.values()
        )


@dataclass(frozen=True)
class EpisodeRecord:
    """Lean outcome record for one episode (zero per-tick DB writes)."""

    run_id: str
    policy_hash: str
    seed: int
    depth: float
    score: float
    xp_level: int
    dungeons_seen: int
    steps: int
    turns: int
    terminal_reason: str
    end_state: dict[str, Any] = field(default_factory=dict)
    action_hist: dict[str, int] = field(default_factory=dict)
    exception_msg: str = ""
    collapse_step: int | None = None
    action_bytes: bytes = b""
    step_offsets: bytes = b""

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "policy_hash": self.policy_hash,
            "seed": self.seed,
            "depth": self.depth,
            "score": self.score,
            "xp_level": self.xp_level,
            "dungeons_seen": self.dungeons_seen,
            "steps": self.steps,
            "turns": self.turns,
            "terminal_reason": self.terminal_reason,
            "end_state": dict(self.end_state),
            "action_hist": dict(self.action_hist),
            "exception_msg": self.exception_msg,
            "collapse_step": self.collapse_step,
        }

    def end_state_json(self) -> str:
        return json.dumps(self.end_state)

    def action_hist_json(self) -> str:
        return json.dumps(self.action_hist)


@dataclass(frozen=True)
class VectorScore:
    """Domain-agnostic multi-axis score vector computed over a cohort of episodes."""

    mean_depth: float
    p90_depth: float
    mean_score: float
    mean_xp: float
    mean_dungeons: float
    stall_rate: float
    exception_rate: float
    total_sloc: int
    n_episodes: int

    @classmethod
    def from_episodes(
        cls, episodes: list[EpisodeRecord], *, total_sloc: int = 0
    ) -> VectorScore:
        if not episodes:
            return cls(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, int(total_sloc), 0)
        n = len(episodes)
        depths = sorted(float(e.depth) for e in episodes)
        p90_idx = min(n - 1, int(0.90 * (n - 1)))
        stalls = sum(1 for e in episodes if e.terminal_reason == "zero_turn_stall")
        excs = sum(1 for e in episodes if e.terminal_reason == "exception")
        return cls(
            mean_depth=sum(depths) / n,
            p90_depth=depths[p90_idx],
            mean_score=sum(float(e.score) for e in episodes) / n,
            mean_xp=sum(float(e.xp_level) for e in episodes) / n,
            mean_dungeons=sum(float(e.dungeons_seen) for e in episodes) / n,
            stall_rate=stalls / n,
            exception_rate=excs / n,
            total_sloc=int(total_sloc),
            n_episodes=n,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "mean_depth": round(self.mean_depth, 4),
            "p90_depth": round(self.p90_depth, 4),
            "mean_score": round(self.mean_score, 2),
            "mean_xp": round(self.mean_xp, 3),
            "mean_dungeons": round(self.mean_dungeons, 3),
            "stall_rate": round(self.stall_rate, 4),
            "exception_rate": round(self.exception_rate, 4),
            "total_sloc": self.total_sloc,
            "n_episodes": self.n_episodes,
        }
