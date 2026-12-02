"""
Adapter-Agnostic Frontier Checkpoint Data Structures for LOX v2 ("Hard Code Nothing").
Lives in `lox/core/` to remain strictly dependency-free below `lox/env/` and `lox/engine/`.
Uses stdlib `zlib` for compact deterministic blob storage.
"""

from __future__ import annotations

import zlib
from dataclasses import dataclass
from typing import Literal

CheckpointSource = Literal["self", "reference"]
PayloadKind = Literal["byte_prefix", "action_prefix", "state_snapshot"]


def compress_blob(raw: bytes) -> bytes:
    """Compresses raw action bytes / serialized state snapshot using stdlib zlib."""
    return zlib.compress(bytes(raw), level=6)


def decompress_blob(blob: bytes) -> bytes:
    """Decompresses a zlib-compressed checkpoint payload blob."""
    if not blob:
        return b""
    return zlib.decompress(bytes(blob))


@dataclass(frozen=True)
class CheckpointPayload:
    """Opaque adapter-owned checkpoint payload for deterministic state restoration."""

    kind: PayloadKind
    env_id: str  # e.g., "nethack:val-hum-law-fem", "nethack:random", "craftax"
    options_fingerprint: str  # SHA-256 of env options + role + engine version
    seed: int | None
    step_idx: int
    byte_offset: int | None  # Exact stop_at_byte_idx for byte-level C replay
    blob: bytes  # zlib-compressed action_bytes prefix OR native simulator snapshot
    # Trailing step byte offsets ending at `step_idx` (for exact multi-byte warm-up rewind)
    warmup_byte_offsets: tuple[int, ...] = ()


@dataclass(frozen=True)
class FrontierCheckpoint:
    """Verified, domain-agnostic frontier checkpoint stored in DuckDB `frontier_checkpoints`."""

    ckpt_id: str
    source: (
        CheckpointSource  # "self" (LOX runs) | "reference" (verified replayable bank)
    )
    source_label: (
        str  # policy_hash for "self", e.g. "autoascend"/"ref_v1" for "reference"
    )
    source_run_id: str
    payload: CheckpointPayload
    primary_metric_at_ckpt: float
    step_idx: int
    novelty_key: str
    hazard_cluster_id: str | None
    created_gen: int
    replay_verified: bool


__all__ = [
    "CheckpointPayload",
    "CheckpointSource",
    "FrontierCheckpoint",
    "PayloadKind",
    "compress_blob",
    "decompress_blob",
]
