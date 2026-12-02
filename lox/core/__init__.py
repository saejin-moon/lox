"""Core v2 data structures: lean episode records and adapter-agnostic checkpoints."""

from __future__ import annotations

from lox.core.checkpoints import (
    CheckpointPayload,
    CheckpointSource,
    FrontierCheckpoint,
    PayloadKind,
    compress_blob,
    decompress_blob,
)
from lox.core.records import (
    RunRecord,
    compute_policy_hash,
    detect_entropy_collapse,
    pack_step_offsets,
    unpack_step_offsets,
)

__all__ = [
    "CheckpointPayload",
    "CheckpointSource",
    "FrontierCheckpoint",
    "PayloadKind",
    "RunRecord",
    "compress_blob",
    "compute_policy_hash",
    "decompress_blob",
    "detect_entropy_collapse",
    "pack_step_offsets",
    "unpack_step_offsets",
]
