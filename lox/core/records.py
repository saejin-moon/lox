"""
Lean Episode Records & Domain-Agnostic Telemetry Helpers ("Hard Code Nothing").
Stores O(1) per-run summaries + deterministic C replay byte payloads with zero `ticks` bloat.
"""

from __future__ import annotations

import hashlib
import math
import struct
import zlib
from collections import Counter
from dataclasses import dataclass, field
from typing import Any

_REPLAY_ZLIB_MAGIC = b"LOXZ"


def compress_replay_blob(raw: bytes | bytearray | memoryview | None) -> bytes:
    """Compresses raw replay blobs with a 4-byte magic prefix (empty input stays `b""`)."""
    if not raw:
        return b""
    buf = bytes(raw)
    if buf.startswith(_REPLAY_ZLIB_MAGIC):
        return buf
    return _REPLAY_ZLIB_MAGIC + zlib.compress(buf, level=6)


def decompress_replay_blob(blob: bytes | bytearray | memoryview | None) -> bytes:
    """Transparently decompresses `LOXZ`-prefixed replay blobs while staying compatible with legacy raw blobs."""
    if not blob:
        return b""
    buf = bytes(blob)
    if buf.startswith(_REPLAY_ZLIB_MAGIC):
        return zlib.decompress(buf[len(_REPLAY_ZLIB_MAGIC) :])
    return buf


def pack_step_offsets(offsets: list[int] | tuple[int, ...]) -> bytes:
    """Packs policy-step -> action_bytes offsets as little-endian uint32 bytes."""
    if not offsets:
        return b""
    return struct.pack(f"<{len(offsets)}I", *(max(0, int(x)) for x in offsets))


def unpack_step_offsets(raw: bytes | bytearray | memoryview | None) -> tuple[int, ...]:
    """Unpacks little-endian uint32 policy-step byte offsets (transparently handling compressed blobs)."""
    if not raw:
        return ()
    buf = decompress_replay_blob(raw)
    n = len(buf) // 4
    if n <= 0:
        return ()
    return struct.unpack(f"<{n}I", buf[: n * 4])


def compute_policy_hash(policy_code: str, skills: dict[str, str] | None = None) -> str:
    """Deterministic SHA-256 hex digest (first 16 chars) of a `(policy.py, skills/)` package."""
    h = hashlib.sha256()
    h.update((policy_code or "").encode("utf-8"))
    for k in sorted((skills or {}).keys()):
        h.update(b"\x00SKILL:")
        h.update(str(k).encode("utf-8"))
        h.update(b"\x00")
        h.update(str((skills or {})[k] or "").encode("utf-8"))
    return h.hexdigest()[:16]


def detect_entropy_collapse(
    action_seq: list[int] | list[str],
    state_hashes: list[int] | None = None,
    window: int = 40,
    entropy_threshold: float = 0.35,
    max_unique_states: int = 3,
) -> int | None:
    """
    Universal domain-agnostic stall/livelock detector.
    Returns the 1-indexed step of the first rolling window of length `window` where
    action Shannon entropy H(A) < `entropy_threshold` (bits) AND (when `state_hashes`
    is supplied) the window spans at most `max_unique_states` distinct states.
    """
    n = len(action_seq)
    w = max(4, int(window))
    if n < w:
        return None
    if state_hashes is not None and len(state_hashes) != n:
        state_hashes = None

    act_counts: Counter[Any] = Counter(action_seq[:w])
    st_counts: Counter[int] | None = (
        Counter(state_hashes[:w]) if state_hashes is not None else None
    )

    def _window_entropy(counts: Counter[Any]) -> float:
        ent = 0.0
        for c in counts.values():
            if c > 0:
                p = c / w
                ent -= p * math.log2(p)
        return ent

    if _window_entropy(act_counts) < entropy_threshold and (
        st_counts is None or len(st_counts) <= max_unique_states
    ):
        return w

    for i in range(w, n):
        old_a = action_seq[i - w]
        new_a = action_seq[i]
        act_counts[old_a] -= 1
        if act_counts[old_a] <= 0:
            del act_counts[old_a]
        act_counts[new_a] += 1

        if st_counts is not None and state_hashes is not None:
            old_s = state_hashes[i - w]
            new_s = state_hashes[i]
            st_counts[old_s] -= 1
            if st_counts[old_s] <= 0:
                del st_counts[old_s]
            st_counts[new_s] += 1

        if _window_entropy(act_counts) < entropy_threshold and (
            st_counts is None or len(st_counts) <= max_unique_states
        ):
            return i + 1

    return None


@dataclass(frozen=True)
class RunRecord:
    """
    Lean O(1) per-episode record replacing the per-tick `ticks` table.
    Full multi-step trajectory windows are reconstructed on demand in ~14ms
    from `(seed, action_bytes, step_byte_offsets)`.
    """

    run_id: str
    policy_hash: str
    seed: int
    primary_metric: float
    aux_metrics: dict[str, float] = field(default_factory=dict)
    steps: int = 0
    terminal_reason: str = "horizon"
    penultimate_state: dict[str, Any] = field(default_factory=dict)
    action_hist: dict[str, int] = field(default_factory=dict)
    fn_call_counts: dict[str, int] = field(default_factory=dict)
    entropy_collapse_step: int | None = None
    action_bytes: bytes = b""
    step_byte_offsets: bytes = b""

    def to_summary_dict(self) -> dict[str, Any]:
        """Compact JSON/Python-friendly view omitting binary replay payloads."""
        return {
            "run_id": self.run_id,
            "policy_hash": self.policy_hash,
            "seed": self.seed,
            "primary_metric": self.primary_metric,
            "aux_metrics": dict(self.aux_metrics),
            "steps": self.steps,
            "terminal_reason": self.terminal_reason,
            "penultimate_state": dict(self.penultimate_state),
            "action_hist": dict(self.action_hist),
            "fn_call_counts": dict(self.fn_call_counts),
            "entropy_collapse_step": self.entropy_collapse_step,
            "action_bytes_len": len(self.action_bytes),
            "step_offsets_count": len(self.step_byte_offsets) // 4,
        }


__all__ = [
    "RunRecord",
    "compress_replay_blob",
    "compute_policy_hash",
    "decompress_replay_blob",
    "detect_entropy_collapse",
    "pack_step_offsets",
    "unpack_step_offsets",
]
