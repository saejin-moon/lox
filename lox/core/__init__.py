"""Core typed domain contracts and invariant checks for LOX."""

from lox.core.contracts import (
    KNOWN_EPISODE_KEYS,
    BatchEvaluation,
    CandidatePackage,
    EpisodeRun,
    assert_baseline_invariants,
    normalize_episode_run,
    split_full_and_shard_runs,
)
from lox.core.records import (
    RunRecord,
    compute_policy_hash,
    detect_entropy_collapse,
    pack_step_offsets,
    unpack_step_offsets,
)

__all__ = [
    "KNOWN_EPISODE_KEYS",
    "BatchEvaluation",
    "CandidatePackage",
    "EpisodeRun",
    "RunRecord",
    "assert_baseline_invariants",
    "compute_policy_hash",
    "detect_entropy_collapse",
    "normalize_episode_run",
    "pack_step_offsets",
    "split_full_and_shard_runs",
    "unpack_step_offsets",
]
