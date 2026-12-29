"""Configuration, result types, seed helpers, and candidate ranking for OX loop."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Any

from ox.gate import GateVerdict
from ox.types import EpisodeRecord, PolicyBundle, VectorScore


@dataclass(frozen=True)
class Hypothesis:
    mode: str
    parent_slot: str
    target_module: str
    snapshot_ids: list[str]
    brief: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "parent_slot": self.parent_slot,
            "target_module": self.target_module,
            "snapshot_ids": self.snapshot_ids,
            "brief": self.brief,
        }


@dataclass(frozen=True)
class BranchResult:
    branch_idx: int
    hyp: Hypothesis
    parent_slot: str
    bundle: PolicyBundle | None
    notes: str
    turns: int


@dataclass(frozen=True)
class OxConfig:
    workspace_dir: str = "data/ox_workspace"
    db_path: str = "data/ox.duckdb"
    role: str = "val-hum-law-fem"
    workers: int = 6
    max_steps: int = 10_000
    dev_max_steps: int = 3_000
    dev_seeds_n: int = 24
    gate_mode: str = "llm"  # "llm" = model decides from raw metrics (no auto gate); "strict" = statistical gate
    judge_n: int = 64
    screen_n: int = 32
    confirm_n: int = 192
    bench_seeds_n: int = 128
    alpha: float = 0.10
    fan_out: int = 2
    architect_turns: int = 2
    builder_turns: int = 10
    rebuild_turns: int = 16
    rebuild_patience: int = 4
    rebuild_margin: float = 0.15
    tune_evals: int = 12
    tune_interval: int = 6
    tune_min_depth: float = 1.25
    distill_interval: int = 6
    distill_sloc_trigger: int = 850
    distill_min_cut: float = 0.15
    distill_margin: float = 0.20
    smoke_steps: int = 200


@dataclass(frozen=True)
class GenResult:
    gen_idx: int
    mode: str
    parent_slot: str
    promoted: bool
    niches_updated: list[str]
    trunk_depth: float
    bench_depth: float | None
    gate: GateVerdict | None
    tuned: bool
    elapsed_secs: float
    cost_usd: float
    branches_tested: int = 0
    hypotheses: list[dict[str, Any]] = field(default_factory=list)


def _dev_seeds(gen_idx: int, n: int) -> list[int]:
    base = 200_000 + int(gen_idx) * 1_000
    return [base + i for i in range(max(1, int(n)))]


def _gate_seed_start(gen_idx: int, offset: int = 0) -> int:
    return 20_000_000 + int(gen_idx) * 100_000 + int(offset)


def _bench_seeds(n: int) -> list[int]:
    return [900_000 + i for i in range(max(0, int(n)))]


def _action_summary(episodes: list[EpisodeRecord], *, top_k: int = 8) -> str:
    agg: Counter[str] = Counter()
    for e in episodes:
        agg.update(e.action_hist or {})
    tot = sum(agg.values()) or 1
    return ", ".join(f"{k}:{v / tot:.0%}" for k, v in agg.most_common(top_k))


def _candidate_rank(
    vec: VectorScore,
    *,
    mode: str,
    trunk_depth: float,
    trunk_stall: float,
    distill_margin: float,
) -> tuple[bool, tuple[int, float, float, float]]:
    if mode == "DISTILL":
        meets = (
            vec.exception_rate == 0.0
            and vec.stall_rate <= trunk_stall + 0.05 + 1e-9
            and vec.mean_depth >= trunk_depth - distill_margin
        )
        return meets, (1 if meets else 0, -float(vec.total_sloc), round(vec.mean_depth, 6), vec.mean_xp)
    ok = vec.exception_rate == 0.0
    stall_safe = vec.stall_rate <= trunk_stall + 0.05 + 1e-9
    tier = 2 if (ok and stall_safe) else (1 if ok else 0)
    return ok, (tier, round(vec.mean_depth, 6), round(vec.mean_dungeons, 4), vec.mean_score)
