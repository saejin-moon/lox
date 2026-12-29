"""Core domain-agnostic data types for OX v2 (zero game heuristics)."""

from __future__ import annotations

import hashlib
import json
import math
import struct
import zlib
from collections import Counter
from dataclasses import dataclass, field
from typing import Any


def count_sloc(src: str) -> int:
    """Counts non-blank, non-comment Python lines."""
    n = 0
    for ln in str(src or "").splitlines():
        s = ln.strip()
        if s and not s.startswith("#"):
            n += 1
    return n


def compress_blob(data: bytes) -> bytes:
    if not data:
        return b""
    return zlib.compress(data, level=3)


def decompress_blob(data: bytes | bytearray | memoryview | None) -> bytes:
    if not data:
        return b""
    raw = bytes(data)
    try:
        return zlib.decompress(raw)
    except zlib.error:
        return raw


def pack_offsets(offsets: list[int]) -> bytes:
    if not offsets:
        return b""
    return struct.pack(f"<{len(offsets)}I", *(int(x) for x in offsets))


def unpack_offsets(blob: bytes | bytearray | memoryview | None) -> list[int]:
    if not blob:
        return []
    raw = bytes(blob)
    if len(raw) % 4 != 0:
        return []
    n = len(raw) // 4
    return list(struct.unpack(f"<{n}I", raw))


@dataclass(frozen=True)
class EventDelta:
    """Pure, zero-heuristic per-step state transition diff attached to every Obs."""

    turn_delta: int = 0
    pos_delta: tuple[int, int] = (0, 0)
    hp_delta: int = 0
    dlevel_delta: int = 0
    dnum_delta: int = 0
    inv_delta: int = 0
    new_msg: str = ""
    prompt_type: str = "none"
    prev_pos_terrain: str = ""

    @property
    def level_changed(self) -> bool:
        return self.dnum_delta != 0 or self.dlevel_delta != 0

    def to_compact(self) -> str:
        parts = [f"dt={self.turn_delta}", f"dp={self.pos_delta[0]},{self.pos_delta[1]}", f"dhp={self.hp_delta:+d}"]
        if self.dnum_delta or self.dlevel_delta:
            parts.append(f"dl={self.dnum_delta:+d}:{self.dlevel_delta:+d}")
        if self.inv_delta:
            parts.append(f"dinv={self.inv_delta:+d}")
        if self.prompt_type != "none":
            parts.append(f"p={self.prompt_type}")
        return " ".join(parts)


@dataclass
class SkillStats:
    """Per-Option telemetry collected automatically by OptionScheduler."""

    name: str
    activations: int = 0
    sum_turn_delta: int = 0
    sum_hp_delta: int = 0
    pos_moves: int = 0
    zero_turn_stalls: int = 0
    oscillations: int = 0
    overrides: int = 0

    def merge(self, other: SkillStats) -> None:
        self.activations += other.activations
        self.sum_turn_delta += other.sum_turn_delta
        self.sum_hp_delta += other.sum_hp_delta
        self.pos_moves += other.pos_moves
        self.zero_turn_stalls += other.zero_turn_stalls
        self.oscillations += other.oscillations
        self.overrides += other.overrides

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "activations": self.activations,
            "sum_turn_delta": self.sum_turn_delta,
            "sum_hp_delta": self.sum_hp_delta,
            "pos_moves": self.pos_moves,
            "zero_turn_stalls": self.zero_turn_stalls,
            "oscillations": self.oscillations,
            "overrides": self.overrides,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> SkillStats:
        def _i(k: str) -> int:
            v = d.get(k)
            return 0 if v is None else int(v)

        return cls(
            name=str(d.get("name") or "unknown"),
            activations=_i("activations"),
            sum_turn_delta=_i("sum_turn_delta"),
            sum_hp_delta=_i("sum_hp_delta"),
            pos_moves=_i("pos_moves"),
            zero_turn_stalls=_i("zero_turn_stalls"),
            oscillations=_i("oscillations"),
            overrides=_i("overrides"),
        )


@dataclass(frozen=True)
class SnapshotRecord:
    """Deterministic self-rollout state snapshot for fast inner-loop counterfactuals."""

    snap_id: str
    policy_hash: str
    generation: int
    seed: int
    step: int
    dnum: int
    dlevel: int
    depth: float
    hp_frac: float
    hunger_state: int
    reason: str
    action_bytes: bytes = b""
    step_offsets: bytes = b""


@dataclass(frozen=True)
class FactRecord:
    """Witness-gated environment fact discovered by OX (zero hardcoded game facts)."""

    fact_id: str
    text: str
    evidence_run_id: str
    evidence_step: int
    verified: bool
    created_gen: int


@dataclass(frozen=True)
class PolicyBundle:
    """Immutable snapshot of a workspace policy package (`policy.py` + `skills/*.py` + `params`)."""

    policy_code: str
    skills: dict[str, str] = field(default_factory=dict)
    params: dict[str, float | int] = field(default_factory=dict)

    @property
    def policy_hash(self) -> str:
        h = hashlib.blake2b(digest_size=8)
        h.update(self.policy_code.encode("utf-8"))
        for k in sorted(self.skills.keys()):
            h.update(b"\x00")
            h.update(k.encode("utf-8"))
            h.update(b"\x00")
            h.update(self.skills[k].encode("utf-8"))
        if self.params:
            h.update(b"\x00PARAMS\x00")
            h.update(json.dumps(self.params, sort_keys=True).encode("utf-8"))
        return h.hexdigest()

    @property
    def total_sloc(self) -> int:
        return count_sloc(self.policy_code) + sum(count_sloc(v) for v in self.skills.values())


@dataclass(frozen=True)
class EpisodeRecord:
    """Lean episode summary with optional compressed replay bytes and per-Option telemetry."""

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
    skill_stats: dict[str, dict[str, Any]] = field(default_factory=dict)
    osc_count: int = 0
    exception_msg: str = ""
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
            "end_state": self.end_state,
            "action_hist": self.action_hist,
            "skill_stats": self.skill_stats,
            "osc_count": self.osc_count,
            "exception_msg": self.exception_msg,
        }


def _percentile(vals: list[float], q: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = (len(s) - 1) * max(0.0, min(1.0, q))
    lo = int(math.floor(idx))
    hi = min(len(s) - 1, lo + 1)
    frac = idx - lo
    return s[lo] * (1.0 - frac) + s[hi] * frac


def action_entropy(hist: dict[str, int]) -> float:
    total = sum(int(v) for v in hist.values() if int(v) > 0)
    if total <= 0:
        return 0.0
    ent = 0.0
    for v in hist.values():
        c = int(v)
        if c > 0:
            p = c / float(total)
            ent -= p * math.log2(p)
    return ent


@dataclass(frozen=True)
class BehavioralDescriptor:
    """Domain-agnostic behavioral signature for true MAP-Elites diversity."""

    branch_coverage: float
    action_entropy: float
    xp_per_depth: float
    osc_rate: float
    sloc: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "branch_coverage": round(self.branch_coverage, 3),
            "action_entropy": round(self.action_entropy, 3),
            "xp_per_depth": round(self.xp_per_depth, 3),
            "osc_rate": round(self.osc_rate, 4),
            "sloc": self.sloc,
        }

    @classmethod
    def from_episodes(cls, eps: list[EpisodeRecord], *, sloc: int) -> BehavioralDescriptor:
        if not eps:
            return cls(0.0, 0.0, 0.0, 0.0, sloc)
        n = float(len(eps))
        agg: Counter[str] = Counter()
        tot_osc = 0
        tot_steps = 0
        for e in eps:
            for k, v in (e.action_hist or {}).items():
                agg[k] += int(v)
            tot_osc += int(e.osc_count)
            tot_steps += max(1, int(e.steps))
        mean_d = sum(float(e.depth) for e in eps) / n
        mean_xp = sum(float(e.xp_level) for e in eps) / n
        mean_br = sum(float(e.dungeons_seen) for e in eps) / n
        return cls(
            branch_coverage=mean_br,
            action_entropy=action_entropy(dict(agg)),
            xp_per_depth=mean_xp / max(1.0, mean_d),
            osc_rate=tot_osc / float(max(1, tot_steps)),
            sloc=sloc,
        )


@dataclass(frozen=True)
class VectorScore:
    """Fixed multi-axis objective summary (no LLM-authored reward scripts)."""

    mean_depth: float
    p90_depth: float
    mean_score: float
    mean_xp: float
    mean_dungeons: float
    stall_rate: float
    osc_rate: float
    exception_rate: float
    total_sloc: int
    n_episodes: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "mean_depth": round(self.mean_depth, 4),
            "p90_depth": round(self.p90_depth, 3),
            "mean_score": round(self.mean_score, 2),
            "mean_xp": round(self.mean_xp, 3),
            "mean_dungeons": round(self.mean_dungeons, 3),
            "stall_rate": round(self.stall_rate, 4),
            "osc_rate": round(self.osc_rate, 4),
            "exception_rate": round(self.exception_rate, 4),
            "total_sloc": self.total_sloc,
            "n_episodes": self.n_episodes,
        }

    @classmethod
    def from_episodes(cls, eps: list[EpisodeRecord], *, total_sloc: int) -> VectorScore:
        if not eps:
            return cls(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, total_sloc, 0)
        n = float(len(eps))
        depths = [float(e.depth) for e in eps]
        stalls = sum(1 for e in eps if e.terminal_reason == "zero_turn_stall")
        excs = sum(1 for e in eps if e.terminal_reason == "exception")
        tot_osc = sum(int(e.osc_count) for e in eps)
        tot_steps = sum(max(1, int(e.steps)) for e in eps)
        return cls(
            mean_depth=sum(depths) / n,
            p90_depth=_percentile(depths, 0.90),
            mean_score=sum(float(e.score) for e in eps) / n,
            mean_xp=sum(float(e.xp_level) for e in eps) / n,
            mean_dungeons=sum(float(e.dungeons_seen) for e in eps) / n,
            stall_rate=stalls / n,
            osc_rate=tot_osc / float(max(1, tot_steps)),
            exception_rate=excs / n,
            total_sloc=total_sloc,
            n_episodes=len(eps),
        )
