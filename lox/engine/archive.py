"""
Parallel Tempering Archive for LOX ("Hard Code Nothing").

Maintains two coupled temperatures plus a compact diverse frontier so multi-generation
coupled rewrites can cross non-monotonic valleys without corrupting the main trunk:
- `cold_trunk`: Best outer-gate validated policy (updated ONLY on E-value `PROMOTE`).
- `hot_replica`: Structural exploration branch initialized from `cold_trunk`; allowed
  to drop up to `-50%` on `primary_metric` across inner steps / generations while
  rewriting coupled architecture.
- `frontier_archive` (size M = 5): Diverse policies spanning highest primary metric,
  lowest LOC, and deepest tail p95 primary.
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np

from lox.core.records import RunRecord, compute_policy_hash
from lox.db.schema import DEFAULT_DB_PATH, connect_db, init_db
from lox.engine.evalue_gate import EValueVerdict, PolicySnapshot

_LOG = logging.getLogger(__name__)
TrackKind = Literal["COLD", "HOT"]


@dataclass(frozen=True)
class ArchivedPolicy:
    """Immutable archived policy snapshot with domain-agnostic summary observables."""

    policy_hash: str
    policy_code: str
    skills: dict[str, str] = field(default_factory=dict)
    primary_metric: float = 0.0
    p95_primary: float = 0.0
    total_loc: int = 0
    generation: int = 0
    track: str = "COLD"
    label: str = ""
    updated_at: float = 0.0

    def to_snapshot(self) -> PolicySnapshot:
        return PolicySnapshot(policy_code=self.policy_code, skills=dict(self.skills))

    @classmethod
    def from_snapshot(
        cls,
        snap: PolicySnapshot,
        *,
        primary_metric: float = 0.0,
        p95_primary: float = 0.0,
        generation: int = 0,
        track: str = "COLD",
        label: str = "",
    ) -> ArchivedPolicy:
        return cls(
            policy_hash=compute_policy_hash(snap.policy_code, snap.skills),
            policy_code=snap.policy_code,
            skills=dict(snap.skills),
            primary_metric=float(primary_metric),
            p95_primary=float(p95_primary),
            total_loc=int(snap.total_loc),
            generation=int(generation),
            track=str(track),
            label=str(label),
            updated_at=time.time(),
        )


def _compute_p95(runs: list[RunRecord], fallback: float) -> float:
    if not runs:
        return float(fallback)
    vals = [float(r.primary_metric) for r in runs]
    return float(np.percentile(vals, 95))


class TemperingArchive:
    """
    DuckDB-persisted Parallel Tempering Archive (`cold_trunk`, `hot_replica`,
    and diverse `frontier_archive` of size `max_frontier = 5`).
    """

    def __init__(
        self,
        initial_policy: PolicySnapshot,
        *,
        db_path: str = DEFAULT_DB_PATH,
        max_frontier: int = 5,
        initial_primary: float = 0.0,
        initial_p95: float = 0.0,
        load_existing: bool = True,
    ) -> None:
        self.db_path = db_path
        self.max_frontier = max(3, int(max_frontier))
        con = init_db(self.db_path)
        con.close()

        seed_entry = ArchivedPolicy.from_snapshot(
            initial_policy,
            primary_metric=initial_primary,
            p95_primary=initial_p95,
            generation=0,
            track="COLD",
            label="init_cold_trunk",
        )
        self.cold_trunk: ArchivedPolicy = seed_entry
        self.hot_replica: ArchivedPolicy = ArchivedPolicy.from_snapshot(
            initial_policy,
            primary_metric=initial_primary,
            p95_primary=initial_p95,
            generation=0,
            track="HOT",
            label="init_hot_replica",
        )
        self.frontier_archive: list[ArchivedPolicy] = [seed_entry]
        self.gens_since_promotion: int = 0
        self.promotions_since_purify: int = 0

        if load_existing:
            loaded = self.load_from_db()
            if not loaded:
                self.persist()
        else:
            self.persist()

    def get_parent(self, track: TrackKind) -> ArchivedPolicy:
        if track == "HOT":
            # When HOT has stalled repeatedly, alternate onto the strongest distinct
            # diverse frontier exemplar so frontier_archive actively seeds exploration.
            if (
                self.gens_since_promotion >= 4
                and (self.gens_since_promotion % 2 == 0)
                and self.frontier_archive
            ):
                excluded = {
                    self.cold_trunk.policy_hash,
                    self.hot_replica.policy_hash,
                }
                min_frontier_primary = 0.75 * max(
                    1.0, float(self.cold_trunk.primary_metric)
                )
                candidates = [
                    e
                    for e in self.frontier_archive
                    if e.policy_hash not in excluded
                    and e.generation > 0
                    and float(e.primary_metric) >= min_frontier_primary
                ]
                if candidates:
                    return max(
                        candidates,
                        key=lambda e: (e.p95_primary, e.primary_metric, -e.total_loc),
                    )
            return self.hot_replica
        return self.cold_trunk

    def format_summary(self) -> str:
        """Compact summary of cold_trunk, hot_replica, and diverse frontier slots."""
        lines = [
            f"- cold_trunk: hash=`{self.cold_trunk.policy_hash[:10]}` primary={self.cold_trunk.primary_metric:.3f} "
            f"(p95={self.cold_trunk.p95_primary:.2f}) loc={self.cold_trunk.total_loc} "
            f"promoted_gen={self.cold_trunk.generation} stall={self.gens_since_promotion} "
            f"proms_since_purify={self.promotions_since_purify}",
            f"- hot_replica: hash=`{self.hot_replica.policy_hash[:10]}` primary={self.hot_replica.primary_metric:.3f} "
            f"(p95={self.hot_replica.p95_primary:.2f}) loc={self.hot_replica.total_loc}",
        ]
        if self.frontier_archive:
            f_parts = [
                f"{e.policy_hash[:8]}(p={e.primary_metric:.2f},p95={e.p95_primary:.1f},loc={e.total_loc})"
                for e in self.frontier_archive[:5]
            ]
            lines.append("- frontier: " + ", ".join(f_parts))
        return "\n".join(lines)

    def update_cold_baseline(
        self, runs: list[RunRecord], generation: int | None = None
    ) -> None:
        """Refreshes `cold_trunk`'s observed baseline primary/p95 without replacing its code or promoted generation."""
        _ = generation
        if not runs:
            return
        mean_p = float(np.mean([r.primary_metric for r in runs]))
        p95_p = _compute_p95(runs, mean_p)
        self.cold_trunk = ArchivedPolicy(
            policy_hash=self.cold_trunk.policy_hash,
            policy_code=self.cold_trunk.policy_code,
            skills=dict(self.cold_trunk.skills),
            primary_metric=mean_p,
            p95_primary=p95_p,
            total_loc=self.cold_trunk.total_loc,
            generation=self.cold_trunk.generation,
            track="COLD",
            label=self.cold_trunk.label,
            updated_at=time.time(),
        )
        if self.hot_replica.policy_hash == self.cold_trunk.policy_hash:
            self.hot_replica = ArchivedPolicy(
                policy_hash=self.hot_replica.policy_hash,
                policy_code=self.hot_replica.policy_code,
                skills=dict(self.hot_replica.skills),
                primary_metric=mean_p,
                p95_primary=p95_p,
                total_loc=self.hot_replica.total_loc,
                generation=self.hot_replica.generation,
                track="HOT",
                label=self.hot_replica.label,
                updated_at=time.time(),
            )
        self.persist()

    def promote_to_cold_trunk(
        self,
        policy: PolicySnapshot,
        verdict: EValueVerdict,
        generation: int = 0,
        mode: str = "CAPABILITY",
    ) -> ArchivedPolicy:
        """Promotes an outer-gate winner to `cold_trunk`, re-syncs `hot_replica`, and resets stall counter."""
        p95 = _compute_p95(verdict.cand_runs, verdict.cand_mean_primary)
        promoted = ArchivedPolicy.from_snapshot(
            policy,
            primary_metric=verdict.cand_mean_primary,
            p95_primary=p95,
            generation=generation,
            track="COLD",
            label=f"promoted_g{generation}_W{verdict.wealth:.1f}",
        )
        self.cold_trunk = promoted
        # Sync hot_replica onto promoted when it equals/improves over hot_replica,
        # OR always on PURIFY so HOT never stays stuck on pre-PURIFY bloated code.
        if (
            str(mode).upper() == "PURIFY"
            or promoted.primary_metric >= self.hot_replica.primary_metric
        ):
            self.hot_replica = ArchivedPolicy.from_snapshot(
                policy,
                primary_metric=verdict.cand_mean_primary,
                p95_primary=p95,
                generation=generation,
                track="HOT",
                label=f"hot_synced_g{generation}",
            )
        self.gens_since_promotion = 0
        if str(mode).upper() == "PURIFY":
            self.promotions_since_purify = 0
        else:
            self.promotions_since_purify += 1
        self._insert_frontier_entry(promoted)
        self.persist()
        return promoted

    def record_purify_completed(self) -> None:
        """Resets promotion cadence counter after a successful PURIFY generation."""
        self.promotions_since_purify = 0
        self.persist()

    def record_purify_failed(self, interval: int = 5) -> None:
        """Resets PURIFY cadence counter after a failed PURIFY so we wait a full interval instead of retrying every promotion."""
        _ = interval
        self.promotions_since_purify = 0
        self.persist()

    def update_hot_replica(
        self,
        policy: PolicySnapshot,
        verdict: EValueVerdict,
        generation: int = 0,
    ) -> ArchivedPolicy:
        """Advances `hot_replica` across non-monotonic structural valleys without touching `cold_trunk`."""
        p95 = _compute_p95(verdict.cand_runs, verdict.cand_mean_primary)
        updated = ArchivedPolicy.from_snapshot(
            policy,
            primary_metric=verdict.cand_mean_primary,
            p95_primary=p95,
            generation=generation,
            track="HOT",
            label=f"hot_g{generation}_d{verdict.mean_delta:+.3f}",
        )
        self.hot_replica = updated
        self.persist()
        return updated

    def record_no_change(
        self, generation: int = 0, *, hot_reset_after_stalls: int = 6
    ) -> None:
        self.gens_since_promotion += 1
        stalled_deeply = self.gens_since_promotion >= max(
            2, int(hot_reset_after_stalls)
        )
        poisoned_hot = (
            self.gens_since_promotion >= 3
            and self.hot_replica.primary_metric
            < 0.40 * max(1.0, float(self.cold_trunk.primary_metric))
        )
        if (stalled_deeply or poisoned_hot) and (
            self.hot_replica.policy_hash != self.cold_trunk.policy_hash
        ):
            self.hot_replica = ArchivedPolicy.from_snapshot(
                self.cold_trunk.to_snapshot(),
                primary_metric=self.cold_trunk.primary_metric,
                p95_primary=self.cold_trunk.p95_primary,
                generation=generation,
                track="HOT",
                label=f"hot_reset_g{generation}",
            )
        self.persist()

    def _insert_frontier_entry(self, entry: ArchivedPolicy) -> bool:
        """Maintains a deduplicated diverse frontier of size `max_frontier`."""
        by_hash: dict[str, ArchivedPolicy] = {
            e.policy_hash: e for e in self.frontier_archive
        }
        prev = by_hash.get(entry.policy_hash)
        if prev is not None and prev.primary_metric >= entry.primary_metric:
            return False
        by_hash[entry.policy_hash] = entry
        pool = list(by_hash.values())

        # Preserve top exemplars across 3 orthogonal axes:
        # 1. Highest primary_metric
        # 2. Deepest tail p95_primary
        # 3. Lowest total_loc (among non-trivial policies with primary >= 50% of cold_trunk)
        selected: list[ArchivedPolicy] = []
        seen: set[str] = set()

        def _pick(sorted_items: list[ArchivedPolicy], count: int) -> None:
            for item in sorted_items:
                if item.policy_hash in seen:
                    continue
                selected.append(item)
                seen.add(item.policy_hash)
                if len(selected) >= self.max_frontier or count <= 1:
                    break
                count -= 1

        _pick(sorted(pool, key=lambda x: (-x.primary_metric, x.total_loc)), 2)
        _pick(sorted(pool, key=lambda x: (-x.p95_primary, -x.primary_metric)), 1)
        loc_floor = 0.50 * max(0.0, self.cold_trunk.primary_metric)
        viable_loc = [x for x in pool if x.primary_metric >= loc_floor]
        _pick(
            sorted(viable_loc or pool, key=lambda x: (x.total_loc, -x.primary_metric)),
            1,
        )
        # Fill remaining slots by primary_metric
        for item in sorted(pool, key=lambda x: (-x.primary_metric, x.total_loc)):
            if len(selected) >= self.max_frontier:
                break
            if item.policy_hash not in seen:
                selected.append(item)
                seen.add(item.policy_hash)

        self.frontier_archive = selected[: self.max_frontier]
        return entry.policy_hash in {x.policy_hash for x in self.frontier_archive}

    def maybe_insert_diverse_frontier(
        self,
        policy: PolicySnapshot,
        verdict: EValueVerdict,
        generation: int = 0,
    ) -> bool:
        if verdict.cand_exceptions > 0:
            return False
        p95 = _compute_p95(verdict.cand_runs, verdict.cand_mean_primary)
        entry = ArchivedPolicy.from_snapshot(
            policy,
            primary_metric=verdict.cand_mean_primary,
            p95_primary=p95,
            generation=generation,
            track="FRONTIER",
            label=f"frontier_g{generation}",
        )
        inserted = self._insert_frontier_entry(entry)
        if inserted:
            self.persist()
        return inserted

    def persist(self) -> None:
        con = connect_db(self.db_path, read_only=False)
        try:
            rows: list[tuple[Any, ...]] = [
                (
                    "cold_trunk",
                    self.cold_trunk.policy_hash,
                    self.cold_trunk.policy_code,
                    json.dumps(self.cold_trunk.skills),
                    float(self.cold_trunk.primary_metric),
                    float(self.cold_trunk.p95_primary),
                    int(self.cold_trunk.total_loc),
                    int(self.cold_trunk.generation),
                    int(self.gens_since_promotion),
                    int(self.promotions_since_purify),
                    "COLD",
                    self.cold_trunk.label,
                ),
                (
                    "hot_replica",
                    self.hot_replica.policy_hash,
                    self.hot_replica.policy_code,
                    json.dumps(self.hot_replica.skills),
                    float(self.hot_replica.primary_metric),
                    float(self.hot_replica.p95_primary),
                    int(self.hot_replica.total_loc),
                    int(self.hot_replica.generation),
                    int(self.gens_since_promotion),
                    int(self.promotions_since_purify),
                    "HOT",
                    self.hot_replica.label,
                ),
            ]
            for idx, f_entry in enumerate(self.frontier_archive[: self.max_frontier]):
                rows.append(
                    (
                        f"frontier_{idx}",
                        f_entry.policy_hash,
                        f_entry.policy_code,
                        json.dumps(f_entry.skills),
                        float(f_entry.primary_metric),
                        float(f_entry.p95_primary),
                        int(f_entry.total_loc),
                        int(f_entry.generation),
                        int(self.gens_since_promotion),
                        int(self.promotions_since_purify),
                        "FRONTIER",
                        f_entry.label,
                    )
                )
            con.execute("BEGIN TRANSACTION")
            con.execute("DELETE FROM archive")
            con.executemany(
                """
                INSERT INTO archive (
                    slot_key, policy_hash, policy_code, skills_json,
                    primary_metric, p95_primary, total_loc, generation,
                    gens_since_promotion, promotions_since_purify, track, label
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                rows,
            )
            con.execute("COMMIT")
        except Exception as exc:
            _LOG.warning("TemperingArchive persist failed: %s", exc)
            try:
                con.execute("ROLLBACK")
            except Exception:
                pass
            raise
        finally:
            con.close()

    def load_from_db(self) -> bool:
        con = connect_db(self.db_path, read_only=True)
        try:
            cols = {
                str(c[1])
                for c in con.execute("PRAGMA table_info('archive')").fetchall()
            }
            has_psp = "promotions_since_purify" in cols
            psp_expr = "promotions_since_purify" if has_psp else "0"
            rows = con.execute(
                f"""
                SELECT slot_key, policy_hash, policy_code, skills_json,
                       primary_metric, p95_primary, total_loc, generation,
                       gens_since_promotion, {psp_expr}, track, label
                FROM archive
                ORDER BY slot_key ASC
                """
            ).fetchall()
        except Exception as exc:
            _LOG.warning("TemperingArchive load_from_db warning: %s", exc)
            return False
        finally:
            con.close()

        if not rows:
            return False

        frontier: list[ArchivedPolicy] = []
        found_cold = False
        for r in rows:
            (
                slot_key,
                p_hash,
                p_code,
                s_json,
                p_metric,
                p95,
                tot_loc,
                gen,
                g_since,
                p_since_purify,
                track,
                label,
            ) = r
            try:
                skills = json.loads(s_json) if s_json else {}
            except Exception:
                skills = {}
            entry = ArchivedPolicy(
                policy_hash=str(p_hash or ""),
                policy_code=str(p_code or ""),
                skills=skills if isinstance(skills, dict) else {},
                primary_metric=0.0 if p_metric is None else float(p_metric),
                p95_primary=0.0 if p95 is None else float(p95),
                total_loc=0 if tot_loc is None else int(tot_loc),
                generation=0 if gen is None else int(gen),
                track=str(track or "COLD"),
                label=str(label or ""),
            )
            if slot_key == "cold_trunk":
                self.cold_trunk = entry
                self.gens_since_promotion = 0 if g_since is None else int(g_since)
                self.promotions_since_purify = (
                    0 if p_since_purify is None else int(p_since_purify)
                )
                found_cold = True
            elif slot_key == "hot_replica":
                self.hot_replica = entry
            elif str(slot_key).startswith("frontier_"):
                frontier.append(entry)
        if frontier:
            self.frontier_archive = frontier[: self.max_frontier]
        return found_cold


__all__ = ["ArchivedPolicy", "TemperingArchive", "TrackKind"]
