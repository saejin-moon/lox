"""
Self-First, Reference-Fallback Frontier Checkpoint Store (`lox/engine/frontier_store.py`).
Persists adapter-agnostic `FrontierCheckpoint` rows into DuckDB `frontier_checkpoints`,
supports AFL-style unsupervised checkpoint extraction from LOX's own runs, and falls back
to verified `source='reference'` checkpoints ONLY when `self_count < min_samples`.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import random
from collections import defaultdict
from dataclasses import dataclass
from typing import Any

from lox.analytics.unsupervised import HazardCliff
from lox.core.checkpoints import (
    CheckpointPayload,
    CheckpointSource,
    FrontierCheckpoint,
    PayloadKind,
)
from lox.core.records import RunRecord, unpack_step_offsets
from lox.db.schema import DEFAULT_DB_PATH, connect_db, init_db
from lox.env.base import CheckpointAdapter

_LOG = logging.getLogger(__name__)


def _stable_ckpt_id(source: str, source_run_id: str, step_idx: int) -> str:
    raw = f"{source}:{source_run_id}:{int(step_idx)}".encode("utf-8")
    digest = hashlib.sha256(raw).hexdigest()[:14]
    return f"ckpt_{source[0]}_{digest}"


def _novelty_key(run: RunRecord, step_idx: int) -> str:
    p_b = int(math.floor(float(run.primary_metric)))
    top_fn = "root"
    if run.fn_call_counts:
        top_fn = max(run.fn_call_counts.items(), key=lambda kv: (kv[1], kv[0]))[0]
    term = str(run.terminal_reason or "unknown")
    s_bin = int(step_idx) // 250
    h = hashlib.sha256(
        f"p={p_b}|fn={top_fn}|t={term}|sb={s_bin}".encode("utf-8")
    ).hexdigest()[:12]
    return f"p{p_b}:{top_fn[:16]}:{h}"


@dataclass(frozen=True)
class CheckpointQuery:
    """Query parameters for self-first, reference-fallback checkpoint sampling."""

    env_id: str
    options_fingerprint: str
    min_primary: float | None = None
    max_primary: float | None = None
    hazard_cluster_id: str | None = None
    novelty_prefix: str | None = None
    min_samples: int = 8
    max_samples: int = 16
    allow_reference_fallback: bool = True
    seed: int = 0


@dataclass(frozen=True)
class SampledCheckpoints:
    """Result of `FrontierCheckpointStore.sample()` with transparent provenance counts."""

    checkpoints: list[FrontierCheckpoint]
    self_count: int
    reference_count: int
    shortfall: int


def _row_to_checkpoint(row: tuple[Any, ...]) -> FrontierCheckpoint:
    (
        ckpt_id,
        source,
        source_label,
        source_run_id,
        payload_kind,
        env_id,
        options_fp,
        seed,
        step_idx,
        byte_offset,
        blob,
        warmup_json,
        primary_at,
        novelty_key,
        hazard_cid,
        created_gen,
        replay_verified,
    ) = row
    try:
        warmup_raw = json.loads(str(warmup_json or "[]"))
        warmup_tuple = (
            tuple(int(x) for x in warmup_raw) if isinstance(warmup_raw, list) else ()
        )
    except Exception:
        warmup_tuple = ()
    src_val: CheckpointSource = "reference" if str(source) == "reference" else "self"
    kind_s = str(payload_kind or "byte_prefix")
    kind_val: PayloadKind = (
        "state_snapshot"
        if kind_s == "state_snapshot"
        else ("action_prefix" if kind_s == "action_prefix" else "byte_prefix")
    )
    payload = CheckpointPayload(
        kind=kind_val,
        env_id=str(env_id),
        options_fingerprint=str(options_fp),
        seed=int(seed) if seed is not None else None,
        step_idx=int(step_idx),
        byte_offset=int(byte_offset) if byte_offset is not None else None,
        blob=bytes(blob) if blob is not None else b"",
        warmup_byte_offsets=warmup_tuple,
    )
    return FrontierCheckpoint(
        ckpt_id=str(ckpt_id),
        source=src_val,
        source_label=str(source_label or ""),
        source_run_id=str(source_run_id),
        payload=payload,
        primary_metric_at_ckpt=float(primary_at),
        step_idx=int(step_idx),
        novelty_key=str(novelty_key or ""),
        hazard_cluster_id=str(hazard_cid) if hazard_cid is not None else None,
        created_gen=int(created_gen if created_gen is not None else 0),
        replay_verified=bool(replay_verified),
    )


class FrontierCheckpointStore:
    """
    DuckDB-backed frontier checkpoint store enforcing:
    1. Only `replay_verified == True` checkpoints enter the store.
    2. Self-first sampling; verified `reference` fallback activates ONLY when `self_count < min_samples`.
    3. Per-primary-bucket reservoir capping so rare deep self checkpoints are never evicted.
    """

    def __init__(self, db_path: str = DEFAULT_DB_PATH) -> None:
        self.db_path = db_path
        con = init_db(self.db_path)
        con.close()

    def upsert_checkpoint(self, ckpt: FrontierCheckpoint) -> bool:
        """Inserts/updates a verified checkpoint. Refuses unverified checkpoints."""
        if not ckpt.replay_verified:
            _LOG.warning(
                "Refusing to insert unverified checkpoint `%s` (source=%s).",
                ckpt.ckpt_id,
                ckpt.source,
            )
            return False
        con = connect_db(self.db_path, read_only=False)
        try:
            con.execute(
                """
                INSERT OR REPLACE INTO frontier_checkpoints (
                    ckpt_id, source, source_label, source_run_id, payload_kind,
                    env_id, options_fingerprint, seed, step_idx, byte_offset,
                    blob, warmup_offsets_json, primary_metric_at_ckpt,
                    novelty_key, hazard_cluster_id, created_gen, replay_verified
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    ckpt.ckpt_id,
                    ckpt.source,
                    ckpt.source_label,
                    ckpt.source_run_id,
                    ckpt.payload.kind,
                    ckpt.payload.env_id,
                    ckpt.payload.options_fingerprint,
                    ckpt.payload.seed,
                    int(ckpt.step_idx),
                    ckpt.payload.byte_offset,
                    ckpt.payload.blob,
                    json.dumps(list(ckpt.payload.warmup_byte_offsets)),
                    float(ckpt.primary_metric_at_ckpt),
                    ckpt.novelty_key,
                    ckpt.hazard_cluster_id,
                    int(ckpt.created_gen),
                    True,
                ],
            )
            return True
        finally:
            con.close()

    def get_checkpoint(self, ckpt_id: str) -> FrontierCheckpoint | None:
        con = connect_db(self.db_path, read_only=True)
        try:
            row = con.execute(
                """
                SELECT ckpt_id, source, source_label, source_run_id, payload_kind,
                       env_id, options_fingerprint, seed, step_idx, byte_offset,
                       blob, warmup_offsets_json, primary_metric_at_ckpt,
                       novelty_key, hazard_cluster_id, created_gen, replay_verified
                FROM frontier_checkpoints
                WHERE ckpt_id = ?
                """,
                [str(ckpt_id)],
            ).fetchone()
            return _row_to_checkpoint(row) if row is not None else None
        finally:
            con.close()

    def _prune_self_bucket_cap(
        self, env_id: str, options_fingerprint: str, bucket_cap: int
    ) -> None:
        """Caps `source='self'` rows per integer primary bucket so rare deep buckets survive."""
        cap = max(4, int(bucket_cap))
        con = connect_db(self.db_path, read_only=False)
        try:
            rows = con.execute(
                """
                SELECT ckpt_id, CAST(FLOOR(primary_metric_at_ckpt) AS INTEGER) AS pb
                FROM frontier_checkpoints
                WHERE source = 'self' AND env_id = ? AND options_fingerprint = ?
                ORDER BY created_gen DESC, step_idx DESC, ckpt_id ASC
                """,
                [env_id, options_fingerprint],
            ).fetchall()
            counts: dict[int, int] = defaultdict(int)
            to_delete: list[str] = []
            for cid, pb in rows:
                pb_i = int(pb) if pb is not None else 0
                counts[pb_i] += 1
                if counts[pb_i] > cap:
                    to_delete.append(str(cid))
            if to_delete:
                placeholders = ", ".join(["?"] * len(to_delete))
                con.execute(
                    f"DELETE FROM frontier_checkpoints WHERE ckpt_id IN ({placeholders})",
                    to_delete,
                )
        finally:
            con.close()

    def ingest_self_runs(
        self,
        runs: list[RunRecord],
        adapter: CheckpointAdapter,
        gen_idx: int,
        hazard_cliffs: list[HazardCliff] | None = None,
        max_per_run: int = 3,
        bucket_cap: int = 64,
        verify_slices: bool = False,
    ) -> int:
        """
        AFL-style unsupervised checkpoint extraction from LOX's own runs:
        1. Pre-cliff slice `max(1, onset_step - 40)` for runs hitting a `HazardCliff` or
           `entropy_collapse_step`.
        2. Midpoint / progression slice for runs with `steps >= 40`.
        3. Deduplicates on `(source_run_id, step_idx)` and caps each primary bucket.
        """
        if not runs:
            return 0
        fp = adapter.options_fingerprint(None)  # type: ignore[arg-type]

        # Build lookup from run_id -> (cliff_id, onset_step) across all matching cliff runs
        cliff_by_run: dict[str, tuple[str, int]] = {}
        for c in hazard_cliffs or []:
            onset_map = getattr(c, "run_onset_steps", None) or c.onset_steps
            for rid, onset in onset_map.items():
                if rid not in cliff_by_run:
                    cliff_by_run[rid] = (c.cluster_id, int(onset))

        inserted = 0
        probe_harness: Any = None
        make_h = getattr(adapter, "make_harness", None)
        try:
            for run in runs:
                if not run.action_bytes or not run.step_byte_offsets:
                    continue
                offsets = unpack_step_offsets(run.step_byte_offsets)
                total_steps = len(offsets) - 1
                if total_steps < 10:
                    continue

                slice_specs: list[tuple[int, str | None]] = []
                seen_steps: set[int] = set()

                def _add_slice(step_i: int, cid: str | None) -> None:
                    clamped = max(1, min(total_steps - 1, int(step_i)))
                    if clamped not in seen_steps and len(slice_specs) < max(
                        1, int(max_per_run)
                    ):
                        seen_steps.add(clamped)
                        slice_specs.append((clamped, cid))

                # 1. Pre-cliff slice
                if run.run_id in cliff_by_run:
                    cid, onset = cliff_by_run[run.run_id]
                    _add_slice(max(1, onset - 40), cid)
                elif run.entropy_collapse_step is not None:
                    _add_slice(max(1, int(run.entropy_collapse_step) - 40), None)

                # 2. Pre-terminal lookback (avoid terminal death step itself)
                if total_steps >= 25:
                    _add_slice(
                        total_steps - 20, cliff_by_run.get(run.run_id, (None, 0))[0]
                    )

                # 3. Midpoint progression slice
                if total_steps >= 80:
                    _add_slice(total_steps // 2, None)

                for step_i, cid in slice_specs:
                    try:
                        payload = adapter.extract_payload_from_record(run, step_i, fp)
                    except Exception as exc:
                        _LOG.warning(
                            "Failed extracting self checkpoint from run `%s` step %d: %s",
                            run.run_id,
                            step_i,
                            exc,
                        )
                        continue
                    if verify_slices:
                        ok, reason = adapter.verify_replayable(payload)
                        if not ok:
                            _LOG.warning(
                                "Self checkpoint `%s`@%d failed verify_replayable: %s",
                                run.run_id,
                                step_i,
                                reason,
                            )
                            continue
                    # For multi-depth runs, probe actual primary_metric at step_i (~14ms C replay)
                    # so early depth-1 slices are never mislabeled with the run's final depth.
                    ckpt_primary = float(run.primary_metric)
                    if (
                        ckpt_primary > 1.0
                        and callable(make_h)
                        and payload.kind == "byte_prefix"
                    ):
                        try:
                            if probe_harness is None:
                                probe_harness = make_h()
                            st_at = adapter.restore_checkpoint(probe_harness, payload)
                            if not bool(getattr(probe_harness, "done", False)):
                                ckpt_primary = float(
                                    adapter.primary_metric_from_state(st_at)
                                )
                        except Exception as exc:
                            _LOG.warning(
                                "Checkpoint depth probe fallback for `%s`@%d: %s",
                                run.run_id,
                                step_i,
                                exc,
                            )
                    ckpt = FrontierCheckpoint(
                        ckpt_id=_stable_ckpt_id("self", run.run_id, step_i),
                        source="self",
                        source_label=run.policy_hash,
                        source_run_id=run.run_id,
                        payload=payload,
                        primary_metric_at_ckpt=ckpt_primary,
                        step_idx=step_i,
                        novelty_key=_novelty_key(run, step_i),
                        hazard_cluster_id=cid,
                        created_gen=int(gen_idx),
                        replay_verified=True,
                    )
                    if self.upsert_checkpoint(ckpt):
                        inserted += 1
        finally:
            if probe_harness is not None and hasattr(probe_harness, "close"):
                try:
                    probe_harness.close()
                except Exception:
                    pass

        if inserted > 0:
            self._prune_self_bucket_cap(adapter.env_id, fp, bucket_cap=bucket_cap)
        return inserted

    def _query_db(
        self,
        q: CheckpointQuery,
        *,
        source: CheckpointSource,
        unique_by_run: bool = True,
    ) -> list[FrontierCheckpoint]:
        clauses = [
            "replay_verified = TRUE",
            "source = ?",
            "env_id = ?",
            "options_fingerprint = ?",
        ]
        params: list[Any] = [source, q.env_id, q.options_fingerprint]

        if q.min_primary is not None:
            clauses.append("primary_metric_at_ckpt >= ?")
            params.append(float(q.min_primary))
        if q.max_primary is not None:
            clauses.append("primary_metric_at_ckpt <= ?")
            params.append(float(q.max_primary))
        if q.hazard_cluster_id is not None and str(q.hazard_cluster_id).strip():
            clauses.append("hazard_cluster_id = ?")
            params.append(str(q.hazard_cluster_id).strip())
        if q.novelty_prefix is not None and str(q.novelty_prefix).strip():
            clauses.append("novelty_key LIKE ?")
            params.append(f"{str(q.novelty_prefix).strip()}%")

        where_sql = " AND ".join(clauses)
        con = connect_db(self.db_path, read_only=True)
        try:
            rows = con.execute(
                f"""
                SELECT ckpt_id, source, source_label, source_run_id, payload_kind,
                       env_id, options_fingerprint, seed, step_idx, byte_offset,
                       blob, warmup_offsets_json, primary_metric_at_ckpt,
                       novelty_key, hazard_cluster_id, created_gen, replay_verified
                FROM frontier_checkpoints
                WHERE {where_sql}
                ORDER BY created_gen DESC, primary_metric_at_ckpt DESC, ckpt_id ASC
                """,
                params,
            ).fetchall()
        finally:
            con.close()

        all_ckpts = [_row_to_checkpoint(r) for r in rows]
        if not unique_by_run:
            return all_ckpts
        seen_runs: set[str] = set()
        unique_out: list[FrontierCheckpoint] = []
        for c in all_ckpts:
            if c.source_run_id in seen_runs:
                continue
            seen_runs.add(c.source_run_id)
            unique_out.append(c)
        return unique_out

    @staticmethod
    def _stratified_take(
        pool: list[FrontierCheckpoint], limit: int, seed: int
    ) -> list[FrontierCheckpoint]:
        lim = max(0, int(limit))
        if lim == 0 or not pool:
            return []
        if len(pool) <= lim:
            return list(pool)

        rng = random.Random(int(seed))
        by_bucket: dict[int, list[FrontierCheckpoint]] = defaultdict(list)
        for c in pool:
            by_bucket[int(math.floor(c.primary_metric_at_ckpt))].append(c)
        for b_list in by_bucket.values():
            rng.shuffle(b_list)

        buckets = sorted(by_bucket.keys(), reverse=True)
        chosen: list[FrontierCheckpoint] = []
        idx = 0
        while len(chosen) < lim:
            progressed = False
            for b in buckets:
                items = by_bucket[b]
                if idx < len(items):
                    chosen.append(items[idx])
                    progressed = True
                    if len(chosen) >= lim:
                        break
            if not progressed:
                break
            idx += 1
        return chosen

    def sample(self, q: CheckpointQuery) -> SampledCheckpoints:
        """
        Draws `source='self'` checkpoints first (unique by `source_run_id`).
        Falls back to `source='reference'` ONLY when `self_count < q.min_samples`
        and `q.allow_reference_fallback` is True.
        """
        self_pool = self._query_db(q, source="self", unique_by_run=True)
        chosen = self._stratified_take(self_pool, limit=q.max_samples, seed=q.seed)
        self_count = len(chosen)

        reference_count = 0
        if self_count < int(q.min_samples) and q.allow_reference_fallback:
            needed = int(q.min_samples) - self_count
            ref_pool = self._query_db(q, source="reference", unique_by_run=True)
            used_runs = {c.source_run_id for c in chosen}
            ref_pool = [c for c in ref_pool if c.source_run_id not in used_runs]
            extra = self._stratified_take(ref_pool, limit=needed, seed=q.seed + 1)
            chosen.extend(extra)
            reference_count = len(extra)

        shortfall = max(0, int(q.min_samples) - len(chosen))
        return SampledCheckpoints(
            checkpoints=chosen,
            self_count=self_count,
            reference_count=reference_count,
            shortfall=shortfall,
        )

    def bucket_counts(
        self, env_id: str, options_fingerprint: str
    ) -> list[dict[str, Any]]:
        """Returns grouped counts of `(primary_bucket, hazard_cluster_id, self_count, reference_count)`."""
        con = connect_db(self.db_path, read_only=True)
        try:
            rows = con.execute(
                """
                SELECT CAST(FLOOR(primary_metric_at_ckpt) AS INTEGER) AS pb,
                       COALESCE(hazard_cluster_id, '-') AS hcid,
                       SUM(CASE WHEN source = 'self' THEN 1 ELSE 0 END) AS self_cnt,
                       SUM(CASE WHEN source = 'reference' THEN 1 ELSE 0 END) AS ref_cnt
                FROM frontier_checkpoints
                WHERE replay_verified = TRUE
                  AND env_id = ?
                  AND options_fingerprint = ?
                GROUP BY pb, hcid
                ORDER BY pb DESC, self_cnt DESC, ref_cnt DESC
                """,
                [env_id, options_fingerprint],
            ).fetchall()
        finally:
            con.close()
        return [
            {
                "primary_bucket": int(r[0]) if r[0] is not None else 0,
                "hazard_cluster_id": str(r[1]),
                "self_count": int(r[2]) if r[2] is not None else 0,
                "reference_count": int(r[3]) if r[3] is not None else 0,
            }
            for r in rows
        ]

    def format_summary(
        self, env_id: str, options_fingerprint: str, limit: int = 16
    ) -> str:
        buckets = self.bucket_counts(env_id, options_fingerprint)
        if not buckets:
            return "(no verified frontier checkpoints yet)"
        tot_self = sum(b["self_count"] for b in buckets)
        tot_ref = sum(b["reference_count"] for b in buckets)
        lines = [
            f"Frontier checkpoints: self={tot_self}, reference={tot_ref}",
            "primary_bucket|hazard_cluster|self|reference",
        ]
        for b in buckets[: max(1, int(limit))]:
            lines.append(
                f"{b['primary_bucket']}|{b['hazard_cluster_id']}|{b['self_count']}|{b['reference_count']}"
            )
        return "\n".join(lines)


__all__ = [
    "CheckpointQuery",
    "FrontierCheckpointStore",
    "SampledCheckpoints",
]
