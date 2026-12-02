"""
One-Time Replayable Reference Bank Builder (`lox/engine/reference_recorder.py`).

Populates verified `source="reference"` rows in DuckDB `frontier_checkpoints` via:
- Path A (`record_from_callable`): Executes any deterministic reference policy directly
  inside LOX's own `EnvHarness`, guaranteeing 1-to-1 `(seed, options_fingerprint,
  action_bytes, step_byte_offsets)` parity.
- Path B (`ingest_verified_dataset`): Validates external deterministic replay records
  via `adapter.verify_replayable()` and cleanly rejects observation-only `.ttyrec`
  streams or option-drifted payloads.
"""

from __future__ import annotations

import hashlib
import logging
import math
from collections.abc import Callable, Iterable
from typing import Any

from lox.engine.frontier_store import FrontierCheckpointStore
from lox.engine.frontier_types import CheckpointPayload, FrontierCheckpoint
from lox.env.base import CheckpointAdapter, EnvHarness

_LOG = logging.getLogger(__name__)


def _ref_ckpt_id(source_label: str, source_run_id: str, step_idx: int) -> str:
    raw = f"reference:{source_label}:{source_run_id}:{int(step_idx)}".encode("utf-8")
    return f"ckpt_r_{hashlib.sha256(raw).hexdigest()[:14]}"


class ReferenceBankBuilder:
    """Offline builder for verified replayable `source='reference'` frontier checkpoints."""

    def record_from_callable(
        self,
        reference_policy_fn: Callable[[Any], Any],
        source_label: str,
        adapter: CheckpointAdapter,
        harness_factory: Callable[[], EnvHarness],
        store: FrontierCheckpointStore,
        seeds: list[int],
        max_steps: int = 30_000,
        stride_steps: int = 250,
    ) -> int:
        """
        Path A (Zero-drift native recording):
        Runs `reference_policy_fn(state)` inside `harness_factory()` for each seed,
        extracts checkpoints at every primary_metric jump + fixed `stride_steps` +
        pre-death lookback (`step - 40`), verifies every slice via `adapter.verify_replayable()`,
        and inserts accepted checkpoints as `source='reference'`.
        """
        inserted = 0
        stride = max(1, int(stride_steps))
        step_cap = max(1, int(max_steps))

        for seed in seeds:
            harness = harness_factory()
            try:
                state = harness.reset(seed=int(seed))
                cur_primary = adapter.primary_metric_from_state(state)
                max_primary = cur_primary
                candidate_slices: list[tuple[int, float]] = []
                seen_steps: set[int] = set()

                def _queue(s_i: int, pm: float) -> None:
                    if s_i > 0 and s_i not in seen_steps:
                        seen_steps.add(s_i)
                        candidate_slices.append((s_i, float(pm)))

                done = False
                for step_i in range(1, step_cap + 1):
                    act = reference_policy_fn(state)
                    state, done, _info = harness.step(act)
                    pm = adapter.primary_metric_from_state(state)
                    if not done:
                        if pm > max_primary + 1e-9:
                            max_primary = pm
                            _queue(step_i, pm)
                        elif step_i % stride == 0:
                            _queue(step_i, pm)
                    if done:
                        # Pre-death / pre-terminal lookback
                        lookback = max(1, step_i - 40)
                        if lookback < step_i:
                            _queue(lookback, cur_primary)
                        break
                    cur_primary = pm

                # Ensure at least one checkpoint per non-trivial episode
                if not candidate_slices and harness.step_count >= 2:
                    mid = max(1, harness.step_count // 2)
                    _queue(mid, cur_primary)

                source_run_id = f"ref_{source_label}_s{int(seed)}"
                for s_i, expected_pm in candidate_slices:
                    try:
                        payload = adapter.extract_payload(harness, s_i)
                    except Exception as exc:
                        _LOG.warning(
                            "Failed extracting reference payload %s@%d: %s",
                            source_run_id,
                            s_i,
                            exc,
                        )
                        continue
                    ok, reason = adapter.verify_replayable(
                        payload, expected_primary=None
                    )
                    if not ok:
                        _LOG.warning(
                            "Rejected reference checkpoint %s@%d: %s",
                            source_run_id,
                            s_i,
                            reason,
                        )
                        continue
                    # Re-check actual primary at restored slice if stride/lookback moved
                    verify_h = harness_factory()
                    try:
                        st_v = adapter.restore_checkpoint(verify_h, payload)
                        real_pm = adapter.primary_metric_from_state(st_v)
                    finally:
                        verify_h.close()

                    pb = int(math.floor(real_pm))
                    nov = f"ref:p{pb}:s{s_i // 250}:{source_label[:12]}"
                    ckpt = FrontierCheckpoint(
                        ckpt_id=_ref_ckpt_id(source_label, source_run_id, s_i),
                        source="reference",
                        source_label=str(source_label),
                        source_run_id=source_run_id,
                        payload=payload,
                        primary_metric_at_ckpt=float(real_pm),
                        step_idx=int(s_i),
                        novelty_key=nov,
                        hazard_cluster_id=None,
                        created_gen=0,
                        replay_verified=True,
                    )
                    if store.upsert_checkpoint(ckpt):
                        inserted += 1
                    _ = expected_pm
            finally:
                harness.close()
        return inserted

    def ingest_verified_dataset(
        self,
        records: Iterable[tuple[str, CheckpointPayload, float | None]],
        source_label: str,
        adapter: CheckpointAdapter,
        store: FrontierCheckpointStore,
    ) -> tuple[int, int]:
        """
        Path B (External deterministic datasets / save-state snapshots):
        Validates every `(source_run_id, payload, expected_primary)` via
        `adapter.verify_replayable()`. Returns `(accepted_count, rejected_count)`.
        Automatically rejects observation-only `.ttyrec` streams or option-drifted payloads.
        """
        accepted = 0
        rejected = 0
        for source_run_id, payload, expected_primary in records:
            ok, reason = adapter.verify_replayable(
                payload, expected_primary=expected_primary
            )
            if not ok:
                _LOG.warning(
                    "Rejected dataset checkpoint `%s` (step=%d): %s",
                    source_run_id,
                    payload.step_idx,
                    reason,
                )
                rejected += 1
                continue

            pm_val = float(expected_primary) if expected_primary is not None else 1.0
            pb = int(math.floor(pm_val))
            ckpt = FrontierCheckpoint(
                ckpt_id=_ref_ckpt_id(source_label, source_run_id, payload.step_idx),
                source="reference",
                source_label=str(source_label),
                source_run_id=str(source_run_id),
                payload=payload,
                primary_metric_at_ckpt=pm_val,
                step_idx=int(payload.step_idx),
                novelty_key=f"ref:p{pb}:s{payload.step_idx // 250}:{source_label[:12]}",
                hazard_cluster_id=None,
                created_gen=0,
                replay_verified=True,
            )
            if store.upsert_checkpoint(ckpt):
                accepted += 1
            else:
                rejected += 1
        return accepted, rejected


__all__ = ["ReferenceBankBuilder"]
