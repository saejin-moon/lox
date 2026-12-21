"""Frozen Benchmark Runner (`lox/engine/_benchmark.py`) with optional async thread execution."""

from __future__ import annotations

import logging
import threading
from typing import Any

import numpy as np

from lox.core.records import RunRecord, compute_policy_hash
from lox.db.run_store import RunStore
from lox.db.schema import connect_db
from lox.engine._verification import call_eval_pool
from lox.engine.evalue_gate import PolicySnapshot

_LOG = logging.getLogger(__name__)


def benchmark_seeds(n: int = 128) -> list[int]:
    return [900_000 + i for i in range(max(0, int(n)))]


class FrozenBenchmarkRunner:
    """Evaluates Gen-0 and current `cold_trunk` on fixed frozen benchmark seeds."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._gen0_hash: str = ""
        self._gen0_primary: float | None = None
        self._gen0_p95: float | None = None
        self._cold_hash: str = ""
        self._cold_primary: float | None = None
        self._cold_p95: float | None = None

    def wait_pending(self) -> None:
        with self._lock:
            t = self._thread
        if t is not None and t.is_alive():
            t.join()
        with self._lock:
            if self._thread is t:
                self._thread = None

    def _hydrate_from_db(
        self, run_store: RunStore, expected_n: int, expected_gen0_hash: str
    ) -> None:
        if self._gen0_primary is not None and self._gen0_hash == expected_gen0_hash:
            return
        self._gen0_primary = None
        self._gen0_p95 = None
        try:
            gen0_runs = run_store.load_cohort(cohort_id="bench_gen0", limit=max(expected_n, 256))
            if (
                len(gen0_runs) >= expected_n > 0
                and str(gen0_runs[0].policy_hash) == expected_gen0_hash
            ):
                vals = [float(r.primary_metric) for r in gen0_runs[:expected_n]]
                self._gen0_primary = float(np.mean(vals))
                self._gen0_p95 = float(np.percentile(vals, 95))
                self._gen0_hash = expected_gen0_hash
                return
        except Exception as exc:
            _LOG.warning("Failed hydrating bench_gen0 from RunStore: %s", exc)

        try:
            con = connect_db(run_store.db_path, read_only=True)
            try:
                row = con.execute(
                    """
                    SELECT gen0_benchmark_primary, gen0_benchmark_p95
                    FROM generations
                    WHERE gen0_benchmark_primary IS NOT NULL
                    ORDER BY gen_idx ASC
                    LIMIT 1
                    """
                ).fetchone()
                if row is not None and row[0] is not None:
                    self._gen0_primary = float(row[0])
                    self._gen0_p95 = float(row[1]) if row[1] is not None else self._gen0_primary
            finally:
                con.close()
        except Exception as exc:
            _LOG.warning("Failed hydrating gen0 benchmark from generations table: %s", exc)

    def _eval_and_save(
        self,
        *,
        eval_pool: Any,
        run_store: RunStore,
        snap: PolicySnapshot,
        seeds: list[int],
        max_steps: int,
        steps_per_dlvl: int,
        hard_max_steps: int | None,
        cohort_id: str,
        gen_idx: int,
    ) -> tuple[float, float]:
        runs: list[RunRecord] = call_eval_pool(
            eval_pool,
            snap.policy_code,
            seeds,
            skills=snap.skills,
            max_steps=max_steps,
            cohort_id=cohort_id,
            store_replay_bytes=False,
            steps_per_dlvl=steps_per_dlvl,
            hard_max_steps=hard_max_steps,
            trace_calls=False,
        )
        run_store.save_cohort(
            runs,
            cohort_id=cohort_id,
            generation=gen_idx,
            store_replay_bytes=False,
        )
        vals = [float(r.primary_metric) for r in runs]
        mean_v = float(np.mean(vals)) if vals else 0.0
        p95_v = float(np.percentile(vals, 95)) if vals else 0.0
        return mean_v, p95_v

    def _run_sync_internal(
        self,
        *,
        gen_idx: int,
        promoted: bool,
        cold_snap: PolicySnapshot,
        gen0_snap: PolicySnapshot,
        eval_pool: Any,
        run_store: RunStore,
        benchmark_seeds_n: int,
        max_steps: int,
        steps_per_dlvl: int,
        hard_max_steps: int | None,
        update_db_row: bool = False,
    ) -> tuple[float | None, float | None, float | None, float | None, float | None]:
        n_seeds = max(0, int(benchmark_seeds_n))
        if n_seeds <= 0:
            return None, None, None, None, None
        seeds = benchmark_seeds(n_seeds)
        expected_gen0_hash = compute_policy_hash(
            gen0_snap.policy_code, gen0_snap.skills
        )
        self._hydrate_from_db(run_store, n_seeds, expected_gen0_hash)

        if self._gen0_primary is None:
            g0_mean, g0_p95 = self._eval_and_save(
                eval_pool=eval_pool,
                run_store=run_store,
                snap=gen0_snap,
                seeds=seeds,
                max_steps=max_steps,
                steps_per_dlvl=steps_per_dlvl,
                hard_max_steps=hard_max_steps,
                cohort_id="bench_gen0",
                gen_idx=0,
            )
            self._gen0_primary = g0_mean
            self._gen0_p95 = g0_p95
            self._gen0_hash = compute_policy_hash(gen0_snap.policy_code, gen0_snap.skills)

        cold_hash = compute_policy_hash(cold_snap.policy_code, cold_snap.skills)
        if promoted or self._cold_primary is None or self._cold_hash != cold_hash:
            if cold_hash == self._gen0_hash and self._gen0_primary is not None:
                c_mean, c_p95 = self._gen0_primary, self._gen0_p95
            else:
                c_mean, c_p95 = self._eval_and_save(
                    eval_pool=eval_pool,
                    run_store=run_store,
                    snap=cold_snap,
                    seeds=seeds,
                    max_steps=max_steps,
                    steps_per_dlvl=steps_per_dlvl,
                    hard_max_steps=hard_max_steps,
                    cohort_id=f"bench_cold_{cold_hash[:8]}",
                    gen_idx=gen_idx,
                )
            self._cold_hash = cold_hash
            self._cold_primary = c_mean
            self._cold_p95 = c_p95

        delta = (
            float(self._cold_primary - self._gen0_primary)
            if (self._cold_primary is not None and self._gen0_primary is not None)
            else None
        )
        if update_db_row:
            try:
                con = connect_db(run_store.db_path, read_only=False)
                try:
                    con.execute(
                        """
                        UPDATE generations
                        SET cold_benchmark_primary = ?,
                            cold_benchmark_p95 = ?,
                            gen0_benchmark_primary = ?,
                            gen0_benchmark_p95 = ?,
                            cold_vs_gen0_delta = ?
                        WHERE gen_idx = ?
                        """,
                        [
                            self._cold_primary,
                            self._cold_p95,
                            self._gen0_primary,
                            self._gen0_p95,
                            delta,
                            int(gen_idx),
                        ],
                    )
                finally:
                    con.close()
            except Exception as exc:
                _LOG.warning("Failed updating async benchmark row for gen %d: %s", gen_idx, exc)

        return (
            self._cold_primary,
            self._cold_p95,
            self._gen0_primary,
            self._gen0_p95,
            delta,
        )

    def run(
        self,
        *,
        gen_idx: int,
        promoted: bool,
        cold_snap: PolicySnapshot,
        gen0_snap: PolicySnapshot,
        eval_pool: Any,
        run_store: RunStore,
        benchmark_seeds_n: int,
        max_steps: int,
        steps_per_dlvl: int,
        hard_max_steps: int | None,
        async_mode: bool = False,
    ) -> tuple[float | None, float | None, float | None, float | None, float | None]:
        self.wait_pending()
        if not async_mode:
            return self._run_sync_internal(
                gen_idx=gen_idx,
                promoted=promoted,
                cold_snap=cold_snap,
                gen0_snap=gen0_snap,
                eval_pool=eval_pool,
                run_store=run_store,
                benchmark_seeds_n=benchmark_seeds_n,
                max_steps=max_steps,
                steps_per_dlvl=steps_per_dlvl,
                hard_max_steps=hard_max_steps,
                update_db_row=False,
            )

        def _bg() -> None:
            try:
                self._run_sync_internal(
                    gen_idx=gen_idx,
                    promoted=promoted,
                    cold_snap=cold_snap,
                    gen0_snap=gen0_snap,
                    eval_pool=eval_pool,
                    run_store=run_store,
                    benchmark_seeds_n=benchmark_seeds_n,
                    max_steps=max_steps,
                    steps_per_dlvl=steps_per_dlvl,
                    hard_max_steps=hard_max_steps,
                    update_db_row=True,
                )
            except Exception as exc:
                _LOG.warning("Async frozen benchmark failed on gen %d: %s", gen_idx, exc)

        t = threading.Thread(
            target=_bg, name=f"lox-bench-g{gen_idx}", daemon=True
        )
        with self._lock:
            self._thread = t
        t.start()
        return (
            self._cold_primary,
            self._cold_p95,
            self._gen0_primary,
            self._gen0_p95,
            (
                float(self._cold_primary - self._gen0_primary)
                if (self._cold_primary is not None and self._gen0_primary is not None)
                else None
            ),
        )
