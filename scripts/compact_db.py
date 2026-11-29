"""Safely prune stale non-champion ticks and physically compact a LOX DuckDB database.

Preserves 100% of `runs`, `batches`, `policies`, `experiments`, `discoveries`,
`theories`, `tournament_attempts`, `stepping_stones`, `proactive_branches`,
`expert_runs`, `expert_ticks`, all promoted champion `ticks`, `is_outlier_good`
exemplar ticks, active stepping-stone source ticks, and the most recent
`--keep-generations` generations of non-champion telemetry.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import duckdb

# Ensure repo root is importable when invoked as `python scripts/compact_db.py`
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from lox.db.logger import BatchDatabaseLogger  # noqa: E402
from lox.db.schema import DEFAULT_DB_PATH, connect_db  # noqa: E402

_EXPECTED_TABLES: tuple[str, ...] = (
    "batches",
    "runs",
    "ticks",
    "function_stats",
    "policies",
    "experiments",
    "discoveries",
    "expert_runs",
    "expert_ticks",
    "synthesis_logs",
    "llm_cost_rates",
    "archive_policies",
    "theories",
    "tournament_attempts",
    "stepping_stones",
    "proactive_branches",
)

_EXPECTED_VIEWS: tuple[str, ...] = (
    "champion_runs",
    "champion_function_stats",
    "champion_ticks",
    "latest_pilot_runs",
    "latest_pilot_ticks",
    "peer_runs",
    "peer_ticks",
    "all_ticks",
)


def _sql_quote(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


def _fmt_size(num_bytes: int) -> str:
    mb = float(num_bytes) / (1024.0 * 1024.0)
    if mb >= 1024.0:
        return f"{mb / 1024.0:.2f} GiB ({num_bytes:,} bytes)"
    return f"{mb:.2f} MiB ({num_bytes:,} bytes)"


def _max_generation(con: duckdb.DuckDBPyConnection) -> int:
    b_row = con.execute("SELECT COALESCE(MAX(generation), 0) FROM batches").fetchone()
    r_row = con.execute("SELECT COALESCE(MAX(generation), 0) FROM runs").fetchone()
    b_gen = int(b_row[0]) if b_row is not None and b_row[0] is not None else 0
    r_gen = int(r_row[0]) if r_row is not None and r_row[0] is not None else 0
    return max(b_gen, r_gen)


def _table_counts(con: duckdb.DuckDBPyConnection) -> dict[str, int]:
    counts: dict[str, int] = {}
    for tbl in _EXPECTED_TABLES:
        row = con.execute(f"SELECT COUNT(*) FROM {tbl}").fetchone()
        counts[tbl] = int(row[0]) if row is not None and row[0] is not None else 0
    return counts


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Prune old non-champion LOX ticks and physically compact DuckDB storage.",
    )
    parser.add_argument(
        "--db-path",
        default=DEFAULT_DB_PATH,
        help=f"Path to DuckDB database (default: {DEFAULT_DB_PATH})",
    )
    parser.add_argument(
        "--keep-generations",
        type=int,
        default=10,
        help="Number of most recent generations to keep full non-champion ticks for (default: 10)",
    )
    parser.add_argument(
        "--no-compact",
        action="store_true",
        help="Only run prune_old_telemetry() + CHECKPOINT; skip COPY FROM DATABASE file rewrite.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Inspect counts and prunable tick volume in read-only mode without modifying disk.",
    )
    return parser.parse_args(argv)


def compact_database(
    db_path: str = DEFAULT_DB_PATH,
    keep_generations: int = 10,
    *,
    no_compact: bool = False,
    dry_run: bool = False,
) -> dict[str, int]:
    """Prunes old non-champion ticks and optionally rewrites the DB to reclaim freed pages."""
    if not os.path.exists(db_path):
        raise FileNotFoundError(f"DuckDB database does not exist: {db_path}")

    keep_gens = max(1, int(keep_generations))
    abs_db = os.path.abspath(db_path)
    wal_path = f"{abs_db}.wal"
    before_bytes = os.path.getsize(abs_db)
    before_wal_bytes = os.path.getsize(wal_path) if os.path.exists(wal_path) else 0

    con_ro = connect_db(abs_db, read_only=True)
    try:
        max_gen = _max_generation(con_ro)
        # prune_old_telemetry uses `generation < current_generation - keep_generations`,
        # so passing `max_gen + 1` retains generations `[max_gen - keep_gens + 1 .. max_gen]`.
        current_gen = max_gen + 1
        cutoff_gen = current_gen - keep_gens
        pilot_cutoff_gen = current_gen - 5
        counts_before = _table_counts(con_ro)
        non_champ_row = con_ro.execute(
            """
            SELECT COUNT(*) FROM ticks
            WHERE run_id IN (
                SELECT r.run_id FROM runs r
                WHERE r.generation < ?
                  AND COALESCE(r.run_kind, 'champion') != 'champion'
                  AND COALESCE(r.is_outlier_good, FALSE) = FALSE
                  AND NOT EXISTS (
                      SELECT 1 FROM stepping_stones s
                      WHERE s.status = 'active'
                        AND s.source_batch_id != ''
                        AND s.source_batch_id = r.batch_id
                  )
            )
            """,
            (cutoff_gen,),
        ).fetchone()
        non_prom_row = con_ro.execute(
            """
            SELECT COUNT(*) FROM ticks
            WHERE run_id IN (
                SELECT r.run_id FROM runs r
                JOIN batches b ON r.batch_id = b.batch_id
                WHERE b.generation < ?
                  AND (b.hypothesis_passed = FALSE OR b.hypothesis_passed IS NULL)
                  AND (r.is_outlier_good = FALSE OR r.is_outlier_good IS NULL)
                  AND r.run_id NOT IN (SELECT run_id FROM champion_runs)
            )
            """,
            (cutoff_gen,),
        ).fetchone()
        pilot_row = con_ro.execute(
            """
            SELECT COUNT(*) FROM runs
            WHERE batch_id LIKE 'pilot_%'
              AND generation < ?
            """,
            (pilot_cutoff_gen,),
        ).fetchone()
        est_non_champ = (
            int(non_champ_row[0])
            if non_champ_row is not None and non_champ_row[0] is not None
            else 0
        )
        est_non_prom = (
            int(non_prom_row[0])
            if non_prom_row is not None and non_prom_row[0] is not None
            else 0
        )
        est_pilot_runs = (
            int(pilot_row[0])
            if pilot_row is not None and pilot_row[0] is not None
            else 0
        )
    finally:
        con_ro.close()

    print(
        f"Database: {abs_db}\n"
        f"  Size before : {_fmt_size(before_bytes)}"
        + (f" (+ WAL {_fmt_size(before_wal_bytes)})" if before_wal_bytes > 0 else "")
        + f"\n  Max gen     : {max_gen} (retaining non-champion ticks >= gen {cutoff_gen}, keep={keep_gens})\n"
        f"  Rows before : runs={counts_before['runs']:,}, ticks={counts_before['ticks']:,}, "
        f"batches={counts_before['batches']:,}, expert_ticks={counts_before['expert_ticks']:,}"
    )

    if dry_run:
        print(
            f"  [DRY RUN] Would prune ~{est_non_champ:,} non-champion ticks, "
            f"~{est_non_prom:,} unpromoted batch ticks, and {est_pilot_runs:,} stale pilot runs."
        )
        return {
            "ticks_pruned": 0,
            "runs_pruned": 0,
            "before_bytes": before_bytes,
            "after_bytes": before_bytes,
        }

    logger = BatchDatabaseLogger(db_path=abs_db)
    prune_stats = logger.prune_old_telemetry(
        current_generation=current_gen,
        keep_generations=keep_gens,
        force=True,
    )
    ticks_pruned = int(prune_stats.get("ticks_pruned", 0))
    runs_pruned = int(prune_stats.get("runs_pruned", 0))
    print(f"  Pruned      : ticks={ticks_pruned:,}, pilot_runs={runs_pruned:,}")

    if not no_compact:
        parent_dir = os.path.dirname(abs_db) or "."
        base_name = os.path.basename(abs_db)
        tmp_dst = os.path.join(parent_dir, f".{base_name}.compact.{os.getpid()}.duckdb")
        tmp_wal = f"{tmp_dst}.wal"
        for stale in (tmp_dst, tmp_wal):
            if os.path.exists(stale):
                os.remove(stale)

        con_src = connect_db(abs_db, read_only=True)
        try:
            expected_counts = _table_counts(con_src)
        finally:
            con_src.close()

        con_mem = duckdb.connect(":memory:")
        try:
            con_mem.execute(f"ATTACH {_sql_quote(abs_db)} AS src (READ_ONLY)")
            con_mem.execute(f"ATTACH {_sql_quote(tmp_dst)} AS dst")
            con_mem.execute("COPY FROM DATABASE src TO dst")
            con_mem.execute("DETACH dst")
            con_mem.execute("DETACH src")
        except Exception:
            for stale in (tmp_dst, tmp_wal):
                if os.path.exists(stale):
                    os.remove(stale)
            raise
        finally:
            con_mem.close()

        # Verify compacted copy row counts and champion views before replacing target.
        con_chk = duckdb.connect(tmp_dst, read_only=True)
        try:
            actual_counts = _table_counts(con_chk)
            for tbl in _EXPECTED_TABLES:
                if actual_counts[tbl] != expected_counts[tbl]:
                    raise RuntimeError(
                        f"Compaction verification failed on table '{tbl}': "
                        f"expected {expected_counts[tbl]} rows, got {actual_counts[tbl]}"
                    )
            for view_name in _EXPECTED_VIEWS:
                con_chk.execute(f"SELECT COUNT(*) FROM {view_name}").fetchone()
        except Exception:
            con_chk.close()
            for stale in (tmp_dst, tmp_wal):
                if os.path.exists(stale):
                    os.remove(stale)
            raise
        con_chk.close()

        # Merge/remove any sidecar WAL on tmp_dst cleanly before atomic rename.
        if os.path.exists(tmp_wal):
            con_ckpt = duckdb.connect(tmp_dst, read_only=False)
            try:
                con_ckpt.execute("CHECKPOINT")
            finally:
                con_ckpt.close()

        os.replace(tmp_dst, abs_db)
        if os.path.exists(wal_path):
            os.remove(wal_path)

    after_bytes = os.path.getsize(abs_db)
    con_post = connect_db(abs_db, read_only=True)
    try:
        counts_after = _table_counts(con_post)
    finally:
        con_post.close()

    saved_bytes = before_bytes - after_bytes
    print(
        f"  Size after  : {_fmt_size(after_bytes)} (saved {_fmt_size(max(0, saved_bytes))})\n"
        f"  Rows after  : runs={counts_after['runs']:,}, ticks={counts_after['ticks']:,}, "
        f"batches={counts_after['batches']:,}, expert_ticks={counts_after['expert_ticks']:,}"
    )
    return {
        "ticks_pruned": ticks_pruned,
        "runs_pruned": runs_pruned,
        "before_bytes": before_bytes,
        "after_bytes": after_bytes,
    }


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    compact_database(
        db_path=args.db_path,
        keep_generations=args.keep_generations,
        no_compact=bool(args.no_compact),
        dry_run=bool(args.dry_run),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
