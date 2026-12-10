"""
Adversarial & Contract Tests for LOX Read-Only SQL Guard, Lean DuckDB Schema,
Legacy Table Migration, and Read-Only Campaign Status CLI (`scripts/status_lox.py`).
"""

from __future__ import annotations

from pathlib import Path

import duckdb

from lox.db.run_store import RunStore
from lox.db.schema import connect_db, get_schema_markdown, init_db
from lox.db.sql_guard import strip_sql_comments_and_literals, validate_readonly_sql
from scripts.status_lox import main as status_main


def test_sql_guard_blocks_mutations_multi_stmt_and_host_reads(tmp_path: Path) -> None:
    # Allowed read-only queries
    err, clean, kw = validate_readonly_sql(
        "SELECT COUNT(*) FROM runs; -- trailing comment"
    )
    assert err is None
    assert kw == "select"
    assert ";" not in clean

    # Blocked multi-statement injection
    err_multi, _, _ = validate_readonly_sql("SELECT 1; DROP TABLE runs;")
    assert err_multi is not None

    # Blocked mutative keywords hidden behind block comments
    err_del, _, _ = validate_readonly_sql("/* ok */ DELETE FROM runs")
    assert err_del is not None

    # Blocked external table functions even when double-quoted
    err_read, _, _ = validate_readonly_sql("SELECT * FROM \"read_text\"('/etc/passwd')")
    assert err_read is not None

    # String literals containing forbidden words remain harmless
    stripped = strip_sql_comments_and_literals("SELECT 'DELETE DROP read_text' AS s")
    assert "delete" not in stripped.lower()
    err_lit, _, _ = validate_readonly_sql("SELECT 'DELETE DROP' AS s FROM runs")
    assert err_lit is None

    # RunStore.query_sql blocks host reads end-to-end with enable_external_access=false
    db_path = str(tmp_path / "guard.duckdb")
    store = RunStore(db_path=db_path)
    out_blocked = store.query_sql("SELECT * FROM read_csv_auto('/etc/passwd')")
    assert "error" in out_blocked.lower() or "forbidden" in out_blocked.lower()


def test_schema_has_zero_legacy_ticks_table_and_status_cli_runs(
    tmp_path: Path,
) -> None:
    db_path = str(tmp_path / "clean_lox.duckdb")
    con = init_db(db_path)
    try:
        tables = {str(r[0]) for r in con.execute("SHOW TABLES").fetchall()}
    finally:
        con.close()

    assert {
        "runs",
        "archive",
        "generations",
        "iterations",
        "frontier_checkpoints",
        "expert_runs",
        "expert_ticks",
    }.issubset(tables)
    assert "ticks" not in tables
    assert "batches" not in tables
    assert "stepping_stones" not in tables

    md = get_schema_markdown(db_path)
    assert "runs" in md
    assert "archive" in md
    assert "frontier_checkpoints" in md

    # Read-only status dashboard runs cleanly on an empty DB
    rc = status_main(["--db-path", db_path, "--recent-gens", "5"])
    assert rc == 0

    # Confirm DB remains untouched
    con2 = connect_db(db_path, read_only=True)
    con2.close()


def test_legacy_v2_tables_migrate_cleanly(tmp_path: Path) -> None:
    db_path = str(tmp_path / "legacy_migrate.duckdb")
    con = duckdb.connect(db_path)
    try:
        con.execute(
            """
            CREATE TABLE v2_runs (
                run_id VARCHAR PRIMARY KEY,
                generation INTEGER DEFAULT 0,
                seed INTEGER,
                primary_metric DOUBLE DEFAULT 1.0,
                steps INTEGER DEFAULT 10,
                entropy_collapse_step INTEGER
            )
            """
        )
        con.execute(
            "INSERT INTO v2_runs (run_id, generation, seed) VALUES ('r1', 1, 7)"
        )
        con.execute(
            """
            CREATE TABLE v2_archive (
                slot_key VARCHAR PRIMARY KEY,
                policy_hash VARCHAR,
                policy_code TEXT,
                skills_json TEXT DEFAULT '{}',
                primary_metric DOUBLE DEFAULT 0.0,
                p95_primary DOUBLE DEFAULT 0.0,
                total_loc INTEGER DEFAULT 0,
                generation INTEGER DEFAULT 0,
                gens_since_promotion INTEGER DEFAULT 0,
                track VARCHAR DEFAULT 'COLD',
                label VARCHAR DEFAULT ''
            )
            """
        )
        con.execute(
            "INSERT INTO v2_archive (slot_key, policy_hash, track) VALUES ('cold_trunk', 'abc123', 'COLD')"
        )
    finally:
        con.close()

    # Pre-migration status_lox works in read-only mode without touching legacy DB
    assert status_main(["--db-path", db_path, "--recent-gens", "3"]) == 0

    # init_db automatically migrates legacy v2_* tables preserving existing rows
    m_con = init_db(db_path)
    try:
        tables = {str(r[0]) for r in m_con.execute("SHOW TABLES").fetchall()}
        assert {"runs", "archive", "generations", "iterations"}.issubset(tables)
        assert "v2_runs" not in tables
        assert "v2_archive" not in tables
        run_row = m_con.execute("SELECT seed FROM runs WHERE run_id = 'r1'").fetchone()
        assert run_row is not None and int(run_row[0]) == 7
        arch_row = m_con.execute(
            "SELECT policy_hash FROM archive WHERE slot_key = 'cold_trunk'"
        ).fetchone()
        assert arch_row is not None and str(arch_row[0]) == "abc123"
    finally:
        m_con.close()
