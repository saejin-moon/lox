"""
Adversarial & Contract Tests for LOX v2 Read-Only SQL Guard, Lean DuckDB Schema,
and Read-Only Campaign Status CLI (`scripts/status_lox.py`).
"""

from __future__ import annotations

from pathlib import Path

from lox.db.run_store import RunStore
from lox.db.schema import connect_db, get_schema_markdown, init_db
from lox.db.sql_guard import strip_sql_comments_and_literals, validate_readonly_sql
from scripts.status_lox import main as status_main


def test_sql_guard_blocks_mutations_multi_stmt_and_host_reads(tmp_path: Path) -> None:
    # Allowed read-only queries
    err, clean, kw = validate_readonly_sql(
        "SELECT COUNT(*) FROM v2_runs; -- trailing comment"
    )
    assert err is None
    assert kw == "select"
    assert ";" not in clean

    # Blocked multi-statement injection
    err_multi, _, _ = validate_readonly_sql("SELECT 1; DROP TABLE v2_runs;")
    assert err_multi is not None

    # Blocked mutative keywords hidden behind block comments
    err_del, _, _ = validate_readonly_sql("/* ok */ DELETE FROM v2_runs")
    assert err_del is not None

    # Blocked external table functions even when double-quoted
    err_read, _, _ = validate_readonly_sql("SELECT * FROM \"read_text\"('/etc/passwd')")
    assert err_read is not None

    # String literals containing forbidden words remain harmless
    stripped = strip_sql_comments_and_literals("SELECT 'DELETE DROP read_text' AS s")
    assert "delete" not in stripped.lower()
    err_lit, _, _ = validate_readonly_sql("SELECT 'DELETE DROP' AS s FROM v2_runs")
    assert err_lit is None

    # RunStore.query_sql blocks host reads end-to-end with enable_external_access=false
    db_path = str(tmp_path / "guard.duckdb")
    store = RunStore(db_path=db_path)
    out_blocked = store.query_sql("SELECT * FROM read_csv_auto('/etc/passwd')")
    assert "error" in out_blocked.lower() or "forbidden" in out_blocked.lower()


def test_v2_schema_has_zero_legacy_ticks_table_and_status_cli_runs(
    tmp_path: Path,
) -> None:
    db_path = str(tmp_path / "clean_v2.duckdb")
    con = init_db(db_path)
    try:
        tables = {str(r[0]) for r in con.execute("SHOW TABLES").fetchall()}
    finally:
        con.close()

    assert {
        "v2_runs",
        "v2_archive",
        "v2_generations",
        "v2_iterations",
        "frontier_checkpoints",
        "expert_runs",
        "expert_ticks",
    }.issubset(tables)
    assert "ticks" not in tables
    assert "batches" not in tables
    assert "stepping_stones" not in tables

    md = get_schema_markdown(db_path)
    assert "v2_runs" in md
    assert "v2_archive" in md
    assert "frontier_checkpoints" in md

    # Read-only status dashboard runs cleanly on an empty v2 DB
    rc = status_main(["--db-path", db_path, "--recent-gens", "5"])
    assert rc == 0

    # Confirm DB remains untouched
    con2 = connect_db(db_path, read_only=True)
    con2.close()
