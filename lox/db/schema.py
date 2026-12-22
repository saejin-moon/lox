"""
Lean LOX DuckDB Schema ("Hard Code Nothing").

Stores ONLY lean episode telemetry + verified external knowledge:
- `runs`: O(1) per-episode summaries + compact C replay `action_bytes` & `step_byte_offsets` (ZERO `ticks` table bloat)
- `archive`: Parallel Tempering Archive (`cold_trunk`, `hot_replica`, diverse `frontier_*` slots)
- `frontier_checkpoints`: Adapter-agnostic verified checkpoints (`source='self'` & `source='reference'`)
- `generations` & `iterations`: Per-generation / per-iteration synthesis telemetry & token spend
- `expert_runs` & `expert_ticks`: Real ingested human/ttyrec NetHack runs (read-only strategy reference)
- `llm_cost_rates`: Optional provider token cost table
"""

from __future__ import annotations

import logging
import os
import re
import threading
import time

import duckdb

_LOG = logging.getLogger(__name__)

DEFAULT_DB_PATH = "data/lox.duckdb"
_DB_CONN_LOCK = threading.RLock()
_DB_INIT_LOCK = threading.Lock()
_INITIALIZED_DBS: dict[str, tuple[int, int]] = {}


def _db_file_sig(abs_path: str) -> tuple[int, int] | None:
    try:
        st = os.stat(abs_path)
        return (int(st.st_dev), int(st.st_ino))
    except OSError:
        return None


def is_db_initialized(db_path: str) -> bool:
    """True only if `abs_path` exists on disk and matches the (dev, inode) initialized in this process."""
    abs_path = os.path.abspath(db_path)
    recorded = _INITIALIZED_DBS.get(abs_path)
    if recorded is None:
        return False
    cur = _db_file_sig(abs_path)
    if cur is None or cur != recorded:
        _INITIALIZED_DBS.pop(abs_path, None)
        return False
    return True


def connect_db(
    db_path: str = DEFAULT_DB_PATH,
    read_only: bool = False,
    retries: int = 8,
) -> duckdb.DuckDBPyConnection:
    """
    Connects to DuckDB with exponential backoff while honoring `read_only=True`.
    When this process already initialized `db_path` in read-write mode, opens a
    read-write MVCC connection so concurrent reads and writes never collide on
    DuckDB's per-process configuration rule.
    """
    abs_path = os.path.abspath(db_path)
    if not read_only:
        os.makedirs(os.path.dirname(abs_path) or ".", exist_ok=True)
    elif not os.path.exists(db_path):
        raise FileNotFoundError(f"DuckDB database does not exist: {db_path}")

    effective_ro = bool(read_only) and (not is_db_initialized(abs_path))

    delay = 0.05
    last_err: Exception | None = None
    for attempt in range(retries):
        with _DB_CONN_LOCK:
            try:
                if effective_ro:
                    try:
                        return duckdb.connect(db_path, read_only=True)
                    except Exception as ro_exc:
                        if "different configuration" in str(ro_exc).lower():
                            return duckdb.connect(db_path, read_only=False)
                        raise
                return duckdb.connect(db_path, read_only=False)
            except Exception as exc:
                last_err = exc
        if attempt < retries - 1:
            time.sleep(delay)
            delay = min(1.0, delay * 2.0)
    raise RuntimeError(f"Failed to connect to DuckDB at {db_path}: {last_err}")


SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS runs (
    run_id VARCHAR PRIMARY KEY,
    cohort_id VARCHAR DEFAULT '',
    generation INTEGER DEFAULT 0,
    policy_hash VARCHAR,
    seed INTEGER,
    primary_metric DOUBLE,
    aux_metrics_json TEXT DEFAULT '{}',
    steps INTEGER DEFAULT 0,
    terminal_reason VARCHAR DEFAULT 'horizon',
    penultimate_state_json TEXT DEFAULT '{}',
    action_hist_json TEXT DEFAULT '{}',
    fn_call_counts_json TEXT DEFAULT '{}',
    entropy_collapse_step INTEGER,
    action_bytes BLOB,
    step_byte_offsets BLOB,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS archive (
    slot_key VARCHAR PRIMARY KEY,
    policy_hash VARCHAR,
    policy_code TEXT,
    skills_json TEXT DEFAULT '{}',
    primary_metric DOUBLE DEFAULT 0.0,
    p95_primary DOUBLE DEFAULT 0.0,
    total_loc INTEGER DEFAULT 0,
    generation INTEGER DEFAULT 0,
    gens_since_promotion INTEGER DEFAULT 0,
    promotions_since_purify INTEGER DEFAULT 0,
    track VARCHAR DEFAULT 'COLD',
    label VARCHAR DEFAULT '',
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS frontier_checkpoints (
    ckpt_id VARCHAR PRIMARY KEY,
    source VARCHAR NOT NULL,
    source_label VARCHAR DEFAULT '',
    source_run_id VARCHAR NOT NULL,
    payload_kind VARCHAR NOT NULL,
    env_id VARCHAR NOT NULL,
    options_fingerprint VARCHAR NOT NULL,
    seed BIGINT,
    step_idx INTEGER NOT NULL,
    byte_offset INTEGER,
    blob BLOB NOT NULL,
    warmup_offsets_json TEXT DEFAULT '[]',
    primary_metric_at_ckpt DOUBLE NOT NULL,
    novelty_key VARCHAR DEFAULT '',
    hazard_cluster_id VARCHAR,
    created_gen INTEGER DEFAULT 0,
    replay_verified BOOLEAN DEFAULT FALSE,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS generations (
    gen_idx INTEGER PRIMARY KEY,
    mode VARCHAR NOT NULL,
    track VARCHAR NOT NULL,
    parent_hash VARCHAR NOT NULL,
    baseline_mean_primary DOUBLE DEFAULT 0.0,
    target_cliff_id VARCHAR DEFAULT '',
    strategic_brief TEXT DEFAULT '',
    contract_code TEXT DEFAULT '',
    inner_iterations INTEGER DEFAULT 0,
    inner_exit_reason VARCHAR DEFAULT '',
    checkpoints_evaluated INTEGER DEFAULT 0,
    promoted BOOLEAN DEFAULT FALSE,
    hot_updated BOOLEAN DEFAULT FALSE,
    verdicts_json TEXT DEFAULT '[]',
    usage_json TEXT DEFAULT '{}',
    cold_benchmark_primary DOUBLE,
    cold_benchmark_p95 DOUBLE,
    gen0_benchmark_primary DOUBLE,
    gen0_benchmark_p95 DOUBLE,
    cold_vs_gen0_delta DOUBLE,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS iterations (
    event_id VARCHAR PRIMARY KEY,
    gen_idx INTEGER NOT NULL,
    iteration INTEGER NOT NULL,
    workspace_changed BOOLEAN DEFAULT FALSE,
    turns_used INTEGER DEFAULT 0,
    policy_hash_before VARCHAR DEFAULT '',
    policy_hash_after VARCHAR DEFAULT '',
    hypotheses_json TEXT DEFAULT '[]',
    evidence_tools_json TEXT DEFAULT '[]',
    tool_trace_json TEXT DEFAULT '[]',
    coder_notes TEXT DEFAULT '',
    validation_ok BOOLEAN,
    validation_error TEXT DEFAULT '',
    dev_mean_primary DOUBLE,
    dev_collapses INTEGER DEFAULT 0,
    contract_passed BOOLEAN,
    contract_score DOUBLE,
    contract_details TEXT DEFAULT '',
    contract_error TEXT DEFAULT '',
    auditor_raw_findings_json TEXT DEFAULT '[]',
    auditor_verified_findings_json TEXT DEFAULT '[]',
    auditor_raw_text TEXT DEFAULT '',
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS expert_runs (
    run_id VARCHAR PRIMARY KEY,
    source VARCHAR,
    player VARCHAR,
    role VARCHAR,
    depth INTEGER,
    max_depth INTEGER,
    score BIGINT,
    turns INTEGER,
    xp_level INTEGER,
    final_hp INTEGER,
    max_hp INTEGER,
    final_ac INTEGER,
    gold INTEGER,
    end_reason VARCHAR,
    death_message VARCHAR,
    summary_digest TEXT,
    game_log TEXT,
    milestones_json VARCHAR,
    dumplog_text TEXT
);

CREATE TABLE IF NOT EXISTS expert_ticks (
    run_id VARCHAR,
    turn INTEGER,
    step_idx INTEGER,
    depth INTEGER,
    dungeon_num INTEGER,
    hp INTEGER,
    max_hp INTEGER,
    ac INTEGER,
    xp_level INTEGER,
    score BIGINT,
    gold INTEGER,
    hunger_state INTEGER,
    x INTEGER,
    y INTEGER,
    action VARCHAR,
    message VARCHAR,
    inventory_summary VARCHAR,
    event_flags VARCHAR
);

CREATE TABLE IF NOT EXISTS llm_cost_rates (
    model_pattern VARCHAR PRIMARY KEY,
    input_usd_per_1m DOUBLE NOT NULL,
    output_usd_per_1m DOUBLE NOT NULL,
    reasoning_usd_per_1m DOUBLE NOT NULL,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
"""


_LEGACY_TABLE_RENAMES: tuple[tuple[str, str], ...] = (
    ("v2_runs", "runs"),
    ("v2_archive", "archive"),
    ("v2_generations", "generations"),
    ("v2_iterations", "iterations"),
)


def init_db(db_path: str = DEFAULT_DB_PATH) -> duckdb.DuckDBPyConnection:
    """Initializes the lean LOX DuckDB database (idempotent, process-cached)."""
    abs_path = os.path.abspath(db_path)
    if is_db_initialized(abs_path):
        return connect_db(db_path, read_only=False)

    with _DB_INIT_LOCK:
        if is_db_initialized(abs_path):
            return connect_db(db_path, read_only=False)
        con = connect_db(db_path, read_only=False)
        existing_tables = {str(r[0]) for r in con.execute("SHOW TABLES").fetchall()}
        for old_tbl, new_tbl in _LEGACY_TABLE_RENAMES:
            if old_tbl in existing_tables and new_tbl not in existing_tables:
                con.execute(f"ALTER TABLE {old_tbl} RENAME TO {new_tbl}")
                existing_tables.discard(old_tbl)
                existing_tables.add(new_tbl)
        con.execute(SCHEMA_SQL)
        try:
            con.execute(
                "ALTER TABLE archive ADD COLUMN IF NOT EXISTS promotions_since_purify INTEGER DEFAULT 0"
            )
            for gen_col in (
                "cold_benchmark_primary DOUBLE",
                "cold_benchmark_p95 DOUBLE",
                "gen0_benchmark_primary DOUBLE",
                "gen0_benchmark_p95 DOUBLE",
                "cold_vs_gen0_delta DOUBLE",
            ):
                con.execute(
                    f"ALTER TABLE generations ADD COLUMN IF NOT EXISTS {gen_col}"
                )
        except Exception as exc:
            _LOG.warning("schema migration warning: %s", exc)
        sig = _db_file_sig(abs_path)
        if sig is not None:
            _INITIALIZED_DBS[abs_path] = sig
        return con


def get_schema_markdown(db_path: str | None = None) -> str:
    """Renders compact DuckDB schema documentation derived directly from `SCHEMA_SQL`."""
    parsed_tables: dict[str, list[tuple[str, str]]] = {}
    for m in re.finditer(
        r"CREATE\s+TABLE\s+IF\s+NOT\s+EXISTS\s+([a-zA-Z0-9_]+)\s*\((.*?)\);",
        SCHEMA_SQL,
        flags=re.DOTALL | re.IGNORECASE,
    ):
        t_name = m.group(1)
        cols: list[tuple[str, str]] = []
        for raw_ln in m.group(2).splitlines():
            ln = raw_ln.strip().rstrip(",")
            if not ln or ln.startswith("--"):
                continue
            parts = ln.split()
            if len(parts) >= 2:
                cols.append((parts[0], parts[1]))
        parsed_tables[t_name] = cols

    if db_path and os.path.exists(db_path):
        try:
            con = connect_db(db_path, read_only=True)
            try:
                for t_row in con.execute("SHOW TABLES").fetchall():
                    t_nm = str(t_row[0])
                    if t_nm in parsed_tables:
                        live_cols = [
                            (str(r[1]), str(r[2]))
                            for r in con.execute(
                                f"PRAGMA table_info('{t_nm}')"
                            ).fetchall()
                        ]
                        if live_cols:
                            parsed_tables[t_nm] = live_cols
            finally:
                con.close()
        except Exception as exc:
            _LOG.warning("get_schema_markdown failed inspecting %s: %s", db_path, exc)

    def _fmt_cols(t_name: str, drop: set[str] | None = None) -> str:
        cols = parsed_tables.get(t_name, [])
        skip = drop or set()
        return ", ".join(f"`{c}`" for c, _ in cols if c not in skip)

    extra_notes: list[str] = [
        "- Note: `basediag_*` and `cf:*` runs live in the in-memory ring buffer (inspect with `trace_window` / `python_slice_logs`, NOT `query_runs_sql`)."
    ]
    if db_path and os.path.exists(db_path):
        try:
            con = connect_db(db_path, read_only=True)
            try:
                et_row = con.execute("SELECT COUNT(*) FROM expert_ticks").fetchone()
                if et_row is not None and int(et_row[0]) == 0:
                    extra_notes.append(
                        "- Note: `expert_ticks` is empty (0 rows) in this DB; use `query_real_experts` for `expert_runs` digests."
                    )
            finally:
                con.close()
        except Exception as exc:
            _LOG.warning("get_schema_markdown failed counting expert_ticks: %s", exc)

    return "\n".join(
        [
            "### LOX DuckDB Schema (`query_runs_sql`)",
            f"- `runs`: {_fmt_cols('runs', {'action_bytes', 'step_byte_offsets'})}.",
            f"- `archive`: {_fmt_cols('archive', {'policy_code', 'skills_json'})}.",
            f"- `frontier_checkpoints`: {_fmt_cols('frontier_checkpoints', {'blob', 'warmup_offsets_json'})}.",
            f"- `generations`: {_fmt_cols('generations', {'contract_code'})}.",
            f"- `iterations`: {_fmt_cols('iterations', {'tool_trace_json', 'auditor_raw_text'})}.",
            f"- `expert_runs`: {_fmt_cols('expert_runs')}.",
            f"- `expert_ticks`: {_fmt_cols('expert_ticks')}.",
            *extra_notes,
        ]
    )


__all__ = [
    "DEFAULT_DB_PATH",
    "SCHEMA_SQL",
    "connect_db",
    "get_schema_markdown",
    "init_db",
    "is_db_initialized",
]
