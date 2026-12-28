"""Minimal DuckDB persistence store (zero `ticks` table) + read-only SQL guard."""

from __future__ import annotations

import json
import logging
import os
import re
from pathlib import Path
from typing import Any

import duckdb

from ox.types import (
    EpisodeRecord,
    compress_blob,
    decompress_blob,
)

_LOG = logging.getLogger(__name__)
DEFAULT_DB_PATH = "data/ox.duckdb"

_SCHEMA_SQL = """\
CREATE TABLE IF NOT EXISTS runs (
    run_id TEXT PRIMARY KEY,
    cohort_id TEXT,
    generation INTEGER,
    policy_hash TEXT,
    seed INTEGER,
    depth DOUBLE,
    score DOUBLE,
    xp_level INTEGER,
    dungeons_seen INTEGER,
    steps INTEGER,
    turns INTEGER,
    terminal_reason TEXT,
    end_state_json TEXT,
    action_hist_json TEXT,
    exception_msg TEXT,
    collapse_step INTEGER,
    action_bytes BLOB,
    step_offsets BLOB,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS archive (
    slot_key TEXT PRIMARY KEY,
    policy_hash TEXT,
    policy_code TEXT,
    skills_json TEXT,
    vector_json TEXT,
    total_sloc INTEGER,
    generation INTEGER,
    gens_since_promotion INTEGER DEFAULT 0,
    promotions_since_distill INTEGER DEFAULT 0,
    label TEXT,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS generations (
    gen_idx INTEGER PRIMARY KEY,
    mode TEXT,
    parent_slot TEXT,
    parent_hash TEXT,
    target_module TEXT,
    brief TEXT,
    builder_turns INTEGER,
    builder_notes TEXT,
    promoted BOOLEAN,
    promoted_slot TEXT,
    gate_json TEXT,
    vector_json TEXT,
    usage_json TEXT,
    bench_depth DOUBLE,
    bench_p90 DOUBLE,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
"""

_FORBIDDEN_SQL = re.compile(
    r"\b(insert|update|delete|drop|alter|truncate|create|attach|detach|copy|merge|export|import|install|load|set|pragma|call|vacuum|checkpoint|prepare|execute)\b",
    re.IGNORECASE,
)
_FORBIDDEN_FN = re.compile(
    r"\b(read_text|read_csv|read_csv_auto|read_parquet|read_json|read_json_auto|read_ndjson|read_ndjson_auto|read_xlsx|read_blob|sniff_csv|parse_path|glob|http_get|getenv|current_setting|duckdb_secrets|duckdb_settings|duckdb_databases|duckdb_tables|duckdb_functions|duckdb_columns|sqlite_master|information_schema)\b",
    re.IGNORECASE,
)


def _strip_sql(sql: str) -> str:
    """Single-pass SQL comment/literal stripper handling nested /* */ and dollar-quotes."""
    out: list[str] = []
    i = 0
    n = len(sql)
    while i < n:
        ch = sql[i]
        nxt = sql[i + 1] if i + 1 < n else ""
        if ch == "-" and nxt == "-":
            i += 2
            while i < n and sql[i] != "\n":
                i += 1
            out.append(" ")
            continue
        if ch == "/" and nxt == "*":
            depth = 1
            i += 2
            while i < n and depth > 0:
                if i + 1 < n and sql[i] == "/" and sql[i + 1] == "*":
                    depth += 1
                    i += 2
                elif i + 1 < n and sql[i] == "*" and sql[i + 1] == "/":
                    depth -= 1
                    i += 2
                else:
                    i += 1
            out.append(" ")
            continue
        if ch == "'":
            i += 1
            while i < n:
                if sql[i] == "'":
                    if i + 1 < n and sql[i + 1] == "'":
                        i += 2
                        continue
                    i += 1
                    break
                i += 1
            out.append("''")
            continue
        if ch == '"':
            i += 1
            ident: list[str] = []
            while i < n:
                if sql[i] == '"':
                    if i + 1 < n and sql[i + 1] == '"':
                        ident.append('"')
                        i += 2
                        continue
                    i += 1
                    break
                ident.append(sql[i])
                i += 1
            raw_id = "".join(ident)
            out.append(f" {raw_id} " if _FORBIDDEN_FN.search(raw_id) else '""')
            continue
        if ch == "$":
            m = re.match(r"\$[A-Za-z_0-9]*\$", sql[i:])
            if m:
                tag = m.group(0)
                end_i = sql.find(tag, i + len(tag))
                i = n if end_i == -1 else end_i + len(tag)
                out.append("''")
                continue
        out.append(ch)
        i += 1
    return "".join(out)


def validate_readonly_sql(sql: str) -> str | None:
    s = str(sql or "").strip()
    if not s:
        return "Error: empty SQL query."
    body = _strip_sql(s).rstrip().removesuffix(";")
    if ";" in body:
        return "Error: only a single read-only SQL statement is allowed."
    if not re.match(r"^\s*\(*\s*(select|with|describe|show)\b", body, re.IGNORECASE):
        return "Error: query must start with SELECT/WITH/DESCRIBE/SHOW."
    if _FORBIDDEN_SQL.search(body):
        return "Error: mutative/admin SQL keyword forbidden."
    if _FORBIDDEN_FN.search(body):
        return "Error: external/system table or metadata function forbidden."
    return None


class OxStore:
    """Lean DuckDB store for OX runs, archive, and generation history."""

    def __init__(self, db_path: str = DEFAULT_DB_PATH) -> None:
        self.db_path = str(db_path)
        Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        con = self.connect(read_only=False)
        try:
            con.execute(_SCHEMA_SQL)
        finally:
            con.close()

    def connect(self, *, read_only: bool = False) -> duckdb.DuckDBPyConnection:
        return duckdb.connect(self.db_path, read_only=read_only)

    def save_runs(
        self,
        episodes: list[EpisodeRecord],
        *,
        cohort_id: str,
        generation: int,
        store_replay: bool = True,
    ) -> None:
        if not episodes:
            return
        con = self.connect(read_only=False)
        try:
            rows = [
                (
                    e.run_id,
                    str(cohort_id),
                    int(generation),
                    e.policy_hash,
                    int(e.seed),
                    float(e.depth),
                    float(e.score),
                    int(e.xp_level),
                    int(e.dungeons_seen),
                    int(e.steps),
                    int(e.turns),
                    str(e.terminal_reason),
                    e.end_state_json(),
                    e.action_hist_json(),
                    str(e.exception_msg)[:500],
                    e.collapse_step,
                    compress_blob(e.action_bytes) if store_replay else b"",
                    compress_blob(e.step_offsets) if store_replay else b"",
                )
                for e in episodes
            ]
            con.executemany(
                """
                INSERT OR REPLACE INTO runs (
                    run_id, cohort_id, generation, policy_hash, seed,
                    depth, score, xp_level, dungeons_seen, steps, turns,
                    terminal_reason, end_state_json, action_hist_json,
                    exception_msg, collapse_step, action_bytes, step_offsets
                ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                """,
                rows,
            )
        finally:
            con.close()

    def get_run(self, run_id: str) -> EpisodeRecord | None:
        con = self.connect(read_only=True)
        try:
            row = con.execute(
                """
                SELECT run_id, policy_hash, seed, depth, score, xp_level, dungeons_seen,
                       steps, turns, terminal_reason, end_state_json, action_hist_json,
                       exception_msg, collapse_step, action_bytes, step_offsets
                FROM runs WHERE run_id = ? LIMIT 1
                """,
                [str(run_id)],
            ).fetchone()
        finally:
            con.close()
        if row is None:
            return None
        return EpisodeRecord(
            run_id=str(row[0]),
            policy_hash=str(row[1]),
            seed=int(row[2]),
            depth=float(row[3]),
            score=float(row[4]),
            xp_level=int(row[5]),
            dungeons_seen=int(row[6]),
            steps=int(row[7]),
            turns=int(row[8]),
            terminal_reason=str(row[9]),
            end_state=json.loads(str(row[10] or "{}")),
            action_hist=json.loads(str(row[11] or "{}")),
            exception_msg=str(row[12] or ""),
            collapse_step=None if row[13] is None else int(row[13]),
            action_bytes=decompress_blob(bytes(row[14] or b"")),
            step_offsets=decompress_blob(bytes(row[15] or b"")),
        )

    def save_generation(
        self,
        *,
        gen_idx: int,
        mode: str,
        parent_slot: str,
        parent_hash: str,
        target_module: str,
        brief: str,
        builder_turns: int,
        builder_notes: str,
        promoted: bool,
        promoted_slot: str,
        gate: dict[str, Any],
        vector: dict[str, Any],
        usage: dict[str, Any],
        bench_depth: float | None = None,
        bench_p90: float | None = None,
    ) -> None:
        con = self.connect(read_only=False)
        try:
            con.execute(
                """
                INSERT OR REPLACE INTO generations (
                    gen_idx, mode, parent_slot, parent_hash, target_module, brief,
                    builder_turns, builder_notes, promoted, promoted_slot,
                    gate_json, vector_json, usage_json, bench_depth, bench_p90
                ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                """,
                [
                    int(gen_idx),
                    str(mode),
                    str(parent_slot),
                    str(parent_hash),
                    str(target_module),
                    str(brief)[:4000],
                    int(builder_turns),
                    str(builder_notes)[:4000],
                    bool(promoted),
                    str(promoted_slot),
                    json.dumps(gate),
                    json.dumps(vector),
                    json.dumps(usage),
                    bench_depth,
                    bench_p90,
                ],
            )
        finally:
            con.close()

    def recent_history(self, limit: int = 10) -> str:
        if not os.path.exists(self.db_path):
            return "(no prior generations)"
        con = self.connect(read_only=True)
        try:
            rows = con.execute(
                """
                SELECT gen_idx, mode, parent_slot, parent_hash, target_module,
                       promoted, promoted_slot, gate_json, vector_json, bench_depth, brief
                FROM generations ORDER BY gen_idx DESC LIMIT ?
                """,
                [max(1, int(limit))],
            ).fetchall()
        finally:
            con.close()
        if not rows:
            return "(no prior generations)"
        lines = ["gen|mode|parent|mod|outcome|depth|bench|gate|brief"]
        for gi, md, pslot, ph, tmod, prom, prslot, gj, vj, bd, brief in reversed(rows):
            g = json.loads(str(gj or "{}"))
            v = json.loads(str(vj or "{}"))
            out = f"PROM({prslot})" if prom else "REJ"
            d_s = f"{v.get('mean_depth', 0.0):.2f}" if isinstance(v, dict) else "-"
            b_s = f"{float(bd):.2f}" if bd is not None else "-"
            g_s = f"d={g.get('mean_delta', 0.0):+.2f} n={g.get('n_pairs', 0)} {g.get('reason', '')[:40]}"
            b_short = str(brief or "").replace("\n", " ").replace("|", "/")[:140]
            lines.append(
                f"G{gi}|{md}|{pslot}:{str(ph)[:6]}|{tmod or '-'}|{out}|{d_s}|{b_s}|{g_s}|{b_short}"
            )
        return "\n".join(lines)

    def query_sql(self, sql: str, max_rows: int = 40) -> str:
        err = validate_readonly_sql(sql)
        if err is not None:
            return err
        clean = sql.strip().rstrip(";")
        stripped_low = _strip_sql(clean).lower()
        is_select = bool(re.match(r"^\s*\(*\s*(select|with)\b", stripped_low))
        if is_select and not re.search(r"\blimit\b", stripped_low):
            clean = f"{clean} LIMIT {int(max_rows)}"
        con = duckdb.connect(
            self.db_path, read_only=True, config={"enable_external_access": False}
        )
        try:
            cur = con.execute(clean)
            cols = [d[0] for d in (cur.description or ())]
            rows = cur.fetchmany(int(max_rows))
            if not cols:
                return "(no columns)"
            out = [" | ".join(cols), " | ".join("---" for _ in cols)]
            for r in rows:
                out.append(" | ".join(str(x)[:120].replace("\n", " ") for x in r))
            if not rows:
                out.append("(0 rows)")
            return "\n".join(out)
        except Exception as exc:
            return f"Error: {type(exc).__name__}: {exc}"
        finally:
            con.close()

    def schema_markdown(self) -> str:
        return "\n".join(
            [
                "### OX DuckDB Schema (`query_sql`)",
                "- `runs`: run_id, cohort_id, generation, policy_hash, seed, depth, score, xp_level, dungeons_seen, steps, turns, terminal_reason, end_state_json, action_hist_json, exception_msg, collapse_step",
                "- `archive`: slot_key, policy_hash, total_sloc, generation, label",
                "- `generations`: gen_idx, mode, parent_slot, parent_hash, target_module, brief, builder_turns, promoted, promoted_slot, gate_json, vector_json, bench_depth",
            ]
        )

    def next_gen_idx(self) -> int:
        if not os.path.exists(self.db_path):
            return 1
        con = self.connect(read_only=True)
        try:
            row = con.execute("SELECT MAX(gen_idx) FROM generations").fetchone()
            return int(row[0]) + 1 if (row is not None and row[0] is not None) else 1
        finally:
            con.close()

    def load_last_usage(self) -> dict[str, Any]:
        if not os.path.exists(self.db_path):
            return {}
        con = self.connect(read_only=True)
        try:
            row = con.execute(
                "SELECT usage_json FROM generations ORDER BY gen_idx DESC LIMIT 1"
            ).fetchone()
            if row is None or not row[0]:
                return {}
            parsed = json.loads(str(row[0]))
            return parsed if isinstance(parsed, dict) else {}
        finally:
            con.close()
