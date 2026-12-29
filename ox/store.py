"""Lean DuckDB persistence store for OX v2 (runs, archive, generations, snapshots, knowledge, tuning)."""

from __future__ import annotations

import hashlib
import json
import os
import re
import threading
from pathlib import Path
from typing import Any

import duckdb

from ox.types import (
    EpisodeRecord,
    FactRecord,
    SnapshotRecord,
    compress_blob,
    decompress_blob,
)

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
    osc_count INTEGER DEFAULT 0,
    terminal_reason TEXT,
    end_state_json TEXT,
    action_hist_json TEXT,
    skill_stats_json TEXT,
    exception_msg TEXT,
    action_bytes BLOB,
    step_offsets BLOB,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS archive (
    slot_key TEXT PRIMARY KEY,
    policy_hash TEXT,
    policy_code TEXT,
    skills_json TEXT,
    params_json TEXT,
    vector_json TEXT,
    descriptor_json TEXT,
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
    hypotheses_json TEXT,
    selected_summary TEXT,
    promoted BOOLEAN,
    promoted_slot TEXT,
    gate_json TEXT,
    vector_json TEXT,
    usage_json TEXT,
    bench_depth DOUBLE,
    bench_p90 DOUBLE,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS snapshots (
    snap_id TEXT PRIMARY KEY,
    policy_hash TEXT,
    generation INTEGER,
    seed INTEGER,
    step INTEGER,
    dnum INTEGER,
    dlevel INTEGER,
    depth DOUBLE,
    hp_frac DOUBLE,
    hunger_state INTEGER,
    reason TEXT,
    action_bytes BLOB,
    step_offsets BLOB,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS knowledge (
    fact_id TEXT PRIMARY KEY,
    text TEXT,
    evidence_run_id TEXT,
    evidence_step INTEGER,
    verified BOOLEAN,
    created_gen INTEGER,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS tuning_runs (
    tune_id TEXT PRIMARY KEY,
    generation INTEGER,
    policy_hash TEXT,
    evals INTEGER,
    base_dev_score DOUBLE,
    best_dev_score DOUBLE,
    best_params_json TEXT,
    promoted BOOLEAN,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS epochs (
    epoch_idx INTEGER PRIMARY KEY,
    start_gen INTEGER,
    end_gen INTEGER,
    mode TEXT,
    policy_hash TEXT,
    total_sloc INTEGER,
    bench_depth DOUBLE,
    peak_depth DOUBLE,
    vector_json TEXT,
    action_summary TEXT,
    retro_md TEXT,
    promoted BOOLEAN,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS llm_calls (
    call_id TEXT PRIMARY KEY,
    generation INTEGER,
    role TEXT,
    provider TEXT,
    model TEXT,
    prompt_tokens INTEGER,
    cached_tokens INTEGER,
    completion_tokens INTEGER,
    reasoning_tokens INTEGER,
    cost_usd DOUBLE,
    finish_reason TEXT,
    aborted BOOLEAN DEFAULT FALSE,
    elapsed_secs DOUBLE,
    reasoning_text TEXT,
    content_text TEXT,
    tool_calls_json TEXT,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
"""

_FORBIDDEN_SQL = re.compile(
    r"\b(insert|update|delete|drop|alter|truncate|create|attach|detach|copy|merge|export|import|install|load|set|pragma|call|vacuum|checkpoint|prepare|execute)\b",
    re.IGNORECASE,
)
_CHANGELOG_FACT_RE = re.compile(
    r"(\b(params?|options?|implemented|patched|refactored|i added|we added|now scales|now returns)\b|"
    r"[A-Za-z_]+Option\b|\.py\b|\.(step|score|can_run)\s*\()",
    re.IGNORECASE,
)


def _is_policy_changelog_note(text: str) -> bool:
    return bool(_CHANGELOG_FACT_RE.search(text))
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
                if sql[i] == "/" and i + 1 < n and sql[i + 1] == "*":
                    depth += 1
                    i += 2
                elif sql[i] == "*" and i + 1 < n and sql[i + 1] == "/":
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
            j = i + 1
            while j < n and sql[j] != '"':
                j += 1
            out.append(sql[i : min(n, j + 1)].replace('"', " "))
            i = j + 1
            continue
        if ch == "$":
            m_tag = re.match(r"\$[A-Za-z_0-9]*\$", sql[i:])
            if m_tag:
                tag = m_tag.group(0)
                end = sql.find(tag, i + len(tag))
                i = n if end < 0 else end + len(tag)
                out.append("''")
                continue
        out.append(ch)
        i += 1
    return "".join(out)


def validate_readonly_sql(sql: str) -> str | None:
    clean = str(sql or "").strip()
    if not clean:
        return "Error: SQL query is empty."
    stripped = _strip_sql(clean).strip()
    if not stripped:
        return "Error: SQL query is empty."
    if ";" in stripped.rstrip(";"):
        return "Error: only a single read-only SQL statement is allowed."
    if _FORBIDDEN_SQL.search(stripped):
        return "Error: mutating or DDL SQL keyword is forbidden."
    if _FORBIDDEN_FN.search(stripped):
        return "Error: external-access or catalog function is forbidden."
    if not re.match(r"^\s*\(*\s*(select|with|show|describe|explain)\b", stripped, re.IGNORECASE):
        return "Error: only SELECT/WITH/SHOW/DESCRIBE/EXPLAIN queries are allowed."
    return None


class OxStore:
    """Thin persistent DuckDB store for OX v2."""

    def __init__(self, db_path: str = DEFAULT_DB_PATH) -> None:
        self.db_path = str(db_path)
        self._lock = threading.RLock()
        Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self.init_schema()

    def connect(self, *, read_only: bool = False) -> duckdb.DuckDBPyConnection:
        return duckdb.connect(
            self.db_path,
            read_only=read_only,
            config={"enable_external_access": False},
        )

    def init_schema(self) -> None:
        con = self.connect(read_only=False)
        try:
            con.execute(_SCHEMA_SQL)
        finally:
            con.close()

    def save_runs(
        self,
        episodes: list[EpisodeRecord],
        *,
        cohort_id: str,
        generation: int,
        store_replay: bool = False,
    ) -> None:
        if not episodes:
            return
        rows = [
            (
                ep.run_id,
                cohort_id,
                int(generation),
                ep.policy_hash,
                int(ep.seed),
                float(ep.depth),
                float(ep.score),
                int(ep.xp_level),
                int(ep.dungeons_seen),
                int(ep.steps),
                int(ep.turns),
                int(ep.osc_count),
                str(ep.terminal_reason),
                json.dumps(ep.end_state),
                json.dumps(ep.action_hist),
                json.dumps(ep.skill_stats),
                str(ep.exception_msg)[:1000],
                compress_blob(ep.action_bytes) if store_replay else b"",
                compress_blob(ep.step_offsets) if store_replay else b"",
            )
            for ep in episodes
        ]
        with self._lock:
            con = self.connect(read_only=False)
            try:
                con.executemany(
                    """
                    INSERT OR REPLACE INTO runs (
                        run_id, cohort_id, generation, policy_hash, seed, depth, score,
                        xp_level, dungeons_seen, steps, turns, osc_count, terminal_reason,
                        end_state_json, action_hist_json, skill_stats_json, exception_msg,
                        action_bytes, step_offsets
                    ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                    """,
                    rows,
                )
            finally:
                con.close()

    def get_run(self, run_id: str) -> EpisodeRecord | None:
        with self._lock:
            con = self.connect(read_only=True)
            try:
                row = con.execute(
                    """
                    SELECT run_id, policy_hash, seed, depth, score, xp_level, dungeons_seen,
                           steps, turns, osc_count, terminal_reason, end_state_json,
                           action_hist_json, skill_stats_json, exception_msg,
                           action_bytes, step_offsets
                    FROM runs WHERE run_id = ?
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
            osc_count=0 if row[9] is None else int(row[9]),
            terminal_reason=str(row[10]),
            end_state=json.loads(str(row[11] or "{}")),
            action_hist=json.loads(str(row[12] or "{}")),
            skill_stats=json.loads(str(row[13] or "{}")),
            exception_msg=str(row[14] or ""),
            action_bytes=decompress_blob(row[15]),
            step_offsets=decompress_blob(row[16]),
        )

    def save_snapshots(self, snaps: list[SnapshotRecord]) -> None:
        if not snaps:
            return
        rows = [
            (
                s.snap_id,
                s.policy_hash,
                int(s.generation),
                int(s.seed),
                int(s.step),
                int(s.dnum),
                int(s.dlevel),
                float(s.depth),
                float(s.hp_frac),
                int(s.hunger_state),
                s.reason,
                compress_blob(s.action_bytes),
                compress_blob(s.step_offsets),
            )
            for s in snaps
        ]
        with self._lock:
            con = self.connect(read_only=False)
            try:
                con.executemany(
                    """
                    INSERT OR REPLACE INTO snapshots (
                        snap_id, policy_hash, generation, seed, step, dnum, dlevel,
                        depth, hp_frac, hunger_state, reason, action_bytes, step_offsets
                    ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)
                    """,
                    rows,
                )
            finally:
                con.close()

    def get_snapshot(self, snap_id: str) -> SnapshotRecord | None:
        with self._lock:
            con = self.connect(read_only=True)
            try:
                row = con.execute(
                    """
                    SELECT snap_id, policy_hash, generation, seed, step, dnum, dlevel,
                           depth, hp_frac, hunger_state, reason, action_bytes, step_offsets
                    FROM snapshots WHERE snap_id = ?
                    """,
                    [str(snap_id)],
                ).fetchone()
            finally:
                con.close()
        if row is None:
            return None
        return SnapshotRecord(
            snap_id=str(row[0]),
            policy_hash=str(row[1]),
            generation=int(row[2]),
            seed=int(row[3]),
            step=int(row[4]),
            dnum=int(row[5]),
            dlevel=int(row[6]),
            depth=float(row[7]),
            hp_frac=float(row[8]),
            hunger_state=int(row[9]),
            reason=str(row[10]),
            action_bytes=decompress_blob(row[11]),
            step_offsets=decompress_blob(row[12]),
        )

    def list_snapshots(self, *, limit: int = 24, generation: int | None = None) -> list[SnapshotRecord]:
        con = self.connect(read_only=True)
        try:
            if generation is not None:
                rows = con.execute(
                    """
                    SELECT snap_id, policy_hash, generation, seed, step, dnum, dlevel,
                           depth, hp_frac, hunger_state, reason
                    FROM snapshots WHERE generation = ? ORDER BY depth DESC, step DESC LIMIT ?
                    """,
                    [int(generation), max(1, int(limit))],
                ).fetchall()
            else:
                rows = con.execute(
                    """
                    SELECT snap_id, policy_hash, generation, seed, step, dnum, dlevel,
                           depth, hp_frac, hunger_state, reason
                    FROM snapshots ORDER BY generation DESC, depth DESC, step DESC LIMIT ?
                    """,
                    [max(1, int(limit))],
                ).fetchall()
        finally:
            con.close()
        return [
            SnapshotRecord(
                snap_id=str(r[0]),
                policy_hash=str(r[1]),
                generation=int(r[2]),
                seed=int(r[3]),
                step=int(r[4]),
                dnum=int(r[5]),
                dlevel=int(r[6]),
                depth=float(r[7]),
                hp_frac=float(r[8]),
                hunger_state=int(r[9]),
                reason=str(r[10]),
            )
            for r in rows
        ]

    def record_fact(
        self,
        *,
        text: str,
        evidence_run_id: str,
        evidence_step: int,
        created_gen: int,
    ) -> tuple[bool, str]:
        """Witness-gated persistent fact recorder: accepts a valid `run_id` OR `snap_id`."""
        clean = " ".join(str(text or "").strip().split())
        if not clean or len(clean) < 8:
            return False, "Error: fact text must be at least 8 characters."
        if _is_policy_changelog_note(clean):
            return (
                False,
                "Error: `record_fact` is ONLY for objective environment/game mechanics, "
                "NOT policy edits, Option names, PARAMS, or patch summaries.",
            )
        run = self.get_run(evidence_run_id)
        if run is not None:
            if evidence_step < 0 or evidence_step > max(0, run.steps):
                return False, f"Error: evidence_step={evidence_step} out of bounds [0, {run.steps}]."
        else:
            snap = self.get_snapshot(evidence_run_id)
            if snap is None:
                return (
                    False,
                    f"Error: witness `{evidence_run_id}` not found in `runs` or `snapshots`.",
                )
            if evidence_step < 0:
                return False, f"Error: evidence_step={evidence_step} must be >= 0."
        fid = hashlib.blake2b(clean.lower().encode("utf-8"), digest_size=6).hexdigest()
        with self._lock:
            con = self.connect(read_only=False)
            try:
                con.execute(
                    """
                    INSERT OR REPLACE INTO knowledge (
                        fact_id, text, evidence_run_id, evidence_step, verified, created_gen
                    ) VALUES (?,?,?,?,?,?)
                    """,
                    [fid, clean[:360], evidence_run_id, int(evidence_step), True, int(created_gen)],
                )
            finally:
                con.close()
        return True, f"Recorded verified fact `{fid}` (witness: `{evidence_run_id}` @ step {evidence_step})."

    def list_facts(self, *, limit: int = 24) -> list[FactRecord]:
        con = self.connect(read_only=True)
        try:
            rows = con.execute(
                """
                SELECT fact_id, text, evidence_run_id, evidence_step, verified, created_gen
                FROM knowledge ORDER BY created_gen DESC, created_at DESC LIMIT ?
                """,
                [max(1, int(limit))],
            ).fetchall()
        finally:
            con.close()
        return [
            FactRecord(
                fact_id=str(r[0]),
                text=str(r[1]),
                evidence_run_id=str(r[2]),
                evidence_step=int(r[3]),
                verified=bool(r[4]),
                created_gen=int(r[5]),
            )
            for r in rows
        ]

    def render_knowledge_md(self, *, limit: int = 20) -> str:
        facts = [f for f in self.list_facts(limit=limit * 3) if not _is_policy_changelog_note(f.text)][:limit]
        if not facts:
            return "(no verified facts yet — use `record_fact` when you confirm an environment mechanic via trace/SQL)"
        return "\n".join(
            f"- [g{f.created_gen} `{f.evidence_run_id}`@{f.evidence_step}] {f.text}"
            for f in facts
        )

    def save_tuning(
        self,
        *,
        tune_id: str,
        generation: int,
        policy_hash: str,
        evals: int,
        base_dev_score: float,
        best_dev_score: float,
        best_params: dict[str, float | int],
        promoted: bool,
    ) -> None:
        con = self.connect(read_only=False)
        try:
            con.execute(
                """
                INSERT OR REPLACE INTO tuning_runs (
                    tune_id, generation, policy_hash, evals, base_dev_score,
                    best_dev_score, best_params_json, promoted
                ) VALUES (?,?,?,?,?,?,?,?)
                """,
                [
                    tune_id,
                    int(generation),
                    policy_hash,
                    int(evals),
                    float(base_dev_score),
                    float(best_dev_score),
                    json.dumps(best_params, sort_keys=True),
                    bool(promoted),
                ],
            )
        finally:
            con.close()

    def save_generation(
        self,
        *,
        gen_idx: int,
        mode: str,
        parent_slot: str,
        parent_hash: str,
        hypotheses: list[dict[str, Any]],
        selected_summary: str,
        promoted: bool,
        promoted_slot: str,
        gate: dict[str, Any],
        vector: dict[str, Any],
        usage: dict[str, Any],
        bench_depth: float | None,
        bench_p90: float | None,
    ) -> None:
        con = self.connect(read_only=False)
        try:
            con.execute(
                """
                INSERT OR REPLACE INTO generations (
                    gen_idx, mode, parent_slot, parent_hash, hypotheses_json,
                    selected_summary, promoted, promoted_slot, gate_json,
                    vector_json, usage_json, bench_depth, bench_p90
                ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)
                """,
                [
                    int(gen_idx),
                    mode,
                    parent_slot,
                    parent_hash,
                    json.dumps(hypotheses),
                    str(selected_summary)[:4000],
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

    def save_epoch(
        self,
        *,
        epoch_idx: int,
        start_gen: int,
        end_gen: int,
        mode: str,
        policy_hash: str,
        total_sloc: int,
        bench_depth: float | None,
        peak_depth: float,
        vector: dict[str, Any],
        action_summary: str,
        retro_md: str,
        promoted: bool,
    ) -> None:
        with self._lock:
            con = self.connect(read_only=False)
            try:
                con.execute(
                    """
                    INSERT OR REPLACE INTO epochs (
                        epoch_idx, start_gen, end_gen, mode, policy_hash, total_sloc,
                        bench_depth, peak_depth, vector_json, action_summary, retro_md, promoted
                    ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)
                    """,
                    [
                        int(epoch_idx),
                        int(start_gen),
                        int(end_gen),
                        str(mode),
                        str(policy_hash),
                        int(total_sloc),
                        bench_depth,
                        float(peak_depth),
                        json.dumps(vector),
                        str(action_summary)[:600],
                        str(retro_md)[:4000],
                        bool(promoted),
                    ],
                )
            finally:
                con.close()

    def next_epoch_idx(self) -> int:
        if not os.path.exists(self.db_path):
            return 1
        with self._lock:
            con = self.connect(read_only=True)
            try:
                row = con.execute("SELECT MAX(epoch_idx) FROM epochs").fetchone()
                return int(row[0]) + 1 if (row is not None and row[0] is not None) else 1
            finally:
                con.close()

    def render_epochs_md(self, *, limit: int = 8) -> str:
        if not os.path.exists(self.db_path):
            return "(no prior epochs yet)"
        with self._lock:
            con = self.connect(read_only=True)
            try:
                rows = con.execute(
                    """
                    SELECT epoch_idx, start_gen, end_gen, mode, policy_hash, total_sloc,
                           bench_depth, peak_depth, vector_json, action_summary, retro_md, promoted
                    FROM epochs ORDER BY epoch_idx DESC LIMIT ?
                    """,
                    [max(1, int(limit))],
                ).fetchall()
            finally:
                con.close()
        if not rows:
            return "(no prior epochs yet)"
        lines: list[str] = []
        for ep_i, sg, eg, md, ph, sloc, bd, pd, vj, asum, rmd, prom in reversed(rows):
            v = json.loads(str(vj or "{}"))
            bd_s = f"{float(bd):.2f}" if bd is not None else "-"
            status = "PROMOTED" if prom else "REJECTED"
            lines.append(
                f"### Epoch {ep_i} (`{md}`, g{sg}–g{eg}, `{str(ph)[:8]}`, {sloc} SLOC, {status})\n"
                f"- Metrics: bench={bd_s}, peak={float(pd):.2f}, mean_d={v.get('mean_depth', 0.0):.2f}, "
                f"xp={v.get('mean_xp', 0.0):.2f}, score={v.get('mean_score', 0.0):.0f}, stall={v.get('stall_rate', 0.0):.1%}\n"
                f"- Actions: {asum or '-'}"
            )
            if rmd:
                lines.append(f"- Lessons:\n{str(rmd).strip()[:1000]}")
        return "\n\n".join(lines)

    def failed_ideas_summary(self, limit: int = 8) -> str:
        if not os.path.exists(self.db_path):
            return ""
        with self._lock:
            con = self.connect(read_only=True)
            try:
                rows = con.execute(
                    """
                    SELECT gen_idx, gate_json, hypotheses_json
                    FROM generations WHERE promoted = false ORDER BY gen_idx DESC LIMIT ?
                    """,
                    [max(1, int(limit))],
                ).fetchall()
            finally:
                con.close()
        if not rows:
            return ""
        lines: list[str] = []
        for gi, gj, hj in reversed(rows):
            g = json.loads(str(gj or "{}"))
            hyps = json.loads(str(hj or "[]"))
            mods = ",".join(
                sorted({str(h.get("target_module") or "policy.py") for h in hyps if isinstance(h, dict)})
            ) or "-"
            rsn = str(g.get("status") or "NO_CAND")
            br = str((hyps[0] or {}).get("brief") if hyps and isinstance(hyps[0], dict) else "").replace("\n", " ")[:90]
            lines.append(f"- G{gi} [{rsn}] ({mods}): {br}")
        return "\n".join(lines)

    def recent_history(self, limit: int = 10) -> str:
        if not os.path.exists(self.db_path):
            return "(no prior generations)"
        con = self.connect(read_only=True)
        try:
            rows = con.execute(
                """
                SELECT gen_idx, mode, parent_slot, parent_hash, promoted, promoted_slot,
                       gate_json, vector_json, bench_depth, selected_summary
                FROM generations ORDER BY gen_idx DESC LIMIT ?
                """,
                [max(1, int(limit))],
            ).fetchall()
        finally:
            con.close()
        if not rows:
            return "(no prior generations)"
        lines = ["gen|mode|parent|outcome|depth|bench|gate|summary"]
        for gi, md, pslot, ph, prom, prslot, gj, vj, bd, summ in reversed(rows):
            g = json.loads(str(gj or "{}"))
            v = json.loads(str(vj or "{}"))
            out = f"PROM({prslot})" if prom else "REJ"
            d_s = f"{v.get('mean_depth', 0.0):.2f}" if isinstance(v, dict) else "-"
            b_s = f"{float(bd):.2f}" if bd is not None else "-"
            g_s = f"d={g.get('mean_delta', 0.0):+.2f} n={g.get('n_pairs', 0)} {g.get('reason', '')[:42]}"
            s_short = str(summ or "").replace("\n", " ").replace("|", "/")[:120]
            lines.append(f"G{gi}|{md}|{pslot}:{str(ph)[:6]}|{out}|{d_s}|{b_s}|{g_s}|{s_short}")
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
        with self._lock:
            con = duckdb.connect(self.db_path, read_only=True, config={"enable_external_access": False})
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

    def last_rebuild_gen(self) -> int:
        if not os.path.exists(self.db_path):
            return 0
        with self._lock:
            con = self.connect(read_only=True)
            try:
                row = con.execute("SELECT MAX(end_gen) FROM epochs WHERE mode = 'REBUILD'").fetchone()
                return int(row[0]) if (row is not None and row[0] is not None) else 0
            finally:
                con.close()

    def log_llm_call(self, rec: dict[str, Any]) -> None:
        cid = str(rec.get("call_id") or "")
        if not cid:
            cid = hashlib.blake2b(
                f"{rec.get('generation')}:{rec.get('role')}:{os.urandom(8).hex()}".encode("utf-8"),
                digest_size=8,
            ).hexdigest()
        with self._lock:
            con = self.connect(read_only=False)
            try:
                con.execute(
                    """
                    INSERT OR REPLACE INTO llm_calls (
                        call_id, generation, role, provider, model,
                        prompt_tokens, cached_tokens, completion_tokens, reasoning_tokens,
                        cost_usd, finish_reason, aborted, elapsed_secs,
                        reasoning_text, content_text, tool_calls_json
                    ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                    """,
                    [
                        cid,
                        int(rec.get("generation") or 0),
                        str(rec.get("role") or ""),
                        str(rec.get("provider") or ""),
                        str(rec.get("model") or ""),
                        int(rec.get("prompt_tokens") or 0),
                        int(rec.get("cached_tokens") or 0),
                        int(rec.get("completion_tokens") or 0),
                        int(rec.get("reasoning_tokens") or 0),
                        float(rec.get("cost_usd") or 0.0),
                        str(rec.get("finish_reason") or ""),
                        bool(rec.get("aborted") or False),
                        float(rec.get("elapsed_secs") or 0.0),
                        str(rec.get("reasoning_text") or "")[:200_000],
                        str(rec.get("content_text") or "")[:100_000],
                        str(rec.get("tool_calls_json") or "[]")[:100_000],
                    ],
                )
            finally:
                con.close()

    def schema_markdown(self) -> str:
        return "\n".join(
            [
                "### OX v3 DuckDB Schema (`query_sql`)",
                "- `runs`: run_id, cohort_id, generation, policy_hash, seed, depth, score, xp_level, dungeons_seen, steps, turns, osc_count, terminal_reason, end_state_json, action_hist_json, skill_stats_json, exception_msg",
                "- `archive`: slot_key, policy_hash, total_sloc, generation, label, descriptor_json",
                "- `epochs`: epoch_idx, start_gen, end_gen, mode, policy_hash, total_sloc, bench_depth, peak_depth, action_summary, retro_md, promoted",
                "- `llm_calls`: call_id, generation, role, provider, model, prompt_tokens, cached_tokens, completion_tokens, reasoning_tokens, cost_usd, finish_reason, aborted, elapsed_secs, reasoning_text, content_text, tool_calls_json",
                "- `snapshots`: snap_id, policy_hash, generation, seed, step, dnum, dlevel, depth, hp_frac, hunger_state, reason",
                "- `knowledge`: fact_id, text, evidence_run_id, evidence_step, verified, created_gen",
                "- `tuning_runs`: tune_id, generation, policy_hash, evals, base_dev_score, best_dev_score, promoted",
                "- `generations`: gen_idx, mode, parent_slot, parent_hash, promoted, promoted_slot, gate_json, vector_json, bench_depth",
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
            row = con.execute("SELECT usage_json FROM generations ORDER BY gen_idx DESC LIMIT 1").fetchone()
            if row is None or not row[0]:
                return {}
            parsed = json.loads(str(row[0]))
            return parsed if isinstance(parsed, dict) else {}
        finally:
            con.close()
