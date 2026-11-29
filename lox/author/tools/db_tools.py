"""
Read-only DuckDB, NetHack Wiki, C-Symbol Table, Theory Store, and Expert Parity tools.
Includes a strict single-pass SQL lexer and DuckDB `enable_external_access = false`
isolation to prevent SQL injection, DDL/DML mutations, and arbitrary host file reads.
"""

from __future__ import annotations

import os
import re
from typing import Any

from lox.datasets.symbols import SYMBOL_REGISTRY
from lox.db.schema import connect_db

_ALLOWED_LEADING_KEYWORDS = frozenset({"select", "with", "describe", "show"})

_FORBIDDEN_SQL_KEYWORDS = frozenset(
    {
        "insert",
        "update",
        "delete",
        "drop",
        "alter",
        "truncate",
        "create",
        "attach",
        "detach",
        "copy",
        "merge",
        "export",
        "import",
        "install",
        "load",
        "set",
        "pragma",
        "call",
        "vacuum",
        "checkpoint",
        "prepare",
        "execute",
        "deallocate",
        "use",
    }
)

_FORBIDDEN_TABLE_FUNCTIONS = frozenset(
    {
        "read_text",
        "read_csv",
        "read_csv_auto",
        "read_parquet",
        "read_json",
        "read_json_auto",
        "read_ndjson",
        "read_ndjson_auto",
        "read_blob",
        "read_xlsx",
        "glob",
        "parquet_scan",
        "parquet_metadata",
        "parquet_schema",
        "parquet_file_metadata",
        "parquet_kv_metadata",
        "sniff_csv",
        "sqlite_attach",
        "sqlite_scan",
        "postgres_attach",
        "postgres_scan",
        "mysql_attach",
        "iceberg_scan",
        "delta_scan",
        "http_get",
        "st_read",
        "duckdb_secrets",
        "duckdb_settings",
        "duckdb_databases",
        "duckdb_extensions",
        "pragma_database_list",
        "current_setting",
        "getenv",
    }
)


def strip_sql_comments_and_literals(sql: str) -> str:
    """
    Single-pass SQL lexer that strips `--` line comments and `/* ... */` block comments
    (handling nested block comments) and replaces single-quoted `'...'` (with `''` escapes)
    and double-quoted `"..."` identifiers with neutral placeholders so keyword and semicolon
    validation cannot be bypassed via comments or escaped quotes.
    """
    out: list[str] = []
    i = 0
    n = len(sql)
    while i < n:
        ch = sql[i]
        nxt = sql[i + 1] if i + 1 < n else ""
        # Single-line comment -- ... \n
        if ch == "-" and nxt == "-":
            i += 2
            while i < n and sql[i] != "\n":
                i += 1
            out.append(" ")
            continue
        # Block comment /* ... */ (supports nesting as DuckDB does)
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
        # Single-quoted string literal '...' with '' escape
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
        # Double-quoted identifier "..." with "" escape.
        # Preserve forbidden system/table-function names (e.g. "read_text"(...))
        # so quoting cannot bypass _FORBIDDEN_TABLE_FUNCTIONS checks, while keeping
        # ordinary quoted column identifiers harmless.
        if ch == '"':
            i += 1
            ident_chars: list[str] = []
            while i < n:
                if sql[i] == '"':
                    if i + 1 < n and sql[i + 1] == '"':
                        ident_chars.append('"')
                        i += 2
                        continue
                    i += 1
                    break
                ident_chars.append(sql[i])
                i += 1
            ident_val = "".join(ident_chars)
            if ident_val.lower() in _FORBIDDEN_TABLE_FUNCTIONS:
                out.append(f" {ident_val} ")
            else:
                out.append('""')
            continue
        # Dollar-quoted string $$...$$ or $tag$...$tag$
        if ch == "$":
            m_tag = re.match(r"\$[A-Za-z_0-9]*\$", sql[i:])
            if m_tag:
                tag = m_tag.group(0)
                end_idx = sql.find(tag, i + len(tag))
                if end_idx == -1:
                    i = n
                else:
                    i = end_idx + len(tag)
                out.append("''")
                continue
        out.append(ch)
        i += 1
    return "".join(out)


def _trim_trailing_sql_comments_and_semicolon(sql: str) -> str:
    """Strips trailing SQL comments/whitespace and a trailing `;` safely so appending `LIMIT` never lands inside a comment."""
    n = len(sql)
    i = 0
    last_code_end = 0
    last_semi_pos = -1
    in_stmt = False
    while i < n:
        ch = sql[i]
        nxt = sql[i + 1] if i + 1 < n else ""
        if ch.isspace():
            i += 1
            continue
        if ch == "-" and nxt == "-":
            i += 2
            while i < n and sql[i] != "\n":
                i += 1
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
            in_stmt = True
            last_code_end = i
            last_semi_pos = -1
            continue
        if ch == '"':
            i += 1
            while i < n:
                if sql[i] == '"':
                    if i + 1 < n and sql[i + 1] == '"':
                        i += 2
                        continue
                    i += 1
                    break
                i += 1
            in_stmt = True
            last_code_end = i
            last_semi_pos = -1
            continue
        if ch == "$":
            m_tag = re.match(r"\$[A-Za-z_0-9]*\$", sql[i:])
            if m_tag:
                tag = m_tag.group(0)
                end_idx = sql.find(tag, i + len(tag))
                i = n if end_idx == -1 else end_idx + len(tag)
                in_stmt = True
                last_code_end = i
                last_semi_pos = -1
                continue
        if ch == ";":
            last_semi_pos = i
            i += 1
            continue
        in_stmt = True
        last_semi_pos = -1
        i += 1
        last_code_end = i
    if last_semi_pos >= 0 and last_semi_pos >= last_code_end:
        return sql[:last_code_end].rstrip()
    return sql[:last_code_end].rstrip() if in_stmt else sql.strip()


def validate_readonly_sql(sql: str) -> tuple[str | None, str, str]:
    """
    Validates that `sql` is a single read-only query.
    Returns `(error_message_or_None, cleaned_sql, leading_keyword)`.
    """
    raw = str(sql or "").strip()
    if not raw:
        return "Error: Empty SQL query. Provide a single SELECT statement.", "", ""

    stripped_for_check = strip_sql_comments_and_literals(raw).strip()
    # Allow a single trailing semicolon, reject any interior semicolon
    stripped_no_trailing = stripped_for_check.rstrip()
    if stripped_no_trailing.endswith(";"):
        stripped_no_trailing = stripped_no_trailing[:-1]
    if ";" in stripped_no_trailing:
        return (
            "Error: Multiple SQL statements in a single query_db call are not allowed. "
            "Pass exactly ONE SELECT statement per query_db call.",
            "",
            "",
        )

    low_sanitized = stripped_no_trailing.lower()
    m_lead = re.match(r"^\s*\(*\s*([a-z_][a-z0-9_]*)", low_sanitized)
    lead_kw = m_lead.group(1) if m_lead else ""
    if lead_kw not in _ALLOWED_LEADING_KEYWORDS:
        return (
            f"Error: Only read-only queries starting with SELECT/WITH/DESCRIBE/SHOW are permitted (got '{lead_kw or 'invalid'}').",
            "",
            "",
        )

    for kw in _FORBIDDEN_SQL_KEYWORDS:
        if re.search(rf"\b{kw}\b", low_sanitized):
            return (
                f"Error: Mutative or administrative SQL keyword '{kw.upper()}' is forbidden. Use SELECT only.",
                "",
                "",
            )

    if re.search(r"\breplace\b(?!\s*\()", low_sanitized):
        return (
            "Error: Mutative keyword 'REPLACE' is forbidden. Use SELECT only.",
            "",
            "",
        )

    for fn in _FORBIDDEN_TABLE_FUNCTIONS:
        if re.search(rf"\b{fn}\s*\(", low_sanitized):
            return (
                f"Error: External/system table function '{fn}()' is forbidden in read-only query_db.",
                "",
                "",
            )

    # Trim trailing comments and trailing semicolon safely so auto-LIMIT never lands in `--` or after `;`.
    clean_exec = _trim_trailing_sql_comments_and_semicolon(raw)
    return None, clean_exec, lead_kw


def format_cursor_tsv(
    cur: Any, max_rows: int = 50, max_total_chars: int = 4500
) -> tuple[str, int]:
    """Formats DuckDB query results as token-compact TSV with per-field & total budget caps."""
    if not cur.description:
        return "status: ok", 0
    headers = [str(d[0]) for d in cur.description]
    all_rows = cur.fetchall()
    rows_truncated = len(all_rows) > max_rows
    rows = all_rows[:max_rows]
    if not rows:
        return "results: []", 0
    max_field_chars = (
        6000
        if len(rows) <= 3
        else (800 if len(rows) <= 10 else (320 if len(rows) <= 20 else 180))
    )
    eff_total_chars = max(max_total_chars, 8000) if len(rows) <= 3 else max_total_chars
    truncated_fields = 0
    lines = ["\t".join(headers)]
    total_chars = len(lines[0]) + 1
    shown_rows = 0
    total_truncated = False
    for r in rows:
        cells: list[str] = []
        for v in r:
            if v is None:
                cells.append("null")
            elif isinstance(v, (int, float, bool)):
                cells.append(str(v))
            elif isinstance(v, (bytes, bytearray)):
                cells.append(f"<{len(v)}B>")
            else:
                s = " ".join(str(v).replace("\t", " ").splitlines())
                if len(s) > max_field_chars:
                    truncated_fields += 1
                    half = max(40, max_field_chars // 2 - 12)
                    s = f"{s[:half]}...[+{len(s) - 2 * half}c]...{s[-half:]}"
                cells.append(s)
        line = "\t".join(cells)
        if shown_rows >= 1 and total_chars + len(line) + 1 > eff_total_chars:
            total_truncated = True
            break
        lines.append(line)
        total_chars += len(line) + 1
        shown_rows += 1
    note = ""
    if rows_truncated or total_truncated:
        note += f"\n# NOTE: Showing {shown_rows} of {len(all_rows)} rows (cap={max_rows}, char_cap={eff_total_chars}). Use narrower SELECT / WHERE / LIMIT."
    if truncated_fields:
        note += (
            f"\n# NOTE: {truncated_fields} long field(s) trimmed at {max_field_chars} chars "
            f"(select 1-3 rows or SUBSTR(col, offset, 2000) for full text)."
        )
    return "\n".join(lines) + note, shown_rows


# Backwards-compatible alias for external/test imports
format_cursor_yaml = format_cursor_tsv


class DBToolsMixin:
    """Read-only database, Wiki, symbol-table, theory, and expert-parity tool methods."""

    db_path: str
    wiki: Any
    theories_store: Any
    generation: int
    wiki_queries_run: int
    theories_queries_run: int
    db_queries_run: int

    def _campaign_tables_empty(self) -> bool:
        """Returns True if both `batches` and `runs` have 0 rows in DuckDB."""
        if not os.path.exists(self.db_path):
            return True
        con = connect_db(self.db_path, read_only=True)
        try:
            b_cnt = int(
                (con.execute("SELECT COUNT(*) FROM batches").fetchone() or [0])[0]
            )
            r_cnt = int((con.execute("SELECT COUNT(*) FROM runs").fetchone() or [0])[0])
            return b_cnt == 0 and r_cnt == 0
        except Exception:
            return True
        finally:
            con.close()

    def query_db(self, sql: str) -> tuple[str, str]:
        """Executes a strictly validated read-only SQL query against DuckDB."""
        if not os.path.exists(self.db_path):
            return "Database not found.", "0 rows"

        err, clean, lead_kw = validate_readonly_sql(sql)
        if err is not None:
            return err, "error"

        low_no_literals = strip_sql_comments_and_literals(clean).lower()
        if self.generation == 1 and self._campaign_tables_empty():
            forbidden_gen1 = re.search(
                r"\b(?:from|join)\s+(runs|ticks|batches|function_stats|policies|experiments|discoveries|champion_runs|champion_ticks|champion_function_stats|latest_pilot_runs|latest_pilot_ticks)\b",
                low_no_literals,
            )
            if forbidden_gen1:
                tbl = forbidden_gen1.group(1)
                return (
                    f"Error: In Generation 1 (before any batch is evaluated), campaign table '{tbl}' is empty (0 rows) and disallowed. "
                    "Query ONLY `expert_runs` and `expert_ticks` (and use `query_wiki` / `query_monster` / `query_item`).",
                    "error",
                )

        auto_limited = lead_kw in ("select", "with") and not re.search(
            r"\blimit\b", low_no_literals
        )
        max_rows_cap = 50
        if auto_limited:
            clean += " LIMIT 15"
        else:
            m_lim = re.search(r"\blimit\s+(\d+)\b", low_no_literals)
            if m_lim:
                max_rows_cap = max(1, min(50, int(m_lim.group(1))))

        con = connect_db(self.db_path, read_only=True)
        try:
            # Defense-in-depth at C engine level: disable all external file/network access
            try:
                con.execute("SET enable_external_access = false")
            except Exception as sec_exc:
                return (
                    f"Error: Failed to enforce DuckDB external-access sandbox: {sec_exc}",
                    "error",
                )
            cur = con.execute(clean)
            self.db_queries_run += 1
            text, count = format_cursor_tsv(
                cur, max_rows=max_rows_cap, max_total_chars=4500
            )
            if count == 0:
                hint = self._build_zero_row_hint(con, clean, low_no_literals)
                if hint:
                    text += f"\n# NOTE: {hint}"
            else:
                if auto_limited and count >= 15:
                    text += "\n# NOTE: Implicit LIMIT 15 applied; specify explicit LIMIT/OFFSET to paginate."
                if (
                    re.search(
                        r"\b(?:from|join)\s+(?:champion_ticks|peer_ticks|expert_ticks|all_ticks|ticks)\b",
                        low_no_literals,
                    )
                    and not re.search(
                        r"\b(?:group\s+by|count\s*\(|avg\s*\(|sum\s*\(|min\s*\(|max\s*\()",
                        low_no_literals,
                    )
                    and "run_id" not in low_no_literals
                ):
                    text += "\n# HINT: Use GROUP BY/AVG/COUNT on *ticks for cohort patterns, or `inspect_run_state(run_id)` for exact dungeon map + state!"
            return text, f"{count} rows"
        except Exception as exc:
            err_msg = f"SQL Error: {exc}"
            try:
                err_low = str(exc).lower()
                if "binder error" in err_low or "not found" in err_low:
                    tbl_matches = re.findall(
                        r"\b(?:from|join)\s+([a-z_][a-z0-9_]*)", low_no_literals
                    )
                    col_hints: list[str] = []
                    for tbl in list(dict.fromkeys(tbl_matches))[:3]:
                        try:
                            cols = [
                                str(r[1])
                                for r in con.execute(
                                    f"PRAGMA table_info('{tbl}')"
                                ).fetchall()
                            ]
                            if cols:
                                col_hints.append(f"{tbl}({', '.join(cols)})")
                        except Exception:
                            pass
                    if col_hints:
                        err_msg += "\nValid schema columns: " + " | ".join(col_hints)
                elif "catalog error" in err_low:
                    tbls = [str(r[0]) for r in con.execute("SHOW TABLES").fetchall()]
                    if tbls:
                        err_msg += f"\nAvailable tables: {', '.join(tbls)}"
            except Exception:
                pass
            return err_msg, "sql_error"
        finally:
            con.close()

    def _build_zero_row_hint(self, con: Any, raw_sql: str, low_no_literals: str) -> str:
        """Explains common 0-row causes (in-progress generation filter or pruned old ticks)."""
        try:
            max_gen_row = con.execute(
                "SELECT COALESCE(MAX(generation), 0) FROM runs"
            ).fetchone()
            latest_gen = int(max_gen_row[0] or 0) if max_gen_row else 0
            if self.generation > 0 and latest_gen < self.generation:
                cur_gen = int(self.generation)
                if (
                    re.search(rf"\bgeneration\s*=\s*{cur_gen}\b", low_no_literals)
                    or f"g{cur_gen}" in raw_sql.lower()
                ):
                    return (
                        f"Gen {cur_gen} has not completed yet (latest completed generation is Gen {latest_gen}). "
                        f"Query `champion_runs` / `champion_ticks` / `champion_function_stats` or `WHERE generation = {latest_gen}`."
                    )
            if re.search(r"\bfrom\s+ticks\b", low_no_literals):
                rid_m = re.search(r"run_id\s*=\s*'([^']+)'", raw_sql)
                if rid_m:
                    rid = rid_m.group(1)
                    r_gen = con.execute(
                        "SELECT generation FROM runs WHERE run_id = ? LIMIT 1", [rid]
                    ).fetchone()
                    min_t = con.execute(
                        "SELECT MIN(r.generation) FROM ticks t JOIN runs r ON t.run_id = r.run_id"
                    ).fetchone()
                    min_t_gen = (
                        int(min_t[0] or 0) if min_t and min_t[0] is not None else 0
                    )
                    if r_gen and min_t_gen and int(r_gen[0]) < min_t_gen:
                        return (
                            f"`{rid}` is from Gen {int(r_gen[0])}, whose raw ticks were pruned "
                            f"(ticks retained for Gen >= {min_t_gen}). Query `champion_ticks` or runs from Gen {latest_gen}."
                        )
        except Exception:
            pass
        return ""

    def query_wiki(self, query: str, top_k: int = 2) -> tuple[str, str]:
        """Searches the offline NetHack 3.6.6 Wiki (trimmed to keep prompt context concise)."""
        self.wiki_queries_run += 1
        k = max(1, min(4, int(top_k or 2)))
        hits = self.wiki.search_wiki(query, top_k=k)
        return self.wiki.query(query, top_k=k), f"{len(hits)} articles"

    def read_wiki_article(
        self, title: str, section: str = "", offset: int = 0, max_chars: int = 0
    ) -> tuple[str, str]:
        """Reads bounded article or section slices from the offline NetHackWiki + Guidebook index."""
        self.wiki_queries_run += 1
        req_cap = int(max_chars or 0)
        safe_cap = 16000 if req_cap <= 0 else min(24000, max(500, req_cap))
        out = self.wiki.read_article(
            title=title, section=section, offset=offset, max_chars=safe_cap
        )
        return out, f"article:{title[:32]}"

    def query_monster(self, name: str) -> tuple[str, str]:
        """Queries C-level permonst ground truth struct for a monster."""
        import yaml

        self.wiki_queries_run += 1
        data = SYMBOL_REGISTRY.query_monster(name)
        if data:
            return (
                "```yaml\n" + yaml.dump(data, default_flow_style=False) + "\n```",
                "found",
            )
        matches = SYMBOL_REGISTRY.search_monsters(name, limit=5)
        if matches:
            return (
                "Monster not found exact. Closest matches:\n```yaml\n"
                + yaml.dump(matches, default_flow_style=False)
                + "\n```",
                f"{len(matches)} matches",
            )
        return (
            f"Monster '{name}' not found in NetHack 3.6.6 permonst symbol table.",
            "not_found",
        )

    def query_item(self, name: str) -> tuple[str, str]:
        """Queries C-level objclass ground truth struct for an item."""
        import yaml

        self.wiki_queries_run += 1
        data = SYMBOL_REGISTRY.query_item(name)
        if data:
            return (
                "```yaml\n" + yaml.dump(data, default_flow_style=False) + "\n```",
                "found",
            )
        matches = SYMBOL_REGISTRY.search_items(name, limit=5)
        if matches:
            return (
                "Item not found exact. Closest matches:\n```yaml\n"
                + yaml.dump(matches, default_flow_style=False)
                + "\n```",
                f"{len(matches)} matches",
            )
        return (
            f"Item '{name}' not found in NetHack 3.6.6 objclass symbol table.",
            "not_found",
        )

    def query_theories(
        self, query: str = "", doc_type: str = "", limit: int = 4
    ) -> tuple[str, str]:
        """Searches DuckDB `theories` knowledge store."""
        self.theories_queries_run += 1
        if self.theories_store is None:
            return "Theories store not attached in this session.", "unavailable"
        try:
            lim = max(1, min(10, int(limit or 4)))
            dt = str(doc_type or "").strip() or None
            q = str(query or "").strip() or "failure stall depth"
            docs = self.theories_store.search_theories(q, limit=lim, doc_type=dt)
            if not docs:
                return "No matching theory documents found.", "0 docs"
            blocks = []
            for d in docs:
                body = str(d.get("content", "")).strip()
                if len(body) > 900:
                    body = body[:900] + "..."
                blocks.append(
                    f"### [Gen {d.get('generation', '?')} | {d.get('doc_type', 'DOC')} | {d.get('agent_role', '')}] "
                    f"{d.get('title', '')}\n{body}"
                )
            out = "\n\n---\n\n".join(blocks)
            if len(out) > 4500:
                out = out[:4500] + "\n... (trimmed at 4500c)"
            return out, f"{len(docs)} docs"
        except Exception as exc:
            return f"Theories query error: {exc}", "error"

    def benchmark_expert_parity(self, top_n: int = 10) -> tuple[str, str]:
        """Compares champion `runs` vs `expert_runs` across progression, survival, and telemetry metrics."""
        if not os.path.exists(self.db_path):
            return "Database not found.", "not_found"
        con = connect_db(self.db_path, read_only=True)
        try:
            try:
                champ = con.execute(
                    """
                    SELECT COUNT(*) AS n,
                           ROUND(AVG(max_depth), 2) AS avg_depth,
                           MAX(max_depth) AS max_depth,
                           ROUND(AVG(turns), 1) AS avg_turns,
                           ROUND(AVG(score), 1) AS avg_score,
                           ROUND(AVG(final_ac), 2) AS avg_ac,
                           ROUND(AVG(xp_level), 2) AS avg_xl,
                           ROUND(AVG(worn_oprop_count), 2) AS avg_oprop,
                           ROUND(AVG(dungeons_visited), 2) AS avg_branches,
                           ROUND(AVG(unique_tiles), 1) AS avg_tiles
                    FROM champion_runs
                    """
                ).fetchall()
            except Exception:
                champ = []
            try:
                exp = con.execute(
                    """
                    SELECT COUNT(*) AS n,
                           ROUND(AVG(max_depth), 2) AS avg_depth,
                           MAX(max_depth) AS max_depth,
                           ROUND(AVG(turns), 1) AS avg_turns,
                           ROUND(AVG(score), 1) AS avg_score
                    FROM expert_runs
                    """
                ).fetchall()
            except Exception:
                exp = []
            try:
                lim = max(1, min(30, int(top_n or 10)))
                early_expert = con.execute(
                    """
                    SELECT run_id, role, max_depth, turns, score, summary_digest
                    FROM expert_runs
                    ORDER BY turns DESC
                    LIMIT ?
                    """,
                    [lim],
                ).fetchall()
            except Exception:
                early_expert = []
        finally:
            con.close()
        out_parts = ["### Champion vs Expert Parity Snapshot"]
        if champ and champ[0][0]:
            r = champ[0]
            out_parts.append(
                f"- Champion (`n={r[0]}`): avg_depth={r[1]}, max_depth={r[2]}, avg_turns={r[3]}, "
                f"avg_score={r[4]}, avg_ac={r[5]}, avg_xl={r[6]}, avg_oprop={r[7]}, "
                f"avg_branches={r[8]}, avg_tiles={r[9]}"
            )
        else:
            out_parts.append("- Champion: no `champion_runs` recorded yet.")
        if exp and exp[0][0]:
            er = exp[0]
            out_parts.append(
                f"- Human Experts (`n={er[0]}`): avg_depth={er[1]}, max_depth={er[2]}, avg_turns={er[3]}, avg_score={er[4]}"
            )
        if early_expert:
            out_parts.append(f"- Top {len(early_expert)} Expert Reference Runs:")
            for row in early_expert[:10]:
                digest_line = str(row[5] or "").replace("\n", " ")[:180]
                out_parts.append(
                    f"  * `{row[0]}` ({row[1]}, Dlvl {row[2]}, turns={row[3]}, score={row[4]}): {digest_line}"
                )
        return "\n".join(out_parts), "parity ok"

    def inspect_run_state(
        self,
        run_id: str,
        step_idx: int = 0,
        at_event: str = "stagnation_onset",
    ) -> tuple[str, str]:
        """
        Replays `run_id`'s recorded `action_bytes` in NLE (~15ms) and inspects the rendered
        dungeon map, blstats, visible monsters/items, inventory, exits, and recent messages.
        """
        import json

        rid = str(run_id or "").strip()
        if not rid:
            return "Error: `run_id` is required.", "error"
        if not os.path.exists(self.db_path):
            return "Database not found.", "error"

        con = connect_db(self.db_path, read_only=True)
        try:
            row = con.execute(
                """
                SELECT seed, role, action_bytes, end_reason, max_depth, turns, milestones_json
                FROM runs
                WHERE run_id = ?
                LIMIT 1
                """,
                [rid],
            ).fetchone()
            if not row:
                return f"Run `{rid}` not found in `runs`.", "not_found"
            seed_val = int(row[0] or 0)
            role_val = str(row[1] or "Val-Hum-Fem-Law")
            act_bytes = bytes(row[2] or b"")
            end_reason = str(row[3] or "unknown")
            max_depth = int(row[4] or 1)
            total_turns = int(row[5] or 0)
            ms_json = str(row[6] or "")
            if not act_bytes:
                return (
                    f"Run `{rid}` has no recorded `action_bytes` to replay.",
                    "no_bytes",
                )

            n_bytes = len(act_bytes)
            ev_norm = str(at_event or "stagnation_onset").strip().lower()
            target_step = 0
            resolved_label = ""
            if int(step_idx or 0) > 0:
                target_step = max(1, min(n_bytes, int(step_idx)))
                resolved_label = f"step={target_step}"
            elif ev_norm in ("death", "end", "last", "final"):
                target_step = max(1, n_bytes - 1)
                resolved_label = f"death/end (step={target_step})"
            elif ev_norm == "inflection":
                try:
                    t_rows = con.execute(
                        "SELECT step_idx, hp, depth FROM ticks WHERE run_id = ? ORDER BY step_idx ASC",
                        [rid],
                    ).fetchall()
                    best_drop = 0
                    best_s = 0
                    for idx_r in range(max(0, len(t_rows) - 5)):
                        s0, hp0, d0 = t_rows[idx_r]
                        s1, hp1, d1 = t_rows[min(len(t_rows) - 1, idx_r + 5)]
                        drop = (
                            int(hp0 or 0)
                            - int(hp1 or 0)
                            + (25 if int(d1 or 1) != int(d0 or 1) else 0)
                        )
                        if drop > best_drop:
                            best_drop = drop
                            best_s = int(s0 or 1)
                    if best_s > 0:
                        target_step = max(1, min(n_bytes, best_s))
                        resolved_label = f"inflection (step={target_step})"
                except Exception:
                    target_step = 0
            if target_step <= 0:
                # Default: stagnation_onset via milestones_json["last_progress_turn"]
                lpt = 0
                if ms_json:
                    try:
                        ms_obj = json.loads(ms_json)
                        if isinstance(ms_obj, dict):
                            lpt = int(ms_obj.get("last_progress_turn", 0) or 0)
                    except Exception:
                        lpt = 0
                if lpt > 0:
                    try:
                        st_row = con.execute(
                            "SELECT step_idx FROM ticks WHERE run_id = ? AND turn >= ? ORDER BY step_idx ASC LIMIT 1",
                            [rid, lpt],
                        ).fetchone()
                        if st_row and st_row[0] is not None:
                            target_step = max(1, min(n_bytes, int(st_row[0])))
                            resolved_label = (
                                f"stagnation_onset@T{lpt} (step={target_step})"
                            )
                    except Exception:
                        target_step = 0
                if target_step <= 0:
                    target_step = max(1, min(n_bytes, int(round(n_bytes * 0.70))))
                    resolved_label = f"{ev_norm}@70% (step={target_step})"
        finally:
            con.close()

        from lox.env.harness import NetHackHarness

        self.db_queries_run += 1
        harness = NetHackHarness(role=role_val, max_steps=max(200, n_bytes + 50))
        try:
            st = harness.replay_bytes(
                seed=seed_val, recorded_bytes=act_bytes, stop_at_byte_idx=target_step
            )
            if (
                int(getattr(st, "depth", 0) or 0) <= 0 or harness.done
            ) and target_step > 1:
                for back in (1, 3, 10, 25):
                    try_step = max(1, target_step - back)
                    st = harness.replay_bytes(
                        seed=seed_val,
                        recorded_bytes=act_bytes,
                        stop_at_byte_idx=try_step,
                    )
                    if int(getattr(st, "depth", 0) or 0) > 0 and not harness.done:
                        target_step = try_step
                        resolved_label = (
                            f"{resolved_label} -> rewound to live step={target_step}"
                        )
                        break

            tty_raw = [ln.rstrip() for ln in (st.tty_lines or [])]
            tty_compact = [ln for ln in tty_raw if ln]
            tty_block = "\n".join(tty_compact[:24])

            vis_monsters = st.visible_monsters()
            vis_objects = st.visible_objects()
            inv_list = list(st.inventory or [])
            vmons = [
                f"{m.name}(@{m.y},{m.x},d={abs(m.y - st.y) + abs(m.x - st.x)}"
                f"{',pet' if m.is_pet else ''}{',invis' if m.is_invisible else ''})"
                for m in vis_monsters[:8]
            ]
            vobjs = [f"{o.name}(@{o.y},{o.x},'{o.char}')" for o in vis_objects[:10]]
            inv_items = [f"{it.letter}:{it.name}" for it in inv_list[:15]]
            recent_msgs = []
            if getattr(st, "mem", None) is not None and getattr(
                st.mem, "recent_messages", None
            ):
                recent_msgs = [
                    f"T{t_m}: {txt}"
                    for t_m, _s_m, txt in list(st.mem.recent_messages)[-5:]
                ]
            elif getattr(st, "message", ""):
                recent_msgs = [str(st.message)]

            exits_cnt = 0
            try:
                exits_cnt = int(st.unexplored_frontier_mask().sum())
            except Exception:
                exits_cnt = 0

            lines = [
                f"### Run State Snapshot: `{rid}` ({resolved_label}/{n_bytes} steps, seed={seed_val}, end=`{end_reason}`, run_maxD={max_depth}, runT={total_turns})",
                f"- Vitals: Dlvl={st.depth} (branch={getattr(st, 'dungeon_num', 0)}) Pos=({st.y},{st.x}) HP={st.hp}/{st.max_hp} AC={st.ac} XL={st.xp_level} Turn={st.turn} Hunger={st.hunger_state} Gold={st.gold} Score={st.score} FrontierTiles={exits_cnt}",
                "- TTY Screen:\n```text\n" + tty_block + "\n```",
                f"- Visible Monsters ({len(vis_monsters)}): "
                + (", ".join(vmons) or "none"),
                f"- Visible Objects ({len(vis_objects)}): "
                + (", ".join(vobjs) or "none"),
                f"- Inventory ({len(inv_list)}): " + (" | ".join(inv_items) or "empty"),
                "- Recent Messages: " + (" // ".join(recent_msgs) or "none"),
            ]
            out = "\n".join(lines)
            return out, f"replayed step {target_step}/{n_bytes}"
        except Exception as exc:
            return (
                f"Replay inspection failed for `{rid}`: {type(exc).__name__}: {exc}",
                "error",
            )
        finally:
            harness.close()
