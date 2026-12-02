"""
Single-Pass Read-Only SQL Lexer & Validator (`lox/db/sql_guard.py`).
Prevents SQL injection, multi-statement execution, DDL/DML mutations, and
arbitrary host file reads (combined with DuckDB `enable_external_access = false`).
"""

from __future__ import annotations

import re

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
        if ch == "$":
            m_tag = re.match(r"\$[A-Za-z_0-9]*\$", sql[i:])
            if m_tag:
                tag = m_tag.group(0)
                end_idx = sql.find(tag, i + len(tag))
                i = n if end_idx == -1 else end_idx + len(tag)
                out.append("''")
                continue
        out.append(ch)
        i += 1
    return "".join(out)


def _trim_trailing_sql_comments_and_semicolon(sql: str) -> str:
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
    stripped_no_trailing = stripped_for_check.rstrip()
    if stripped_no_trailing.endswith(";"):
        stripped_no_trailing = stripped_no_trailing[:-1]
    if ";" in stripped_no_trailing:
        return (
            "Error: Multiple SQL statements in a single query are not allowed. "
            "Pass exactly ONE SELECT statement per call.",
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
                f"Error: External/system table function '{fn}()' is forbidden in read-only SQL.",
                "",
                "",
            )

    clean_exec = _trim_trailing_sql_comments_and_semicolon(raw)
    return None, clean_exec, lead_kw


__all__ = [
    "strip_sql_comments_and_literals",
    "validate_readonly_sql",
]
