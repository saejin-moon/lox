"""Single-pass read-only SQL guard for OX DuckDB agent queries."""

from __future__ import annotations

import re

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
