"""Lean DuckDB persistence library for MOX (PoE Experts, Macros, Values, Generations, LLM calls)."""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any

import duckdb

DEFAULT_MOX_DB = "data/mox.duckdb"

_SCHEMA_SQL = """\
CREATE TABLE IF NOT EXISTS experts (
    expert_name TEXT PRIMARY KEY,
    claims_json TEXT,
    code TEXT,
    baseline_mae DOUBLE,
    expert_mae DOUBLE,
    mae_gain DOUBLE,
    event_f1 DOUBLE,
    generation INTEGER,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS macros (
    macro_name TEXT PRIMARY KEY,
    code TEXT,
    generation INTEGER,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS values_bank (
    value_id TEXT PRIMARY KEY,
    code TEXT,
    mean_return DOUBLE,
    mean_achievements DOUBLE,
    max_achievements INTEGER,
    is_best BOOLEAN DEFAULT FALSE,
    generation INTEGER,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS generations (
    gen_idx INTEGER PRIMARY KEY,
    phase TEXT,
    summary TEXT,
    n_experts INTEGER,
    n_macros INTEGER,
    mean_surprise DOUBLE,
    mean_return DOUBLE,
    mean_achievements DOUBLE,
    max_achievements INTEGER,
    cost_usd DOUBLE,
    elapsed_secs DOUBLE,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS llm_calls (
    call_id TEXT PRIMARY KEY,
    generation INTEGER,
    role TEXT,
    provider TEXT,
    model TEXT,
    prompt_tokens INTEGER,
    completion_tokens INTEGER,
    reasoning_tokens INTEGER,
    cost_usd DOUBLE,
    finish_reason TEXT,
    aborted BOOLEAN DEFAULT FALSE,
    elapsed_secs DOUBLE,
    reasoning_text TEXT,
    content_text TEXT,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
"""


class MoxLibrary:
    """Thread-safe DuckDB archive for MOX synthesized world-model components."""

    def __init__(self, db_path: str = DEFAULT_MOX_DB) -> None:
        self.db_path = str(db_path)
        self._lock = threading.RLock()
        Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        with self._lock:
            con = duckdb.connect(self.db_path)
            try:
                con.execute(_SCHEMA_SQL)
            finally:
                con.close()

    def save_expert(
        self,
        *,
        name: str,
        claims: tuple[str, ...],
        code: str,
        baseline_mae: float,
        expert_mae: float,
        mae_gain: float,
        event_f1: float,
        generation: int,
    ) -> None:
        with self._lock:
            con = duckdb.connect(self.db_path)
            try:
                con.execute(
                    """
                    INSERT OR REPLACE INTO experts (
                        expert_name, claims_json, code, baseline_mae, expert_mae, mae_gain, event_f1, generation
                    ) VALUES (?,?,?,?,?,?,?,?)
                    """,
                    [name, json.dumps(list(claims)), code, float(baseline_mae), float(expert_mae), float(mae_gain), float(event_f1), int(generation)],
                )
            finally:
                con.close()

    def load_experts(self) -> list[dict[str, Any]]:
        with self._lock:
            con = duckdb.connect(self.db_path, read_only=True)
            try:
                rows = con.execute(
                    "SELECT expert_name, claims_json, code, baseline_mae, expert_mae, mae_gain, event_f1, generation FROM experts ORDER BY expert_name"
                ).fetchall()
            finally:
                con.close()
        return [
            {
                "name": str(r[0]),
                "claims": tuple(json.loads(str(r[1] or "[]"))),
                "code": str(r[2]),
                "baseline_mae": float(r[3]),
                "expert_mae": float(r[4]),
                "mae_gain": float(r[5]),
                "event_f1": float(r[6]),
                "generation": int(r[7]),
            }
            for r in rows
        ]

    def save_macro(self, *, name: str, code: str, generation: int) -> None:
        with self._lock:
            con = duckdb.connect(self.db_path)
            try:
                con.execute(
                    "INSERT OR REPLACE INTO macros (macro_name, code, generation) VALUES (?,?,?)",
                    [name, code, int(generation)],
                )
            finally:
                con.close()

    def load_macros(self) -> list[dict[str, Any]]:
        with self._lock:
            con = duckdb.connect(self.db_path, read_only=True)
            try:
                rows = con.execute("SELECT macro_name, code, generation FROM macros ORDER BY macro_name").fetchall()
            finally:
                con.close()
        return [{"name": str(r[0]), "code": str(r[1]), "generation": int(r[2])} for r in rows]

    def save_value(
        self,
        *,
        value_id: str,
        code: str,
        mean_return: float,
        mean_achievements: float,
        max_achievements: int,
        is_best: bool,
        generation: int,
    ) -> None:
        with self._lock:
            con = duckdb.connect(self.db_path)
            try:
                if is_best:
                    con.execute("UPDATE values_bank SET is_best = FALSE")
                con.execute(
                    """
                    INSERT OR REPLACE INTO values_bank (
                        value_id, code, mean_return, mean_achievements, max_achievements, is_best, generation
                    ) VALUES (?,?,?,?,?,?,?)
                    """,
                    [value_id, code, float(mean_return), float(mean_achievements), int(max_achievements), bool(is_best), int(generation)],
                )
            finally:
                con.close()

    def load_best_value(self) -> dict[str, Any] | None:
        with self._lock:
            con = duckdb.connect(self.db_path, read_only=True)
            try:
                row = con.execute(
                    "SELECT value_id, code, mean_return, mean_achievements, max_achievements, generation FROM values_bank WHERE is_best = TRUE LIMIT 1"
                ).fetchone()
            finally:
                con.close()
        if row is None:
            return None
        return {
            "value_id": str(row[0]),
            "code": str(row[1]),
            "mean_return": float(row[2]),
            "mean_achievements": float(row[3]),
            "max_achievements": int(row[4]),
            "generation": int(row[5]),
        }

    def save_generation(
        self,
        *,
        gen_idx: int,
        phase: str,
        summary: str,
        n_experts: int,
        n_macros: int,
        mean_surprise: float,
        mean_return: float,
        mean_achievements: float,
        max_achievements: int,
        cost_usd: float,
        elapsed_secs: float,
    ) -> None:
        with self._lock:
            con = duckdb.connect(self.db_path)
            try:
                con.execute(
                    """
                    INSERT OR REPLACE INTO generations (
                        gen_idx, phase, summary, n_experts, n_macros, mean_surprise,
                        mean_return, mean_achievements, max_achievements, cost_usd, elapsed_secs
                    ) VALUES (?,?,?,?,?,?,?,?,?,?,?)
                    """,
                    [
                        int(gen_idx), phase, summary[:2000], int(n_experts), int(n_macros),
                        float(mean_surprise), float(mean_return), float(mean_achievements),
                        int(max_achievements), float(cost_usd), float(elapsed_secs),
                    ],
                )
            finally:
                con.close()

    def log_llm_call(self, rec: dict[str, Any]) -> None:
        with self._lock:
            con = duckdb.connect(self.db_path)
            try:
                con.execute(
                    """
                    INSERT OR REPLACE INTO llm_calls (
                        call_id, generation, role, provider, model, prompt_tokens,
                        completion_tokens, reasoning_tokens, cost_usd, finish_reason,
                        aborted, elapsed_secs, reasoning_text, content_text
                    ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                    """,
                    [
                        str(rec.get("call_id", "")),
                        int(rec.get("generation", 0)),
                        str(rec.get("role", "")),
                        str(rec.get("provider", "")),
                        str(rec.get("model", "")),
                        int(rec.get("prompt_tokens", 0)),
                        int(rec.get("completion_tokens", 0)),
                        int(rec.get("reasoning_tokens", 0)),
                        float(rec.get("cost_usd", 0.0)),
                        str(rec.get("finish_reason", "")),
                        bool(rec.get("aborted", False)),
                        float(rec.get("elapsed_secs", 0.0)),
                        str(rec.get("reasoning_text", ""))[:200_000],
                        str(rec.get("content_text", ""))[:100_000],
                    ],
                )
            finally:
                con.close()
