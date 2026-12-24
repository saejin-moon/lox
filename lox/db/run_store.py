"""
Lean DuckDB `RunStore` for LOX ("Hard Code Nothing").
Persists `RunRecord` rows into `runs` with ZERO `ticks` table writes, and
maintains a thread-safe ephemeral ring buffer for counterfactual (`cf:...`) runs.
"""

from __future__ import annotations

import json
import logging
import threading
from collections import OrderedDict
from typing import Any

import pyarrow as pa

from lox.core.records import (
    RunRecord,
    compress_replay_blob,
    decompress_replay_blob,
)
from lox.db.schema import DEFAULT_DB_PATH, connect_db, init_db
from lox.db.sql_guard import (
    strip_sql_comments_and_literals,
    validate_readonly_sql,
)

_LOG = logging.getLogger(__name__)


def _row_to_run_record(row: tuple[Any, ...]) -> RunRecord:
    (
        run_id,
        policy_hash,
        seed,
        primary_metric,
        aux_json,
        steps,
        terminal_reason,
        penult_json,
        act_hist_json,
        fn_counts_json,
        ent_step,
        act_bytes,
        step_offsets,
    ) = row
    try:
        aux = json.loads(aux_json) if aux_json else {}
    except Exception:
        aux = {}
    try:
        penult = json.loads(penult_json) if penult_json else {}
    except Exception:
        penult = {}
    try:
        act_hist = json.loads(act_hist_json) if act_hist_json else {}
    except Exception:
        act_hist = {}
    try:
        fn_counts = json.loads(fn_counts_json) if fn_counts_json else {}
    except Exception:
        fn_counts = {}
    return RunRecord(
        run_id=str(run_id),
        policy_hash=str(policy_hash or ""),
        seed=0 if seed is None else int(seed),
        primary_metric=0.0 if primary_metric is None else float(primary_metric),
        aux_metrics={str(k): float(v) for k, v in aux.items() if v is not None},
        steps=0 if steps is None else int(steps),
        terminal_reason=str(terminal_reason or "horizon"),
        penultimate_state=penult if isinstance(penult, dict) else {},
        action_hist={str(k): int(v) for k, v in act_hist.items()},
        fn_call_counts={str(k): int(v) for k, v in fn_counts.items()},
        entropy_collapse_step=None if ent_step is None else int(ent_step),
        action_bytes=decompress_replay_blob(act_bytes),
        step_byte_offsets=decompress_replay_blob(step_offsets),
    )


class RunStore:
    """
    Zero-`ticks` persistence layer over DuckDB `runs` + bounded in-memory ephemeral
    ring buffer (used by counterfactual rollouts and `trace_window`).
    """

    def __init__(
        self,
        db_path: str = DEFAULT_DB_PATH,
        ephemeral_capacity: int = 256,
    ) -> None:
        self.db_path = db_path
        self._ephemeral_capacity = max(8, int(ephemeral_capacity))
        self._ephemeral: OrderedDict[str, RunRecord] = OrderedDict()
        self._ephemeral_lock = threading.RLock()
        con = init_db(self.db_path)
        con.close()

    def register_ephemeral_run(self, record: RunRecord) -> None:
        """Stores a transient run (e.g. `cf:<seq>:<ckpt_id>`) in the in-memory ring buffer."""
        with self._ephemeral_lock:
            self._ephemeral[record.run_id] = record
            self._ephemeral.move_to_end(record.run_id)
            while len(self._ephemeral) > self._ephemeral_capacity:
                self._ephemeral.popitem(last=False)

    def get_ephemeral_run(self, run_id: str) -> RunRecord | None:
        key = str(run_id)
        with self._ephemeral_lock:
            exact = self._ephemeral.get(key)
            if exact is not None:
                return exact
            # Resolve truncated counterfactual handles like `cf:57` -> `cf:57:<ckpt_id>`
            if key.startswith("cf:") and key.count(":") == 1:
                prefix = f"{key}:"
                matches = [v for k, v in self._ephemeral.items() if k.startswith(prefix)]
                if len(matches) == 1:
                    return matches[0]
            return None

    def save_cohort(
        self,
        records: list[RunRecord],
        cohort_id: str = "",
        generation: int = 0,
        store_replay_bytes: bool = True,
    ) -> int:
        """Bulk-inserts `RunRecord` rows into `runs` via PyArrow with zero `ticks` writes."""
        if not records:
            return 0
        cols = {
            "run_id": [r.run_id for r in records],
            "cohort_id": [str(cohort_id) for _ in records],
            "generation": [int(generation) for _ in records],
            "policy_hash": [r.policy_hash for r in records],
            "seed": [int(r.seed) for r in records],
            "primary_metric": [float(r.primary_metric) for r in records],
            "aux_metrics_json": [json.dumps(r.aux_metrics) for r in records],
            "steps": [int(r.steps) for r in records],
            "terminal_reason": [str(r.terminal_reason) for r in records],
            "penultimate_state_json": [
                json.dumps(r.penultimate_state) for r in records
            ],
            "action_hist_json": [json.dumps(r.action_hist) for r in records],
            "fn_call_counts_json": [json.dumps(r.fn_call_counts) for r in records],
            "entropy_collapse_step": [
                None
                if r.entropy_collapse_step is None
                else int(r.entropy_collapse_step)
                for r in records
            ],
            "action_bytes": [
                compress_replay_blob(r.action_bytes) if store_replay_bytes else b""
                for r in records
            ],
            "step_byte_offsets": [
                compress_replay_blob(r.step_byte_offsets) if store_replay_bytes else b""
                for r in records
            ],
        }
        tbl = pa.Table.from_pydict(cols)
        con = connect_db(self.db_path, read_only=False)
        try:
            con.execute("BEGIN TRANSACTION")
            con.register("_tmp_runs", tbl)
            con.execute(
                """
                INSERT OR REPLACE INTO runs (
                    run_id, cohort_id, generation, policy_hash, seed,
                    primary_metric, aux_metrics_json, steps, terminal_reason,
                    penultimate_state_json, action_hist_json, fn_call_counts_json,
                    entropy_collapse_step, action_bytes, step_byte_offsets
                )
                SELECT
                    run_id, cohort_id, generation, policy_hash, seed,
                    primary_metric, aux_metrics_json, steps, terminal_reason,
                    penultimate_state_json, action_hist_json, fn_call_counts_json,
                    entropy_collapse_step, action_bytes, step_byte_offsets
                FROM _tmp_runs
                """
            )
            con.unregister("_tmp_runs")
            con.execute("COMMIT")
            return len(records)
        except Exception:
            try:
                con.execute("ROLLBACK")
            except Exception as rb_exc:
                _LOG.warning("RunStore rollback warning: %s", rb_exc)
            raise
        finally:
            con.close()

    def get_run(self, run_id: str) -> RunRecord | None:
        """Resolves `run_id` from ephemeral ring buffer first, then DuckDB `runs`."""
        eph = self.get_ephemeral_run(run_id)
        if eph is not None:
            return eph
        con = connect_db(self.db_path, read_only=True)
        try:
            row = con.execute(
                """
                SELECT
                    run_id, policy_hash, seed, primary_metric, aux_metrics_json,
                    steps, terminal_reason, penultimate_state_json,
                    action_hist_json, fn_call_counts_json, entropy_collapse_step,
                    action_bytes, step_byte_offsets
                FROM runs
                WHERE run_id = ?
                LIMIT 1
                """,
                [str(run_id)],
            ).fetchone()
            return _row_to_run_record(row) if row is not None else None
        finally:
            con.close()

    def load_cohort(
        self,
        cohort_id: str | None = None,
        policy_hash: str | None = None,
        generation: int | None = None,
        limit: int = 512,
    ) -> list[RunRecord]:
        clauses: list[str] = []
        params: list[Any] = []
        if cohort_id is not None:
            clauses.append("cohort_id = ?")
            params.append(str(cohort_id))
        if policy_hash is not None:
            clauses.append("policy_hash = ?")
            params.append(str(policy_hash))
        if generation is not None:
            clauses.append("generation = ?")
            params.append(int(generation))
        where_sql = ("WHERE " + " AND ".join(clauses)) if clauses else ""
        params.append(max(1, int(limit)))
        con = connect_db(self.db_path, read_only=True)
        try:
            rows = con.execute(
                f"""
                SELECT
                    run_id, policy_hash, seed, primary_metric, aux_metrics_json,
                    steps, terminal_reason, penultimate_state_json,
                    action_hist_json, fn_call_counts_json, entropy_collapse_step,
                    action_bytes, step_byte_offsets
                FROM runs
                {where_sql}
                ORDER BY seed ASC
                LIMIT ?
                """,
                params,
            ).fetchall()
            return [_row_to_run_record(r) for r in rows]
        finally:
            con.close()

    def query_sql(self, sql: str, max_rows: int = 50) -> str:
        """Executes a strictly validated read-only SQL query over `runs` / DuckDB tables."""
        err, clean, lead_kw = validate_readonly_sql(sql)
        if err is not None:
            return err
        low = strip_sql_comments_and_literals(clean).lower()
        final_sql = clean
        if lead_kw in ("select", "with") and " limit " not in f" {low} ":
            final_sql = f"{clean} LIMIT {int(max_rows)}"

        con = connect_db(self.db_path, read_only=True)
        try:
            try:
                con.execute("SET enable_external_access = false")
            except Exception as sec_exc:
                _LOG.warning(
                    "Failed disabling DuckDB external access in query_sql: %s",
                    sec_exc,
                )
            cur = con.execute(final_sql)
            cols = [d[0] for d in (cur.description or ())]
            rows = cur.fetchmany(int(max_rows))
            if not cols:
                return "(no columns returned)"
            lines = [" | ".join(cols)]
            lines.append(" | ".join("---" for _ in cols))
            total_chars = sum(len(x) + 1 for x in lines)
            max_sql_chars = 12_000
            cell_cap = 1600 if (len(cols) == 1 and len(rows) == 1) else 320
            truncated_rows = 0
            for idx_r, r in enumerate(rows):
                vals: list[str] = []
                for v in r:
                    if isinstance(v, (bytes, bytearray, memoryview)):
                        vals.append(f"<bytes:{len(v)}>")
                    else:
                        s_v = str(v)
                        if len(s_v) > cell_cap:
                            s_v = s_v[: cell_cap - 15] + "...[truncated]"
                        vals.append(s_v)
                row_s = " | ".join(vals)
                if total_chars + len(row_s) + 1 > max_sql_chars and idx_r > 0:
                    truncated_rows = len(rows) - idx_r
                    break
                lines.append(row_s)
                total_chars += len(row_s) + 1
            if not rows:
                lines.append("(0 rows)")
            elif truncated_rows > 0:
                lines.append(
                    f"... [SQL output capped at {max_sql_chars} chars ({truncated_rows} more rows omitted); narrow columns/LIMIT]"
                )
            return "\n".join(lines)
        except Exception as exc:
            return f"SQL Error: {type(exc).__name__}: {exc}"
        finally:
            con.close()

    def save_generation_event(
        self,
        *,
        gen_idx: int,
        mode: str,
        track: str,
        parent_hash: str,
        baseline_mean_primary: float,
        target_cliff_id: str,
        strategic_brief: str,
        contract_code: str,
        inner_iterations: int,
        inner_exit_reason: str,
        checkpoints_evaluated: int,
        promoted: bool,
        hot_updated: bool,
        verdicts: list[dict[str, Any]],
        usage_summary: dict[str, Any],
        cold_benchmark_primary: float | None = None,
        cold_benchmark_p95: float | None = None,
        gen0_benchmark_primary: float | None = None,
        gen0_benchmark_p95: float | None = None,
        cold_vs_gen0_delta: float | None = None,
    ) -> None:
        """Persists O(1) per-generation synthesis telemetry into `generations`."""
        con = connect_db(self.db_path, read_only=False)
        try:
            con.execute(
                """
                INSERT OR REPLACE INTO generations (
                    gen_idx, mode, track, parent_hash, baseline_mean_primary,
                    target_cliff_id, strategic_brief, contract_code,
                    inner_iterations, inner_exit_reason, checkpoints_evaluated,
                    promoted, hot_updated, verdicts_json, usage_json,
                    cold_benchmark_primary, cold_benchmark_p95,
                    gen0_benchmark_primary, gen0_benchmark_p95, cold_vs_gen0_delta
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    int(gen_idx),
                    str(mode),
                    str(track),
                    str(parent_hash),
                    float(baseline_mean_primary),
                    str(target_cliff_id),
                    str(strategic_brief),
                    str(contract_code),
                    int(inner_iterations),
                    str(inner_exit_reason),
                    int(checkpoints_evaluated),
                    bool(promoted),
                    bool(hot_updated),
                    json.dumps(verdicts),
                    json.dumps(usage_summary),
                    cold_benchmark_primary,
                    cold_benchmark_p95,
                    gen0_benchmark_primary,
                    gen0_benchmark_p95,
                    cold_vs_gen0_delta,
                ],
            )
        finally:
            con.close()

    def format_recent_history(self, limit: int = 5) -> str:
        """Formats recent `generations` outcomes so Strategist & Coder avoid cross-generation amnesia."""
        lim = max(1, int(limit))
        con = connect_db(self.db_path, read_only=True)
        try:
            tables = {str(r[0]) for r in con.execute("SHOW TABLES").fetchall()}
            if "generations" not in tables:
                return ""
            rows = con.execute(
                """
                SELECT gen_idx, mode, track, parent_hash, target_cliff_id,
                       baseline_mean_primary, inner_iterations,
                       inner_exit_reason, promoted, hot_updated, verdicts_json,
                       strategic_brief
                FROM generations
                ORDER BY gen_idx DESC
                LIMIT ?
                """,
                [lim],
            ).fetchall()
        except Exception as exc:
            _LOG.warning("format_recent_history failed: %s", exc)
            return ""
        finally:
            con.close()

        if not rows:
            return "(no prior generations yet)"

        lines = [
            "gen|mode|track|parent|cliff|base|iters(exit)|outcome|verdicts|brief",
        ]
        for r in reversed(rows):
            gi, md, trk, ph, cliff, bmp, ii, ex, prom, hot, v_j, brief = r
            try:
                verdicts = json.loads(str(v_j or "[]"))
            except Exception as v_exc:
                _LOG.warning("Failed parsing verdicts_json for gen %s: %s", gi, v_exc)
                verdicts = []
            v_parts: list[str] = []
            if isinstance(verdicts, list):
                for v in verdicts[:2]:
                    if not isinstance(v, dict):
                        continue
                    rsn = str(v.get("reason") or "").replace("|", "/").strip()[:60]
                    rsn_part = f" {rsn}" if rsn and v.get("status") != "PROMOTE" else ""
                    v_parts.append(
                        f"{v.get('status')}(W={v.get('wealth')},n={v.get('n_pairs')},"
                        f"d={v.get('mean_delta')}{rsn_part})"
                    )
            outcome = (
                "PROMOTED"
                if bool(prom)
                else ("HOT_UPDATED" if bool(hot) else "REJECTED")
            )
            brief_s = (
                str(brief or "").replace("\n", " ").replace("|", "/").strip()[:180]
            )
            ph_s = str(ph or "")[:8] or "-"
            cliff_s = str(cliff or "").strip() or "-"
            lines.append(
                f"G{int(gi)}|{md}|{trk}|{ph_s}|{cliff_s}|{0.0 if bmp is None else float(bmp):.3f}|"
                f"{int(ii)}({ex})|{outcome}|{', '.join(v_parts) or '-'}|{brief_s}"
            )
        return "\n".join(lines)

    def clear_generation_iterations(self, gen_idx: int) -> None:
        """Removes any prior `iterations` rows for `gen_idx` before starting/restarting it."""
        con = connect_db(self.db_path, read_only=False)
        try:
            con.execute(
                "DELETE FROM iterations WHERE gen_idx = ?",
                [int(gen_idx)],
            )
        finally:
            con.close()

    def save_iteration_event(
        self,
        *,
        gen_idx: int,
        iteration: int,
        workspace_changed: bool,
        turns_used: int,
        policy_hash_before: str,
        policy_hash_after: str,
        hypotheses: list[str],
        evidence_tools: list[str],
        tool_trace: list[dict[str, str]],
        coder_notes: str,
        validation_ok: bool | None,
        validation_error: str,
        dev_mean_primary: float | None,
        dev_collapses: int,
        contract_passed: bool | None,
        contract_score: float | None,
        contract_details: str,
        contract_error: str,
        auditor_raw_findings: list[dict[str, Any]],
        auditor_verified_findings: list[dict[str, Any]],
        auditor_raw_text: str,
    ) -> None:
        """Persists O(1) per-iteration Coder/Contract/Auditor telemetry into `iterations`."""
        event_id = f"g{int(gen_idx)}_it{int(iteration)}"
        con = connect_db(self.db_path, read_only=False)
        try:
            con.execute(
                """
                INSERT OR REPLACE INTO iterations (
                    event_id, gen_idx, iteration, workspace_changed, turns_used,
                    policy_hash_before, policy_hash_after, hypotheses_json,
                    evidence_tools_json, tool_trace_json, coder_notes,
                    validation_ok, validation_error, dev_mean_primary, dev_collapses,
                    contract_passed, contract_score, contract_details, contract_error,
                    auditor_raw_findings_json, auditor_verified_findings_json,
                    auditor_raw_text
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    event_id,
                    int(gen_idx),
                    int(iteration),
                    bool(workspace_changed),
                    int(turns_used),
                    str(policy_hash_before),
                    str(policy_hash_after),
                    json.dumps(hypotheses),
                    json.dumps(evidence_tools),
                    json.dumps(tool_trace),
                    str(coder_notes)[:2000],
                    validation_ok,
                    str(validation_error)[:2000],
                    dev_mean_primary,
                    int(dev_collapses),
                    contract_passed,
                    contract_score,
                    str(contract_details)[:1000],
                    str(contract_error)[:1000],
                    json.dumps(auditor_raw_findings),
                    json.dumps(auditor_verified_findings),
                    str(auditor_raw_text)[:2000],
                ],
            )
        finally:
            con.close()


__all__ = ["RunStore"]
