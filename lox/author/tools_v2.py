"""
LOX v2 Agent Tool Surface ("Hard Code Nothing").
Provides:
- Whole-file & exact-diff workspace editing (`list_files`, `read_file`, `edit_file`,
  `write_file`, `delete_file`, `grep_code`) backed by `validate_workspace` (`ruff` + sandbox + smoke).
- On-demand deterministic C replay (`trace_window`, max 80 steps per call, ~14ms fast-forward).
- Cohort analytics (`query_runs_sql`, sandboxed read-only `python_slice_logs`), offline
  `query_wiki`, and real-only `query_real_experts`.
- Full-horizon `run_dev_cohort` writing zero `ticks` rows.
"""

from __future__ import annotations

import ast
import io
import json
import re
import statistics
from pathlib import Path
from typing import Any

import numpy as np

from lox.core.records import (
    RunRecord,
    compute_policy_hash,
    unpack_step_offsets,
)
from lox.datasets.wiki import DEFAULT_WIKI_DB, WikiEngine
from lox.db.run_store import RunStore
from lox.db.schema import connect_db
from lox.env.actions import ACTION_BY_CHAR
from lox.env.harness import NetHackHarness, policy_handles_menus
from lox.env.state import GameState
from lox.lang.bundle import load_skills_dir
from lox.lang.compiler import (
    _SAFE_STDLIB_MODULES,
    SAFE_BUILTINS,
    compile_policy_package,
)
from lox.lang.instrument import ExecutionTracer, PolicyInstrumentTransformer
from lox.lang.sandbox import validate_python_code
from lox.lang.validate_v2 import ValidationResult, validate_workspace
from lox.runner.pool import PersistentEvalPool

MAX_TRACE_WINDOW = 80
MAX_SLICE_OUTPUT_CHARS = 16_000


def _format_action_bytes(b_slice: bytes) -> str:
    """Formats a 1-to-1 NLE action byte slice into a compact readable label."""
    if not b_slice:
        return "NOOP"
    tokens: list[str] = []
    for raw_b in b_slice:
        b = int(raw_b)
        if b == 27:
            tokens.append("ESC")
        elif b in (10, 13):
            tokens.append("CR")
        elif b == 32:
            tokens.append("SPACE")
        elif 1 <= b <= 26:
            tokens.append(f"C-{chr(b + 96)}")
        elif 33 <= b <= 126:
            ch = chr(b)
            act_name = ACTION_BY_CHAR.get(b)
            if act_name is not None and len(b_slice) == 1:
                tokens.append(act_name)
            else:
                tokens.append(ch)
        elif b >= 128:
            inner = b - 128
            ch_i = chr(inner) if 32 <= inner <= 126 else f"0x{inner:02x}"
            tokens.append(f"M-{ch_i}")
        else:
            tokens.append(f"0x{b:02x}")
    return "+".join(tokens)


def _format_nearby_entities(state: GameState, radius: int = 3) -> str:
    """Renders nearby visible monsters and objects within Chebyshev `radius`."""
    parts: list[str] = []
    hy, hx = int(state.y), int(state.x)
    try:
        for m in state.visible_monsters(exclude_self=True):
            if max(abs(m.y - hy), abs(m.x - hx)) <= radius:
                tag = (
                    "pet" if m.is_pet else (f"d{m.info.difficulty}" if m.info else "?")
                )
                parts.append(f"M:{m.name}@({m.y},{m.x})[{tag}]")
    except Exception:
        pass
    try:
        for o in state.visible_objects():
            if max(abs(o.y - hy), abs(o.x - hx)) <= radius:
                parts.append(f"O:{o.name}@({o.y},{o.x})")
    except Exception:
        pass
    return ", ".join(parts[:6]) if parts else "-"


def render_trace_window(
    record: RunRecord,
    start_step: int,
    end_step: int,
    include_policy_fn: bool = True,
    policy_code: str = "",
    skills: dict[str, str] | None = None,
    role: str = "val-hum-law-fem",
) -> str:
    """
    Replays `record.action_bytes` on demand in C up to `start_step`, then renders
    an untruncated compact tabular trace for `[start_step, end_step]` (max 80 steps).
    """
    if not record.action_bytes:
        return f"Error: run `{record.run_id}` has no stored `action_bytes` for replay."

    offsets = unpack_step_offsets(record.step_byte_offsets)
    total_steps = max(0, len(offsets) - 1) if len(offsets) >= 2 else int(record.steps)
    if total_steps <= 0:
        return f"Error: run `{record.run_id}` has 0 recorded steps."

    s0 = max(0, int(start_step))
    s1 = min(total_steps - 1, max(s0, int(end_step)))
    clamped_note = ""
    if (s1 - s0 + 1) > MAX_TRACE_WINDOW:
        s1 = s0 + MAX_TRACE_WINDOW - 1
        clamped_note = f" (clamped to {MAX_TRACE_WINDOW} steps)"

    # Optional shadow policy runner for exact active_fn attribution
    shadow_runner: Any = None
    if include_policy_fn and policy_code.strip():
        try:
            compiled = compile_policy_package(policy_code, "", skills=skills)
            shadow_runner = compiled.create_runner()
        except Exception:
            shadow_runner = None

    harness = NetHackHarness(
        role=role,
        max_steps=max(total_steps + 64, 1000),
        allow_menu_linger=policy_handles_menus(policy_code, skills)
        if policy_code.strip()
        else True,
    )
    try:
        start_byte = offsets[s0] if s0 < len(offsets) else len(record.action_bytes)
        state = harness.replay_bytes(
            seed=record.seed,
            recorded_bytes=record.action_bytes,
            stop_at_byte_idx=start_byte,
            exact_mem=True,
            settle_prompts=False,
            step_count_override=s0,
        )

        rows_out: list[str] = [
            f"### Trace Window `{record.run_id}` (seed={record.seed}, steps={s0}..{s1}/{total_steps}{clamped_note})",
            f"primary_metric={record.primary_metric:.3f} | terminal={record.terminal_reason} | entropy_collapse_step={record.entropy_collapse_step}",
            "",
            "| step | turn | dlvl | pos | hp | ac | active_fn | action | msg | nearby |",
            "| ---: | ---: | ---: | --- | --- | ---: | --- | --- | --- | --- |",
        ]

        buf = record.action_bytes
        raw_rows: list[tuple[tuple[Any, ...], int, str]] = []
        for step_idx in range(s0, s1 + 1):
            b_start = offsets[step_idx] if step_idx < len(offsets) else len(buf)
            b_end = offsets[step_idx + 1] if (step_idx + 1) < len(offsets) else len(buf)
            b_slice = buf[b_start:b_end]
            act_label = _format_action_bytes(b_slice)

            active_fn = "-"
            if shadow_runner is not None and not harness.done:
                try:
                    _, fn_nm = shadow_runner.next_action(state)
                    active_fn = str(fn_nm or "root")
                except Exception:
                    active_fn = "err"

            step_msgs: list[str] = []
            obs_tuple = harness._last_raw_tuple
            for raw_b in b_slice:
                if harness.done:
                    break
                b_val = int(raw_b)
                harness.action_bytes.append(b_val)
                try:
                    obs_tuple, harness.done = harness.nh.step(b_val)
                except RuntimeError as err:
                    if "Called step on finished NetHack" in str(err):
                        harness.done = True
                        break
                    raise
                raw_m = harness._extract_raw_message(obs_tuple)
                if raw_m and (not step_msgs or step_msgs[-1] != raw_m):
                    step_msgs.append(raw_m)

            harness.step_count = step_idx + 1
            harness._last_raw_tuple = obs_tuple
            state = GameState(
                obs_tuple,
                step_count=harness.step_count,
                mem=harness.mem,
                obs_keys=harness._obs_keys,
                obs_idx_map=harness._idx_map,
            )
            if step_msgs:
                state._message_cache = " | ".join(step_msgs)
            harness.mem.update(state, action_name=act_label, messages=step_msgs)

            msg_clean = (
                str(state.message or "")
                .replace("|", "/")
                .replace("\n", " ")
                .strip()[:140]
            )
            nearby = _format_nearby_entities(state).replace("|", "/")
            sig = (
                state.depth,
                state.y,
                state.x,
                state.hp,
                state.max_hp,
                state.ac,
                active_fn,
                act_label,
                msg_clean,
                nearby,
            )
            row_str = (
                f"| {step_idx} | {state.turn} | {state.depth} | ({state.y},{state.x}) "
                f"| {state.hp}/{state.max_hp} | {state.ac} | {active_fn} "
                f"| {act_label} | {msg_clean or '-'} | {nearby} |"
            )
            raw_rows.append((sig, step_idx, row_str))
            if harness.done:
                break

        # Lossless RLE over strictly identical consecutive state/action/msg/nearby rows
        i = 0
        n_rows = len(raw_rows)
        while i < n_rows:
            j = i + 1
            while j < n_rows and raw_rows[j][0] == raw_rows[i][0]:
                j += 1
            run_len = j - i
            if run_len >= 4:
                rows_out.append(raw_rows[i][2])
                rows_out.append(
                    f"| ... | ... | ... | ... | ... | ... | ... "
                    f"| (x{run_len - 2} identical steps: {raw_rows[i + 1][1]}..{raw_rows[j - 2][1]}) | - | - |"
                )
                rows_out.append(raw_rows[j - 1][2])
            else:
                for k in range(i, j):
                    rows_out.append(raw_rows[k][2])
            i = j

        return "\n".join(rows_out)
    finally:
        harness.close()


def run_sandboxed_slice_code(
    code: str,
    runs: list[RunRecord],
    max_loop_ticks: int = 100_000,
) -> str:
    """
    Executes read-only Python analytics over `runs` (list of `RunRecord.to_summary_dict()`)
    inside the LOX AST + builtins sandbox with captured stdout.
    """
    src = str(code or "").strip()
    if not src:
        return "Error: empty `code`."
    try:
        tree = validate_python_code(src, filename="<slice>")
    except Exception as exc:
        return f"Sandbox Validation Error: {type(exc).__name__}: {exc}"

    tree = PolicyInstrumentTransformer(is_macro_module=False).visit(tree)
    ast.fix_missing_locations(tree)
    code_obj = compile(tree, filename="<slice>", mode="exec")

    buf = io.StringIO()

    def _safe_print(*args: Any, **kwargs: Any) -> None:
        sep = str(kwargs.get("sep", " "))
        end = str(kwargs.get("end", "\n"))
        buf.write(sep.join(str(a) for a in args) + end)

    builtins_ns = dict(SAFE_BUILTINS)
    builtins_ns["print"] = _safe_print
    tracer = ExecutionTracer(max_loop_ticks=max_loop_ticks)
    ns: dict[str, Any] = {
        "__builtins__": builtins_ns,
        "__name__": "lox_slice",
        "_lox_tracer": tracer.make_proxy(),
        "runs": [r.to_summary_dict() for r in runs],
        "math": _SAFE_STDLIB_MODULES["math"],
        "collections": _SAFE_STDLIB_MODULES["collections"],
        "itertools": _SAFE_STDLIB_MODULES["itertools"],
        "functools": _SAFE_STDLIB_MODULES["functools"],
        "re": _SAFE_STDLIB_MODULES["re"],
        "np": _SAFE_STDLIB_MODULES["np"],
        "numpy": _SAFE_STDLIB_MODULES["numpy"],
        "statistics": statistics,
        "json": json,
    }
    try:
        exec(code_obj, ns)
    except Exception as exc:
        partial = buf.getvalue()
        return f"{partial}\nRuntime Error: {type(exc).__name__}: {exc}".strip()

    out = buf.getvalue().strip()
    if not out and "result" in ns:
        out = repr(ns["result"])
    if not out:
        return "(no output; call `print(...)` or assign `result = ...`)"
    if len(out) > MAX_SLICE_OUTPUT_CHARS:
        return (
            out[:MAX_SLICE_OUTPUT_CHARS]
            + f"\n... [output capped at {MAX_SLICE_OUTPUT_CHARS} chars]"
        )
    return out


class WorkspaceTools:
    """
    Shared v2 tool surface for `ProactiveStrategist`, `DiagnosticianCoder`, and
    `ExecutionAuditor`. All workspace edits are exact/whole-file and mechanically
    validated with `validate_workspace` (`ruff` + sandbox + 200-step smoke test).
    """

    def __init__(
        self,
        workspace_dir: Path | str,
        run_store: RunStore,
        eval_pool: PersistentEvalPool | None = None,
        wiki_db_path: str = DEFAULT_WIKI_DB,
        cohort_runs: list[RunRecord] | None = None,
        smoke_seed: int = 1,
        smoke_steps: int = 200,
        role: str = "val-hum-law-fem",
        auto_validate: bool = True,
    ) -> None:
        self.workspace_dir = Path(workspace_dir).resolve()
        self.workspace_dir.mkdir(parents=True, exist_ok=True)
        self.run_store = run_store
        self.eval_pool = eval_pool
        self._wiki_db_path = wiki_db_path
        self._wiki: WikiEngine | None = None
        self.cohort_runs: list[RunRecord] = list(cohort_runs or [])
        self.smoke_seed = int(smoke_seed)
        self.smoke_steps = int(smoke_steps)
        self.role = role
        self.auto_validate = bool(auto_validate)
        self._policy_registry: dict[str, tuple[str, dict[str, str]]] = {}
        self.register_current_workspace_policy()

    def _resolve_safe_path(self, rel_path: str) -> Path:
        raw = str(rel_path or "").strip()
        if not raw:
            raise ValueError("Path must be non-empty.")
        p = Path(raw)
        if p.is_absolute():
            raise ValueError(f"Absolute paths are forbidden: {rel_path}")
        resolved = (self.workspace_dir / p).resolve()
        try:
            resolved.relative_to(self.workspace_dir)
        except ValueError as exc:
            raise ValueError(f"Path escapes workspace boundary: {rel_path}") from exc
        return resolved

    def snapshot_workspace(self) -> tuple[str, dict[str, str]]:
        """Reads current `(policy_code, skills)` directly from `workspace_dir`."""
        pol_path = self.workspace_dir / "policy.py"
        pol_code = pol_path.read_text(encoding="utf-8") if pol_path.is_file() else ""
        skills_dir = self.workspace_dir / "skills"
        skills = load_skills_dir(skills_dir) if skills_dir.is_dir() else {}
        return pol_code, skills

    def register_policy_source(
        self, policy_code: str, skills: dict[str, str] | None = None
    ) -> str:
        """Caches `(policy_code, skills)` keyed by `policy_hash` for `trace_window` attribution."""
        p_hash = compute_policy_hash(policy_code, skills)
        self._policy_registry[p_hash] = (policy_code, dict(skills or {}))
        return p_hash

    def register_current_workspace_policy(self) -> str | None:
        pol_code, skills = self.snapshot_workspace()
        if not pol_code.strip():
            return None
        return self.register_policy_source(pol_code, skills)

    # --- Codebase Tools ---

    def list_files(self) -> list[str]:
        files: list[str] = []
        for p in sorted(self.workspace_dir.rglob("*.py")):
            if "__pycache__" in p.parts:
                continue
            rel = str(p.relative_to(self.workspace_dir)).replace("\\", "/")
            files.append(rel)
        return files

    def read_file(self, path: str, start_line: int = 1, end_line: int = 200) -> str:
        try:
            target = self._resolve_safe_path(path)
        except ValueError as exc:
            return f"Error: {exc}"
        if not target.is_file():
            return f"Error: file `{path}` does not exist."
        lines = target.read_text(encoding="utf-8").splitlines()
        total = len(lines)
        s_i = max(1, int(start_line))
        e_i = min(total, max(s_i, int(end_line)))
        body = "\n".join(f"{ln}: {lines[ln - 1]}" for ln in range(s_i, e_i + 1))
        rel = str(target.relative_to(self.workspace_dir)).replace("\\", "/")
        tail = (
            f"\n... ({total - e_i} more lines; pass start_line={e_i + 1}, end_line={min(total, e_i + 200)})"
            if e_i < total
            else ""
        )
        return f"### {rel} (lines {s_i}-{e_i} of {total})\n{body}{tail}"

    def _maybe_validate(self) -> ValidationResult:
        self.register_current_workspace_policy()
        if not self.auto_validate:
            return ValidationResult(ok=True)
        return validate_workspace(
            self.workspace_dir,
            smoke_seed=self.smoke_seed,
            smoke_steps=self.smoke_steps,
            role=self.role,
        )

    def edit_file(self, path: str, old_str: str, new_str: str) -> ValidationResult:
        try:
            target = self._resolve_safe_path(path)
        except ValueError as exc:
            return ValidationResult(ok=False, sandbox_errors=[str(exc)])
        if not target.is_file():
            return ValidationResult(
                ok=False, sandbox_errors=[f"File `{path}` does not exist."]
            )
        if not old_str:
            return ValidationResult(
                ok=False, sandbox_errors=["`old_str` must be non-empty."]
            )
        text = target.read_text(encoding="utf-8")
        count = text.count(old_str)
        if count == 0:
            return ValidationResult(
                ok=False,
                sandbox_errors=[f"`old_str` not found in `{path}` (0 matches)."],
            )
        if count > 1:
            return ValidationResult(
                ok=False,
                sandbox_errors=[
                    f"`old_str` is ambiguous in `{path}` ({count} matches); provide more surrounding context."
                ],
            )
        updated = text.replace(old_str, new_str, 1)
        target.write_text(updated, encoding="utf-8")
        return self._maybe_validate()

    def write_file(self, path: str, content: str) -> ValidationResult:
        try:
            target = self._resolve_safe_path(path)
        except ValueError as exc:
            return ValidationResult(ok=False, sandbox_errors=[str(exc)])
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(str(content), encoding="utf-8")
        return self._maybe_validate()

    def delete_file(self, path: str) -> ValidationResult:
        try:
            target = self._resolve_safe_path(path)
        except ValueError as exc:
            return ValidationResult(ok=False, sandbox_errors=[str(exc)])
        rel = str(target.relative_to(self.workspace_dir)).replace("\\", "/")
        if rel == "policy.py":
            return ValidationResult(
                ok=False, sandbox_errors=["Cannot delete entrypoint `policy.py`."]
            )
        if not target.is_file():
            return ValidationResult(
                ok=False, sandbox_errors=[f"File `{path}` does not exist."]
            )
        target.unlink()
        return self._maybe_validate()

    def grep_code(self, pattern: str, max_hits: int = 50) -> list[str]:
        pat_str = str(pattern or "")
        if not pat_str:
            return []
        try:
            rx = re.compile(pat_str)
        except re.error as exc:
            return [f"Regex error: {exc}"]
        cap = max(1, int(max_hits))
        hits: list[str] = []
        total_matches = 0
        for rel in self.list_files():
            p = self.workspace_dir / rel
            for idx, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
                if rx.search(line):
                    total_matches += 1
                    if len(hits) < cap:
                        hits.append(f"{rel}:{idx}: {line[:160]}")
        if total_matches > cap:
            hits.append(f"... ({total_matches - cap} more matches truncated)")
        return hits

    # --- On-Demand C Replay ---

    def trace_window(
        self,
        run_id: str,
        start_step: int,
        end_step: int,
        include_policy_fn: bool = True,
    ) -> str:
        rec = self.run_store.get_run(run_id)
        if rec is None:
            for c_rec in self.cohort_runs:
                if c_rec.run_id == run_id:
                    rec = c_rec
                    break
        if rec is None:
            return f"Error: run `{run_id}` not found in RunStore or active cohort."
        pol_code, skills = self._policy_registry.get(rec.policy_hash, ("", {}))
        if not pol_code:
            cur_pol, cur_sk = self.snapshot_workspace()
            if (
                cur_pol.strip()
                and compute_policy_hash(cur_pol, cur_sk) == rec.policy_hash
            ):
                pol_code, skills = cur_pol, cur_sk
        return render_trace_window(
            record=rec,
            start_step=start_step,
            end_step=end_step,
            include_policy_fn=include_policy_fn,
            policy_code=pol_code,
            skills=skills,
            role=self.role,
        )

    # --- Cohort Inspection & External Knowledge ---

    def query_runs_sql(self, sql: str) -> str:
        return self.run_store.query_sql(sql)

    def python_slice_logs(self, code: str, runs: list[RunRecord] | None = None) -> str:
        target_runs = runs if runs is not None else self.cohort_runs
        return run_sandboxed_slice_code(code, target_runs)

    def query_wiki(self, query: str, k: int = 5) -> str:
        if self._wiki is None:
            self._wiki = WikiEngine(db_path=self._wiki_db_path)
        return self._wiki.query(query, top_k=max(1, int(k)))

    def query_real_experts(self, query: str, limit: int = 10) -> str:
        """
        Queries ONLY real ingested human/ttyrec `expert_runs` / `expert_ticks`
        (strictly excluding any legacy synthetic `nle_ref_trace_%` rows).
        """
        q = str(query or "").strip()
        lim = max(1, min(int(limit), 30))
        con = connect_db(self.run_store.db_path, read_only=True)
        try:
            like_pat = f"%{q}%"
            rows = con.execute(
                """
                SELECT run_id, source, player, role, max_depth, score, turns,
                       end_reason, summary_digest
                FROM expert_runs
                WHERE source != 'nle_reference'
                  AND run_id NOT LIKE 'nle_ref_trace_%'
                  AND (
                      ? = ''
                      OR summary_digest ILIKE ?
                      OR game_log ILIKE ?
                      OR dumplog_text ILIKE ?
                      OR role ILIKE ?
                  )
                ORDER BY max_depth DESC, score DESC
                LIMIT ?
                """,
                [q, like_pat, like_pat, like_pat, like_pat, lim],
            ).fetchall()
            if not rows:
                return f"No real expert runs matching `{q}`."
            lines = [
                f"### Real Expert Runs matching `{q}` ({len(rows)} row(s))",
                "| run_id | source | role | max_depth | score | turns | end_reason | digest |",
                "| --- | --- | --- | ---: | ---: | ---: | --- | --- |",
            ]
            for r in rows:
                rid, src, _player, rl, md, sc, tn, er, dig = r
                dig_s = str(dig or "").replace("\n", " ").replace("|", "/")[:140]
                lines.append(
                    f"| {rid} | {src} | {rl} | {md} | {sc} | {tn} | {er} | {dig_s} |"
                )
            return "\n".join(lines)
        finally:
            con.close()

    # --- Full-Horizon Dev Cohort Execution ---

    def run_dev_cohort(
        self,
        n_seeds: int = 32,
        max_steps: int = 10_000,
        seed_set: str = "dev_rotating",
        gen_idx: int = 0,
    ) -> dict[str, Any]:
        """
        Evaluates current workspace on `n_seeds` at full `max_steps` horizon (no 4000-step
        blind spot), persists `RunRecord`s into `RunStore` (zero `ticks` writes), and
        returns a structured `CohortReport` dictionary.
        """
        if self.eval_pool is None:
            raise RuntimeError("`eval_pool` is required to run `run_dev_cohort`.")
        pol_code, skills = self.snapshot_workspace()
        p_hash = self.register_policy_source(pol_code, skills)

        base_offset = (
            200_000 + int(gen_idx) * 1_000 if seed_set == "dev_rotating" else 100_000
        )
        seeds = [base_offset + i for i in range(max(1, int(n_seeds)))]
        cohort_id = f"{seed_set}_g{int(gen_idx)}_{p_hash[:8]}"

        records = self.eval_pool.evaluate_v2(
            policy_code=pol_code,
            seeds=seeds,
            skills=skills,
            max_steps=int(max_steps),
            cohort_id=cohort_id,
            store_replay_bytes=True,
        )
        self.run_store.save_cohort(
            records,
            cohort_id=cohort_id,
            generation=int(gen_idx),
            store_replay_bytes=True,
        )
        self.cohort_runs = list(records)

        primaries = [r.primary_metric for r in records]
        term_counts: dict[str, int] = {}
        ent_collapses = 0
        for r in records:
            term_counts[r.terminal_reason] = term_counts.get(r.terminal_reason, 0) + 1
            if r.entropy_collapse_step is not None:
                ent_collapses += 1

        return {
            "cohort_id": cohort_id,
            "policy_hash": p_hash,
            "n_runs": len(records),
            "max_steps": int(max_steps),
            "mean_primary": float(np.mean(primaries)) if primaries else 0.0,
            "p90_primary": float(np.percentile(primaries, 90)) if primaries else 0.0,
            "max_primary": float(max(primaries)) if primaries else 0.0,
            "terminal_counts": term_counts,
            "entropy_collapse_count": ent_collapses,
            "runs": records,
        }


__all__ = [
    "MAX_TRACE_WINDOW",
    "WorkspaceTools",
    "render_trace_window",
    "run_sandboxed_slice_code",
]
