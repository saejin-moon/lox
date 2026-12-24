"""
LOX 2.5-Role Synthesis Agents (`lox/author/roles.py`):
1. `ProactiveStrategist`: Diagnoses hazard cliffs / transition bottlenecks and submits sandboxed `evaluate_contract`.
2. `DiagnosticianCoderSession`: Bounded per-iteration editor with rolling Attempt Ledger & Differential Diagnosis Gate.
3. `ExecutionAuditor` (0.5 role): Anomaly-gated, evidence-witness verifier.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from lox.analytics.unsupervised import HazardCliff, TransitionDAG
from lox.author._contracts import (
    DEFAULT_CAPABILITY_CONTRACT_CODE,
    DEFAULT_PURIFY_CONTRACT_CODE,
    ContractScore,
    ContractValidationError,
    GenerationContract,
    execute_contract,
    validate_contract_callable,
)
from lox.author._telemetry_fmt import (
    AuditFinding,
    filter_by_execution_witness,
    format_cohort_telemetry,
)
from lox.author._tool_dispatch import (
    ExtraToolHandler,
    LLMCallable,
    LLMConfig,
    UsageLedger,
    dispatch_workspace_tool,
    wrap_llm_with_usage,
)
from lox.author.llm_client import (
    ReasoningExhaustedError,
    compact_messages_blockwise,
)
from lox.author.parsing import parse_tool_args, safe_as_int
from lox.author.prompts import (
    AUDITOR_SYSTEM_PROMPT,
    AUDITOR_TOOL_SPECS,
    CODER_SYSTEM_PROMPT,
    CODER_TOOL_SPECS,
    STRATEGIST_SYSTEM_PROMPT,
    STRATEGIST_TOOL_SPECS,
)
from lox.author.workspace_tools import WorkspaceTools
from lox.core.records import RunRecord, compute_policy_hash
from lox.engine.archive import ArchivedPolicy
from lox.engine.evalue_gate import GateMode, PolicySnapshot
from lox.lang.bundle import extract_json_payload
from lox.ui.console import ui

_LOG = logging.getLogger(__name__)

_EVIDENCE_TOOLS = frozenset(
    {
        "python_slice_logs",
        "trace_window",
        "isolate_minimal_window",
        "audit_belief_consistency",
        "query_runs_sql",
        "inspect_checkpoint",
        "run_counterfactual",
    }
)
_EDIT_TOOLS = frozenset({"edit_file", "write_file", "delete_file"})


@dataclass(frozen=True)
class EditSummary:
    workspace_changed: bool
    changed_files: list[str] = field(default_factory=list)
    hypotheses_recorded: list[str] = field(default_factory=list)
    evidence_tools_used: list[str] = field(default_factory=list)
    tool_trace: list[dict[str, str]] = field(default_factory=list)
    notes: str = ""
    turns_used: int = 0
    hit_turn_limit: bool = False
    policy_hash_before: str = ""
    policy_hash_after: str = ""


@dataclass(frozen=True)
class InnerCheckpoint:
    iteration: int
    policy: PolicySnapshot
    policy_hash: str
    dev_runs: list[RunRecord]
    contract_score: ContractScore
    mean_primary: float


def _append_user_notice(messages: list[dict[str, Any]], notice: str) -> None:
    """Appends a user turn notice without creating consecutive `role='user'` messages."""
    if messages and messages[-1].get("role") == "user":
        prev = str(messages[-1].get("content") or "").rstrip()
        messages[-1]["content"] = f"{prev}\n\n{notice}" if prev else notice
    else:
        messages.append({"role": "user", "content": notice})


def _extract_tool_calls(resp: dict[str, Any]) -> list[dict[str, Any]]:
    raw = resp.get("tool_calls")
    if not isinstance(raw, list):
        return []
    out: list[dict[str, Any]] = []
    for idx, tc in enumerate(raw):
        if not isinstance(tc, dict):
            continue
        fn = tc.get("function")
        if isinstance(fn, dict):
            name = str(fn.get("name") or "")
            args = fn.get("arguments")
        else:
            name = str(tc.get("name") or "")
            args = tc.get("arguments")
        out.append(
            {
                "id": str(tc.get("id") or f"tc_{idx}"),
                "name": name,
                "arguments": args,
                "raw": tc,
            }
        )
    return out


class ProactiveStrategist:
    """Role 1: Diagnoses systemic cliffs and produces a sandboxed `GenerationContract`."""

    llm_fn: LLMCallable
    max_turns: int

    def __init__(self, llm_fn: LLMCallable, max_turns: int = 8) -> None:
        self.llm_fn = llm_fn
        self.max_turns = max(1, int(max_turns))

    def plan(
        self,
        *,
        mode: GateMode,
        parent_policy: ArchivedPolicy,
        hazard_cliffs: list[HazardCliff],
        transition_dag: TransitionDAG,
        tools: WorkspaceTools,
        base_runs: list[RunRecord],
        frontier_summary: str = "",
        recent_history: str = "",
        archive_summary: str = "",
        track: str = "COLD",
        gens_since_promotion: int = 0,
        schema_md: str = "",
        extra_tool_specs: list[dict[str, Any]] | None = None,
        extra_tool_handlers: dict[str, ExtraToolHandler] | None = None,
        base_dev_runs: list[RunRecord] | None = None,
    ) -> GenerationContract:
        cliff_lines = [c.format_summary() for c in hazard_cliffs] or ["(none)"]
        ws_outline = tools.describe_workspace()
        base_tel = format_cohort_telemetry(base_runs, title="Cohort Telemetry Summary")
        dev_tel = (
            "\n\n" + format_cohort_telemetry(base_dev_runs, title="Base Dev Telemetry")
            if base_dev_runs
            else ""
        )
        user_msg = "\n".join(
            [
                f"Mode: `{mode}` | Track: `{track}` | Stalled gens: {gens_since_promotion}",
                f"Parent policy: hash=`{parent_policy.policy_hash[:10]}` primary={parent_policy.primary_metric:.3f} loc={parent_policy.total_loc}",
                f"\n### Archive Summary\n{archive_summary or '(none)'}",
                f"\n### Recent Campaign History\n{recent_history or '(none)'}",
                f"\n### Workspace Outline\n{ws_outline}",
                f"\n### Frontier Checkpoints\n{frontier_summary or '(none)'}",
                f"\n### DuckDB Schema\n{schema_md}" if schema_md else "",
                "\n<!-- LOX_CACHE_BREAKPOINT -->",
                "\n### Unsupervised Hazard Cliffs\n" + "\n".join(cliff_lines),
                "\n" + transition_dag.format_summary(),
                "\n" + base_tel + dev_tel,
                "\nInspect relevant traces/files and call `submit_contract`.",
            ]
        )

        messages: list[dict[str, Any]] = [
            {"role": "system", "content": STRATEGIST_SYSTEM_PROMPT},
            {"role": "user", "content": user_msg},
        ]
        tool_specs = list(STRATEGIST_TOOL_SPECS) + list(extra_tool_specs or [])
        compact_anchor = 0

        for turn in range(self.max_turns):
            msgs_for_llm, compact_anchor = compact_messages_blockwise(
                messages, prev_compact_asst_idx=compact_anchor
            )
            is_last_turn = (turn == self.max_turns - 1) and self.max_turns >= 3
            turn_specs = (
                [
                    spec
                    for spec in tool_specs
                    if str((spec.get("function") or {}).get("name") or "")
                    == "submit_contract"
                ]
                or tool_specs
                if is_last_turn
                else tool_specs
            )
            try:
                resp = self.llm_fn(msgs_for_llm, turn_specs, True, "strategist")
            except ReasoningExhaustedError as exc:
                ui.warn(
                    f"[strategist] ReasoningExhaustedError on turn {turn + 1} ({exc}); falling back to default {mode} contract."
                )
                break
            content = str(resp.get("content") or "")
            tool_calls = _extract_tool_calls(resp)

            if not tool_calls:
                parsed = extract_json_payload(content)
                if isinstance(parsed, dict) and parsed.get("contract_code"):
                    c_code = str(parsed["contract_code"])
                    brief = str(parsed.get("strategic_brief") or "Target bottleneck.")
                    cliff_id = str(parsed.get("target_cliff_id") or "")
                    tgt_mod = str(parsed.get("target_module") or "").strip()
                    tgt_act = str(parsed.get("target_action") or "").strip().upper()
                    err_msg = self._validate_submitted_contract(
                        c_code, mode=mode, base_runs=base_runs
                    )
                    if err_msg is None:
                        return GenerationContract(
                            strategic_brief=brief,
                            target_cliff_id=cliff_id,
                            contract_code=c_code,
                            mode=mode,
                            target_module=tgt_mod,
                            target_action=tgt_act,
                        )
                    messages.append({"role": "assistant", "content": content})
                    messages.append({"role": "user", "content": err_msg})
                    continue
                messages.append({"role": "assistant", "content": content})
                messages.append(
                    {
                        "role": "user",
                        "content": "Call `submit_contract` with your strategic_brief, target_cliff_id, and contract_code.",
                    }
                )
                continue

            messages.append(
                {
                    "role": "assistant",
                    "content": content,
                    "tool_calls": [
                        tc["raw"] for tc in tool_calls if "function" in tc["raw"]
                    ]
                    or [
                        {
                            "id": tc["id"],
                            "type": "function",
                            "function": {
                                "name": tc["name"],
                                "arguments": (
                                    tc["arguments"]
                                    if isinstance(tc["arguments"], str)
                                    else json.dumps(tc["arguments"] or {})
                                ),
                            },
                        }
                        for tc in tool_calls
                    ],
                }
            )

            for tc in tool_calls:
                t_name = tc["name"]
                if t_name == "submit_contract":
                    args, arg_err = parse_tool_args(tc["arguments"])
                    if arg_err is not None:
                        messages.append(
                            {
                                "role": "tool",
                                "tool_call_id": tc["id"],
                                "name": t_name,
                                "content": arg_err,
                            }
                        )
                        continue
                    c_code = str(args.get("contract_code") or "")
                    brief = str(args.get("strategic_brief") or "Target bottleneck.")
                    cliff_id = str(args.get("target_cliff_id") or "")
                    tgt_mod = str(args.get("target_module") or "").strip()
                    tgt_act = str(args.get("target_action") or "").strip().upper()
                    err_msg = self._validate_submitted_contract(
                        c_code, mode=mode, base_runs=base_runs
                    )
                    if err_msg is None:
                        ui.tool_call(
                            turn + 1,
                            "submit_contract",
                            brief[:40],
                            "Contract accepted",
                            0.0,
                            "strategist",
                        )
                        return GenerationContract(
                            strategic_brief=brief,
                            target_cliff_id=cliff_id,
                            contract_code=c_code,
                            mode=mode,
                            target_module=tgt_mod,
                            target_action=tgt_act,
                        )
                    ui.tool_call(
                        turn + 1,
                        "submit_contract",
                        brief[:40],
                        err_msg[:60],
                        0.0,
                        "strategist",
                    )
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tc["id"],
                            "name": t_name,
                            "content": err_msg,
                        }
                    )
                else:
                    reply = dispatch_workspace_tool(
                        t_name,
                        tc["arguments"],
                        tools,
                        turn_idx=turn + 1,
                        agent_role="strategist",
                        extra_handlers=extra_tool_handlers,
                    )
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tc["id"],
                            "name": t_name,
                            "content": reply,
                        }
                    )

            rem_turns = self.max_turns - 1 - turn
            if rem_turns == 2 and self.max_turns >= 4:
                _append_user_notice(
                    messages,
                    "Budget notice: 2 turns remain. Stop exploring and call `submit_contract` now with `strategic_brief`, `target_cliff_id`, and `contract_code`.",
                )
            elif rem_turns == 1 and self.max_turns >= 3:
                _append_user_notice(
                    messages,
                    "Final turn: you MUST call `submit_contract` right now (do not call exploration tools), or the default contract will be used.",
                )

        ui.warn("[strategist] Max turns reached without valid contract; using default.")
        default_code = (
            DEFAULT_PURIFY_CONTRACT_CODE
            if mode == "PURIFY"
            else DEFAULT_CAPABILITY_CONTRACT_CODE
        )
        return GenerationContract(
            strategic_brief=f"Default {mode} progression contract.",
            target_cliff_id=hazard_cliffs[0].cluster_id if hazard_cliffs else "",
            contract_code=default_code,
            mode=mode,
        )

    @staticmethod
    def _validate_submitted_contract(
        contract_code: str,
        *,
        mode: GateMode,
        base_runs: list[RunRecord],
    ) -> str | None:
        import ast as _ast

        try:
            score_self = validate_contract_callable(contract_code, base_runs)
        except ContractValidationError as exc:
            return f"CONTRACT_VALIDATION_ERROR: {exc}"
        # Catch common hallucinated top-level RunRecord summary keys via AST
        # (without false-positiving on nested `r["aux_metrics"].get("policy_exceptions")`
        # or `r["penultimate_state"].get("death_cause")`).
        _bad_top_level: dict[str, str] = {
            "policy_exceptions": "`policy_exceptions` is inside `r['aux_metrics']`, not top-level `r` (or check `r['terminal_reason'] == 'exception'`).",
            "total_loc": "`total_loc` is not present in `RunRecord` dicts (PURIFY LOC reduction is enforced externally by the outer gate).",
            "death_cause": "`death_cause` is inside `r['penultimate_state']`, not top-level `r`.",
            "hunger_state": "`hunger_state` is inside `r['penultimate_state']`, not top-level `r`.",
        }
        try:
            tree = _ast.parse(contract_code)
            for node in _ast.walk(tree):
                if (
                    isinstance(node, _ast.Call)
                    and isinstance(node.func, _ast.Attribute)
                    and node.func.attr == "get"
                    and isinstance(node.func.value, _ast.Name)
                    and node.args
                    and isinstance(node.args[0], _ast.Constant)
                    and isinstance(node.args[0].value, str)
                    and node.args[0].value in _bad_top_level
                    and node.func.value.id in ("r", "row", "rec", "run")
                ):
                    k = node.args[0].value
                    return f"CONTRACT_VALIDATION_ERROR: Invalid top-level key `{k}` — {_bad_top_level[k]}"
                if (
                    isinstance(node, _ast.Subscript)
                    and isinstance(node.value, _ast.Name)
                    and isinstance(node.slice, _ast.Constant)
                    and isinstance(node.slice.value, str)
                    and node.slice.value in _bad_top_level
                    and node.value.id in ("r", "row", "rec", "run")
                ):
                    k = node.slice.value
                    return f"CONTRACT_VALIDATION_ERROR: Invalid top-level key `{k}` — {_bad_top_level[k]}"
        except SyntaxError:
            pass
        if mode == "CAPABILITY" and base_runs and score_self.passed:
            return (
                "CONTRACT_VALIDATION_ERROR: In CAPABILITY mode, `evaluate_contract(baseline, baseline)` "
                "already returns `passed=True`! Emit a stricter contract that fails on unchanged baseline."
            )
        return None


def _auto_failure_tail_windows(
    runs: list[RunRecord] | None,
    tools: WorkspaceTools,
    *,
    max_windows: int = 2,
    tail_steps: int = 15,
    max_chars_each: int = 3_500,
) -> str:
    """Renders compact last-`tail_steps` trace windows for up to `max_windows` diverse failure runs."""
    if not runs or max_windows <= 0:
        return ""
    eligible = [
        r
        for r in runs
        if getattr(r, "action_bytes", b"") and int(r.steps) > 0
    ]
    if not eligible:
        return ""

    picked: list[RunRecord] = []
    used_ids: set[str] = set()
    used_keys: set[tuple[str, str]] = set()

    # Prioritize exception / zero_turn_stall first, then diverse death/horizon causes
    ordered = sorted(
        eligible,
        key=lambda r: (
            0
            if str(r.terminal_reason) in ("exception", "zero_turn_stall")
            else (1 if r.entropy_collapse_step is not None else 2),
            float(r.primary_metric),
            int(r.steps),
            int(r.seed),
        ),
    )
    for r in ordered:
        ps = r.penultimate_state or {}
        key = (str(r.terminal_reason or ""), str(ps.get("death_cause") or ""))
        if r.run_id in used_ids or (picked and key in used_keys):
            continue
        picked.append(r)
        used_ids.add(r.run_id)
        used_keys.add(key)
        if len(picked) >= max_windows:
            break

    blocks: list[str] = []
    for r in picked:
        s1 = int(r.steps) - 1
        s0 = max(0, s1 - (max(1, int(tail_steps)) - 1))
        try:
            win = tools.trace_window(
                r.run_id,
                start_step=s0,
                end_step=s1,
                include_policy_fn=False,
            )
        except Exception as exc:
            _LOG.warning(
                "Auto failure tail window failed for %s: %s", r.run_id, exc
            )
            continue
        if not win or win.startswith("Error:"):
            continue
        if len(win) > max_chars_each:
            win = win[:max_chars_each] + "\n... [truncated]"
        blocks.append(win)

    if not blocks:
        return ""
    return (
        "\n### Auto-Attached Failure Tail Windows (last "
        f"{tail_steps} steps)\n" + "\n\n".join(blocks)
    )


class DiagnosticianCoderSession:
    """Role 2: Bounded per-attempt Coder with message reset, Attempt Ledger, and Diagnosis Gate."""

    contract: GenerationContract
    base_runs: list[RunRecord]
    llm_fn: LLMCallable
    max_turns_per_step: int
    iteration: int
    attempt_ledger: list[str]
    messages: list[dict[str, Any]]

    def __init__(
        self,
        contract: GenerationContract,
        base_runs: list[RunRecord],
        llm_fn: LLMCallable,
        max_turns_per_step: int = 8,
        *,
        recent_history: str = "",
        archive_summary: str = "",
        frontier_summary: str = "",
        schema_md: str = "",
    ) -> None:
        self.contract = contract
        self.base_runs = list(base_runs)
        self.llm_fn = llm_fn
        self.max_turns_per_step = max(1, int(max_turns_per_step))
        self.iteration = 0
        self.attempt_ledger = []
        self.messages = []
        self._recent_history = recent_history
        self._archive_summary = archive_summary
        self._frontier_summary = frontier_summary
        self._schema_md = schema_md
        self._diagnosis_completed = False

    def record_attempt_outcome(
        self,
        *,
        iteration: int,
        policy_hash: str,
        changed_files: list[str],
        dev_mean: float | None,
        contract_passed: bool | None,
        contract_score: float | None,
        outcome: str,
        notes: str = "",
    ) -> None:
        mean_s = f"{dev_mean:.3f}" if dev_mean is not None else "-"
        sc_s = f"{contract_score:+.3f}" if contract_score is not None else "-"
        files_s = ",".join(changed_files) if changed_files else "-"
        self.attempt_ledger.append(
            f"- Iter {iteration} | hash=`{policy_hash[:8]}` | files=[{files_s}] | "
            f"mean={mean_s} | passed={contract_passed} ({sc_s}) | outcome={outcome} | {notes}"
        )

    def step(
        self,
        *,
        audit_findings: list[AuditFinding],
        tools: WorkspaceTools,
        latest_runs: list[RunRecord] | None = None,
        base_dev_runs: list[RunRecord] | None = None,
        best_ckpt_banner: str = "",
        revert_fn: Callable[[str], str] | None = None,
        skip_diagnosis_gate: bool = False,
        extra_tool_specs: list[dict[str, Any]] | None = None,
        extra_tool_handlers: dict[str, ExtraToolHandler] | None = None,
        phase_tag: str = "CODER",
        agent_role_tag: str | None = None,
    ) -> EditSummary:
        pol_before, sk_before = tools.snapshot_workspace()
        hash_before = compute_policy_hash(pol_before, sk_before)

        tgt_mod_s = str(getattr(self.contract, "target_module", "") or "").strip()
        tgt_act_s = str(getattr(self.contract, "target_action", "") or "").strip()
        target_line = (
            f"Mode: `{self.contract.mode}` | Parent: `{hash_before[:8]}` | Target cliff: `{self.contract.target_cliff_id or '-'}`"
            + (f" | Target module: `{tgt_mod_s}`" if tgt_mod_s else "")
            + (f" | Target action (incubate): `{tgt_act_s}`" if tgt_act_s else "")
        )
        shared_prefix = "\n".join(
            [
                target_line,
                f"Strategic Brief: {self.contract.strategic_brief}",
                f"\n### Acceptance Contract\n```python\n{self.contract.contract_code.strip()}\n```",
                f"\n### Archive Summary\n{self._archive_summary or '(none)'}",
                f"\n### Recent History\n{self._recent_history or '(none)'}",
                f"\n### Frontier Summary\n{self._frontier_summary or '(none)'}",
                f"\n### DuckDB Schema\n{self._schema_md}" if self._schema_md else "",
                "\n"
                + format_cohort_telemetry(
                    base_dev_runs if base_dev_runs is not None else self.base_runs,
                    title="Baseline Telemetry",
                ),
            ]
        )

        focus_set = (
            {str(self.contract.target_module).strip()}
            if getattr(self.contract, "target_module", "")
            else None
        )
        dynamic_parts: list[str] = [
            f"### Current Attempt (iteration={self.iteration + 1}, phase={phase_tag})",
            tools.describe_workspace(focus_files=focus_set),
        ]
        if best_ckpt_banner:
            dynamic_parts.append(f"\n### Best Checkpoint\n{best_ckpt_banner}")
        if self.attempt_ledger:
            dynamic_parts.append(
                "\n### Attempt Ledger\n" + "\n".join(self.attempt_ledger)
            )
        if audit_findings:
            dynamic_parts.append(
                "\n### Verification & Audit Findings\n"
                + "\n".join(f.format_for_prompt() for f in audit_findings)
            )
        if latest_runs is not None:
            dynamic_parts.append(
                "\n"
                + format_cohort_telemetry(
                    latest_runs, title="Latest Diagnostic Telemetry"
                )
            )
        tail_source = (
            latest_runs
            if latest_runs
            else (base_dev_runs if base_dev_runs else self.base_runs)
        )
        tail_windows = _auto_failure_tail_windows(tail_source, tools)
        if tail_windows:
            dynamic_parts.append(tail_windows)

        user_prompt = (
            shared_prefix
            + "\n<!-- LOX_CACHE_BREAKPOINT -->\n"
            + "\n".join(dynamic_parts)
        )
        self.messages = [
            {"role": "system", "content": CODER_SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ]

        has_witness = any(f.kind == "execution_witness" for f in audit_findings)
        gate_required = (not skip_diagnosis_gate) and (
            self.iteration == 0 or has_witness or not self._diagnosis_completed
        )

        hypotheses_recorded: list[str] = []
        evidence_tools_used: list[str] = []
        changed_files: list[str] = []
        tool_trace: list[dict[str, Any]] = []
        seen_calls: set[tuple[str, str]] = set()
        xml_reprompted = False
        tool_specs = list(CODER_TOOL_SPECS) + list(extra_tool_specs or [])
        eff_role = agent_role_tag or f"coder_it{self.iteration + 1}"
        compact_anchor = 0
        turns_used = 0
        hit_turn_limit = False
        validated_since_last_edit = False
        last_validated_hash: str | None = None
        final_notes = ""

        for turn in range(self.max_turns_per_step):
            turns_used += 1
            msgs_for_llm, compact_anchor = compact_messages_blockwise(
                self.messages, prev_compact_asst_idx=compact_anchor
            )
            try:
                resp = self.llm_fn(msgs_for_llm, tool_specs, True, eff_role)
            except ReasoningExhaustedError as exc:
                ui.warn(
                    f"[{eff_role}] ReasoningExhaustedError on turn {turn + 1} ({exc}); ending iteration gracefully."
                )
                final_notes = f"Aborted turn {turn + 1}: ReasoningExhaustedError ({exc})"
                hit_turn_limit = True
                break
            content = str(resp.get("content") or "")
            tool_calls = _extract_tool_calls(resp)
            if content.strip():
                final_notes = content.strip()

            if not tool_calls:
                self.messages.append({"role": "assistant", "content": content})
                if (
                    not xml_reprompted
                    and turn < self.max_turns_per_step - 1
                    and any(
                        tag in content
                        for tag in (
                            "<record_hypotheses>",
                            "<edit_file>",
                            "<write_file>",
                            "<trace_window>",
                            "<validate_workspace>",
                            "<submit_contract>",
                        )
                    )
                ):
                    xml_reprompted = True
                    _append_user_notice(
                        self.messages,
                        "Protocol error: you emitted raw XML tags instead of a structured tool call. "
                        "Invoke the tool via the function-calling API now.",
                    )
                    continue
                break

            self.messages.append(
                {
                    "role": "assistant",
                    "content": content,
                    "tool_calls": [
                        {
                            "id": tc["id"],
                            "type": "function",
                            "function": {
                                "name": tc["name"],
                                "arguments": (
                                    tc["arguments"]
                                    if isinstance(tc["arguments"], str)
                                    else json.dumps(tc["arguments"] or {})
                                ),
                            },
                        }
                        for tc in tool_calls
                    ],
                }
            )

            for tc in tool_calls:
                t_name = tc["name"]
                args, arg_err = parse_tool_args(tc["arguments"])
                canon_args = json.dumps(args, sort_keys=True) if arg_err is None else str(tc["arguments"])
                dedup_key = (t_name, canon_args)
                if arg_err is not None:
                    reply = arg_err
                elif t_name not in _EDIT_TOOLS and t_name != "record_hypotheses" and dedup_key in seen_calls:
                    reply = (
                        f"Duplicate call skipped: `{t_name}` was already called with identical arguments "
                        "earlier in this iteration with no intervening edits. Reuse the prior output or try a different call."
                    )
                    ui.tool_call(turn + 1, t_name, canon_args[:40], "dedup skipped", 0.0, eff_role)
                elif t_name == "record_hypotheses":
                    raw_h = args.get("hypotheses")
                    cleaned_h = (
                        [str(x).strip() for x in raw_h if str(x).strip()]
                        if isinstance(raw_h, list)
                        else []
                    )
                    distinct_h = list(dict.fromkeys(cleaned_h))
                    if len(distinct_h) < 2:
                        reply = "TOOL_ARG_ERROR: `record_hypotheses` requires >= 2 distinct hypotheses."
                    else:
                        hypotheses_recorded = distinct_h
                        reply = f"Recorded {len(distinct_h)} hypotheses."
                    ui.tool_call(
                        turn + 1,
                        "record_hypotheses",
                        f"n={len(distinct_h)}",
                        reply,
                        0.0,
                        eff_role,
                    )
                elif t_name == "revert_workspace":
                    tgt = str(args.get("target") or "best")
                    if revert_fn is not None:
                        reply = str(revert_fn(tgt))
                    else:
                        reply = "Error: revert_workspace handler not configured."
                    ui.tool_call(
                        turn + 1, "revert_workspace", tgt, reply, 0.0, eff_role
                    )
                elif t_name in _EDIT_TOOLS:
                    if gate_required and (
                        len(hypotheses_recorded) < 2 or not evidence_tools_used
                    ):
                        reply = (
                            "DIFFERENTIAL_DIAGNOSIS_GATE_BLOCKED: Call `record_hypotheses` "
                            "(>= 2 distinct hypotheses) and at least one evidence tool "
                            "(`python_slice_logs`, `trace_window`, `isolate_minimal_window`, "
                            "`audit_belief_consistency`, `query_runs_sql`, `inspect_checkpoint`, "
                            "`run_counterfactual`) before modifying workspace files."
                        )
                        ui.tool_call(
                            turn + 1,
                            t_name,
                            str(args.get("path", "")),
                            reply,
                            0.0,
                            eff_role,
                        )
                    else:
                        self._diagnosis_completed = True
                        reply = dispatch_workspace_tool(
                            t_name,
                            tc["arguments"],
                            tools,
                            turn_idx=turn + 1,
                            agent_role=eff_role,
                            extra_handlers=extra_tool_handlers,
                        )
                        validated_since_last_edit = False
                        seen_calls.clear()
                        rel_p = str(args.get("path") or "").strip()
                        if rel_p and rel_p not in changed_files:
                            changed_files.append(rel_p)
                elif t_name == "validate_workspace":
                    cur_pol, cur_sk = tools.snapshot_workspace()
                    cur_hash = compute_policy_hash(cur_pol, cur_sk)
                    if last_validated_hash is not None and cur_hash == last_validated_hash:
                        reply = "Validation PASSED (ok=True, unchanged workspace since last passing `validate_workspace`)."
                        ui.tool_call(turn + 1, "validate_workspace", "", "cached pass", 0.0, eff_role)
                    else:
                        reply = dispatch_workspace_tool(
                            t_name,
                            tc["arguments"],
                            tools,
                            turn_idx=turn + 1,
                            agent_role=eff_role,
                            extra_handlers=extra_tool_handlers,
                        )
                        if "Validation PASSED" in reply:
                            last_validated_hash = cur_hash
                    validated_since_last_edit = True
                else:
                    reply = dispatch_workspace_tool(
                        t_name,
                        tc["arguments"],
                        tools,
                        turn_idx=turn + 1,
                        agent_role=eff_role,
                        extra_handlers=extra_tool_handlers,
                    )
                    if t_name in _EVIDENCE_TOOLS and not reply.startswith("Error:"):
                        if t_name not in evidence_tools_used:
                            evidence_tools_used.append(t_name)

                if len(hypotheses_recorded) >= 2 and evidence_tools_used:
                    self._diagnosis_completed = True

                call_ok = not reply.startswith(("Error:", "Validation FAILED", "TOOL_ARG_ERROR", "DIFFERENTIAL_DIAGNOSIS_GATE_BLOCKED", "Duplicate call skipped"))
                if arg_err is None and t_name not in _EDIT_TOOLS and call_ok:
                    seen_calls.add(dedup_key)
                tool_trace.append(
                    {
                        "tool": t_name,
                        "args": canon_args[:160],
                        "ok": call_ok,
                        "reply": reply[:240],
                    }
                )
                self.messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc["id"],
                        "name": t_name,
                        "content": reply,
                    }
                )

            if turn == self.max_turns_per_step - 1:
                hit_turn_limit = True
            else:
                rem_turns = self.max_turns_per_step - 1 - turn
                if (
                    not changed_files
                    and rem_turns == 4
                    and self.max_turns_per_step >= 6
                ):
                    _append_user_notice(
                        self.messages,
                        "Budget notice: 4 turns remain in this iteration. "
                        "If diagnosis is complete, apply your workspace edits now (`edit_file` / `write_file`) and reserve a turn for `validate_workspace`.",
                    )
                elif (
                    not changed_files
                    and rem_turns == 1
                    and self.max_turns_per_step >= 3
                ):
                    _append_user_notice(
                        self.messages,
                        "Final turn: apply your edit if confident, or cleanly report that diagnosis is inconclusive / no edit is needed.",
                    )
                elif (
                    changed_files
                    and not validated_since_last_edit
                    and rem_turns in (1, 2)
                    and self.max_turns_per_step >= 4
                ):
                    _append_user_notice(
                        self.messages,
                        f"Budget notice: {rem_turns} turn(s) remain and workspace edits are unvalidated — call `validate_workspace` now before finishing.",
                    )

        pol_after, sk_after = tools.snapshot_workspace()
        hash_after = compute_policy_hash(pol_after, sk_after)
        self.iteration += 1
        return EditSummary(
            workspace_changed=(hash_after != hash_before),
            changed_files=changed_files,
            hypotheses_recorded=hypotheses_recorded,
            evidence_tools_used=evidence_tools_used,
            tool_trace=tool_trace,
            notes=final_notes,
            turns_used=turns_used,
            hit_turn_limit=hit_turn_limit,
            policy_hash_before=hash_before,
            policy_hash_after=hash_after,
        )


class ExecutionAuditor:
    """Role 3 (0.5): Anomaly-gated, evidence-witness verifier (zero static inspection tools)."""

    llm_fn: LLMCallable
    max_turns: int
    last_raw_text: str

    def __init__(self, llm_fn: LLMCallable, max_turns: int = 6) -> None:
        self.llm_fn = llm_fn
        self.max_turns = max(1, int(max_turns))
        self.last_raw_text = ""

    @staticmethod
    def should_audit(
        *,
        contract_score: ContractScore,
        dev_runs: list[RunRecord],
        base_runs: list[RunRecord],
        purify_loc_miss: AuditFinding | None = None,
        always_audit_passes: bool = False,
    ) -> tuple[bool, str]:
        dev_exc = sum(
            1
            for r in dev_runs
            if str(r.terminal_reason or "").lower() == "exception"
            or float((r.aux_metrics or {}).get("policy_exceptions", 0.0)) > 0.0
        )
        if dev_exc > 0:
            return True, f"exceptions={dev_exc}"

        dev_col = sum(1 for r in dev_runs if r.entropy_collapse_step is not None)
        base_col = sum(1 for r in base_runs if r.entropy_collapse_step is not None)
        dev_rate = dev_col / float(max(1, len(dev_runs)))
        base_rate = base_col / float(max(1, len(base_runs)))
        if dev_col >= 2 and dev_rate > base_rate + 0.15:
            return True, f"collapse_spike={dev_rate:.1%} vs {base_rate:.1%}"

        if contract_score.passed and purify_loc_miss is None:
            if dev_runs and all(float(r.primary_metric) <= 0.0 for r in dev_runs):
                return True, "zero_signal_pass"
            if always_audit_passes:
                return True, "always_audit_passes"
            return False, "clean_pass_skipped"

        return False, "clean_miss_skipped"

    @staticmethod
    def _parse_findings_list(raw_list: Any) -> list[AuditFinding]:
        if not isinstance(raw_list, list):
            return []
        findings: list[AuditFinding] = []
        for item in raw_list:
            if not isinstance(item, dict):
                continue
            raw_seed = item.get("seed")
            seed_val: int | None = None
            if raw_seed is not None and not isinstance(raw_seed, bool):
                try:
                    seed_val = int(raw_seed)
                except (TypeError, ValueError):
                    seed_val = None
            raw_frac = item.get("affected_run_fraction")
            try:
                frac = 0.0 if raw_frac is None else float(raw_frac)
            except (TypeError, ValueError):
                frac = 0.0
            findings.append(
                AuditFinding(
                    seed=seed_val,
                    start_step=safe_as_int(item.get("start_step"), 0),
                    end_step=safe_as_int(item.get("end_step"), 0),
                    observed_behavior=str(item.get("observed_behavior") or ""),
                    affected_run_fraction=frac,
                    kind="execution_witness",
                )
            )
        return findings

    def audit(
        self,
        *,
        contract: GenerationContract,
        contract_score: ContractScore,
        dev_runs: list[RunRecord],
        base_runs: list[RunRecord],
        tools: WorkspaceTools,
    ) -> list[AuditFinding]:
        user_msg = "\n".join(
            [
                f"Contract brief: {contract.strategic_brief}",
                f"Contract score: passed={contract_score.passed}, score={contract_score.score:.3f}, details={contract_score.details}",
                "\n"
                + format_cohort_telemetry(dev_runs, title="Candidate Dev Telemetry"),
                "\n" + format_cohort_telemetry(base_runs, title="Baseline Telemetry"),
                "\nInspect worst/anomalous runs if needed, then call `submit_audit(findings=...)`.",
            ]
        )
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": AUDITOR_SYSTEM_PROMPT},
            {"role": "user", "content": user_msg},
        ]
        self.last_raw_text = ""

        for turn in range(self.max_turns):
            resp = self.llm_fn(messages, AUDITOR_TOOL_SPECS, True, "auditor")
            content = str(resp.get("content") or "")
            if content:
                self.last_raw_text = content
            tool_calls = _extract_tool_calls(resp)
            if not tool_calls:
                parsed = extract_json_payload(content)
                if isinstance(parsed, dict) and "findings" in parsed:
                    return self._parse_findings_list(parsed["findings"])
                return []

            messages.append(
                {
                    "role": "assistant",
                    "content": content,
                    "tool_calls": [
                        {
                            "id": tc["id"],
                            "type": "function",
                            "function": {
                                "name": tc["name"],
                                "arguments": (
                                    tc["arguments"]
                                    if isinstance(tc["arguments"], str)
                                    else json.dumps(tc["arguments"] or {})
                                ),
                            },
                        }
                        for tc in tool_calls
                    ],
                }
            )
            for tc in tool_calls:
                t_name = tc["name"]
                if t_name == "submit_audit":
                    args, arg_err = parse_tool_args(tc["arguments"])
                    if arg_err is not None:
                        messages.append(
                            {
                                "role": "tool",
                                "tool_call_id": tc["id"],
                                "name": t_name,
                                "content": arg_err,
                            }
                        )
                        continue
                    self.last_raw_text = json.dumps(args)
                    findings = self._parse_findings_list(args.get("findings"))
                    ui.tool_call(
                        turn + 1,
                        "submit_audit",
                        f"n={len(findings)}",
                        f"submitted {len(findings)}",
                        0.0,
                        "auditor",
                    )
                    return findings
                reply = dispatch_workspace_tool(
                    t_name,
                    tc["arguments"],
                    tools,
                    turn_idx=turn + 1,
                    agent_role="auditor",
                )
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc["id"],
                        "name": t_name,
                        "content": reply,
                    }
                )
            rem_aud = self.max_turns - 1 - turn
            if rem_aud == 1 and self.max_turns >= 2:
                _append_user_notice(
                    messages,
                    "Final turn: stop exploring and call `submit_audit(findings=...)` right now.",
                )
        return []


__all__ = [
    "AuditFinding",
    "ContractScore",
    "ContractValidationError",
    "DEFAULT_CAPABILITY_CONTRACT_CODE",
    "DEFAULT_PURIFY_CONTRACT_CODE",
    "DiagnosticianCoderSession",
    "EditSummary",
    "ExecutionAuditor",
    "ExtraToolHandler",
    "GenerationContract",
    "InnerCheckpoint",
    "LLMCallable",
    "LLMConfig",
    "ProactiveStrategist",
    "UsageLedger",
    "execute_contract",
    "filter_by_execution_witness",
    "validate_contract_callable",
    "wrap_llm_with_usage",
]
