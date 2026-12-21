"""Token Usage Accounting, LLM Config, and Workspace Tool Dispatch (`lox/author/_tool_dispatch.py`)."""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from lox.analytics.unsupervised import (
    audit_belief_consistency,
    isolate_minimal_window,
)
from lox.author.llm_client import (
    call_llm_api,
    extract_cached_tokens,
    extract_usage_cost,
    extract_usage_tokens,
    resolve_api_key,
)
from lox.author.parsing import parse_tool_args, safe_as_int
from lox.author.workspace_tools import WorkspaceTools
from lox.core.records import RunRecord, compute_policy_hash
from lox.env.harness import NetHackHarness
from lox.lang.compiler import compile_policy_package
from lox.ui.console import ui

_LOG = logging.getLogger(__name__)

LLMCallable = Callable[
    [list[dict[str, Any]], list[dict[str, Any]], bool, str], dict[str, Any]
]
ExtraToolHandler = Callable[[dict[str, Any]], str]


class UsageLedger:
    """Thread-safe/per-generation token, reasoning, cache, and billed USD cost ledger."""

    calls: int
    prompt_tokens: int
    completion_tokens: int
    reasoning_tokens: int
    cached_tokens: int
    cost_usd: float
    by_role: dict[str, dict[str, Any]]

    def __init__(self) -> None:
        self.calls = 0
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.reasoning_tokens = 0
        self.cached_tokens = 0
        self.cost_usd = 0.0
        self.by_role = {}

    def _add_single_usage(self, role: str, usage: Any) -> None:
        if not isinstance(usage, dict):
            return
        p_toks, c_toks, r_toks = extract_usage_tokens(usage)
        cached = extract_cached_tokens(usage)
        cost = extract_usage_cost(usage)
        cost_v = 0.0 if cost is None else float(cost)

        self.calls += 1
        self.prompt_tokens += p_toks
        self.completion_tokens += c_toks
        self.reasoning_tokens += r_toks
        self.cached_tokens += cached
        self.cost_usd += cost_v

        role_key = str(role or "unknown")
        bucket = self.by_role.setdefault(
            role_key,
            {
                "calls": 0,
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "reasoning_tokens": 0,
                "cached_tokens": 0,
                "cost_usd": 0.0,
            },
        )
        bucket["calls"] += 1
        bucket["prompt_tokens"] += p_toks
        bucket["completion_tokens"] += c_toks
        bucket["reasoning_tokens"] += r_toks
        bucket["cached_tokens"] += cached
        bucket["cost_usd"] += cost_v

    def record(self, role: str, resp: dict[str, Any]) -> None:
        retry_usages = resp.get("_retry_usages")
        if isinstance(retry_usages, list):
            for u in retry_usages:
                self._add_single_usage(role, u)
        self._add_single_usage(role, resp.get("_usage"))

    def record_failed_usages(self, role: str, usages: list[dict[str, Any]]) -> None:
        for u in usages:
            self._add_single_usage(role, u)

    def to_dict(self) -> dict[str, Any]:
        cache_rate = (
            round(float(self.cached_tokens) / float(self.prompt_tokens), 4)
            if self.prompt_tokens > 0
            else 0.0
        )
        return {
            "calls": int(self.calls),
            "prompt_tokens": int(self.prompt_tokens),
            "completion_tokens": int(self.completion_tokens),
            "reasoning_tokens": int(self.reasoning_tokens),
            "cached_tokens": int(self.cached_tokens),
            "cache_hit_rate": cache_rate,
            "cost_usd": float(self.cost_usd),
            "by_role": {k: dict(v) for k, v in self.by_role.items()},
        }


def wrap_llm_with_usage(llm_fn: LLMCallable, ledger: UsageLedger) -> LLMCallable:
    """Wraps an `LLMCallable` to bill both successful responses and failed retry usages."""

    def _wrapped(
        messages: list[dict[str, Any]],
        tool_specs: list[dict[str, Any]],
        allow_tools: bool,
        agent_role: str,
    ) -> dict[str, Any]:
        try:
            resp = llm_fn(messages, tool_specs, allow_tools, agent_role)
        except Exception as exc:
            failed = getattr(exc, "failed_usages", None)
            if isinstance(failed, list):
                ledger.record_failed_usages(agent_role, failed)
            raise
        if isinstance(resp, dict):
            ledger.record(agent_role, resp)
        return resp

    return _wrapped


@dataclass(frozen=True)
class LLMConfig:
    provider: str = "openrouter"
    model: str = "z-ai/glm-5.3-flash:nitro"
    api_key: str | None = None
    base_url: str | None = None
    max_tokens: int = 32768
    reasoning_effort: str = "medium"
    routing: str = ""

    def make_caller(self) -> LLMCallable:
        resolved_key = resolve_api_key(self.provider, self.api_key)

        def _call(
            messages: list[dict[str, Any]],
            tool_specs: list[dict[str, Any]],
            allow_tools: bool,
            agent_role: str,
        ) -> dict[str, Any]:
            return call_llm_api(
                provider=self.provider,
                model=self.model,
                api_key=resolved_key,
                base_url=self.base_url,
                max_tokens=self.max_tokens,
                reasoning_effort=self.reasoning_effort,
                routing=self.routing,
                agent_role=agent_role,
                messages=messages,
                allow_tools=allow_tools,
                tool_specs=tool_specs,
            )

        return _call


def _lookup_run(tools: WorkspaceTools, run_id: str) -> RunRecord | None:
    rec = tools.run_store.get_run(run_id)
    if rec is not None:
        return rec
    for r in tools.cohort_runs:
        if r.run_id == run_id:
            return r
    return None


def dispatch_workspace_tool(
    name: str,
    raw_args: Any,
    tools: WorkspaceTools,
    *,
    turn_idx: int = 0,
    agent_role: str = "author",
    extra_handlers: dict[str, ExtraToolHandler] | None = None,
) -> str:
    """Parses tool arguments and executes a `WorkspaceTools` or extension handler."""
    t0 = time.monotonic()
    args, arg_err = parse_tool_args(raw_args)
    if arg_err is not None:
        ui.tool_call(turn_idx, name, str(raw_args)[:60], arg_err, 0.0, agent_role)
        return arg_err

    out: str
    arg_summary = ", ".join(f"{k}={str(v)[:24]}" for k, v in list(args.items())[:3])
    try:
        if extra_handlers and name in extra_handlers:
            out = str(extra_handlers[name](args))
        elif name == "list_files":
            out = "\n".join(tools.list_files()) or "(no files)"
        elif name == "read_file":
            out = tools.read_file(
                str(args.get("path", "")),
                start_line=safe_as_int(args.get("start_line"), 1),
                end_line=safe_as_int(args.get("end_line"), 600),
            )
        elif name == "grep_code":
            hits = tools.grep_code(str(args.get("pattern", "")))
            out = "\n".join(hits) if hits else "(no matches)"
        elif name == "edit_file":
            res = tools.edit_file(
                str(args.get("path", "")),
                str(args.get("old_str", "")),
                str(args.get("new_str", "")),
            )
            out = res.format_summary()
        elif name == "write_file":
            res = tools.write_file(
                str(args.get("path", "")),
                str(args.get("content", "")),
            )
            out = res.format_summary()
        elif name == "delete_file":
            res = tools.delete_file(str(args.get("path", "")))
            out = res.format_summary()
        elif name == "validate_workspace":
            res = tools.validate_now()
            out = res.format_summary()
        elif name == "trace_window":
            inc_raw = args.get("include_policy_fn")
            out = tools.trace_window(
                run_id=str(args.get("run_id", "")),
                start_step=safe_as_int(args.get("start_step"), 0),
                end_step=safe_as_int(args.get("end_step"), 40),
                include_policy_fn=True if inc_raw is None else bool(inc_raw),
            )
        elif name == "isolate_minimal_window":
            rid = str(args.get("run_id", ""))
            rec = _lookup_run(tools, rid)
            if rec is None:
                out = f"Error: run `{rid}` not found."
            else:
                win_sz = max(10, min(80, safe_as_int(args.get("window_size"), 40)))
                h = (
                    NetHackHarness(
                        role=tools.role,
                        max_steps=max(rec.steps + 16, 200),
                        allow_menu_linger=True,
                    )
                    if rec.action_bytes
                    else None
                )
                try:
                    s0, s1 = isolate_minimal_window(
                        rec, harness=h, window_radius=win_sz // 2, max_window=win_sz
                    )
                finally:
                    if h is not None:
                        h.close()
                out = json.dumps({"run_id": rid, "start_step": s0, "end_step": s1})
        elif name == "audit_belief_consistency":
            rid = str(args.get("run_id", ""))
            rec = _lookup_run(tools, rid)
            if rec is None:
                out = f"Error: run `{rid}` not found."
            elif not rec.action_bytes:
                out = f"Error: run `{rid}` has no replay bytes."
            else:
                pol_code, skills = tools.snapshot_workspace()
                p_hash = compute_policy_hash(pol_code, skills)
                if p_hash != rec.policy_hash and rec.policy_hash in tools._policy_registry:
                    pol_code, skills = tools._policy_registry[rec.policy_hash]
                compiled = compile_policy_package(pol_code, "", skills=skills)
                runner = compiled.create_runner()
                h = NetHackHarness(
                    role=tools.role,
                    max_steps=max(rec.steps + 16, 200),
                    allow_menu_linger=True,
                )
                try:
                    metrics = audit_belief_consistency(
                        rec, lambda s: runner.next_action(s)[0], harness=h
                    )
                finally:
                    h.close()
                out = json.dumps(metrics)
        elif name == "query_runs_sql":
            out = tools.query_runs_sql(str(args.get("sql", "")))
        elif name == "python_slice_logs":
            out = tools.python_slice_logs(str(args.get("code", "")))
        elif name == "query_wiki":
            out = tools.query_wiki(
                str(args.get("query", "")), k=safe_as_int(args.get("k"), 5)
            )
        elif name == "read_wiki_article":
            out = tools.read_wiki_article(
                title=str(args.get("title", "")),
                section=str(args.get("section", "")),
                offset=safe_as_int(args.get("offset"), 0),
                max_chars=safe_as_int(args.get("max_chars"), 6000),
            )
        elif name == "query_real_experts":
            out = tools.query_real_experts(
                str(args.get("query", "")),
                limit=safe_as_int(args.get("limit"), 10),
            )
        else:
            out = f"Error: unknown tool `{name}`."
    except Exception as exc:
        _LOG.warning("Tool `%s` execution error: %s", name, exc)
        out = f"Error executing `{name}`: {type(exc).__name__}: {exc}"

    elapsed_ms = (time.monotonic() - t0) * 1000.0
    ui.tool_call(turn_idx, name, arg_summary, out, elapsed_ms, agent_role)
    return out
