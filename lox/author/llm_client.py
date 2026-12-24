"""
HTTP LLM client, provider-first API key resolution, safe token accounting,
and tool-output context compaction for LOX Author sessions.
"""

from __future__ import annotations

import json
import math
import os
import re
import time
from typing import Any
from urllib.parse import urlparse

import httpx

from lox.ui.console import ui


def _is_local_endpoint(url: str) -> bool:
    """Returns True when `url` targets loopback/local-host interfaces."""
    try:
        host = (urlparse(str(url or "")).hostname or "").strip().lower()
    except ValueError:
        return False
    return host in ("localhost", "127.0.0.1", "::1", "0.0.0.0")


def resolve_chat_completions_url(provider: str, base_url: str | None = None) -> str:
    """
    Resolves and normalizes the OpenAI-compatible `/chat/completions` URL for `provider`.
    Handles standard OpenAI base URLs (bare host `:8080`, `/v1`, or full `/v1/chat/completions`).
    """
    prov = str(provider or "openrouter").strip().lower()
    raw = str(base_url or "").strip()
    if not raw:
        if prov == "openrouter":
            return "https://openrouter.ai/api/v1/chat/completions"
        if prov == "gemini":
            return "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"
        if prov == "polystrata":
            raw = (
                os.environ.get("POLYSTRATA_BASE_URL")
                or os.environ.get("STRATA_BASE_URL")
                or "http://127.0.0.1:8080/v1"
            ).strip()
        else:
            return "https://api.openai.com/v1/chat/completions"

    cleaned = raw.rstrip("/")
    if cleaned.endswith(("/chat/completions", "/completions", "/messages")):
        return cleaned
    if cleaned.endswith(("/v1", "/openai")):
        return f"{cleaned}/chat/completions"
    return f"{cleaned}/v1/chat/completions"


def _split_think_tags(content: str) -> tuple[str, str]:
    """
    Separates `<think>...</think>` (and truncated unclosed `<think>...`) blocks from `content`.
    Returns `(cleaned_content, extracted_thinking)`.
    """
    raw = str(content or "")
    if "<think>" not in raw:
        return raw, ""

    blocks: list[str] = [
        m.strip()
        for m in re.findall(r"<think>(.*?)</think>", raw, flags=re.DOTALL)
        if m.strip()
    ]
    cleaned = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL)
    if "<think>" in cleaned:
        before, after = cleaned.split("<think>", 1)
        cleaned = before
        if after.strip():
            blocks.append(after.strip())
    return cleaned.strip(), "\n\n".join(blocks)


def probe_openai_compat_models(
    provider: str,
    base_url: str | None = None,
    api_key: str | None = None,
    timeout_s: float = 5.0,
) -> list[str]:
    """
    Probes `/v1/models` on a local or OpenAI-compatible server (e.g. PolyStrata) at startup.
    Returns discovered model IDs or `[]` (logging a warning on connection failure).
    """
    comp_url = resolve_chat_completions_url(provider, base_url)
    if comp_url.endswith("/chat/completions"):
        models_url = comp_url[: -len("/chat/completions")] + "/models"
    else:
        parsed = urlparse(comp_url)
        models_url = f"{parsed.scheme}://{parsed.netloc}/v1/models"
    key = resolve_api_key(provider, api_key) or "polystrata-local"
    try:
        with httpx.Client(timeout=timeout_s) as client:
            resp = client.get(
                models_url,
                headers={"Authorization": f"Bearer {key}"},
            )
            resp.raise_for_status()
            payload = resp.json()
    except Exception as exc:
        ui.warn(
            f"[llm probe] Could not reach {models_url} ({type(exc).__name__}: {str(exc)[:120]})"
        )
        return []
    data = payload.get("data") if isinstance(payload, dict) else None
    if not isinstance(data, list):
        return []
    return [
        str(item["id"])
        for item in data
        if isinstance(item, dict) and item.get("id") is not None
    ]


def resolve_api_key(provider: str, explicit_key: str | None = None) -> str:
    """
    Resolves the API key matching `provider` first before falling back to generic env vars.
    Prevents an unrelated `OPENROUTER_API_KEY` or `OPENAI_API_KEY` from hijacking another provider.
    """
    if explicit_key and str(explicit_key).strip():
        return str(explicit_key).strip()
    prov = str(provider or "").strip().lower()
    env_order_by_provider: dict[str, tuple[str, ...]] = {
        "openrouter": ("OPENROUTER_API_KEY",),
        "gemini": ("GEMINI_API_KEY", "GOOGLE_API_KEY"),
        "openai": ("OPENAI_API_KEY",),
        "anthropic": ("ANTHROPIC_API_KEY",),
        "polystrata": ("POLYSTRATA_API_KEY", "STRATA_API_KEY"),
        "openai_compat": ("OPENAI_API_KEY", "LOCAL_API_KEY"),
        "local": ("LOCAL_API_KEY", "OPENAI_API_KEY"),
    }
    primary = env_order_by_provider.get(
        prov, ("OPENROUTER_API_KEY", "GEMINI_API_KEY", "OPENAI_API_KEY")
    )
    for var in primary:
        val = os.environ.get(var)
        if val and val.strip():
            return val.strip()
    # Secondary fallback only for unknown/custom OpenAI-compatible providers
    if prov not in env_order_by_provider:
        for var in ("OPENAI_API_KEY", "OPENROUTER_API_KEY", "GEMINI_API_KEY"):
            val = os.environ.get(var)
            if val and val.strip():
                return val.strip()
    return ""


def extract_usage_tokens(usage: Any) -> tuple[int, int, int]:
    """
    Safely extracts `(prompt_tokens, completion_tokens, reasoning_tokens)` from provider
    usage dicts, handling `None`, missing keys, or `null` `completion_tokens_details`.
    """
    if not isinstance(usage, dict):
        return 0, 0, 0
    try:
        p_toks = int(usage.get("prompt_tokens") or 0)
    except (TypeError, ValueError):
        p_toks = 0
    try:
        c_toks = int(usage.get("completion_tokens") or 0)
    except (TypeError, ValueError):
        c_toks = 0
    details = usage.get("completion_tokens_details")
    r_raw = details.get("reasoning_tokens") if isinstance(details, dict) else 0
    if r_raw is None:
        r_raw = usage.get("reasoning_tokens") or 0
    try:
        r_toks = int(r_raw or 0)
    except (TypeError, ValueError):
        r_toks = 0
    return p_toks, c_toks, r_toks


def extract_usage_cost(usage: Any) -> float | None:
    """
    Extracts exact provider-reported billed USD cost from `usage` (e.g. OpenRouter's
    `usage.cost`), returning `None` when unavailable so callers can fall back to rate tables.
    """
    if not isinstance(usage, dict):
        return None
    raw_cost = usage.get("cost")
    if raw_cost is None:
        raw_cost = usage.get("total_cost")
    if raw_cost is None or isinstance(raw_cost, bool):
        return None
    try:
        cost_f = float(raw_cost)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(cost_f) or cost_f < 0.0:
        return None
    return cost_f


def extract_cached_tokens(usage: Any) -> int:
    """Safely extracts provider-reported `cached_tokens` from `prompt_tokens_details`."""
    if not isinstance(usage, dict):
        return 0
    details = usage.get("prompt_tokens_details")
    raw = details.get("cached_tokens") if isinstance(details, dict) else None
    if raw is None:
        raw = usage.get("cached_tokens")
    if raw is None or isinstance(raw, bool):
        return 0
    try:
        return max(0, int(raw))
    except (TypeError, ValueError):
        return 0


class ReasoningExhaustedError(ValueError):
    """Raised when an LLM exhausts completion tokens inside reasoning without emitting content or tool calls."""


def _attach_failed_usages(exc: BaseException, usages: list[dict[str, Any]]) -> None:
    if usages:
        setattr(exc, "failed_usages", list(usages))


def _compact_before_cutoff(
    messages: list[dict[str, Any]],
    *,
    cutoff_idx: int,
    max_old_chars: int = 2400,
    head_chars: int = 1200,
    max_old_tool_arg_chars: int = 2400,
) -> list[dict[str, Any]]:
    """
    Compacts messages strictly before `cutoff_idx` while keeping messages at or after
    `cutoff_idx` 100% verbatim. Also masks superseded `read_file` outputs and strips
    old assistant `reasoning_content` / `reasoning_details` to prevent context rot.
    """
    # Track latest read per (path, start_line, end_line) AND latest write per path so
    # reading slice 201..400 never masks slice 1..200 of the same unchanged file, while
    # any edit/write/delete properly supersedes earlier reads of that path.
    latest_read_slice_idx: dict[tuple[str, int, int], int] = {}
    latest_write_idx: dict[str, int] = {}
    tool_call_meta: dict[str, tuple[str, str, int, int]] = {}
    for idx, m in enumerate(messages):
        if m.get("role") == "assistant" and m.get("tool_calls"):
            for tc in m.get("tool_calls") or []:
                if not isinstance(tc, dict):
                    continue
                tc_id = str(tc.get("id") or "")
                fn_obj = tc.get("function")
                if not isinstance(fn_obj, dict):
                    continue
                fn_nm = str(fn_obj.get("name") or "")
                if fn_nm in ("read_file", "edit_file", "write_file", "delete_file"):
                    raw_a = fn_obj.get("arguments")
                    path_val = ""
                    s_line = 1
                    e_line = 0
                    parsed_a: dict[str, Any] | None = None
                    if isinstance(raw_a, dict):
                        parsed_a = raw_a
                    elif isinstance(raw_a, str):
                        try:
                            tmp_a = json.loads(raw_a)
                            if isinstance(tmp_a, dict):
                                parsed_a = tmp_a
                        except Exception:
                            parsed_a = None
                    if parsed_a is not None:
                        path_val = str(parsed_a.get("path") or "")
                        raw_s = parsed_a.get("start_line")
                        raw_e = parsed_a.get("end_line")
                        if raw_s is not None and not isinstance(raw_s, bool):
                            try:
                                s_line = int(raw_s)
                            except (TypeError, ValueError):
                                s_line = 1
                        if raw_e is not None and not isinstance(raw_e, bool):
                            try:
                                e_line = int(raw_e)
                            except (TypeError, ValueError):
                                e_line = 0
                    if path_val:
                        if fn_nm == "read_file":
                            latest_read_slice_idx[(path_val, s_line, e_line)] = idx
                        else:
                            latest_write_idx[path_val] = idx
                        if tc_id:
                            tool_call_meta[tc_id] = (fn_nm, path_val, s_line, e_line)

    compacted: list[dict[str, Any]] = []
    for idx, m in enumerate(messages):
        if idx < cutoff_idx and m.get("role") == "tool":
            raw_c = str(m.get("content", "") or "")
            t_nm = str(m.get("name", "tool") or "tool")
            tc_id = str(m.get("tool_call_id") or "")
            meta = tool_call_meta.get(tc_id)
            if meta is not None and meta[0] == "read_file":
                _, r_path, s_line, e_line = meta
                latest_w = latest_write_idx.get(r_path, -1)
                latest_r = latest_read_slice_idx.get((r_path, s_line, e_line), -1)
                if max(latest_w, latest_r) > idx:
                    compacted.append(
                        {
                            **m,
                            "content": f"[superseded read_file `{r_path}` ({len(raw_c)} chars)]",
                        }
                    )
                    continue
                # Keep the latest active read_file slice of each file legible (up to 12000 chars)
                # so the Coder doesn't lose active source files and burn turns re-reading them.
                if len(raw_c) <= 12_000:
                    compacted.append(m)
                    continue
            if len(raw_c) > max_old_chars:
                if t_nm == "trace_window":
                    # Preserve header + final step table rows instead of dropping the table.
                    keep_h = 350
                    keep_t = min(1_100, max(400, head_chars))
                    compacted.append(
                        {
                            **m,
                            "content": (
                                f"{raw_c[:keep_h]}\n"
                                f"... [compacted middle of `{t_nm}`: {len(raw_c)} chars] ...\n"
                                f"{raw_c[-keep_t:]}"
                            ),
                        }
                    )
                    continue
                keep_chars = min(head_chars, 400) if t_nm == "grep_code" else head_chars
                compacted.append(
                    {
                        **m,
                        "content": (
                            f"{raw_c[:keep_chars]}\n"
                            f"... [compacted earlier `{t_nm}` output: {len(raw_c)} chars]"
                        ),
                    }
                )
                continue
        elif idx < cutoff_idx and m.get("role") == "assistant":
            m_clean = {
                k: v
                for k, v in m.items()
                if k not in ("reasoning_content", "reasoning_details")
            }
            if m_clean.get("tool_calls"):
                tcs = m_clean.get("tool_calls") or []
                changed_tc = False
                new_tcs: list[Any] = []
                for tc in tcs:
                    if isinstance(tc, dict):
                        fn_obj = tc.get("function")
                        if isinstance(fn_obj, dict):
                            raw_args = str(fn_obj.get("arguments", "") or "")
                            if len(raw_args) > max_old_tool_arg_chars:
                                fn_nm = str(fn_obj.get("name", "tool") or "tool")
                                new_fn = {
                                    **fn_obj,
                                    "arguments": json.dumps(
                                        {
                                            "_compacted": f"{fn_nm} args ({len(raw_args)} chars) omitted"
                                        }
                                    ),
                                }
                                new_tcs.append({**tc, "function": new_fn})
                                changed_tc = True
                                continue
                    new_tcs.append(tc)
                if changed_tc:
                    m_clean = {**m_clean, "tool_calls": new_tcs}
            compacted.append(m_clean)
            continue
        compacted.append(m)
    return compacted


def compact_tool_messages(
    messages: list[dict[str, Any]],
    keep_recent_turns: int = 4,
    max_old_chars: int = 2400,
    head_chars: int = 1200,
    max_old_tool_arg_chars: int = 2400,
) -> list[dict[str, Any]]:
    """
    Returns a shallow-copied message list where the last `keep_recent_turns` assistant/tool
    exchanges remain 100% verbatim while older large `role == 'tool'` outputs and oversized
    assistant `tool_calls` payloads are compacted to prevent quadratic context inflation.
    """
    asst_indices = [i for i, m in enumerate(messages) if m.get("role") == "assistant"]
    if len(asst_indices) <= keep_recent_turns:
        return messages
    cutoff_idx = asst_indices[-keep_recent_turns]
    return _compact_before_cutoff(
        messages,
        cutoff_idx=cutoff_idx,
        max_old_chars=max_old_chars,
        head_chars=head_chars,
        max_old_tool_arg_chars=max_old_tool_arg_chars,
    )


def _message_char_len(messages: list[dict[str, Any]]) -> int:
    """Fast character count across content, reasoning, and tool_calls payloads."""
    total = 0
    for m in messages:
        total += len(str(m.get("content") or ""))
        rc = m.get("reasoning_content")
        if rc:
            total += len(str(rc))
        rd = m.get("reasoning_details")
        if rd:
            total += len(str(rd))
        tcs = m.get("tool_calls")
        if tcs:
            for tc in tcs:
                if isinstance(tc, dict):
                    fn = tc.get("function") or {}
                    if isinstance(fn, dict):
                        total += len(str(fn.get("name") or "")) + len(
                            str(fn.get("arguments") or "")
                        )
    return total


def _truncate_text_middle(text: str, keep_chars: int, label: str = "output") -> str:
    s = str(text or "")
    if len(s) <= keep_chars:
        return s
    head = max(200, int(keep_chars * 0.7))
    tail = max(80, keep_chars - head)
    return (
        f"{s[:head]}\n... [{len(s) - head - tail} chars of {label} trimmed for context budget] ...\n"
        f"{s[-tail:]}"
    )


def shrink_messages_to_char_budget(
    messages: list[dict[str, Any]],
    *,
    max_chars: int = 240_000,
) -> list[dict[str, Any]]:
    """
    Compacts `messages` cleanly under `max_chars` without altering `max_tokens` or
    breaking `assistant.tool_calls` <-> `tool` pairing:
    1. Strips `reasoning_content` / `reasoning_details` from earlier assistant turns.
    2. Aggressively compacts older tool outputs and giant tool-call arguments.
    3. Progressively caps oversized tool messages in remaining turns.
    4. As a last resort, drops oldest complete middle turn groups while preserving
       `messages[0..1]` (system + initial task prompt) and the latest exchange.
    """
    budget = max(12_000, int(max_chars))
    cur = [dict(m) for m in messages]
    if _message_char_len(cur) <= budget:
        return cur

    asst_indices = [i for i, m in enumerate(cur) if m.get("role") == "assistant"]
    # Stage 1: Compact everything strictly before the latest 2 assistant turns
    if len(asst_indices) > 2:
        cur = _compact_before_cutoff(
            cur,
            cutoff_idx=asst_indices[-2],
            max_old_chars=1000,
            head_chars=500,
            max_old_tool_arg_chars=800,
        )
    if _message_char_len(cur) <= budget:
        return cur

    # Stage 2: Compact everything strictly before the latest assistant turn
    asst_indices = [i for i, m in enumerate(cur) if m.get("role") == "assistant"]
    if len(asst_indices) > 1:
        cur = _compact_before_cutoff(
            cur,
            cutoff_idx=asst_indices[-1],
            max_old_chars=600,
            head_chars=300,
            max_old_tool_arg_chars=400,
        )
    if _message_char_len(cur) <= budget:
        return cur

    # Stage 3: Strip reasoning fields on all turns except the last assistant turn & cap tool results
    last_asst = asst_indices[-1] if asst_indices else -1
    tool_indices = [i for i, m in enumerate(cur) if m.get("role") == "tool"]
    for i, m in enumerate(cur):
        if m.get("role") == "assistant" and i != last_asst:
            m.pop("reasoning_content", None)
            m.pop("reasoning_details", None)
    # Trim tool outputs progressively down until within budget
    for per_tool_cap in (6000, 3000, 1500, 700):
        if _message_char_len(cur) <= budget:
            return cur
        for ti in tool_indices:
            txt = str(cur[ti].get("content") or "")
            if len(txt) > per_tool_cap:
                t_nm = str(cur[ti].get("name") or "tool")
                cur[ti] = {
                    **cur[ti],
                    "content": _truncate_text_middle(txt, per_tool_cap, label=t_nm),
                }

    # Stage 4: Drop oldest complete middle turn slices between static prefix [0..1] and latest turn
    while _message_char_len(cur) > budget and len(cur) > 4:
        asst_idxs = [
            i for i, m in enumerate(cur) if m.get("role") == "assistant" and i >= 2
        ]
        if len(asst_idxs) < 2:
            break
        start_drop = asst_idxs[0]
        end_drop = asst_idxs[1]
        cur = cur[:start_drop] + cur[end_drop:]

    # Stage 5: If initial task prompt [0..1] + latest exchange still exceeds budget, trim user task middle
    if _message_char_len(cur) > budget:
        for i in range(min(2, len(cur))):
            c_txt = str(cur[i].get("content") or "")
            cap_i = int(budget * 0.45) if i == 1 else int(budget * 0.25)
            if len(c_txt) > cap_i:
                cur[i] = {
                    **cur[i],
                    "content": _truncate_text_middle(
                        c_txt, cap_i, label=f"prompt[{i}]"
                    ),
                }
    return cur


# Backwards-compatible exports + KV-cache-safe block compaction
def compact_messages_blockwise(
    messages: list[dict[str, Any]],
    *,
    block_turns: int = 4,
    keep_recent_turns: int = 3,
    max_old_chars: int = 2400,
    head_chars: int = 1200,
    max_old_tool_arg_chars: int = 2400,
    prev_compact_asst_idx: int = 0,
    max_prompt_chars: int = 240_000,
) -> tuple[list[dict[str, Any]], int]:
    """
    Freezes the compacted prompt prefix byte-for-byte between compaction blocks (`block_turns`)
    so provider KV caches stay warm across turns instead of thrashing every turn, while
    enforcing a hard `max_prompt_chars` ceiling so huge batched tool outputs never overflow
    local context windows (e.g. 128k/131k).
    Returns `(messages_for_llm, updated_prev_compact_asst_idx)`.
    """
    asst_indices = [i for i, m in enumerate(messages) if m.get("role") == "assistant"]
    if (len(asst_indices) - prev_compact_asst_idx) < max(1, int(block_turns)):
        if prev_compact_asst_idx <= 0 or prev_compact_asst_idx >= len(asst_indices):
            out = messages
            next_anchor = prev_compact_asst_idx
        else:
            # Keep the previously compacted prefix frozen byte-for-byte instead of reverting!
            out = _compact_before_cutoff(
                messages,
                cutoff_idx=asst_indices[prev_compact_asst_idx],
                max_old_chars=max_old_chars,
                head_chars=head_chars,
                max_old_tool_arg_chars=max_old_tool_arg_chars,
            )
            next_anchor = prev_compact_asst_idx
    else:
        out = compact_tool_messages(
            messages,
            keep_recent_turns=keep_recent_turns,
            max_old_chars=max_old_chars,
            head_chars=head_chars,
            max_old_tool_arg_chars=max_old_tool_arg_chars,
        )
        next_anchor = max(0, len(asst_indices) - max(1, int(keep_recent_turns)))

    if max_prompt_chars > 0 and _message_char_len(out) > int(max_prompt_chars):
        out = shrink_messages_to_char_budget(out, max_chars=int(max_prompt_chars))
        new_asst_count = sum(1 for m in out if m.get("role") == "assistant")
        next_anchor = min(next_anchor, max(0, new_asst_count - 1))
    return out, next_anchor


def _is_context_length_error_response(resp: httpx.Response) -> bool:
    if resp.status_code not in (400, 422):
        return False
    low = (resp.text or "").lower()
    return any(
        k in low
        for k in (
            "exceeds the context window",
            "context window",
            "context_length",
            "context length",
            "maximum context",
            "too many tokens",
            "prompt is too long",
        )
    )


def _raise_if_auth_error(resp: httpx.Response) -> None:
    if resp.status_code in (401, 402, 403):
        err_detail = resp.text[:200]
        try:
            err_detail = resp.json().get("error", {}).get("message") or err_detail
        except Exception:
            pass
        raise PermissionError(
            f"LLM API HTTP {resp.status_code}: {err_detail} "
            "(Check your provider API key in `.env` or environment)"
        )


def call_llm_api(
    *,
    provider: str,
    model: str,
    api_key: str,
    base_url: str | None,
    max_tokens: int,
    reasoning_effort: str,
    routing: str,
    agent_role: str,
    messages: list[dict[str, Any]],
    allow_tools: bool = True,
    tool_specs: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Dispatches a single chat completion request to OpenRouter, OpenAI, Gemini, or PolyStrata."""
    prov = str(provider or "openrouter").strip().lower()
    url = resolve_chat_completions_url(prov, base_url)
    is_local_target = prov in (
        "polystrata",
        "local",
        "openai_compat",
    ) or _is_local_endpoint(url)

    model_id = str(model)
    if prov == "openrouter" and ":" not in model_id:
        if routing in ("nitro", "floor", "exacto"):
            model_id = f"{model_id}:{routing}"

    api_messages = messages
    if messages:
        _bp_sep = "\n<!-- LOX_CACHE_BREAKPOINT -->\n"
        api_messages = []
        for idx_m, m_item in enumerate(messages):
            if (
                prov in ("openrouter", "anthropic")
                and idx_m == 0
                and m_item.get("role") == "system"
                and isinstance(m_item.get("content"), str)
            ):
                api_messages.append(
                    {
                        "role": "system",
                        "content": [
                            {
                                "type": "text",
                                "text": m_item["content"],
                                "cache_control": {"type": "ephemeral"},
                            }
                        ],
                    }
                )
            elif (
                idx_m == 1
                and m_item.get("role") == "user"
                and isinstance(m_item.get("content"), str)
                and _bp_sep in m_item["content"]
            ):
                shared_pfx, peer_sfx = m_item["content"].split(_bp_sep, 1)
                if prov in ("openrouter", "anthropic") and shared_pfx.strip():
                    blocks: list[dict[str, Any]] = [
                        {
                            "type": "text",
                            "text": shared_pfx,
                            "cache_control": {"type": "ephemeral"},
                        }
                    ]
                    if peer_sfx.strip():
                        blocks.append({"type": "text", "text": "\n" + peer_sfx})
                    api_messages.append({"role": "user", "content": blocks})
                else:
                    api_messages.append(
                        {
                            **m_item,
                            "content": (
                                shared_pfx + "\n" + peer_sfx
                                if peer_sfx.strip()
                                else shared_pfx
                            ),
                        }
                    )
            elif (
                prov in ("openrouter", "anthropic")
                and idx_m == 1
                and m_item.get("role") == "user"
                and isinstance(m_item.get("content"), str)
                and m_item["content"].strip()
            ):
                api_messages.append(
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "text",
                                "text": m_item["content"],
                                "cache_control": {"type": "ephemeral"},
                            }
                        ],
                    }
                )
            else:
                api_messages.append(m_item)
        # Add a rolling trailing cache breakpoint on the second-to-last user/tool message
        # for multi-turn sessions on explicit-cache providers (OpenRouter/Anthropic).
        if prov in ("openrouter", "anthropic") and len(api_messages) >= 4:
            for r_idx in range(len(api_messages) - 2, 1, -1):
                cand_m = api_messages[r_idx]
                if cand_m.get("role") in ("user", "tool") and isinstance(
                    cand_m.get("content"), str
                ):
                    if cand_m["content"].strip():
                        api_messages[r_idx] = {
                            **cand_m,
                            "content": [
                                {
                                    "type": "text",
                                    "text": cand_m["content"],
                                    "cache_control": {"type": "ephemeral"},
                                }
                            ],
                        }
                        break

    eff = str(reasoning_effort or "").strip().lower()
    effective_max_tokens = max(1, int(max_tokens))
    payload: dict[str, Any] = {
        "model": model_id,
        "messages": api_messages,
        "max_tokens": effective_max_tokens,
        "temperature": 0.4,
    }
    if tool_specs:
        # Keep tool definitions static across turns so provider prefix caches match on wrap-up turns.
        payload["tools"] = tool_specs
        payload["tool_choice"] = "auto" if allow_tools else "none"
    if prov == "openrouter":
        if eff and eff != "none":
            payload["reasoning"] = {"effort": eff}
    elif prov == "polystrata" and eff:
        payload["reasoning_effort"] = "off" if eff == "none" else eff
    elif prov in ("openai", "openai_compat", "local") and eff and eff != "none":
        payload["reasoning_effort"] = eff

    eff_api_key = str(api_key or "").strip()
    if is_local_target and not eff_api_key:
        eff_api_key = "polystrata-local"

    headers = {
        "Authorization": f"Bearer {eff_api_key}",
        "Content-Type": "application/json",
    }
    if (not is_local_target) and (
        not eff_api_key or eff_api_key in ("your-api-key", "sk-or-v1-...")
    ):
        raise PermissionError(
            f"Missing or placeholder API key for provider '{prov}'. Set the matching API key in `.env` or pass `--api-key`."
        )

    req_timeout: float | httpx.Timeout = (
        httpx.Timeout(connect=10.0, read=600.0, write=30.0, pool=30.0)
        if is_local_target
        else 180.0
    )

    should_strip_routing = False
    attempt_usages: list[dict[str, Any]] = []
    reasoning_retried = False
    for attempt in range(5):
        if attempt >= 2 and should_strip_routing:
            for suffix in (":nitro", ":floor", ":exacto"):
                if str(payload.get("model", "")).endswith(suffix):
                    payload["model"] = str(payload["model"])[: -len(suffix)]
                    break
        try:
            with httpx.Client(timeout=req_timeout) as client:
                resp = client.post(url, headers=headers, json=payload)
                _raise_if_auth_error(resp)
                if _is_context_length_error_response(resp):
                    cur_chars = _message_char_len(payload.get("messages") or [])
                    target_chars = min(180_000, max(24_000, int(cur_chars * 0.55)))
                    shrunk = shrink_messages_to_char_budget(
                        payload.get("messages") or [], max_chars=target_chars
                    )
                    new_chars = _message_char_len(shrunk)
                    if new_chars < cur_chars:
                        ui.warn(
                            f"[{agent_role}] Prompt exceeded context window "
                            f"({cur_chars:,} chars); compacted to {new_chars:,} chars and retrying..."
                        )
                        payload["messages"] = shrunk
                        continue
                    resp.raise_for_status()
                # Step down oversized max_tokens if an individual OpenRouter provider caps at 32768
                if (
                    resp.status_code in (400, 422)
                    and int(payload.get("max_tokens") or 0) > 32768
                    and "max_tokens" in resp.text.lower()
                ):
                    payload["max_tokens"] = 32768
                    resp = client.post(url, headers=headers, json=payload)
                    _raise_if_auth_error(resp)
                # Only downgrade/strip `reasoning` or `reasoning_effort` on parameter-rejection 400/422 responses
                if resp.status_code in (400, 422) and "reasoning" in payload:
                    cur_eff = str(payload["reasoning"].get("effort", "")).lower()
                    if cur_eff == "max":
                        payload["reasoning"] = {"effort": "high"}
                        resp = client.post(url, headers=headers, json=payload)
                        _raise_if_auth_error(resp)
                    if resp.status_code in (400, 422):
                        payload.pop("reasoning", None)
                        resp = client.post(url, headers=headers, json=payload)
                        _raise_if_auth_error(resp)
                if resp.status_code in (400, 422) and "reasoning_effort" in payload:
                    cur_re = str(payload.get("reasoning_effort") or "").lower()
                    if cur_re in ("xhigh", "max"):
                        payload["reasoning_effort"] = "high"
                        resp = client.post(url, headers=headers, json=payload)
                        _raise_if_auth_error(resp)
                    if resp.status_code in (400, 422):
                        payload.pop("reasoning_effort", None)
                        resp = client.post(url, headers=headers, json=payload)
                        _raise_if_auth_error(resp)
                resp.raise_for_status()
                data = resp.json()
                if isinstance(data, dict) and "error" in data:
                    err_obj = data["error"]
                    err_code = (
                        err_obj.get("code") if isinstance(err_obj, dict) else None
                    )
                    err_msg = (
                        err_obj.get("message", str(err_obj))
                        if isinstance(err_obj, dict)
                        else str(err_obj)
                    )
                    if err_code in (401, 402, 403):
                        raise PermissionError(f"LLM API Error {err_code}: {err_msg}")
                    raise ValueError(f"Upstream provider error in JSON: {err_msg}")
                choices = data.get("choices") if isinstance(data, dict) else None
                if not choices:
                    raise ValueError(
                        f"Empty choices in LLM response: {str(data)[:200]}"
                    )
                msg_obj = dict(choices[0].get("message") or {})
                usage = data.get("usage") or {}
                if isinstance(usage, dict) and usage:
                    attempt_usages.append(usage)
                msg_obj["_usage"] = usage
                if len(attempt_usages) > 1:
                    msg_obj["_retry_usages"] = list(attempt_usages[:-1])
                raw_reasoning = (
                    msg_obj.get("reasoning") or msg_obj.get("reasoning_content") or ""
                )
                raw_content = str(msg_obj.get("content") or "")
                clean_content, think_reasoning = _split_think_tags(raw_content)
                if think_reasoning and not raw_reasoning:
                    raw_reasoning = think_reasoning
                if "<think>" in raw_content:
                    msg_obj["content"] = clean_content
                msg_obj["_reasoning"] = raw_reasoning

                if not clean_content and not msg_obj.get("tool_calls"):
                    if raw_reasoning:
                        raise ReasoningExhaustedError(
                            "LLM exhausted max_tokens inside reasoning without emitting content or tool_calls"
                        )
                    raise ValueError(
                        "LLM returned empty message content and empty tool_calls"
                    )
                return msg_obj
        except PermissionError as exc:
            _attach_failed_usages(exc, attempt_usages)
            raise
        except ReasoningExhaustedError as exc:
            # Never retry reasoning spinouts 5x identically: at most ONE retry stepping
            # reasoning effort down to "low" so the model emits its action/tool call cleanly.
            cur_eff = (
                str(payload.get("reasoning", {}).get("effort", "")).lower()
                if isinstance(payload.get("reasoning"), dict)
                else ""
            )
            cur_re_eff = str(payload.get("reasoning_effort") or "").lower()
            if (not reasoning_retried) and cur_eff in ("max", "high", "medium"):
                reasoning_retried = True
                payload["reasoning"] = {"effort": "low"}
                ui.warn(
                    f"[{agent_role}] Reasoning exhausted max_tokens at effort={cur_eff}; "
                    "retrying once with effort=low..."
                )
                continue
            if (not reasoning_retried) and cur_re_eff in (
                "xhigh",
                "max",
                "high",
                "medium",
            ):
                reasoning_retried = True
                payload["reasoning_effort"] = "low"
                ui.warn(
                    f"[{agent_role}] Reasoning exhausted max_tokens at reasoning_effort={cur_re_eff}; "
                    "retrying once with reasoning_effort=low..."
                )
                continue
            _attach_failed_usages(exc, attempt_usages)
            raise
        except (
            httpx.RequestError,
            httpx.HTTPStatusError,
            ValueError,
            KeyError,
            IndexError,
        ) as exc:
            if isinstance(exc, (httpx.RequestError, httpx.HTTPStatusError)):
                should_strip_routing = True
            # Non-network empty/schema ValueErrors stop after at most 2 attempts (no 5x bill burn)
            is_network_err = isinstance(
                exc, (httpx.RequestError, httpx.HTTPStatusError)
            )
            if attempt == 4 or (not is_network_err and attempt >= 1):
                _attach_failed_usages(exc, attempt_usages)
                raise
            ui.warn(
                f"[{agent_role}] LLM API attempt {attempt + 1}/5 failed "
                f"({type(exc).__name__}: {str(exc)[:120]}); retrying..."
            )
            time.sleep(min(16.0, 2.0 * (2**attempt)))
    raise RuntimeError("Failed to obtain response from LLM API after retries.")
