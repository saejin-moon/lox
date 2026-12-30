"""Clean OpenAI-compatible HTTP LLM client with retry, usage tracking, and safe compaction."""

from __future__ import annotations

import json
import os
import threading
import time
from dataclasses import dataclass, field
from typing import Any

import httpx

DEFAULT_URLS: dict[str, str] = {
    "openrouter": "https://openrouter.ai/api/v1/chat/completions",
    "openai": "https://api.openai.com/v1/chat/completions",
    "gemini": "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions",
    "polystrata": "http://127.0.0.1:8080/v1/chat/completions",
    "local": "http://127.0.0.1:8080/v1/chat/completions",
}

KEY_ENVS: dict[str, tuple[str, ...]] = {
    "openrouter": ("OPENROUTER_API_KEY",),
    "openai": ("OPENAI_API_KEY",),
    "gemini": ("GEMINI_API_KEY", "GOOGLE_API_KEY"),
    "polystrata": ("POLYSTRATA_API_KEY", "STRATA_API_KEY"),
    "local": ("OPENAI_API_KEY",),
}


class ReasoningOverflowError(ValueError):
    """Raised when a model exhausts `max_tokens` inside reasoning without emitting content or tool calls."""


@dataclass
class UsageStats:
    calls: int = 0
    prompt_tokens: int = 0
    cached_tokens: int = 0
    completion_tokens: int = 0
    reasoning_tokens: int = 0
    cost_usd: float = 0.0
    by_role: dict[str, dict[str, Any]] = field(default_factory=dict)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False, compare=False)

    def add(
        self,
        role: str,
        *,
        prompt: int,
        cached: int,
        completion: int,
        reasoning: int,
        cost: float,
    ) -> None:
        with self._lock:
            self.calls += 1
            self.prompt_tokens += prompt
            self.cached_tokens += cached
            self.completion_tokens += completion
            self.reasoning_tokens += reasoning
            self.cost_usd += cost
            b = self.by_role.setdefault(
                role,
                {"calls": 0, "prompt": 0, "cached": 0, "completion": 0, "reasoning": 0, "cost": 0.0},
            )
            b["calls"] += 1
            b["prompt"] += prompt
            b["cached"] += cached
            b["completion"] += completion
            b["reasoning"] += reasoning
            b["cost"] += cost

    def to_dict(self) -> dict[str, Any]:
        return {
            "calls": self.calls,
            "prompt_tokens": self.prompt_tokens,
            "cached_tokens": self.cached_tokens,
            "completion_tokens": self.completion_tokens,
            "reasoning_tokens": self.reasoning_tokens,
            "cost_usd": round(self.cost_usd, 6),
            "by_role": self.by_role,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> UsageStats:
        if not isinstance(data, dict) or not data:
            return cls()
        def _int(k: str) -> int:
            v = data.get(k)
            return 0 if v is None else int(v)
        c_raw = data.get("cost_usd")
        by_role_raw = data.get("by_role")
        by_role = dict(by_role_raw) if isinstance(by_role_raw, dict) else {}
        return cls(
            calls=_int("calls"),
            prompt_tokens=_int("prompt_tokens"),
            cached_tokens=_int("cached_tokens"),
            completion_tokens=_int("completion_tokens"),
            reasoning_tokens=_int("reasoning_tokens"),
            cost_usd=0.0 if c_raw is None else float(c_raw),
            by_role=by_role,
        )


def resolve_endpoint(provider: str, base_url: str | None) -> str:
    if base_url:
        u = base_url.strip().rstrip("/")
        return u if u.endswith("/chat/completions") else f"{u}/chat/completions"
    return DEFAULT_URLS.get(provider.strip().lower(), DEFAULT_URLS["openrouter"])


def resolve_key(provider: str, explicit: str | None) -> str:
    if explicit:
        return explicit.strip()
    prov = provider.strip().lower()
    for env in KEY_ENVS.get(prov, ()):
        val = os.environ.get(env, "").strip()
        if val:
            return val
    if prov in ("polystrata", "local"):
        return "local-key"
    return ""


def _message_char_size(m: dict[str, Any]) -> int:
    total = len(str(m.get("content") or ""))
    if m.get("reasoning_content"):
        total += len(str(m["reasoning_content"]))
    if m.get("reasoning_details"):
        total += len(json.dumps(m["reasoning_details"]))
    tcalls = m.get("tool_calls")
    if tcalls:
        total += len(json.dumps(tcalls))
    return total


def normalize_assistant_message(msg: dict[str, Any]) -> dict[str, Any]:
    """Whitelists OpenAI-compatible assistant message keys for clean replay & cache stability."""
    out: dict[str, Any] = {
        "role": "assistant",
        "content": msg.get("content"),
    }
    if msg.get("reasoning_content") is not None:
        out["reasoning_content"] = msg["reasoning_content"]
    if msg.get("reasoning_details") is not None:
        out["reasoning_details"] = msg["reasoning_details"]
    tcalls = msg.get("tool_calls")
    if tcalls:
        clean_tcs: list[dict[str, Any]] = []
        for tc in tcalls:
            fn = tc.get("function") or {}
            clean_tcs.append(
                {
                    "id": str(tc.get("id") or fn.get("name") or ""),
                    "type": "function",
                    "function": {
                        "name": str(fn.get("name") or ""),
                        "arguments": fn.get("arguments")
                        if isinstance(fn.get("arguments"), str)
                        else json.dumps(fn.get("arguments") or {}),
                    },
                }
            )
        out["tool_calls"] = clean_tcs
    return out


def compact_messages(messages: list[dict[str, Any]], *, max_chars: int = 240_000) -> list[dict[str, Any]]:
    """Preserves the prefix verbatim while under `max_chars` (KV/prompt-cache safe).

    Only strips old reasoning fields and compacts oversized early tool outputs once
    total serialized character count exceeds `max_chars`.
    """
    if len(messages) <= 4:
        return messages
    total_chars = sum(_message_char_size(m) for m in messages)
    if total_chars <= max_chars:
        return messages
    out: list[dict[str, Any]] = []
    cutoff = len(messages) - 4
    for i, m in enumerate(messages):
        if i < cutoff and m.get("role") == "assistant":
            clean = {k: v for k, v in m.items() if k not in ("reasoning_content", "reasoning_details")}
            out.append(clean)
        elif i < cutoff and m.get("role") == "tool":
            c = str(m.get("content") or "")
            if len(c) > 2_000:
                out.append({**m, "content": f"{c[:400]}\n... [compacted {len(c)} chars] ...\n{c[-900:]}"})
            else:
                out.append(m)
        else:
            out.append(m)
    return out


def _record_usage(usage: UsageStats | None, role: str, u: dict[str, Any]) -> tuple[int, int, int, int, float]:
    """Extracts token/cost counts from an OpenAI/OpenRouter usage dict."""
    p_raw = u.get("prompt_tokens")
    c_raw = u.get("completion_tokens")
    p_tok = 0 if p_raw is None else int(p_raw)
    c_tok = 0 if c_raw is None else int(c_raw)
    p_det = u.get("prompt_tokens_details") or {}
    c_det = u.get("completion_tokens_details") or {}
    ca_raw = p_det.get("cached_tokens")
    if ca_raw is None:
        ca_raw = u.get("cached_tokens")
    r_raw = c_det.get("reasoning_tokens")
    if r_raw is None:
        r_raw = u.get("reasoning_tokens")
    ca_tok = 0 if ca_raw is None else int(ca_raw)
    r_tok = 0 if r_raw is None else int(r_raw)
    cost_raw = u.get("cost")
    cost = 0.0 if cost_raw is None else float(cost_raw)
    if usage is not None:
        usage.add(role, prompt=p_tok, cached=ca_tok, completion=c_tok, reasoning=r_tok, cost=cost)
    return p_tok, ca_tok, c_tok, r_tok, cost


def _has_repetition_loop(text: str) -> str | None:
    """Detects degenerate CoT repetition loops (e.g. 'Let me write.' repeated 8+ times)."""
    lines = [ln.strip() for ln in text.splitlines() if len(ln.strip()) >= 12]
    if len(lines) < 12:
        return None
    tail = lines[-24:]
    counts: dict[str, int] = {}
    for ln in tail:
        c = counts.get(ln, 0) + 1
        if c >= 8:
            return ln[:80]
        counts[ln] = c
    return None


def _consume_sse_stream(
    resp: httpx.Response,
    *,
    rmax: int,
    usage: UsageStats | None,
    role: str,
    on_abort: Any = None,
    reasoning_timeout_secs: float = 120.0,
) -> dict[str, Any]:
    """Reads an OpenAI/OpenRouter SSE stream and aborts on rmax overflow, repetition loops, or timeout."""
    char_limit = max(1, int(rmax)) * 4
    stream_start = time.monotonic()
    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    reasoning_details: list[Any] = []
    reasoning_chars = 0
    next_rep_check = 1200
    tool_calls_by_idx: dict[int, dict[str, Any]] = {}
    finish = ""
    last_usage: dict[str, Any] = {}

    for raw_line in resp.iter_lines():
        line = raw_line.strip()
        if not line or line.startswith(":"):
            continue
        if not line.startswith("data:"):
            continue
        data_s = line[5:].strip()
        if data_s == "[DONE]":
            break
        try:
            chunk = json.loads(data_s)
        except json.JSONDecodeError:
            continue
        if not isinstance(chunk, dict):
            continue
        if "error" in chunk and chunk["error"]:
            raise RuntimeError(f"LLM stream error: {chunk['error']}")
        cu = chunk.get("usage")
        if isinstance(cu, dict) and cu:
            last_usage = cu
        choices = chunk.get("choices") or []
        if not choices:
            continue
        ch = choices[0] or {}
        fr = ch.get("finish_reason")
        if fr:
            finish = str(fr)
        delta = ch.get("delta") or {}
        if not isinstance(delta, dict):
            continue

        r_chunk = delta.get("reasoning_content")
        if r_chunk is None:
            r_chunk = delta.get("reasoning")
        if isinstance(r_chunk, str) and r_chunk:
            reasoning_parts.append(r_chunk)
            reasoning_chars += len(r_chunk)

        rd_chunk = delta.get("reasoning_details")
        if isinstance(rd_chunk, list) and rd_chunk:
            reasoning_details.extend(rd_chunk)

        c_chunk = delta.get("content")
        if isinstance(c_chunk, str) and c_chunk:
            content_parts.append(c_chunk)

        tc_deltas = delta.get("tool_calls")
        if isinstance(tc_deltas, list):
            for tc_d in tc_deltas:
                if not isinstance(tc_d, dict):
                    continue
                idx_raw = tc_d.get("index")
                idx = 0 if idx_raw is None else int(idx_raw)
                slot = tool_calls_by_idx.setdefault(
                    idx,
                    {"id": "", "type": "function", "function": {"name": "", "arguments": ""}},
                )
                if tc_d.get("id"):
                    slot["id"] = str(tc_d["id"])
                if tc_d.get("type"):
                    slot["type"] = str(tc_d["type"])
                fn_d = tc_d.get("function")
                if isinstance(fn_d, dict):
                    if fn_d.get("name"):
                        slot["function"]["name"] += str(fn_d["name"])
                    if fn_d.get("arguments"):
                        slot["function"]["arguments"] += str(fn_d["arguments"])

        has_visible = bool("".join(content_parts).strip() or tool_calls_by_idx)
        if not has_visible and reasoning_timeout_secs > 0 and (time.monotonic() - stream_start) > reasoning_timeout_secs:
            est_tok = max(1, reasoning_chars // 4)
            if usage is not None:
                usage.add(role, prompt=0, cached=0, completion=est_tok, reasoning=est_tok, cost=0.0)
            if callable(on_abort):
                on_abort(
                    reasoning_text="".join(reasoning_parts),
                    content_text="".join(content_parts),
                    est_tokens=est_tok,
                )
            raise ReasoningOverflowError(
                f"Aborted stream: no visible output after {time.monotonic() - stream_start:.1f}s (timeout {reasoning_timeout_secs:.0f}s)."
            )
        if not has_visible and reasoning_chars >= next_rep_check:
            next_rep_check = reasoning_chars + 400
            rep = _has_repetition_loop("".join(reasoning_parts[-80:]))
            if rep is not None:
                est_tok = max(1, reasoning_chars // 4)
                if usage is not None:
                    usage.add(role, prompt=0, cached=0, completion=est_tok, reasoning=est_tok, cost=0.0)
                if callable(on_abort):
                    on_abort(
                        reasoning_text="".join(reasoning_parts),
                        content_text="".join(content_parts),
                        est_tokens=est_tok,
                    )
                raise ReasoningOverflowError(
                    f"Aborted stream: reasoning repetition loop detected (~{est_tok} tokens, repeated {rep!r})."
                )
        if not has_visible and reasoning_chars > char_limit:
            est_tok = max(int(rmax) + 1, reasoning_chars // 4)
            if usage is not None:
                usage.add(role, prompt=0, cached=0, completion=est_tok, reasoning=est_tok, cost=0.0)
            if callable(on_abort):
                on_abort(
                    reasoning_text="".join(reasoning_parts),
                    content_text="".join(content_parts),
                    est_tokens=est_tok,
                )
            raise ReasoningOverflowError(
                f"Aborted stream: reasoning exceeded ~{rmax} tokens ({reasoning_chars} chars) before any output."
            )

    msg: dict[str, Any] = {
        "role": "assistant",
        "content": "".join(content_parts) if content_parts else None,
    }
    if reasoning_parts:
        msg["reasoning_content"] = "".join(reasoning_parts)
    if reasoning_details:
        msg["reasoning_details"] = reasoning_details
    if tool_calls_by_idx:
        msg["tool_calls"] = [tool_calls_by_idx[i] for i in sorted(tool_calls_by_idx)]
    return {"choices": [{"message": msg, "finish_reason": finish}], "usage": last_usage}


@dataclass(frozen=True)
class ModelConfig:
    provider: str = "openrouter"
    model: str = "deepseek/deepseek-v4.1-flash-1214"
    api_key: str | None = None
    base_url: str | None = None
    max_tokens: int = 262144
    reasoning_effort: str = "medium"
    reasoning_max_tokens: int | None = 32768
    temperature: float = 0.3

    def make_caller(
        self,
        usage: UsageStats | None = None,
        *,
        call_logger: Any = None,
        gen_getter: Any = None,
    ) -> Any:
        url = resolve_endpoint(self.provider, self.base_url)
        key = resolve_key(self.provider, self.api_key)
        prov = self.provider.strip().lower()
        is_local = prov in ("polystrata", "local")
        rmax = (
            int(self.reasoning_max_tokens)
            if self.reasoning_max_tokens is not None and int(self.reasoning_max_tokens) > 0
            else None
        )

        def _emit_log(
            *,
            role: str,
            elapsed: float,
            p_tok: int,
            ca_tok: int,
            c_tok: int,
            r_tok: int,
            cost: float,
            finish: str,
            aborted: bool,
            reasoning_text: str,
            content_text: str,
            tool_calls_json: str,
        ) -> None:
            if call_logger is None:
                return
            try:
                gen = int(gen_getter()) if gen_getter is not None else 0
                call_logger(
                    {
                        "generation": gen,
                        "role": role,
                        "provider": self.provider,
                        "model": self.model,
                        "prompt_tokens": p_tok,
                        "cached_tokens": ca_tok,
                        "completion_tokens": c_tok,
                        "reasoning_tokens": r_tok,
                        "cost_usd": cost,
                        "finish_reason": finish,
                        "aborted": aborted,
                        "elapsed_secs": round(elapsed, 3),
                        "reasoning_text": reasoning_text,
                        "content_text": content_text,
                        "tool_calls_json": tool_calls_json,
                    }
                )
            except Exception:
                # Telemetry logging must never crash synthesis calls.
                import logging

                logging.getLogger(__name__).warning("call_logger failed", exc_info=True)

        def _call(
            messages: list[dict[str, Any]],
            tools: list[dict[str, Any]] | None,
            role: str,
        ) -> dict[str, Any]:
            if not is_local and not key:
                raise PermissionError(f"Missing API key for provider `{self.provider}`.")
            t_start = time.monotonic()
            payload: dict[str, Any] = {
                "model": self.model,
                "messages": compact_messages(messages),
                "max_tokens": int(self.max_tokens),
                "temperature": float(self.temperature),
            }
            if tools:
                payload["tools"] = tools
                payload["tool_choice"] = "auto"
            eff = self.reasoning_effort.strip().lower()
            if prov == "openrouter":
                # OpenRouter rejects sending `max_tokens` and `effort` together inside `reasoning`.
                if rmax is not None:
                    payload["reasoning"] = {"max_tokens": rmax}
                elif eff and eff != "none":
                    payload["reasoning"] = {"effort": eff}
            elif prov == "polystrata" and eff:
                payload["reasoning_effort"] = "off" if eff == "none" else eff
            elif prov in ("openai", "gemini", "local") and eff and eff != "none":
                payload["reasoning_effort"] = eff

            use_stream = rmax is not None
            if use_stream:
                payload["stream"] = True
                if prov in ("openrouter", "openai", "gemini"):
                    payload["stream_options"] = {"include_usage": True}

            headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
            timeout = httpx.Timeout(connect=10.0, read=600.0 if is_local else 300.0, write=30.0, pool=30.0)

            last_err: Exception | None = None
            data: dict[str, Any] = {}
            for attempt in range(4):
                try:
                    with httpx.Client(timeout=timeout) as client:
                        if use_stream:
                            assert rmax is not None
                            with client.stream("POST", url, headers=headers, json=payload) as resp:
                                if resp.status_code in (429, 500, 502, 503, 504):
                                    last_err = httpx.HTTPStatusError(
                                        f"HTTP {resp.status_code}", request=resp.request, response=resp
                                    )
                                    if attempt < 3:
                                        time.sleep(min(20.0, 2.0**attempt))
                                    continue
                                resp.raise_for_status()
                                ctype = str(resp.headers.get("content-type") or "").lower()
                                if "text/event-stream" in ctype:
                                    def _on_abort(
                                        reasoning_text: str,
                                        content_text: str,
                                        est_tokens: int,
                                        _role: str = role,
                                        _ts: float = t_start,
                                    ) -> None:
                                        _emit_log(
                                            role=_role,
                                            elapsed=time.monotonic() - _ts,
                                            p_tok=0,
                                            ca_tok=0,
                                            c_tok=est_tokens,
                                            r_tok=est_tokens,
                                            cost=0.0,
                                            finish="aborted_rmax",
                                            aborted=True,
                                            reasoning_text=reasoning_text,
                                            content_text=content_text,
                                            tool_calls_json="[]",
                                        )

                                    data = _consume_sse_stream(
                                        resp, rmax=rmax, usage=usage, role=role, on_abort=_on_abort
                                    )
                                else:
                                    resp.read()
                                    data = resp.json()
                                break
                        else:
                            resp = client.post(url, headers=headers, json=payload)
                            if resp.status_code in (429, 500, 502, 503, 504):
                                last_err = httpx.HTTPStatusError(
                                    f"HTTP {resp.status_code}", request=resp.request, response=resp
                                )
                                if attempt < 3:
                                    time.sleep(min(20.0, 2.0**attempt))
                                continue
                            # Fail fast on non-retryable 4xx (400/401/403/404, etc.).
                            resp.raise_for_status()
                            data = resp.json()
                            break
                except (httpx.RequestError, httpx.TimeoutException) as exc:
                    last_err = exc
                    if attempt < 3:
                        time.sleep(min(20.0, 2.0**attempt))
                    continue
            else:
                raise RuntimeError(f"LLM call failed after retries ({self.provider}/{self.model}): {last_err}")

            choice = (data.get("choices") or [{}])[0]
            msg = choice.get("message") or {}
            finish = str(choice.get("finish_reason") or "")
            u = data.get("usage") or {}
            p_tok, ca_tok, c_tok, r_tok, cost = _record_usage(usage, role, u)

            r_txt = msg.get("reasoning_content")
            if r_txt is None:
                r_txt = msg.get("reasoning")
            reasoning_text = str(r_txt or "")
            if not reasoning_text and isinstance(msg.get("reasoning_details"), list):
                reasoning_text = json.dumps(msg["reasoning_details"])
            content = str(msg.get("content") or "")
            tcalls = msg.get("tool_calls") or []
            aborted_len = finish == "length" and not content.strip() and not tcalls
            _emit_log(
                role=role,
                elapsed=time.monotonic() - t_start,
                p_tok=p_tok,
                ca_tok=ca_tok,
                c_tok=c_tok,
                r_tok=r_tok,
                cost=cost,
                finish=finish,
                aborted=aborted_len,
                reasoning_text=reasoning_text,
                content_text=content,
                tool_calls_json=json.dumps(tcalls) if tcalls else "[]",
            )
            if aborted_len:
                raise ReasoningOverflowError(
                    f"Model exhausted max_tokens={self.max_tokens} inside reasoning ({c_tok} tok)."
                )
            return normalize_assistant_message(msg)

        return _call


def parse_args(raw: Any) -> tuple[dict[str, Any], str | None]:
    if isinstance(raw, dict):
        return raw, None
    if not raw:
        return {}, None
    try:
        parsed = json.loads(str(raw))
        if isinstance(parsed, dict):
            return parsed, None
        return {}, f"Error: expected JSON object tool args, got {type(parsed).__name__}."
    except Exception as exc:
        return {}, f"Error: invalid tool JSON arguments ({exc})."
