"""Clean OpenAI-compatible HTTP LLM client with retry, usage tracking, and safe compaction."""

from __future__ import annotations

import json
import os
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


@dataclass(frozen=True)
class ModelConfig:
    provider: str = "openrouter"
    model: str = "deepseek/deepseek-v4.1-flash-1214"
    api_key: str | None = None
    base_url: str | None = None
    max_tokens: int = 262144
    reasoning_effort: str = "medium"
    temperature: float = 0.3

    def make_caller(self, usage: UsageStats | None = None) -> Any:
        url = resolve_endpoint(self.provider, self.base_url)
        key = resolve_key(self.provider, self.api_key)
        prov = self.provider.strip().lower()
        is_local = prov in ("polystrata", "local")

        def _call(
            messages: list[dict[str, Any]],
            tools: list[dict[str, Any]] | None,
            role: str,
        ) -> dict[str, Any]:
            if not is_local and not key:
                raise PermissionError(f"Missing API key for provider `{self.provider}`.")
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
            if prov == "openrouter" and eff and eff != "none":
                payload["reasoning"] = {"effort": eff}
            elif prov == "polystrata" and eff:
                payload["reasoning_effort"] = "off" if eff == "none" else eff
            elif prov in ("openai", "gemini", "local") and eff and eff != "none":
                payload["reasoning_effort"] = eff

            headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
            timeout = httpx.Timeout(connect=10.0, read=600.0 if is_local else 180.0, write=30.0, pool=30.0)

            last_err: Exception | None = None
            data: dict[str, Any] = {}
            for attempt in range(4):
                try:
                    with httpx.Client(timeout=timeout) as client:
                        resp = client.post(url, headers=headers, json=payload)
                except (httpx.RequestError, httpx.TimeoutException) as exc:
                    last_err = exc
                    if attempt < 3:
                        time.sleep(min(20.0, 2.0**attempt))
                    continue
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
            else:
                raise RuntimeError(f"LLM call failed after retries ({self.provider}/{self.model}): {last_err}")

            choice = (data.get("choices") or [{}])[0]
            msg = choice.get("message") or {}
            finish = str(choice.get("finish_reason") or "")
            u = data.get("usage") or {}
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

            content = str(msg.get("content") or "")
            tcalls = msg.get("tool_calls") or []
            if finish == "length" and not content.strip() and not tcalls:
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
