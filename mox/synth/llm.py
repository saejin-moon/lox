"""Minimal hardened SSE LLM client for MOX (rmax, repetition-loop abort, wall-clock timeout, call logging)."""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
from dataclasses import dataclass
from typing import Any

import httpx


class LLMAbortError(RuntimeError):
    """Raised when an SSE reasoning stream exceeds token, repetition, or wall-clock limits."""


_FENCE_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)


def extract_python_block(text: str) -> str:
    m = _FENCE_RE.search(text or "")
    if m:
        return m.group(1).strip() + "\n"
    return (text or "").strip()


def has_repetition_loop(text: str) -> str | None:
    """Detects degenerate CoT repetition loops while ignoring short BPE token-split lines."""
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


def resolve_endpoint(provider: str, base_url: str | None) -> str:
    if base_url:
        return base_url.rstrip("/")
    p = provider.strip().lower()
    if p == "openrouter":
        return "https://openrouter.ai/api/v1"
    if p == "openai":
        return "https://api.openai.com/v1"
    if p in ("local", "polystrata"):
        return "http://127.0.0.1:8080/v1"
    raise ValueError(f"Unknown provider `{provider}`; pass --base-url explicitly.")


def resolve_key(provider: str, explicit: str | None) -> str:
    if explicit:
        return explicit.strip()
    p = provider.strip().lower()
    for env_k in (
        "OPENROUTER_API_KEY" if p == "openrouter" else "OPENAI_API_KEY",
        "OPENAI_API_KEY",
    ):
        v = os.environ.get(env_k, "").strip()
        if v:
            return v
    return ""


@dataclass
class MoxUsage:
    calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    reasoning_tokens: int = 0
    cost_usd: float = 0.0
    aborts: int = 0


def _consume_sse(
    resp: httpx.Response,
    *,
    rmax: int,
    timeout_secs: float,
) -> tuple[str, str, str, dict[str, Any], bool]:
    """Returns `(content, reasoning, finish_reason, usage_dict, aborted)`."""
    t0 = time.monotonic()
    char_limit = max(1, int(rmax)) * 4
    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    reasoning_chars = 0
    next_rep = 1200
    finish = ""
    last_usage: dict[str, Any] = {}

    for raw_line in resp.iter_lines():
        line = raw_line.strip()
        if not line or line.startswith(":") or not line.startswith("data:"):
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
        if chunk.get("error"):
            raise RuntimeError(f"LLM stream error: {chunk['error']}")
        cu = chunk.get("usage")
        if isinstance(cu, dict) and cu:
            last_usage = cu
        choices = chunk.get("choices") or []
        if not choices:
            continue
        ch = choices[0] or {}
        if ch.get("finish_reason"):
            finish = str(ch["finish_reason"])
        delta = ch.get("delta") or {}
        if not isinstance(delta, dict):
            continue
        rc = delta.get("reasoning_content")
        if rc is None:
            rc = delta.get("reasoning")
        if isinstance(rc, str) and rc:
            reasoning_parts.append(rc)
            reasoning_chars += len(rc)
        cc = delta.get("content")
        if isinstance(cc, str) and cc:
            content_parts.append(cc)

        has_vis = bool("".join(content_parts).strip())
        if not has_vis and timeout_secs > 0 and (time.monotonic() - t0) > timeout_secs:
            raise LLMAbortError(
                f"SSE reasoning timeout after {time.monotonic() - t0:.1f}s ({reasoning_chars // 4} est tok)"
            )
        if not has_vis and reasoning_chars >= next_rep:
            next_rep = reasoning_chars + 400
            rep = has_repetition_loop("".join(reasoning_parts[-80:]))
            if rep is not None:
                raise LLMAbortError(f"SSE repetition loop detected ({rep!r})")
        if not has_vis and reasoning_chars > char_limit:
            raise LLMAbortError(f"SSE reasoning exceeded ~{rmax} tokens")

    return "".join(content_parts), "".join(reasoning_parts), finish, last_usage, False


@dataclass(frozen=True)
class MoxLLMConfig:
    provider: str = "openrouter"
    model: str = "deepseek/deepseek-v4.1-flash-1214"
    base_url: str | None = None
    api_key: str | None = None
    max_tokens: int = 16384
    reasoning_effort: str | None = "low"
    reasoning_max_tokens: int = 32768
    reasoning_timeout_secs: float = 90.0
    temperature: float = 0.25

    def make_caller(
        self,
        *,
        usage: MoxUsage | None = None,
        call_logger: Any = None,
        gen_getter: Any = None,
    ) -> Any:
        url = resolve_endpoint(self.provider, self.base_url) + "/chat/completions"
        key = resolve_key(self.provider, self.api_key)
        is_local = self.provider.strip().lower() in ("local", "polystrata")

        def _call(system_prompt: str, user_prompt: str, role: str) -> str:
            if not is_local and not key:
                raise PermissionError(f"Missing API key for provider `{self.provider}`.")
            t0 = time.monotonic()
            headers = {"Content-Type": "application/json"}
            if key:
                headers["Authorization"] = f"Bearer {key}"
            payload: dict[str, Any] = {
                "model": self.model,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                "max_tokens": int(self.max_tokens),
                "temperature": float(self.temperature),
                "stream": True,
            }
            if self.provider.strip().lower() == "openrouter":
                if self.reasoning_effort:
                    payload["reasoning"] = {"effort": str(self.reasoning_effort)}
                elif self.reasoning_max_tokens > 0:
                    payload["reasoning"] = {"max_tokens": int(self.reasoning_max_tokens)}

            content = ""
            reasoning = ""
            finish = ""
            u: dict[str, Any] = {}
            aborted = False
            try:
                with httpx.Client(timeout=httpx.Timeout(180.0, connect=20.0)) as client:
                    with client.stream("POST", url, headers=headers, json=payload) as resp:
                        resp.raise_for_status()
                        content, reasoning, finish, u, aborted = _consume_sse(
                            resp,
                            rmax=int(self.reasoning_max_tokens),
                            timeout_secs=float(self.reasoning_timeout_secs),
                        )
            except LLMAbortError:
                aborted = True
                finish = "aborted"
                if usage is not None:
                    usage.aborts += 1
                raise
            finally:
                elapsed = time.monotonic() - t0
                p_tok = int(u.get("prompt_tokens") or 0)
                c_tok = int(u.get("completion_tokens") or 0)
                cd = u.get("completion_tokens_details") or {}
                r_tok = int(cd.get("reasoning_tokens") or 0) if isinstance(cd, dict) else 0
                cost = float(u.get("cost") or 0.0)
                if usage is not None:
                    usage.calls += 1
                    usage.prompt_tokens += p_tok
                    usage.completion_tokens += c_tok
                    usage.reasoning_tokens += r_tok
                    usage.cost_usd += cost
                if call_logger is not None:
                    gen = int(gen_getter()) if gen_getter is not None else 0
                    cid = hashlib.blake2b(f"{gen}:{role}:{os.urandom(8).hex()}".encode(), digest_size=8).hexdigest()
                    call_logger(
                        {
                            "call_id": cid,
                            "generation": gen,
                            "role": role,
                            "provider": self.provider,
                            "model": self.model,
                            "prompt_tokens": p_tok,
                            "completion_tokens": c_tok,
                            "reasoning_tokens": r_tok,
                            "cost_usd": cost,
                            "finish_reason": finish,
                            "aborted": aborted,
                            "elapsed_secs": round(elapsed, 3),
                            "reasoning_text": reasoning[:200_000],
                            "content_text": content[:100_000],
                        }
                    )
            return content

        return _call
