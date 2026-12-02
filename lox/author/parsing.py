"""Safe parsing utilities for LLM tool arguments and integer coercion."""

from __future__ import annotations

import json
from typing import Any


def safe_as_int(val: Any, default: int) -> int:
    """Safely coerces LLM tool integer arguments, returning `default` on `None`/malformed values."""
    if val is None or isinstance(val, bool):
        return default
    try:
        return int(val)
    except (TypeError, ValueError):
        return default


def parse_tool_args(raw_args: Any) -> tuple[dict[str, Any], str | None]:
    """Parses OpenAI tool arguments JSON; returns `(args_dict, error_message)` failing closed on malformed JSON."""
    if raw_args is None or raw_args == "":
        return {}, None
    if isinstance(raw_args, dict):
        return dict(raw_args), None
    if isinstance(raw_args, str):
        try:
            parsed = json.loads(raw_args)
        except Exception as exc:
            return (
                {},
                f"TOOL_ARG_ERROR: Malformed JSON arguments ({exc}). Re-emit valid JSON.",
            )
        if isinstance(parsed, dict):
            return parsed, None
        return {}, "TOOL_ARG_ERROR: Tool arguments must be a JSON object."
    return {}, "TOOL_ARG_ERROR: Unsupported tool arguments type."


__all__ = ["parse_tool_args", "safe_as_int"]
