"""MOX synthesis layer (surprise analysis, prompts, hardened LLM client)."""

from __future__ import annotations

from mox.synth.llm import (
    LLMAbortError,
    MoxLLMConfig,
    MoxUsage,
    extract_python_block,
    has_repetition_loop,
)
from mox.synth.prompts import (
    EXPERT_SYSTEM_PROMPT,
    MACRO_SYSTEM_PROMPT,
    VALUE_SYSTEM_PROMPT,
)
from mox.synth.surprise import (
    SurpriseCluster,
    build_surprise_clusters,
    format_no_change_contrast,
)

__all__ = [
    "EXPERT_SYSTEM_PROMPT",
    "MACRO_SYSTEM_PROMPT",
    "VALUE_SYSTEM_PROMPT",
    "LLMAbortError",
    "MoxLLMConfig",
    "MoxUsage",
    "SurpriseCluster",
    "build_surprise_clusters",
    "extract_python_block",
    "format_no_change_contrast",
    "has_repetition_loop",
]
