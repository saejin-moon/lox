from __future__ import annotations

from typing import Any

from lox.core.checkpoints import CheckpointPayload
from lox.core.records import RunRecord
from lox.datasets.wiki import WikiEngine
from lox.env.base import BenchmarkAdapter, EnvHarness
from lox.env.harness import NetHackHarness

class NetHackAdapter(BenchmarkAdapter):
    def __init__(self, wiki_db_path: str = "data/wiki_index.db") -> None: ...
    @property
    def wiki_engine(self) -> WikiEngine: ...
    @property
    def name(self) -> str: ...
    def create_harness(
        self,
        role: str = "val-hum-law-fem",
        max_steps: int = 25000,
        lean_obs: bool = True,
        allow_menu_linger: bool = True,
        **kwargs: Any,
    ) -> EnvHarness: ...
    def raw_progress_metrics(
        self, run: dict[str, Any]
    ) -> tuple[float, dict[str, float]]: ...
    def snapshot_state(self, state: Any) -> dict[str, Any]: ...
    def get_api_docs(self) -> str: ...
    def search_knowledge_base(self, query: str, top_k: int = 3) -> str: ...

class NetHackCheckpointAdapter:
    role: str
    max_steps: int
    allow_menu_linger: bool
    auto_dismiss_more: bool
    warmup_window: int

    def __init__(
        self,
        role: str = "val-hum-law-fem",
        max_steps: int = 30_000,
        allow_menu_linger: bool = True,
        auto_dismiss_more: bool = True,
        warmup_window: int = 32,
    ) -> None: ...
    @property
    def env_id(self) -> str: ...
    def make_harness(self, max_steps: int | None = None) -> NetHackHarness: ...
    def options_fingerprint(self, harness: EnvHarness | None = None) -> str: ...
    def primary_metric_from_state(self, state: Any) -> float: ...
    def extract_payload(
        self, harness: EnvHarness, step_idx: int
    ) -> CheckpointPayload: ...
    def extract_payload_from_record(
        self,
        record: RunRecord,
        step_idx: int,
        options_fingerprint: str | None = None,
    ) -> CheckpointPayload: ...
    def restore_checkpoint(
        self, harness: EnvHarness, payload: CheckpointPayload
    ) -> Any: ...
    def verify_replayable(
        self,
        payload: CheckpointPayload,
        expected_primary: float | None = None,
    ) -> tuple[bool, str]: ...

__all__ = ["NetHackAdapter", "NetHackCheckpointAdapter"]
