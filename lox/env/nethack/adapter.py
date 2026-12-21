"""NetHack benchmark and frontier-checkpoint adapters (`NetHackAdapter`, `NetHackCheckpointAdapter`)."""

from __future__ import annotations

import hashlib
import json
import logging
import zlib
from typing import Any

import nle

from lox.core.checkpoints import CheckpointPayload, compress_blob, decompress_blob
from lox.core.records import RunRecord, decompress_replay_blob, unpack_step_offsets
from lox.datasets.wiki import WikiEngine
from lox.env.base import BenchmarkAdapter, EnvHarness
from lox.env.contracts import LoxEnvError, ReplayError
from lox.env.harness import DEFAULT_NETHACKOPTIONS, NetHackHarness

_LOG = logging.getLogger(__name__)

_AUX_METRIC_KEYS: tuple[str, ...] = (
    "depth",
    "max_depth",
    "turns",
    "score",
    "xp_level",
    "final_hp",
    "max_hp",
    "final_ac",
    "gold",
    "dungeons_visited",
    "unique_tiles",
    "auto_esc_count",
    "policy_exceptions",
    "steps",
)


class NetHackAdapter(BenchmarkAdapter):
    """BenchmarkAdapter for full NetHack 3.6.6 via direct C++ NLE."""

    def __init__(self, wiki_db_path: str = "data/wiki_index.db") -> None:
        self._wiki_db_path = str(wiki_db_path)
        self._wiki_engine: WikiEngine | None = None

    @property
    def wiki_engine(self) -> WikiEngine:
        if self._wiki_engine is None:
            self._wiki_engine = WikiEngine(self._wiki_db_path)
        return self._wiki_engine

    @property
    def name(self) -> str:
        return "nethack"

    def create_harness(
        self,
        role: str = "val-hum-law-fem",
        max_steps: int = 25000,
        lean_obs: bool = True,
        allow_menu_linger: bool = True,
        **kwargs: Any,
    ) -> EnvHarness:
        return NetHackHarness(
            role=role,
            max_steps=max_steps,
            lean_obs=lean_obs,
            allow_menu_linger=allow_menu_linger,
            **kwargs,
        )

    def raw_progress_metrics(
        self, run: dict[str, Any]
    ) -> tuple[float, dict[str, float]]:
        raw_d = run.get("max_depth")
        if raw_d is None:
            raw_d = run.get("depth")
        primary = 1.0 if raw_d is None else float(raw_d)
        aux: dict[str, float] = {}
        for key_name in _AUX_METRIC_KEYS:
            val = run.get(key_name)
            if val is not None and not isinstance(val, bool):
                aux[key_name] = float(val)
        return primary, aux

    def snapshot_state(self, state: Any) -> dict[str, Any]:
        def _int_attr(attr: str, default: int) -> int:
            val = getattr(state, attr, None)
            return (
                int(val) if val is not None and not isinstance(val, bool) else default
            )

        inv_list: list[str] = []
        raw_inv = getattr(state, "inventory", None)
        if raw_inv is not None:
            try:
                for it in raw_inv[:16]:
                    inv_list.append(f"{it.letter}:{it.name}")
            except Exception as exc:
                _LOG.warning("Failed formatting inventory in snapshot_state: %s", exc)

        raw_msg = getattr(state, "message", None)
        return {
            "step": _int_attr("step_count", 0),
            "turn": _int_attr("turn", 0),
            "depth": _int_attr("depth", 0),
            "dungeon_num": _int_attr("dungeon_num", 0),
            "y": _int_attr("y", 0),
            "x": _int_attr("x", 0),
            "hp": _int_attr("hp", 0),
            "max_hp": _int_attr("max_hp", 0),
            "ac": _int_attr("ac", 10),
            "xp_level": _int_attr("xp_level", 1),
            "score": _int_attr("score", 0),
            "hunger_state": _int_attr("hunger_state", 1),
            "gold": _int_attr("gold", 0),
            "message": str(raw_msg)[:240] if raw_msg is not None else "",
            "inventory": inv_list,
        }

    def get_api_docs(self) -> str:
        from lox.author.prompts import LOX_POLICY_API_BRIEF

        return LOX_POLICY_API_BRIEF

    def search_knowledge_base(self, query: str, top_k: int = 3) -> str:
        return self.wiki_engine.query(query, top_k=top_k)


class NetHackCheckpointAdapter:
    """Adapter-owned frontier checkpoint creation, restore, and replay verification."""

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
    ) -> None:
        self.role = str(role)
        self.max_steps = int(max_steps)
        self.allow_menu_linger = bool(allow_menu_linger)
        self.auto_dismiss_more = bool(auto_dismiss_more)
        self.warmup_window = max(0, int(warmup_window))

    @property
    def env_id(self) -> str:
        return f"nethack:{self.role}"

    def make_harness(self, max_steps: int | None = None) -> NetHackHarness:
        eff_steps = int(max_steps) if max_steps is not None else self.max_steps
        return NetHackHarness(
            role=self.role,
            max_steps=eff_steps,
            allow_menu_linger=self.allow_menu_linger,
            auto_dismiss_more=self.auto_dismiss_more,
        )

    def options_fingerprint(self, harness: EnvHarness | None = None) -> str:
        if harness is not None:
            raw_ml = getattr(harness, "allow_menu_linger", None)
            allow_ml = bool(raw_ml) if raw_ml is not None else self.allow_menu_linger
            raw_adm = getattr(harness, "auto_dismiss_more", None)
            auto_dm = bool(raw_adm) if raw_adm is not None else self.auto_dismiss_more
            raw_opts = getattr(harness, "options", None)
            opts = (
                list(raw_opts) if raw_opts is not None else list(DEFAULT_NETHACKOPTIONS)
            )
            raw_role = getattr(harness, "role", None)
            role = str(raw_role) if raw_role is not None else self.role
        else:
            allow_ml = self.allow_menu_linger
            auto_dm = self.auto_dismiss_more
            opts = list(DEFAULT_NETHACKOPTIONS)
            role = self.role

        payload = {
            "allow_menu_linger": allow_ml,
            "auto_dismiss_more": auto_dm,
            "fix_moon_phase": True,
            "nle_version": str(getattr(nle, "__version__", "unknown")),
            "options": opts,
            "role": role,
            "spawn_monsters": True,
        }
        canonical = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode(
            "utf-8"
        )
        return hashlib.sha256(canonical).hexdigest()[:32]

    def primary_metric_from_state(self, state: Any) -> float:
        raw_dnum = getattr(state, "dungeon_num", None)
        dnum = (
            int(raw_dnum)
            if raw_dnum is not None and not isinstance(raw_dnum, bool)
            else 0
        )
        raw_d = getattr(state, "depth", None)
        if raw_d is None or isinstance(raw_d, bool):
            return 1.0
        d = int(raw_d)
        if dnum == 7 and d <= 0:
            return 56.0 if d == 0 else 50.0 + float(abs(d))
        return float(max(1, d))

    def extract_payload(self, harness: EnvHarness, step_idx: int) -> CheckpointPayload:
        offsets = list(getattr(harness, "step_byte_offsets", ()))
        s_idx = int(step_idx)
        if s_idx < 0 or s_idx >= len(offsets):
            raise ReplayError(
                f"step_idx={s_idx} out of bounds for step_byte_offsets len={len(offsets)}"
            )
        byte_off = int(offsets[s_idx])
        if byte_off < 0 or byte_off > len(harness.action_bytes):
            raise ReplayError(
                f"byte_offset={byte_off} out of bounds for action_bytes len={len(harness.action_bytes)}"
            )
        raw_prefix = bytes(harness.action_bytes[:byte_off])
        wu_start = max(0, s_idx - self.warmup_window)
        warmup_offsets = tuple(int(offsets[i]) for i in range(wu_start, s_idx + 1))
        return CheckpointPayload(
            kind="byte_prefix",
            env_id=self.env_id,
            options_fingerprint=self.options_fingerprint(harness),
            seed=int(harness.current_seed),
            step_idx=s_idx,
            byte_offset=byte_off,
            blob=compress_blob(raw_prefix),
            warmup_byte_offsets=warmup_offsets,
        )

    def extract_payload_from_record(
        self,
        record: RunRecord,
        step_idx: int,
        options_fingerprint: str | None = None,
    ) -> CheckpointPayload:
        offsets = unpack_step_offsets(record.step_byte_offsets)
        s_idx = int(step_idx)
        if s_idx < 0 or s_idx >= len(offsets):
            raise ReplayError(
                f"step_idx={s_idx} out of bounds for record offsets len={len(offsets)}"
            )
        byte_off = int(offsets[s_idx])
        raw_full = decompress_replay_blob(record.action_bytes)
        if byte_off < 0 or byte_off > len(raw_full):
            raise ReplayError(
                f"byte_offset={byte_off} out of bounds for action_bytes len={len(raw_full)}"
            )
        raw_prefix = raw_full[:byte_off]
        wu_start = max(0, s_idx - self.warmup_window)
        warmup_offsets = tuple(int(offsets[i]) for i in range(wu_start, s_idx + 1))
        fp = (
            options_fingerprint
            if options_fingerprint is not None
            else self.options_fingerprint(None)
        )
        return CheckpointPayload(
            kind="byte_prefix",
            env_id=self.env_id,
            options_fingerprint=fp,
            seed=int(record.seed),
            step_idx=s_idx,
            byte_offset=byte_off,
            blob=compress_blob(raw_prefix),
            warmup_byte_offsets=warmup_offsets,
        )

    def restore_checkpoint(
        self, harness: EnvHarness, payload: CheckpointPayload
    ) -> Any:
        active_fp = self.options_fingerprint(harness)
        if payload.options_fingerprint != active_fp:
            raise ReplayError(
                f"Checkpoint options_fingerprint mismatch: payload={payload.options_fingerprint} != active={active_fp}"
            )
        if payload.kind != "byte_prefix":
            raise ReplayError(
                f"Unsupported CheckpointPayload kind={payload.kind!r}; expected 'byte_prefix'"
            )
        if payload.seed is None:
            raise ReplayError("CheckpointPayload.seed must not be None")
        if int(payload.step_idx) < 0:
            raise ReplayError(
                f"CheckpointPayload.step_idx must be >= 0, got {payload.step_idx}"
            )

        try:
            raw_bytes = decompress_blob(payload.blob)
        except zlib.error as exc:
            raise ReplayError(f"Corrupt checkpoint zlib blob: {exc}") from exc

        byte_off = (
            int(payload.byte_offset)
            if payload.byte_offset is not None
            else len(raw_bytes)
        )
        if byte_off < 0 or byte_off > len(raw_bytes):
            raise ReplayError(
                f"CheckpointPayload.byte_offset={byte_off} out of bounds [0, {len(raw_bytes)}]"
            )

        return harness.replay_bytes(
            seed=int(payload.seed),
            recorded_bytes=raw_bytes,
            stop_at_byte_idx=byte_off,
            exact_mem=True,
            settle_prompts=False,
            step_count_override=int(payload.step_idx),
        )

    def verify_replayable(
        self,
        payload: CheckpointPayload,
        expected_primary: float | None = None,
    ) -> tuple[bool, str]:
        harness = self.make_harness()
        try:
            state = self.restore_checkpoint(harness, payload)
            if bool(harness.done):
                return False, "Harness terminated prematurely during restore"
            pm = self.primary_metric_from_state(state)
            if (
                expected_primary is not None
                and abs(pm - float(expected_primary)) > 1e-6
            ):
                return (
                    False,
                    f"Primary metric mismatch after restore: {pm} != {float(expected_primary)}",
                )
            return True, "ok"
        except (ReplayError, ValueError, RuntimeError, LoxEnvError) as exc:
            return False, f"{type(exc).__name__}: {exc}"
        finally:
            harness.close()


__all__ = ["NetHackAdapter", "NetHackCheckpointAdapter"]
