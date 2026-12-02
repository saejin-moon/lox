"""
NetHack 3.6.6 Benchmark Adapter ("Hard Code Nothing").
Implements the BenchmarkAdapter protocol for NetHack/NLE.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from typing import Any

import nle

from lox.core.checkpoints import (
    CheckpointPayload,
    compress_blob,
    decompress_blob,
)
from lox.core.records import RunRecord, unpack_step_offsets
from lox.datasets.wiki import WikiEngine
from lox.env.base import BenchmarkAdapter, EnvHarness
from lox.env.harness import NetHackHarness


class NetHackAdapter(BenchmarkAdapter):
    """Benchmark adapter for NetHack 3.6.6 via NLE."""

    def __init__(self, wiki_db_path: str = "data/wiki_index.db"):
        self._wiki_db_path = wiki_db_path
        self._wiki_engine: WikiEngine | None = None

    @property
    def wiki_engine(self) -> WikiEngine:
        if self._wiki_engine is None:
            self._wiki_engine = WikiEngine(db_path=self._wiki_db_path)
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
        )

    def progression_metric(self, run: dict[str, Any]) -> float:
        """
        Single-source-of-truth anti-Goodhart progression metric for NetHack.
        - Anchored on max_depth (d), XP level (xl), log1p(score), and dungeon branches.
        - Drops noisy oprop_bonus (r=0.036) and ac_bonus (r=0.087); scopes stairs/tiles
          bootstrap tiebreak strictly to Dlvl 1 so it guides Gen 0/1 without saturating on Dlvl 2+.
        - Anti-Goodhart cap: any non-shard max_steps or stalled* run at ANY depth zeroes out
          farmable secondary bonuses (xl, sc) and subtracts 0.35 so 10k-turn room-camping
          can NEVER outscore a genuine run of the same depth.
        """
        import math

        d = float(run.get("max_depth") or run.get("depth") or 1)
        raw_xl = run.get("xp_level")
        if raw_xl is None:
            raw_xl = run.get("final_xp_level")
        xl = (
            max(0.0, min(float(raw_xl if raw_xl is not None else 1), 30.0) - 1.0) * 0.18
        )
        branch_bonus = max(0, int(run.get("dungeons_visited") or 1) - 1) * 0.15
        sc = math.log1p(max(0.0, float(run.get("score") or 0))) * 0.12
        raw_ms = run.get("milestones")
        ms_dict: dict[str, Any] = raw_ms if isinstance(raw_ms, dict) else {}

        # Dlvl-1 bootstrap exploration tiebreak only (avoids 98% saturation on Dlvl 2+)
        d1_bootstrap = 0.0
        if d <= 1.0:
            has_stairs = bool(
                run.get("stairs_down_found")
                or ms_dict.get("stairs_down_found")
                or "'>'" in str(run.get("summary_digest") or "")
            )
            raw_tiles = run.get("unique_tiles")
            tiles = float(
                raw_tiles
                if raw_tiles is not None
                else (ms_dict.get("unique_tiles_d1", 0) or 0)
            )
            d1_bootstrap = (0.10 if has_stairs else 0.0) + 0.10 * min(1.0, tiles / 60.0)

        shard_survival_bonus = (
            0.08
            if (
                run.get("is_shard")
                and int(run.get("final_hp") or 0) > 0
                and str(run.get("end_reason") or "") in ("max_steps", "ascended")
            )
            else 0.0
        )

        # Anti-Goodhart horizon-waste cap: zero out farmable xl/sc and penalize stalling at ALL depths
        if self.is_horizon_waste(run):
            return max(0.10, d + branch_bonus + d1_bootstrap - 0.35)

        return d + xl + branch_bonus + sc + d1_bootstrap + shard_survival_bonus

    def raw_progress_metrics(
        self, run: dict[str, Any]
    ) -> tuple[float, dict[str, float]]:
        """
        Pure unblended NetHack progression objective (`max_depth`) + separate raw observables.
        No score/XL/AC jitter blending.
        """
        raw_md = run.get("max_depth")
        if raw_md is None:
            raw_md = run.get("depth")
        primary = 1.0 if raw_md is None else float(raw_md)
        aux: dict[str, float] = {}
        for key in (
            "depth",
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
        ):
            val = run.get(key)
            if val is not None:
                aux[key] = float(val)
        return primary, aux

    def snapshot_state(self, state: Any) -> dict[str, Any]:
        """Compact observable NetHack state snapshot for `RunRecord.penultimate_state`."""
        inv_items = []
        try:
            for it in getattr(state, "inventory", ())[:12]:
                inv_items.append(f"{it.letter}:{it.name}")
        except Exception:
            pass
        return {
            "step": int(getattr(state, "step_count", 0) or 0),
            "turn": int(getattr(state, "turn", 0) or 0),
            "depth": int(getattr(state, "depth", 0) or 0),
            "dungeon_num": int(getattr(state, "dungeon_num", 0) or 0),
            "y": int(getattr(state, "y", 0) or 0),
            "x": int(getattr(state, "x", 0) or 0),
            "hp": int(getattr(state, "hp", 0) or 0),
            "max_hp": int(getattr(state, "max_hp", 0) or 0),
            "ac": int(
                getattr(state, "ac", 10)
                if getattr(state, "ac", None) is not None
                else 10
            ),
            "xp_level": int(getattr(state, "xp_level", 1) or 1),
            "score": int(getattr(state, "score", 0) or 0),
            "hunger_state": int(
                getattr(state, "hunger_state", 1)
                if getattr(state, "hunger_state", None) is not None
                else 1
            ),
            "message": str(getattr(state, "message", "") or "")[:240],
            "inventory": inv_items,
        }

    def extract_milestones_and_stalls(
        self, ticks: list[dict[str, Any]]
    ) -> tuple[str, str, dict[str, Any]]:
        from lox.db.summarizer import summarize_episode_ticks

        return summarize_episode_ticks(ticks)

    def get_api_docs(self) -> str:
        from lox.author.prompts import POLICY_LANG_DOCS

        return POLICY_LANG_DOCS

    def search_knowledge_base(self, query: str, top_k: int = 3) -> str:
        return self.wiki_engine.query(query, top_k=top_k)


class NetHackCheckpointAdapter:
    """
    Deterministic NetHack 3.6.6 `CheckpointAdapter` backed by NLE C-level `replay_bytes`.
    Standardizes `allow_menu_linger=True` and hashes `(nle.__version__, role, options,
    auto_dismiss_more, allow_menu_linger, fix_moon_phase, spawn_monsters)` into
    `options_fingerprint` to prevent any silent replay drift.
    """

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
        self.warmup_window = max(1, int(warmup_window))

    @property
    def env_id(self) -> str:
        return f"nethack:{self.role}"

    def make_harness(self, max_steps: int | None = None) -> NetHackHarness:
        return NetHackHarness(
            role=self.role,
            max_steps=int(max_steps) if max_steps is not None else self.max_steps,
            auto_dismiss_more=self.auto_dismiss_more,
            allow_menu_linger=self.allow_menu_linger,
        )

    def options_fingerprint(self, harness: EnvHarness | None = None) -> str:
        h_role = (
            str(getattr(harness, "role", self.role))
            if harness is not None
            else self.role
        )
        raw_opts = getattr(harness, "options", None) if harness is not None else None
        h_opts = tuple(str(x) for x in raw_opts) if raw_opts is not None else ()
        if not h_opts:
            from lox.env.harness import DEFAULT_NETHACKOPTIONS

            h_opts = tuple(str(x) for x in DEFAULT_NETHACKOPTIONS)
        h_auto_more = (
            bool(getattr(harness, "auto_dismiss_more", self.auto_dismiss_more))
            if harness is not None
            else self.auto_dismiss_more
        )
        h_menu_linger = (
            bool(getattr(harness, "allow_menu_linger", self.allow_menu_linger))
            if harness is not None
            else self.allow_menu_linger
        )
        payload = {
            "nle_version": str(getattr(nle, "__version__", "unknown")),
            "role": h_role,
            "options": list(h_opts),
            "auto_dismiss_more": h_auto_more,
            "allow_menu_linger": h_menu_linger,
            "fix_moon_phase": True,
            "spawn_monsters": True,
        }
        raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()[:32]

    def primary_metric_from_state(self, state: Any) -> float:
        raw_d = getattr(state, "depth", None)
        if raw_d is None:
            return 1.0
        return float(max(1, int(raw_d)))

    def _slice_warmup_offsets(
        self, offsets: Sequence[int], step_idx: int
    ) -> tuple[int, ...]:
        if not offsets:
            return ()
        clamped = max(0, min(int(step_idx), len(offsets) - 1))
        lo = max(0, clamped - self.warmup_window)
        return tuple(int(offsets[i]) for i in range(lo, clamped + 1))

    def extract_payload(
        self,
        harness: EnvHarness,
        step_idx: int,
    ) -> CheckpointPayload:
        offsets: list[int] = [int(x) for x in getattr(harness, "step_byte_offsets", ())]
        s_idx = int(step_idx)
        if s_idx < 0:
            raise ValueError(f"step_idx must be >= 0, got {s_idx}")
        if offsets and s_idx < len(offsets):
            byte_off = int(offsets[s_idx])
        elif s_idx == int(harness.step_count):
            byte_off = len(harness.action_bytes)
        else:
            raise ValueError(
                f"Cannot resolve byte_offset for step_idx={s_idx} (offsets_len={len(offsets)}, step_count={harness.step_count})"
            )
        prefix_bytes = bytes(harness.action_bytes[:byte_off])
        return CheckpointPayload(
            kind="byte_prefix",
            env_id=self.env_id,
            options_fingerprint=self.options_fingerprint(harness),
            seed=int(harness.current_seed),
            step_idx=s_idx,
            byte_offset=byte_off,
            blob=compress_blob(prefix_bytes),
            warmup_byte_offsets=self._slice_warmup_offsets(offsets, s_idx),
        )

    def extract_payload_from_record(
        self,
        record: RunRecord,
        step_idx: int,
        options_fingerprint: str | None = None,
    ) -> CheckpointPayload:
        if not record.action_bytes:
            raise ValueError(f"RunRecord `{record.run_id}` has no stored action_bytes.")
        offsets = unpack_step_offsets(record.step_byte_offsets)
        s_idx = int(step_idx)
        if not offsets or s_idx < 0 or s_idx >= len(offsets):
            raise ValueError(
                f"step_idx={s_idx} out of range for RunRecord `{record.run_id}` (offsets={len(offsets)})."
            )
        byte_off = int(offsets[s_idx])
        prefix_bytes = bytes(record.action_bytes[:byte_off])
        fp = (
            str(options_fingerprint)
            if options_fingerprint
            else self.options_fingerprint(None)
        )
        return CheckpointPayload(
            kind="byte_prefix",
            env_id=self.env_id,
            options_fingerprint=fp,
            seed=int(record.seed),
            step_idx=s_idx,
            byte_offset=byte_off,
            blob=compress_blob(prefix_bytes),
            warmup_byte_offsets=self._slice_warmup_offsets(offsets, s_idx),
        )

    def restore_checkpoint(
        self,
        harness: EnvHarness,
        payload: CheckpointPayload,
    ) -> Any:
        active_fp = self.options_fingerprint(harness)
        if payload.options_fingerprint != active_fp:
            raise ValueError(
                f"Checkpoint options_fingerprint mismatch: payload={payload.options_fingerprint} "
                f"!= active={active_fp}"
            )
        if payload.kind != "byte_prefix":
            raise ValueError(
                f"NetHackCheckpointAdapter requires kind='byte_prefix', got {payload.kind!r}"
            )
        if payload.seed is None:
            raise ValueError(
                "CheckpointPayload.seed is required for byte_prefix replay."
            )
        try:
            raw_bytes = decompress_blob(payload.blob)
        except Exception as exc:
            raise ValueError(f"Corrupt or non-zlib checkpoint blob: {exc}") from exc

        stop_idx = (
            int(payload.byte_offset)
            if payload.byte_offset is not None
            else len(raw_bytes)
        )
        if stop_idx > len(raw_bytes):
            raise ValueError(
                f"Checkpoint byte_offset ({stop_idx}) exceeds decompressed blob length ({len(raw_bytes)})."
            )
        state = harness.replay_bytes(
            seed=int(payload.seed),
            recorded_bytes=raw_bytes,
            stop_at_byte_idx=stop_idx,
            exact_mem=True,
            settle_prompts=False,
            step_count_override=int(payload.step_idx),
        )
        return state

    def verify_replayable(
        self,
        payload: CheckpointPayload,
        expected_primary: float | None = None,
    ) -> tuple[bool, str]:
        if payload.env_id != self.env_id:
            return (
                False,
                f"env_id mismatch: payload={payload.env_id!r} != adapter={self.env_id!r}",
            )
        if payload.seed is None:
            return (
                False,
                "missing deterministic seed (observation-only stream rejected)",
            )
        if payload.step_idx < 0:
            return False, f"invalid negative step_idx={payload.step_idx}"
        if not payload.blob and payload.step_idx > 0:
            return False, "empty replay blob for step_idx > 0"

        harness = self.make_harness(
            max_steps=max(self.max_steps, payload.step_idx + 128)
        )
        try:
            active_fp = self.options_fingerprint(harness)
            if payload.options_fingerprint != active_fp:
                return (
                    False,
                    f"options_fingerprint mismatch: payload={payload.options_fingerprint} != active={active_fp}",
                )
            state = self.restore_checkpoint(harness, payload)
            if bool(getattr(harness, "done", False)):
                return False, "restored checkpoint is already in terminal/done state"
            obs_primary = self.primary_metric_from_state(state)
            if expected_primary is not None:
                if abs(obs_primary - float(expected_primary)) > 1e-6:
                    return (
                        False,
                        f"restored primary_metric={obs_primary} != expected={expected_primary}",
                    )
            return True, "ok"
        except Exception as exc:
            return False, f"restore error ({type(exc).__name__}): {exc}"
        finally:
            harness.close()
