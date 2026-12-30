"""MOX Milestone 5 orchestrator: evolves JAX RL shaping, advantage & loss rules on GPU."""

from __future__ import annotations

import json
import logging
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import duckdb

from mox.rl.ppo import PPOConfig, PPOResult, train_ppo
from mox.rl.prompts import ADVANTAGE_PROMPT, LOSS_PROMPT, SHAPING_PROMPT
from mox.rl.spec import (
    DEFAULT_ADVANTAGE_CODE,
    DEFAULT_LOSS_CODE,
    DEFAULT_SHAPING_CODE,
    RLHooks,
    verify_advantage_code,
    verify_loss_code,
    verify_shaping_code,
)
from mox.synth import LLMAbortError, MoxUsage, extract_python_block

_LOG = logging.getLogger(__name__)

_RL_SCHEMA_SQL = """\
CREATE TABLE IF NOT EXISTS rl_runs (
    gen_idx INTEGER PRIMARY KEY,
    axis TEXT,
    promoted BOOLEAN,
    mean_achievements DOUBLE,
    max_achievements INTEGER,
    mean_return DOUBLE,
    p90_return DOUBLE,
    steps_per_sec DOUBLE,
    total_env_steps INTEGER,
    elapsed_secs DOUBLE,
    cost_usd DOUBLE,
    top_achievements TEXT,
    code TEXT,
    notes TEXT,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS llm_calls (
    call_id TEXT PRIMARY KEY,
    generation INTEGER,
    role TEXT,
    provider TEXT,
    model TEXT,
    prompt_tokens INTEGER,
    completion_tokens INTEGER,
    reasoning_tokens INTEGER,
    cost_usd DOUBLE,
    finish_reason TEXT,
    aborted BOOLEAN DEFAULT FALSE,
    elapsed_secs DOUBLE,
    reasoning_text TEXT,
    content_text TEXT,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
"""

_CLASSIC_OBS_GUIDE = """\
### Raw `Craftax-Classic-Symbolic-v1` Flat Obs Layout (`obs_dim = 1345`)
- `0..1323`: `(7, 9, 21)` local egocentric view — channels `0..16` one-hot `BlockType` (`2=GRASS,3=WATER,4=STONE,5=TREE,6=WOOD,7=PATH,8=COAL,9=IRON,10=DIAMOND,11=CRAFTING_TABLE,12=FURNACE,13=SAND,14=LAVA,15=PLANT,16=RIPE_PLANT`), channels `17..20` mobs (`ZOMBIE,COW,SKELETON,ARROW`).
- `1323..1335` (scaled `/10.0`): `wood, stone, coal, iron, diamond, sapling, wood_pickaxe, stone_pickaxe, iron_pickaxe, wood_sword, stone_sword, iron_sword`.
- `1335..1339` (scaled `/10.0`): `health, food, drink, energy`.
- `1339..1343`: facing one-hot (`LEFT, RIGHT, UP, DOWN`).
- `1343`: `light_level`, `1344`: `is_sleeping`.
"""


@dataclass(frozen=True)
class RLRunRecord:
    gen_idx: int
    axis: str
    promoted: bool
    result: PPOResult
    cost_usd: float
    notes: str = ""


class MoxRLEngine:
    """Evolves `(shaping, advantage, loss)` hooks for fused pure-JAX GPU PPO."""

    def __init__(
        self,
        *,
        db_path: str = "data/mox_rl.duckdb",
        ppo_cfg: PPOConfig,
        llm: Any,
        usage: MoxUsage | None = None,
        axes: tuple[str, ...] = ("shaping", "advantage", "loss"),
    ) -> None:
        self.db_path = str(db_path)
        self.ppo_cfg = ppo_cfg
        self.llm = llm
        self.usage = usage if usage is not None else MoxUsage()
        self.axes = axes
        self.hooks = RLHooks()
        self.best_result: PPOResult | None = None
        self.best_score: tuple[float, float] = (-1.0, -1e9)
        self._lock = threading.RLock()
        self._obs_dim: int | None = None
        Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        with self._lock:
            con = duckdb.connect(self.db_path)
            try:
                con.execute(_RL_SCHEMA_SQL)
            finally:
                con.close()

    def _ensure_obs_dim(self) -> int:
        if self._obs_dim is None:
            from craftax.craftax_env import make_craftax_env_from_name

            env: Any = make_craftax_env_from_name(self.ppo_cfg.env_name, auto_reset=True)
            self._obs_dim = int(env.observation_space(env.default_params).shape[0])
        return self._obs_dim

    def log_llm_call(self, rec: dict[str, Any]) -> None:
        with self._lock:
            con = duckdb.connect(self.db_path)
            try:
                con.execute(
                    """
                    INSERT OR REPLACE INTO llm_calls (
                        call_id, generation, role, provider, model, prompt_tokens,
                        completion_tokens, reasoning_tokens, cost_usd, finish_reason,
                        aborted, elapsed_secs, reasoning_text, content_text
                    ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                    """,
                    [
                        str(rec.get("call_id", "")),
                        int(rec.get("generation", 0)),
                        str(rec.get("role", "")),
                        str(rec.get("provider", "")),
                        str(rec.get("model", "")),
                        int(rec.get("prompt_tokens", 0)),
                        int(rec.get("completion_tokens", 0)),
                        int(rec.get("reasoning_tokens", 0)),
                        float(rec.get("cost_usd", 0.0)),
                        str(rec.get("finish_reason", "")),
                        bool(rec.get("aborted", False)),
                        float(rec.get("elapsed_secs", 0.0)),
                        str(rec.get("reasoning_text", ""))[:200_000],
                        str(rec.get("content_text", ""))[:100_000],
                    ],
                )
            finally:
                con.close()

    def _save_run(self, rec: RLRunRecord, code: str) -> None:
        r = rec.result
        with self._lock:
            con = duckdb.connect(self.db_path)
            try:
                con.execute(
                    """
                    INSERT OR REPLACE INTO rl_runs (
                        gen_idx, axis, promoted, mean_achievements, max_achievements,
                        mean_return, p90_return, steps_per_sec, total_env_steps,
                        elapsed_secs, cost_usd, top_achievements, code, notes
                    ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                    """,
                    [
                        int(rec.gen_idx),
                        rec.axis,
                        bool(rec.promoted),
                        float(r.mean_achievements),
                        int(r.max_achievements),
                        float(r.mean_return),
                        float(r.p90_return),
                        float(r.steps_per_sec),
                        int(r.total_env_steps),
                        float(r.elapsed_secs),
                        float(rec.cost_usd),
                        json.dumps(r.achievement_rates),
                        code[:40_000],
                        rec.notes[:500],
                    ],
                )
            finally:
                con.close()

    def _propose_hook(self, gen_idx: int, axis: str) -> tuple[str, Any | None, str]:
        obs_dim = self._ensure_obs_dim()
        cur_code = {
            "shaping": self.hooks.shaping_code,
            "advantage": self.hooks.advantage_code,
            "loss": self.hooks.loss_code,
        }[axis]
        sys_p = {"shaping": SHAPING_PROMPT, "advantage": ADVANTAGE_PROMPT, "loss": LOSS_PROMPT}[axis]
        best_md = (
            f"Best so far: ach={self.best_result.mean_achievements:.2f} (max={self.best_result.max_achievements}), "
            f"ret={self.best_result.mean_return:.2f}, top=[{self.best_result.top_achievements_str()}]"
            if self.best_result is not None
            else "No baseline yet."
        )
        obs_guide = _CLASSIC_OBS_GUIDE if (axis == "shaping" and "Classic" in self.ppo_cfg.env_name) else f"obs_dim={obs_dim}"
        user_p = "\n\n".join(
            [
                f"### Generation {gen_idx} — Evolve `{axis}` hook for `{self.ppo_cfg.env_name}`",
                best_md,
                obs_guide if axis == "shaping" else f"Environment: `{self.ppo_cfg.env_name}` (obs_dim={obs_dim}, sparse long-horizon achievements).",
                f"### Current Best `{axis}.py`\n```python\n{cur_code}\n```",
                f"Propose a clean, mathematically sound improvement to `{axis}.py`.",
            ]
        )
        last_err = ""
        for attempt in range(2):
            prompt = user_p if attempt == 0 else f"{user_p}\n\n### Repair (previous failed)\n{last_err}"
            try:
                raw = self.llm(sys_p, prompt, f"rl_{axis}")
            except LLMAbortError as exc:
                return cur_code, None, f"LLM abort: {exc}"
            code = extract_python_block(raw)
            if axis == "shaping":
                fn, errs = verify_shaping_code(code, obs_dim=obs_dim)
            elif axis == "advantage":
                fn, errs = verify_advantage_code(code)
            else:
                fn, errs = verify_loss_code(code)
            if fn is not None:
                return code, fn, ""
            last_err = "\n".join(errs)
        return cur_code, None, f"invalid after 2 attempts: {last_err[:200]}"

    def run_generation(self, gen_idx: int) -> RLRunRecord:
        cost0 = self.usage.cost_usd
        if gen_idx == 0:
            # Honest vanilla PPO baseline (zero LLM edits)
            res = train_ppo(
                self.ppo_cfg,
                shaping_fn=self.hooks.shaping_fn,
                advantage_fn=self.hooks.advantage_fn,
                loss_fn=self.hooks.loss_fn,
                eval_seed=999_001,
            )
            self.best_result = res
            self.best_score = (res.mean_achievements, res.mean_return)
            rec = RLRunRecord(0, "baseline", True, res, 0.0, "vanilla PPO baseline")
            self._save_run(rec, DEFAULT_SHAPING_CODE + "\n" + DEFAULT_ADVANTAGE_CODE + "\n" + DEFAULT_LOSS_CODE)
            return rec

        axis = self.axes[(gen_idx - 1) % len(self.axes)]
        cand_code, cand_fn, err = self._propose_hook(gen_idx, axis)
        if cand_fn is None:
            assert self.best_result is not None
            rec = RLRunRecord(gen_idx, axis, False, self.best_result, self.usage.cost_usd - cost0, err)
            self._save_run(rec, cand_code)
            return rec

        s_fn = cand_fn if axis == "shaping" else self.hooks.shaping_fn
        a_fn = cand_fn if axis == "advantage" else self.hooks.advantage_fn
        l_fn = cand_fn if axis == "loss" else self.hooks.loss_fn
        res = train_ppo(
            self.ppo_cfg,
            shaping_fn=s_fn,
            advantage_fn=a_fn,
            loss_fn=l_fn,
            eval_seed=999_001,
        )
        score = (res.mean_achievements, res.mean_return)
        promoted = score > (self.best_score[0] + 1e-6, self.best_score[1] + 1e-6)
        if promoted:
            if axis == "shaping":
                self.hooks.shaping_code, self.hooks.shaping_fn = cand_code, cand_fn
            elif axis == "advantage":
                self.hooks.advantage_code, self.hooks.advantage_fn = cand_code, cand_fn
            else:
                self.hooks.loss_code, self.hooks.loss_fn = cand_code, cand_fn
            self.best_score = score
            self.best_result = res
        rec = RLRunRecord(gen_idx, axis, promoted, res, self.usage.cost_usd - cost0, "promoted" if promoted else "kept incumbent")
        self._save_run(rec, cand_code)
        return rec
