"""MOX Milestone 5 orchestrator: evolves JAX RL shaping, advantage & loss rules on GPU."""

from __future__ import annotations

import json
import logging
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import duckdb
import numpy as np

from mox.rl.ppo import PPOConfig, PPOResult, train_ppo_multi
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
    status TEXT DEFAULT 'ok',
    promoted BOOLEAN,
    mean_achievements DOUBLE,
    ach_se DOUBLE,
    max_achievements INTEGER,
    mean_return DOUBLE,
    ret_se DOUBLE,
    p90_return DOUBLE,
    mean_length DOUBLE,
    survival_rate DOUBLE,
    last_pg_loss DOUBLE,
    last_vf_loss DOUBLE,
    last_entropy DOUBLE,
    mean_shaping_abs DOUBLE,
    shaping_clip_frac DOUBLE,
    mean_rnd_bonus DOUBLE,
    n_seeds INTEGER,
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

_MIGRATE_COLS: tuple[tuple[str, str], ...] = (
    ("status", "TEXT DEFAULT 'ok'"),
    ("ach_se", "DOUBLE"),
    ("ret_se", "DOUBLE"),
    ("mean_length", "DOUBLE"),
    ("survival_rate", "DOUBLE"),
    ("last_pg_loss", "DOUBLE"),
    ("last_vf_loss", "DOUBLE"),
    ("last_entropy", "DOUBLE"),
    ("mean_shaping_abs", "DOUBLE"),
    ("shaping_clip_frac", "DOUBLE"),
    ("mean_rnd_bonus", "DOUBLE"),
    ("n_seeds", "INTEGER"),
)

_CLASSIC_OBS_GUIDE = """\
### Raw `Craftax-Classic-Symbolic-v1` Flat Obs Layout (`obs_dim = 1345`)
- `0..1323`: `(7, 9, 21)` local egocentric view — channels `0..16` one-hot `BlockType` (`2=GRASS,3=WATER,4=STONE,5=TREE,6=WOOD,7=PATH,8=COAL,9=IRON,10=DIAMOND,11=CRAFTING_TABLE,12=FURNACE,13=SAND,14=LAVA,15=PLANT,16=RIPE_PLANT`), channels `17..20` mobs (`ZOMBIE,COW,SKELETON,ARROW`).
- `1323..1335` (scaled `/10.0`): `wood, stone, coal, iron, diamond, sapling, wood_pickaxe, stone_pickaxe, iron_pickaxe, wood_sword, stone_sword, iron_sword`.
- `1335..1339` (scaled `/10.0`): `health, food, drink, energy`.
- `1339..1343`: facing one-hot (`LEFT, RIGHT, UP, DOWN`).
- `1343`: `light_level`, `1344`: `is_sleeping`.
"""

_FULL_CRAFTAX_OBS_GUIDE = """\
### Raw `Craftax-Symbolic-v1` Flat Obs Layout (`obs_dim = 8268`, `act_dim = 43`, 67 achievements, 9 floors)
- `0..8217`: `(9, 11, 83)` local egocentric view masked by light (`all_map.flatten()`):
  - channels `0..37`: one-hot `BlockType` (`2=GRASS,3=WATER,4=STONE,5=TREE,6=WOOD,7=PATH,8=COAL,9=IRON,10=DIAMOND,11=CRAFTING_TABLE,12=FURNACE,13=SAND,14=LAVA,15=PLANT,16=RIPE_PLANT,17=WALL,18=DARKNESS,19=WALL_MOSS,20=STALAGMITE,21=SAPPHIRE,22=RUBY,23=CHEST,24=FOUNTAIN,25=FIRE_GRASS,26=ICE_GRASS,27=GRAVEL,28=FIRE_TREE,29=ICE_SHRUB,30=ENCHANTMENT_TABLE_FIRE,31=ENCHANTMENT_TABLE_ICE,32=NECROMANCER,33=GRAVE,34=GRAVE2,35=GRAVE3,36=NECROMANCER_VULNERABLE`).
  - channels `37..42`: one-hot `ItemType` (`37=NONE,38=TORCH,39=LADDER_DOWN,40=LADDER_UP,41=LADDER_DOWN_BLOCKED`).
  - channels `42..82`: 5 mob classes x 8 types (`melee, passive, ranged, mob_proj, player_proj`).
  - channel `82`: `light_map_view` binary mask (`> 0.05`).
- `8217..8233` (16 floats, **note `sqrt(x)/10` for counts!**): `wood, stone, coal, iron, diamond, sapphire, ruby, sapling, torches, arrows` (`sqrt/10`), `books/2` (`8227`), `pickaxe/4` (`8228`), `sword/4` (`8229`), `sword_enchantment` (`8230`), `bow_enchantment` (`8231`), `bow` (`8232`).
- `8233..8239` (6 floats): `sqrt(potions)/10`.
- `8239..8248` (9 floats, scaled `/10.0`): `health, food, drink, energy, mana, xp, dexterity, strength, intelligence`.
- `8248..8252` (4 floats): facing `direction` one-hot.
- `8252..8256` (4 floats): `armour / 2.0`.
- `8256..8260` (4 floats): `armour_enchantments`.
- `8260..8268` (8 floats): `light_level, is_sleeping, is_resting, learned_spell_0, learned_spell_1, player_level/10.0, level_cleared, is_boss_vulnerable`.
"""


def should_promote(
    cand_ach: float,
    cand_ret: float,
    best_ach: float,
    best_ret: float,
    *,
    eps: float = 1e-6,
) -> bool:
    """Strict lexicographic promotion with exact tie-break on return."""
    if cand_ach > best_ach + eps:
        return True
    if abs(cand_ach - best_ach) <= eps and cand_ret > best_ret + eps:
        return True
    return False


@dataclass(frozen=True)
class RLRunRecord:
    gen_idx: int
    axis: str
    status: str
    promoted: bool
    result: PPOResult | None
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
        axes: tuple[str, ...] = ("shaping", "shaping", "advantage", "loss"),
        train_seeds: tuple[int, ...] = (42, 43),
        resume: bool = False,
    ) -> None:
        self.db_path = str(db_path)
        self.ckpt_dir = Path(self.db_path).with_name(f"{Path(self.db_path).stem}_ckpt")
        self.ppo_cfg = ppo_cfg
        self.llm = llm
        self.usage = usage if usage is not None else MoxUsage()
        self.axes = axes if axes else ("shaping",)
        self.train_seeds = train_seeds if train_seeds else (int(ppo_cfg.seed),)
        self.hooks = RLHooks()
        self.best_result: PPOResult | None = None
        self.best_score: tuple[float, float] = (-1.0, -1e9)
        self.start_gen = 0
        self._lock = threading.RLock()
        self._obs_dim: int | None = None
        self._act_dim: int | None = None
        self._max_ts: int | None = None
        Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        with self._lock:
            con = duckdb.connect(self.db_path)
            try:
                con.execute(_RL_SCHEMA_SQL)
                existing_cols = {str(r[0]) for r in con.execute("DESCRIBE rl_runs").fetchall()}
                for col, typ in _MIGRATE_COLS:
                    if col not in existing_cols:
                        con.execute(f"ALTER TABLE rl_runs ADD COLUMN {col} {typ}")
            finally:
                con.close()
        if resume:
            self._load_resume_state()

    def _ensure_env_dims(self) -> tuple[int, int, int]:
        if self._obs_dim is None or self._act_dim is None or self._max_ts is None:
            from craftax.craftax_env import make_craftax_env_from_name

            env: Any = make_craftax_env_from_name(self.ppo_cfg.env_name, auto_reset=True)
            ep = env.default_params
            self._obs_dim = int(env.observation_space(ep).shape[0])
            self._act_dim = int(env.action_space(ep).n)
            self._max_ts = int(getattr(ep, "max_timesteps", 1000))
        return self._obs_dim, self._act_dim, self._max_ts

    def _ensure_obs_dim(self) -> int:
        return self._ensure_env_dims()[0]

    def _save_checkpoint(self, params: dict[str, np.ndarray] | None) -> None:
        self.ckpt_dir.mkdir(parents=True, exist_ok=True)
        (self.ckpt_dir / "shaping.py").write_text(self.hooks.shaping_code, encoding="utf-8")
        (self.ckpt_dir / "advantage.py").write_text(self.hooks.advantage_code, encoding="utf-8")
        (self.ckpt_dir / "loss.py").write_text(self.hooks.loss_code, encoding="utf-8")
        if params is not None:
            np.savez(self.ckpt_dir / "best_params.npz", allow_pickle=False, **params)  # type: ignore[arg-type]

    def _load_resume_state(self) -> None:
        with self._lock:
            con = duckdb.connect(self.db_path, read_only=True)
            try:
                mx = con.execute("SELECT MAX(gen_idx) FROM rl_runs").fetchone()
                if mx is None or mx[0] is None:
                    return
                self.start_gen = int(mx[0]) + 1
                rows = con.execute(
                    """
                    SELECT gen_idx, axis, mean_achievements, ach_se, max_achievements,
                           mean_return, ret_se, p90_return, mean_length, survival_rate,
                           last_pg_loss, last_vf_loss, last_entropy, mean_shaping_abs,
                           shaping_clip_frac, n_seeds, steps_per_sec, total_env_steps,
                           elapsed_secs, top_achievements, code
                    FROM rl_runs
                    WHERE promoted = TRUE AND status IN ('ok', 'baseline')
                    ORDER BY gen_idx ASC
                    """
                ).fetchall()
            finally:
                con.close()
        if not rows:
            return
        obs_dim = self._ensure_obs_dim()
        for r in rows:
            axis = str(r[1])
            code = str(r[20]) if r[20] is not None else ""
            if axis == "shaping" and code:
                fn, _ = verify_shaping_code(code, obs_dim=obs_dim)
                if fn is not None:
                    self.hooks.shaping_code, self.hooks.shaping_fn = code, fn
            elif axis == "advantage" and code:
                fn, _ = verify_advantage_code(code)
                if fn is not None:
                    self.hooks.advantage_code, self.hooks.advantage_fn = code, fn
            elif axis == "loss" and code:
                fn, _ = verify_loss_code(code)
                if fn is not None:
                    self.hooks.loss_code, self.hooks.loss_fn = code, fn
            ach_m = float(r[2]) if r[2] is not None else -1.0
            ret_m = float(r[5]) if r[5] is not None else -1e9
            if should_promote(ach_m, ret_m, self.best_score[0], self.best_score[1]):
                self.best_score = (ach_m, ret_m)
                ach_dict = json.loads(str(r[19])) if r[19] else {}
                self.best_result = PPOResult(
                    mean_return=ret_m,
                    p90_return=float(r[7]) if r[7] is not None else ret_m,
                    mean_achievements=ach_m,
                    max_achievements=int(r[4]) if r[4] is not None else 0,
                    mean_length=float(r[8]) if r[8] is not None else 0.0,
                    survival_rate=float(r[9]) if r[9] is not None else 0.0,
                    total_env_steps=int(r[17]) if r[17] is not None else 0,
                    steps_per_sec=float(r[16]) if r[16] is not None else 0.0,
                    elapsed_secs=float(r[18]) if r[18] is not None else 0.0,
                    last_pg_loss=float(r[10]) if r[10] is not None else 0.0,
                    last_vf_loss=float(r[11]) if r[11] is not None else 0.0,
                    last_entropy=float(r[12]) if r[12] is not None else 0.0,
                    achievement_rates=ach_dict,
                    mean_shaping_abs=float(r[13]) if r[13] is not None else 0.0,
                    shaping_clip_frac=float(r[14]) if r[14] is not None else 0.0,
                    ach_se=float(r[3]) if r[3] is not None else 0.0,
                    ret_se=float(r[6]) if r[6] is not None else 0.0,
                    n_seeds=int(r[15]) if r[15] is not None else 1,
                )

    def _history_markdown(self, *, limit: int = 12) -> str:
        with self._lock:
            con = duckdb.connect(self.db_path, read_only=True)
            try:
                rows = con.execute(
                    """
                    SELECT gen_idx, axis, status, promoted, mean_achievements, ach_se,
                           mean_return, survival_rate, last_entropy, mean_shaping_abs,
                           shaping_clip_frac, notes
                    FROM rl_runs
                    ORDER BY gen_idx DESC
                    LIMIT ?
                    """,
                    [int(limit)],
                ).fetchall()
            finally:
                con.close()
        if not rows:
            return "(no prior runs)"
        lines = [
            "| gen | axis | status | prom | ach±se | ret | surv | ent | shap\\|clip | note |",
            "|---:|---|---|---|---|---:|---:|---:|---:|---|",
        ]
        for r in reversed(rows):
            g, axis, status, prom, ach, ach_se, ret, surv, ent, sa, cf, notes = r
            if ach is None:
                ach_s = "-"
            elif ach_se is None:
                ach_s = f"{float(ach):.2f}"
            else:
                ach_s = f"{float(ach):.2f}±{float(ach_se):.2f}"
            ret_s = "-" if ret is None else f"{float(ret):+.2f}"
            surv_s = "-" if surv is None else f"{float(surv):.0%}"
            ent_s = "-" if ent is None else f"{float(ent):.2f}"
            sh_s = "-" if sa is None or cf is None else f"{float(sa):.3f}|{float(cf):.0%}"
            note_s = str(notes or "").replace("\n", " ")[:60]
            lines.append(
                f"| {int(g)} | {axis} | {status} | {'Y' if prom else 'N'} | {ach_s} | {ret_s} | {surv_s} | {ent_s} | {sh_s} | {note_s} |"
            )
        return "\n".join(lines)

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
                        int(rec["generation"]) if rec.get("generation") is not None else 0,
                        str(rec.get("role", "")),
                        str(rec.get("provider", "")),
                        str(rec.get("model", "")),
                        int(rec["prompt_tokens"]) if rec.get("prompt_tokens") is not None else 0,
                        int(rec["completion_tokens"]) if rec.get("completion_tokens") is not None else 0,
                        int(rec["reasoning_tokens"]) if rec.get("reasoning_tokens") is not None else 0,
                        float(rec["cost_usd"]) if rec.get("cost_usd") is not None else 0.0,
                        str(rec.get("finish_reason", "")),
                        bool(rec["aborted"]) if rec.get("aborted") is not None else False,
                        float(rec["elapsed_secs"]) if rec.get("elapsed_secs") is not None else 0.0,
                        str(rec.get("reasoning_text", ""))[:200_000],
                        str(rec.get("content_text", ""))[:100_000],
                    ],
                )
            finally:
                con.close()

    def _last_diff_md(self) -> str:
        """Compares the most recent evaluated run against the incumbent (or previous promoted run)."""
        with self._lock:
            con = duckdb.connect(self.db_path, read_only=True)
            try:
                rows = con.execute(
                    """
                    SELECT gen_idx, axis, promoted, mean_achievements, mean_length,
                           last_entropy, top_achievements
                    FROM rl_runs
                    WHERE status IN ('ok', 'baseline') AND top_achievements IS NOT NULL
                    ORDER BY gen_idx DESC
                    LIMIT 12
                    """
                ).fetchall()
            finally:
                con.close()
        if len(rows) < 2:
            return ""
        last = rows[0]
        last_g, last_ax, last_prom, last_ach, last_len, last_ent, last_json = last
        ref = None
        for cand in rows[1:]:
            if last_prom:
                if cand[2]:
                    ref = cand
                    break
            else:
                if cand[2]:
                    ref = cand
                    break
        if ref is None:
            ref = rows[1]
        ref_g, _ref_ax, _ref_p, ref_ach, ref_len, ref_ent, ref_json = ref
        a = json.loads(str(ref_json))
        b = json.loads(str(last_json))
        diffs = [(k, (float(b.get(k, 0.0)) - float(a.get(k, 0.0))) * 100.0) for k in sorted(set(a) | set(b))]
        gains = [(k, d) for k, d in sorted(diffs, key=lambda x: -x[1]) if d >= 0.5][:8]
        drops = [(k, d) for k, d in sorted(diffs, key=lambda x: x[1]) if d <= -0.5][:8]
        g_s = ", ".join(f"{k} {d:+.1f}pp" for k, d in gains) or "(none)"
        d_s = ", ".join(f"{k} {d:+.1f}pp" for k, d in drops) or "(none)"
        status_s = "PROMOTED" if last_prom else "rejected"
        d_ach = (float(last_ach) if last_ach is not None else 0.0) - (float(ref_ach) if ref_ach is not None else 0.0)
        d_len = (float(last_len) if last_len is not None else 0.0) - (float(ref_len) if ref_len is not None else 0.0)
        d_ent = (float(last_ent) if last_ent is not None else 0.0) - (float(ref_ent) if ref_ent is not None else 0.0)
        return "\n".join(
            [
                f"### Last Attempt Per-Achievement Diff (G{int(last_g)} {last_ax}, {status_s}, vs G{int(ref_g)}: "
                f"`ach {d_ach:+.2f}`, `len {d_len:+.0f}`, `ent {d_ent:+.2f}`)",
                f"- **Top Gains**: {g_s}",
                f"- **Top Regressions**: {d_s}",
            ]
        )

    def _save_run(self, rec: RLRunRecord, code: str) -> None:
        r = rec.result
        with self._lock:
            con = duckdb.connect(self.db_path)
            try:
                con.execute(
                    """
                    INSERT OR REPLACE INTO rl_runs (
                        gen_idx, axis, status, promoted, mean_achievements, ach_se,
                        max_achievements, mean_return, ret_se, p90_return,
                        mean_length, survival_rate, last_pg_loss, last_vf_loss,
                        last_entropy, mean_shaping_abs, shaping_clip_frac,
                        mean_rnd_bonus, n_seeds,
                        steps_per_sec, total_env_steps, elapsed_secs, cost_usd,
                        top_achievements, code, notes
                    ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                    """,
                    [
                        int(rec.gen_idx),
                        rec.axis,
                        rec.status,
                        bool(rec.promoted),
                        None if r is None else float(r.mean_achievements),
                        None if r is None else float(r.ach_se),
                        None if r is None else int(r.max_achievements),
                        None if r is None else float(r.mean_return),
                        None if r is None else float(r.ret_se),
                        None if r is None else float(r.p90_return),
                        None if r is None else float(r.mean_length),
                        None if r is None else float(r.survival_rate),
                        None if r is None else float(r.last_pg_loss),
                        None if r is None else float(r.last_vf_loss),
                        None if r is None else float(r.last_entropy),
                        None if r is None else float(r.mean_shaping_abs),
                        None if r is None else float(r.shaping_clip_frac),
                        None if r is None else float(r.mean_rnd_bonus),
                        None if r is None else int(r.n_seeds),
                        None if r is None else float(r.steps_per_sec),
                        None if r is None else int(r.total_env_steps),
                        None if r is None else float(r.elapsed_secs),
                        float(rec.cost_usd),
                        None if r is None else json.dumps(r.achievement_rates),
                        code[:40_000],
                        rec.notes[:500],
                    ],
                )
            finally:
                con.close()

    def _build_diagnostics_md(self) -> str:
        import math

        br = self.best_result
        if br is None:
            return "No baseline yet."
        _obs_dim, act_dim, max_ts = self._ensure_env_dims()
        n_total = len(br.achievement_rates)
        unlocked, partial, zero = br.achievement_breakdown()
        u_s = ", ".join(f"{k}:{v:.0%}" for k, v in unlocked) or "(none)"
        p_s = ", ".join(f"{k}:{v:.0%}" for k, v in partial) or "(none)"
        z_s = ", ".join(zero) or "(none)"
        return "\n".join(
            [
                f"Best incumbent: `ach={br.mean_achievements:.2f}±{br.ach_se:.2f}/{n_total}` (max={br.max_achievements}/{n_total}), "
                f"`ret={br.mean_return:+.2f}±{br.ret_se:.2f}` (p90={br.p90_return:+.2f}), `n_seeds={br.n_seeds}`",
                f"Env: `obs_dim={_obs_dim}`, `act_dim={act_dim}` (`max_ent={math.log(max(1, act_dim)):.2f}`), `max_timesteps={max_ts}`",
                f"Training diagnostics: `mean_len={br.mean_length:.0f}`, `survival={br.survival_rate:.0%}`, "
                f"`pg={br.last_pg_loss:.4f}`, `vf={br.last_vf_loss:.4f}`, `ent={br.last_entropy:.3f}`, "
                f"`mean|shaping|={br.mean_shaping_abs:.4f}`, `clip_frac={br.shaping_clip_frac:.1%}`, "
                f"`mean_rnd={br.mean_rnd_bonus:.4f}`",
                f"PPO config: `envs={self.ppo_cfg.num_envs}`, `rollout={self.ppo_cfg.rollout_len}`, "
                f"`updates={self.ppo_cfg.num_updates}`, `hidden={self.ppo_cfg.hidden_dim}` "
                f"({'sep' if self.ppo_cfg.separate_trunks else 'shared'}), `gamma={self.ppo_cfg.gamma}`, "
                f"`shaping_coef={self.ppo_cfg.shaping_coef}` (`anneal={self.ppo_cfg.shaping_anneal}`), "
                f"`rnd_coef={self.ppo_cfg.rnd_coef}`",
                f"- **Unlocked (>=80%) [{len(unlocked)}/{n_total}]**: {u_s}",
                f"- **Partial (0–80%) [{len(partial)}/{n_total}]**: {p_s}",
                f"- **Zero / Stuck (0%) [{len(zero)}/{n_total}]**: {z_s}",
            ]
        )

    def _propose_hook(self, gen_idx: int, axis: str) -> tuple[str, Any | None, str, str]:
        """Returns `(code, fn_or_none, status, error_note)`."""
        obs_dim, act_dim, max_ts = self._ensure_env_dims()
        cur_code = {
            "shaping": self.hooks.shaping_code,
            "advantage": self.hooks.advantage_code,
            "loss": self.hooks.loss_code,
        }[axis]
        sys_p = {"shaping": SHAPING_PROMPT, "advantage": ADVANTAGE_PROMPT, "loss": LOSS_PROMPT}[axis]
        if axis == "shaping":
            obs_guide = _CLASSIC_OBS_GUIDE if "Classic" in self.ppo_cfg.env_name else f"{_FULL_CRAFTAX_OBS_GUIDE}\nobs_dim={obs_dim}"
        else:
            obs_guide = (
                f"Environment: `{self.ppo_cfg.env_name}` (obs_dim={obs_dim}, act_dim={act_dim}, "
                f"max_timesteps={max_ts}, sparse long-horizon achievements)."
            )
        diff_md = self._last_diff_md()
        parts = [
            f"### Generation {gen_idx} — Evolve `{axis}` hook for `{self.ppo_cfg.env_name}`",
            self._build_diagnostics_md(),
        ]
        if diff_md:
            parts.append(diff_md)
        parts.extend(
            [
                f"### Attempt History\n{self._history_markdown()}",
                obs_guide,
                f"### Current Best `{axis}.py`\n```python\n{cur_code}\n```",
                f"Propose a clean, structurally distinct, mathematically sound improvement to `{axis}.py` targeting the stuck/partial metrics and fixing regressions above.",
            ]
        )
        user_p = "\n\n".join(parts)
        last_err = ""
        aborts = 0
        for attempt in range(2):
            prompt = user_p if attempt == 0 else f"{user_p}\n\n### Repair (previous attempt failed)\n{last_err}"
            try:
                raw = self.llm(sys_p, prompt, f"rl_{axis}")
            except LLMAbortError as exc:
                aborts += 1
                last_err = f"LLM abort: {exc}"
                if aborts < 2:
                    continue
                return cur_code, None, "aborted", last_err
            code = extract_python_block(raw)
            if axis == "shaping":
                fn, errs = verify_shaping_code(code, obs_dim=obs_dim, require_nontrivial=True)
            elif axis == "advantage":
                fn, errs = verify_advantage_code(code)
            else:
                fn, errs = verify_loss_code(code)
            if fn is not None:
                return code, fn, "ok", ""
            last_err = "\n".join(errs)
        return cur_code, None, "invalid", f"invalid after 2 attempts: {last_err[:240]}"

    def run_generation(self, gen_idx: int) -> RLRunRecord:
        cost0 = self.usage.cost_usd
        if gen_idx == 0:
            res, _per, best_p = train_ppo_multi(
                self.ppo_cfg,
                seeds=self.train_seeds,
                shaping_fn=self.hooks.shaping_fn,
                advantage_fn=self.hooks.advantage_fn,
                loss_fn=self.hooks.loss_fn,
                return_best_params=True,
            )
            self.best_result = res
            self.best_score = (res.mean_achievements, res.mean_return)
            self._save_checkpoint(best_p)
            rec = RLRunRecord(0, "baseline", "baseline", True, res, 0.0, "vanilla PPO baseline")
            self._save_run(rec, DEFAULT_SHAPING_CODE + "\n" + DEFAULT_ADVANTAGE_CODE + "\n" + DEFAULT_LOSS_CODE)
            return rec

        axis = self.axes[(gen_idx - 1) % len(self.axes)]
        cand_code, cand_fn, status, err = self._propose_hook(gen_idx, axis)
        if cand_fn is None:
            rec = RLRunRecord(gen_idx, axis, status, False, None, self.usage.cost_usd - cost0, err)
            self._save_run(rec, cand_code)
            return rec

        s_fn = cand_fn if axis == "shaping" else self.hooks.shaping_fn
        a_fn = cand_fn if axis == "advantage" else self.hooks.advantage_fn
        l_fn = cand_fn if axis == "loss" else self.hooks.loss_fn
        res, _per, best_p = train_ppo_multi(
            self.ppo_cfg,
            seeds=self.train_seeds,
            shaping_fn=s_fn,
            advantage_fn=a_fn,
            loss_fn=l_fn,
            return_best_params=True,
        )
        prev_ach, prev_ret = self.best_score
        promoted = should_promote(res.mean_achievements, res.mean_return, prev_ach, prev_ret)
        if promoted:
            if axis == "shaping":
                self.hooks.shaping_code, self.hooks.shaping_fn = cand_code, cand_fn
            elif axis == "advantage":
                self.hooks.advantage_code, self.hooks.advantage_fn = cand_code, cand_fn
            else:
                self.hooks.loss_code, self.hooks.loss_fn = cand_code, cand_fn
            self.best_score = (res.mean_achievements, res.mean_return)
            self.best_result = res
            self._save_checkpoint(best_p)
            note = f"promoted ({res.mean_achievements - prev_ach:+.2f} ach, {res.mean_return - prev_ret:+.2f} ret)"
        else:
            note = f"kept incumbent ({res.mean_achievements - prev_ach:+.2f} ach, {res.mean_return - prev_ret:+.2f} ret)"
        rec = RLRunRecord(gen_idx, axis, "ok", promoted, res, self.usage.cost_usd - cost0, note)
        self._save_run(rec, cand_code)
        return rec
