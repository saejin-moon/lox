"""Persistent multi-core episode evaluator with full exception capture."""

from __future__ import annotations

import traceback
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from typing import Any

from ox.env import NetHackEnv
from ox.types import EpisodeRecord, PolicyBundle, pack_offsets

_WORKER_ENV: NetHackEnv | None = None
_WORKER_ROLE: str = ""


def _get_env(role: str, max_steps: int) -> NetHackEnv:
    global _WORKER_ENV, _WORKER_ROLE
    if _WORKER_ENV is None or _WORKER_ROLE != role:
        if _WORKER_ENV is not None:
            _WORKER_ENV.close()
        _WORKER_ENV = NetHackEnv(role=role, max_steps=max_steps)
        _WORKER_ROLE = role
    _WORKER_ENV.max_steps = max_steps
    return _WORKER_ENV


def _run_episode_task(task: dict[str, Any]) -> EpisodeRecord:
    from ox.sandbox import compile_policy

    run_id = str(task["run_id"])
    seed = int(task["seed"])
    role = str(task["role"])
    max_steps = int(task["max_steps"])
    store_replay = bool(task["store_replay"])
    bundle = PolicyBundle(policy_code=str(task["policy_code"]), skills=dict(task["skills"]))
    p_hash = bundle.policy_hash

    env = _get_env(role, max_steps)
    obs = env.reset(seed)

    max_depth = float(obs.depth)
    max_score = float(obs.score)
    max_xp = int(obs.xp_level)
    dnums: set[int] = {int(obs.dungeon_num)}
    act_hist: Counter[str] = Counter()
    recent_acts: list[str] = []
    collapse_step: int | None = None
    terminal_reason = "horizon"
    death_cause = ""
    exc_msg = ""

    try:
        pol = compile_policy(bundle)
        while not env.done:
            act = pol.step(obs)
            obs, done, info = env.step(act)
            a_nm = str(info.get("action_name", "WAIT"))
            act_hist[a_nm] += 1
            recent_acts.append(a_nm)
            if len(recent_acts) > 40:
                recent_acts.pop(0)
            if collapse_step is None and len(recent_acts) == 40:
                if len(set(recent_acts)) <= 2:
                    collapse_step = env.step_count

            if obs.depth > max_depth:
                max_depth = float(obs.depth)
            if obs.score > max_score:
                max_score = float(obs.score)
            if obs.xp_level > max_xp:
                max_xp = int(obs.xp_level)
            dnums.add(int(obs.dungeon_num))

            if done:
                if info.get("stalled_zero_turn"):
                    terminal_reason = "zero_turn_stall"
                elif info.get("truncated"):
                    terminal_reason = "horizon"
                else:
                    terminal_reason = "death"
                    death_cause = str(info.get("death_cause") or "")
                break
    except Exception as exc:
        terminal_reason = "exception"
        tb_lines = [ln.strip() for ln in traceback.format_exc().splitlines() if ln.strip()]
        loc = tb_lines[-2] if len(tb_lines) >= 2 else ""
        exc_msg = f"{type(exc).__name__}: {exc} | {loc}"[:500]

    end_state: dict[str, Any] = {
        "depth": int(obs.depth),
        "dlevel": int(obs.dlevel),
        "dungeon_num": int(obs.dungeon_num),
        "hp": int(obs.hp),
        "max_hp": int(obs.max_hp),
        "ac": int(obs.ac),
        "xp_level": int(obs.xp_level),
        "score": int(obs.score),
        "gold": int(obs.gold),
        "hunger_state": int(obs.hunger_state),
        "encumbrance": int(obs.encumbrance),
        "condition_mask": int(obs.condition_mask),
        "death_cause": death_cause,
        "terminal_message": exc_msg[:240] if exc_msg else str(obs.message)[:240],
    }

    return EpisodeRecord(
        run_id=run_id,
        policy_hash=p_hash,
        seed=seed,
        depth=max_depth,
        score=max_score,
        xp_level=max_xp,
        dungeons_seen=len(dnums),
        steps=int(env.step_count),
        turns=int(obs.turn),
        terminal_reason=terminal_reason,
        end_state=end_state,
        action_hist=dict(act_hist),
        exception_msg=exc_msg,
        collapse_step=collapse_step,
        action_bytes=bytes(env.action_bytes) if store_replay else b"",
        step_offsets=pack_offsets(env.step_offsets) if store_replay else b"",
    )


class EvalPool:
    """Multi-core persistent NetHack evaluation pool (workers=1 runs inline for easy debugging)."""

    def __init__(
        self,
        *,
        workers: int = 4,
        role: str = "val-hum-law-fem",
        max_steps: int = 10_000,
    ) -> None:
        self.workers = max(1, int(workers))
        self.role = str(role)
        self.max_steps = max(1, int(max_steps))
        self._pool: ProcessPoolExecutor | None = (
            ProcessPoolExecutor(max_workers=self.workers) if self.workers > 1 else None
        )

    def close(self) -> None:
        if self._pool is not None:
            self._pool.shutdown(wait=True)
            self._pool = None

    def evaluate(
        self,
        bundle: PolicyBundle,
        seeds: list[int],
        *,
        cohort_id: str,
        store_replay: bool = False,
        max_steps: int | None = None,
    ) -> list[EpisodeRecord]:
        if not seeds:
            return []
        eff_steps = int(max_steps) if max_steps is not None else self.max_steps
        p_hash = bundle.policy_hash
        tasks = [
            {
                "run_id": f"{cohort_id}_{p_hash[:6]}_{int(s)}",
                "seed": int(s),
                "role": self.role,
                "max_steps": eff_steps,
                "store_replay": bool(store_replay),
                "policy_code": bundle.policy_code,
                "skills": dict(bundle.skills),
            }
            for s in seeds
        ]
        if self._pool is None:
            return [_run_episode_task(t) for t in tasks]
        return list(self._pool.map(_run_episode_task, tasks))
