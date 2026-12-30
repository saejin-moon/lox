"""Multi-core NLE evaluation pool collecting Option telemetry & frontier Snapshots."""

from __future__ import annotations

import hashlib
import multiprocessing as mp
import traceback
from collections import Counter
from multiprocessing.pool import Pool as MPPool
from typing import Any

from ox.env import NetHackEnv
from ox.sandbox import compile_policy
from ox.types import EpisodeRecord, PolicyBundle, SnapshotRecord, pack_offsets


def _run_episode_worker(
    args: tuple[str, dict[str, str], dict[str, float | int], int, str, int, str, int, bool, bool],
) -> tuple[EpisodeRecord, list[SnapshotRecord]]:
    policy_code, skills, params, seed, role, max_steps, cohort_id, generation, store_replay, capture_snaps = args
    bundle = PolicyBundle(policy_code=policy_code, skills=skills, params=params)
    ph = bundle.policy_hash
    run_id = f"{cohort_id}_{ph[:6]}_{seed}"

    env: NetHackEnv | None = None
    act_hist: Counter[str] = Counter()
    dungeons_seen: set[int] = set()
    max_depth = 1
    end_state: dict[str, Any] = {}
    exc_msg = ""
    term_reason = "horizon"
    death_cause = ""
    snaps: list[SnapshotRecord] = []
    captured_reasons: set[str] = set()
    skill_stats: dict[str, dict[str, Any]] = {}
    osc_count = 0

    try:
        runner = compile_policy(bundle)
        env = NetHackEnv(role=role, max_steps=max_steps)
        obs = env.reset(seed=int(seed))
        dungeons_seen.add(int(obs.dungeon_num))
        max_depth = max(max_depth, int(obs.depth))
        prev_lvl = (int(obs.dungeon_num), int(obs.dlevel))

        def _maybe_snap(reason: str, step_idx: int, hp_f: float) -> None:
            if not capture_snaps or len(snaps) >= 4 or reason in captured_reasons:
                return
            assert env is not None
            captured_reasons.add(reason)
            sid_raw = f"{ph[:6]}:{seed}:{step_idx}:{reason}"
            sid = "sn_" + hashlib.blake2b(sid_raw.encode("utf-8"), digest_size=5).hexdigest()
            snaps.append(
                SnapshotRecord(
                    snap_id=sid,
                    policy_hash=ph,
                    generation=int(generation),
                    seed=int(seed),
                    step=int(step_idx),
                    dnum=int(obs.dungeon_num),
                    dlevel=int(obs.dlevel),
                    depth=float(obs.depth),
                    hp_frac=round(hp_f, 3),
                    hunger_state=int(obs.hunger_state),
                    reason=reason,
                    action_bytes=bytes(env.action_bytes),
                    step_offsets=pack_offsets(list(env.step_offsets)),
                )
            )

        for _ in range(int(max_steps)):
            act = runner.step(obs)
            obs, done, info = env.step(act)
            act_name = str(info.get("action_name") or "OTHER")
            act_hist[act_name] += 1
            dungeons_seen.add(int(obs.dungeon_num))
            max_depth = max(max_depth, int(obs.depth))
            hp_f = float(obs.hp) / float(max(1, obs.max_hp))
            cur_lvl = (int(obs.dungeon_num), int(obs.dlevel))

            if capture_snaps:
                if cur_lvl != prev_lvl:
                    _maybe_snap(f"lvl_{cur_lvl[0]}_{cur_lvl[1]}", env.step_count, hp_f)
                elif hp_f <= 0.35 and hp_f > 0.0:
                    _maybe_snap("low_hp", env.step_count, hp_f)
                elif obs.hunger_state >= 4 and obs.hp > 0:
                    _maybe_snap("fainting", env.step_count, hp_f)
                elif runner.osc_count >= 5:
                    _maybe_snap("oscillation", env.step_count, hp_f)
            prev_lvl = cur_lvl

            if done:
                dc = str(info.get("death_cause") or "")
                if dc:
                    death_cause = dc
                if info.get("stalled_zero_turn"):
                    term_reason = "zero_turn_stall"
                    if capture_snaps:
                        _maybe_snap("stall", max(0, env.step_count - 15), hp_f)
                elif info.get("truncated"):
                    term_reason = "horizon"
                else:
                    term_reason = "death"
                    if capture_snaps and env.step_count > 10:
                        _maybe_snap("near_death", max(0, env.step_count - 12), hp_f)
                break

        skill_stats = runner.skill_stats_dict()
        osc_count = int(runner.osc_count)
        end_state = {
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
            "terminal_message": str(obs.message)[:160],
        }
        raw_bytes = bytes(env.action_bytes) if store_replay else b""
        raw_offsets = pack_offsets(list(env.step_offsets)) if store_replay else b""
        ep = EpisodeRecord(
            run_id=run_id,
            policy_hash=ph,
            seed=int(seed),
            depth=float(max_depth),
            score=float(obs.score),
            xp_level=int(obs.xp_level),
            dungeons_seen=len(dungeons_seen),
            steps=int(env.step_count),
            turns=int(obs.turn),
            terminal_reason=term_reason,
            end_state=end_state,
            action_hist=dict(act_hist),
            skill_stats=skill_stats,
            osc_count=osc_count,
            exception_msg="",
            action_bytes=raw_bytes,
            step_offsets=raw_offsets,
        )
        return ep, snaps
    except Exception as exc:
        tb_lines = [ln.strip() for ln in traceback.format_exc().splitlines() if ln.strip()]
        loc = tb_lines[-2] if len(tb_lines) >= 2 else ""
        exc_msg = f"{type(exc).__name__}: {exc} | {loc}"
        steps_so_far = int(env.step_count) if env is not None else 0
        ep = EpisodeRecord(
            run_id=run_id,
            policy_hash=ph,
            seed=int(seed),
            depth=float(max_depth),
            score=0.0,
            xp_level=1,
            dungeons_seen=len(dungeons_seen) or 1,
            steps=steps_so_far,
            turns=0,
            terminal_reason="exception",
            end_state={"exception_msg": exc_msg[:300]},
            action_hist=dict(act_hist),
            skill_stats=skill_stats,
            osc_count=osc_count,
            exception_msg=exc_msg,
        )
        return ep, []
    finally:
        if env is not None:
            env.close()


class EvalPool:
    """Reusable process pool for deterministic parallel NLE evaluations."""

    def __init__(
        self,
        *,
        workers: int = 4,
        role: str = "val-hum-law-fem",
        max_steps: int = 6_000,
        batch_timeout_secs: float = 240.0,
    ) -> None:
        self.workers = max(1, int(workers))
        self.role = role
        self.max_steps = int(max_steps)
        self.batch_timeout_secs = float(batch_timeout_secs)
        self._pool: MPPool | None = None

    def _ensure_pool(self) -> MPPool | None:
        if self.workers <= 1:
            return None
        if self._pool is None:
            ctx = mp.get_context("spawn")
            self._pool = ctx.Pool(processes=self.workers)
        return self._pool

    def evaluate(
        self,
        bundle: PolicyBundle,
        seeds: list[int],
        *,
        cohort_id: str,
        generation: int = 0,
        store_replay: bool = False,
        max_steps: int | None = None,
        capture_snapshots: bool = False,
    ) -> tuple[list[EpisodeRecord], list[SnapshotRecord]]:
        ms = int(max_steps) if max_steps is not None else self.max_steps
        tasks = [
            (
                bundle.policy_code,
                bundle.skills,
                bundle.params,
                int(s),
                self.role,
                ms,
                cohort_id,
                int(generation),
                bool(store_replay),
                bool(capture_snapshots),
            )
            for s in seeds
        ]
        pool = self._ensure_pool()
        if pool is None:
            raw_out = [_run_episode_worker(t) for t in tasks]
        else:
            timeout_s = max(30.0, self.batch_timeout_secs) if self.batch_timeout_secs > 0 else None
            try:
                raw_out = pool.map_async(_run_episode_worker, tasks, chunksize=1).get(timeout=timeout_s)
            except mp.TimeoutError as exc:
                self._terminate_pool()
                raise TimeoutError(
                    f"EvalPool timed out after {timeout_s:.0f}s on cohort={cohort_id} (n={len(tasks)}, max_steps={ms})."
                ) from exc
        eps: list[EpisodeRecord] = []
        snaps: list[SnapshotRecord] = []
        for ep, s_list in raw_out:
            eps.append(ep)
            snaps.extend(s_list)
        return eps, snaps

    def _terminate_pool(self) -> None:
        if self._pool is not None:
            try:
                self._pool.terminate()
                self._pool.join()
            finally:
                self._pool = None

    def close(self) -> None:
        if self._pool is not None:
            self._pool.close()
            self._pool.join()
            self._pool = None
