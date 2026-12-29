"""Domain-agnostic Option / Utility Scheduler + typed PARAMS runtime for OX v2.

Contains ZERO game heuristics:
- Policies expose `OPTIONS` (list of Option instances implementing `name`, `can_run`,
  `score`, `step`, optional `done`) and optional `PARAMS` (declarative numeric schema
  `{name: (default, lo, hi)}` tuned automatically by the 0-token Tuner).
- Backward-compatible with simple `class Policy: def step(self, obs)` wrappers.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Any, Protocol

from ox.actions import Action
from ox.types import EventDelta, SkillStats


@dataclass(frozen=True)
class ParamSpec:
    """Declarative numeric parameter specification `(default, lo, hi, is_int)`."""

    name: str
    default: float | int
    lo: float
    hi: float
    is_int: bool = False

    def clamp(self, val: float | int) -> float | int:
        fv = max(self.lo, min(self.hi, float(val)))
        return int(round(fv)) if self.is_int else float(fv)


def parse_param_specs(raw: Any) -> dict[str, ParamSpec]:
    """Parses module-level `PARAMS = {name: (default, lo, hi)}` cleanly."""
    out: dict[str, ParamSpec] = {}
    if not isinstance(raw, dict):
        return out
    for k, v in raw.items():
        if not isinstance(k, str) or not k.strip():
            continue
        if isinstance(v, (tuple, list)) and len(v) == 3:
            dflt, lo, hi = v
            if any(isinstance(x, bool) or not isinstance(x, (int, float)) for x in (dflt, lo, hi)):
                continue
            f_lo, f_hi = float(lo), float(hi)
            if f_lo > f_hi:
                f_lo, f_hi = f_hi, f_lo
            is_int = isinstance(dflt, int) and isinstance(lo, int) and isinstance(hi, int)
            spec = ParamSpec(name=k, default=int(dflt) if is_int else float(dflt), lo=f_lo, hi=f_hi, is_int=is_int)
            out[k] = ParamSpec(name=k, default=spec.clamp(dflt), lo=f_lo, hi=f_hi, is_int=is_int)
        elif isinstance(v, (int, float)) and not isinstance(v, bool):
            is_int = isinstance(v, int)
            fv = float(v)
            lo = min(0.0, fv * 0.5) if fv >= 0 else fv * 2.0
            hi = max(1.0, fv * 2.0) if fv >= 0 else fv * 0.5
            out[k] = ParamSpec(name=k, default=int(v) if is_int else fv, lo=lo, hi=hi, is_int=is_int)
    return out


def resolve_params(
    specs: dict[str, ParamSpec],
    overrides: dict[str, float | int] | None = None,
) -> dict[str, float | int]:
    """Returns validated, clamped parameter dict combining declared defaults and overrides."""
    merged: dict[str, float | int] = {k: sp.default for k, sp in specs.items()}
    if overrides:
        for k, v in overrides.items():
            if k in specs and isinstance(v, (int, float)) and not isinstance(v, bool):
                merged[k] = specs[k].clamp(v)
    return merged


class Option(Protocol):
    """Composable policy option contract managed by `OptionScheduler`."""

    name: str

    def can_run(self, obs: Any, mem: Any) -> bool: ...
    def score(self, obs: Any, mem: Any) -> float: ...
    def step(self, obs: Any, mem: Any) -> Any: ...


class OptionScheduler:
    """Utility-scored Option scheduler with automatic per-Option telemetry & oscillation tracking."""

    def __init__(
        self,
        options: list[Any],
        *,
        params: dict[str, float | int] | None = None,
        commitment_bonus: float = 0.05,
        fallback_action: Any = Action.WAIT,
    ) -> None:
        self.options = list(options)
        self.params: dict[str, float | int] = dict(params or {})
        self.commitment_bonus = float(commitment_bonus)
        self.fallback_action = fallback_action
        self.active_name: str | None = None
        self.stats: dict[str, SkillStats] = {}
        self.osc_count: int = 0
        self._pos_hist: deque[tuple[int, int, int, int]] = deque(maxlen=6)
        self._last_opt: str | None = None
        self._last_lvl: tuple[int, int] | None = None

    def _stat(self, name: str) -> SkillStats:
        st = self.stats.get(name)
        if st is None:
            st = SkillStats(name=name)
            self.stats[name] = st
        return st

    def _record_prev_outcome(self, obs: Any) -> None:
        delta: EventDelta | None = getattr(obs, "delta", None)
        if self._last_opt is None or delta is None:
            return
        st = self._stat(self._last_opt)
        st.sum_turn_delta += int(delta.turn_delta)
        st.sum_hp_delta += int(delta.hp_delta)
        if delta.pos_delta != (0, 0):
            st.pos_moves += 1
        elif delta.turn_delta == 0 and delta.prompt_type == "none":
            st.zero_turn_stalls += 1

        # Detect 2-cycle oscillation (A -> B -> A -> B on same floor)
        lvl = (int(obs.dungeon_num), int(obs.dlevel))
        cur_key = (lvl[0], lvl[1], int(obs.y), int(obs.x))
        if self._last_lvl is not None and lvl != self._last_lvl:
            self._pos_hist.clear()
        self._last_lvl = lvl
        self._pos_hist.append(cur_key)
        if len(self._pos_hist) >= 4:
            p0, p1, p2, p3 = self._pos_hist[-4], self._pos_hist[-3], self._pos_hist[-2], self._pos_hist[-1]
            if p0 == p2 and p1 == p3 and p0 != p1:
                self.osc_count += 1
                st.oscillations += 1

    def step(self, obs: Any) -> Any:
        # Inject runtime params onto both obs and mem cleanly (zero global state).
        mem = getattr(obs, "mem", None)
        obs.params = self.params
        if mem is not None:
            mem.params = self.params

        self._record_prev_outcome(obs)

        # Notify Options cleanly when transitioning floors so per-floor state never goes stale.
        delta: EventDelta | None = getattr(obs, "delta", None)
        if delta is not None and delta.level_changed:
            self.active_name = None
            for opt in self.options:
                reset_fn = getattr(opt, "on_level_change", None)
                if callable(reset_fn):
                    reset_fn(obs, mem)

        if not self.options:
            self._last_opt = "fallback"
            self._stat("fallback").activations += 1
            return self.fallback_action

        best_opt: Any = None
        best_score = float("-inf")
        for opt in self.options:
            name = str(getattr(opt, "name", type(opt).__name__))
            if not bool(opt.can_run(obs, mem)):
                continue
            sc = float(opt.score(obs, mem))
            if name == self.active_name:
                done_fn = getattr(opt, "done", None)
                is_done = bool(done_fn(obs, mem)) if callable(done_fn) else False
                if not is_done:
                    sc += self.commitment_bonus
            if sc > best_score:
                best_score = sc
                best_opt = opt

        if best_opt is None:
            self.active_name = None
            self._last_opt = "fallback"
            self._stat("fallback").activations += 1
            return self.fallback_action

        chosen_name = str(getattr(best_opt, "name", type(best_opt).__name__))
        if self.active_name is not None and chosen_name != self.active_name:
            self._stat(self.active_name).overrides += 1
        self.active_name = chosen_name
        self._last_opt = chosen_name
        self._stat(chosen_name).activations += 1
        return best_opt.step(obs, mem)

    def skill_stats_dict(self) -> dict[str, dict[str, Any]]:
        return {k: v.to_dict() for k, v in sorted(self.stats.items())}


class LegacyPolicyAdapter:
    """Wraps a plain `class Policy: def step(self, obs)` so telemetry & params still work."""

    def __init__(self, policy: Any, *, params: dict[str, float | int] | None = None) -> None:
        self.policy = policy
        self.params: dict[str, float | int] = dict(params or {})
        self.osc_count: int = 0
        self._stat = SkillStats(name="policy")
        self._pos_hist: deque[tuple[int, int, int, int]] = deque(maxlen=6)
        self._last_lvl: tuple[int, int] | None = None
        self._started = False

    def step(self, obs: Any) -> Any:
        mem = getattr(obs, "mem", None)
        obs.params = self.params
        if mem is not None:
            mem.params = self.params
        if self._started:
            delta: EventDelta | None = getattr(obs, "delta", None)
            if delta is not None:
                self._stat.sum_turn_delta += int(delta.turn_delta)
                self._stat.sum_hp_delta += int(delta.hp_delta)
                if delta.pos_delta != (0, 0):
                    self._stat.pos_moves += 1
                elif delta.turn_delta == 0 and delta.prompt_type == "none":
                    self._stat.zero_turn_stalls += 1
            lvl = (int(obs.dungeon_num), int(obs.dlevel))
            cur = (lvl[0], lvl[1], int(obs.y), int(obs.x))
            if self._last_lvl is not None and lvl != self._last_lvl:
                self._pos_hist.clear()
            self._last_lvl = lvl
            self._pos_hist.append(cur)
            if len(self._pos_hist) >= 4:
                p0, p1, p2, p3 = self._pos_hist[-4], self._pos_hist[-3], self._pos_hist[-2], self._pos_hist[-1]
                if p0 == p2 and p1 == p3 and p0 != p1:
                    self.osc_count += 1
                    self._stat.oscillations += 1
        self._started = True
        self._stat.activations += 1
        return self.policy.step(obs)

    def skill_stats_dict(self) -> dict[str, dict[str, Any]]:
        return {"policy": self._stat.to_dict()}
