"""Domain-agnostic MPC Beam Search planner over PoE Experts + Macro-Actions + Value."""

from __future__ import annotations

from typing import Any

import numpy as np

from mox.core.verifier import CompiledExpert, CompiledMacro, poe_predict_delta


class CausalPlanner:
    """Selects actions via lookahead planning over synthesized PoE Experts + Value + optional curiosity.

    Contains ZERO game rules or heuristics — operates solely on abstract scalar dicts and action IDs.
    """

    def __init__(
        self,
        *,
        num_actions: int,
        fields: tuple[str, ...],
        experts: list[CompiledExpert],
        value_fn: Any,
        macros: list[CompiledMacro] | None = None,
        empirical_deltas: np.ndarray | None = None,
        horizon: int = 2,
        beam_width: int = 6,
        curiosity_weight: float = 0.05,
        gamma: float = 0.95,
    ) -> None:
        self.num_actions = max(1, int(num_actions))
        self.fields = fields
        self.experts = list(experts)
        self.value_fn = value_fn
        self.macros = list(macros or [])
        self.empirical_deltas = empirical_deltas  # optional (num_actions, F) mean real delta fallback
        self.horizon = max(1, min(5, int(horizon)))
        self.beam_width = max(1, min(32, int(beam_width)))
        self.curiosity_weight = float(curiosity_weight)
        self.gamma = float(gamma)

    def _safe_value(self, state: dict[str, float]) -> float:
        try:
            v = float(self.value_fn(state))
            return v if np.isfinite(v) else -1e6
        except Exception:
            return -1e6

    def _apply_model(self, state: dict[str, float], action: int) -> tuple[dict[str, float], float]:
        delta, unc = poe_predict_delta(self.experts, state, action) if self.experts else ({}, 1.0)
        emp = self.empirical_deltas
        if emp is None and not delta:
            return state, unc
        nxt = dict(state)
        if emp is not None and 0 <= action < int(emp.shape[0]):
            row = emp[action]
            fields = self.fields
            for j in range(len(fields)):
                fn = fields[j]
                if fn not in delta:
                    dv = float(row[j])
                    if abs(dv) > 1e-4:
                        nxt[fn] = nxt.get(fn, 0.0) + dv
        for k, dv in delta.items():
            nxt[k] = nxt.get(k, 0.0) + dv
        return nxt, unc

    def _candidate_actions(self, state: dict[str, float], view: np.ndarray, mobs: np.ndarray) -> list[int]:
        if not self.macros:
            return list(range(self.num_actions))
        picks: list[int] = []
        seen: set[int] = set()
        for m in self.macros:
            try:
                if bool(m.can_run_fn(state, view, mobs)):
                    a = int(m.step_fn(state, view, mobs))
                    if 0 <= a < self.num_actions and a not in seen:
                        seen.add(a)
                        picks.append(a)
            except Exception:
                continue
        if not picks:
            return list(range(self.num_actions))
        return picks

    def plan_one(self, state: dict[str, float], view: np.ndarray, mobs: np.ndarray) -> int:
        cand_acts = self._candidate_actions(state, view, mobs)
        if len(cand_acts) == 1:
            return cand_acts[0]
        if not self.experts and self.empirical_deltas is None:
            return cand_acts[0]

        # Beam entries: (score, first_action, cur_state)
        beam: list[tuple[float, int, dict[str, float]]] = []
        base_v = self._safe_value(state)
        for a in cand_acts:
            nxt, unc = self._apply_model(state, a)
            sc = (self._safe_value(nxt) - base_v) + self.curiosity_weight * unc
            beam.append((sc, a, nxt))
        beam.sort(key=lambda x: x[0], reverse=True)
        beam = beam[: self.beam_width]

        for depth in range(1, self.horizon):
            discount = self.gamma ** depth
            nxt_beam: list[tuple[float, int, dict[str, float]]] = []
            for sc_prev, first_a, cur_s in beam:
                for a in cand_acts:
                    nxt, unc = self._apply_model(cur_s, a)
                    step_gain = (self._safe_value(nxt) - self._safe_value(cur_s)) + self.curiosity_weight * unc
                    nxt_beam.append((sc_prev + discount * step_gain, first_a, nxt))
            nxt_beam.sort(key=lambda x: x[0], reverse=True)
            beam = nxt_beam[: self.beam_width]

        return int(beam[0][1])

    def step_batch(self, states: np.ndarray, views: np.ndarray, mobs: np.ndarray) -> np.ndarray:
        n = int(states.shape[0])
        out = np.zeros((n,), dtype=np.int32)
        f = self.fields
        nf = len(f)
        for i in range(n):
            sd = {f[j]: float(states[i, j]) for j in range(nf)}
            out[i] = self.plan_one(sd, views[i], mobs[i])
        return out
