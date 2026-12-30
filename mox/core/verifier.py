"""0-rollout PoE-World prediction-error verifier & Macro-Action reliability grader."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from mox.core.sandbox import CompiledModule, compile_sandboxed


@dataclass(frozen=True)
class CompiledExpert:
    name: str
    claims: tuple[str, ...]
    code: str
    predict_fn: Any
    heldout_mae: float = 0.0
    baseline_mae: float = 0.0
    event_f1: float = 0.0


@dataclass(frozen=True)
class ExpertReport:
    ok: bool
    name: str
    claims: tuple[str, ...]
    n_eval: int
    baseline_mae: float
    expert_mae: float
    mae_gain: float
    per_field_gain: dict[str, float]
    nonzero_precision: float
    nonzero_recall: float
    nonzero_f1: float
    exceptions: int
    error_msg: str = ""
    top_misses: list[dict[str, Any]] = field(default_factory=list)

    def to_markdown(self) -> str:
        if not self.ok:
            return f"Expert `{self.name}` INVALID: {self.error_msg}"
        pf = ", ".join(f"{k}:{v:+.4f}" for k, v in sorted(self.per_field_gain.items(), key=lambda kv: -kv[1])[:8])
        return (
            f"Expert `{self.name}` claims={list(self.claims)} n={self.n_eval} | "
            f"MAE: {self.baseline_mae:.4f} -> {self.expert_mae:.4f} (gain={self.mae_gain:+.4f}) | "
            f"event F1={self.nonzero_f1:.3f} (P={self.nonzero_precision:.2f}, R={self.nonzero_recall:.2f}) | "
            f"exc={self.exceptions} | per_field_gain=[{pf}]"
        )


def load_expert(code: str, *, valid_fields: tuple[str, ...]) -> tuple[CompiledExpert | None, list[str]]:
    mod, errs = compile_sandboxed(code, name="expert")
    if mod is None:
        return None, errs
    return _expert_from_module(mod, valid_fields=valid_fields)


def _expert_from_module(mod: CompiledModule, *, valid_fields: tuple[str, ...]) -> tuple[CompiledExpert | None, list[str]]:
    ns = mod.namespace
    ename = str(ns.get("EXPERT_NAME") or "").strip()
    if not ename:
        return None, ["Missing non-empty `EXPERT_NAME` string."]
    claims_raw = ns.get("CLAIMS")
    if not isinstance(claims_raw, (tuple, list)) or not claims_raw:
        return None, ["Missing non-empty `CLAIMS = ('field1', ...)` tuple."]
    valid_set = set(valid_fields)
    claims = tuple(str(c) for c in claims_raw if str(c) in valid_set)
    if not claims:
        return None, [f"None of CLAIMS={claims_raw!r} match valid schema fields."]
    pred_fn = ns.get("predict")
    if not callable(pred_fn):
        return None, ["Missing callable `predict(state: dict[str, float], action: int) -> tuple[dict[str, float], float]`."]
    return CompiledExpert(name=ename, claims=claims, code=mod.code, predict_fn=pred_fn), []


def _state_dict(row: np.ndarray, fields: tuple[str, ...]) -> dict[str, float]:
    return {fields[i]: float(row[i]) for i in range(len(fields))}


def evaluate_expert(
    expert: CompiledExpert,
    *,
    states: np.ndarray,
    next_states: np.ndarray,
    actions: np.ndarray,
    fields: tuple[str, ...],
    max_misses: int = 6,
) -> ExpertReport:
    """Grades a single PoE Expert in milliseconds on held-out real transitions."""
    field_idx = {f: i for i, f in enumerate(fields)}
    claim_idxs = [field_idx[c] for c in expert.claims]
    n = int(states.shape[0])
    if n == 0:
        return ExpertReport(True, expert.name, expert.claims, 0, 0.0, 0.0, 0.0, {}, 0.0, 0.0, 0.0, 0)

    actual = next_states[:, claim_idxs] - states[:, claim_idxs]
    pred = np.zeros_like(actual, dtype=np.float32)
    confs = np.zeros((n,), dtype=np.float32)
    excs = 0
    first_exc = ""

    for i in range(n):
        sd = _state_dict(states[i], fields)
        try:
            out = expert.predict_fn(sd, int(actions[i]))
            if isinstance(out, tuple) and len(out) == 2:
                d_pred, conf = out
            elif isinstance(out, dict):
                d_pred, conf = out, 1.0
            else:
                raise TypeError("predict must return (delta_dict, confidence) or delta_dict")
            cf = max(0.0, min(1.0, float(conf)))
            confs[i] = cf
            if isinstance(d_pred, dict):
                for j, cname in enumerate(expert.claims):
                    if cname in d_pred:
                        pred[i, j] = float(d_pred[cname]) * cf
        except Exception as exc:
            excs += 1
            if not first_exc:
                first_exc = f"{type(exc).__name__}: {exc}"

    if excs > max(2, int(0.05 * n)):
        return ExpertReport(
            False, expert.name, expert.claims, n, 0.0, 0.0, 0.0, {}, 0.0, 0.0, 0.0, excs,
            error_msg=f"Too many exceptions ({excs}/{n}): {first_exc}",
        )

    base_err = np.abs(actual)
    exp_err = np.abs(pred - actual)
    base_mae = float(base_err.mean())
    exp_mae = float(exp_err.mean())
    per_field = {
        c: float(base_err[:, j].mean() - exp_err[:, j].mean())
        for j, c in enumerate(expert.claims)
    }

    # Sparse non-zero event detection quality
    act_nz = np.abs(actual) > 1e-3
    pred_nz = np.abs(pred) > 0.25
    tp = int((act_nz & pred_nz).sum())
    fp = int((~act_nz & pred_nz).sum())
    fn = int((act_nz & ~pred_nz).sum())
    prec = float(tp) / float(tp + fp) if (tp + fp) > 0 else 0.0
    rec = float(tp) / float(tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0

    # Collect worst misses for surprise-driven refinement
    row_err = exp_err.sum(axis=-1)
    top_idx = np.argsort(-row_err)[: max(1, int(max_misses))]
    misses: list[dict[str, Any]] = []
    for idx in top_idx.tolist():
        if row_err[idx] <= 1e-4:
            continue
        misses.append(
            {
                "action": int(actions[idx]),
                "err": round(float(row_err[idx]), 3),
                "actual_delta": {c: round(float(actual[idx, j]), 2) for j, c in enumerate(expert.claims) if abs(actual[idx, j]) > 1e-3},
                "pred_delta": {c: round(float(pred[idx, j]), 2) for j, c in enumerate(expert.claims) if abs(pred[idx, j]) > 1e-3},
            }
        )

    return ExpertReport(
        ok=True,
        name=expert.name,
        claims=expert.claims,
        n_eval=n,
        baseline_mae=base_mae,
        expert_mae=exp_mae,
        mae_gain=base_mae - exp_mae,
        per_field_gain=per_field,
        nonzero_precision=prec,
        nonzero_recall=rec,
        nonzero_f1=f1,
        exceptions=excs,
        top_misses=misses,
    )


def poe_predict_delta(
    experts: list[CompiledExpert],
    state: dict[str, float],
    action: int,
) -> tuple[dict[str, float], float]:
    """Combines independent PoE Experts via confidence-weighted average per claimed field."""
    sums: dict[str, float] = {}
    weights: dict[str, float] = {}
    confs: list[float] = []
    for exp in experts:
        try:
            out = exp.predict_fn(state, int(action))
            if isinstance(out, tuple) and len(out) == 2:
                d_pred, conf = out
            elif isinstance(out, dict):
                d_pred, conf = out, 1.0
            else:
                continue
            cf = max(0.0, min(1.0, float(conf)))
            if cf <= 1e-6 or not isinstance(d_pred, dict):
                continue
            confs.append(cf)
            for k in exp.claims:
                if k in d_pred:
                    sums[k] = sums.get(k, 0.0) + float(d_pred[k]) * cf
                    weights[k] = weights.get(k, 0.0) + cf
        except Exception:
            continue
    merged = {k: sums[k] / weights[k] for k in sums if weights[k] > 1e-6}
    uncertainty = 1.0 - (sum(confs) / len(confs)) if confs else 1.0
    return merged, float(max(0.0, min(1.0, uncertainty)))


def compute_bank_surprise(
    experts: list[CompiledExpert],
    *,
    states: np.ndarray,
    next_states: np.ndarray,
    actions: np.ndarray,
    fields: tuple[str, ...],
    focus_fields: tuple[str, ...] | None = None,
) -> tuple[np.ndarray, dict[str, float]]:
    """Computes per-transition total absolute prediction error + per-field MAE for the full Expert bank."""
    n = int(states.shape[0])
    fidx = {f: i for i, f in enumerate(fields)}
    targets = focus_fields if focus_fields else fields
    t_idxs = [fidx[f] for f in targets if f in fidx]
    if n == 0 or not t_idxs:
        return np.zeros((n,), dtype=np.float32), {}

    actual = next_states - states
    err_mat = np.zeros((n, len(t_idxs)), dtype=np.float32)
    for i in range(n):
        sd = _state_dict(states[i], fields)
        d_pred, _ = poe_predict_delta(experts, sd, int(actions[i])) if experts else ({}, 1.0)
        for j, fi in enumerate(t_idxs):
            fname = fields[fi]
            err_mat[i, j] = abs(float(d_pred.get(fname, 0.0)) - float(actual[i, fi]))
    per_field_mae = {fields[fi]: float(err_mat[:, j].mean()) for j, fi in enumerate(t_idxs)}
    return err_mat.sum(axis=-1), per_field_mae


@dataclass(frozen=True)
class CompiledMacro:
    name: str
    code: str
    can_run_fn: Any
    step_fn: Any


def load_macro(code: str) -> tuple[CompiledMacro | None, list[str]]:
    mod, errs = compile_sandboxed(code, name="macro")
    if mod is None:
        return None, errs
    ns = mod.namespace
    mname = str(ns.get("MACRO_NAME") or "").strip()
    if not mname:
        return None, ["Missing non-empty `MACRO_NAME` string."]
    can_run = ns.get("can_run")
    step_fn = ns.get("step")
    if not callable(can_run) or not callable(step_fn):
        return None, ["Macro must define callable `can_run(obs, view, mobs)` and `step(obs, view, mobs)`."]
    return CompiledMacro(name=mname, code=code, can_run_fn=can_run, step_fn=step_fn), []


def load_value_fn(code: str) -> tuple[Any | None, list[str]]:
    mod, errs = compile_sandboxed(code, name="value")
    if mod is None:
        return None, errs
    vfn = mod.namespace.get("value")
    if not callable(vfn):
        return None, ["Value module must define callable `value(state: dict[str, float]) -> float`."]
    return vfn, []
