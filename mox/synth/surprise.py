"""0-token causal surprise analyzer: clusters real prediction-error transitions for synthesis."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Any

import numpy as np

from mox.env.protocol import ObsSchema


@dataclass(frozen=True)
class SurpriseCluster:
    field_name: str
    action_id: int
    action_name: str
    count: int
    mean_err: float
    examples: list[dict[str, Any]]

    def to_markdown(self) -> str:
        lines = [
            f"### Target Surprise Cluster: field=`{self.field_name}` on action=`{self.action_id} ({self.action_name})` "
            f"(n={self.count}, mean_abs_err={self.mean_err:.3f})"
        ]
        for i, ex in enumerate(self.examples, 1):
            st_s = ", ".join(f"{k}={v}" for k, v in ex["state"].items())
            dl_s = ", ".join(f"{k}:{v:+.1f}" for k, v in ex["actual_delta"].items())
            lines.append(f"  {i}. act=`{ex['action']}({ex['action_name']})` r={ex['reward']:+.2f} | state=[{st_s}] | actual_delta=[{dl_s}]")
        return "\n".join(lines)


def _compact_state_sample(row: np.ndarray, fields: tuple[str, ...], active_fields: set[str]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for i, fn in enumerate(fields):
        val = float(row[i])
        if fn in active_fields or abs(val) > 1e-4:
            out[fn] = round(val, 2) if abs(val - round(val)) > 1e-3 else int(round(val))
    return out


def build_surprise_clusters(
    *,
    states: np.ndarray,
    next_states: np.ndarray,
    actions: np.ndarray,
    rewards: np.ndarray,
    schema: ObsSchema,
    surprise: np.ndarray | None = None,
    focus_fields: tuple[str, ...] | None = None,
    top_k: int = 5,
    examples_per_cluster: int = 5,
    skip_fields: set[str] | None = None,
    uncovered_fields: set[str] | None = None,
    prefer_one_per_field: bool = True,
) -> list[SurpriseCluster]:
    """Finds top `(field, action)` clusters where real deltas occur or surprise is highest."""
    fields = schema.scalar_fields
    n = int(states.shape[0])
    if n == 0:
        return []
    fidx = {f: i for i, f in enumerate(fields)}
    targets = [
        f
        for f in (focus_fields if focus_fields else fields)
        if f in fidx and (not skip_fields or f not in skip_fields)
    ]
    if not targets:
        targets = [f for f in (focus_fields if focus_fields else fields) if f in fidx]
    if not targets:
        return []

    actual = next_states - states
    err_sum: dict[tuple[str, int], float] = defaultdict(float)
    r_corr: dict[tuple[str, int], float] = defaultdict(float)
    cnt: Counter[tuple[str, int]] = Counter()
    buckets: dict[tuple[str, int], list[int]] = defaultdict(list)

    for i in range(n):
        a = int(actions[i])
        w = float(surprise[i]) if surprise is not None else 1.0
        rw = abs(float(rewards[i]))
        for fn in targets:
            fi = fidx[fn]
            dv = abs(float(actual[i, fi]))
            if dv > 1e-3:
                key = (fn, a)
                # Slightly boost clusters that co-occur with non-zero reward (pure signal, zero game rules!)
                err_sum[key] += (dv * (1.0 + w)) + 2.0 * rw
                r_corr[key] += rw
                cnt[key] += 1
                if len(buckets[key]) < 64:
                    buckets[key].append(i)

    # Order uncovered fields & reward-linked clusters first, then total weighted surprise.
    ordered_keys = sorted(
        err_sum.items(),
        key=lambda kv: (
            -(r_corr[kv[0]] > 0.0),
            -(bool(uncovered_fields) and kv[0][0] in uncovered_fields),
            -kv[1],
        ),
    )
    ranked: list[tuple[tuple[str, int], float]] = []
    seen_fields: set[str] = set()
    for item in ordered_keys:
        fn = item[0][0]
        if prefer_one_per_field and fn in seen_fields:
            continue
        seen_fields.add(fn)
        ranked.append(item)
        if len(ranked) >= max(1, int(top_k)):
            break
    if len(ranked) < max(1, int(top_k)):
        picked_keys = {k for k, _ in ranked}
        for item in ordered_keys:
            if item[0] not in picked_keys:
                ranked.append(item)
                if len(ranked) >= max(1, int(top_k)):
                    break
    out: list[SurpriseCluster] = []
    for (fn, aid), es in ranked:
        idxs = buckets[(fn, aid)]
        # Prefer diverse examples (different deltas / states)
        picked: list[dict[str, Any]] = []
        seen_sigs: set[tuple[Any, ...]] = set()
        for idx in idxs:
            ad = {
                fields[j]: float(actual[idx, j])
                for j in range(len(fields))
                if abs(float(actual[idx, j])) > 1e-3
            }
            sig = (fn, round(float(actual[idx, fidx[fn]]), 1), int(states[idx, fidx[fn]]))
            if sig in seen_sigs and len(picked) >= 2:
                continue
            seen_sigs.add(sig)
            picked.append(
                {
                    "action": aid,
                    "action_name": schema.action_name(aid),
                    "reward": float(rewards[idx]),
                    "state": _compact_state_sample(states[idx], fields, {fn}),
                    "actual_delta": ad,
                }
            )
            if len(picked) >= int(examples_per_cluster):
                break
        out.append(
            SurpriseCluster(
                field_name=fn,
                action_id=aid,
                action_name=schema.action_name(aid),
                count=int(cnt[(fn, aid)]),
                mean_err=float(es) / float(max(1, cnt[(fn, aid)])),
                examples=picked,
            )
        )
    return out


def format_no_change_contrast(
    *,
    states: np.ndarray,
    next_states: np.ndarray,
    actions: np.ndarray,
    schema: ObsSchema,
    field_name: str,
    action_id: int,
    max_examples: int = 3,
) -> str:
    """Shows real counter-examples where `action_id` did NOT change `field_name` (crucial for preconditions!)."""
    fields = schema.scalar_fields
    if field_name not in fields:
        return ""
    fi = fields.index(field_name)
    actual = next_states[:, fi] - states[:, fi]
    mask = (actions == int(action_id)) & (np.abs(actual) <= 1e-3)
    idxs = np.nonzero(mask)[0]
    if len(idxs) == 0:
        return ""
    lines = [f"### Contrast (NO change to `{field_name}` on action `{action_id} ({schema.action_name(action_id)})`, n={len(idxs)}):"]
    for i, idx in enumerate(idxs[:max_examples].tolist(), 1):
        st_s = ", ".join(f"{k}={v}" for k, v in _compact_state_sample(states[idx], fields, {field_name}).items())
        lines.append(f"  {i}. state=[{st_s}] -> delta=0")
    return "\n".join(lines)
