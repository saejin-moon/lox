"""Automatic domain-agnostic distribution diff between worst and best episode quartiles.

Never hand-picks telemetry fields: automatically ranks ALL numeric/categorical fields
of `end_state` + `action_hist` + episode scalars by divergence so whatever bottleneck
actually matters (e.g. a dungeon branch, hunger bin, AC, untouched verb) surfaces automatically.
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from typing import Any

from ox.actions import NATIVE_VERBS
from ox.types import EpisodeRecord


def _verb_head(label: str) -> str:
    if label.startswith("seq(") and label.endswith(")"):
        return label[4:-1].split(",", 1)[0].strip()
    if label.startswith("#"):
        return label[1:].split("+", 1)[0].split("\n", 1)[0].strip().upper()
    return label


def _flatten_episode_features(ep: EpisodeRecord) -> dict[str, Any]:
    feats: dict[str, Any] = {
        "depth": float(ep.depth),
        "score": float(ep.score),
        "xp_level": float(ep.xp_level),
        "dungeons_seen": float(ep.dungeons_seen),
        "steps": float(ep.steps),
        "turns": float(ep.turns),
        "terminal_reason": str(ep.terminal_reason),
    }
    for k, v in (ep.end_state or {}).items():
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            feats[f"end.{k}"] = float(v)
        elif isinstance(v, str) and v.strip():
            feats[f"end.{k}"] = v.strip()[:48]
    # Presence/rate of top-level verb per episode
    for k, cnt in (ep.action_hist or {}).items():
        head = _verb_head(k)
        if head in NATIVE_VERBS:
            key_nm = f"act.{head}"
            feats[key_nm] = float(feats.get(key_nm, 0.0)) + float(cnt)
    return feats


def _numeric_divergence(lo_vals: list[float], hi_vals: list[float]) -> tuple[float, str]:
    if not lo_vals or not hi_vals:
        return 0.0, ""
    ml = sum(lo_vals) / len(lo_vals)
    mh = sum(hi_vals) / len(hi_vals)
    all_v = lo_vals + hi_vals
    mean_all = sum(all_v) / len(all_v)
    var = sum((x - mean_all) ** 2 for x in all_v) / max(1, len(all_v))
    std = math.sqrt(var)
    if std <= 1e-9:
        return 0.0, ""
    effect = abs(mh - ml) / std
    return effect, f"worst={ml:.2f} vs best={mh:.2f} (d={mh - ml:+.2f}, z={effect:.2f})"


def _categorical_divergence(lo_vals: list[str], hi_vals: list[str]) -> tuple[float, str]:
    if not lo_vals or not hi_vals:
        return 0.0, ""
    cl = Counter(lo_vals)
    ch = Counter(hi_vals)
    nl = float(len(lo_vals))
    nh = float(len(hi_vals))
    # Total variation distance in [0, 1] scaled for comparability with standardized mean diff
    keys = set(cl.keys()) | set(ch.keys())
    tvd = 0.5 * sum(abs(cl[k] / nl - ch[k] / nh) for k in keys)
    if tvd <= 1e-6:
        return 0.0, ""
    top_l = ", ".join(f"{k}:{v / nl:.0%}" for k, v in cl.most_common(3))
    top_h = ", ".join(f"{k}:{v / nh:.0%}" for k, v in ch.most_common(3))
    return tvd * 2.0, f"worst=[{top_l}] vs best=[{top_h}] (tvd={tvd:.2f})"


def compute_autodiff(episodes: list[EpisodeRecord], *, top_k: int = 10) -> str:
    """Computes the top-`top_k` diverging features between worst & best quartiles of `episodes`."""
    if len(episodes) < 4:
        return "(too few episodes for quartile diff)"

    ranked = sorted(
        episodes,
        key=lambda e: (float(e.depth), float(e.xp_level), float(e.score), -int(e.seed)),
    )
    q = max(1, len(ranked) // 4)
    worst = ranked[:q]
    best = ranked[-q:]

    lo_feats: dict[str, list[Any]] = defaultdict(list)
    hi_feats: dict[str, list[Any]] = defaultdict(list)
    all_keys: set[str] = set()
    for e in worst:
        f = _flatten_episode_features(e)
        all_keys.update(f.keys())
        for k, v in f.items():
            lo_feats[k].append(v)
    for e in best:
        f = _flatten_episode_features(e)
        all_keys.update(f.keys())
        for k, v in f.items():
            hi_feats[k].append(v)

    scored: list[tuple[float, str, str]] = []
    for k in sorted(all_keys):
        if k == "depth":
            continue
        lv = lo_feats.get(k, [])
        hv = hi_feats.get(k, [])
        # Fill missing verb counts with 0.0
        if k.startswith("act."):
            lv = [float(x) for x in lv] + [0.0] * (len(worst) - len(lv))
            hv = [float(x) for x in hv] + [0.0] * (len(best) - len(hv))
        non_null = [x for x in (lv + hv) if x is not None]
        if not non_null:
            continue
        all_numeric = all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in non_null)
        if all_numeric:
            num_l = [float(x) for x in lv if isinstance(x, (int, float)) and not isinstance(x, bool)]
            num_h = [float(x) for x in hv if isinstance(x, (int, float)) and not isinstance(x, bool)]
            sc, desc = _numeric_divergence(num_l, num_h)
        else:
            str_l = [str(x) for x in lv if x is not None]
            str_h = [str(x) for x in hv if x is not None]
            sc, desc = _categorical_divergence(str_l, str_h)
        if sc > 0.15 and desc:
            scored.append((sc, k, desc))

    scored.sort(key=lambda x: -x[0])
    lines = [
        f"### Auto-Diff: Worst Q1 (n={len(worst)}, depth={sum(e.depth for e in worst)/len(worst):.2f}) "
        f"vs Best Q4 (n={len(best)}, depth={sum(e.depth for e in best)/len(best):.2f})"
    ]
    for _sc, k, desc in scored[: max(1, int(top_k))]:
        lines.append(f"- `{k}`: {desc}")

    # Native verb coverage summary (zero hardcoding — purely Action enum vs action_hist)
    used_verbs: Counter[str] = Counter()
    for e in episodes:
        for k, cnt in (e.action_hist or {}).items():
            head = _verb_head(k)
            if head in NATIVE_VERBS and int(cnt) > 0:
                used_verbs[head] += int(cnt)
    untouched = [v for v in NATIVE_VERBS if used_verbs.get(v, 0) == 0]
    active_str = ", ".join(f"{v}:{c}" for v, c in used_verbs.most_common(12)) or "(none)"
    lines.append(f"- Active native verbs: {active_str}")
    if untouched:
        lines.append(f"- Untouched verbs (0% used, diagnostic only): {', '.join(untouched)}")

    return "\n".join(lines)
