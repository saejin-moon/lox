"""0-token pure-code Diagnoser for OX v2.

Computes in ~20ms (zero LLM tokens):
1. Hazard-Mass Curriculum: top `(dnum, dlevel, death_cause, hunger_state)` death buckets.
2. Per-Option Attribution: activation %, mean `turn_delta`, mean `hp_delta`, stall %, osc %, override %.
3. Q1-vs-Q4 Auto-Diff across all numeric/categorical `end_state` + `action_hist` fields + untouched native verbs.
4. Diverse failing Snapshot selection (never 3 clones).
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Any

from ox.actions import NATIVE_VERBS
from ox.types import EpisodeRecord, SkillStats, SnapshotRecord

_COMPASS_ACTIONS = frozenset({"N", "E", "S", "W", "NE", "SE", "SW", "NW"})


def _verb_head(label: str) -> str:
    if label.startswith("seq(") and label.endswith(")"):
        return label[4:-1].split(",", 1)[0].strip()
    if label.startswith("#"):
        return label[1:].split("+", 1)[0].split("\n", 1)[0].strip().upper()
    return label


def non_compass_action_summary(episodes: list[EpisodeRecord], *, top_k: int = 12) -> str:
    """Summarizes non-movement verb/seq actions so rare verbs aren't buried behind compass moves."""
    agg: Counter[str] = Counter()
    total_all = 0
    for e in episodes:
        for k, cnt in (e.action_hist or {}).items():
            c = int(cnt)
            total_all += c
            if k not in _COMPASS_ACTIONS:
                agg[k] += c
    if not agg:
        return "(none)"
    denom = max(1, total_all)
    return ", ".join(f"{k}:{v}({v / denom:.2%})" for k, v in agg.most_common(max(1, int(top_k))))


def _flatten_episode_features(ep: EpisodeRecord) -> dict[str, Any]:
    feats: dict[str, Any] = {
        "depth": float(ep.depth),
        "score": float(ep.score),
        "xp_level": float(ep.xp_level),
        "dungeons_seen": float(ep.dungeons_seen),
        "steps": float(ep.steps),
        "turns": float(ep.turns),
        "osc_count": float(ep.osc_count),
        "terminal_reason": str(ep.terminal_reason),
    }
    for k, v in (ep.end_state or {}).items():
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            feats[f"end.{k}"] = float(v)
        elif isinstance(v, str) and v.strip():
            feats[f"end.{k}"] = v.strip()[:48]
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
    keys = set(cl.keys()) | set(ch.keys())
    tvd = 0.5 * sum(abs(cl[k] / nl - ch[k] / nh) for k in keys)
    if tvd <= 1e-6:
        return 0.0, ""
    top_l = ", ".join(f"{k}:{v / nl:.0%}" for k, v in cl.most_common(3))
    top_h = ", ".join(f"{k}:{v / nh:.0%}" for k, v in ch.most_common(3))
    return tvd * 2.0, f"worst=[{top_l}] vs best=[{top_h}] (tvd={tvd:.2f})"


def compute_hazard_buckets(episodes: list[EpisodeRecord], *, top_k: int = 6) -> list[tuple[tuple[Any, ...], int]]:
    buckets: Counter[tuple[Any, ...]] = Counter()
    for e in episodes:
        if e.terminal_reason == "horizon":
            continue
        es = e.end_state or {}
        dnum = es.get("dungeon_num", 0)
        dlevel = es.get("dlevel", int(e.depth))
        dc = str(es.get("death_cause") or e.terminal_reason)[:36]
        hng = es.get("hunger_state", -1)
        buckets[(dnum, dlevel, dc, hng)] += 1
    return buckets.most_common(max(1, int(top_k)))


def aggregate_skill_stats(episodes: list[EpisodeRecord]) -> dict[str, SkillStats]:
    agg: dict[str, SkillStats] = {}
    for e in episodes:
        for nm, d in (e.skill_stats or {}).items():
            st = SkillStats.from_dict(d)
            cur = agg.get(nm)
            if cur is None:
                agg[nm] = st
            else:
                cur.merge(st)
    return agg


def select_diverse_snapshots(
    snapshots: list[SnapshotRecord],
    *,
    limit: int = 6,
) -> list[SnapshotRecord]:
    """Selects diverse frontier & failure snapshots across `(reason, dnum, dlevel)` buckets."""
    if not snapshots:
        return []
    ordered = sorted(
        snapshots,
        key=lambda s: (
            0 if s.reason in ("stall", "oscillation", "near_death") else (1 if s.reason.startswith("lvl_") else 2),
            -float(s.depth),
            int(s.seed),
            int(s.step),
        ),
    )
    picked: list[SnapshotRecord] = []
    seen_bucket: set[tuple[str, int, int]] = set()
    for s in ordered:
        bk = (s.reason, s.dnum, s.dlevel)
        if bk in seen_bucket:
            continue
        seen_bucket.add(bk)
        picked.append(s)
        if len(picked) >= max(1, int(limit)):
            break
    if len(picked) < min(limit, len(ordered)):
        seen_ids = {p.snap_id for p in picked}
        for s in ordered:
            if s.snap_id not in seen_ids:
                picked.append(s)
                if len(picked) >= limit:
                    break
    return picked


@dataclass(frozen=True)
class DiagnosticPacket:
    markdown: str
    top_hazard: str
    selected_snapshots: list[SnapshotRecord]
    skill_stats: dict[str, SkillStats]


def build_diagnostic_packet(
    episodes: list[EpisodeRecord],
    snapshots: list[SnapshotRecord],
    *,
    top_k_diff: int = 8,
    max_snaps: int = 6,
) -> DiagnosticPacket:
    """Produces the compact 0-token diagnostic packet handed to Architect & Implementers."""
    lines: list[str] = []
    n = max(1, len(episodes))
    mean_d = sum(float(e.depth) for e in episodes) / n
    mean_xp = sum(float(e.xp_level) for e in episodes) / n
    mean_sc = sum(float(e.score) for e in episodes) / n
    stalls = sum(1 for e in episodes if e.terminal_reason == "zero_turn_stall")
    excs = sum(1 for e in episodes if e.terminal_reason == "exception")
    tot_osc = sum(int(e.osc_count) for e in episodes)
    tot_steps = sum(max(1, int(e.steps)) for e in episodes)
    lines.append(
        f"### Cohort Summary (n={len(episodes)})\n"
        f"depth={mean_d:.2f} | xp={mean_xp:.2f} | score={mean_sc:.0f} | "
        f"stall={stalls}/{len(episodes)} | exc={excs}/{len(episodes)} | "
        f"osc_rate={tot_osc / max(1, tot_steps):.3f}"
    )

    # 1. Hazard-Mass Curriculum
    hz = compute_hazard_buckets(episodes, top_k=6)
    top_hazard = ""
    if hz:
        lines.append("\n### Hazard-Mass Buckets (Top Failure Share)")
        lines.append("bucket (dnum:dlvl | cause | hng) | share")
        for (dnum, dlvl, dc, hng), cnt in hz:
            if not top_hazard:
                top_hazard = f"{dnum}:{dlvl} | {dc} | hng={hng} ({cnt}/{len(episodes)})"
            lines.append(f"- `{dnum}:{dlvl}` | {dc} | hng={hng} -> {cnt}/{len(episodes)} ({cnt / n:.0%})")

    # 2. Per-Option Attribution
    sk_agg = aggregate_skill_stats(episodes)
    if sk_agg:
        tot_act = sum(s.activations for s in sk_agg.values()) or 1
        top_nm, top_st = max(sk_agg.items(), key=lambda kv: kv[1].activations)
        top_share = top_st.activations / tot_act
        top_move = top_st.pos_moves / max(1, top_st.activations)
        if top_share >= 0.40 and top_move <= 0.05:
            lines.append(
                f"\n> **Idle bottleneck:** `{top_nm}` consumes **{top_share:.0%}** of all steps "
                f"with only **{top_move:.0%}** movement — prioritize activating/expanding exploration or doors/search."
            )
        thrash_alerts = [
            f"`{nm}` ({s.activations / tot_act:.0%} share, osc={s.oscillations}, mv={s.pos_moves / max(1, s.activations):.0%})"
            for nm, s in sorted(sk_agg.items(), key=lambda kv: -kv[1].oscillations)
            if (s.activations / tot_act) >= 0.15
            and ((s.oscillations / max(1, s.activations)) >= 0.03 or s.oscillations >= 200)
        ]
        if thrash_alerts:
            lines.append(
                f"\n> **Thrash / oscillation bottleneck:** {', '.join(thrash_alerts[:3])} — "
                "inspect targets/filters (e.g., swapping with non-hostiles, blocked doors, or path bounce)."
            )
        lines.append("\n### Per-Option Attribution")
        lines.append("| option | share | mean_dt | mean_dhp | move% | zturn% | osc | overrides |")
        lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for nm, s in sorted(sk_agg.items(), key=lambda kv: -kv[1].activations):
            ac = max(1, s.activations)
            lines.append(
                f"| `{nm}` | {s.activations / tot_act:.0%} | {s.sum_turn_delta / ac:.2f} | "
                f"{s.sum_hp_delta / ac:+.3f} | {s.pos_moves / ac:.0%} | "
                f"{s.zero_turn_stalls / ac:.0%} | {s.oscillations} | {s.overrides} |"
            )

    # 3. Q1 vs Q4 Auto-Diff
    if len(episodes) >= 4:
        ranked = sorted(
            episodes,
            key=lambda e: (float(e.depth), float(e.xp_level), float(e.score), -int(e.seed)),
        )
        q = max(1, len(ranked) // 4)
        worst, best = ranked[:q], ranked[-q:]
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
            if k.startswith("act."):
                lv = [float(x) for x in lv] + [0.0] * (len(worst) - len(lv))
                hv = [float(x) for x in hv] + [0.0] * (len(best) - len(hv))
            non_null = [x for x in (lv + hv) if x is not None]
            if not non_null:
                continue
            if all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in non_null):
                sc, desc = _numeric_divergence(
                    [float(x) for x in lv if isinstance(x, (int, float)) and not isinstance(x, bool)],
                    [float(x) for x in hv if isinstance(x, (int, float)) and not isinstance(x, bool)],
                )
            else:
                sc, desc = _categorical_divergence(
                    [str(x) for x in lv if x is not None],
                    [str(x) for x in hv if x is not None],
                )
            if sc > 0.15 and desc:
                scored.append((sc, k, desc))
        scored.sort(key=lambda x: -x[0])
        lines.append(
            f"\n### Auto-Diff: Worst Q1 (n={len(worst)}, d={sum(e.depth for e in worst)/len(worst):.2f}) "
            f"vs Best Q4 (n={len(best)}, d={sum(e.depth for e in best)/len(best):.2f})"
        )
        for _sc, k, desc in scored[: max(1, int(top_k_diff))]:
            lines.append(f"- `{k}`: {desc}")

    # 4. Native verb coverage (incl. rare <0.1% verbs & non-compass breakdown)
    used_verbs: Counter[str] = Counter()
    total_actions = 0
    for e in episodes:
        for k, cnt in (e.action_hist or {}).items():
            c = int(cnt)
            total_actions += c
            head = _verb_head(k)
            if head in NATIVE_VERBS and c > 0:
                used_verbs[head] += c
    untouched = [v for v in NATIVE_VERBS if used_verbs.get(v, 0) == 0]
    rare = [
        f"{v}:{used_verbs[v]}({used_verbs[v] / max(1, total_actions):.3%})"
        for v in NATIVE_VERBS
        if 0 < used_verbs.get(v, 0) and (used_verbs[v] / max(1, total_actions)) < 0.001
    ]
    active_str = ", ".join(f"{v}:{c}" for v, c in used_verbs.most_common(12)) or "(none)"
    lines.append(f"- Active native verbs: {active_str}")
    lines.append(f"- Non-compass actions: {non_compass_action_summary(episodes, top_k=12)}")
    if rare:
        lines.append(f"- Barely-used verbs (<0.1%): {', '.join(rare)}")
    if untouched:
        lines.append(f"- Untouched verbs (0% used, diagnostic only): {', '.join(untouched)}")

    horizons = sum(1 for e in episodes if e.terminal_reason == "horizon")
    if len(episodes) >= 4 and (horizons / n) >= 0.20 and mean_d < 2.5:
        lines.append(
            f"\n> **Horizon-wandering alert:** {horizons}/{len(episodes)} ({horizons / n:.0%}) episodes hit the step limit alive "
            f"at mean depth={mean_d:.2f} (SEARCH={used_verbs.get('SEARCH', 0)}, "
            f"OPEN={used_verbs.get('OPEN', 0)}, KICK={used_verbs.get('KICK', 0)}, "
            f"DOWN={used_verbs.get('DOWN', 0)}) — inspect why exploration isn't uncovering/reaching stairs."
        )

    # 5. Selected diverse snapshots for counterfactual REPL
    picked = select_diverse_snapshots(snapshots, limit=max_snaps)
    if picked:
        lines.append("\n### Available Frontier/Failure Snapshots (`branch_from_snapshot`)")
        for s in picked:
            lines.append(
                f"- `{s.snap_id}`: reason=`{s.reason}` seed={s.seed} step={s.step} "
                f"dnum:dlvl={s.dnum}:{s.dlevel} depth={s.depth:.0f} hp={s.hp_frac:.0%} hng={s.hunger_state}"
            )

    return DiagnosticPacket(
        markdown="\n".join(lines),
        top_hazard=top_hazard,
        selected_snapshots=picked,
        skill_stats=sk_agg,
    )
