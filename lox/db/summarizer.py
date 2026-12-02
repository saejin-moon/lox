"""
Domain-Agnostic Run Summarizer, Outlier Detector & Statistical Contrast Engine ("Hard Code Nothing").
1. `summarize_episode_ticks`: Compresses raw tick records into a 3-part `summary_digest`
   (Run-Length Encoded timeline, Top Inflection Windows, Stagnation/Oscillation Loops) + deduplicated `game_log`.
2. `mark_outlier_good_runs`: Flags statistical exception runs (`is_outlier_good = True`) in a batch via Z-score & IQR.
3. `compute_function_stats`: Computes Ochiai Good-Run correlation & Liblit Failure Importance per function.
4. `build_batch_contrast_digest`: Summarizes what separated `is_outlier_good = True` runs from normal runs.
"""

from __future__ import annotations

import json
import math
from collections import Counter
from typing import Any

import numpy as np


def _tick_int(tick: dict[str, Any], key: str, default: int = 0) -> int:
    """Safely extracts an integer tick field without clobbering `0` or raising on `None`."""
    val = tick.get(key)
    return default if val is None else int(val)


def _detect_confinement_stalls(
    ticks: list[dict[str, Any]],
    covered_spans: list[tuple[int, int]],
    window_size: int = 120,
    stride: int = 30,
) -> list[dict[str, Any]]:
    """
    Detects multi-segment spatial confinement loops across adjacent function switches
    (e.g., E/W movement alternating with periodic SEARCH inside a small room/corridor).
    Returns merged confinement intervals with top functions, actions, and tile counts.
    """
    n = len(ticks)
    if n < window_size:
        return []

    raw_intervals: list[tuple[int, int]] = []
    first_seen_by_depth: dict[tuple[int, int], dict[tuple[int, int], int]] = {}
    tick_depths: list[tuple[int, int]] = []
    tick_positions: list[tuple[int, int]] = []

    for idx_t, t in enumerate(ticks):
        d_key = (_tick_int(t, "dungeon_num", 0), _tick_int(t, "depth", 1))
        pos = (_tick_int(t, "y", 0), _tick_int(t, "x", 0))
        tick_depths.append(d_key)
        tick_positions.append(pos)
        seen_map = first_seen_by_depth.setdefault(d_key, {})
        if pos not in seen_map:
            seen_map[pos] = idx_t

    for start_idx in range(0, n - window_size + 1, stride):
        end_idx = start_idx + window_size
        base_d = tick_depths[start_idx]
        if any(tick_depths[k] != base_d for k in range(start_idx + 1, end_idx)):
            continue
        seen_map = first_seen_by_depth[base_d]
        win_positions = set(tick_positions[start_idx:end_idx])
        new_tiles = sum(
            1 for p in win_positions if seen_map.get(p, start_idx) >= start_idx
        )
        if len(win_positions) <= 28 or (
            len(win_positions) <= 45 and new_tiles <= 4 and start_idx >= window_size
        ):
            raw_intervals.append((start_idx, end_idx))

    if not raw_intervals:
        return []

    merged: list[tuple[int, int]] = []
    cur_s, cur_e = raw_intervals[0]
    for s_idx, e_idx in raw_intervals[1:]:
        if s_idx <= cur_e:
            cur_e = max(cur_e, e_idx)
        else:
            merged.append((cur_s, cur_e))
            cur_s, cur_e = s_idx, e_idx
    merged.append((cur_s, cur_e))

    results: list[dict[str, Any]] = []
    for s_idx, e_idx in merged:
        sub = ticks[s_idx:e_idx]
        t_start = int(sub[0].get("turn", s_idx))
        t_end = int(sub[-1].get("turn", e_idx - 1))
        if any(cs <= t_start and t_end <= ce for cs, ce in covered_spans):
            continue
        pos_set = {(int(s.get("y", 0) or 0), int(s.get("x", 0) or 0)) for s in sub}
        fn_counts: dict[str, int] = {}
        act_counts: dict[str, int] = {}
        for s in sub:
            fn = str(s.get("active_function", "") or "root")
            act = str(s.get("action_name", "") or "")
            fn_counts[fn] = fn_counts.get(fn, 0) + 1
            if act:
                act_counts[act] = act_counts.get(act, 0) + 1
        top_fns = sorted(fn_counts.items(), key=lambda kv: kv[1], reverse=True)[:3]
        top_acts = sorted(act_counts.items(), key=lambda kv: kv[1], reverse=True)[:2]
        results.append(
            {
                "depth": int(sub[0].get("depth", 1) or 1),
                "start_turn": t_start,
                "end_turn": t_end,
                "steps": len(sub),
                "unique_tiles": len(pos_set),
                "top_fns": top_fns,
                "top_acts": top_acts,
            }
        )
    return results


def summarize_episode_ticks(
    ticks: list[dict[str, Any]],
    final_info: dict[str, Any] | None = None,
) -> tuple[str, str, dict[str, Any]]:
    """
    Compresses a sequence of raw episode ticks into:
    - `summary_digest` (str): Compact, LLM-digestible 3-part causal summary
    - `game_log` (str): Chronological deduplicated log of game messages
    - `milestones` (dict): Structured milestone stats (depths reached, min/max HP, best AC, max XP level)
    """
    if not ticks:
        return (
            "Empty run (0 ticks).",
            "",
            {"depths_visited": [1], "best_ac": 10, "max_xl": 1},
        )

    # 1. Milestones & deduplicated game log
    depths_seen: list[int] = []
    depth_first_turn: dict[int, int] = {}
    depth_first_xl: dict[int, int] = {}
    depth_first_hp: dict[int, list[int]] = {}
    dungeons_seen: set[int] = set()
    hazard_events: set[str] = set()
    ascension_milestones: set[str] = set()
    best_ac = 10 if ticks[0].get("ac") is None else int(ticks[0]["ac"])
    max_xl = 1 if ticks[0].get("xp_level") is None else int(ticks[0]["xp_level"])
    log_lines: list[str] = []
    last_msg = ""
    msg_repeat = 0

    # Domain-agnostic progress expansion & stagnation tracking
    visited_positions: set[tuple[int, int, int, int]] = set()
    max_composite_progress = -1.0
    last_progress_turn = 0
    action_counts: Counter[str] = Counter()

    for t in ticks:
        d = 1 if t.get("depth") is None else int(t["depth"])
        turn = 0 if t.get("turn") is None else int(t["turn"])
        act_name = str(t.get("action_name", "") or "").strip()
        if act_name:
            action_counts[act_name] += 1
        ac = 10 if t.get("ac") is None else int(t["ac"])
        xl = 1 if t.get("xp_level") is None else int(t["xp_level"])
        cur_hp = 0 if t.get("hp") is None else int(t["hp"])
        cur_max_hp = 0 if t.get("max_hp") is None else int(t["max_hp"])
        sc = 0.0 if t.get("score") is None else float(t["score"])
        ach = 0.0 if t.get("achievements") is None else float(t["achievements"])
        dnum = 0 if t.get("dungeon_num") is None else int(t["dungeon_num"])
        ty = 0 if t.get("y") is None else int(t["y"])
        tx = 0 if t.get("x") is None else int(t["x"])
        pos = (dnum, d, ty, tx)
        dungeons_seen.add(dnum)

        # Universal composite progress monotonic evaluation
        prog = d * 10.0 + xl * 2.0 + sc * 0.01 + ach * 100.0
        is_expansion = False
        if prog > max_composite_progress:
            max_composite_progress = prog
            is_expansion = True
        if pos not in visited_positions:
            visited_positions.add(pos)
            is_expansion = True
        if is_expansion:
            last_progress_turn = turn

        if d not in depth_first_turn:
            depth_first_turn[d] = turn
            depth_first_xl[d] = xl
            depth_first_hp[d] = [cur_hp, cur_max_hp]
            depths_seen.append(d)
        if ac < best_ac:
            best_ac = ac
        if xl > max_xl:
            max_xl = xl

        msg = str(t.get("message", "")).strip()
        if msg:
            msg_l = msg.lower()
            if "gas spore" in msg_l and ("explosion" in msg_l or "caught in" in msg_l):
                hazard_events.add("gas_spore_explosion")
            if (
                "floating eye" in msg_l
                or "frozen by a monster's gaze" in msg_l
                or "paralyzed" in msg_l
            ):
                hazard_events.add("floating_eye_paralysis")
            if (
                "turn to stone" in msg_l
                or "petrif" in msg_l
                or "cockatrice" in msg_l
                or "chickatrice" in msg_l
                or "medusa" in msg_l
            ):
                hazard_events.add("petrification")
            if (
                "drown" in msg_l
                or "fall into the water" in msg_l
                or "pool of water" in msg_l
            ):
                hazard_events.add("drowning")
            if "cloud of gas puts you to sleep" in msg_l:
                hazard_events.add("sleeping_gas")
            if "polymorph trap" in msg_l or "turn into a" in msg_l:
                hazard_events.add("polymorph_trap")

            # Key ascension milestones
            if "temple" in msg_l or "altar" in msg_l:
                ascension_milestones.add("altar_found")
            if "vibrating square" in msg_l or "floor vibrates" in msg_l:
                ascension_milestones.add("vibrating_square")
            if "bell of opening" in msg_l:
                ascension_milestones.add("bell_of_opening")
            if "candelabrum" in msg_l:
                ascension_milestones.add("candelabrum")
            if "book of the dead" in msg_l:
                ascension_milestones.add("book_of_the_dead")
            if "amulet of yendor" in msg_l or "feel the amulet" in msg_l:
                ascension_milestones.add("amulet_of_yendor")
            if "drawbridge" in msg_l:
                ascension_milestones.add("castle_drawbridge")
            if "wish" in msg_l and (
                "what do you want to wish" in msg_l or "grant you" in msg_l
            ):
                ascension_milestones.add("wishing")
            if "ascended" in msg_l or "escaped the dungeon" in msg_l:
                ascension_milestones.add("ascended")

            if msg == last_msg:
                msg_repeat += 1
            else:
                if msg_repeat > 1 and log_lines:
                    log_lines[-1] += f" (x{msg_repeat})"
                act = t.get("action_name", "")
                log_lines.append(f"[T{turn} D{d} {act}] {msg}")
                last_msg = msg
                msg_repeat = 1
    if msg_repeat > 1 and log_lines:
        log_lines[-1] += f" (x{msg_repeat})"

    # Keep first 40 and last 80 log messages with explicit omission marker
    if len(log_lines) > 120:
        game_log = "\n".join(
            log_lines[:40]
            + [f"... ({len(log_lines) - 120} intermediate messages omitted) ..."]
            + log_lines[-80:]
        )
    else:
        game_log = "\n".join(log_lines)

    # 2. Part A: Run-Length Encoded (RLE) Phase Timeline by (depth, active_function)
    segments: list[dict[str, Any]] = []
    for t in ticks:
        d = _tick_int(t, "depth", 1)
        fn = t.get("active_function", "root")
        act = t.get("action_name", "")
        hp = _tick_int(t, "hp", 0)
        turn = _tick_int(t, "turn", 0)
        pos = (_tick_int(t, "y", 0), _tick_int(t, "x", 0))
        msg = str(t.get("message", "")).strip()

        if not segments or segments[-1]["depth"] != d or segments[-1]["fn"] != fn:
            segments.append(
                {
                    "depth": d,
                    "fn": fn,
                    "start_turn": turn,
                    "end_turn": turn,
                    "steps": 1,
                    "start_hp": hp,
                    "end_hp": hp,
                    "actions": {act: 1},
                    "positions": {pos},
                    "messages": {msg} if msg else set(),
                }
            )
        else:
            seg = segments[-1]
            seg["end_turn"] = turn
            seg["steps"] += 1
            seg["end_hp"] = hp
            acts = seg["actions"]
            acts[act] = acts.get(act, 0) + 1
            seg["positions"].add(pos)
            if msg:
                seg["messages"].add(msg)

    # Collapse consecutive micro-segments if there are too many
    rle_lines: list[str] = []
    display_segs = segments if len(segments) <= 14 else (segments[:6] + segments[-8:])
    for seg in display_segs:
        top_acts_list = sorted(
            seg["actions"].items(), key=lambda kv: kv[1], reverse=True
        )[:3]
        top_acts = ", ".join(f"{k}:{v}" for k, v in top_acts_list)
        hp_str = (
            f"HP:{seg['start_hp']}->{seg['end_hp']}"
            if seg["start_hp"] != seg["end_hp"]
            else f"HP:{seg['end_hp']}"
        )
        uniq_tiles = len(seg["positions"])
        rle_lines.append(
            f"  [T{seg['start_turn']}..{seg['end_turn']} ({seg['steps']}s) | Dlvl:{seg['depth']} | "
            f"fn={seg['fn']} | {hp_str} | tiles={uniq_tiles} | acts=({top_acts})]"
        )
    if len(segments) > 14:
        rle_lines.insert(
            6, f"  ... ({len(segments) - 14} intermediate phase segments) ..."
        )

    # 3. Part B: Critical Inflection Windows (sharpest HP/Depth/Score shifts) + Final Termination Window
    inflection_lines: list[str] = []
    n = len(ticks)
    window = 5
    candidates: list[tuple[float, int]] = []
    inflection_fn = ""
    pre_inflection_fn = ""
    max_hp_drop = 0
    best_drop_idx = -1

    for i in range(0, max(1, n - window), 1):
        t0 = ticks[i]
        t1 = ticks[min(n - 1, i + window)]
        drop = _tick_int(t0, "hp", 0) - _tick_int(t1, "hp", 0)
        max_hp = max(1, _tick_int(t0, "max_hp", 1))
        if drop > max_hp_drop and drop / max_hp >= 0.25:
            max_hp_drop = drop
            best_drop_idx = i

    if best_drop_idx >= 0:
        inflection_fn = str(ticks[best_drop_idx].get("active_function", ""))
        pre_idx = max(0, best_drop_idx - 5)
        pre_inflection_fn = str(ticks[pre_idx].get("active_function", ""))

    for i in range(0, n, window):
        t0 = ticks[i]
        t1 = ticks[min(n - 1, i + window)]
        hp_diff = abs(_tick_int(t1, "hp", 0) - _tick_int(t0, "hp", 0))
        d_diff = abs(_tick_int(t1, "depth", 1) - _tick_int(t0, "depth", 1)) * 15.0
        sc_diff = abs(_tick_int(t1, "score", 0) - _tick_int(t0, "score", 0)) * 0.1
        mag = hp_diff + d_diff + sc_diff
        if mag >= 4.0:
            candidates.append((mag, i))

    candidates.sort(reverse=True)
    chosen_indices = sorted(idx for _, idx in candidates[:3])
    for idx in chosen_indices:
        sub = ticks[idx : min(n, idx + window + 1)]
        t_start = _tick_int(sub[0], "turn", 0)
        t_end = _tick_int(sub[-1], "turn", 0)
        d0, d1 = _tick_int(sub[0], "depth", 1), _tick_int(sub[-1], "depth", 1)
        hp0, hp1 = _tick_int(sub[0], "hp", 0), _tick_int(sub[-1], "hp", 0)
        msgs = [
            str(s.get("message", "")).strip()
            for s in sub
            if str(s.get("message", "")).strip()
        ]
        msg_str = " / ".join(dict.fromkeys(msgs))[:200] or "no msg"
        fns = "/".join(dict.fromkeys(str(s.get("active_function", "")) for s in sub))
        inflection_lines.append(
            f"  * T{t_start}..{t_end} (D{d0}->D{d1}, HP {hp0}->{hp1}, fn={fns}): {msg_str}"
        )

    # Final 8 ticks before end (preserve full message text up to 160 chars)
    tail = ticks[-min(8, n) :]
    tail_str = " -> ".join(
        f"T{_tick_int(s, 'turn', 0)}({s.get('active_function', '')}:{s.get('action_name', '')} HP={_tick_int(s, 'hp', 0)} '{str(s.get('message', ''))[:160]}')"
        for s in tail
    )

    # 4. Part C: Stagnation / Loop Detection (single-function stalls + multi-segment confinement loops)
    stalls: list[str] = []
    stall_fns: set[str] = set()
    covered_spans: list[tuple[int, int]] = []
    for seg in segments:
        if seg["steps"] >= 40 and len(seg["positions"]) <= 3:
            fn_name = str(seg.get("fn", ""))
            if fn_name:
                stall_fns.add(fn_name)
            covered_spans.append(
                (int(seg.get("start_turn", 0)), int(seg.get("end_turn", 0)))
            )
            top_a = sorted(seg["actions"].items(), key=lambda kv: kv[1], reverse=True)[
                :2
            ]
            msgs_lower = " ".join(seg.get("messages", set())).lower()
            if "swap places with" in msgs_lower or "in the way" in msgs_lower:
                cause = "pet displacement loop"
            elif "locked" in msgs_lower:
                cause = "locked door stall"
            elif "try to move the boulder" in msgs_lower:
                cause = "boulder blockage"
            elif "solid stone" in msgs_lower or "doorway" in msgs_lower:
                cause = "wall/doorway collision"
            elif "descend the stairs" in msgs_lower:
                cause = "staircase / --More-- pagination"
            else:
                cause = f"{len(seg['positions'])} tiles oscillation"

            stalls.append(
                f"fn={seg['fn']} on Dlvl {seg['depth']} [{cause}] (T{seg['start_turn']}..{seg['end_turn']}, "
                f"{seg['steps']} steps: {top_a})"
            )

    confinement_loops = _detect_confinement_stalls(ticks, covered_spans=covered_spans)
    for loop in confinement_loops:
        dom_fns = "/".join(fn for fn, _ in loop["top_fns"])
        for fn, _ in loop["top_fns"]:
            if fn and fn != "root":
                stall_fns.add(fn)
        stalls.append(
            f"CONFINEMENT_STALL on Dlvl {loop['depth']} [{loop['unique_tiles']} tiles over "
            f"{loop['steps']} steps, fns={dom_fns}] (T{loop['start_turn']}..{loop['end_turn']}: "
            f"{loop['top_acts']})"
        )

    t_last = ticks[-1]
    overview = (
        f"Depth={_tick_int(t_last, 'depth', 1)} (Max={max(depths_seen) if depths_seen else 1}) | "
        f"Turns={_tick_int(t_last, 'turn', 0)} (Steps={n}) | "
        f"HP={_tick_int(t_last, 'hp', 0)}/{_tick_int(t_last, 'max_hp', 0)} | AC={best_ac} | XL={max_xl}"
    )
    stall_line = f"Stalls: {'; '.join(stalls[:3])}" if stalls else "Stalls: None"

    summary_digest = "\n".join(
        [
            f"Overview: {overview}",
            f"{stall_line}",
            "Phase Timeline (RLE):",
            *rle_lines,
            "Key Inflections:",
            *(inflection_lines or ["  * None"]),
            f"Final Sequence: {tail_str}",
        ]
    )

    d1_ticks = [t for t in ticks if _tick_int(t, "depth", 1) == 1]
    stairs_found = any(
        t.get("action_name") == "DOWN"
        or t.get("raw_key") == ord(">")
        or "descend the stairs" in str(t.get("message", "")).lower()
        for t in ticks
    )

    t_end = _tick_int(ticks[-1], "turn", len(ticks)) if ticks else 0
    stagnation_turns = max(0, t_end - last_progress_turn)
    stagnation_ratio = float(stagnation_turns / max(1, t_end))

    # Recurrence rate and active function attribution over stagnation window
    stagnant_ticks = [t for t in ticks if _tick_int(t, "turn", 0) >= last_progress_turn]
    stagnation_positions = {
        (
            _tick_int(t, "dungeon_num", 0),
            _tick_int(t, "depth", 1),
            _tick_int(t, "y", 0),
            _tick_int(t, "x", 0),
        )
        for t in stagnant_ticks
    }
    if len(stagnant_ticks) >= 40:
        recurrence_rate = float(
            1.0 - (len(stagnation_positions) / max(1, len(stagnant_ticks)))
        )
    else:
        recurrence_rate = 0.0

    stagnation_fn_turns: dict[str, int] = {}
    for t in stagnant_ticks:
        fn = str(t.get("active_function", "root") or "root")
        stagnation_fn_turns[fn] = stagnation_fn_turns.get(fn, 0) + 1

    top_stagnation_fn = (
        max(stagnation_fn_turns.items(), key=lambda kv: kv[1])[0]
        if stagnation_fn_turns
        else ""
    )

    milestones = {
        "max_depth": max(depths_seen) if depths_seen else 1,
        "depths_visited": depths_seen,
        "depth_first_turn": {str(k): v for k, v in depth_first_turn.items()},
        "depth_first_xl": {str(k): v for k, v in depth_first_xl.items()},
        "depth_first_hp": {str(k): v for k, v in depth_first_hp.items()},
        "dungeons_visited": sorted(list(dungeons_seen)),
        "hazard_events": sorted(list(hazard_events)),
        "ascension_milestones": sorted(list(ascension_milestones)),
        "best_ac": best_ac,
        "max_xl": max_xl,
        "stall_count": len(stalls),
        "stall_functions": list(stall_fns),
        "inflection_function": inflection_fn,
        "pre_inflection_function": pre_inflection_fn,
        "unique_tiles_d1": (
            len({(_tick_int(t, "y", 0), _tick_int(t, "x", 0)) for t in d1_ticks})
            if d1_ticks
            else 0
        ),
        "stairs_down_found": stairs_found,
        "stagnation_ratio": round(stagnation_ratio, 4),
        "recurrence_rate": round(recurrence_rate, 4),
        "last_progress_turn": last_progress_turn,
        "stagnation_turns": stagnation_turns,
        "top_stagnation_fn": top_stagnation_fn,
        "stagnation_fn_turns": stagnation_fn_turns,
        "action_counts": dict(action_counts.most_common(40)),
    }
    return summary_digest, game_log, milestones


def mark_outlier_good_runs(runs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """
    Computes statistical progression scores across a batch of runs and sets:
    - `outlier_z_score` (float)
    - `batch_percentile` (float, 0..100)
    - `is_outlier_good` (bool): True if the run is a genuine statistical outlier for how well it did.
    """
    n = len(runs)
    if n == 0:
        return runs

    def _run_dungeons_count(r: dict[str, Any]) -> int:
        ms = r.get("milestones")
        if isinstance(ms, dict) and ms.get("dungeons_visited"):
            return len(ms.get("dungeons_visited") or [])
        tks = r.get("ticks") or []
        if tks:
            return len({t.get("dungeon_num", 0) for t in tks if isinstance(t, dict)})
        return 1

    # Composite progression index: prioritizes max_depth, branches explored, xp_level, AC improvement, score, then turns
    scores = np.array(
        [
            float(r.get("max_depth") or 1) * 100.0
            + float(max(0, _run_dungeons_count(r) - 1)) * 40.0
            + float(r.get("xp_level") or 1) * 15.0
            + max(
                0.0,
                10.0
                - float(raw_ac if (raw_ac := r.get("final_ac")) is not None else 10),
            )
            * 6.0
            + float(r.get("score") or 0) * 0.05
            + min(float(r.get("turns") or 0), 2000.0) * 0.005
            for r in runs
        ],
        dtype=np.float64,
    )

    mean_s = float(np.mean(scores))
    std_s = float(np.std(scores))
    q75 = float(np.percentile(scores, 75))
    q25 = float(np.percentile(scores, 25))
    iqr = q75 - q25
    p90 = float(np.percentile(scores, 90))
    max_s = float(np.max(scores))

    # Order ranks for percentiles
    order = np.argsort(scores)
    ranks = np.empty(n, dtype=np.float64)
    ranks[order] = np.arange(1, n + 1, dtype=np.float64) / float(n) * 100.0

    for idx, r in enumerate(runs):
        s = float(scores[idx])
        z = (s - mean_s) / std_s if std_s > 1e-6 else 0.0
        pct = float(ranks[idx])
        r["outlier_z_score"] = round(z, 3)
        r["outlier_zscore"] = round(z, 3)
        r["batch_percentile"] = round(pct, 1)

        # Must be a genuine statistical exception above the batch mean/median:
        # Either Z >= 1.65 (top ~5%), OR > Q75 + 1.5*IQR, OR in top 10% with strictly higher score than median
        is_outlier = bool(
            std_s > 1e-6
            and s > mean_s
            and (
                z >= 1.65
                or (iqr > 0 and s >= q75 + 1.5 * iqr)
                or (s >= p90 and s == max_s)
            )
        )
        r["is_outlier_good"] = is_outlier

    return runs


def _extract_run_milestones(run: dict[str, Any]) -> dict[str, Any]:
    """Safely extracts milestone dictionary from run dict (handles dict or JSON string)."""
    ms = run.get("milestones") or run.get("milestones_json") or {}
    if isinstance(ms, str):
        try:
            return json.loads(ms)
        except Exception:
            return {}
    return dict(ms) if isinstance(ms, dict) else {}


def compute_function_stats(
    batch_id: str,
    generation_or_runs: int | list[dict[str, Any]],
    runs: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """
    Computes per-function telemetry and Ochiai / Liblit statistical correlation
    with `is_outlier_good` runs vs failed/normal runs.
    """
    if isinstance(generation_or_runs, list) and runs is None:
        generation = 0
        runs = generation_or_runs
    else:
        generation = int(generation_or_runs)  # type: ignore[arg-type]
        runs = runs or []

    full_only = [r for r in runs if not r.get("is_shard")]
    if full_only:
        runs = full_only

    total_runs = len(runs)
    if total_runs == 0:
        return []

    good_runs = [r for r in runs if r.get("is_outlier_good")]
    n_good = len(good_runs)

    all_fns: set[str] = set()
    parsed_trig: list[dict[str, int]] = []
    parsed_turns: list[dict[str, int]] = []

    batch_total_stagnation_turns = 0
    fn_stagnation_turns_map: Counter[str] = Counter()

    for r in runs:
        raw_t = r.get("triggered_functions") or r.get("functions_triggered") or "{}"
        if isinstance(raw_t, str):
            try:
                t_dict = json.loads(raw_t or "{}")
            except Exception:
                t_dict = {}
        else:
            t_dict = dict(raw_t or {})
        u_dict = r.get("fn_turns") or r.get("function_turns") or {}
        if isinstance(u_dict, str):
            try:
                u_dict = json.loads(u_dict or "{}")
            except Exception:
                u_dict = {}
        parsed_trig.append(t_dict)
        parsed_turns.append(u_dict)
        all_fns.update(t_dict.keys())
        all_fns.update(u_dict.keys())

        ms = _extract_run_milestones(r)
        s_dict = ms.get("stagnation_fn_turns") or {}
        for f_name, t_cnt in s_dict.items():
            fn_stagnation_turns_map[f_name] += int(t_cnt)
            batch_total_stagnation_turns += int(t_cnt)

    stats_rows: list[dict[str, Any]] = []
    for fn in sorted(all_fns):
        eps_trig = 0
        total_calls = 0
        total_turns = 0
        depths_when_trig: list[int] = []
        deaths_while_active = 0

        e_good = 0  # outlier good runs where fn executed
        e_bad = 0  # non-outlier runs where fn executed

        for idx, r in enumerate(runs):
            c = int(parsed_trig[idx].get(fn, 0))
            t = int(parsed_turns[idx].get(fn, 0))
            if c > 0 or t > 0:
                eps_trig += 1
                total_calls += c if c > 0 else t
                total_turns += t
                depths_when_trig.append(int(r.get("max_depth", 1)))
                if r.get("is_outlier_good"):
                    e_good += 1
                else:
                    e_bad += 1
                ms = _extract_run_milestones(r)
                pre_inf = r.get("pre_inflection_function") or ms.get(
                    "pre_inflection_function"
                )
                st_fns = r.get("stall_functions") or ms.get("stall_functions") or []
                last_fn = r.get("last_active_function")
                end_clean = str(r.get("end_reason", "")).strip().lower()
                is_success = bool(
                    r.get("is_success")
                    or r.get("is_outlier_good")
                    or end_clean in ("ascended", "success", "completed", "won")
                )
                is_failed = not is_success
                if is_failed:
                    stag_ratio = float(ms.get("stagnation_ratio", 0.0))
                    top_stag_fn = str(ms.get("top_stagnation_fn", ""))
                    if stag_ratio >= 0.50 and top_stag_fn:
                        if fn == top_stag_fn:
                            deaths_while_active += 1
                    else:
                        if (
                            fn == pre_inf
                            or fn in st_fns
                            or (
                                not pre_inf
                                and not st_fns
                                and (last_fn == fn or last_fn is None)
                            )
                        ):
                            deaths_while_active += 1

        trig_rate = eps_trig / float(total_runs)
        avg_d = float(np.mean(depths_when_trig)) if depths_when_trig else 0.0
        death_rate = deaths_while_active / float(max(1, eps_trig))

        # Depth-stratified progression rate
        depth_progression_gains: list[float] = []
        max_d_seen = max((int(r.get("max_depth", 1)) for r in runs), default=1)
        for d in range(1, max(6, max_d_seen + 1)):
            at_d = [r for r in runs if int(r.get("max_depth", 1)) >= d]
            if not at_d:
                break
            adv_base = sum(1 for r in at_d if int(r.get("max_depth", 1)) > d) / float(
                len(at_d)
            )
            fn_at_d = [
                r
                for idx_r, r in enumerate(runs)
                if int(r.get("max_depth", 1)) >= d
                and int(parsed_trig[idx_r].get(fn, 0)) > 0
            ]
            if fn_at_d:
                adv_fn = sum(
                    1 for r in fn_at_d if int(r.get("max_depth", 1)) > d
                ) / float(len(fn_at_d))
                depth_progression_gains.append(adv_fn - adv_base)

        prog_bonus = (
            float(np.mean(depth_progression_gains)) if depth_progression_gains else 0.0
        )

        fn_stag_turns = fn_stagnation_turns_map.get(fn, 0)
        stag_share = (
            fn_stag_turns / float(max(1, batch_total_stagnation_turns))
            if batch_total_stagnation_turns > 0
            else 0.0
        )
        livelock_score = (
            (fn_stag_turns / float(max(1, total_turns))) * trig_rate
            if total_turns > 0
            else 0.0
        )

        # Ochiai similarity with within-depth progression weighting & stagnation discounting
        # so high-stagnation fallback/livelock functions do not keep artificially high Ochiai.
        denom_good = math.sqrt(float(max(1, n_good) * max(1, eps_trig)))
        base_ochiai = e_good / denom_good if n_good > 0 and eps_trig > 0 else 0.0
        if base_ochiai >= 1.0:
            raw_ochiai = 1.0
        else:
            raw_ochiai = (
                max(
                    0.0,
                    min(1.0, base_ochiai * 0.7 + max(0.0, prog_bonus + 0.5) * 0.3),
                )
                if n_good > 0
                else max(0.0, min(1.0, 0.5 + prog_bonus))
            )
        stag_penalty = min(0.85, max(0.0, stag_share))
        ochiai_good = raw_ochiai * (1.0 - stag_penalty)

        # Liblit failure importance (dies while active vs overall active rate)
        liblit_fail = (
            death_rate
            * math.log(deaths_while_active + 1.0)
            / math.log(total_runs + 1.0)
        )

        stats_rows.append(
            {
                "batch_id": batch_id,
                "generation": generation,
                "function_name": fn,
                "episodes_triggered": eps_trig,
                "trigger_rate": round(trig_rate, 4),
                "total_calls": total_calls,
                "total_turns_active": total_turns,
                "avg_depth_when_triggered": round(avg_d, 2),
                "death_rate_while_active": round(death_rate, 4),
                "ochiai_good_run_score": round(ochiai_good, 4),
                "ochiai_good_score": round(ochiai_good, 4),
                "liblit_failure_score": round(liblit_fail, 4),
                "liblit_fail_importance": round(liblit_fail, 4),
                "stagnation_turns": fn_stag_turns,
                "stagnation_share": round(stag_share, 4),
                "livelock_score": round(livelock_score, 4),
            }
        )

    return stats_rows
