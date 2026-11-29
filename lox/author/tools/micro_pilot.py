"""
Thread-safe Paired CRN Micro-Pilot evaluator for Swarm Peer `dry_run_policy`.
Evaluates Guard + Target + Probe seeds at a strictly matched step horizon for both
candidate and incumbent baseline, persisting 100% of ticks into DuckDB `runs`/`ticks`.
"""

from __future__ import annotations

import threading
import time
from typing import Any

from lox.core.contracts import opt_float, opt_int

_PEER_MICRO_PILOT_LOCK = threading.Lock()


def first_divergence_byte(a: bytes, b: bytes) -> int | None:
    if a == b:
        return None
    lim = min(len(a), len(b))
    for i in range(lim):
        if a[i] != b[i]:
            return i
    return lim


def _format_divergence_ticks(
    cand_run: dict[str, Any],
    base_run: dict[str, Any],
    div_byte: int | None,
) -> str:
    """Formats a compact ±3-tick context window around `div_byte` for regressed GUARD/PROBE seeds."""
    c_ticks = list(cand_run.get("ticks") or [])
    b_ticks = list(base_run.get("ticks") or [])
    if not c_ticks or div_byte is None:
        return ""
    center = max(0, min(len(c_ticks) - 1, int(div_byte)))
    lo = max(0, center - 3)
    hi = min(len(c_ticks), center + 4)

    def _fmt_slice(ticks_list: list[dict[str, Any]], start: int, end: int) -> str:
        pts: list[str] = []
        for t in ticks_list[start:end]:
            msg_s = str(t.get("message", "") or "").strip()
            msg_part = f' "{msg_s[:36]}"' if msg_s else ""
            pts.append(
                f"s{t.get('step_idx', '?')}(T{t.get('turn', 0)} D{t.get('depth', 1)} "
                f"({t.get('y', 0)},{t.get('x', 0)}) HP{t.get('hp', 0)} "
                f"{t.get('active_function', '?')}:{t.get('action_name', '?')}{msg_part})"
            )
        return " -> ".join(pts)

    cand_s = _fmt_slice(c_ticks, lo, hi)
    b_lo = max(0, min(len(b_ticks) - 1, center) - 3) if b_ticks else 0
    b_hi = min(len(b_ticks), center + 4) if b_ticks else 0
    base_s = _fmt_slice(b_ticks, b_lo, b_hi) if b_ticks else ""
    out = f"\n    cand_div[±3]: {cand_s}"
    if base_s:
        out += f"\n    base_div[±3]: {base_s}"
    return out


def run_peer_paired_micro_pilot(
    registry: Any,
    policy_code: str,
    cand_skills: dict[str, str],
) -> str:
    """Runs a thread-safe paired CRN micro-pilot (D_succ guards + D_fail targets + unseen probes)."""
    if registry.pool is None or registry.max_peer_micro_pilots <= 0:
        return ""
    if registry.peer_micro_pilots_used >= registry.max_peer_micro_pilots:
        return (
            f"\n- Paired Micro-Pilot: skipped (cap {registry.peer_micro_pilots_used}/"
            f"{registry.max_peer_micro_pilots} reached; submit or refine without extra micro-pilots)."
        )

    guard_seeds = list(dict.fromkeys(int(s) for s in registry.peer_guard_seeds[:2]))
    raw_targets = list(registry.peer_target_seeds[:2])
    if not raw_targets and registry.claimed_deficit is not None:
        raw_targets = list(getattr(registry.claimed_deficit, "sample_seeds", []) or [])[
            :2
        ]
    target_seeds = [
        int(s)
        for s in dict.fromkeys(int(x) for x in raw_targets)
        if int(s) not in guard_seeds
    ]
    probe_seeds = [
        int(s)
        for s in dict.fromkeys(int(x) for x in registry.peer_probe_seeds[:12])
        if int(s) not in guard_seeds and int(s) not in target_seeds
    ]
    all_seeds = guard_seeds + target_seeds + probe_seeds
    if not all_seeds:
        return ""

    shared_map = getattr(registry, "shared_baseline_map", None)
    bs_lock = getattr(registry, "shared_baseline_lock", None) or _PEER_MICRO_PILOT_LOCK

    def _is_horizon_compatible(run_v: dict[str, Any], target_cap: int) -> bool:
        rec_cap = run_v.get("_mp_cap")
        if rec_cap is not None:
            return int(rec_cap) == int(target_cap)
        r_steps = int(run_v.get("steps", 0) or 0)
        r_end = str(run_v.get("end_reason", "") or "").lower()
        if r_steps > target_cap:
            return False
        if r_end == "max_steps" and r_steps < target_cap:
            return False
        return True

    def _load_base_snapshot(target_cap: int | None = None) -> dict[int, dict[str, Any]]:
        snap: dict[int, dict[str, Any]] = {}
        for r in registry.baseline_runs or []:
            if isinstance(r, dict) and "seed" in r and not r.get("is_shard"):
                if target_cap is None or _is_horizon_compatible(r, target_cap):
                    snap[int(r["seed"])] = r
        if isinstance(shared_map, dict):
            # First accept horizon-compatible plain int keys (`seed -> run`), then prefer exact `(seed, cap)` tuple hits.
            for k_entry, run_v in shared_map.items():
                if not isinstance(run_v, dict) or run_v.get("is_shard"):
                    continue
                if not isinstance(k_entry, tuple):
                    if target_cap is None or _is_horizon_compatible(run_v, target_cap):
                        snap[int(k_entry)] = run_v
            for k_entry, run_v in shared_map.items():
                if (
                    isinstance(k_entry, tuple)
                    and len(k_entry) == 2
                    and isinstance(run_v, dict)
                    and not run_v.get("is_shard")
                ):
                    sd_i, h_i = int(k_entry[0]), int(k_entry[1])
                    if target_cap is None or h_i == target_cap:
                        snap[sd_i] = run_v
        return snap

    with bs_lock:
        base_by_seed = _load_base_snapshot(None)

    # Include ALL selected seeds (guards, targets, probes) when sizing step horizon so a
    # long guard seed is never artificially truncated against a longer cached incumbent run!
    all_cached_horizons = [
        max(
            int(base_by_seed[s].get("steps", 0) or 0),
            int(base_by_seed[s].get("turns", 0) or 0),
        )
        for s in all_seeds
        if s in base_by_seed
    ]
    if not all_cached_horizons and registry.claimed_deficit is not None:
        all_cached_horizons = [
            int(getattr(registry.claimed_deficit, "avg_turns", 0) or 0)
        ]
    max_cached_horizon = max(all_cached_horizons, default=0)
    pool_cap = int(
        getattr(registry.pool, "max_steps", registry.max_steps) or registry.max_steps
    )
    desired_cap = 6500 if max_cached_horizon >= 4000 else max(4000, max_cached_horizon)
    micro_max_steps = max(200, min(pool_cap, desired_cap))

    attempt_idx = registry.peer_micro_pilots_used + 1
    peer_tag = str(registry.peer_id or "peer")
    base_batch_id = f"peer_mp_inc_g{registry.generation}_{peer_tag}_a{attempt_idx}_{int(time.time() * 1000)}"
    cand_batch_id = f"peer_mp_cand_g{registry.generation}_{peer_tag}_a{attempt_idx}_{int(time.time() * 1000)}"
    new_base_runs: list[dict[str, Any]] = []
    try:
        base_pol_eval = str(
            registry.baseline_policy_code or registry.current_policy_code or ""
        )
        base_skills_eval = (
            registry.baseline_skills
            if registry.baseline_skills is not None
            else registry.skills
        )
        # Lock ONLY around checking/filling missing or horizon-mismatched shared baseline runs,
        # keyed by `(seed, micro_max_steps)` so mismatched-horizon runs are never compared!
        with bs_lock:
            base_by_seed = _load_base_snapshot(micro_max_steps)
            base_eval_seeds = [s for s in all_seeds if s not in base_by_seed]
            if base_eval_seeds and base_pol_eval.strip():
                base_res = registry.pool.evaluate_batch(
                    batch_id=base_batch_id,
                    policy_code=base_pol_eval,
                    macros_code="",
                    skills=base_skills_eval,
                    target_episodes=len(base_eval_seeds),
                    priority_seeds=base_eval_seeds,
                    max_steps=micro_max_steps,
                    record_ticks=True,
                    show_progress=False,
                )
                seed_to_idx = {
                    int(r["seed"]): idx_r
                    for idx_r, r in enumerate(registry.baseline_runs or [])
                    if isinstance(r, dict) and "seed" in r and not r.get("is_shard")
                }
                for br in base_res.get("runs", []) or []:
                    if isinstance(br, dict) and "seed" in br:
                        sd_i = int(br["seed"])
                        br_copy = dict(br)
                        br_copy["_mp_cap"] = int(micro_max_steps)
                        base_by_seed[sd_i] = br_copy
                        if isinstance(shared_map, dict):
                            shared_map[sd_i] = br_copy
                            shared_map[(sd_i, int(micro_max_steps))] = br_copy
                        if sd_i in seed_to_idx:
                            registry.baseline_runs[seed_to_idx[sd_i]] = br_copy
                        else:
                            seed_to_idx[sd_i] = len(registry.baseline_runs)
                            registry.baseline_runs.append(br_copy)
                        new_base_runs.append(br_copy)

        # Evaluate candidate outside any global micro-pilot lock so all 4 peers run concurrently!
        cand_res = registry.pool.evaluate_batch(
            batch_id=cand_batch_id,
            policy_code=policy_code,
            macros_code="",
            skills=cand_skills,
            target_episodes=len(all_seeds),
            priority_seeds=all_seeds,
            max_steps=micro_max_steps,
            record_ticks=True,
            show_progress=False,
        )
    except Exception as exc:
        return f"\n- Paired Micro-Pilot: unavailable ({type(exc).__name__}: {exc})"

    registry.peer_micro_pilots_used += 1
    cand_runs_list = [
        r
        for r in (cand_res.get("runs", []) or [])
        if isinstance(r, dict) and "seed" in r
    ]
    cand_by_seed = {int(r["seed"]): r for r in cand_runs_list}
    if not cand_by_seed:
        return ""

    mp_ticks_logged = 0
    if registry.db_path:
        try:
            from lox.db.logger import BatchDatabaseLogger

            db_log = BatchDatabaseLogger(registry.db_path)
            mp_ticks_logged += db_log.save_runs_and_ticks(
                batch_id=cand_batch_id,
                generation=int(registry.generation),
                run_kind="micro_pilot",
                peer_id=peer_tag,
                runs=cand_runs_list,
                attempt_num=attempt_idx,
                run_id_prefix=f"g{registry.generation}_{peer_tag}_mp{attempt_idx}",
            )
            # Persist ONLY newly evaluated baseline runs so cached baseline ticks are never duplicated on every attempt
            if new_base_runs:
                mp_ticks_logged += db_log.save_runs_and_ticks(
                    batch_id=base_batch_id,
                    generation=int(registry.generation),
                    run_kind="micro_pilot_baseline",
                    peer_id=peer_tag,
                    runs=new_base_runs,
                    attempt_num=attempt_idx,
                    run_id_prefix=f"g{registry.generation}_{peer_tag}_mp{attempt_idx}_base",
                )
        except Exception as mp_log_exc:
            from lox.ui.console import ui

            ui.warn(
                f"Peer `{peer_tag}` micro-pilot baseline tick save failed: {mp_log_exc}"
            )

    lines: list[str] = [
        f"\n### Paired Micro-Pilot Diff vs Incumbent ({registry.peer_micro_pilots_used}/{registry.max_peer_micro_pilots}, cap={micro_max_steps} steps)"
    ]
    if mp_ticks_logged > 0:
        lines.append(
            f"- Queryable Ticks Logged ({mp_ticks_logged:,} ticks in `peer_ticks` / `ticks`): "
            f"filter `WHERE generation = {registry.generation} AND peer_id = '{peer_tag}' AND attempt_num = {attempt_idx} AND seed = <seed>` "
            f"(`run_kind IN ('micro_pilot', 'micro_pilot_baseline')`) via `query_db` to diagnose any flat or regressed seed directly."
        )

    guard_regressions: list[str] = []
    target_evaluated = 0
    target_unchanged = 0
    probe_evaluated = 0
    probe_diverged = 0
    probe_improved = 0
    probe_regressed = 0
    net_wins = 0
    net_losses = 0
    net_ties = 0
    total_diverged = 0
    total_cand_exc = 0
    depth_deltas_all: list[float] = []

    unchanged_probe_seeds: list[int] = []

    def _fmt_row(role: str, sd: int) -> None:
        nonlocal target_evaluated, target_unchanged, probe_evaluated, probe_diverged
        nonlocal probe_improved, probe_regressed, net_wins, net_losses, net_ties
        nonlocal total_diverged, total_cand_exc
        cr = cand_by_seed.get(sd)
        if cr is None:
            return
        br = base_by_seed.get(sd)
        c_d = int(cr.get("max_depth", cr.get("depth", 1)) or 1)
        c_sc = int(cr.get("score", 0) or 0)
        c_t = int(cr.get("turns", 0) or 0)
        c_end = str(cr.get("end_reason", "unknown") or "unknown")
        c_srch = float(cr.get("pct_search", 0.0) or 0.0)
        c_exc = int(cr.get("policy_exceptions", 0) or 0)
        c_esc = int(cr.get("auto_esc_count", 0) or 0)
        if br is None:
            esc_s = f", auto_esc={c_esc}" if c_esc else ""
            lines.append(
                f"  * {role} seed={sd}: Dlvl={c_d}, S={c_sc}, T={c_t}, end={c_end}, search={c_srch:.1f}%, exc={c_exc}{esc_s} (no incumbent cache)"
            )
            return

        b_d = int(br.get("max_depth", br.get("depth", 1)) or 1)
        b_sc = int(br.get("score", 0) or 0)
        b_t = int(br.get("turns", 0) or 0)
        b_end = str(br.get("end_reason", "unknown") or "unknown")
        b_srch = float(br.get("pct_search", 0.0) or 0.0)
        b_exc = int(br.get("policy_exceptions", 0) or 0)
        b_esc = int(br.get("auto_esc_count", 0) or 0)

        b_bytes = bytes(br.get("action_bytes") or b"")
        c_bytes = bytes(cr.get("action_bytes") or b"")
        if b_bytes and c_bytes:
            div_byte = first_divergence_byte(b_bytes, c_bytes)
        else:
            div_byte = (
                None
                if (
                    c_d == b_d
                    and c_sc == b_sc
                    and c_t == b_t
                    and c_end == b_end
                    and c_exc == b_exc
                )
                else 0
            )

        exc_note = f", exc={b_exc}->{c_exc}" if (b_exc or c_exc) else ""
        if c_esc > b_esc:
            exc_note += f", auto_esc={b_esc}->{c_esc}"
        total_cand_exc += c_exc
        if div_byte is not None:
            total_diverged += 1
        d_diff = float(c_d - b_d)
        depth_deltas_all.append(d_diff)
        if c_d > b_d or (
            c_d == b_d and c_sc >= b_sc + 50 and c_exc <= b_exc and c_esc <= b_esc + 1
        ):
            net_wins += 1
        elif c_d < b_d or c_exc > b_exc or c_esc > b_esc + 1:
            net_losses += 1
        else:
            net_ties += 1

        stall_ends = {"stalled_zero_turn", "max_steps", "crash"}
        if role == "GUARD":
            if div_byte is None:
                lines.append(
                    f"  * GUARD seed={sd}: ZERO DRIFT (Dlvl {c_d}, S={c_sc}, T={c_t}, end={c_end})"
                )
            else:
                regressed = (
                    c_d < b_d
                    or c_exc > b_exc
                    or c_esc > b_esc + 1
                    or (c_end in stall_ends and b_end not in stall_ends)
                )
                if regressed:
                    guard_regressions.append(
                        f"seed={sd} (drift @ byte {div_byte}: Dlvl {b_d}->{c_d}, S {b_sc}->{c_sc}{exc_note})"
                    )
                    div_trace = _format_divergence_ticks(cr, br, div_byte)
                    lines.append(
                        f"  * GUARD seed={sd}: ⚠️ REGRESSION (DRIFT @ byte {div_byte} -> Dlvl {b_d}->{c_d}, S={b_sc}->{c_sc}, end={b_end}->{c_end}{exc_note}){div_trace}"
                    )
                else:
                    lines.append(
                        f"  * GUARD seed={sd}: OK (non-regressing drift @ byte {div_byte} -> Dlvl {b_d}->{c_d}, S={b_sc}->{c_sc}, end={b_end}->{c_end}{exc_note}; do NOT over-tighten)"
                    )
        elif role == "PROBE":
            probe_evaluated += 1
            if div_byte is not None:
                probe_diverged += 1
            div_txt = (
                "UNCHANGED (0-byte drift)"
                if div_byte is None
                else f"GENERALIZED (drift @ byte {div_byte})"
            )
            regressed = (
                c_d < b_d
                or c_exc > b_exc
                or c_esc > b_esc + 1
                or (c_end in stall_ends and b_end not in stall_ends)
            )
            improved = (
                c_d > b_d or (c_d == b_d and c_sc >= b_sc + 50 and c_exc <= b_exc)
            ) and c_esc <= b_esc + 1
            if improved:
                probe_improved += 1
            elif regressed:
                probe_regressed += 1
            if not improved and not regressed and div_byte is None:
                unchanged_probe_seeds.append(sd)
            else:
                status_tag = (
                    "✅ IMPROVED"
                    if improved
                    else ("⚠️ REGRESSED" if regressed else div_txt)
                )
                div_trace = (
                    _format_divergence_ticks(cr, br, div_byte) if regressed else ""
                )
                lines.append(
                    f"  * PROBE seed={sd}: {status_tag} (Dlvl {b_d}->{c_d}, S={b_sc}->{c_sc}, end={b_end}->{c_end}, search {b_srch:.1f}%->{c_srch:.1f}%{exc_note}){div_trace}"
                )
        else:
            target_evaluated += 1
            if div_byte is None:
                target_unchanged += 1
            improved = (
                c_d > b_d
                or (
                    c_d == b_d
                    and b_end in stall_ends
                    and c_end not in stall_ends
                    and c_exc <= b_exc
                )
                or (c_d == b_d and c_sc >= b_sc + 50 and c_exc <= b_exc)
                or (
                    c_d == b_d
                    and b_srch - c_srch >= 10.0
                    and c_sc >= b_sc
                    and c_exc <= b_exc
                )
            )
            regressed = c_d < b_d or c_exc > b_exc
            div_txt = "ZERO DRIFT" if div_byte is None else f"drift @ byte {div_byte}"
            if improved:
                tag = "✅ RESCUED/IMPROVED"
            elif regressed:
                tag = "⚠️ REGRESSED"
            else:
                tag = "UNCHANGED" if div_byte is None else "FLAT"
            lines.append(
                f"  * TARGET seed={sd}: {tag} ({div_txt} -> Dlvl {b_d}->{c_d}, S={b_sc}->{c_sc}, end={b_end}->{c_end}, search {b_srch:.1f}%->{c_srch:.1f}%{exc_note})"
            )

    for sd in guard_seeds:
        _fmt_row("GUARD", sd)
    for sd in target_seeds:
        _fmt_row("TARGET", sd)
    for sd in probe_seeds:
        _fmt_row("PROBE", sd)
    if unchanged_probe_seeds:
        lines.append(
            f"  * PROBE UNCHANGED (0-byte drift, {len(unchanged_probe_seeds)} seeds): {unchanged_probe_seeds}"
        )

    if depth_deltas_all:
        avg_dd = sum(depth_deltas_all) / len(depth_deltas_all)
        probe_part = (
            f", PROBE diverged={probe_diverged}/{probe_evaluated}, regressed={probe_regressed}/{probe_evaluated}"
            if probe_evaluated > 0
            else ""
        )
        lines.append(
            f"- Micro-Pilot Net Summary: W/L/T={net_wins}/{net_losses}/{net_ties} across {len(depth_deltas_all)} seeds (avg_Δdepth={avg_dd:+.2f}{probe_part})"
        )
        mp_rec: dict[str, Any] = {
            "attempt": int(attempt_idx),
            "code": str(policy_code or ""),
            "skills": dict(cand_skills or {}),
            "avg_depth_delta": round(float(avg_dd), 4),
            "wins": int(net_wins),
            "losses": int(net_losses),
            "ties": int(net_ties),
            "diverged": int(total_diverged),
            "probe_diverged": int(probe_diverged),
            "policy_exceptions": int(total_cand_exc),
            "guard_regressions": len(guard_regressions),
        }
        registry.last_peer_micro_pilot = mp_rec
        if total_cand_exc == 0:
            prev_best = registry.best_peer_micro_pilot
            cur_rank = (
                1 if total_diverged > 0 else 0,
                1 if len(guard_regressions) == 0 else 0,
                float(avg_dd),
                int(net_wins - net_losses),
            )
            prev_rank = (
                (
                    1 if opt_int(prev_best, "diverged", 0) > 0 else 0,
                    1 if opt_int(prev_best, "guard_regressions", 0) == 0 else 0,
                    opt_float(prev_best, "avg_depth_delta", -999.0),
                    opt_int(prev_best, "wins", 0) - opt_int(prev_best, "losses", 0),
                )
                if isinstance(prev_best, dict)
                else None
            )
            if prev_rank is None or cur_rank > prev_rank:
                registry.best_peer_micro_pilot = mp_rec

    if guard_regressions:
        lines.append(
            "- ⚠️ GUARD DRIFT WARNING: Guard seed(s) regressed: "
            + "; ".join(guard_regressions)
            + ". Fix the regressing logic cleanly (do NOT add artificial depth<=X / xp_level<=Y caps), then re-test with `dry_run_policy`."
        )
    if probe_evaluated > 0 and (
        probe_regressed >= 2
        or (
            probe_regressed > probe_improved
            and depth_deltas_all
            and (sum(depth_deltas_all) / len(depth_deltas_all)) <= -0.25
        )
    ):
        lines.append(
            f"- ⚠️ GENERALIZATION REGRESSION WARNING: {probe_regressed}/{probe_evaluated} unseen PROBE seed(s) regressed. "
            "Your change hurts normal unseen runs (e.g., overly aggressive cap or unguarded flee loop) — soften/fix the mechanism before submitting."
        )
    if (
        probe_evaluated >= 4
        and probe_diverged == 0
        and not (target_evaluated > 0 and target_unchanged == target_evaluated)
    ):
        lines.append(
            f"- ℹ️ ZERO-PROBE-DRIFT NOTE: Fired on 0/{probe_evaluated} unseen PROBE seeds. "
            "Verify your precondition is not over-tightened to `depth<=X`/`xl<=Y` or a 1-seed edge case."
        )
    if target_evaluated > 0 and target_unchanged == target_evaluated:
        bonus_note = ""
        if (
            registry.peer_micro_pilots_used >= registry.max_peer_micro_pilots
            and not registry._dead_patch_bonus_granted
        ):
            registry._dead_patch_bonus_granted = True
            registry.max_peer_micro_pilots += 1
            bonus_note = (
                f" (+1 bonus micro-pilot granted -> {registry.peer_micro_pilots_used}/"
                f"{registry.max_peer_micro_pilots} so you can verify the broadened fix.)"
            )
        lines.append(
            "- ⚠️ DEAD-PATCH WARNING: All TARGET seed(s) were UNCHANGED (0-byte drift). "
            "Your precondition is too narrow or unreachable — broaden it to the general failure mechanism and re-test before submitting."
            + bonus_note
        )
    elif depth_deltas_all and total_diverged == 0:
        lines.append(
            "- ⚠️ ZERO-DIVERGENCE WARNING: 0-byte behavioral drift across all evaluated micro-pilot seeds. "
            "Your change never fired — inspect preconditions and re-test before submitting."
        )
    if (
        depth_deltas_all
        and net_wins == 0
        and (sum(depth_deltas_all) / len(depth_deltas_all)) <= -0.50
    ):
        lines.append(
            f"- ⚠️ NEGATIVE MICRO-PILOT WARNING: avg_Δdepth={sum(depth_deltas_all) / len(depth_deltas_all):+.2f} "
            f"with 0 wins across {len(depth_deltas_all)} seeds. Revise or revert before submitting."
        )
    return "\n".join(lines)
