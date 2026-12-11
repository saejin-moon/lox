#!/usr/bin/env python3
"""
Read-only LOX Campaign Status Dashboard (`scripts/status_lox.py`).
Inspects `archive`, `runs`, `generations`, and `frontier_checkpoints` safely in read-only mode
(with fallback to pre-migration `v2_*` table names on unmigrated databases).
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from lox.db.schema import DEFAULT_DB_PATH, connect_db


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Inspect LOX campaign status (read-only).")
    p.add_argument("--db-path", default=DEFAULT_DB_PATH, help="DuckDB path.")
    p.add_argument(
        "--recent-gens",
        type=int,
        default=10,
        help="Number of recent generations to summarize.",
    )
    return p.parse_args(argv)


def _pick_table(tables: set[str], primary: str, legacy: str) -> str | None:
    if primary in tables:
        return primary
    if legacy in tables:
        return legacy
    return None


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if not os.path.exists(args.db_path):
        print(f"Database not found: {args.db_path}", file=sys.stderr)
        return 1

    con = connect_db(args.db_path, read_only=True)
    try:
        tables = {str(r[0]) for r in con.execute("SHOW TABLES").fetchall()}
        print(f"=== LOX Status: {args.db_path} ===")

        arch_tbl = _pick_table(tables, "archive", "v2_archive")
        if arch_tbl is not None:
            arch_cols = {
                str(c[1])
                for c in con.execute(f"PRAGMA table_info('{arch_tbl}')").fetchall()
            }
            psp_expr = (
                "promotions_since_purify"
                if "promotions_since_purify" in arch_cols
                else "0"
            )
            arch_rows = con.execute(
                f"""
                SELECT slot_key, track, policy_hash, primary_metric, p95_primary,
                       total_loc, generation, gens_since_promotion, {psp_expr}, label
                FROM {arch_tbl}
                ORDER BY CASE slot_key WHEN 'cold_trunk' THEN 0 WHEN 'hot_replica' THEN 1 ELSE 2 END,
                         slot_key ASC
                """
            ).fetchall()
            print("\n[Tempering Archive]")
            if not arch_rows:
                print("  (empty)")
            else:
                for r in arch_rows:
                    slot, trk, ph, pm, p95, loc, gen, stall, psp, lbl = r
                    print(
                        f"  {slot:12s} | {trk:8s} | hash={str(ph)[:10]} | "
                        f"primary={float(pm):.3f} (p95={float(p95):.2f}) | "
                        f"loc={int(loc):4d} | gen={int(gen)} | stall={int(stall)} | "
                        f"proms_since_purify={int(psp)} | {lbl}"
                    )

        runs_tbl = _pick_table(tables, "runs", "v2_runs")
        if runs_tbl is not None:
            gen_rows = con.execute(
                f"""
                SELECT generation, COUNT(*) AS n_runs,
                       AVG(primary_metric) AS mean_p,
                       MAX(primary_metric) AS max_p,
                       AVG(steps) AS mean_steps,
                       SUM(CASE WHEN entropy_collapse_step IS NOT NULL THEN 1 ELSE 0 END) AS collapses
                FROM {runs_tbl}
                GROUP BY generation
                ORDER BY generation DESC
                LIMIT ?
                """,
                [max(1, int(args.recent_gens))],
            ).fetchall()
            print(f"\n[Recent Generations (`{runs_tbl}`)]")
            if not gen_rows:
                print("  (no runs recorded yet)")
            else:
                for r in gen_rows:
                    g, n_r, mp, mxp, ms, col = r
                    print(
                        f"  gen={int(g):3d} | runs={int(n_r):4d} | mean_primary={float(mp):.3f} | "
                        f"max_primary={float(mxp):.2f} | avg_steps={float(ms):.0f} | collapses={int(col)}"
                    )

        cost_rates: list[tuple[str, float, float, float]] = []
        if "llm_cost_rates" in tables:
            try:
                cost_rates = [
                    (str(r[0]).lower(), float(r[1]), float(r[2]), float(r[3]))
                    for r in con.execute(
                        "SELECT model_pattern, input_usd_per_1m, output_usd_per_1m, reasoning_usd_per_1m FROM llm_cost_rates"
                    ).fetchall()
                ]
            except Exception:
                cost_rates = []

        gens_tbl = _pick_table(tables, "generations", "v2_generations")
        if gens_tbl is not None:
            gen_cols = {
                str(c[1])
                for c in con.execute(f"PRAGMA table_info('{gens_tbl}')").fetchall()
            }
            bench_sel = (
                "cold_benchmark_primary, gen0_benchmark_primary, cold_vs_gen0_delta"
                if "cold_benchmark_primary" in gen_cols
                else "NULL, NULL, NULL"
            )
            g_rows = con.execute(
                f"""
                SELECT gen_idx, mode, track, ROUND(baseline_mean_primary, 3),
                       inner_iterations, inner_exit_reason, promoted, hot_updated,
                       usage_json, verdicts_json, {bench_sel}
                FROM {gens_tbl}
                ORDER BY gen_idx DESC
                LIMIT ?
                """,
                [max(1, int(args.recent_gens))],
            ).fetchall()
            print(f"\n[Synthesis Generations (`{gens_tbl}`)]")
            if not g_rows:
                print("  (none yet)")
            else:
                import json

                for r in g_rows:
                    gi, md, trk, bmp, ii, ex, prom, hot, u_j, v_j, cb_p, g0_p, b_del = r
                    u = json.loads(str(u_j or "{}"))
                    v = json.loads(str(v_j or "[]"))

                    def _fmt_verdict(x: dict[str, object]) -> str:
                        meth = str(
                            x.get("method")
                            or ("gs_t" if x.get("wins") is not None else "ons")
                        )
                        st = x.get("status")
                        w = x.get("wealth")
                        n = x.get("n_pairs")
                        md_v = x.get("mean_delta")
                        wins = x.get("wins")
                        losses = x.get("losses")
                        ties = x.get("ties")
                        wlt = (
                            f" {wins}W/{losses}L/{ties}T"
                            if wins is not None
                            and losses is not None
                            and ties is not None
                            else ""
                        )
                        d_s = (
                            f" d={float(md_v):+.3f}"
                            if isinstance(md_v, (int, float))
                            else ""
                        )
                        return f"{st}({meth}, W={w}, n={n}{d_s}{wlt})"

                    v_s = ", ".join(_fmt_verdict(x) for x in v) or "-"
                    p_tok = int(u.get("prompt_tokens", 0) or 0)
                    c_tok = int(u.get("completion_tokens", 0) or 0)
                    r_tok = int(u.get("reasoning_tokens", 0) or 0)
                    c_hit = float(u.get("cache_hit_rate", 0.0) or 0.0)
                    cost = float(u.get("cost_usd", 0.0) or 0.0)
                    if cost == 0.0 and cost_rates and (p_tok > 0 or c_tok > 0):
                        m_name = str(u.get("model") or "").lower()
                        for pat, in_r, out_r, reas_r in cost_rates:
                            if pat and pat in m_name:
                                cost = (
                                    (p_tok * in_r) + (c_tok * out_r) + (r_tok * reas_r)
                                ) / 1_000_000.0
                                break
                    bench_s = ""
                    if cb_p is not None and g0_p is not None:
                        d_b = (
                            float(b_del)
                            if b_del is not None
                            else (float(cb_p) - float(g0_p))
                        )
                        bench_s = f" | bench={float(cb_p):.3f} vs g0={float(g0_p):.3f} ({d_b:+.3f})"
                    print(
                        f"  gen={int(gi):3d} | {md:10s} {trk:4s} | base={float(bmp):.3f} | "
                        f"iters={int(ii):2d} ({ex}) | prom={bool(prom)} hot={bool(hot)} | "
                        f"tok={p_tok} cache={c_hit:.0%} ${cost:.4f}{bench_s} | {v_s}"
                    )

        if runs_tbl is not None:
            try:
                dc_rows = con.execute(
                    f"""
                    SELECT COALESCE(NULLIF(json_extract_string(penultimate_state_json, '$.death_cause'), ''), terminal_reason) AS cause,
                           COUNT(*) AS cnt
                    FROM {runs_tbl}
                    WHERE terminal_reason != 'win'
                    GROUP BY cause
                    ORDER BY cnt DESC
                    LIMIT 8
                    """
                ).fetchall()
                if dc_rows:
                    print("\n[Top Death / Terminal Causes]")
                    for cause, cnt in dc_rows:
                        print(f"  {int(cnt):5d}x | {str(cause or 'unknown')[:100]}")
            except Exception:
                pass

        if "frontier_checkpoints" in tables:
            fc_rows = con.execute(
                """
                SELECT source, COUNT(*) AS cnt, MIN(primary_metric_at_ckpt), MAX(primary_metric_at_ckpt)
                FROM frontier_checkpoints
                WHERE replay_verified = TRUE
                GROUP BY source
                ORDER BY source
                """
            ).fetchall()
            print("\n[Frontier Checkpoints]")
            if not fc_rows:
                print("  (none)")
            else:
                for src, cnt, mn, mx in fc_rows:
                    print(
                        f"  source={str(src):10s} | count={int(cnt):5d} | "
                        f"primary_range=[{float(mn):.1f}, {float(mx):.1f}]"
                    )
    finally:
        con.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
