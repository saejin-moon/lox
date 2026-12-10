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
                         primary_metric DESC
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

        gens_tbl = _pick_table(tables, "generations", "v2_generations")
        if gens_tbl is not None:
            g_rows = con.execute(
                f"""
                SELECT gen_idx, mode, track, ROUND(baseline_mean_primary, 3),
                       inner_iterations, inner_exit_reason, promoted, hot_updated,
                       usage_json, verdicts_json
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
                    gi, md, trk, bmp, ii, ex, prom, hot, u_j, v_j = r
                    u = json.loads(str(u_j or "{}"))
                    v = json.loads(str(v_j or "[]"))
                    v_s = (
                        ", ".join(
                            f"{x.get('status')}(W={x.get('wealth')},n={x.get('n_pairs')})"
                            for x in v
                        )
                        or "-"
                    )
                    p_tok = int(u.get("prompt_tokens", 0) or 0)
                    c_hit = float(u.get("cache_hit_rate", 0.0) or 0.0)
                    cost = float(u.get("cost_usd", 0.0) or 0.0)
                    print(
                        f"  gen={int(gi):3d} | {md:10s} {trk:4s} | base={float(bmp):.3f} | "
                        f"iters={int(ii):2d} ({ex}) | prom={bool(prom)} hot={bool(hot)} | "
                        f"tok={p_tok} cache={c_hit:.0%} ${cost:.4f} | {v_s}"
                    )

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
