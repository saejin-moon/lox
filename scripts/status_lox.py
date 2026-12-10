#!/usr/bin/env python3
"""
Read-only LOX v2 Campaign Status Dashboard (`scripts/status_lox.py`).
Inspects `v2_archive`, `v2_runs`, and `frontier_checkpoints` safely in read-only mode.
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
    p = argparse.ArgumentParser(
        description="Inspect LOX v2 campaign status (read-only)."
    )
    p.add_argument("--db-path", default=DEFAULT_DB_PATH, help="DuckDB path.")
    p.add_argument(
        "--recent-gens",
        type=int,
        default=10,
        help="Number of recent generations to summarize.",
    )
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if not os.path.exists(args.db_path):
        print(f"Database not found: {args.db_path}", file=sys.stderr)
        return 1

    con = connect_db(args.db_path, read_only=True)
    try:
        tables = {str(r[0]) for r in con.execute("SHOW TABLES").fetchall()}
        print(f"=== LOX v2 Status: {args.db_path} ===")

        if "v2_archive" in tables:
            arch_cols = {
                str(c[1])
                for c in con.execute("PRAGMA table_info('v2_archive')").fetchall()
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
                FROM v2_archive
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

        if "v2_runs" in tables:
            gen_rows = con.execute(
                """
                SELECT generation, COUNT(*) AS n_runs,
                       AVG(primary_metric) AS mean_p,
                       MAX(primary_metric) AS max_p,
                       AVG(steps) AS mean_steps,
                       SUM(CASE WHEN entropy_collapse_step IS NOT NULL THEN 1 ELSE 0 END) AS collapses
                FROM v2_runs
                GROUP BY generation
                ORDER BY generation DESC
                LIMIT ?
                """,
                [max(1, int(args.recent_gens))],
            ).fetchall()
            print("\n[Recent Generations (`v2_runs`)]")
            if not gen_rows:
                print("  (no runs recorded yet)")
            else:
                for r in gen_rows:
                    g, n_r, mp, mxp, ms, col = r
                    print(
                        f"  gen={int(g):3d} | runs={int(n_r):4d} | mean_primary={float(mp):.3f} | "
                        f"max_primary={float(mxp):.2f} | avg_steps={float(ms):.0f} | collapses={int(col)}"
                    )

        if "v2_generations" in tables:
            g_rows = con.execute(
                """
                SELECT gen_idx, mode, track, ROUND(baseline_mean_primary, 3),
                       inner_iterations, inner_exit_reason, promoted, hot_updated,
                       usage_json, verdicts_json
                FROM v2_generations
                ORDER BY gen_idx DESC
                LIMIT ?
                """,
                [max(1, int(args.recent_gens))],
            ).fetchall()
            print("\n[Synthesis Generations (`v2_generations`)]")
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
