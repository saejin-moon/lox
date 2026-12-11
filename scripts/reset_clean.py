"""
Utility to reset a LOX campaign to Generation 0 clean state
while preserving the offline Wiki, real `expert_runs`, and verified `source='reference'`
frontier checkpoints (unless `--purge-reference` is passed).
"""

from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path

import duckdb

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

DB_PATH = "data/lox.duckdb"
POLICY_PATH = "data/workspace/policy.py"


def reset_clean(
    db_path: str = DB_PATH,
    policy_path: str = POLICY_PATH,
    macros_path: str | None = None,
    frontier_dir: str | None = None,
    seed_starter: bool = False,
    purge_reference: bool = False,
) -> None:
    workspace_dir = Path(policy_path).parent

    if os.path.exists(policy_path):
        os.remove(policy_path)
        print(f"Removed {policy_path}")
    if macros_path and os.path.exists(macros_path):
        os.remove(macros_path)
        print(f"Removed {macros_path}")

    for extra_name in (
        "STATUS.md",
        "checkpoints",
        "frontier",
        "campaign_errors.log",
        "theories.duckdb",
    ):
        extra_p = workspace_dir / extra_name
        if extra_p.is_dir():
            shutil.rmtree(extra_p)
            print(f"Cleared {extra_p}")
        elif extra_p.exists():
            os.remove(extra_p)
            print(f"Removed {extra_p}")

    db_parent_theories = Path(db_path).parent / "theories.duckdb"
    if db_parent_theories.exists():
        db_parent_theories.unlink()
        print(f"Removed {db_parent_theories}")

    skills_dir = workspace_dir / "skills"
    if skills_dir.exists():
        shutil.rmtree(skills_dir)
        skills_dir.mkdir(parents=True, exist_ok=True)
        print(f"Cleared {skills_dir}")

    if seed_starter:
        from lox.lang.bundle import write_skills_dir
        from lox.lang.starter import build_clean_option_a_starter

        starter_pol, starter_skills = build_clean_option_a_starter()
        workspace_dir.mkdir(parents=True, exist_ok=True)
        Path(policy_path).write_text(starter_pol, encoding="utf-8")
        write_skills_dir(
            skills_dir, starter_skills, sync=True, ensure_trailing_newline=False
        )
        print(f"Seeded bare Option-A Gen 0 starter ({len(starter_skills)} modules)")

    if frontier_dir:
        f_path = Path(frontier_dir)
        if f_path.exists():
            shutil.rmtree(f_path)
            f_path.mkdir(parents=True, exist_ok=True)
            print(f"Cleared {f_path}")

    if os.path.exists(db_path):
        con = duckdb.connect(db_path)
        try:
            tables = {str(r[0]) for r in con.execute("SHOW TABLES").fetchall()}
            for table in (
                "runs",
                "archive",
                "generations",
                "iterations",
                "v2_runs",
                "v2_archive",
                "v2_generations",
                "v2_iterations",
            ):
                if table in tables:
                    con.execute(f"DELETE FROM {table}")
                    print(f"Cleared table `{table}`")
            if "frontier_checkpoints" in tables:
                if purge_reference:
                    con.execute("DELETE FROM frontier_checkpoints")
                    print(
                        "Cleared table `frontier_checkpoints` (including reference bank)"
                    )
                else:
                    con.execute(
                        "DELETE FROM frontier_checkpoints WHERE source = 'self'"
                    )
                    ref_row = con.execute(
                        "SELECT COUNT(*) FROM frontier_checkpoints WHERE source = 'reference'"
                    ).fetchone()
                    ref_cnt = (
                        int(ref_row[0])
                        if ref_row is not None and ref_row[0] is not None
                        else 0
                    )
                    print(
                        f"Cleared self checkpoints from `frontier_checkpoints` "
                        f"(preserved {ref_cnt} reference checkpoints)"
                    )
            if "expert_runs" in tables:
                exp_row = con.execute("SELECT COUNT(*) FROM expert_runs").fetchone()
                exp_cnt = (
                    int(exp_row[0])
                    if exp_row is not None and exp_row[0] is not None
                    else 0
                )
                print(f"Preserved {exp_cnt} rows in `expert_runs`")
            try:
                con.execute("CHECKPOINT")
                con.execute("VACUUM")
            except Exception:
                pass
        finally:
            con.close()

    print("\nClean reset complete. Ready for LOX Generation 1.")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Reset LOX campaign workspace and DuckDB (preserving wiki, experts, and reference bank)."
    )
    parser.add_argument("--db-path", default=DB_PATH)
    parser.add_argument("--policy-path", default=POLICY_PATH)
    parser.add_argument("--seed-starter", action="store_true")
    parser.add_argument(
        "--purge-reference",
        action="store_true",
        help="Also delete source='reference' checkpoints from frontier_checkpoints.",
    )
    args = parser.parse_args()
    reset_clean(
        db_path=args.db_path,
        policy_path=args.policy_path,
        seed_starter=bool(args.seed_starter),
        purge_reference=bool(args.purge_reference),
    )
