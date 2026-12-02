"""Domain-scoped tests for FrontierArchive, progression metric, and confinement deficits."""

from __future__ import annotations

import concurrent.futures

from lox.db.schema import connect_db, init_db
from lox.engine.frontier import FrontierArchive
from lox.engine.hypothesis import progression_metric


def test_frontier_archive_save_and_sample(tmp_path):
    frontier_dir = tmp_path / "frontier"
    archive = FrontierArchive(frontier_dir=str(frontier_dir))

    dummy_bytes = bytes([ord("k"), ord("k"), ord("l"), ord("h")])
    cp = archive.add_checkpoint(
        seed=12345,
        depth=4,
        milestone="DLVL_4",
        turns=650,
        action_bytes=dummy_bytes,
        game_log="You enter level 4.",
    )
    assert cp.checkpoint_id.startswith("fc_dlvl_4_")
    assert len(archive.checkpoints) == 1

    new_archive = FrontierArchive(frontier_dir=str(frontier_dir))
    assert len(new_archive.checkpoints) == 1
    sampled = new_archive.sample_checkpoint(min_depth=3)
    assert sampled is not None
    assert sampled.depth == 4
    assert sampled.action_bytes == dummy_bytes


def test_frontier_archive_cross_instance_lock(tmp_path):
    fdir = str(tmp_path / "shared_frontier")

    def _add(i: int) -> str:
        arch = FrontierArchive(frontier_dir=fdir)
        cp = arch.add_checkpoint(
            seed=100 + i,
            depth=2,
            milestone=f"M{i}",
            turns=50 + i,
            action_bytes=bytes(f"act_{i}", "ascii"),
            checkpoint_id=f"cp_{i}",
        )
        return cp.checkpoint_id

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        ids = list(ex.map(_add, range(10)))
    assert len(ids) == 10
    reader = FrontierArchive(frontier_dir=fdir)
    assert len(reader.checkpoints) == 10


def test_progression_metric_confinement_deficits_and_domain_tree_index(tmp_path):
    from lox.author.prompts import build_user_prompt
    from lox.author.swarm_deficits import DeficitAnalyzer

    # 1. Anti-Goodhart progression_metric strips farmable xl/score and applies -0.35 penalty on max_steps stalls
    norm_run = {
        "depth": 1,
        "max_depth": 1,
        "score": 50,
        "turns": 500,
        "end_reason": "killed",
        "unique_tiles": 60,
    }
    camp_run = {
        "depth": 1,
        "max_depth": 1,
        "score": 50,
        "turns": 5000,
        "end_reason": "max_steps",
        "unique_tiles": 60,
        "summary_digest": "CONFINEMENT_STALL",
    }
    assert progression_metric(norm_run) - progression_metric(camp_run) >= 0.35

    norm_d2 = {
        "depth": 2,
        "max_depth": 2,
        "score": 150,
        "xp_level": 2,
        "end_reason": "killed",
    }
    camp_d2 = {
        "depth": 2,
        "max_depth": 2,
        "score": 1800,
        "xp_level": 6,
        "end_reason": "max_steps",
    }
    assert progression_metric(camp_d2) < progression_metric(norm_d2)

    # 2. DeficitAnalyzer isolates shallow max_steps confinement & surfaces raw game_log tail
    db_p = str(tmp_path / "confine.duckdb")
    init_db(db_p)
    con = connect_db(db_p, read_only=False)
    try:
        con.execute(
            "INSERT INTO batches (batch_id, generation, mode, avg_depth, max_depth) VALUES ('b1', 1, 'SWARM', 1.5, 2)"
        )
        con.execute(
            """
            INSERT INTO runs (run_id, batch_id, generation, seed, role, depth, max_depth, score, turns, steps,
                              end_reason, unique_tiles, game_log, last_active_function)
            VALUES ('r_conf', 'b1', 1, 9001, 'val', 2, 2, 120, 4950, 5000, 'max_steps', 45,
                    'line1\nYou cannot pass through the closed obstacle.', 'explore_loop')
            """
        )
    finally:
        con.close()

    rep = DeficitAnalyzer(db_p).analyze(generation=2)
    cids = {c.cluster_id for c in rep.fail_clusters}
    assert "slice_max_steps_confinement" in cids
    conf_c = next(
        c for c in rep.fail_clusters if c.cluster_id == "slice_max_steps_confinement"
    )
    assert "closed obstacle" in conf_c.evidence

    # 3. Tier-1 SWARM_PEER compact Domain Tree Index includes public entrypoints without bloated private dumps
    prompt = build_user_prompt(
        generation=2,
        mode="SWARM_PEER",
        current_policy="class Policy:\n    def step(self, s): return None\n",
        skills={
            "nav": "_STALL_CAP = 5\n\ndef _private_helper(state):\n    return None\n\ndef public_step(state):\n    return None\n"
        },
        recent_discoveries=[],
    )
    assert "skills/nav.py" in prompt
    assert "public_step" in prompt
    assert "read_skill" in prompt
