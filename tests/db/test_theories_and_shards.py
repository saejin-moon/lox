"""Domain-scoped tests for theories, LLM cost tracking, and shard replay."""

from __future__ import annotations

import duckdb

from lox.db.logger import BatchDatabaseLogger
from lox.db.schema import compute_llm_cost, init_db
from lox.db.theories import TheoryDocumentStore
from lox.engine.hypothesis import evaluate_tournament_pair
from lox.env.actions import Action
from lox.env.harness import NetHackHarness
from lox.runner.pool import run_single_episode


def test_theory_document_store_lancedb(tmp_path):
    p = tmp_path / "test_theories"
    store = TheoryDocumentStore(db_path=str(p))
    assert store.count() == 1  # Seed row

    doc_id = store.save_document(
        generation=1,
        agent_role="threat",
        doc_type="THEORY",
        title="Tactical Ant Kiting",
        content="Soldier ants have poisonous bites. In narrow corridors, only one ant can attack at a time.",
        tags=["combat", "ants", "poison"],
        verified_c_rule="corridor choke prevents surrounding",
    )
    assert doc_id.startswith("doc_threat_")
    assert store.count() == 2

    hits = store.search_theories("ants poison", limit=3)
    assert len(hits) >= 1
    assert "Tactical Ant Kiting" in hits[0]["title"]


def test_duckdb_llm_cost_and_token_tracking(tmp_path):
    db_path = str(tmp_path / "test_cost.duckdb")
    con = init_db(db_path)
    con.close()

    cost = compute_llm_cost(
        "z-ai/glm-5.3-flash:nitro", prompt_tokens=1_000_000, completion_tokens=1_000_000
    )
    assert abs(cost - 0.46) < 1e-4

    logger = BatchDatabaseLogger(db_path=db_path)
    logger.save_synthesis_log(
        log_id="log_swarm_01",
        generation=1,
        batch_id="b_swarm_01",
        mode="WRITE",
        turn_index=1,
        turn_type="PILOT",
        model="z-ai/glm-5.3-flash:nitro",
        prompt_tokens=50000,
        completion_tokens=2000,
        reasoning_tokens=500,
        agent_role="threat",
    )

    con = duckdb.connect(db_path, read_only=True)
    row = con.execute(
        "SELECT agent_role, cost_usd, prompt_tokens, completion_tokens FROM synthesis_logs"
    ).fetchone()
    assert row is not None
    assert row[0] == "threat"
    assert row[1] > 0.0

    rates_count = con.execute("SELECT COUNT(*) FROM llm_cost_rates").fetchone()[0]
    assert rates_count >= 8
    con.close()


def test_peer_swarm_records_theories_to_lancedb(tmp_path):
    from lox.author.swarm_deficits import DeficitCluster, DeficitReport
    from lox.author.swarm_peer import SwarmPeerAgent
    from lox.db.theories import TheoryDocumentStore

    store = TheoryDocumentStore(str(tmp_path / "theories.lance"))
    peer = SwarmPeerAgent(
        peer_id="peer_1",
        provider="mock",
        db_path=str(tmp_path / "lox.duckdb"),
        theories_store=store,
    )
    rep = DeficitReport(generation=1, regime="BOOTSTRAP")
    cluster = DeficitCluster(
        cluster_id="slice_stalled_wait_fallback",
        kind="stalled_trajectory",
        label="Stall in wait_fallback",
        evidence="wait_fallback starvation faint loop",
    )
    peer.run_cycle(
        generation=1,
        deficit_report=rep,
        claimed_deficit=cluster,
        current_policy="",
        current_skills={},
    )
    hits = store.search_theories("wait_fallback starvation", doc_type="THEORY")
    assert len(hits) >= 1
    assert hits[0]["agent_role"] == "peer_1"
    assert "slice_stalled_wait_fallback" in hits[0]["content"]


def test_worker_prefix_replay_bytes():
    harness = NetHackHarness(max_steps=80)
    try:
        state = harness.reset(seed=999)
        for _ in range(35):
            state, done, _ = harness.step(Action.SEARCH)
            if done:
                break
        recorded_bytes = bytes(harness.action_bytes)
    finally:
        harness.close()
    assert len(recorded_bytes) >= 30

    policy_code = """
class Policy:
    def run(self, state):
        while True:
            state = yield Action.SEARCH
"""
    task = {
        "seed": 999,
        "run_id": "shard_eval_01",
        "role": "val-hum-law-fem",
        "max_steps": 20,
        "policy_code": policy_code,
        "macros_code": "",
        "target_functions": [],
        "replay_bytes": recorded_bytes[:20],
        "post_replay_max_steps": 20,
        "is_priority_seed": True,
        "enforce_trigger": False,
        "record_ticks": True,
    }

    res = run_single_episode(task)
    assert res.get("steps") is not None
    assert res.get("end_reason") is not None


def test_pass2_bug1_shards_paired_apples_to_apples() -> None:
    """Pass 2 Bug 1: 200-step shards must be paired strictly against baseline shards, never 25k full runs."""
    cand_runs = []
    base_runs = []

    for i in range(10):
        cand_runs.append(
            {
                "run_id": f"c_sh_{i}",
                "shard_id": f"sh_{i}",
                "seed": 100 + i,
                "is_shard": True,
                "depth": 1,
                "max_depth": 1,
                "score": 50,
                "turns": 200,
            }
        )
        base_runs.append(
            {
                "run_id": f"b_sh_{i}",
                "shard_id": f"sh_{i}",
                "seed": 100 + i,
                "is_shard": True,
                "depth": 1,
                "max_depth": 1,
                "score": 30,
                "turns": 200,
            }
        )

    for i in range(10):
        cand_runs.append(
            {
                "run_id": f"c_full_{i}",
                "seed": 200 + i,
                "is_shard": False,
                "depth": 2,
                "max_depth": 2,
                "score": 500,
                "turns": 5000,
            }
        )
        base_runs.append(
            {
                "run_id": f"b_full_{i}",
                "seed": 200 + i,
                "is_shard": False,
                "depth": 2,
                "max_depth": 2,
                "score": 450,
                "turns": 5000,
            }
        )

    base_runs.append(
        {
            "run_id": "b_full_100",
            "seed": 100,
            "is_shard": False,
            "depth": 5,
            "max_depth": 5,
            "score": 25000,
            "turns": 25000,
        }
    )

    res = evaluate_tournament_pair(cand_runs, base_runs)
    assert res["paired_count"] == 20
    assert res["wins"] == 20
    assert res["losses"] == 0
    assert res["mean_delta"] > 0.0
