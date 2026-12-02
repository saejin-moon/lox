"""Domain-scoped tests for LOX."""

from __future__ import annotations

from lox.author.tools import AuthorToolRegistry
from lox.db.logger import BatchDatabaseLogger
from lox.db.schema import connect_db, init_db
from lox.db.summarizer import (
    compute_function_stats,
    mark_outlier_good_runs,
    summarize_episode_ticks,
)
from lox.engine.hypothesis import progression_metric
from lox.env.harness import NetHackHarness
from lox.lang.compiler import compile_policy_package
from lox.lang.validator import (
    audit_policy_ast_hygiene,
)


def test_rle_summarizer_and_outlier_good_marker():
    ticks = [
        {
            "run_id": "r1",
            "turn": 1,
            "step_idx": 1,
            "depth": 1,
            "dungeon_num": 0,
            "hp": 16,
            "max_hp": 16,
            "ac": 6,
            "xp_level": 1,
            "hunger_state": 1,
            "y": 10,
            "x": 20,
            "action_name": "SEARCH",
            "raw_key": ord("s"),
            "active_function": "explore",
            "message": "Hello Valkyrie!",
            "screen_ascii": "",
        },
        {
            "run_id": "r1",
            "turn": 2,
            "step_idx": 2,
            "depth": 2,
            "dungeon_num": 0,
            "hp": 14,
            "max_hp": 16,
            "ac": 3,
            "xp_level": 2,
            "hunger_state": 1,
            "y": 10,
            "x": 21,
            "action_name": "DOWN",
            "raw_key": ord(">"),
            "active_function": "explore",
            "message": "You descend the stairs.",
            "screen_ascii": "",
        },
        {
            "run_id": "r1",
            "turn": 3,
            "step_idx": 3,
            "depth": 2,
            "dungeon_num": 0,
            "hp": 4,
            "max_hp": 16,
            "ac": 3,
            "xp_level": 2,
            "hunger_state": 2,
            "y": 10,
            "x": 21,
            "action_name": "NORTH",
            "raw_key": ord("k"),
            "active_function": "combat",
            "message": "The gnome hits! You are beginning to feel hungry.",
            "screen_ascii": "",
        },
    ]
    summary_digest, game_log, milestones = summarize_episode_ticks(ticks)
    assert "Overview:" in summary_digest
    assert "Phase Timeline (RLE):" in summary_digest
    assert "Key Inflections:" in summary_digest
    assert "D1->D2" in summary_digest
    assert "The gnome hits!" in game_log
    assert milestones["max_depth"] == 2
    assert milestones["best_ac"] == 3

    # Test statistical outlier marker (`is_outlier_good`) and Ochiai/Liblit function stats
    runs = []
    for i in range(20):
        is_star = i == 19
        runs.append(
            {
                "run_id": f"run_{i}",
                "seed": 100 + i,
                "depth": 9 if is_star else 1,
                "max_depth": 9 if is_star else 1,
                "score": 4500 if is_star else 50,
                "turns": 800 if is_star else 90,
                "steps": 800 if is_star else 90,
                "xp_level": 6 if is_star else 1,
                "final_hp": 25 if is_star else 0,
                "max_hp": 40 if is_star else 16,
                "final_ac": -2 if is_star else 6,
                "gold": 100 if is_star else 0,
                "hunger_state": 1,
                "end_reason": "ended on Dlvl 9" if is_star else "killed by a jackal",
                "death_message": "killed by a jackal",
                "summary_digest": summary_digest,
                "game_log": game_log,
                "milestones_json": "{}",
                "functions_triggered": (
                    {"explore": 10, "combat": 5, "forge_excalibur": 2}
                    if is_star
                    else {"explore": 10, "bad_panic": 4}
                ),
                "function_turns": (
                    {"explore": 500, "combat": 200, "forge_excalibur": 100}
                    if is_star
                    else {"explore": 60, "bad_panic": 30}
                ),
                "action_bytes": b"....",
                "ticks": ticks,
            }
        )

    mark_outlier_good_runs(runs)
    assert runs[19]["is_outlier_good"] is True
    assert runs[19]["outlier_zscore"] > 2.0
    assert sum(1 for r in runs if r["is_outlier_good"]) == 1

    fn_stats = compute_function_stats("batch_test", runs)
    by_name = {f["function_name"]: f for f in fn_stats}
    assert by_name["forge_excalibur"]["ochiai_good_score"] == 1.0
    assert by_name["bad_panic"]["liblit_fail_importance"] > 0.0


def test_stall_cause_classification_and_progression_metrics():
    from lox.db.summarizer import summarize_episode_ticks

    # Simulate ticks with pet displacement loop
    pet_ticks = [
        {
            "turn": t,
            "step_idx": t,
            "depth": 1,
            "dungeon_num": 0,
            "hp": 16,
            "max_hp": 16,
            "energy": 2,
            "ac": 6,
            "xp_level": 1,
            "score": 0,
            "hunger_state": 1,
            "condition_mask": 0,
            "y": 10,
            "x": 20 if t % 2 == 0 else 21,
            "action_name": "E" if t % 2 == 0 else "W",
            "raw_key": ord("l") if t % 2 == 0 else ord("h"),
            "active_function": "explore",
            "message": "You swap places with your kitten." if t % 2 == 0 else "",
        }
        for t in range(1, 55)
    ]
    digest, _, milestones = summarize_episode_ticks(pet_ticks)
    assert "pet displacement loop" in digest
    assert "unique_tiles_d1" in milestones
    assert milestones["unique_tiles_d1"] == 2

    # Verify progression metric rewards stairs discovery and unique tiles
    run_stalled = {
        "max_depth": 1,
        "score": 0,
        "xp_level": 1,
        "final_ac": 6,
        "unique_tiles": 2,
        "stairs_down_found": False,
    }
    run_explored = {
        "max_depth": 1,
        "score": 0,
        "xp_level": 1,
        "final_ac": 6,
        "unique_tiles": 50,
        "stairs_down_found": True,
    }
    assert progression_metric(run_explored) > progression_metric(run_stalled) + 0.15


def test_domain_agnostic_stagnation_ratio():
    """Verify that Tail Stagnation Ratio correctly measures post-progress stalls."""
    # Run progresses up to turn 20, then stalls from turn 21 to 100 on existing coordinates
    ticks = []
    for t in range(1, 22):
        ticks.append(
            {
                "turn": t,
                "depth": 1,
                "xp_level": 1,
                "score": t * 10,
                "y": 10,
                "x": t,
                "active_function": "explore",
                "action_name": "E",
            }
        )
    for t in range(22, 101):
        ticks.append(
            {
                "turn": t,
                "depth": 1,
                "xp_level": 1,
                "score": 210,
                "y": 10,
                "x": 20 if t % 2 == 0 else 21,
                "active_function": "explore",
                "action_name": "E",
            }
        )
    digest, glog, milestones = summarize_episode_ticks(ticks)
    assert milestones["last_progress_turn"] == 21
    assert milestones["stagnation_turns"] == 79
    assert milestones["stagnation_ratio"] == 0.79
    assert milestones["top_stagnation_fn"] == "explore"


def test_state_recurrence_limit_cycle():
    """Verify that Recurrence Rate identifies compact limit cycles (oscillations)."""
    # 50 ticks oscillating between 2 coordinates
    cycling_ticks = [
        {
            "turn": t,
            "depth": 1,
            "score": 10,
            "y": 5,
            "x": 5 if t % 2 == 0 else 6,
            "active_function": "wander",
        }
        for t in range(1, 51)
    ]
    _, _, ms_cycling = summarize_episode_ticks(cycling_ticks)
    # Recurrence = 1 - 2/50 = 0.96
    assert ms_cycling["recurrence_rate"] >= 0.90

    # 50 ticks visiting 40 unique coordinates
    exploring_ticks = [
        {
            "turn": t,
            "depth": 1,
            "score": t * 10,
            "y": t,
            "x": t,
            "active_function": "wander",
        }
        for t in range(1, 51)
    ]
    _, _, ms_exploring = summarize_episode_ticks(exploring_ticks)
    # With continuous discovery, last_progress_turn is 50, so stagnant ticks is 1 (< 40) => 0.0
    assert ms_exploring["recurrence_rate"] == 0.0


def test_livelock_failure_attribution():
    """Verify that timeout/max_steps failures attribute blame to the livelock sink function."""
    runs = [
        {
            "run_id": f"r_{i}",
            "seed": i,
            "max_depth": 1,
            "end_reason": "max_steps",
            "triggered_functions": '{"explore_level": 10, "handle_nutrition": 2}',
            "fn_turns": '{"explore_level": 900, "handle_nutrition": 10}',
            "milestones": {
                "stagnation_ratio": 0.85,
                "top_stagnation_fn": "explore_level",
                "stagnation_fn_turns": {"explore_level": 850, "handle_nutrition": 5},
            },
            "last_active_function": "handle_nutrition",
        }
        for i in range(10)
    ]
    fn_stats = compute_function_stats("b_livelock_test", runs)
    explore_stat = next(fs for fs in fn_stats if fs["function_name"] == "explore_level")
    nutrition_stat = next(
        fs for fs in fn_stats if fs["function_name"] == "handle_nutrition"
    )

    # explore_level was the livelock sink (850/855 stagnant turns), so it must absorb the failures!
    assert explore_stat["death_rate_while_active"] == 1.0
    assert explore_stat["liblit_failure_score"] > 0.5
    assert explore_stat["stagnation_turns"] == 8500
    assert explore_stat["stagnation_share"] > 0.95
    assert explore_stat["livelock_score"] > 0.80

    # handle_nutrition only took 5 stagnant turns and was NOT the livelock sink
    assert nutrition_stat["death_rate_while_active"] == 0.0
    assert nutrition_stat["liblit_failure_score"] == 0.0


def test_autonomous_intelligence_and_deductive_parity_overhaul(tmp_path):
    """Verify core tracer attribution, skill isolation, AST splicing, and lossless ticks persistence."""

    from lox.db.schema import connect_db, init_db
    from lox.db.summarizer import summarize_episode_ticks
    from lox.lang.validator import (
        normalize_mode,
        splice_functions_into_policy,
    )

    # 1. Mode normalization (CREATE, WRITE, REFACTOR)
    assert normalize_mode("FULL_WRITE") == "CREATE"
    assert normalize_mode("CREATE") == "CREATE"
    assert normalize_mode("FUNC_MOD_ADD") == "WRITE"
    assert normalize_mode("WRITE") == "WRITE"
    assert normalize_mode("STRUCTURAL_REFACTOR") == "REFACTOR"
    assert normalize_mode("REFACTOR") == "REFACTOR"

    # 2. ExecutionTracer attributes active turns to specialist called by dispatch()
    pol_dispatch = """
class Policy:
    def handle_combat(self, state):
        if state.turn < 2:
            return Action.WAIT
        return None

    def explore_level(self, state):
        return Action.SEARCH

    def dispatch(self, state):
        act = self.handle_combat(state)
        if act is not None:
            return act
        return self.explore_level(state)

    def run(self, state):
        while True:
            act = self.dispatch(state)
            state = yield act
"""
    compiled = compile_policy_package(pol_dispatch)
    h = NetHackHarness(max_steps=10)
    try:
        st = h.reset(seed=42)
        runner = compiled.create_runner()
        act1, fn1 = runner.next_action(st)
        st, _, _ = h.step(act1)
        assert fn1 == "handle_combat"
        assert runner.tracer.fn_turns.get("handle_combat", 0) == 1
        assert runner.tracer.fn_turns.get("dispatch", 0) == 0
    finally:
        h.close()

    # 3. Scoped skills isolation across runner instances
    skill_v1 = """
def custom_skill_step(policy, state):
    return Action.WAIT
"""
    skill_v2 = """
def custom_skill_step(policy, state):
    return Action.SEARCH
"""
    pol_with_skill = """
from skills.nav_mod import custom_skill_step

class Policy:
    def run(self, state):
        while True:
            state = yield custom_skill_step(self, state)
"""
    comp1 = compile_policy_package(pol_with_skill, skills={"nav_mod": skill_v1})
    comp2 = compile_policy_package(pol_with_skill, skills={"nav_mod": skill_v2})
    h = NetHackHarness(max_steps=10)
    try:
        st = h.reset(seed=42)
        r1 = comp1.create_runner()
        a1, _ = r1.next_action(st)
        r2 = comp2.create_runner()
        a2, _ = r2.next_action(st)
        assert a1 != a2
    finally:
        h.close()

    # 4. In-place AST constant splicing & deduplication + AST hygiene warnings
    dup_policy = """
SAFE_LIST = ("lichen",)
SAFE_LIST = ("lichen", "newt")

class Policy:
    def __init__(self):
        self.x = 1

    def dead_helper(self, state):
        return Action.WAIT

    def run(self, state):
        while True:
            state = yield Action.SEARCH
"""
    warns = audit_policy_ast_hygiene(dup_policy)
    assert any("SAFE_LIST" in w for w in warns)
    assert any("dead_helper" in w for w in warns)

    patch_const = """
SAFE_LIST = ("lichen", "newt", "gecko")

def run(self, state):
    while True:
        state = yield Action.WAIT
"""
    spliced_const, _ = splice_functions_into_policy(dup_policy, patch_const)
    assert spliced_const.count("SAFE_LIST =") == 1
    assert "gecko" in spliced_const

    # 5. Episode tick summarization & lossless ticks persistence
    raw_ticks = [
        {
            "turn": i,
            "depth": 1,
            "hp": 10,
            "max_hp": 14,
            "ac": 9,
            "xp_level": 1,
            "y": 10,
            "x": 10 + (i % 2),
            "action_name": "SEARCH" if i % 2 == 0 else "WAIT",
            "active_function": "handle_combat",
            "message": "The little dog bites!" if i == 4 else "",
            "visible_monsters": "little dog@(10,11)[pet,d1]",
            "inventory_summary": "a:2 food rations, d:a potion of healing",
        }
        for i in range(1, 6)
    ]
    digest_str, game_log_str, ms_dict = summarize_episode_ticks(raw_ticks)
    assert "action_counts" in ms_dict
    assert ms_dict["action_counts"]["SEARCH"] == 2

    sample_runs = [
        {
            "run_id": "r_combat_1",
            "seed": 301,
            "depth": 2,
            "max_depth": 2,
            "final_xp_level": 2,
            "final_hp": 0,
            "final_max_hp": 16,
            "final_ac": 9,
            "turns": 120,
            "steps": 120,
            "last_active_function": "handle_combat",
            "end_reason": "killed by a little dog",
            "death_message": "You are killed by a little dog.",
            "game_log": "[T118 D2 N] You hit the little dog.\n[T120 D2 N] The little dog bites! You die...",
            "summary_digest": digest_str,
            "milestones": {
                **ms_dict,
                "final_inventory": "a:2 food rations, d:a potion of healing",
            },
            "ticks": raw_ticks,
        }
    ]
    db_file = str(tmp_path / "lossless.duckdb")
    con = init_db(db_file)
    con.close()
    logger = BatchDatabaseLogger(db_file)
    logger.save_batch(
        batch_id="champ_test_01",
        generation=1,
        mode="SWARM",
        parent_policy_id="none",
        candidate_policy_id="pol_champ_01",
        target_functions=["handle_combat"],
        runs=sample_runs,
        episodes_discarded=0,
        batch_metrics={"avg_depth": 2.0, "max_depth": 2},
        verdict={"passed": True, "mean_delta": 0.1},
    )
    con = connect_db(db_file, read_only=True)
    try:
        champ_ticks_cnt = con.execute("SELECT COUNT(*) FROM champion_ticks").fetchone()[
            0
        ]
        inv_val = con.execute(
            "SELECT inventory_summary FROM champion_ticks LIMIT 1"
        ).fetchone()[0]
        assert champ_ticks_cnt == 5
        assert "potion of healing" in inv_val
    finally:
        con.close()


def test_confinement_stall_detects_multi_leaf_oscillation():
    from lox.db.summarizer import summarize_episode_ticks

    # Simulate 200 turns of E/W oscillation + periodic SEARCH on Dlvl 1 across <= 20 tiles
    # Each consecutive single-function segment is <= 10 steps (so old single-seg check misses it)
    ticks = []
    for i in range(200):
        cycle = i % 12
        if cycle < 5:
            fn, act = "explore_ew_leaf", "EAST"
        elif cycle < 9:
            fn, act = "explore_ew_leaf", "WEST"
        else:
            fn, act = "search_budget_leaf", "SEARCH"
        y = 10 + (i % 4)
        x = 20 + (i % 5)
        ticks.append(
            {
                "turn": i + 1,
                "step_idx": i,
                "depth": 1,
                "dungeon_num": 0,
                "hp": 14,
                "max_hp": 14,
                "ac": 9,
                "xp_level": 1,
                "y": y,
                "x": x,
                "action_name": act,
                "raw_key": ord("s") if act == "SEARCH" else ord("l"),
                "active_function": fn,
                "score": 10,
                "message": "",
            }
        )

    digest, _log, milestones = summarize_episode_ticks(ticks)
    assert "CONFINEMENT_STALL" in digest
    assert "Stalls: None" not in digest
    assert milestones["stall_count"] >= 1
    assert "explore_ew_leaf" in milestones["stall_functions"]


def test_floor_aware_summarizer_and_killers():
    ticks = []
    # Walk on floor 1 then descend to floor 2 and revisit same (10, 20) coordinates
    for i in range(1, 31):
        d = 1 if i <= 15 else 2
        y = 10
        x = 20 + (i % 4)
        ticks.append(
            {
                "turn": i,
                "step_idx": i,
                "depth": d,
                "dungeon_num": 0,
                "hp": 10,
                "max_hp": 10,
                "ac": 10,
                "xp_level": 1,
                "score": i,
                "y": y,
                "x": x,
                "action_name": "EAST",
                "active_function": "explore",
                "message": "",
            }
        )
    digest, _log, ms = summarize_episode_ticks(ticks)
    assert "CONFINEMENT_STALL" not in digest
    assert ms["max_depth"] == 2


def test_benchmark_expert_parity_populated_db(tmp_path):
    db_path = str(tmp_path / "parity.duckdb")
    init_db(db_path).close()
    con = connect_db(db_path, read_only=False)
    try:
        con.execute(
            """
            INSERT INTO expert_runs (run_id, source, player, role, depth, max_depth, score, turns, summary_digest)
            VALUES ('exp_1', 'nao', 'alice', 'Val', 12, 12, 50000, 12000, 'Ascended cleanly')
            """
        )
    finally:
        con.close()

    reg = AuthorToolRegistry(db_path=db_path)
    out, status = reg.benchmark_expert_parity(top_n=5)
    assert status == "parity ok"
    assert "exp_1" in out
    assert "Ascended cleanly" in out
