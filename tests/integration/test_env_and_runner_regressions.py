"""Unit & adversarial regression tests for core environment, symbols, and worker pool."""

from __future__ import annotations

import lox_core
import nle.nethack as nh
import numpy as np
import pytest

from lox.author.workspace_tools import WorkspaceTools
from lox.datasets.download_experts import ingest_expert_runs_into_duckdb
from lox.datasets.symbols import SYMBOL_REGISTRY
from lox.db.run_store import RunStore
from lox.db.schema import connect_db, init_db
from lox.env.grid_utils import _numba_astar_next_step, astar_next_step
from lox.env.harness import NetHackHarness
from lox.env.state import GameState
from lox.env.types import (
    _CORPSE_MON_BY_GLYPH,
    _IS_ALTAR_GLYPH_LUT,
    _IS_BODY_LUT,
    _IS_CLOSED_DOOR_GLYPH_LUT,
    _IS_OBJECT_LUT,
    _IS_STATUE_LUT,
    _OBJ_INFO_BY_GLYPH,
    _STATUE_MON_BY_GLYPH,
)
from lox.lang.compiler import compile_policy_package
from lox.lang.sandbox import PolicyValidationError, validate_python_code
from lox.runner.pool import PersistentEvalPool


def test_corpse_and_statue_luts_fully_populated() -> None:
    """All 381 corpse glyphs and 381 statue glyphs resolve non-None monster & object info."""
    body_glyphs = [int(g) for g in np.nonzero(_IS_BODY_LUT)[0]]
    assert len(body_glyphs) == int(nh.NUMMONS)
    assert all(_CORPSE_MON_BY_GLYPH[g] is not None for g in body_glyphs)
    assert all(_OBJ_INFO_BY_GLYPH[g] is not None for g in body_glyphs)
    assert all(bool(_IS_OBJECT_LUT[g]) for g in body_glyphs)

    statue_glyphs = [int(g) for g in np.nonzero(_IS_STATUE_LUT)[0]]
    assert len(statue_glyphs) == int(nh.NUMMONS)
    assert all(_STATUE_MON_BY_GLYPH[g] is not None for g in statue_glyphs)
    assert all(_OBJ_INFO_BY_GLYPH[g] is not None for g in statue_glyphs)

    # Iterative prefix stripping in monster_info_by_name handles multi-modifier corpse strings
    jackal = GameState.monster_info_by_name("an uncursed partly eaten jackal corpse")
    assert jackal is not None
    assert jackal.name == "jackal"
    assert GameState.monster_info_by_name("a blessed corpse of a newt") is not None


def test_spellbook_not_closed_door_and_iron_chain_not_altar() -> None:
    """Spellbooks ('+') never trigger is_closed_door/frontier; iron chains ('_') never trigger altar."""
    spellbook_glyph = next(
        g
        for g in range(len(_OBJ_INFO_BY_GLYPH))
        if _OBJ_INFO_BY_GLYPH[g] is not None
        and _OBJ_INFO_BY_GLYPH[g].oclass == int(nh.SPBOOK_CLASS)  # type: ignore[union-attr]
    )
    chain_glyph = next(
        g
        for g in range(len(_OBJ_INFO_BY_GLYPH))
        if _OBJ_INFO_BY_GLYPH[g] is not None
        and _OBJ_INFO_BY_GLYPH[g].oclass == int(nh.CHAIN_CLASS)  # type: ignore[union-attr]
    )
    closed_door_glyph = int(np.nonzero(_IS_CLOSED_DOOR_GLYPH_LUT)[0][0])
    altar_glyph = int(np.nonzero(_IS_ALTAR_GLYPH_LUT)[0][0])

    h = NetHackHarness(max_steps=20)
    try:
        st = h.reset(seed=42)
        # Clear screen to known lit room floor '.' around (10, 20)
        st.chars[:, :] = ord("#")
        st.glyphs[:, :] = int(nh.GLYPH_CMAP_OFF)
        for y in range(8, 13):
            for x in range(18, 23):
                st.chars[y, x] = ord(".")
                st.glyphs[y, x] = int(nh.GLYPH_CMAP_OFF) + 19  # floor of a room

        # Place spellbook ('+') at (10, 20) and iron chain ('_') at (10, 21)
        st.chars[10, 20] = ord("+")
        st.glyphs[10, 20] = spellbook_glyph
        st.chars[10, 21] = ord("_")
        st.glyphs[10, 21] = chain_glyph
        # Place a real closed door at (9, 22) and a real altar at (11, 21)
        st.chars[9, 22] = ord("+")
        st.glyphs[9, 22] = closed_door_glyph
        st.chars[11, 21] = ord("_")
        st.glyphs[11, 21] = altar_glyph

        st.mem.reset()
        st.mem.update(st)
        st._altar_positions_cache = None

        assert st.is_closed_door(10, 20) is False
        assert st.terrain_at(10, 20) != "closed door"
        assert st.is_closed_door(9, 22) is True

        assert st.is_altar(10, 21) is False
        assert (10, 21) not in st.altar_positions
        assert st.is_altar(11, 21) is True
        assert (11, 21) in st.altar_positions

        # Unexplored frontier mask must NOT fire on the spellbook or lit interior tiles
        passable = np.zeros((21, 79), dtype=np.bool_)
        passable[8:13, 18:23] = True
        passable[9, 22] = False
        st.mem.current_floor.remembered_chars[:, :] = ord("#")
        st.mem.current_floor.remembered_chars[8:13, 18:23] = ord(".")
        st.mem.current_floor.remembered_chars[10, 20] = ord("+")  # spellbook char
        st.mem.current_floor.visited[:, :] = False

        frontier = st.unexplored_frontier_mask(
            passable_mask=passable, include_doors=True
        )
        # (10, 19) borders spellbook (10, 20) ONLY -> must NOT be frontier
        assert bool(frontier[10, 19]) is False
        # (9, 21) borders real closed door (9, 22) -> MUST be frontier
        assert bool(frontier[9, 21]) is True
        # With include_doors=False, closed door neighbor drops out too
        frontier_no_doors = st.unexplored_frontier_mask(
            passable_mask=passable, include_doors=False
        )
        assert bool(frontier_no_doors[9, 21]) is False
    finally:
        h.close()


def test_astar_no_oscillation_adjacent_to_impassable_target() -> None:
    """Both Rust and Numba A* return (0, 0) when adjacent to an impassable target and match identically."""
    passable = np.ones((7, 7), dtype=np.bool_)
    passable[3, 4] = False  # Closed door / boulder

    # Adjacent at (3, 3) -> must stop with (0, 0), zero sideways oscillation
    assert lox_core.fast_astar_next_step(passable, 3, 3, 3, 4, True) == (0, 0)
    assert _numba_astar_next_step(passable, 3, 3, 3, 4, True) == (0, 0)
    assert astar_next_step(passable, 3, 3, 3, 4, True) == (0, 0)

    # 2 tiles away at (3, 2) -> approaches to (3, 3)
    assert lox_core.fast_astar_next_step(passable, 3, 2, 3, 4, True) == (0, 1)
    assert _numba_astar_next_step(passable, 3, 2, 3, 4, True) == (0, 1)

    # Completely walled off target -> (0, 0)
    passable[:, 3] = False
    assert lox_core.fast_astar_next_step(passable, 3, 1, 3, 5, True) == (0, 0)
    assert _numba_astar_next_step(passable, 3, 1, 3, 5, True) == (0, 0)


def test_symbol_registry_dedup_descr_and_normalization() -> None:
    """SYMBOL_REGISTRY indexes oc_descr, strips enchantments/corpses, and deduplicates search_items."""
    elven_arrow = SYMBOL_REGISTRY.query_item("runed arrow")
    assert elven_arrow is not None
    assert elven_arrow["descr"] == "runed arrow"

    sword = SYMBOL_REGISTRY.query_item("+1 long sword")
    assert sword is not None
    assert "long sword" in sword["name"]

    newt = SYMBOL_REGISTRY.query_monster("newt corpse")
    assert newt is not None
    assert newt["name"] == "newt"

    hits = SYMBOL_REGISTRY.search_items("wand of digging", limit=10)
    ids = [h["id"] for h in hits]
    assert len(ids) == len(set(ids))
    assert len(ids) >= 1


def test_sandbox_import_lox_actions_two_level_skills_dataclass_and_numpy_worker() -> (
    None
):
    """Verifies import lox.env.actions, 2-level intra-domain skills, inner @dataclass, and NumPy in worker pool."""
    # 1. `import lox.env.actions` passes AST validation; `lox.lang.contracts` is rejected
    pol_import = """import lox.env.actions
class Policy:
    def step(self, state):
        return lox.env.actions.Action.WAIT
"""
    validate_python_code(pol_import)
    compiled_imp = compile_policy_package(pol_import)
    assert compiled_imp.create_runner() is not None

    with pytest.raises(PolicyValidationError):
        validate_python_code(
            "from lox.lang.contracts import GoalIntent\nclass Policy:\n    def step(self, s): return '.'\n"
        )

    # 2. 2-level intra-domain skills compile without false dependency cycles
    skills_2lvl = {
        "combat/utils": "def base_val():\n    return 1\n",
        "combat/core": "from skills.combat.utils import base_val\ndef core_val():\n    return base_val() + 1\n",
        "combat/tactics": (
            "from skills.combat.core import core_val\n"
            "from lox.env.actions import Action\n"
            "def pick(state):\n"
            "    return Action.WAIT if core_val() == 2 else Action.SEARCH\n"
        ),
    }
    pol_2lvl = (
        "from skills.combat.tactics import pick\n"
        "class Policy:\n"
        "    def step(self, state):\n"
        "        return pick(state)\n"
    )
    comp_2lvl = compile_policy_package(pol_2lvl, skills=skills_2lvl)
    assert comp_2lvl._skill_order == ["combat/utils", "combat/core", "combat/tactics"]

    # 3. Inner-method `@dataclass` and NumPy reductions work inside spawned worker processes
    pol_np_dc = """import numpy as np
from dataclasses import dataclass
from lox.env.actions import Action

class Policy:
    def step(self, state):
        @dataclass
        class LocalMove:
            score: float

        arr = np.array([1, 2, 3], dtype=np.int32)
        val = float(arr.sum() + arr.mean() + arr.min() + arr.max() + arr.std() + arr.var() + arr.prod())
        _ = (arr.any(), arr.all(), arr.clip(0, 2), str(arr), repr(arr))
        mv = LocalMove(score=val)
        return Action.SEARCH if mv.score > 0 else Action.WAIT
"""
    pool = PersistentEvalPool(workers=1, max_steps=10)
    try:
        runs = pool.evaluate(
            policy_code=pol_np_dc,
            seeds=[11, 12],
            max_steps=10,
            cohort_id="np_worker_test",
        )
        assert len(runs) == 2
        assert all(r.terminal_reason != "exception" for r in runs)
    finally:
        pool.close()


def test_workspace_tools_skill_write_and_validate(tmp_path) -> None:
    """Verifies WorkspaceTools edits & smoke-validates multi-file packages cleanly."""
    db_p = str(tmp_path / "tools_ws.duckdb")
    ws_dir = tmp_path / "ws"
    ws_dir.mkdir(parents=True, exist_ok=True)
    (ws_dir / "policy.py").write_text(
        "import skills.goals.explore as explore\n"
        "class Policy:\n"
        "    def step(self, state):\n"
        "        return explore._search_fallback(state)\n",
        encoding="utf-8",
    )
    (ws_dir / "skills" / "goals").mkdir(parents=True, exist_ok=True)
    (ws_dir / "skills" / "goals" / "explore.py").write_text(
        "from lox.env.actions import Action\n"
        "def _search_fallback(state):\n"
        "    return Action.SEARCH\n",
        encoding="utf-8",
    )
    tools = WorkspaceTools(
        workspace_dir=ws_dir, run_store=RunStore(db_path=db_p), smoke_steps=20
    )
    assert "skills/goals/explore.py" in tools.list_files()
    res = tools.write_file(
        "skills/goals/explore.py",
        "from lox.env.actions import Action\n"
        "def _search_fallback(state):\n"
        "    return Action.WAIT if state.step_count % 2 else Action.SEARCH\n",
    )
    assert res.ok is True, res.format_summary()


def test_download_experts_writes_zero_synthetic_ticks(tmp_path) -> None:
    """ingest_expert_runs_into_duckdb must never synthesize dumplog or nle_ref_trace expert_ticks."""
    db_p = str(tmp_path / "exp_clean.duckdb")
    init_db(db_p).close()
    res = ingest_expert_runs_into_duckdb(db_path=db_p, max_ascensions=0, force=True)
    assert res["expert_runs"] == 0
    con = connect_db(db_p, read_only=True)
    try:
        n_ticks = con.execute("SELECT COUNT(*) FROM expert_ticks").fetchone()[0]
        assert n_ticks == 0
    finally:
        con.close()


def test_compute_adaptive_step_budget_and_pool_expansion(monkeypatch) -> None:
    """Verifies adaptive dlvl/branch step budget math and dynamic `harness.max_steps` expansion."""
    from dataclasses import dataclass

    import lox.runner.pool as pool_mod
    from lox.runner.pool import PersistentEvalPool, compute_adaptive_step_budget
    from scripts.run_lox import parse_args

    assert (
        compute_adaptive_step_budget(
            10_000, max_depth=10, dungeons_visited=3, steps_per_dlvl=0
        )
        == 10_000
    )
    assert (
        compute_adaptive_step_budget(
            10_000,
            max_depth=1,
            dungeons_visited=1,
            steps_per_dlvl=2_500,
            hard_max_steps=100_000,
        )
        == 10_000
    )
    assert (
        compute_adaptive_step_budget(
            10_000,
            max_depth=5,
            dungeons_visited=1,
            steps_per_dlvl=2_500,
            hard_max_steps=100_000,
        )
        == 20_000
    )
    assert (
        compute_adaptive_step_budget(
            10_000,
            max_depth=5,
            dungeons_visited=2,
            steps_per_dlvl=2_500,
            hard_max_steps=100_000,
        )
        == 22_500
    )
    assert (
        compute_adaptive_step_budget(
            10_000,
            max_depth=50,
            dungeons_visited=4,
            steps_per_dlvl=2_500,
            hard_max_steps=100_000,
        )
        == 100_000
    )

    @dataclass
    class _FakeState:
        step_count: int
        turn: int
        depth: int
        dungeon_num: int = 0
        y: int = 5
        x: int = 5
        hp: int = 10
        max_hp: int = 10
        ac: int = 10
        xp_level: int = 1
        score: int = 0
        hunger_state: int = 1
        message: str = ""
        gold: int = 0
        encumbrance: int = 0
        inventory: tuple = ()

    class _FakeHarness:
        def __init__(self, max_steps: int) -> None:
            self.max_steps = max_steps
            self.step_count = 0
            self.done = False
            self.action_bytes = bytearray()
            self.step_byte_offsets = [0]
            self.seed = 0

        def reset(self, seed: int) -> _FakeState:
            self.seed = int(seed)
            self.step_count = 0
            self.done = False
            self.action_bytes = bytearray()
            self.step_byte_offsets = [0]
            return _FakeState(step_count=0, turn=0, depth=1)

        def step(self, _act):
            self.step_count += 1
            self.action_bytes.append(ord("."))
            self.step_byte_offsets.append(len(self.action_bytes))
            # Seed 2 descends to depth=2 at step 2 and depth=3 at step 4; seed 1 stays at depth=1
            depth = 1
            if self.seed == 2:
                depth = (
                    3 if self.step_count >= 4 else (2 if self.step_count >= 2 else 1)
                )
            truncated = self.step_count >= self.max_steps
            self.done = truncated
            return (
                _FakeState(
                    step_count=self.step_count, turn=self.step_count, depth=depth
                ),
                self.done,
                {"action_name": "WAIT", "truncated": truncated},
            )

    monkeypatch.setattr(
        pool_mod,
        "_get_worker_harness",
        lambda role, max_steps, benchmark="nethack": _FakeHarness(max_steps),
    )

    pool = PersistentEvalPool(
        workers=1,
        max_steps=5,
        steps_per_dlvl=6,
        hard_max_steps=17,
    )
    try:
        runs = pool.evaluate(
            policy_code=(
                "from lox.env.actions import Action\n"
                "class Policy:\n"
                "    def step(self, s): return Action.WAIT\n"
            ),
            seeds=[1, 2],
            cohort_id="adapt_test",
        )
        by_seed = {r.seed: r for r in runs}
        assert by_seed[1].steps == 5
        assert by_seed[1].primary_metric == 1.0
        assert by_seed[1].terminal_reason == "horizon"
        # Seed 2 reaches depth=3 (+2 progress -> 5 + 2*6 = 17 steps!)
        assert by_seed[2].steps == 17
        assert by_seed[2].primary_metric == 3.0
        assert by_seed[2].terminal_reason == "horizon"
    finally:
        pool.close()

    args = parse_args(["--steps-per-dlvl", "3000", "--hard-max-steps", "80000"])
    assert int(args.steps_per_dlvl) == 3000
    assert int(args.hard_max_steps) == 80000
