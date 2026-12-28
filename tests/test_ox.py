"""Comprehensive standalone tests for OX (zero imports from legacy code)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ox.actions import Action, encode_action, extcmd, seq
from ox.archive import ParetoArchive
from ox.autodiff import compute_autodiff
from ox.env import NetHackEnv, bfs_distances, path_step
from ox.gate import run_adaptive_gate
from ox.llm import ModelConfig, compact_messages, normalize_assistant_message
from ox.loop import OxConfig, OxEngine
from ox.pool import EvalPool
from ox.sandbox import (
    STARTER_POLICY,
    compile_policy,
    materialize_bundle,
    validate_workspace,
)
from ox.store import OxStore, validate_readonly_sql
from ox.tools import OxTools
from ox.types import EpisodeRecord, PolicyBundle, VectorScore


def test_zero_legacy_imports() -> None:
    root = Path(__file__).resolve().parent.parent / "ox"
    for p in root.rglob("*.py"):
        txt = p.read_text(encoding="utf-8")
        assert "import lox" not in txt, f"Found legacy import in {p}"
        assert "from lox" not in txt, f"Found legacy import in {p}"


def test_actions_and_bfs() -> None:
    b, nm = encode_action(Action.DOWN)
    assert b == b">" and nm == "DOWN"
    b2, nm2 = encode_action(seq(Action.OPEN, (-1, 0)))
    assert b2 == b"ok" and "OPEN" in nm2
    assert extcmd("pray") == b"#pray\n"
    b3, nm3 = encode_action(seq(Action.PRAY, "y"))
    assert b3 == b"#pray\ny" and nm3 == "PRAY"
    b4, nm4 = encode_action(True)
    assert b4 == b"." and nm4 == "WAIT"

    import numpy as np

    grid = np.ones((5, 5), dtype=bool)
    grid[2, :4] = False
    d = bfs_distances(grid, (0, 0), allow_diagonal=False)
    assert d[4, 0] > 0
    st = path_step(grid, (0, 0), (4, 0), allow_diagonal=False)
    assert st != (0, 0)


def test_sql_guard_and_store(tmp_path: Path) -> None:
    assert validate_readonly_sql("SELECT * FROM runs") is None
    assert validate_readonly_sql("SHOW TABLES") is None
    assert validate_readonly_sql("DESCRIBE runs") is None
    assert validate_readonly_sql("DROP TABLE runs") is not None
    assert validate_readonly_sql("SELECT 1; SELECT 2") is not None
    assert validate_readonly_sql("SELECT * FROM read_text('/etc/passwd')") is not None
    assert validate_readonly_sql("SELECT * FROM duckdb_databases()") is not None
    assert validate_readonly_sql("SELECT * FROM sqlite_master") is not None
    assert validate_readonly_sql("SELECT * FROM information_schema.tables") is not None
    assert validate_readonly_sql("SELECT /* a /* b */ c */ 1; DROP TABLE runs") is not None
    assert validate_readonly_sql("SELECT $$ ; $$ ; DROP TABLE runs") is not None
    assert validate_readonly_sql('SELECT * FROM "read_text"(\'/etc/passwd\')') is not None

    store = OxStore(str(tmp_path / "ox.duckdb"))
    ep = EpisodeRecord(
        run_id="r1",
        policy_hash="abc",
        seed=1,
        depth=3.0,
        score=200.0,
        xp_level=3,
        dungeons_seen=2,
        steps=120,
        turns=110,
        terminal_reason="death",
        end_state={"dungeon_num": 2, "hunger_state": 1, "death_cause": "killed by a gnome"},
        action_hist={"DOWN": 2, "PICKUP": 5},
        exception_msg="",
    )
    store.save_runs([ep], cohort_id="c1", generation=1, store_replay=False)
    got = store.get_run("r1")
    assert got is not None and got.depth == 3.0 and got.end_state["dungeon_num"] == 2
    out = store.query_sql("SELECT run_id, depth FROM runs")
    assert "r1" in out
    assert "runs" in store.query_sql("SHOW TABLES")
    assert "run_id" in store.query_sql("DESCRIBE runs")


def test_autodiff_surfaces_dungeon_and_untouched_verbs() -> None:
    eps = [
        EpisodeRecord(
            run_id=f"w{i}",
            policy_hash="h",
            seed=i,
            depth=1.0,
            score=10.0,
            xp_level=1,
            dungeons_seen=1,
            steps=50,
            turns=45,
            terminal_reason="death",
            end_state={"dungeon_num": 2, "hunger_state": 4, "death_cause": "killed by a gnome"},
            action_hist={"DOWN": 0},
        )
        for i in range(4)
    ] + [
        EpisodeRecord(
            run_id=f"b{i}",
            policy_hash="h",
            seed=10 + i,
            depth=5.0,
            score=500.0,
            xp_level=4,
            dungeons_seen=2,
            steps=300,
            turns=280,
            terminal_reason="horizon",
            end_state={"dungeon_num": 0, "hunger_state": 1, "death_cause": ""},
            action_hist={"DOWN": 4, "PICKUP": 8},
        )
        for i in range(4)
    ]
    report = compute_autodiff(eps, top_k=8)
    assert "end.dungeon_num" in report
    assert "end.hunger_state" in report
    assert "Untouched verbs" in report
    assert "QUAFF" in report

    # Mixed types in end_state & extcmd PRAY counting must not crash or miss verbs
    mixed = [
        EpisodeRecord(
            run_id=f"m{i}",
            policy_hash="h",
            seed=i,
            depth=float(i),
            score=float(i * 10),
            xp_level=1,
            dungeons_seen=1,
            steps=20,
            turns=18,
            terminal_reason="death",
            end_state={"mixed_field": i if i % 2 == 0 else "none"},
            action_hist={"PRAY": 1} if i == 3 else {},
        )
        for i in range(4)
    ]
    mixed_md = compute_autodiff(mixed, top_k=8)
    assert "PRAY:1" in mixed_md


def test_pareto_archive_niches_and_floor(tmp_path: Path) -> None:
    store = OxStore(str(tmp_path / "arch.duckdb"))
    base = PolicyBundle(policy_code=STARTER_POLICY)
    arch = ParetoArchive(store, base)
    v_base = VectorScore(3.0, 6.0, 300.0, 3.0, 1.2, 0.0, 0.0, base.total_sloc, 20)
    arch.promote_trunk(base, v_base, generation=1, mode="PATCH")

    xp_b = PolicyBundle(policy_code=STARTER_POLICY + "\n# XP_NICHE\n")
    v_xp = VectorScore(2.6, 5.0, 900.0, 5.0, 2.0, 0.0, 0.0, xp_b.total_sloc, 20)
    inserted = arch.maybe_insert_niches(xp_b, v_xp, generation=2)
    assert "highest_xp_score" in inserted
    assert "broadest" in inserted
    assert arch.choose_parent("highest_xp_score").policy_hash == xp_b.policy_hash

    low_b = PolicyBundle(policy_code=STARTER_POLICY + "\n# LOW\n")
    arch.slots["deepest"] = type(arch.trunk)("deepest", low_b, VectorScore(1.5, 2.0, 10.0, 1.0, 1.0, 0.0, 0.0, 10, 10), 2)
    # Quality floor blocks choosing <0.75 * trunk
    assert arch.choose_parent("deepest").slot_key == "trunk"


def test_live_nle_env_sandbox_and_pool(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    b = PolicyBundle(policy_code=STARTER_POLICY)
    materialize_bundle(b, ws)
    res = validate_workspace(ws, smoke_steps=30)
    assert res.ok, res.format()

    # Sandbox blocks disallowed imports, relative imports, numpy I/O, dunders & tuple silent except
    bad_cases = [
        "import os\nclass Policy:\n    def step(self, o): return 0\n",
        "from .helper import x\nclass Policy:\n    def step(self, o): return 0\n",
        "class Policy:\n    def step(self, o):\n        try:\n            return 0\n        except (ValueError, Exception):\n            pass\n        return 0\n",
    ]
    for idx, bad_code in enumerate(bad_cases):
        bad_ws = tmp_path / f"bad_{idx}"
        materialize_bundle(PolicyBundle(policy_code=bad_code), bad_ws)
        assert not validate_workspace(bad_ws, run_smoke=False).ok, f"Expected reject for case {idx}"

    # Sandbox runtime blocks numpy file I/O & dunder getattr
    io_b = PolicyBundle(
        policy_code=(
            "import numpy as np\n"
            "class Policy:\n"
            "    def step(self, o):\n"
            "        np.loadtxt('/etc/passwd')\n"
            "        return 0\n"
        )
    )
    io_pol = compile_policy(io_b)
    try:
        io_pol.step(None)
        raise AssertionError("np.loadtxt should be blocked")
    except AttributeError:
        pass

    dunder_b = PolicyBundle(
        policy_code=(
            "class Policy:\n"
            "    def step(self, o):\n"
            "        return getattr((), '__class__')\n"
        )
    )
    d_pol = compile_policy(dunder_b)
    try:
        d_pol.step(None)
        raise AssertionError("getattr dunder should be blocked")
    except AttributeError:
        pass

    # Nested skill package imports work in AST validation and compile_policy
    nested_b = PolicyBundle(
        policy_code=(
            "from ox.actions import Action\n"
            "from skills.nav.helper import pick\n"
            "import skills.nav.helper\n"
            "from skills.nav import helper as h2\n"
            "from skills import nav\n"
            "class Policy:\n"
            "    def step(self, obs):\n"
            "        assert skills.nav.helper.pick() == Action.WAIT\n"
            "        assert h2.pick() == Action.WAIT\n"
            "        assert nav.helper.pick() == Action.WAIT\n"
            "        return pick()\n"
        ),
        skills={"nav.helper": "from ox.actions import Action\ndef pick():\n    return Action.WAIT\n"},
    )
    nested_ws = tmp_path / "nested_ws"
    materialize_bundle(nested_b, nested_ws)
    n_res = validate_workspace(nested_ws, run_smoke=False)
    assert n_res.ok, n_res.format()
    assert compile_policy(nested_b).step(None) == Action.WAIT

    # Tools security & dispatch fixes
    store = OxStore(str(tmp_path / "tools.duckdb"))
    tools = OxTools(ws, store)
    assert "forbidden" in tools.python_slice("print(().__class__.__base__.__subclasses__())").lower()
    assert "forbidden" in tools.python_slice("print(getattr((), '__class__'))").lower()
    assert "error" in tools.python_slice("np.savetxt('/tmp/ox_bad.txt', [1])").lower()
    # delete_file allows skills/policy.py while blocking root policy.py
    tools.write_file("skills/policy.py", "X = 1\n")
    assert tools.delete_file("policy.py").startswith("Error:")
    assert tools.delete_file("skills/policy.py").startswith("Deleted")
    # Numeric 0 is preserved in dispatch (not clobbered by `or 40`)
    seen_args: dict[str, Any] = {}
    orig_tw = tools.trace_window
    tools.trace_window = lambda rid, s0=0, s1=40: (seen_args.update(rid=rid, s0=s0, s1=s1) or "ok")  # type: ignore[method-assign]
    tools.dispatch("trace_window", {"run_id": "r1", "start_step": 0, "end_step": 0})
    assert seen_args == {"rid": "r1", "s0": 0, "s1": 0}
    tools.trace_window = orig_tw  # type: ignore[method-assign]

    # Live Valkyrie reset, prompt polarity, visible monsters/objects, and exact replay parity
    env = NetHackEnv(max_steps=40)
    try:
        obs = env.reset(seed=7)
        assert obs.in_moveloop is True
        assert obs.xp_level == 1
        assert obs.hp > 0
        assert obs.depth == 1
        assert obs.waiting_for_space is False
        assert obs.in_text_prompt is False

        mons = obs.visible_monsters()
        assert mons, "Expected starting pet on Valkyrie seed=7"
        assert all(m.name and m.name != "monster" for m in mons)

        # Drop an inventory item to verify visible_objects() uses real objclass names
        obs_d, _, _ = env.step(b"d", auto_more=False)
        if obs_d.in_getobj_prompt or obs_d.in_yn_prompt:
            inv = obs_d.inventory
            if inv:
                obs_after_drop, _, _ = env.step(inv[0].letter.encode("ascii"), auto_more=True)
                objs = obs_after_drop.visible_objects()
                assert all(o.name and o.name != "item" for o in objs)

        # E- engraving prompt triggers in_text_prompt == True and replays identically
        obs_e, _, _ = env.step(b"E", auto_more=False)
        assert obs_e.in_getobj_prompt is True
        obs_f, _, _ = env.step(b"-", auto_more=False)
        assert obs_f.in_text_prompt is True
        target_step = obs_f.step_count
        raw_bytes = bytes(env.action_bytes)
        offsets = list(env.step_offsets)
        obs_rep = env.replay_to_step(seed=7, action_bytes=raw_bytes, offsets=offsets, target_step=target_step)
        assert obs_rep.in_text_prompt is True
        assert obs_rep.y == obs_f.y and obs_rep.x == obs_f.x
        assert obs_rep.message == obs_f.message
    finally:
        env.close()

    # Pool captures full exception message on crash & workers=2 matches workers=1
    crash_b = PolicyBundle(
        policy_code=(
            "from ox.actions import Action\n"
            "class Policy:\n"
            "    def step(self, obs):\n"
            "        raise RuntimeError('boom_marker_42')\n"
        )
    )
    pool1 = EvalPool(workers=1, max_steps=15)
    pool2 = EvalPool(workers=2, max_steps=15)
    try:
        eps = pool1.evaluate(crash_b, [1], cohort_id="t")
        assert eps[0].terminal_reason == "exception"
        assert "boom_marker_42" in eps[0].exception_msg

        e1 = pool1.evaluate(b, [1, 2], cohort_id="p1")
        e2 = pool2.evaluate(b, [1, 2], cohort_id="p2")
        assert [(r.seed, r.depth, r.steps, r.turns) for r in e1] == [
            (r.seed, r.depth, r.steps, r.turns) for r in e2
        ]
    finally:
        pool1.close()
        pool2.close()


def test_adaptive_gate_and_end_to_end_engine(tmp_path: Path) -> None:
    base_b = PolicyBundle(policy_code=STARTER_POLICY)
    win_b = PolicyBundle(policy_code=STARTER_POLICY + "\n# WIN\n")

    class _FakePool:
        def evaluate(
            self,
            bundle: PolicyBundle,
            seeds: list[int],
            *,
            cohort_id: str,
            store_replay: bool = False,
            max_steps: int | None = None,
        ) -> list[EpisodeRecord]:
            _ = (store_replay, max_steps)
            is_win = "WIN" in bundle.policy_code
            return [
                EpisodeRecord(
                    run_id=f"{cohort_id}_{s}",
                    policy_hash=bundle.policy_hash,
                    seed=s,
                    depth=4.0 if is_win else 2.0,
                    score=400.0 if is_win else 100.0,
                    xp_level=4 if is_win else 2,
                    dungeons_seen=2 if is_win else 1,
                    steps=100,
                    turns=95,
                    terminal_reason="death",
                    end_state={"dungeon_num": 0, "hunger_state": 1},
                    action_hist={"DOWN": 3} if is_win else {"DOWN": 1},
                )
                for s in seeds
            ]

    verdict = run_adaptive_gate(
        win_b,
        base_b,
        _FakePool(),  # type: ignore[arg-type]
        seed_start=1000,
        screen_n=12,
        confirm_n=24,
    )
    assert verdict.promoted is True
    assert verdict.n_pairs == 24
    assert verdict.mean_delta == 2.0

    # End-to-end OxEngine generation
    store = OxStore(str(tmp_path / "eng.duckdb"))
    arch = ParetoArchive(store, base_b)
    cfg = OxConfig(
        workspace_dir=str(tmp_path / "eng_ws"),
        db_path=str(tmp_path / "eng.duckdb"),
        dev_seeds_n=8,
        screen_n=8,
        confirm_n=16,
        bench_seeds_n=8,
        builder_iters=1,
        builder_turns=3,
        architect_turns=2,
        smoke_steps=10,
    )

    def fake_arch(msgs: Any, tools: Any, role: str) -> dict[str, Any]:
        _ = (msgs, tools, role)
        return {
            "role": "assistant",
            "tool_calls": [
                {
                    "id": "p1",
                    "type": "function",
                    "function": {
                        "name": "submit_plan",
                        "arguments": json.dumps(
                            {"mode": "PATCH", "parent_slot": "trunk", "target_module": "", "brief": "Improve"}
                        ),
                    },
                }
            ],
        }

    b_turn = {"n": 0}

    def fake_builder(msgs: Any, tools: Any, role: str) -> dict[str, Any]:
        _ = (msgs, tools, role)
        b_turn["n"] += 1
        if b_turn["n"] == 1:
            return {
                "role": "assistant",
                "tool_calls": [
                    {
                        "id": "w1",
                        "type": "function",
                        "function": {
                            "name": "write_file",
                            "arguments": json.dumps({"path": "policy.py", "content": win_b.policy_code}),
                        },
                    }
                ],
            }
        return {"role": "assistant", "content": "Done."}

    engine = OxEngine(
        cfg=cfg,
        store=store,
        archive=arch,
        pool=_FakePool(),  # type: ignore[arg-type]
        architect_llm=fake_arch,
        builder_llm=fake_builder,
    )
    res = engine.run_generation(1)
    assert res.promoted is True
    assert res.trunk_depth == 4.0
    assert res.bench_depth == 4.0
    assert arch.trunk.policy_hash == win_b.policy_hash


def test_llm_compaction_and_distill_guards(tmp_path: Path) -> None:
    # normalize_assistant_message drops unknown keys while preserving reasoning_content for cache hits
    norm = normalize_assistant_message(
        {
            "role": "assistant",
            "content": None,
            "reasoning_content": "thinking...",
            "unexpected_vendor_key": "drop_me",
            "tool_calls": [
                {"id": "t1", "type": "function", "function": {"name": "read_file", "arguments": {"path": "policy.py"}}}
            ],
        }
    )
    assert "unexpected_vendor_key" not in norm
    assert norm["reasoning_content"] == "thinking..."
    assert isinstance(norm["tool_calls"][0]["function"]["arguments"], str)

    # Under max_chars: prefix reasoning_content stays untouched (cache stable)
    msgs: list[dict[str, Any]] = [
        {"role": "system", "content": "sys"},
        {"role": "assistant", "content": "", "reasoning_content": "keep_me", "tool_calls": [{"id": "1", "function": {"name": "x", "arguments": "a" * 300}}]},
        {"role": "tool", "tool_call_id": "1", "name": "x", "content": "t" * 2500},
        {"role": "user", "content": "u1"},
        {"role": "assistant", "content": "ok"},
        {"role": "user", "content": "u2"},
        {"role": "assistant", "content": "ok2"},
    ]
    kept = compact_messages(msgs, max_chars=10_000)
    assert kept[1].get("reasoning_content") == "keep_me"
    # Over max_chars (including tool_calls JSON size): strips old reasoning & compacts old tool output
    compacted = compact_messages(msgs, max_chars=1_000)
    assert "reasoning_content" not in compacted[1]
    assert "compacted" in compacted[2]["content"]

    # Non-retryable 400 fails fast (1 HTTP attempt, not 4)
    import httpx
    import pytest

    calls = {"n": 0}

    class _FakeClient:
        def __init__(self, timeout: Any = None) -> None:
            _ = timeout

        def __enter__(self) -> _FakeClient:
            return self

        def __exit__(self, *args: Any) -> bool:
            return False

        def post(self, url: str, headers: Any = None, json: Any = None) -> httpx.Response:
            _ = (headers, json)
            calls["n"] += 1
            return httpx.Response(400, request=httpx.Request("POST", url), json={"error": "bad"})

    orig_client = httpx.Client
    httpx.Client = _FakeClient  # type: ignore[misc]
    try:
        caller = ModelConfig(
            provider="openrouter", api_key="sk-test", reasoning_max_tokens=0
        ).make_caller()
        with pytest.raises(httpx.HTTPStatusError):
            caller([{"role": "user", "content": "hi"}], None, "test")
        assert calls["n"] == 1
    finally:
        httpx.Client = orig_client  # type: ignore[misc]

    # DISTILL gate reason prints sloc=incumbent->candidate (not backwards)
    big_b = PolicyBundle(policy_code=STARTER_POLICY + "\n".join(f"X{i} = {i}" for i in range(40)))
    small_b = PolicyBundle(policy_code=STARTER_POLICY)

    class _EqualPool:
        def evaluate(
            self,
            bundle: PolicyBundle,
            seeds: list[int],
            *,
            cohort_id: str,
            store_replay: bool = False,
            max_steps: int | None = None,
        ) -> list[EpisodeRecord]:
            _ = (store_replay, max_steps)
            return [
                EpisodeRecord(
                    run_id=f"{cohort_id}_{s}",
                    policy_hash=bundle.policy_hash,
                    seed=s,
                    depth=3.0,
                    score=100.0,
                    xp_level=2,
                    dungeons_seen=1,
                    steps=50,
                    turns=45,
                    terminal_reason="death",
                )
                for s in seeds
            ]

    dv = run_adaptive_gate(
        small_b,
        big_b,
        _EqualPool(),  # type: ignore[arg-type]
        seed_start=5000,
        mode="DISTILL",
        screen_n=8,
        confirm_n=8,
    )
    assert dv.promoted is True
    assert f"sloc={big_b.total_sloc}->{small_b.total_sloc}" in dv.reason

    # OxEngine DISTILL rejects tiny revert that drops depth below trunk - distill_margin
    store = OxStore(str(tmp_path / "distill.duckdb"))
    arch = ParetoArchive(store, big_b)
    tiny_bad = PolicyBundle(policy_code=STARTER_POLICY + "\n# TINY_BAD\n")

    class _DistillPool:
        def evaluate(
            self,
            bundle: PolicyBundle,
            seeds: list[int],
            *,
            cohort_id: str,
            store_replay: bool = False,
            max_steps: int | None = None,
        ) -> list[EpisodeRecord]:
            _ = (store_replay, max_steps)
            d = 1.0 if "TINY_BAD" in bundle.policy_code else 4.0
            return [
                EpisodeRecord(
                    run_id=f"{cohort_id}_{s}",
                    policy_hash=bundle.policy_hash,
                    seed=s,
                    depth=d,
                    score=d * 50.0,
                    xp_level=2,
                    dungeons_seen=1,
                    steps=50,
                    turns=45,
                    terminal_reason="death",
                )
                for s in seeds
            ]

    cfg = OxConfig(
        workspace_dir=str(tmp_path / "d_ws"),
        db_path=str(tmp_path / "distill.duckdb"),
        dev_seeds_n=8,
        screen_n=8,
        confirm_n=8,
        bench_seeds_n=8,
        builder_iters=1,
        builder_turns=2,
        architect_turns=2,
        smoke_steps=10,
    )
    b_step = {"n": 0}

    def fake_d_arch(msgs: Any, tools: Any, role: str) -> dict[str, Any]:
        _ = (msgs, tools, role)
        return {
            "role": "assistant",
            "tool_calls": [
                {
                    "id": "dp1",
                    "type": "function",
                    "function": {
                        "name": "submit_plan",
                        "arguments": json.dumps(
                            {"mode": "DISTILL", "parent_slot": "trunk", "target_module": "", "brief": "Distill"}
                        ),
                    },
                }
            ],
        }

    def fake_d_builder(msgs: Any, tools: Any, role: str) -> dict[str, Any]:
        _ = (msgs, tools, role)
        b_step["n"] += 1
        if b_step["n"] == 1:
            return {
                "role": "assistant",
                "tool_calls": [
                    {
                        "id": "dw1",
                        "type": "function",
                        "function": {
                            "name": "write_file",
                            "arguments": json.dumps({"path": "policy.py", "content": tiny_bad.policy_code}),
                        },
                    }
                ],
            }
        return {"role": "assistant", "content": "Done."}

    d_engine = OxEngine(
        cfg=cfg,
        store=store,
        archive=arch,
        pool=_DistillPool(),  # type: ignore[arg-type]
        architect_llm=fake_d_arch,
        builder_llm=fake_d_builder,
    )
    d_res = d_engine.run_generation(1)
    assert d_res.promoted is False
    assert d_res.gate is None  # Filtered out by depth non-inferiority floor before gate
    assert arch.trunk.policy_hash == big_b.policy_hash


def test_bootstrap_tiebreaker_death_cause_and_architect_last_turn(tmp_path: Path) -> None:
    from ox.env import _extract_death_cause
    from ox.prompts import OX_API_BRIEF

    assert "-1" in OX_API_BRIEF and "bfs_distances" in OX_API_BRIEF

    # Death cause survives subsequent end-of-game prompts
    cause = _extract_death_cause(
        [
            "Do you want your possessions identified? [ynq] (n)",
            "You die from starvation. | Do you want your possessions identified? [ynq] (n)",
            "You faint from lack of food.",
        ],
        hp=0,
    )
    assert cause == "you die from starvation"

    # Bootstrap gate promotes strictly significant score gain when all depth pairs tie at 1.0
    base_b = PolicyBundle(policy_code=STARTER_POLICY)
    xp_b = PolicyBundle(policy_code=STARTER_POLICY + "\n# SCORE_WIN\n")

    class _TieDepthPool:
        def evaluate(
            self,
            bundle: PolicyBundle,
            seeds: list[int],
            *,
            cohort_id: str,
            store_replay: bool = False,
            max_steps: int | None = None,
        ) -> list[EpisodeRecord]:
            _ = (store_replay, max_steps)
            win = "SCORE_WIN" in bundle.policy_code
            return [
                EpisodeRecord(
                    run_id=f"{cohort_id}_{s}",
                    policy_hash=bundle.policy_hash,
                    seed=s,
                    depth=1.0,
                    score=float(50 + (s % 7)) if win else 0.0,
                    xp_level=2 if win else 1,
                    dungeons_seen=1,
                    steps=100,
                    turns=95,
                    terminal_reason="death",
                )
                for s in seeds
            ]

    tv = run_adaptive_gate(
        xp_b,
        base_b,
        _TieDepthPool(),  # type: ignore[arg-type]
        seed_start=9000,
        screen_n=12,
        confirm_n=24,
    )
    assert tv.promoted is True
    assert tv.metric == "score"
    assert tv.mean_delta > 0.0

    # Architect's final turn restricts tools to submit_plan only
    store = OxStore(str(tmp_path / "arch_last.duckdb"))
    arch = ParetoArchive(store, base_b)
    seen_turn_tools: list[list[str]] = []

    def _chatty_arch(msgs: Any, tools: Any, role: str) -> dict[str, Any]:
        _ = (msgs, role)
        names = [t["function"]["name"] for t in tools]
        seen_turn_tools.append(names)
        if len(seen_turn_tools) == 1:
            return {
                "role": "assistant",
                "tool_calls": [
                    {
                        "id": "lf1",
                        "type": "function",
                        "function": {"name": "list_files", "arguments": "{}"},
                    }
                ],
            }
        return {
            "role": "assistant",
            "tool_calls": [
                {
                    "id": "sp1",
                    "type": "function",
                    "function": {
                        "name": "submit_plan",
                        "arguments": json.dumps(
                            {"mode": "PATCH", "parent_slot": "trunk", "target_module": "", "brief": "Final turn plan"}
                        ),
                    },
                }
            ],
        }

    cfg = OxConfig(
        workspace_dir=str(tmp_path / "al_ws"),
        db_path=str(tmp_path / "arch_last.duckdb"),
        dev_seeds_n=4,
        screen_n=4,
        confirm_n=4,
        bench_seeds_n=4,
        architect_turns=2,
        builder_iters=1,
        builder_turns=1,
        smoke_steps=10,
    )
    eng = OxEngine(
        cfg=cfg,
        store=store,
        archive=arch,
        pool=_TieDepthPool(),  # type: ignore[arg-type]
        architect_llm=_chatty_arch,
        builder_llm=lambda m, t, r: {"role": "assistant", "content": "No edit."},
    )
    res = eng.run_generation(1)
    assert res.gen_idx == 1
    assert seen_turn_tools[-1] == ["submit_plan"]


def test_ox_kink_fixes_batch2(tmp_path: Path) -> None:
    from ox.env import _extract_death_cause
    from ox.llm import UsageStats

    # 1. Inventory-letter seq labels do not misname 'd'/'f' as DROP/FIRE
    b_ed, nm_ed = encode_action(seq(Action.EAT, "d"))
    assert b_ed == b"ed" and nm_ed == "seq(EAT,d)"
    b_ef, nm_ef = encode_action(seq(Action.EAT, "f"))
    assert b_ef == b"ef" and nm_ef == "seq(EAT,f)"
    b_on, nm_on = encode_action(seq(Action.OPEN, (-1, 0)))
    assert b_on == b"ok" and nm_on == "seq(OPEN,N)"

    # 2. Death cause ignores 'you died? [ynq] (n)' and enriches bare 'you die' with killer hint
    assert _extract_death_cause(["Wait - you died? [ynq] (n)"], hp=0) == "died"
    c_bug = _extract_death_cause(
        [
            "You die... | Do you want your possessions identified? [ynq] (n)",
            "You get zapped!  The grid bug bites!",
        ],
        hp=0,
    )
    assert c_bug == "you die (the grid bug bites)"

    # 3. Archive prunes stale low-depth leanest niche on trunk promotion
    store = OxStore(str(tmp_path / "prune.duckdb"))
    small_b = PolicyBundle(policy_code=STARTER_POLICY)
    big_b = PolicyBundle(policy_code=STARTER_POLICY + "\n" + "\n".join(f"V{i} = {i}" for i in range(20)))
    arch = ParetoArchive(store, small_b)
    arch.maybe_insert_niches(
        small_b,
        VectorScore(1.0, 1.0, 10.0, 1.0, 1.0, 0.0, 0.0, small_b.total_sloc, 48),
        generation=1,
    )
    assert arch.slots["leanest"].policy_hash == small_b.policy_hash
    arch.promote_trunk(
        big_b,
        VectorScore(2.0, 3.0, 200.0, 3.0, 1.1, 0.0, 0.0, big_b.total_sloc, 192),
        generation=2,
        mode="PATCH",
    )
    assert arch.slots["leanest"].policy_hash == big_b.policy_hash

    # 4. UsageStats roundtrips cleanly through OxStore.load_last_usage
    u = UsageStats()
    u.add("architect", prompt=100, cached=50, completion=20, reasoning=10, cost=0.0123)
    store.save_generation(
        gen_idx=1,
        mode="PATCH",
        parent_slot="trunk",
        parent_hash=big_b.policy_hash,
        target_module="",
        brief="b",
        builder_turns=1,
        builder_notes="n",
        promoted=False,
        promoted_slot="",
        gate={},
        vector={},
        usage=u.to_dict(),
        bench_depth=None,
        bench_p90=None,
    )
    u2 = UsageStats.from_dict(store.load_last_usage())
    assert u2.calls == 1 and u2.prompt_tokens == 100 and abs(u2.cost_usd - 0.0123) < 1e-6

    # 5. OxEngine skips duplicate dev eval when it2 makes no changes & preserves it1 notes
    eval_calls: list[str] = []
    cand_b = PolicyBundle(policy_code=STARTER_POLICY + "\n# CAND_1\n")

    class _CountingPool:
        def evaluate(
            self,
            bundle: PolicyBundle,
            seeds: list[int],
            *,
            cohort_id: str,
            store_replay: bool = False,
            max_steps: int | None = None,
        ) -> list[EpisodeRecord]:
            _ = (store_replay, max_steps)
            if cohort_id.startswith("dev_"):
                eval_calls.append(cohort_id)
            d = 2.0 if "CAND_1" in bundle.policy_code else 1.0
            return [
                EpisodeRecord(
                    run_id=f"{cohort_id}_{s}",
                    policy_hash=bundle.policy_hash,
                    seed=s,
                    depth=d,
                    score=d * 50.0,
                    xp_level=2 if d > 1 else 1,
                    dungeons_seen=1,
                    steps=50,
                    turns=45,
                    terminal_reason="death",
                )
                for s in seeds
            ]

    b_turn = {"n": 0}

    def _dup_builder(msgs: Any, tools: Any, role: str) -> dict[str, Any]:
        _ = (msgs, tools, role)
        b_turn["n"] += 1
        if b_turn["n"] == 1:
            return {
                "role": "assistant",
                "tool_calls": [
                    {
                        "id": "w1",
                        "type": "function",
                        "function": {
                            "name": "write_file",
                            "arguments": json.dumps({"path": "policy.py", "content": cand_b.policy_code}),
                        },
                    }
                ],
            }
        if b_turn["n"] == 2:
            return {"role": "assistant", "content": "Applied CAND_1."}
        return {"role": "assistant", "content": ""}

    dup_store = OxStore(str(tmp_path / "dup.duckdb"))
    dup_arch = ParetoArchive(dup_store, small_b)
    dup_cfg = OxConfig(
        workspace_dir=str(tmp_path / "dup_ws"),
        db_path=str(tmp_path / "dup.duckdb"),
        dev_seeds_n=4,
        screen_n=4,
        confirm_n=8,
        bench_seeds_n=4,
        architect_turns=1,
        builder_iters=3,
        builder_turns=2,
        smoke_steps=10,
    )
    dup_eng = OxEngine(
        cfg=dup_cfg,
        store=dup_store,
        archive=dup_arch,
        pool=_CountingPool(),  # type: ignore[arg-type]
        architect_llm=lambda m, t, r: {
            "role": "assistant",
            "tool_calls": [
                {
                    "id": "sp",
                    "type": "function",
                    "function": {
                        "name": "submit_plan",
                        "arguments": json.dumps(
                            {"mode": "PATCH", "parent_slot": "trunk", "target_module": "", "brief": "Test"}
                        ),
                    },
                }
            ],
        },
        builder_llm=_dup_builder,
    )
    dup_eng.run_generation(1)
    assert eval_calls == ["dev_g1_it1"]
    con = dup_store.connect(read_only=True)
    try:
        notes = con.execute("SELECT builder_notes FROM generations WHERE gen_idx=1").fetchone()
    finally:
        con.close()
    assert notes is not None and "Applied CAND_1." in str(notes[0])


def test_reasoning_max_tokens_and_sse_abort() -> None:
    import httpx
    import pytest

    from ox.llm import ReasoningOverflowError, UsageStats

    seen_payloads: list[dict[str, Any]] = []

    class _FakeStreamResp:
        def __init__(self, lines: list[str], status_code: int = 200) -> None:
            self._lines = lines
            self.status_code = status_code
            self.headers = {"content-type": "text/event-stream"}
            self.request = httpx.Request("POST", "https://openrouter.ai/api/v1/chat/completions")

        def __enter__(self) -> _FakeStreamResp:
            return self

        def __exit__(self, *args: Any) -> bool:
            return False

        def raise_for_status(self) -> None:
            if self.status_code >= 400:
                raise httpx.HTTPStatusError("err", request=self.request, response=httpx.Response(self.status_code))

        def iter_lines(self) -> Any:
            yield from self._lines

        def read(self) -> bytes:
            return b""

    next_lines: list[str] = []

    class _FakeStreamClient:
        def __init__(self, timeout: Any = None) -> None:
            _ = timeout

        def __enter__(self) -> _FakeStreamClient:
            return self

        def __exit__(self, *args: Any) -> bool:
            return False

        def stream(self, method: str, url: str, headers: Any = None, json: Any = None) -> _FakeStreamResp:
            _ = (method, url, headers)
            seen_payloads.append(dict(json))
            return _FakeStreamResp(list(next_lines))

    orig_client = httpx.Client
    httpx.Client = _FakeStreamClient  # type: ignore[misc]
    try:
        usage = UsageStats()
        caller = ModelConfig(
            provider="openrouter", api_key="sk-test", reasoning_effort="high", reasoning_max_tokens=10
        ).make_caller(usage)

        # 1. Sends reasoning.max_tokens WITHOUT effort (mutually exclusive on OpenRouter),
        #    and reassembles reasoning + streamed tool call cleanly.
        next_lines = [
            ": keep-alive",
            'data: {"choices":[{"delta":{"reasoning":"plan"}}]}',
            'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"c1","type":"function","function":{"name":"read_","arguments":"{\\"path\\":\\""}}]}}]}',
            'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"name":"file","arguments":"policy.py\\"}"}}]},"finish_reason":"tool_calls"}],"usage":{"prompt_tokens":10,"completion_tokens":5,"cost":0.001}}',
            "data: [DONE]",
        ]
        msg = caller([{"role": "user", "content": "hi"}], None, "builder_it1")
        assert seen_payloads[-1]["reasoning"] == {"max_tokens": 10}
        assert seen_payloads[-1]["stream"] is True
        assert msg["reasoning_content"] == "plan"
        assert msg["tool_calls"][0]["function"]["name"] == "read_file"
        assert msg["tool_calls"][0]["function"]["arguments"] == '{"path":"policy.py"}'
        assert abs(usage.cost_usd - 0.001) < 1e-6

        # 2. Aborts runaway reasoning immediately (> rmax * 4 = 40 chars) before any output
        next_lines = [
            'data: {"choices":[{"delta":{"reasoning":"' + ("x" * 25) + '"}}]}',
            'data: {"choices":[{"delta":{"reasoning":"' + ("y" * 25) + '"}}]}',
            'data: {"choices":[{"delta":{"content":"too late"}}]}',
            "data: [DONE]",
        ]
        with pytest.raises(ReasoningOverflowError):
            caller([{"role": "user", "content": "hi"}], None, "builder_it3")
        assert usage.reasoning_tokens >= 11
    finally:
        httpx.Client = orig_client  # type: ignore[misc]
