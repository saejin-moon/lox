"""Comprehensive standalone test suite for OX v2 (zero imports from legacy code)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ox.actions import Action, encode_action, extcmd, seq
from ox.archive import ParetoArchive
from ox.diagnoser import build_diagnostic_packet
from ox.env import NetHackEnv, _extract_death_cause, bfs_distances, path_step
from ox.gate import run_adaptive_gate
from ox.llm import (
    ModelConfig,
    ReasoningOverflowError,
    UsageStats,
    compact_messages,
    normalize_assistant_message,
)
from ox.loop import OxConfig, OxEngine
from ox.options import OptionScheduler, parse_param_specs, resolve_params
from ox.pool import EvalPool
from ox.prompts import OX_API_BRIEF
from ox.sandbox import (
    STARTER_POLICY,
    compile_bundle,
    compile_policy,
    materialize_bundle,
    validate_workspace,
)
from ox.store import OxStore, validate_readonly_sql
from ox.tools import OxTools
from ox.tuner import tune_bundle_params
from ox.types import (
    BehavioralDescriptor,
    EpisodeRecord,
    EventDelta,
    PolicyBundle,
    VectorScore,
)


def test_zero_legacy_imports() -> None:
    root = Path(__file__).resolve().parent.parent / "ox"
    for p in root.rglob("*.py"):
        txt = p.read_text(encoding="utf-8")
        assert "import lox" not in txt, f"Found legacy import in {p}"
        assert "from lox" not in txt, f"Found legacy import in {p}"


def test_actions_bfs_and_prompts() -> None:
    assert "-1" in OX_API_BRIEF and "bfs_distances" in OX_API_BRIEF
    assert "PARAMS" in OX_API_BRIEF and "OPTIONS" in OX_API_BRIEF

    b, nm = encode_action(Action.DOWN)
    assert b == b">" and nm == "DOWN"
    b2, nm2 = encode_action(seq(Action.OPEN, (-1, 0)))
    assert b2 == b"ok" and nm2 == "seq(OPEN,N)"
    b3, nm3 = encode_action(seq(Action.EAT, "d"))
    assert b3 == b"ed" and nm3 == "seq(EAT,d)"
    b4, nm4 = encode_action(seq(Action.EAT, "f"))
    assert b4 == b"ef" and nm4 == "seq(EAT,f)"
    b5, nm5 = encode_action(seq(Action.PRAY, "y"))
    assert b5 == b"#pray\ny" and nm5 == "PRAY"
    assert encode_action(True) == (b".", "WAIT")
    assert extcmd("pray") == b"#pray\n"

    import numpy as np

    grid = np.ones((5, 5), dtype=bool)
    grid[2, :4] = False
    d = bfs_distances(grid, (0, 0), allow_diagonal=False)
    assert d[4, 0] > 0
    grid[2, 4] = False
    d2 = bfs_distances(grid, (0, 0), allow_diagonal=False)
    assert d2[4, 0] == -1
    assert path_step(grid, (0, 0), (4, 0), allow_diagonal=False) == (0, 0)
    assert path_step(grid, (0, 0), (1, 1), allow_diagonal=True) == (1, 1)
    assert path_step(grid, (0, 0), (1, 1), allow_diagonal=False) != (1, 1)
    assert path_step(grid, (0, 0), (2, 0), allow_diagonal=True) == (0, 0)


def test_options_params_and_oscillation_tracking() -> None:
    specs = parse_param_specs({"hp_flee": (0.35, 0.1, 0.8), "max_food": (3, 1, 6)})
    assert specs["hp_flee"].is_int is False
    assert specs["max_food"].is_int is True
    resolved = resolve_params(specs, {"hp_flee": 9.9, "max_food": 2.4})
    assert resolved["hp_flee"] == 0.8
    assert resolved["max_food"] == 2

    class _FakeObs:
        def __init__(self, y: int, x: int, turn_delta: int = 1, hp_delta: int = 0) -> None:
            self.dungeon_num = 0
            self.dlevel = 1
            self.y = y
            self.x = x
            self.delta = EventDelta(turn_delta=turn_delta, pos_delta=(0, 0) if (y == 0 and x == 0) else (1, 0), hp_delta=hp_delta)
            self.mem = type("M", (), {"params": {}})()

    class _OptA:
        name = "opt_a"

        def can_run(self, obs: Any, mem: Any) -> bool:
            return True

        def score(self, obs: Any, mem: Any) -> float:
            return 1.0

        def step(self, obs: Any, mem: Any) -> Any:
            return Action.E

    class _OptB:
        name = "opt_b"

        def can_run(self, obs: Any, mem: Any) -> bool:
            return obs.x == 99

        def score(self, obs: Any, mem: Any) -> float:
            return 2.0

        def step(self, obs: Any, mem: Any) -> Any:
            return Action.W

    sched = OptionScheduler([_OptA(), _OptB()], params=resolved)
    # Drive A->B->A->B oscillation
    for (yy, xx) in [(5, 5), (5, 6), (5, 5), (5, 6), (5, 5)]:
        sched.step(_FakeObs(yy, xx))
    stats = sched.skill_stats_dict()
    assert stats["opt_a"]["activations"] == 5
    assert sched.osc_count >= 1
    assert stats["opt_a"]["oscillations"] >= 1


def test_sql_guard_store_and_witness_knowledge(tmp_path: Path) -> None:
    assert validate_readonly_sql("SELECT * FROM runs") is None
    assert validate_readonly_sql("SHOW TABLES") is None
    assert validate_readonly_sql("DESCRIBE runs") is None
    assert validate_readonly_sql("DROP TABLE runs") is not None
    assert validate_readonly_sql("SELECT 1; SELECT 2") is not None
    assert validate_readonly_sql("SELECT * FROM read_text('/etc/passwd')") is not None
    assert validate_readonly_sql("SELECT * FROM duckdb_databases()") is not None
    assert validate_readonly_sql("SELECT * FROM sqlite_master") is not None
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
        osc_count=4,
        terminal_reason="death",
        end_state={"dungeon_num": 2, "hunger_state": 1, "death_cause": "you die (the gnome hits)"},
        action_hist={"DOWN": 2, "PICKUP": 5},
        skill_stats={"explore": {"name": "explore", "activations": 80, "sum_turn_delta": 75, "sum_hp_delta": -2, "pos_moves": 70, "zero_turn_stalls": 2, "oscillations": 4, "overrides": 1}},
    )
    store.save_runs([ep], cohort_id="c1", generation=1, store_replay=False)
    got = store.get_run("r1")
    assert got is not None and got.osc_count == 4 and got.skill_stats["explore"]["activations"] == 80
    assert "runs" in store.query_sql("SHOW TABLES")
    assert "osc_count" in store.query_sql("DESCRIBE runs")

    # Witness-gated knowledge base rejects fake runs and out-of-bounds steps
    ok_bad, _ = store.record_fact(text="Fake mechanic claim", evidence_run_id="missing_run", evidence_step=1, created_gen=1)
    assert ok_bad is False
    ok_oob, _ = store.record_fact(text="OOB mechanic claim", evidence_run_id="r1", evidence_step=999, created_gen=1)
    assert ok_oob is False
    ok_good, _ = store.record_fact(text="dnum=2 spawns stronger foes", evidence_run_id="r1", evidence_step=100, created_gen=1)
    assert ok_good is True
    assert "dnum=2 spawns stronger foes" in store.render_knowledge_md()
    # Snapshot IDs are also accepted as witnesses
    from ox.types import SnapshotRecord
    store.save_snapshots([
        SnapshotRecord("sn_test1", "abc", 1, 1, 20, 0, 1, 1.0, 0.5, 2, "low_hp")
    ])
    ok_snap, _ = store.record_fact(text="Corpse under player is hidden by @", evidence_run_id="sn_test1", evidence_step=20, created_gen=1)
    assert ok_snap is True
    # Policy changelog spam is rejected and filtered out of render_knowledge_md
    ok_spam, _ = store.record_fact(
        text="EatOption.score() now scales with hunger_state using PARAM eat_bonus",
        evidence_run_id="sn_test1",
        evidence_step=20,
        created_gen=1,
    )
    assert ok_spam is False
    assert "EatOption" not in store.render_knowledge_md()


def test_diagnoser_hazard_option_attrib_and_autodiff() -> None:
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
            osc_count=3,
            terminal_reason="death",
            end_state={"dungeon_num": 2, "dlevel": 1, "hunger_state": 4, "death_cause": "you die (the gnome hits)"},
            action_hist={"DOWN": 0},
            skill_stats={"wait": {"name": "wait", "activations": 40, "sum_turn_delta": 35, "sum_hp_delta": -10, "pos_moves": 0, "zero_turn_stalls": 5, "oscillations": 3, "overrides": 0}},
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
            osc_count=0,
            terminal_reason="horizon",
            end_state={"dungeon_num": 0, "dlevel": 5, "hunger_state": 1, "death_cause": ""},
            action_hist={"DOWN": 4, "PRAY": 1},
            skill_stats={"descend": {"name": "descend", "activations": 20, "sum_turn_delta": 20, "sum_hp_delta": 0, "pos_moves": 18, "zero_turn_stalls": 0, "oscillations": 0, "overrides": 0}},
        )
        for i in range(4)
    ]
    pkt = build_diagnostic_packet(eps, [])
    assert "Hazard-Mass Buckets" in pkt.markdown
    assert "Per-Option Attribution" in pkt.markdown
    assert "`wait`" in pkt.markdown and "`descend`" in pkt.markdown
    assert "end.dungeon_num" in pkt.markdown
    assert "PRAY:4" in pkt.markdown
    assert "QUAFF" in pkt.markdown
    assert "you die (the gnome hits)" in pkt.top_hazard


def test_behavioral_map_elites_archive_and_prune(tmp_path: Path) -> None:
    store = OxStore(str(tmp_path / "arch.duckdb"))
    base = PolicyBundle(policy_code=STARTER_POLICY)
    arch = ParetoArchive(store, base)
    v_base = VectorScore(1.0, 1.0, 10.0, 1.0, 1.0, 0.0, 0.0, 0.0, base.total_sloc, 48)
    d_base = BehavioralDescriptor(1.0, 0.5, 1.0, 0.0, base.total_sloc)
    arch.promote_trunk(base, v_base, d_base, generation=1, mode="PATCH")
    assert arch.slots["leanest"].policy_hash == base.policy_hash

    big_exp = PolicyBundle(policy_code=STARTER_POLICY + "\n" + "\n".join(f"X{i} = {i}" for i in range(20)))
    v_exp = VectorScore(2.5, 4.0, 300.0, 3.0, 2.0, 0.0, 0.0, 0.0, big_exp.total_sloc, 192)
    d_exp = BehavioralDescriptor(2.0, 2.5, 1.2, 0.0, big_exp.total_sloc)
    arch.promote_trunk(big_exp, v_exp, d_exp, generation=2, mode="FEATURE")
    # Old d=1.0 leanest pruned & replaced by big_exp (d=2.5)
    assert arch.slots["leanest"].policy_hash == big_exp.policy_hash
    assert "(same as `trunk`)" in arch.format_summary()

    # Fighter niche beats trunk on xp/score while meeting >= 0.75 * trunk floor
    fgt_b = PolicyBundle(policy_code=STARTER_POLICY + "\n# FIGHTER\n")
    v_fgt = VectorScore(2.1, 3.0, 900.0, 5.0, 1.2, 0.0, 0.0, 0.0, fgt_b.total_sloc, 64)
    d_fgt = BehavioralDescriptor(1.2, 1.8, 2.38, 0.0, fgt_b.total_sloc)
    inserted = arch.maybe_insert_niches(fgt_b, v_fgt, d_fgt, generation=3)
    assert "fighter" in inserted
    assert arch.choose_parent("fighter").policy_hash == fgt_b.policy_hash


def test_live_nle_v2_event_delta_snapshot_repl_and_pool(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    b = PolicyBundle(policy_code=STARTER_POLICY)
    materialize_bundle(b, ws)
    res = validate_workspace(ws, smoke_steps=30)
    assert res.ok, res.format()

    # Sandbox rejects disallowed imports, relative imports, numpy I/O, dunders, tuple silent except
    for idx, bad_code in enumerate([
        "import os\nclass Policy:\n    def step(self, o): return 0\n",
        "from .helper import x\nclass Policy:\n    def step(self, o): return 0\n",
        "class Policy:\n    def step(self, o):\n        try:\n            return 0\n        except (ValueError, Exception):\n            pass\n        return 0\n",
    ]):
        bws = tmp_path / f"bad_{idx}"
        materialize_bundle(PolicyBundle(policy_code=bad_code), bws)
        assert not validate_workspace(bws, run_smoke=False).ok

    # Nested skill package & PARAMS compilation
    nested_b = PolicyBundle(
        policy_code=(
            "from ox.actions import Action\n"
            "from skills.nav.helper import pick\n"
            "import skills.nav.helper\n"
            "PARAMS = {'k': (2, 1, 5)}\n"
            "class Opt:\n"
            "    name = 'n'\n"
            "    def can_run(self, o, m): return True\n"
            "    def score(self, o, m): return float(o.params['k'])\n"
            "    def step(self, o, m): return pick()\n"
            "OPTIONS = [Opt()]\n"
        ),
        skills={"nav.helper": "from ox.actions import Action\ndef pick():\n    return Action.WAIT\n"},
        params={"k": 4},
    )
    runner, specs, resolved = compile_bundle(nested_b)
    assert specs["k"].is_int is True and resolved["k"] == 4
    assert runner.params["k"] == 4

    # Pre-warmed NumPy internals + _SAFE_NUMPY_INTERNALS allow str(arr) and ALL ndarray reductions
    # inside sandbox without ImportError (while AST still forbids importing numpy.<submod> directly).
    np_str_b = PolicyBundle(
        policy_code=(
            "import numpy as np\n"
            "from ox.actions import Action\n"
            "class OptStr:\n"
            "    name = 's'\n"
            "    def can_run(self, o, m): return True\n"
            "    def score(self, o, m): return 1.0\n"
            "    def step(self, o, m):\n"
            "        a = np.ones((2, 2), dtype=float)\n"
            "        b = np.zeros((2, 2), dtype=bool)\n"
            "        _ = (str(a), b.any(), a.all(), a.sum(), a.mean(), a.min(), a.max(), a.std(), a.copy(), a.tolist())\n"
            "        return Action.WAIT\n"
            "OPTIONS = [OptStr()]\n"
        )
    )
    assert compile_policy(np_str_b).step(type("O", (), {"mem": None})()) == Action.WAIT

    # Live Valkyrie EventDelta, terrain_under_player, death_cause, and E- replay
    env = NetHackEnv(max_steps=40)
    try:
        obs = env.reset(seed=7)
        assert obs.in_moveloop is True
        assert obs.xp_level == 1 and obs.hp > 0 and obs.depth == 1
        assert obs.waiting_for_space is False and obs.in_text_prompt is False
        assert obs.terrain_under_player == "" or len(obs.terrain_under_player) == 1
        obs_m, _, _ = env.step(Action.E, auto_more=False)
        assert obs_m.delta.turn_delta >= 0
        obs_e, _, _ = env.step(b"E", auto_more=False)
        assert obs_e.in_getobj_prompt is True
        obs_f, _, _ = env.step(b"-", auto_more=False)
        assert obs_f.in_text_prompt is True
        rep = env.replay_to_step(seed=7, action_bytes=bytes(env.action_bytes), offsets=list(env.step_offsets), target_step=obs_f.step_count)
        assert rep.in_text_prompt is True and rep.message == obs_f.message
    finally:
        env.close()

    # Death cause helper ignores 'you died?' and enriches bare 'you die'
    assert _extract_death_cause(["Wait - you died? [ynq] (n)"], hp=0) == "died"
    assert _extract_death_cause(["You die... | Do you want your possessions identified? [ynq] (n)", "The grid bug bites!"], hp=0) == "you die (the grid bug bites)"

    # EvalPool workers=2 parity + snapshot capture + live branch_from_snapshot REPL
    pool1 = EvalPool(workers=1, max_steps=25)
    pool2 = EvalPool(workers=2, max_steps=25)
    try:
        e1, snaps = pool1.evaluate(b, [1, 2], cohort_id="p1", capture_snapshots=False)
        e2, _ = pool2.evaluate(b, [1, 2], cohort_id="p2", capture_snapshots=False)
        assert [(r.seed, r.depth, r.steps, r.turns) for r in e1] == [(r.seed, r.depth, r.steps, r.turns) for r in e2]

        # Longer run on starter policy triggers clean hp<=0 cutoff (not 100 steps of gameover prompt!)
        long_pool = EvalPool(workers=1, max_steps=2500)
        try:
            dead_eps, dead_snaps = long_pool.evaluate(b, [1], cohort_id="d1", capture_snapshots=True)
            assert dead_eps[0].terminal_reason == "death"
            assert dead_snaps, "Expected self-rollout frontier/death snapshots"
            st = OxStore(str(tmp_path / "repl.duckdb"))
            st.save_snapshots(dead_snaps)
            tools = OxTools(ws, st, generation=1)
            tools.active_snapshots = {s.snap_id: s for s in dead_snaps}
            out = tools.branch_from_snapshot(dead_snaps[0].snap_id, steps=8)
            assert "Counterfactual" in out and "skills=" in out
            assert "forbidden" in tools.python_slice("print(().__class__.__base__.__subclasses__())").lower()
            tools.write_file("skills/policy.py", "X = 1\n")
            assert tools.delete_file("policy.py").startswith("Error:")
            assert tools.delete_file("skills/policy.py").startswith("Deleted")
        finally:
            long_pool.close()
    finally:
        pool1.close()
        pool2.close()


def test_tuner_gate_llm_and_parallel_engine(tmp_path: Path) -> None:
    import httpx
    import pytest

    # 1. 0-token black-box Tuner optimizes declared PARAMS
    tuned_b = PolicyBundle(
        policy_code=(
            "from ox.actions import Action\n"
            "PARAMS = {'thresh': (0.1, 0.0, 1.0)}\n"
            "class OptMain:\n"
            "    name = 'opt_main'\n"
            "    def can_run(self, o, m): return True\n"
            "    def score(self, o, m): return 1.0\n"
            "    def step(self, o, m): return Action.WAIT\n"
            "OPTIONS = [OptMain()]\n"
        )
    )

    class _PeakPool:
        def evaluate(self, bundle: PolicyBundle, seeds: list[int], *, cohort_id: str, generation: int = 0, store_replay: bool = False, max_steps: int | None = None, capture_snapshots: bool = False) -> tuple[list[EpisodeRecord], list[Any]]:
            _ = (generation, store_replay, max_steps, capture_snapshots)
            t = float(bundle.params.get("thresh", 0.1))
            d = max(1.0, 5.0 - 4.0 * abs(t - 0.8))
            eps = [
                EpisodeRecord(
                    run_id=f"{cohort_id}_{s}", policy_hash=bundle.policy_hash, seed=s,
                    depth=d, score=d * 100.0, xp_level=max(1, int(d)), dungeons_seen=1,
                    steps=50, turns=45, terminal_reason="death",
                )
                for s in seeds
            ]
            return eps, []

    tr = tune_bundle_params(tuned_b, _PeakPool(), list(range(8)), budget_evals=16, seed=7)  # type: ignore[arg-type]
    assert tr.improved is True
    assert abs(float(tr.best_params["thresh"]) - 0.8) < abs(0.1 - 0.8)

    # 2. Lexicographic tie-break on gate (depth tied -> dungeons_seen / score)
    base_b = PolicyBundle(policy_code=STARTER_POLICY)
    win_sc = PolicyBundle(policy_code=STARTER_POLICY + "\n# WIN_SC\n")

    class _TiePool:
        def evaluate(self, bundle: PolicyBundle, seeds: list[int], *, cohort_id: str, generation: int = 0, store_replay: bool = False, max_steps: int | None = None, capture_snapshots: bool = False) -> tuple[list[EpisodeRecord], list[Any]]:
            _ = (generation, store_replay, max_steps, capture_snapshots)
            w = "WIN_SC" in bundle.policy_code
            return (
                [
                    EpisodeRecord(
                        run_id=f"{cohort_id}_{s}", policy_hash=bundle.policy_hash, seed=s,
                        depth=1.0, score=float(60 + (s % 5)) if w else 0.0, xp_level=2 if w else 1,
                        dungeons_seen=1, steps=50, turns=45, terminal_reason="death",
                    )
                    for s in seeds
                ],
                [],
            )

    gv = run_adaptive_gate(win_sc, base_b, _TiePool(), seed_start=1000, screen_n=8, confirm_n=16)  # type: ignore[arg-type]
    assert gv.promoted is True and gv.metric == "score"

    # 3. LLM normalization, cache-safe compaction, UsageStats.from_dict, SSE 32k hard abort
    norm = normalize_assistant_message({"role": "assistant", "content": None, "reasoning_content": "r", "vendor_junk": 1})
    assert "vendor_junk" not in norm and norm["reasoning_content"] == "r"
    msgs: list[dict[str, Any]] = [
        {"role": "system", "content": "sys"},
        {"role": "assistant", "content": "", "reasoning_content": "keep", "tool_calls": [{"id": "1", "function": {"name": "x", "arguments": "a" * 300}}]},
        {"role": "tool", "tool_call_id": "1", "name": "x", "content": "t" * 2500},
        {"role": "user", "content": "u1"},
        {"role": "assistant", "content": "ok"},
        {"role": "user", "content": "u2"},
        {"role": "assistant", "content": "ok2"},
    ]
    assert compact_messages(msgs, max_chars=10_000)[1].get("reasoning_content") == "keep"
    assert "compacted" in compact_messages(msgs, max_chars=1_000)[2]["content"]
    u = UsageStats()
    u.add("architect", prompt=50, cached=10, completion=20, reasoning=5, cost=0.01)
    assert UsageStats.from_dict(u.to_dict()).prompt_tokens == 50

    seen_payloads: list[dict[str, Any]] = []

    class _FakeStreamResp:
        def __init__(self, lines: list[str]) -> None:
            self._lines = lines
            self.status_code = 200
            self.headers = {"content-type": "text/event-stream"}
            self.request = httpx.Request("POST", "https://openrouter.ai/api/v1/chat/completions")

        def __enter__(self) -> _FakeStreamResp:
            return self

        def __exit__(self, *args: Any) -> bool:
            return False

        def raise_for_status(self) -> None:
            pass

        def iter_lines(self) -> Any:
            yield from self._lines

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
            return _FakeStreamResp([
                'data: {"choices":[{"delta":{"reasoning":"' + ("x" * 30) + '"}}]}',
                'data: {"choices":[{"delta":{"reasoning":"' + ("y" * 30) + '"}}]}',
                "data: [DONE]",
            ])

    orig_client = httpx.Client
    httpx.Client = _FakeStreamClient  # type: ignore[misc]
    try:
        caller = ModelConfig(provider="openrouter", api_key="sk-test", reasoning_max_tokens=10).make_caller(u)
        with pytest.raises(ReasoningOverflowError):
            caller([{"role": "user", "content": "hi"}], None, "impl_b1")
        assert seen_payloads[-1]["reasoning"] == {"max_tokens": 10}
    finally:
        httpx.Client = orig_client  # type: ignore[misc]

    # 4. Full parallel K=2 OxEngine v2 run with Tuner
    store = OxStore(str(tmp_path / "eng.duckdb"))
    arch = ParetoArchive(store, base_b)
    b1_code = STARTER_POLICY + "\n# BRANCH_1_WEAK\n"
    b2_code = tuned_b.policy_code + "\n# BRANCH_2_WIN\n"

    class _EngPool:
        def evaluate(self, bundle: PolicyBundle, seeds: list[int], *, cohort_id: str, generation: int = 0, store_replay: bool = False, max_steps: int | None = None, capture_snapshots: bool = False) -> tuple[list[EpisodeRecord], list[Any]]:
            _ = (generation, store_replay, max_steps, capture_snapshots)
            if "BRANCH_2_WIN" in bundle.policy_code:
                t = float(bundle.params.get("thresh", 0.1))
                d = 3.0 + (2.0 if t > 0.4 else 0.0)
            elif "BRANCH_1_WEAK" in bundle.policy_code:
                d = 1.5
            else:
                d = 1.0
            return (
                [
                    EpisodeRecord(
                        run_id=f"{cohort_id}_{s}", policy_hash=bundle.policy_hash, seed=s,
                        depth=d, score=d * 100.0, xp_level=max(1, int(d)), dungeons_seen=1,
                        steps=50, turns=45, terminal_reason="death",
                    )
                    for s in seeds
                ],
                [],
            )

    def _arch_llm(m: Any, t: Any, r: str) -> dict[str, Any]:
        _ = (m, t, r)
        return {
            "role": "assistant",
            "tool_calls": [
                {
                    "id": "sh1",
                    "type": "function",
                    "function": {
                        "name": "submit_hypotheses",
                        "arguments": json.dumps({
                            "hypotheses": [
                                {"mode": "FEATURE", "parent_slot": "trunk", "target_module": "", "brief": "Try B1"},
                                {"mode": "FEATURE", "parent_slot": "trunk", "target_module": "", "brief": "Try B2"},
                            ]
                        }),
                    },
                }
            ],
        }

    def _impl_llm(m: Any, t: Any, r: str) -> dict[str, Any]:
        _ = t
        if len(m) == 2:
            code = b1_code if r == "impl_b1" else b2_code
            return {
                "role": "assistant",
                "tool_calls": [
                    {
                        "id": f"w_{r}",
                        "type": "function",
                        "function": {"name": "write_file", "arguments": json.dumps({"path": "policy.py", "content": code})},
                    }
                ],
            }
        return {"role": "assistant", "content": f"Done {r}."}

    cfg = OxConfig(
        workspace_dir=str(tmp_path / "eng_ws"),
        db_path=str(tmp_path / "eng.duckdb"),
        dev_seeds_n=8,
        gate_mode="strict",
        screen_n=8,
        confirm_n=16,
        bench_seeds_n=8,
        fan_out=2,
        architect_turns=2,
        builder_turns=2,
        tune_evals=12,
        tune_interval=1,
        smoke_steps=10,
    )
    eng = OxEngine(
        cfg=cfg,
        store=store,
        archive=arch,
        pool=_EngPool(),  # type: ignore[arg-type]
        architect_llm=_arch_llm,
        builder_llm=_impl_llm,
    )
    res = eng.run_generation(2)
    assert res.promoted is True
    assert res.branches_tested == 2
    assert res.trunk_depth >= 3.0
    assert compile_policy(arch.trunk.bundle) is not None


def test_stall_safe_ranking_and_numpy_submod_ast_reject(tmp_path: Path) -> None:
    from ox.loop import _candidate_rank

    clean_v = VectorScore(1.0, 1.0, 146.0, 2.2, 1.0, 0.0, 0.0, 0.0, 180, 32)
    stall_v = VectorScore(1.0, 1.0, 210.0, 2.7, 1.0, 0.19, 0.0, 0.0, 180, 32)
    ok_c, rank_c = _candidate_rank(clean_v, mode="PATCH", trunk_depth=1.0, trunk_stall=0.0, distill_margin=0.2)
    ok_s, rank_s = _candidate_rank(stall_v, mode="PATCH", trunk_depth=1.0, trunk_stall=0.0, distill_margin=0.2)
    assert ok_c and ok_s and rank_c > rank_s

    # AST rejects numpy.<submod> cleanly before smoke run
    np_ws = tmp_path / "np_sub"
    materialize_bundle(
        PolicyBundle(policy_code="import numpy.random\nclass Policy:\n    def step(self, o): return 0\n"),
        np_ws,
    )
    vr = validate_workspace(np_ws, run_smoke=False)
    assert not vr.ok and "numpy" in vr.format()

    # Leanest niche refuses stalling stepping stones (stall > 0.05) while fighter accepts them
    st = OxStore(str(tmp_path / "ss.duckdb"))
    base = PolicyBundle(policy_code=STARTER_POLICY + "\n" + "\n".join(f"V{i} = {i}" for i in range(10)))
    small_stall = PolicyBundle(policy_code=STARTER_POLICY)
    arch = ParetoArchive(st, base)
    arch.promote_trunk(
        base,
        VectorScore(1.0, 1.0, 140.0, 2.0, 1.0, 0.0, 0.0, 0.0, base.total_sloc, 192),
        BehavioralDescriptor(1.0, 0.3, 2.0, 0.0, base.total_sloc),
        generation=1,
        mode="PATCH",
    )
    inserted = arch.maybe_insert_niches(
        small_stall,
        VectorScore(1.03, 1.0, 216.0, 2.6, 1.0, 0.094, 0.0, 0.0, small_stall.total_sloc, 32),
        BehavioralDescriptor(1.0, 0.6, 2.5, 0.0, small_stall.total_sloc),
        generation=2,
    )
    assert "fighter" in inserted
    assert "deepest" in inserted
    assert "leanest" not in inserted


def test_sequential_gate_futility_early_confirm_and_idle_alert(tmp_path: Path) -> None:
    base_b = PolicyBundle(policy_code=STARTER_POLICY)
    dead_b = PolicyBundle(policy_code=STARTER_POLICY + "\n# DEAD_TIE\n")
    big_win_b = PolicyBundle(policy_code=STARTER_POLICY + "\n# BIG_WIN\n")

    class _SeqPool:
        def evaluate(
            self,
            bundle: PolicyBundle,
            seeds: list[int],
            *,
            cohort_id: str,
            generation: int = 0,
            store_replay: bool = False,
            max_steps: int | None = None,
            capture_snapshots: bool = False,
        ) -> tuple[list[EpisodeRecord], list[Any]]:
            _ = (generation, store_replay, max_steps, capture_snapshots)
            if "BIG_WIN" in bundle.policy_code:
                d, sc = 2.0, 200.0
            else:
                d, sc = 1.0, 100.0
            return (
                [
                    EpisodeRecord(
                        run_id=f"{cohort_id}_{s}", policy_hash=bundle.policy_hash, seed=s,
                        depth=d, score=sc, xp_level=1, dungeons_seen=1,
                        steps=50, turns=45, terminal_reason="death",
                    )
                    for s in seeds
                ],
                [],
            )

    # Dead tie stops immediately at n=32 (never wastes 384 episodes!)
    gv_fut = run_adaptive_gate(dead_b, base_b, _SeqPool(), seed_start=100, screen_n=32, confirm_n=192)  # type: ignore[arg-type]
    assert gv_fut.promoted is False
    assert gv_fut.status == "REJECT_FUTILITY"
    assert gv_fut.n_pairs == 32

    # Overwhelming depth win promotes early at n=64 (never wastes 192!)
    gv_win = run_adaptive_gate(big_win_b, base_b, _SeqPool(), seed_start=200, screen_n=32, confirm_n=192)  # type: ignore[arg-type]
    assert gv_win.promoted is True
    assert gv_win.n_pairs == 64
    assert "early-confirm" in gv_win.reason

    # Diagnoser emits Idle bottleneck alert when wait >= 40% with ~0% movement
    eps = [
        EpisodeRecord(
            run_id=f"i{i}", policy_hash="h", seed=i, depth=1.0, score=0.0, xp_level=1,
            dungeons_seen=1, steps=100, turns=100, terminal_reason="death",
            skill_stats={"wait": {"name": "wait", "activations": 80, "sum_turn_delta": 80, "sum_hp_delta": -5, "pos_moves": 0, "zero_turn_stalls": 0, "oscillations": 0, "overrides": 0}},
        )
        for i in range(4)
    ]
    pkt = build_diagnostic_packet(eps, [])
    assert "Idle bottleneck" in pkt.markdown

    # failed_ideas_summary surfaces rejected gens cleanly
    st = OxStore(str(tmp_path / "fi.duckdb"))
    st.save_generation(
        gen_idx=1, mode="PATCH", parent_slot="trunk", parent_hash="abc",
        hypotheses=[{"target_module": "skills/descend.py", "brief": "Add door opening"}],
        selected_summary="s", promoted=False, promoted_slot="",
        gate={"status": "REJECT_STALL"}, vector={}, usage={}, bench_depth=1.0, bench_p90=1.0,
    )
    fi = st.failed_ideas_summary()
    assert "G1 [REJECT_STALL]" in fi and "skills/descend.py" in fi


def test_ox_v3_build_iterate_rebuild_and_eval_dev(tmp_path: Path) -> None:
    from ox.prompts import REBUILD_PROMPT, RETROSPECT_PROMPT

    # Prompts explicitly name-drop all five architectural layers
    for layer in ("core", "meta", "macro", "meso", "micro"):
        assert layer in REBUILD_PROMPT.lower(), f"Missing `{layer}` in REBUILD_PROMPT"
        assert layer in RETROSPECT_PROMPT.lower(), f"Missing `{layer}` in RETROSPECT_PROMPT"

    # OptionScheduler calls on_level_change when obs.delta.level_changed is True
    reset_calls = {"n": 0}

    class _ResetOpt:
        name = "r"

        def on_level_change(self, obs: Any, mem: Any) -> None:
            _ = (obs, mem)
            reset_calls["n"] += 1

        def can_run(self, obs: Any, mem: Any) -> bool:
            return True

        def score(self, obs: Any, mem: Any) -> float:
            return 1.0

        def step(self, obs: Any, mem: Any) -> Any:
            return Action.WAIT

    class _LvlObs:
        def __init__(self, dlevel: int, dl_delta: int) -> None:
            self.dungeon_num = 0
            self.dlevel = dlevel
            self.y = 1
            self.x = 1
            self.delta = EventDelta(turn_delta=1, pos_delta=(0, 0), dlevel_delta=dl_delta)
            self.mem = type("M", (), {"params": {}})()

    sched = OptionScheduler([_ResetOpt()])
    sched.step(_LvlObs(1, 0))
    assert reset_calls["n"] == 0
    sched.step(_LvlObs(2, 1))
    assert reset_calls["n"] == 1

    # Live NLE eval_dev tool runs end-to-end and reports metrics/actions/options/tails
    ws = tmp_path / "ed_ws"
    materialize_bundle(PolicyBundle(policy_code=STARTER_POLICY), ws)
    ed_store = OxStore(str(tmp_path / "ed.duckdb"))
    ed_tools = OxTools(ws, ed_store, generation=1, dev_seeds=[1, 2, 3, 4], dev_max_steps=40)
    ed_out = ed_tools.eval_dev(n=4, max_steps=40)
    assert "eval_dev" in ed_out and "Actions:" in ed_out and "Options:" in ed_out

    # Full BUILD (g1, empty ws) -> ITERATE (g2) -> REBUILD (g5, zero old code!) lifecycle
    base_b = PolicyBundle(policy_code=STARTER_POLICY)
    build_code = STARTER_POLICY + "\n# UNIQUE_OLD_BUILD_MARKER\n"
    rebuild_code = STARTER_POLICY + "\n# CLEAN_REBUILD_V2\n"

    class _LifecyclePool:
        def evaluate(
            self,
            bundle: PolicyBundle,
            seeds: list[int],
            *,
            cohort_id: str,
            generation: int = 0,
            store_replay: bool = False,
            max_steps: int | None = None,
            capture_snapshots: bool = False,
        ) -> tuple[list[EpisodeRecord], list[Any]]:
            _ = (generation, store_replay, max_steps, capture_snapshots)
            if "CLEAN_REBUILD_V2" in bundle.policy_code:
                d = 3.5
            elif "UNIQUE_OLD_BUILD_MARKER" in bundle.policy_code:
                d = 1.8
            else:
                d = 1.0
            return (
                [
                    EpisodeRecord(
                        run_id=f"{cohort_id}_{s}", policy_hash=bundle.policy_hash, seed=s,
                        depth=d, score=d * 100.0, xp_level=max(1, int(d)), dungeons_seen=1,
                        steps=50, turns=45, terminal_reason="death",
                    )
                    for s in seeds
                ],
                [],
            )

    seen_rebuild_prompt: list[str] = []
    seen_build_files: list[list[str]] = []

    def _arch_fn(msgs: Any, tools: Any, role: str) -> dict[str, Any]:
        _ = (msgs, tools)
        if role == "retrospect":
            return {"role": "assistant", "content": "- Worked: moving\n- Failed: stalls\n- Next: core/meta/macro/meso/micro"}
        return {
            "role": "assistant",
            "tool_calls": [
                {
                    "id": "sh",
                    "type": "function",
                    "function": {
                        "name": "submit_hypotheses",
                        "arguments": json.dumps({
                            "hypotheses": [
                                {"mode": "PATCH", "parent_slot": "trunk", "brief": "No-op iter"},
                            ]
                        }),
                    },
                }
            ],
        }

    def _impl_fn(msgs: Any, tools: Any, role: str) -> dict[str, Any]:
        _ = tools
        user_txt = str(msgs[1]["content"])
        if role == "build" and len(msgs) == 2:
            seen_build_files.append(["empty"])
            return {
                "role": "assistant",
                "tool_calls": [
                    {
                        "id": "wb1",
                        "type": "function",
                        "function": {"name": "write_file", "arguments": json.dumps({"path": "policy.py", "content": build_code})},
                    }
                ],
            }
        if role == "rebuild" and len(msgs) == 2:
            seen_rebuild_prompt.append(user_txt)
            return {
                "role": "assistant",
                "tool_calls": [
                    {
                        "id": "wr1",
                        "type": "function",
                        "function": {"name": "write_file", "arguments": json.dumps({"path": "policy.py", "content": rebuild_code})},
                    }
                ],
            }
        return {"role": "assistant", "content": f"Done {role}."}

    lc_store = OxStore(str(tmp_path / "lc.duckdb"))
    lc_arch = ParetoArchive(lc_store, base_b)
    lc_cfg = OxConfig(
        workspace_dir=str(tmp_path / "lc_ws"),
        db_path=str(tmp_path / "lc.duckdb"),
        dev_seeds_n=8,
        gate_mode="strict",
        screen_n=8,
        confirm_n=16,
        bench_seeds_n=8,
        fan_out=1,
        architect_turns=1,
        builder_turns=2,
        rebuild_turns=2,
        rebuild_patience=2,
        tune_evals=10,
        tune_min_depth=2.0,  # Must NOT trigger on d=1.8!
        smoke_steps=10,
    )
    eng = OxEngine(
        cfg=lc_cfg,
        store=lc_store,
        archive=lc_arch,
        pool=_LifecyclePool(),  # type: ignore[arg-type]
        architect_llm=_arch_fn,
        builder_llm=_impl_fn,
    )
    # Gen 1: fresh BUILD promotes d=1.8
    r1 = eng.run_generation(1)
    assert r1.mode == "BUILD" and r1.promoted is True
    assert r1.tuned is False  # d=1.8 < tune_min_depth=2.0
    # Gen 2 & 3: stalled ITERATE (unchanged) raises gens_since_promotion -> 2
    r2 = eng.run_generation(2)
    r3 = eng.run_generation(3)
    assert r2.mode == "PATCH" and r2.promoted is False
    assert r3.mode == "PATCH" and r3.promoted is False
    # Gen 4: triggers clean-slate REBUILD with ZERO old code in prompt!
    r4 = eng.run_generation(4)
    assert r4.mode == "REBUILD" and r4.promoted is True
    assert r4.trunk_depth == 3.5
    assert seen_rebuild_prompt and "UNIQUE_OLD_BUILD_MARKER" not in seen_rebuild_prompt[0]
    assert "core" in seen_rebuild_prompt[0].lower() and "micro" in seen_rebuild_prompt[0].lower()
    assert lc_store.next_epoch_idx() == 3  # Epoch 1 (BUILD) + Epoch 2 (REBUILD)
    epochs_md = lc_store.render_epochs_md()
    assert "Epoch 1" in epochs_md and "Epoch 2" in epochs_md


def test_llm_judge_no_gate_and_reasoning_logging(tmp_path: Path) -> None:
    import httpx
    import pytest

    # 1. llm_calls logs full reasoning + content + tool_calls + aborted SSE runs
    st = OxStore(str(tmp_path / "llm_log.duckdb"))
    logged: list[dict[str, Any]] = []

    class _FakeResp:
        def __init__(self, lines: list[str]) -> None:
            self._lines = lines
            self.status_code = 200
            self.headers = {"content-type": "text/event-stream"}
            self.request = httpx.Request("POST", "https://openrouter.ai/api/v1/chat/completions")

        def __enter__(self) -> _FakeResp:
            return self

        def __exit__(self, *args: Any) -> bool:
            return False

        def raise_for_status(self) -> None:
            pass

        def iter_lines(self) -> Any:
            yield from self._lines

    next_stream: list[str] = []

    class _FakeClient:
        def __init__(self, timeout: Any = None) -> None:
            _ = timeout

        def __enter__(self) -> _FakeClient:
            return self

        def __exit__(self, *args: Any) -> bool:
            return False

        def stream(self, method: str, url: str, headers: Any = None, json: Any = None) -> _FakeResp:
            _ = (method, url, headers, json)
            return _FakeResp(list(next_stream))

    orig_client = httpx.Client
    httpx.Client = _FakeClient  # type: ignore[misc]
    try:
        caller = ModelConfig(
            provider="openrouter", api_key="sk-test", reasoning_max_tokens=10
        ).make_caller(
            UsageStats(),
            call_logger=lambda r: (logged.append(r), st.log_llm_call(r)),
            gen_getter=lambda: 7,
        )
        # Normal streamed call
        next_stream = [
            'data: {"choices":[{"delta":{"reasoning":"my exact thought"}}]}',
            'data: {"choices":[{"delta":{"content":"final answer"},"finish_reason":"stop"}],"usage":{"prompt_tokens":12,"completion_tokens":8,"completion_tokens_details":{"reasoning_tokens":5},"cost":0.002}}',
            "data: [DONE]",
        ]
        caller([{"role": "user", "content": "hi"}], None, "judge")
        # Aborted runaway reasoning call (> 10 * 4 = 40 chars)
        next_stream = [
            'data: {"choices":[{"delta":{"reasoning":"' + ("z" * 50) + '"}}]}',
            "data: [DONE]",
        ]
        with pytest.raises(ReasoningOverflowError):
            caller([{"role": "user", "content": "hi"}], None, "impl_b1")
    finally:
        httpx.Client = orig_client  # type: ignore[misc]

    con = st.connect(read_only=True)
    try:
        rows = con.execute(
            "SELECT generation, role, reasoning_text, content_text, reasoning_tokens, aborted FROM llm_calls ORDER BY aborted"
        ).fetchall()
    finally:
        con.close()
    assert len(rows) == 2
    assert rows[0] == (7, "judge", "my exact thought", "final answer", 5, False)
    assert rows[1][1] == "impl_b1" and rows[1][5] is True and "zzz" in rows[1][2]

    # 2. gate_mode="llm" promotes even with noisy/non-significant depth when the model decides "promote",
    #    and supports "rebuild" decision while silently preserving best_bench.
    base_b = PolicyBundle(policy_code=STARTER_POLICY)
    noisy_b = PolicyBundle(policy_code=STARTER_POLICY + "\n# NOISY_STEPPING_STONE\n")

    class _NoisyPool:
        def evaluate(
            self,
            bundle: PolicyBundle,
            seeds: list[int],
            *,
            cohort_id: str,
            generation: int = 0,
            store_replay: bool = False,
            max_steps: int | None = None,
            capture_snapshots: bool = False,
        ) -> tuple[list[EpisodeRecord], list[Any]]:
            _ = (generation, store_replay, max_steps, capture_snapshots)
            is_noisy = "NOISY_STEPPING_STONE" in bundle.policy_code
            # Tiny non-significant depth change (+0.0) with higher score/doors + 10% stall
            return (
                [
                    EpisodeRecord(
                        run_id=f"{cohort_id}_{s}", policy_hash=bundle.policy_hash, seed=s,
                        depth=1.0, score=220.0 if is_noisy else 10.0, xp_level=2 if is_noisy else 1,
                        dungeons_seen=2 if is_noisy else 1, steps=50, turns=45,
                        terminal_reason="zero_turn_stall" if (is_noisy and s % 10 == 0) else "death",
                    )
                    for s in seeds
                ],
                [],
            )

    j_store = OxStore(str(tmp_path / "judge.duckdb"))
    j_arch = ParetoArchive(j_store, base_b)
    j_cfg = OxConfig(
        workspace_dir=str(tmp_path / "j_ws"),
        db_path=str(tmp_path / "judge.duckdb"),
        gate_mode="llm",
        judge_n=12,
        dev_seeds_n=8,
        bench_seeds_n=8,
        fan_out=1,
        rebuild_turns=2,
        builder_turns=2,
        smoke_steps=10,
    )

    def _judge_arch(m: Any, t: Any, r: str) -> dict[str, Any]:
        _ = (m, t)
        if r == "judge":
            return {
                "role": "assistant",
                "tool_calls": [
                    {
                        "id": "j1",
                        "type": "function",
                        "function": {
                            "name": "decide_candidate",
                            "arguments": json.dumps({"decision": "promote", "rationale": "Real door/score jump despite stall."}),
                        },
                    }
                ],
            }
        return {"role": "assistant", "content": "retro"}

    def _judge_impl(m: Any, t: Any, r: str) -> dict[str, Any]:
        _ = (t, r)
        if len(m) == 2:
            return {
                "role": "assistant",
                "tool_calls": [
                    {
                        "id": "w1",
                        "type": "function",
                        "function": {"name": "write_file", "arguments": json.dumps({"path": "policy.py", "content": noisy_b.policy_code})},
                    }
                ],
            }
        return {"role": "assistant", "content": "Done."}

    j_eng = OxEngine(
        cfg=j_cfg, store=j_store, archive=j_arch, pool=_NoisyPool(),  # type: ignore[arg-type]
        architect_llm=_judge_arch, builder_llm=_judge_impl,
    )
    jr = j_eng.run_generation(1)
    assert jr.promoted is True
    assert jr.gate is not None and jr.gate.status == "LLM_PROMOTE"
    assert j_arch.trunk.policy_hash == noisy_b.policy_hash
    assert "best_bench" in j_arch.slots


def test_perception_doorway_physics_and_memory() -> None:
    import numpy as np

    from ox.env import _CMAP_OFF, _IS_BOULDER_LUT, _MAX_GLYPH

    # 1. Doorway physics in bfs_distances / path_step: forbid diagonal steps INTO and OUT OF no_diag tiles.
    walk = np.ones((5, 5), dtype=bool)
    no_diag = np.zeros((5, 5), dtype=bool)
    no_diag[2, 2] = True  # doorway at (2, 2)
    # Without no_diag: (1,1) -> (2,2) is 1 diagonal step.
    assert bfs_distances(walk, (1, 1), allow_diagonal=True)[2, 2] == 1
    assert path_step(walk, (1, 1), (2, 2), allow_diagonal=True) == (1, 1)
    # With no_diag: must enter (2, 2) cardinally -> distance 2, step is cardinal!
    d_nd = bfs_distances(walk, (1, 1), allow_diagonal=True, no_diag=no_diag)
    assert d_nd[2, 2] == 2
    s_in = path_step(walk, (1, 1), (2, 2), allow_diagonal=True, no_diag=no_diag)
    assert s_in in {(1, 0), (0, 1)}
    # Stepping OUT of a doorway (2, 2) to (3, 3) also cannot go diagonally!
    d_out = bfs_distances(walk, (2, 2), allow_diagonal=True, no_diag=no_diag)
    assert d_out[3, 3] == 2
    s_out = path_step(walk, (2, 2), (3, 3), allow_diagonal=True, no_diag=no_diag)
    assert s_out in {(1, 0), (0, 1)}

    # 2. Custom no_diag mask must NOT collide with obs.door_mask in Obs._bfs_cache.
    env = NetHackEnv(max_steps=80)
    try:
        obs = env.reset(seed=7)
        # Seed 7 has a vertical closed door at (11, 11) (verified NLE 3.6.6 layout).
        assert obs.is_closed_door(11, 11) is True
        assert bool(obs.door_mask[11, 11]) is True
        assert bool(obs.unexplored_frontier_mask(include_doors=True)[11, 11]) is True
        assert bool(obs.unexplored_frontier_mask(include_doors=False)[11, 11]) is False

        # Verify Obs._bfs_cache isolates custom no_diag from obs.door_mask.
        pm = obs.passable_mask
        dm = obs.door_mask
        custom_nd = np.zeros_like(dm)
        d_door = obs.bfs_distances(pm, no_diag=dm)
        d_custom = obs.bfs_distances(pm, no_diag=custom_nd)
        d_plain = obs.bfs_distances(pm, no_diag=None)
        assert np.array_equal(d_custom, d_plain)
        # Ensure custom_nd wasn't poisoned by cached dm result (and vice versa).
        assert obs.bfs_distances(pm, no_diag=dm) is d_door

        # Verify Valkyrie starting InvItem rich parsing (enchantment incl. leading +N, quantity, quiver/unpaid).
        inv = obs.inventory
        assert inv
        assert any(it.is_weapon and it.enchantment is not None for it in inv), inv
        assert any(it.is_weapon and it.is_wielded and it.quantity == 1 for it in inv), inv
        assert any(it.is_food and it.quantity >= 1 for it in inv), inv
        assert all(not it.is_quivered and it.unpaid_price == 0 for it in inv), inv

        # Leading enchantment regex check (e.g. "+1 long sword" with no leading space)
        from ox.env import _ENCH_RE, _QTY_RE, _UNPAID_RE

        assert _ENCH_RE.search("+1 long sword (weapon in hand)") is not None
        assert _ENCH_RE.search("an uncursed +2 dagger") is not None
        assert _QTY_RE.match("7 +0 daggers (in quiver)") is not None
        assert _UNPAID_RE.search("a potion of healing (unpaid, 100 zm)") is not None

        # Verify Action.SEARCH updates searched_counts on current tile.
        start_pos = obs.pos
        obs, _, _ = env.step(Action.SEARCH)
        assert obs.mem.searched_counts.get(start_pos, 0) == 1

        # Verify safe_passable_mask excludes traps, boulders, and locked doors (self always True).
        boulder_gs = np.nonzero(_IS_BOULDER_LUT)[0]
        assert len(boulder_gs) > 0
        # Inject a known locked door and verify safe_passable_mask & frontier(include_doors=True) exclude it.
        obs.mem.locked_doors.add((11, 11))
        obs._safe_passable_cache = None
        obs._frontier_cache_incl = None
        assert bool(obs.safe_passable_mask[11, 11]) is False
        assert bool(obs.unexplored_frontier_mask(include_doors=True)[11, 11]) is False
        obs.mem.locked_doors.discard((11, 11))
        obs._safe_passable_cache = None
        obs._frontier_cache_incl = None

        # Walk to (12, 11) directly south of horizontal door (11, 11) and open it -> stays in door_mask, no longer closed.
        for _ in range(15):
            if obs.pos == (12, 11):
                break
            st = obs.path_step(obs.safe_passable_mask, (12, 11), no_diag=obs.door_mask)
            if st == (0, 0):
                break
            obs, _, _ = env.step(st)
        assert obs.pos == (12, 11)
        assert obs.adjacent_closed_doors() == [(11, 11)]
        for _ in range(6):
            if not obs.is_closed_door(11, 11):
                break
            obs, _, _ = env.step(seq(Action.OPEN, (-1, 0)))
        assert obs.is_closed_door(11, 11) is False
        assert bool(obs.door_mask[11, 11]) is True

        # Verify is_oscillating detects A->B->A->B and not linear movement.
        obs.mem.pos_history.clear()
        for p in [(0, 1, 5, 5), (0, 1, 5, 6), (0, 1, 5, 5), (0, 1, 5, 6)]:
            obs.mem.pos_history.append(p)
        assert obs.mem.is_oscillating is True
        obs.mem.pos_history.append((0, 1, 5, 7))
        assert obs.mem.is_oscillating is False

        # Verify objects_here(): walk onto a visible floor object (e.g. gold), confirm remembered under '@', then pick up.
        # (Use a real visible object so a pet cannot race-steal a freshly dropped item underneath us.)
        target_obj = next((o for o in obs.visible_objects() if o.oclass_name != "boulder"), None)
        if target_obj is None:
            drop_item = next(it for it in obs.inventory if "lamp" in it.name.lower())
            drop_pos = obs.pos
            obs, _, _ = env.step(seq(Action.DROP, drop_item.letter))
            for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                ny, nx = drop_pos[0] + dy, drop_pos[1] + dx
                if 0 <= ny < 21 and 0 <= nx < 79 and bool(obs.safe_passable_mask[ny, nx]) and not obs.is_closed_door(ny, nx):
                    obs, _, _ = env.step((dy, dx))
                    break
            target_obj = next(o for o in obs.visible_objects() if o.oclass_name != "boulder")
        obj_pos = (target_obj.y, target_obj.x)
        obj_name = target_obj.name
        for _ in range(15):
            if obs.pos == obj_pos:
                break
            st = obs.path_step(obs.safe_passable_mask, obj_pos, no_diag=obs.door_mask)
            if st == (0, 0):
                break
            obs, _, _ = env.step(st)
        assert obs.pos == obj_pos
        here = obs.objects_here()
        assert len(here) == 1 and here[0].name == obj_name
        # Pick it up -> objects_here() clears!
        obs, _, _ = env.step(Action.PICKUP)
        if obs.in_menu:
            obs, _, _ = env.step(Action.ESC)
        assert len(obs.objects_here()) == 0

        # Verify trap & boulder masks use valid LUTs (synthetic injection into remembered_glyphs).
        # Find a real trap glyph via _MAX_GLYPH and _CMAP_OFF (trap cmap offsets 42..44).
        trap_g = _CMAP_OFF + 42
        boulder_g = int(boulder_gs[0])
        assert 0 <= trap_g < _MAX_GLYPH
        ty, tx = 1, 1
        by, bx = 1, 2
        obs.mem.remembered_glyphs[ty, tx] = trap_g
        obs.mem.remembered_glyphs[by, bx] = boulder_g
        obs.mem.remembered_chars[ty, tx] = ord("^")
        obs.mem.remembered_chars[by, bx] = ord("`")
        obs._chars[ty, tx] = ord(" ")
        obs._chars[by, bx] = ord(" ")
        obs._trap_mask_cache = None
        obs._boulder_mask_cache = None
        obs._passable_cache = None
        obs._safe_passable_cache = None
        assert bool(obs.trap_mask[ty, tx]) is True
        assert obs.is_boulder(by, bx) is True
        assert (by, bx) in obs.boulder_positions
        assert bool(obs.safe_passable_mask[ty, tx]) is False
        assert bool(obs.safe_passable_mask[by, bx]) is False

        # Verify stair_graph records level transition.
        obs.mem.update(
            level_key=(0, 2),
            y=obs.y,
            x=obs.x,
            chars=obs.chars,
            glyphs=obs.glyphs,
            turn_advanced=True,
        )
        assert (0, 2) in obs.mem.stair_graph.get((0, 1), set())
    finally:
        env.close()


def test_v4_five_layer_safeguards(tmp_path: Path) -> None:
    from ox.llm import _has_repetition_loop
    from ox.loop.agents import _run_tool_loop

    # 1. Core: repetition loop detector catches degenerate CoT loops without false positives
    loop_txt = "\n\n".join(["Let me write."] * 16)
    alt_txt = "\n\n".join(["Let me write policy.py.", "Then core.py.", "Then eval_dev."] * 9)
    normal_txt = "\n".join(f"Checking hypothesis step {i} against snapshot data." for i in range(25))
    assert _has_repetition_loop(loop_txt) is not None
    assert _has_repetition_loop(alt_txt) is not None
    assert _has_repetition_loop(normal_txt) is None

    # 2. Core: OX_API_BRIEF documents MonsterObs/ObjectObs fields incl. is_pet and is_corpse
    assert ".is_pet" in OX_API_BRIEF and ".difficulty" in OX_API_BRIEF
    assert ".is_corpse" in OX_API_BRIEF

    # 3. Core: OptionScheduler clears active_name on level_changed
    class _DummyOpt:
        name = "explore"

        def can_run(self, obs: Any, mem: Any) -> bool:
            return True

        def score(self, obs: Any, mem: Any) -> float:
            return 1.0

        def step(self, obs: Any, mem: Any) -> Any:
            return Action.WAIT

    class _LvlObs2:
        def __init__(self, dlevel: int, dl_delta: int) -> None:
            self.dungeon_num = 0
            self.dlevel = dlevel
            self.y = 1
            self.x = 1
            self.delta = EventDelta(turn_delta=1, pos_delta=(0, 0), dlevel_delta=dl_delta)
            self.mem = type("M", (), {"params": {}})()

    sched = OptionScheduler([_DummyOpt()])
    sched.step(_LvlObs2(1, 0))
    assert sched.active_name == "explore"
    sched.step(_LvlObs2(2, 1))
    # active_name cleared before re-scoring, then re-picked for the new floor cleanly
    # Verify clearing explicitly when no option can run on the new floor
    class _StopOpt:
        name = "stop_on_2"

        def can_run(self, obs: Any, mem: Any) -> bool:
            return obs.dlevel == 1

        def score(self, obs: Any, mem: Any) -> float:
            return 1.0

        def step(self, obs: Any, mem: Any) -> Any:
            return Action.WAIT

    sched2 = OptionScheduler([_StopOpt()])
    sched2.step(_LvlObs2(1, 0))
    assert sched2.active_name == "stop_on_2"
    sched2.step(_LvlObs2(2, 1))
    assert sched2.active_name is None

    # 4. Meta: _run_tool_loop retries once on ReasoningOverflowError when retry_on_overflow=True
    ws = tmp_path / "retry_ws"
    ws.mkdir(parents=True, exist_ok=True)
    st = OxStore(str(tmp_path / "retry.duckdb"))
    tools = OxTools(ws, st, generation=1)
    calls = {"n": 0}

    def _flaky_llm(msgs: Any, tool_defs: Any, role: str) -> dict[str, Any]:
        _ = (msgs, tool_defs, role)
        calls["n"] += 1
        if calls["n"] == 1:
            raise ReasoningOverflowError("loop")
        return {"role": "assistant", "content": "recovered"}

    notes, turns = _run_tool_loop(
        llm=_flaky_llm,
        role_tag="rebuild",
        msgs=[{"role": "system", "content": "s"}, {"role": "user", "content": "u"}],
        tools=tools,
        max_turns=3,
        final_turn_prompt="finish",
        log_label="REBUILD",
        retry_on_overflow=True,
    )
    assert notes == "recovered" and turns == 2 and calls["n"] == 2

    # 5. Macro: explorer niche enforces 0.85 * trunk depth floor
    arch_st = OxStore(str(tmp_path / "exp_arch.duckdb"))
    base_b = PolicyBundle(policy_code=STARTER_POLICY)
    arch = ParetoArchive(arch_st, base_b)
    arch.promote_trunk(
        base_b,
        VectorScore(2.0, 3.0, 200.0, 2.0, 1.0, 0.0, 0.0, 0.0, base_b.total_sloc, 64),
        BehavioralDescriptor(1.0, 1.0, 1.0, 0.0, base_b.total_sloc),
        generation=1,
        mode="PATCH",
    )
    weak_exp = PolicyBundle(policy_code=STARTER_POLICY + "\n# WEAK_EXP\n")
    inserted_w = arch.maybe_insert_niches(
        weak_exp,
        VectorScore(1.6, 2.0, 100.0, 1.5, 1.2, 0.0, 0.0, 0.0, weak_exp.total_sloc, 64),
        BehavioralDescriptor(1.5, 2.5, 1.0, 0.0, weak_exp.total_sloc),
        generation=2,
    )
    assert "explorer" not in inserted_w  # 1.6 < 0.85 * 2.0 = 1.7

    # 6. Meso: Diagnoser flags thrash/oscillation bottleneck, non-compass actions & rare verbs (<0.1%)
    eps = [
        EpisodeRecord(
            run_id=f"th{i}",
            policy_hash="h",
            seed=i,
            depth=1.0,
            score=50.0,
            xp_level=1,
            dungeons_seen=1,
            steps=1000,
            turns=1000,
            osc_count=50,
            terminal_reason="death",
            action_hist={"E": 1000, "DOWN": 1, "seq(OPEN,E)": 1, "seq(WIELD,a)": 20, "seq(WIELD,b)": 20},
            skill_stats={
                "fight": {
                    "name": "fight",
                    "activations": 400,
                    "sum_turn_delta": 400,
                    "sum_hp_delta": -5,
                    "pos_moves": 320,
                    "zero_turn_stalls": 0,
                    "oscillations": 60,
                    "overrides": 0,
                }
            },
        )
        for i in range(4)
    ]
    pkt = build_diagnostic_packet(eps, [])
    assert "Thrash / oscillation bottleneck" in pkt.markdown
    assert "Non-compass actions:" in pkt.markdown
    assert "seq(WIELD,a):80" in pkt.markdown
    assert "Barely-used verbs (<0.1%):" in pkt.markdown
    assert "DOWN:4" in pkt.markdown

    # 7. Pure C permonst flags, corpse_monster resolution, adjacent_monsters, & short-line loop guard
    from ox.env.memory import monster_meta_from_corpse_name

    kob = monster_meta_from_corpse_name("a fresh kobold corpse")
    assert kob is not None and kob.is_poisonous is True and kob.is_undead is False
    kz = monster_meta_from_corpse_name("a partly eaten kobold zombie corpse")
    assert kz is not None and kz.is_poisonous is True and kz.is_undead is True
    ab = monster_meta_from_corpse_name("an acid blob corpse")
    assert ab is not None and ab.is_acidic is True
    jk = monster_meta_from_corpse_name("a jackal corpse")
    assert jk is not None and jk.is_poisonous is False and jk.is_acidic is False and jk.nutrition == 250
    kit = monster_meta_from_corpse_name("a kitten corpse")
    assert kit is not None and kit.is_domestic is True

    # Short token-split lines from BPE streaming must NOT false-positive
    bpe_lines = "\n".join(['. "What', "you want"] * 12)
    assert _has_repetition_loop(bpe_lines) is None

    # OX_API_BRIEF documents priority cascade + pure C flags
    assert "adjacent_monsters" in OX_API_BRIEF and "corpse_monster" in OX_API_BRIEF
    assert "is_poisonous" in OX_API_BRIEF and "class Policy" in OX_API_BRIEF

    # Live NLE adjacent_monsters(exclude_pets=True/False) on seed 7 (starting little dog/kitten is adjacent)
    env = NetHackEnv(max_steps=10)
    try:
        obs = env.reset(seed=7)
        adj_all = obs.adjacent_monsters(exclude_pets=False)
        adj_hostile = obs.adjacent_monsters(exclude_pets=True)
        assert any(m.is_pet and m.is_domestic for m in adj_all)
        assert all(not m.is_pet for m in adj_hostile)
    finally:
        env.close()

    # 8. ObjectObs.is_food parity with InvItem.is_food
    from ox.env import ObjectObs

    assert ObjectObs(0, 0, "%", 0, "food ration", "food", False).is_food is True
    assert ObjectObs(0, 0, ")", 0, "dagger", "weapon", False).is_food is False

    # 9. Diagnoser emits Horizon-wandering alert when >=20% hit horizon at mean_depth < 2.5
    hz_eps = [
        EpisodeRecord(
            run_id=f"hz{i}",
            policy_hash="h",
            seed=i,
            depth=1.0,
            score=100.0,
            xp_level=2,
            dungeons_seen=1,
            steps=6000,
            turns=4000,
            terminal_reason="horizon",
            action_hist={"E": 5000, "DOWN": 1},
        )
        for i in range(4)
    ]
    hz_pkt = build_diagnostic_packet(hz_eps, [])
    assert "Horizon-wandering alert:" in hz_pkt.markdown
    assert "SEARCH=0" in hz_pkt.markdown and "KICK=0" in hz_pkt.markdown

    # 10. _consume_sse_stream wall-clock reasoning timeout aborts even with tiny reasoning_chars
    import httpx
    import pytest

    from ox.llm import _consume_sse_stream

    class _SlowResp:
        def iter_lines(self) -> Any:
            import time

            yield 'data: {"choices":[{"delta":{"reasoning":"tiny"}}]}'
            time.sleep(0.05)
            yield 'data: {"choices":[{"delta":{"reasoning":"still tiny"}}]}'
            yield "data: [DONE]"

    with pytest.raises(ReasoningOverflowError, match="timeout"):
        _consume_sse_stream(
            _SlowResp(),  # type: ignore[arg-type]
            rmax=32768,
            usage=None,
            role="impl_b1",
            reasoning_timeout_secs=0.01,
        )

    _ = httpx
    # 11. EvalPool defaults match faster CPU budget & _terminate_pool resets cleanly
    ep_pool = EvalPool(workers=1)
    assert ep_pool.max_steps == 6_000 and ep_pool.batch_timeout_secs == 240.0
    ep_pool._terminate_pool()
    ep_pool.close()
