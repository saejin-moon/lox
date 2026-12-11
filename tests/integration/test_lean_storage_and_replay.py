"""Unit, boundary, and adversarial tests for lean storage, replay tools, and `validate_workspace`."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from lox.author.workspace_tools import WorkspaceTools, render_trace_window
from lox.core.records import (
    RunRecord,
    compute_policy_hash,
    detect_entropy_collapse,
    pack_step_offsets,
    unpack_step_offsets,
)
from lox.db.run_store import RunStore
from lox.db.schema import connect_db
from lox.env.actions import Action
from lox.env.harness import NetHackHarness
from lox.env.nethack.adapter import NetHackAdapter
from lox.lang.bundle import write_skills_dir
from lox.lang.starter import build_clean_option_a_starter
from lox.lang.validate import validate_workspace
from lox.runner.pool import PersistentEvalPool


def test_step_offset_packing_and_entropy_collapse_boundaries() -> None:
    assert pack_step_offsets([]) == b""
    assert unpack_step_offsets(b"") == ()
    assert unpack_step_offsets(None) == ()

    offsets = [0, 1, 2, 5, 1024, 65539]
    packed = pack_step_offsets(offsets)
    assert len(packed) == len(offsets) * 4
    assert list(unpack_step_offsets(packed)) == offsets

    # Short sequence -> None
    assert detect_entropy_collapse(["SEARCH"] * 10, window=40) is None
    # Constant action on unchanging state -> collapses immediately at window boundary
    collapse = detect_entropy_collapse(["SEARCH"] * 60, [111] * 60, window=40)
    assert collapse == 40
    # Varied actions across changing states -> no collapse
    varied_acts = ["N", "E", "S", "W", "NE", "NW", "SE", "SW"] * 10
    varied_states = list(range(len(varied_acts)))
    assert detect_entropy_collapse(varied_acts, varied_states, window=40) is None


def test_raw_progress_metrics_unblended_and_zero_safe() -> None:
    adapter = NetHackAdapter()
    p1, aux1 = adapter.raw_progress_metrics(
        {"max_depth": 4, "score": 0, "xp_level": 1, "final_ac": 0, "turns": 500}
    )
    p2, aux2 = adapter.raw_progress_metrics(
        {"max_depth": 4, "score": 99999, "xp_level": 12, "final_ac": -10, "turns": 500}
    )
    # Pure primary metric is strictly unblended max_depth (zero score/XL jitter)
    assert p1 == 4.0
    assert p2 == 4.0
    assert aux1["final_ac"] == 0.0
    assert aux1["score"] == 0.0
    assert aux2["score"] == 99999.0


def test_exact_replay_bytes_parity() -> None:
    """replay_bytes(exact_mem=True, settle_prompts=False) matches live state and continuations bit-for-bit."""
    actions = [
        Action.SEARCH,
        Action.E,
        Action.W,
        Action.N,
        Action.S,
        Action.SEARCH,
        Action.WAIT,
    ]
    h_live = NetHackHarness(max_steps=100)
    h_rep = NetHackHarness(max_steps=100)
    try:
        st_live = h_live.reset(seed=77)
        for i in range(40):
            st_live, done, _ = h_live.step(actions[i % len(actions)])
            if done:
                break
        snap_step = int(h_live.step_count)
        snap_byte = int(h_live.step_byte_offsets[snap_step])
        live_glyphs = st_live.glyphs.copy()
        live_blstats = st_live.blstats.copy()
        live_inv = st_live.inv_strs.copy()
        live_rem_chars = h_live.mem.current_floor.remembered_chars.copy()

        # Continue live for 15 more steps
        live_cont_start = len(h_live.action_bytes)
        for i in range(15):
            st_live, done, _ = h_live.step(actions[(i + 3) % len(actions)])
            if done:
                break
        live_cont_bytes = bytes(h_live.action_bytes[live_cont_start:])

        # Restore into fresh harness at exact step boundary
        st_rep = h_rep.replay_bytes(
            seed=77,
            recorded_bytes=bytes(h_live.action_bytes[:snap_byte]),
            stop_at_byte_idx=snap_byte,
            exact_mem=True,
            settle_prompts=False,
            step_count_override=snap_step,
        )
        assert h_rep.step_count == snap_step
        np.testing.assert_array_equal(st_rep.glyphs, live_glyphs)
        np.testing.assert_array_equal(st_rep.blstats, live_blstats)
        np.testing.assert_array_equal(st_rep.inv_strs, live_inv)
        np.testing.assert_array_equal(
            h_rep.mem.current_floor.remembered_chars, live_rem_chars
        )

        # Next 15 steps produce identical continuation bytes
        rep_cont_start = len(h_rep.action_bytes)
        for i in range(15):
            st_rep, done, _ = h_rep.step(actions[(i + 3) % len(actions)])
            if done:
                break
        assert bytes(h_rep.action_bytes[rep_cont_start:]) == live_cont_bytes
    finally:
        h_live.close()
        h_rep.close()


def test_run_store_and_evaluate_zero_ticks_writes(tmp_path: Path) -> None:
    """evaluate + RunStore persist O(1) RunRecords into runs with 0 rows written to ticks."""
    db_path = str(tmp_path / "store.duckdb")
    store = RunStore(db_path=db_path, ephemeral_capacity=8)
    pol = """from lox.env.actions import Action

class Policy:
    def step(self, state):
        return Action.SEARCH
"""
    pool = PersistentEvalPool(workers=1, max_steps=60)
    try:
        records = pool.evaluate(
            policy_code=pol,
            seeds=[0, 1, 2],
            max_steps=60,
            cohort_id="dev_g1",
        )
    finally:
        pool.close()

    assert len(records) == 3
    assert [r.seed for r in records] == [0, 1, 2]
    assert all(isinstance(r, RunRecord) for r in records)
    assert all(r.steps > 0 and len(r.action_bytes) > 0 for r in records)
    assert all(r.action_hist.get("SEARCH", 0) > 0 for r in records)
    assert all(r.entropy_collapse_step is not None for r in records)

    saved = store.save_cohort(records, cohort_id="dev_g1", generation=1)
    assert saved == 3

    # Verify legacy `ticks` table does not exist and `runs` holds 3 rows
    con = connect_db(db_path, read_only=True)
    try:
        tables = {str(r[0]) for r in con.execute("SHOW TABLES").fetchall()}
        n_runs_row = con.execute("SELECT COUNT(*) FROM runs").fetchone()
        n_runs = int(n_runs_row[0]) if n_runs_row is not None else 0
    finally:
        con.close()
    assert "ticks" not in tables
    assert n_runs == 3

    # Seed == 0 round-trip integrity
    loaded0 = store.get_run(records[0].run_id)
    assert loaded0 is not None
    assert loaded0.seed == 0
    assert loaded0.action_bytes == records[0].action_bytes
    assert loaded0.step_byte_offsets == records[0].step_byte_offsets

    # Ephemeral ring buffer resolves `cf:...` run_id without DB writes
    cf_rec = RunRecord(
        run_id="cf:1:ckpt_a",
        policy_hash=records[0].policy_hash,
        seed=0,
        primary_metric=records[0].primary_metric,
        steps=records[0].steps,
        action_bytes=records[0].action_bytes,
        step_byte_offsets=records[0].step_byte_offsets,
    )
    store.register_ephemeral_run(cf_rec)
    assert store.get_run("cf:1:ckpt_a") == cf_rec

    # SQL guard blocks mutations and permits read-only SELECT
    assert (
        "only read-only" in store.query_sql("DELETE FROM runs").lower()
        or "error" in store.query_sql("DELETE FROM runs").lower()
    )
    sql_out = store.query_sql("SELECT COUNT(*) AS n FROM runs")
    assert "3" in sql_out


def test_validate_workspace_ruff_sandbox_and_smoke(tmp_path: Path) -> None:
    # Put workspace under a `data/` subfolder to confirm `--isolated` ignores pyproject extend-exclude
    ws = tmp_path / "data" / "workspace"
    ws.mkdir(parents=True)
    pol, skills = build_clean_option_a_starter()
    (ws / "policy.py").write_text(pol, encoding="utf-8")
    write_skills_dir(ws / "skills", skills)

    ok_res = validate_workspace(ws, smoke_seed=1, smoke_steps=30)
    assert ok_res.ok is True, ok_res.format_summary()

    # 1. Ruff catches F821 undefined variable
    ws_ruff = tmp_path / "ws_ruff"
    ws_ruff.mkdir()
    (ws_ruff / "policy.py").write_text(
        "class Policy:\n    def step(self, state):\n        return UNDEFINED_VAR\n",
        encoding="utf-8",
    )
    r_bad = validate_workspace(ws_ruff, smoke_seed=1, smoke_steps=10)
    assert r_bad.ok is False
    assert any(e.get("code") == "F821" for e in r_bad.ruff_errors)

    # 2. Sandbox blocks `import os`
    ws_sb = tmp_path / "ws_sb"
    ws_sb.mkdir()
    (ws_sb / "policy.py").write_text(
        "import os\nclass Policy:\n    def step(self, state):\n        return str(os.name)\n",
        encoding="utf-8",
    )
    sb_bad = validate_workspace(ws_sb, smoke_seed=1, smoke_steps=10)
    assert sb_bad.ok is False
    assert sb_bad.sandbox_errors

    # 3. Smoke test catches runtime exception
    ws_smoke = tmp_path / "ws_smoke"
    ws_smoke.mkdir()
    (ws_smoke / "policy.py").write_text(
        "class Policy:\n    def step(self, state):\n        return 1 / 0\n",
        encoding="utf-8",
    )
    sm_bad = validate_workspace(ws_smoke, smoke_seed=1, smoke_steps=10)
    assert sm_bad.ok is False
    assert sm_bad.smoke_error is not None and "ZeroDivisionError" in sm_bad.smoke_error


def test_workspace_tools_editing_trace_window_slice_and_cohort(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    pol = """from skills.nav import pick_step

class Policy:
    def step(self, state):
        return pick_step(state)
"""
    nav_sk = """from lox.env.actions import Action

def pick_step(state):
    return Action.SEARCH
"""
    (ws / "policy.py").write_text(pol, encoding="utf-8")
    (ws / "skills").mkdir()
    (ws / "skills" / "nav.py").write_text(nav_sk, encoding="utf-8")

    db_path = str(tmp_path / "tools_test.duckdb")
    store = RunStore(db_path=db_path)

    # Seed one real expert row + one legacy synthetic row to verify filtering
    con = connect_db(db_path, read_only=False)
    try:
        con.execute(
            """
            INSERT INTO expert_runs (run_id, source, player, role, max_depth, score, turns, end_reason, summary_digest)
            VALUES
              ('ttyrec_real_1', 'custom_ttyrec', 'alice', 'Val', 20, 50000, 9000, 'ascended', 'real ttyrec ascent'),
              ('nle_ref_trace_1000', 'nle_reference', 'bot', 'Val', 1, 10, 50, 'reference_segment', 'synthetic trace')
            """
        )
    finally:
        con.close()

    pool = PersistentEvalPool(workers=1, max_steps=50)
    try:
        tools = WorkspaceTools(
            workspace_dir=ws,
            run_store=store,
            eval_pool=pool,
            smoke_seed=1,
            smoke_steps=20,
        )

        # File listing, reading, grep, and path-traversal protection
        assert tools.list_files() == ["policy.py", "skills/nav.py"]
        read_out = tools.read_file("skills/nav.py", 1, 10)
        assert "def pick_step" in read_out
        assert "escapes workspace" in tools.read_file("../outside.py").lower()
        assert any("pick_step" in h for h in tools.grep_code(r"def pick_step"))

        # Exact edit + ambiguous/missing guard
        bad_edit = tools.edit_file("skills/nav.py", "NONEXISTENT", "X")
        assert bad_edit.ok is False
        ok_edit = tools.edit_file(
            "skills/nav.py", "return Action.SEARCH", "return Action.WAIT"
        )
        assert ok_edit.ok is True, ok_edit.format_summary()

        # Side-by-side replacement module write & safe delete (refuses deleting policy.py)
        w_res = tools.write_file(
            "skills/nav_alt.py",
            "from lox.env.actions import Action\n\ndef pick_alt(state):\n    return Action.SEARCH\n",
        )
        assert w_res.ok is True, w_res.format_summary()
        assert tools.delete_file("policy.py").ok is False
        assert tools.delete_file("skills/nav_alt.py").ok is True

        # Full-horizon dev cohort -> RunRecord + zero ticks writes
        report = tools.run_dev_cohort(n_seeds=2, max_steps=100, gen_idx=1)
        assert report["n_runs"] == 2
        assert report["policy_hash"] == compute_policy_hash(*tools.snapshot_workspace())

        # On-demand C replay `trace_window` (including active_fn attribution & 80-step cap)
        first_run = report["runs"][0]
        trace_md = tools.trace_window(first_run.run_id, 0, 120, include_policy_fn=True)
        assert "(clamped to 80 steps)" in trace_md
        assert "pick_step" in trace_md
        assert "| step | turn | dlvl |" in trace_md

        # Direct render_trace_window on ephemeral `cf:...` run
        cf_rec = RunRecord(
            run_id="cf:1:test",
            policy_hash=first_run.policy_hash,
            seed=first_run.seed,
            primary_metric=first_run.primary_metric,
            steps=first_run.steps,
            action_bytes=first_run.action_bytes,
            step_byte_offsets=first_run.step_byte_offsets,
        )
        store.register_ephemeral_run(cf_rec)
        cf_trace = render_trace_window(cf_rec, 0, 5, include_policy_fn=False)
        assert "cf:1:test" in cf_trace

        # Sandboxed `python_slice_logs` allows read-only analytics and blocks escapes
        slice_ok = tools.python_slice_logs(
            "print(len(runs), sorted(r['seed'] for r in runs))"
        )
        assert slice_ok.startswith("2 [")
        slice_blocked = tools.python_slice_logs("import os\nprint(os.listdir('.'))")
        assert "Sandbox Validation Error" in slice_blocked

        # `query_real_experts` returns real ttyrec run and excludes synthetic nle_ref_trace
        exp_out = tools.query_real_experts("Val")
        assert "ttyrec_real_1" in exp_out
        assert "nle_ref_trace_1000" not in exp_out

        # Compressed DuckDB replay blobs shrink on disk and round-trip transparently
        from lox.lang.instrument import ExecutionTracer
        from lox.lang.sandbox import PolicyValidationError, validate_python_code

        con = connect_db(db_path, read_only=True)
        try:
            raw_row = con.execute(
                "SELECT action_bytes, step_byte_offsets FROM runs WHERE run_id = ? LIMIT 1",
                [first_run.run_id],
            ).fetchone()
            assert raw_row is not None
            assert bytes(raw_row[0]).startswith(b"LOXZ")
            assert bytes(raw_row[1]).startswith(b"LOXZ")
        finally:
            con.close()

        # Sandboxed `import json` and `import statistics` work cleanly inside python_slice_logs
        slice_imp = tools.python_slice_logs(
            "import json\nimport statistics\n"
            "print(json.dumps({'n': len(runs), 'mean_p': statistics.mean([r['primary_metric'] for r in runs])}))"
        )
        assert '"n": 2' in slice_imp

        # Relative imports are rejected by AST sandbox
        try:
            validate_python_code("from . import foo", filename="bad.py")
            raise AssertionError("Expected PolicyValidationError for relative import")
        except PolicyValidationError:
            pass

        # Writing into skills/ auto-manages skills/__init__.py; deleting broken skill fails fast
        assert (
            tools.write_file(
                "skills/combat.py", "def fight_eval(s):\n    return None\n"
            ).ok
            is True
        )
        assert (ws / "skills" / "__init__.py").is_file()
        assert tools.delete_file("skills/nav.py").ok is False

        # Tracer leaf attribution preserves helper leaf under non-root `_decide`
        tracer = ExecutionTracer()
        fid_s = tracer.enter_fn("step")
        fid_d = tracer.enter_fn("_decide")
        fid_e = tracer.enter_fn("_explore")
        from lox.env.actions import Action

        tracer.on_return("_explore", Action.EAST)
        tracer.exit_fn(fid_e, "_explore")
        tracer.on_return("_decide", Action.EAST)
        tracer.exit_fn(fid_d, "_decide")
        tracer.exit_fn(fid_s, "step")
        assert tracer.record_turn_yield(None) == "_decide._explore"
    finally:
        pool.close()
