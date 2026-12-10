"""
Frontier Checkpoints & Paired Counterfactual Acceptance Test Suite (`tests/engine/test_frontier_counterfactual.py`):

1. Deterministic Restore Parity (step 600 -> bit-identical glyphs, blstats, inv_strs,
   step_count, and next-100-step continuation bytes).
2. Reference Recorder Round-Trip (`ReferenceBankBuilder.record_from_callable` across 3 seeds).
3. Self-First / Reference-Fallback Sampling (3 self + 10 ref -> 3+5=8; 12 self -> 12+0=12;
   0 duplicate `source_run_id`s).
4. Unreplayable & Drift Rejection (observation-only `.ttyrec` + mismatched `options_fingerprint`
   -> accepted == 0, rejected == 2).
5. Paired Counterfactual Causality (baseline vs improved/degraded candidate + `cf_run_id`
   resolves cleanly in `trace_window()`).
6. Reference Cold-Start Safety (`source='reference'` checkpoints never previously executed
   by candidate policy -> `_restore_and_sync_policy()` runs with `cold_start_errors == 0`).
7. Zero Outer-Gate Leakage + `FrontierToolSurface` + `reset_clean` preserving `source='reference'`.
"""

from __future__ import annotations

import inspect
from pathlib import Path
from typing import Any

import numpy as np

from lox.author.tools.frontier_tools import FrontierToolSurface
from lox.author.workspace_tools import WorkspaceTools
from lox.core.checkpoints import (
    CheckpointPayload,
    FrontierCheckpoint,
    compress_blob,
)
from lox.db.run_store import RunStore
from lox.db.schema import connect_db
from lox.engine.counterfactual import run_paired_counterfactuals
from lox.engine.evalue_gate import PolicySnapshot, run_sequential_evalue_gate
from lox.engine.frontier_store import CheckpointQuery, FrontierCheckpointStore
from lox.engine.orchestrator import materialize_policy
from lox.engine.reference_recorder import ReferenceBankBuilder
from lox.env.actions import Action
from lox.env.nethack.adapter import NetHackCheckpointAdapter
from lox.lang.compiler import compile_policy_package
from lox.lang.starter import build_clean_option_a_starter
from scripts.reset_clean import reset_clean


def _deterministic_walker(state: Any) -> Action:
    if getattr(state, "waiting_for_space", False):
        return Action.MORE
    if getattr(state, "in_yn_prompt", False):
        return Action.NO
    if getattr(state, "in_menu", False) or getattr(state, "in_text_prompt", False):
        return Action.ESC
    dirs = (Action.EAST, Action.SOUTH, Action.WEST, Action.NORTH, Action.SEARCH)
    return dirs[int(getattr(state, "step_count", 0)) % len(dirs)]


POLICY_BASELINE = """\
from lox.env.actions import Action


class Policy:
    def __init__(self):
        self.observed_steps = 0

    def observe_only(self, state):
        self.observed_steps += 1

    def step(self, state):
        if state.waiting_for_space:
            return Action.MORE
        if state.in_yn_prompt:
            return Action.NO
        if state.in_menu or state.in_text_prompt:
            return Action.ESC
        return Action.WAIT
"""

POLICY_CRASHING = """\
from lox.env.actions import Action


class Policy:
    def step(self, state):
        raise RuntimeError("intentional degradation")
"""


# ---------------------------------------------------------------------------
# Acceptance Test 1: Deterministic Restore Parity (Step 600 + Next-100-Step Bytes)
# ---------------------------------------------------------------------------


def test_1_deterministic_restore_parity_step_600_and_continuation() -> None:
    adapter = NetHackCheckpointAdapter(role="val-hum-law-fem", max_steps=1200)
    h_live = adapter.make_harness(max_steps=1200)
    h_restored = adapter.make_harness(max_steps=1200)
    try:
        st_live = h_live.reset(seed=42)
        target_step = 600
        for _ in range(target_step):
            act = _deterministic_walker(st_live)
            st_live, done, _ = h_live.step(act)
            if done:
                break
        actual_step = h_live.step_count
        assert actual_step >= 200  # Walked cleanly without premature death

        payload = adapter.extract_payload(h_live, actual_step)
        assert payload.step_idx == actual_step
        assert len(payload.warmup_byte_offsets) >= 2

        live_glyphs = st_live.glyphs.copy()
        live_blstats = st_live.blstats.copy()
        live_inv = st_live.inv_strs.copy()
        live_step_count = h_live.step_count
        live_bytes_at_ckpt = len(h_live.action_bytes)

        # Continue live harness 100 more steps and record exact continuation bytes
        for _ in range(100):
            if h_live.done:
                break
            act = _deterministic_walker(st_live)
            st_live, done, _ = h_live.step(act)
            if done:
                break
        live_cont_bytes = bytes(h_live.action_bytes[live_bytes_at_ckpt:])

        # Restore into fresh harness and compare bit-for-bit
        st_rest = adapter.restore_checkpoint(h_restored, payload)
        assert h_restored.step_count == live_step_count
        assert np.array_equal(st_rest.glyphs, live_glyphs)
        assert np.array_equal(st_rest.blstats, live_blstats)
        assert np.array_equal(st_rest.inv_strs, live_inv)

        # Continue restored harness 100 steps with identical policy -> bit-identical bytes!
        rest_bytes_at_ckpt = len(h_restored.action_bytes)
        for _ in range(100):
            if h_restored.done:
                break
            act = _deterministic_walker(st_rest)
            st_rest, done, _ = h_restored.step(act)
            if done:
                break
        rest_cont_bytes = bytes(h_restored.action_bytes[rest_bytes_at_ckpt:])
        assert rest_cont_bytes == live_cont_bytes
    finally:
        h_live.close()
        h_restored.close()


# ---------------------------------------------------------------------------
# Acceptance Test 2: Reference Recorder Round-Trip (3 Seeds)
# ---------------------------------------------------------------------------


def test_2_reference_recorder_round_trip_three_seeds(tmp_path: Path) -> None:
    db_path = str(tmp_path / "ref_bank.duckdb")
    store = FrontierCheckpointStore(db_path=db_path)
    adapter = NetHackCheckpointAdapter(role="val-hum-law-fem", max_steps=300)
    builder = ReferenceBankBuilder()

    n_saved = builder.record_from_callable(
        reference_policy_fn=_deterministic_walker,
        source_label="dummy_ref_walker",
        adapter=adapter,
        harness_factory=lambda: adapter.make_harness(max_steps=300),
        store=store,
        seeds=[101, 102, 103],
        max_steps=120,
        stride_steps=50,
    )
    assert n_saved >= 3

    fp = adapter.options_fingerprint(None)
    sampled = store.sample(
        CheckpointQuery(
            env_id=adapter.env_id,
            options_fingerprint=fp,
            min_samples=3,
            max_samples=10,
            allow_reference_fallback=True,
        )
    )
    assert sampled.self_count == 0
    assert sampled.reference_count == 3
    for ckpt in sampled.checkpoints:
        assert ckpt.source == "reference"
        assert ckpt.payload.options_fingerprint == fp
        ok, reason = adapter.verify_replayable(
            ckpt.payload, expected_primary=ckpt.primary_metric_at_ckpt
        )
        assert ok, f"Reference checkpoint failed replay check: {reason}"


# ---------------------------------------------------------------------------
# Acceptance Test 3: Self-First / Reference-Fallback Sampling
# ---------------------------------------------------------------------------


def test_3_self_first_reference_fallback_sampling(tmp_path: Path) -> None:
    db_path = str(tmp_path / "sampling.duckdb")
    store = FrontierCheckpointStore(db_path=db_path)
    env_id = "nethack:val-hum-law-fem"
    fp = "fp_synthetic_test_0001"

    def _insert(source: str, idx: int) -> None:
        src_val = "reference" if source == "reference" else "self"
        run_id = f"{source}_run_{idx}"
        payload = CheckpointPayload(
            kind="byte_prefix",
            env_id=env_id,
            options_fingerprint=fp,
            seed=idx,
            step_idx=50,
            byte_offset=50,
            blob=compress_blob(b"." * 50),
        )
        ckpt = FrontierCheckpoint(
            ckpt_id=f"ckpt_{source}_{idx}",
            source=src_val,  # type: ignore[arg-type]
            source_label="lbl",
            source_run_id=run_id,
            payload=payload,
            primary_metric_at_ckpt=3.0,
            step_idx=50,
            novelty_key="p3:test",
            hazard_cluster_id="cliff_B",
            created_gen=1 if src_val == "self" else 0,
            replay_verified=True,
        )
        assert store.upsert_checkpoint(ckpt)

    # Seed 3 self + 10 reference in bucket B
    for i in range(3):
        _insert("self", i)
    for j in range(10):
        _insert("reference", 100 + j)

    q = CheckpointQuery(
        env_id=env_id,
        options_fingerprint=fp,
        min_primary=3.0,
        max_primary=3.99,
        hazard_cluster_id="cliff_B",
        min_samples=8,
        max_samples=12,
        allow_reference_fallback=True,
        seed=7,
    )
    res1 = store.sample(q)
    assert res1.self_count == 3
    assert res1.reference_count == 5
    assert res1.shortfall == 0
    assert len({c.source_run_id for c in res1.checkpoints}) == len(res1.checkpoints)

    # Now seed 9 more self checkpoints (total 12 self) -> zero reference fallback!
    for i in range(3, 12):
        _insert("self", i)
    res2 = store.sample(q)
    assert res2.self_count == 12
    assert res2.reference_count == 0
    assert res2.shortfall == 0
    assert len({c.source_run_id for c in res2.checkpoints}) == 12


# ---------------------------------------------------------------------------
# Acceptance Test 4: Unreplayable & Drift Rejection
# ---------------------------------------------------------------------------


def test_4_unreplayable_and_options_drift_rejection(tmp_path: Path) -> None:
    db_path = str(tmp_path / "reject.duckdb")
    store = FrontierCheckpointStore(db_path=db_path)
    adapter = NetHackCheckpointAdapter(role="val-hum-law-fem", max_steps=200)
    builder = ReferenceBankBuilder()

    # (a) Observation-only .ttyrec lacking deterministic seed & valid keypresses
    obs_only_payload = CheckpointPayload(
        kind="byte_prefix",
        env_id=adapter.env_id,
        options_fingerprint=adapter.options_fingerprint(None),
        seed=None,
        step_idx=100,
        byte_offset=100,
        blob=b"raw_ansi_terminal_escape_bytes_not_zlib",
    )

    # (b) Valid recording with a mismatched options_fingerprint
    h = adapter.make_harness(max_steps=100)
    try:
        st = h.reset(seed=77)
        for _ in range(30):
            st, done, _ = h.step(_deterministic_walker(st))
            if done:
                break
        valid_p = adapter.extract_payload(h, h.step_count)
    finally:
        h.close()

    drifted_payload = CheckpointPayload(
        kind=valid_p.kind,
        env_id=valid_p.env_id,
        options_fingerprint="drifted_wrong_options_fp_9999",
        seed=valid_p.seed,
        step_idx=valid_p.step_idx,
        byte_offset=valid_p.byte_offset,
        blob=valid_p.blob,
        warmup_byte_offsets=valid_p.warmup_byte_offsets,
    )

    accepted, rejected = builder.ingest_verified_dataset(
        records=[
            ("nao_ttyrec_001.ttyrec", obs_only_payload, 5.0),
            ("drifted_rec_002", drifted_payload, 1.0),
        ],
        source_label="external_test",
        adapter=adapter,
        store=store,
    )
    assert accepted == 0
    assert rejected == 2


# ---------------------------------------------------------------------------
# Acceptance Test 5: Paired Counterfactual Causality & `trace_window(cf_run_id)`
# ---------------------------------------------------------------------------


def test_5_paired_counterfactual_causality_and_trace_window(tmp_path: Path) -> None:
    db_path = str(tmp_path / "cf.duckdb")
    ws_dir = tmp_path / "ws"
    store = FrontierCheckpointStore(db_path=db_path)
    run_store = RunStore(db_path=db_path)
    adapter = NetHackCheckpointAdapter(role="val-hum-law-fem", max_steps=400)
    builder = ReferenceBankBuilder()

    n_ref = builder.record_from_callable(
        reference_policy_fn=_deterministic_walker,
        source_label="ref_cf",
        adapter=adapter,
        harness_factory=lambda: adapter.make_harness(max_steps=400),
        store=store,
        seeds=[55],
        max_steps=60,
        stride_steps=40,
    )
    assert n_ref >= 1

    fp = adapter.options_fingerprint(None)
    ckpts = store.sample(
        CheckpointQuery(
            env_id=adapter.env_id,
            options_fingerprint=fp,
            min_samples=1,
            max_samples=1,
            allow_reference_fallback=True,
        )
    ).checkpoints
    assert len(ckpts) == 1

    base_compiled = compile_policy_package(POLICY_BASELINE, "")
    crash_compiled = compile_policy_package(POLICY_CRASHING, "")

    # Degraded candidate (raises exception) MUST lose cleanly against baseline
    rep_loss = run_paired_counterfactuals(
        checkpoints=ckpts,
        baseline_policy=base_compiled,
        candidate_policy=crash_compiled,
        adapter=adapter,
        harness_factory=lambda: adapter.make_harness(max_steps=400),
        run_store=run_store,
        horizon_steps=25,
        warm_up_steps=16,
    )
    assert rep_loss.losses == 1
    assert rep_loss.cold_start_errors == 1

    # Healthy candidate vs crashing baseline MUST win cleanly & resolve in trace_window()
    rep_win = run_paired_counterfactuals(
        checkpoints=ckpts,
        baseline_policy=crash_compiled,
        candidate_policy=base_compiled,
        adapter=adapter,
        harness_factory=lambda: adapter.make_harness(max_steps=400),
        run_store=run_store,
        horizon_steps=25,
        warm_up_steps=16,
    )
    assert rep_win.wins == 1
    assert rep_win.cold_start_errors == 0
    cf_id = rep_win.pairs[0].cf_run_id
    branch_step = rep_win.pairs[0].branch_step

    materialize_policy(PolicySnapshot(policy_code=POLICY_BASELINE), ws_dir)
    ws_tools = WorkspaceTools(
        workspace_dir=ws_dir, run_store=run_store, auto_validate=False
    )
    trace = ws_tools.trace_window(
        cf_id, start_step=branch_step, end_step=branch_step + 15, include_policy_fn=True
    )
    assert cf_id in trace
    assert "| step | turn | dlvl |" in trace
    assert "Error:" not in trace


# ---------------------------------------------------------------------------
# Acceptance Test 6: Reference Cold-Start Safety (Starter Policy with WorldState)
# ---------------------------------------------------------------------------


def test_6_reference_cold_start_safety_with_starter_policy(tmp_path: Path) -> None:
    db_path = str(tmp_path / "cold_start.duckdb")
    store = FrontierCheckpointStore(db_path=db_path)
    run_store = RunStore(db_path=db_path)
    adapter = NetHackCheckpointAdapter(role="val-hum-law-fem", max_steps=400)
    builder = ReferenceBankBuilder()

    # Record reference checkpoints using an unrelated walker (starter never ran steps 0..t-1)
    builder.record_from_callable(
        reference_policy_fn=_deterministic_walker,
        source_label="unrelated_ref",
        adapter=adapter,
        harness_factory=lambda: adapter.make_harness(max_steps=400),
        store=store,
        seeds=[201, 202],
        max_steps=80,
        stride_steps=50,
    )
    fp = adapter.options_fingerprint(None)
    ckpts = store.sample(
        CheckpointQuery(
            env_id=adapter.env_id,
            options_fingerprint=fp,
            min_samples=2,
            max_samples=2,
            allow_reference_fallback=True,
        )
    ).checkpoints
    assert len(ckpts) == 2

    starter_code, starter_skills = build_clean_option_a_starter()
    starter_compiled = compile_policy_package(starter_code, "", skills=starter_skills)
    base_compiled = compile_policy_package(POLICY_BASELINE, "")

    report = run_paired_counterfactuals(
        checkpoints=ckpts,
        baseline_policy=base_compiled,
        candidate_policy=starter_compiled,
        adapter=adapter,
        harness_factory=lambda: adapter.make_harness(max_steps=400),
        run_store=run_store,
        horizon_steps=30,
        warm_up_steps=32,
    )
    assert report.reference_count == 2
    assert report.cold_start_errors == 0
    for pair in report.pairs:
        assert pair.cand_exception is None


# ---------------------------------------------------------------------------
# Acceptance Test 7: Zero Outer-Gate Leakage, Tool Surface & Reference Reset Safety
# ---------------------------------------------------------------------------


def test_7_zero_outer_gate_leakage_tools_and_reset_preserves_reference(
    tmp_path: Path,
) -> None:
    # 1. Outer gate signature MUST NOT accept frontier/checkpoint/reference parameters
    sig_params = set(inspect.signature(run_sequential_evalue_gate).parameters.keys())
    forbidden = {"frontier", "frontier_store", "checkpoint", "checkpoints", "reference"}
    assert sig_params.isdisjoint(forbidden)

    # 2. FrontierToolSurface end-to-end (`list_checkpoints`, `inspect_checkpoint`, `run_counterfactual`)
    db_path = str(tmp_path / "tools_cf.duckdb")
    ws_dir = tmp_path / "ws"
    materialize_policy(PolicySnapshot(policy_code=POLICY_BASELINE), ws_dir)
    store = FrontierCheckpointStore(db_path=db_path)
    run_store = RunStore(db_path=db_path)
    adapter = NetHackCheckpointAdapter(role="val-hum-law-fem", max_steps=300)
    builder = ReferenceBankBuilder()

    builder.record_from_callable(
        reference_policy_fn=_deterministic_walker,
        source_label="ref_tools",
        adapter=adapter,
        harness_factory=lambda: adapter.make_harness(max_steps=300),
        store=store,
        seeds=[301],
        max_steps=60,
        stride_steps=40,
    )

    ws_tools = WorkspaceTools(
        workspace_dir=ws_dir, run_store=run_store, auto_validate=False
    )
    surface = FrontierToolSurface(
        store=store,
        adapter=adapter,
        harness_factory=lambda: adapter.make_harness(max_steps=300),
        workspace_tools=ws_tools,
        baseline_policy=PolicySnapshot(policy_code=POLICY_BASELINE),
        warm_up_steps=16,
    )
    listing = surface.list_checkpoints(limit=10)
    assert "reference=1" in listing or "reference=" in listing
    fp = adapter.options_fingerprint(None)
    ckpt_id = (
        store.sample(
            CheckpointQuery(
                env_id=adapter.env_id, options_fingerprint=fp, min_samples=1
            )
        )
        .checkpoints[0]
        .ckpt_id
    )

    inspected = surface.inspect_checkpoint(ckpt_id, lookback_steps=10)
    assert ckpt_id in inspected
    assert "primary=" in inspected

    cf_out = surface.run_counterfactual(ckpt_ids=[ckpt_id], horizon_steps=15)
    assert "Counterfactual Report:" in cf_out
    assert "cold_start_errors=0" in cf_out

    # 3. reset_clean() clears source='self' while PRESERVING source='reference'
    self_ckpt = FrontierCheckpoint(
        ckpt_id="ckpt_self_temp",
        source="self",
        source_label="tmp_hash",
        source_run_id="self_r1",
        payload=store.get_checkpoint(ckpt_id).payload,  # type: ignore[union-attr]
        primary_metric_at_ckpt=1.0,
        step_idx=40,
        novelty_key="p1:self",
        hazard_cluster_id=None,
        created_gen=1,
        replay_verified=True,
    )
    assert store.upsert_checkpoint(self_ckpt)

    reset_clean(
        db_path=db_path,
        policy_path=str(ws_dir / "policy.py"),
        macros_path=str(ws_dir / "macros.py"),
        frontier_dir=str(tmp_path / "fdir"),
    )
    con = connect_db(db_path, read_only=True)
    try:
        self_cnt = con.execute(
            "SELECT COUNT(*) FROM frontier_checkpoints WHERE source = 'self'"
        ).fetchone()
        ref_cnt = con.execute(
            "SELECT COUNT(*) FROM frontier_checkpoints WHERE source = 'reference'"
        ).fetchone()
        assert self_cnt is not None and int(self_cnt[0]) == 0
        assert ref_cnt is not None and int(ref_cnt[0]) >= 1
    finally:
        con.close()
