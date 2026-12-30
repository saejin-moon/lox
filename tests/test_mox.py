"""Standalone test suite for MOX (zero imports from legacy lox/ox packages)."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from mox.bank import MoxLibrary
from mox.core import (
    CausalPlanner,
    ReplayBuffer,
    check_ast,
    compute_bank_surprise,
    evaluate_expert,
    load_expert,
    load_macro,
    load_value_fn,
)
from mox.env import (
    FIELD_IDX,
    SCALAR_FIELDS,
    CraftaxClassicAdapter,
    decode_craftax_classic_obs,
)
from mox.loop import MoxConfig, MoxEngine
from mox.synth import (
    build_surprise_clusters,
    extract_python_block,
    format_no_change_contrast,
    has_repetition_loop,
)


def test_zero_legacy_imports() -> None:
    root = Path(__file__).resolve().parent.parent / "mox"
    for p in root.rglob("*.py"):
        txt = p.read_text(encoding="utf-8")
        assert "import lox" not in txt and "from lox" not in txt, p
        assert "import ox" not in txt and "from ox" not in txt, p


def test_sandbox_ast_and_repetition_guard() -> None:
    assert check_ast("import os\nx = 1\n")
    assert check_ast("def f():\n    return eval('1')\n")
    assert check_ast("def f():\n    try:\n        return 1\n    except:\n        pass\n")
    assert not check_ast("import math\ndef value(s):\n    return math.sqrt(max(0.0, s.get('health', 0.0)))\n")
    assert has_repetition_loop("\n".join(["Let me write."] * 14)) is not None
    assert has_repetition_loop("\n".join(['. "What', "you want"] * 12)) is None
    assert "x = 1" in extract_python_block("hi\n```python\nx = 1\n```\nbye")


def test_craftax_adapter_replay_surprise_and_planner(tmp_path: Path) -> None:
    adapter = CraftaxClassicAdapter()
    assert adapter.schema.num_actions == 17
    assert len(SCALAR_FIELDS) == len(FIELD_IDX)

    # Collect fast vectorized batch on CPU
    batch = adapter.collect_transitions(num_envs=8, num_steps=16, seed=7)
    assert len(batch) == 128
    assert batch.states.shape == (128, len(SCALAR_FIELDS))
    assert batch.views is not None and batch.views.shape == (128, 7, 9)
    assert batch.mobs is not None and batch.mobs.shape == (128, 7, 9, 4)

    # Replay buffer split & decode parity
    s_dec, v_dec, m_dec = decode_craftax_classic_obs(np.zeros((1, 1345), dtype=np.float32))
    assert s_dec.shape == (1, len(SCALAR_FIELDS)) and v_dec.shape == (1, 7, 9) and m_dec.shape == (1, 7, 9, 4)
    rb = ReplayBuffer(max_size=1000, state_dim=len(SCALAR_FIELDS))
    added = rb.add(batch)
    assert added > 0
    tr_i, ho_i = rb.split_indices(seed=3)
    assert len(set(tr_i.tolist()) & set(ho_i.tolist())) == 0

    # Synthetic transition verifying PoE Expert grading, surprise clustering & CausalPlanner
    s_syn = np.zeros((40, len(SCALAR_FIELDS)), dtype=np.float32)
    ns_syn = np.zeros_like(s_syn)
    a_syn = np.zeros((40,), dtype=np.int32)
    r_syn = np.zeros((40,), dtype=np.float32)
    wi = FIELD_IDX["wood"]
    fb = FIELD_IDX["front_block"]
    # When front_block == 5 (TREE) and action == 5 (DO), wood increases by +1
    for i in range(20):
        s_syn[i, fb] = 5.0
        a_syn[i] = 5
        ns_syn[i, wi] = 1.0
        ns_syn[i, fb] = 5.0
        r_syn[i] = 1.0
    for i in range(20, 40):
        s_syn[i, fb] = 2.0
        a_syn[i] = 5
        ns_syn[i, fb] = 2.0

    clusters = build_surprise_clusters(
        states=s_syn, next_states=ns_syn, actions=a_syn, rewards=r_syn, schema=adapter.schema, top_k=2
    )
    assert clusters and clusters[0].field_name == "wood" and clusters[0].action_id == 5
    contrast = format_no_change_contrast(
        states=s_syn, next_states=ns_syn, actions=a_syn, schema=adapter.schema, field_name="wood", action_id=5
    )
    assert "NO change to `wood`" in contrast

    expert_code = """\
EXPERT_NAME = "tree_gather"
CLAIMS = ("wood",)

def predict(state: dict[str, float], action: int) -> tuple[dict[str, float], float]:
    if action == 5 and int(round(state.get("front_block", 0.0))) == 5:
        return {"wood": 1.0}, 1.0
    return {}, 0.0
"""
    exp, errs = load_expert(expert_code, valid_fields=SCALAR_FIELDS)
    assert exp is not None and not errs
    rep = evaluate_expert(exp, states=s_syn, next_states=ns_syn, actions=a_syn, fields=SCALAR_FIELDS)
    assert rep.ok and rep.mae_gain > 0.49 and rep.nonzero_f1 > 0.99

    surp, pf = compute_bank_surprise([exp], states=s_syn, next_states=ns_syn, actions=a_syn, fields=SCALAR_FIELDS, focus_fields=("wood",))
    assert float(surp.mean()) < 1e-4 and pf["wood"] < 1e-4

    val_fn, verrs = load_value_fn("def value(state):\n    return float(state.get('wood', 0.0)) * 5.0\n")
    assert val_fn is not None and not verrs
    mac, merrs = load_macro("MACRO_NAME = 'act_do'\ndef can_run(o, v, m): return True\ndef step(o, v, m): return 5\n")
    assert mac is not None and not merrs

    # Planner chooses action 5 (DO) when facing a TREE because expert predicts wood +1 and value rewards wood!
    planner = CausalPlanner(
        num_actions=17,
        fields=SCALAR_FIELDS,
        experts=[exp],
        value_fn=val_fn,
        horizon=2,
        beam_width=4,
        curiosity_weight=0.0,
    )
    st_tree = {f: 0.0 for f in SCALAR_FIELDS}
    st_tree["front_block"] = 5.0
    assert planner.plan_one(st_tree, np.zeros((7, 9), dtype=np.uint8), np.zeros((7, 9, 4), dtype=np.uint8)) == 5

    # Empirical delta fallback lets planner use uncovered-field transitions before an expert exists!
    emp = np.zeros((17, len(SCALAR_FIELDS)), dtype=np.float32)
    emp[6, FIELD_IDX["energy"]] = 1.0  # action 6 empirically boosts energy
    val_e, _ = load_value_fn("def value(s):\n    return float(s.get('energy', 0.0)) * 3.0\n")
    emp_planner = CausalPlanner(
        num_actions=17,
        fields=SCALAR_FIELDS,
        experts=[],
        value_fn=val_e,
        empirical_deltas=emp,
        horizon=2,
        beam_width=4,
        curiosity_weight=0.0,
    )
    assert emp_planner.plan_one({f: 0.0 for f in SCALAR_FIELDS}, np.zeros((7, 9), dtype=np.uint8), np.zeros((7, 9, 4), dtype=np.uint8)) == 6

    # Full MoxEngine 1-gen loop with fake LLM persists expert, value, and generation cleanly
    lib = MoxLibrary(str(tmp_path / "mox.duckdb"))

    def _fake_llm(sys_p: str, usr_p: str, role: str) -> str:
        _ = (sys_p, usr_p)
        if role == "expert":
            return f"```python\n{expert_code}\n```"
        if role == "macro":
            return "```python\nMACRO_NAME = 'act_do'\ndef can_run(o, v, m): return True\ndef step(o, v, m): return 5\n```"
        return "```python\ndef value(state):\n    return state.get('wood', 0.0) * 2.0 + state.get('health', 0.0)\n```"

    eng = MoxEngine(
        cfg=MoxConfig(
            db_path=str(tmp_path / "mox.duckdb"),
            collect_envs=8,
            collect_steps=16,
            eval_envs=4,
            eval_max_steps=20,
            experts_per_gen=1,
            macros_per_gen=1,
        ),
        adapter=adapter,
        library=lib,
        llm=_fake_llm,
    )
    res = eng.run_generation(1)
    assert res.gen_idx == 1
    assert res.n_macros == 1
    assert lib.load_best_value() is not None

    # Phase 2 JaxValueCritic learns simple reward signal & runs pure-NumPy inference fast
    from mox.critic import JaxValueCritic

    crit = JaxValueCritic(fields=SCALAR_FIELDS, hidden_dim=32, seed=0)
    rng = np.random.default_rng(0)
    cs = rng.normal(0.0, 0.5, size=(128, len(SCALAR_FIELDS))).astype(np.float32)
    cns = cs.copy()
    cr = np.where(cs[:, wi] > 0.0, 1.0, 0.0).astype(np.float32)
    cd = np.zeros((128,), dtype=bool)
    cm = crit.fit(states=cs, next_states=cns, rewards=cr, dones=cd, steps=80, batch_size=64, seed=1)
    assert cm.steps == 80 and np.isfinite(cm.end_loss)
    hi = {f: 0.0 for f in SCALAR_FIELDS}
    lo = {f: 0.0 for f in SCALAR_FIELDS}
    hi["wood"] = 2.0
    lo["wood"] = -2.0
    assert crit.predict_state(hi) > crit.predict_state(lo)
