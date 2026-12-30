"""LLM agent runners (Judge, Retrospective, Architect, Implementer, Clean-Slate Build/Rebuild)."""

from __future__ import annotations

import json
import logging
import shutil
from collections import Counter
from pathlib import Path
from typing import Any

from ox.archive import ParetoArchive
from ox.diagnoser import (
    DiagnosticPacket,
    aggregate_skill_stats,
    non_compass_action_summary,
)
from ox.gate import GateVerdict
from ox.llm import ReasoningOverflowError, normalize_assistant_message, parse_args
from ox.loop.types import BranchResult, Hypothesis, OxConfig, _action_summary
from ox.pool import EvalPool
from ox.prompts import (
    ARCHITECT_PROMPT,
    ARCHITECT_TOOLS,
    IMPLEMENTER_PROMPT,
    IMPLEMENTER_TOOLS,
    JUDGE_PROMPT,
    JUDGE_TOOLS,
    REBUILD_PROMPT,
    RETROSPECT_PROMPT,
)
from ox.sandbox import load_bundle_from_dir, materialize_bundle, validate_workspace
from ox.store import OxStore
from ox.tools import _ENV_LOCK, OxTools
from ox.types import EpisodeRecord, SnapshotRecord

_LOG = logging.getLogger(__name__)

_MUTATING_OR_LIVE_TOOLS = frozenset(
    {"write_file", "edit_file", "delete_file", "branch_from_snapshot", "eval_dev"}
)


def _dispatch_tool_calls(
    msgs: list[dict[str, Any]],
    tcalls: list[dict[str, Any]],
    tools: OxTools,
    seen_calls: set[tuple[str, str]] | None = None,
) -> None:
    for tc in tcalls:
        fn = tc.get("function") or {}
        nm = str(fn.get("name") or "")
        args, err = parse_args(fn.get("arguments"))
        if err is not None:
            msgs.append({"role": "tool", "tool_call_id": tc.get("id", nm), "name": nm, "content": err})
            continue
        if seen_calls is not None:
            key = (nm, json.dumps(args, sort_keys=True))
            if nm not in _MUTATING_OR_LIVE_TOOLS and key in seen_calls:
                reply = f"Skipped duplicate `{nm}` call; reuse prior output."
            else:
                reply = tools.dispatch(nm, args)
                if nm in ("write_file", "edit_file", "delete_file"):
                    seen_calls.clear()
                elif not reply.startswith("Error:"):
                    seen_calls.add(key)
        else:
            reply = tools.dispatch(nm, args)
        msgs.append({"role": "tool", "tool_call_id": tc.get("id", nm), "name": nm, "content": reply})


def _run_tool_loop(
    *,
    llm: Any,
    role_tag: str,
    msgs: list[dict[str, Any]],
    tools: OxTools,
    max_turns: int,
    final_turn_prompt: str,
    log_label: str,
    retry_on_overflow: bool = False,
) -> tuple[str, int]:
    notes = ""
    turns = 0
    seen_calls: set[tuple[str, str]] = set()
    limit = max(1, int(max_turns))
    retried = False
    for turn in range(limit):
        turns += 1
        if turn == limit - 1 and turn > 0:
            msgs.append({"role": "user", "content": final_turn_prompt})
        try:
            resp = llm(msgs, IMPLEMENTER_TOOLS, role_tag)
        except ReasoningOverflowError as exc:
            _LOG.warning("%s overflow turn %d: %s", log_label, turn + 1, exc)
            notes = f"ReasoningOverflowError: {exc}"
            if retry_on_overflow and not retried:
                retried = True
                msgs.append(
                    {
                        "role": "user",
                        "content": (
                            "Your previous turn aborted due to a reasoning loop/overflow. "
                            "Skip extended planning and call `write_file` (or your next concrete tool) immediately."
                        ),
                    }
                )
                continue
            break
        content = str(resp.get("content") or "").strip()
        if content:
            notes = content
        tcalls = resp.get("tool_calls") or []
        if not tcalls:
            break
        msgs.append(normalize_assistant_message(resp))
        _dispatch_tool_calls(msgs, tcalls, tools, seen_calls)
    return notes, turns


def run_judge(
    *,
    cfg: OxConfig,
    archive: ParetoArchive,
    architect_llm: Any,
    gen_idx: int,
    phase: str,
    winner: BranchResult,
    metrics: GateVerdict,
) -> tuple[str, str]:
    """Feeds raw comparison metrics directly to the model; returns `(decision, rationale)`."""
    assert winner.bundle is not None
    cv, iv = metrics.cand_vec, metrics.inc_vec
    if cv.exception_rate > 0.0:
        return "reject", f"candidate crashed ({cv.exception_rate:.1%} exceptions)"

    c_acts = _action_summary(metrics.cand_episodes, top_k=10)
    i_acts = _action_summary(metrics.inc_episodes, top_k=10)
    c_verbs = non_compass_action_summary(metrics.cand_episodes, top_k=10)
    i_verbs = non_compass_action_summary(metrics.inc_episodes, top_k=10)
    bb = archive.slots.get("best_bench")
    bb_line = (
        f"- **best_bench anchor**: g{bb.generation} `{bb.policy_hash[:8]}` bench=`{bb.vector.mean_depth:.3f}` "
        f"p90=`{bb.vector.p90_depth:.1f}` stall=`{bb.vector.stall_rate:.1%}` sloc=`{bb.vector.total_sloc}`"
        if bb is not None
        else "- **best_bench anchor**: (none yet)"
    )
    c_dc = Counter(
        str((e.end_state or {}).get("death_cause") or e.terminal_reason) for e in metrics.cand_episodes
    ).most_common(5)
    c_sk = aggregate_skill_stats(metrics.cand_episodes)
    tot_sk = sum(s.activations for s in c_sk.values()) or 1
    sk_md = ", ".join(
        f"{nm}:{s.activations / tot_sk:.0%}(mv={s.pos_moves / max(1, s.activations):.0%},zt={s.zero_turn_stalls / max(1, s.activations):.0%},osc={s.oscillations})"
        for nm, s in sorted(c_sk.items(), key=lambda kv: -kv[1].activations)[:7]
    )
    user_msg = "\n\n".join(
        [
            f"### Generation {gen_idx} (`{phase}`, branch B{winner.branch_idx}, parent=`{winner.parent_slot}`)",
            f"Hypothesis / summary: {winner.hyp.brief[:300]}\nImplementer notes: {winner.notes[:400]}",
            (
                f"### Paired Unseen-Seed Comparison (n={metrics.n_pairs}, step=0, max_steps={cfg.max_steps})\n"
                f"{bb_line}\n"
                f"- **depth**: `{iv.mean_depth:.3f} -> {cv.mean_depth:.3f}` (`d={metrics.mean_delta:+.3f}`, `{metrics.wins}W-{metrics.losses}L-{metrics.ties}T`, `t={metrics.t_stat:.2f}`, `p={metrics.p_value:.4f}`)\n"
                f"- **p90_depth**: `{iv.p90_depth:.1f} -> {cv.p90_depth:.1f}`\n"
                f"- **dungeons_seen**: `{iv.mean_dungeons:.3f} -> {cv.mean_dungeons:.3f}`\n"
                f"- **xp_level**: `{iv.mean_xp:.2f} -> {cv.mean_xp:.2f}`\n"
                f"- **score**: `{iv.mean_score:.1f} -> {cv.mean_score:.1f}`\n"
                f"- **stall_rate**: `{iv.stall_rate:.1%} -> {cv.stall_rate:.1%}`\n"
                f"- **osc_rate**: `{iv.osc_rate:.4f} -> {cv.osc_rate:.4f}`\n"
                f"- **exception_rate**: `{iv.exception_rate:.1%} -> {cv.exception_rate:.1%}`\n"
                f"- **total_sloc**: `{iv.total_sloc} -> {cv.total_sloc}`"
            ),
            (
                f"### Behavior\n- Trunk actions: {i_acts}\n- Cand actions:  {c_acts}\n"
                f"- Trunk verbs:   {i_verbs}\n- Cand verbs:    {c_verbs}\n"
                f"- Cand Options:  {sk_md or '(none)'}\n- Cand end causes: {c_dc}"
            ),
            "### Archive\n" + archive.format_summary(),
            "Call `decide_candidate(decision, rationale)` with one of `promote`, `keep_niche`, `reject`, `rebuild`.",
        ]
    )
    msgs = [
        {"role": "system", "content": JUDGE_PROMPT},
        {"role": "user", "content": user_msg},
    ]
    try:
        resp = architect_llm(msgs, JUDGE_TOOLS, "judge")
        for tc in resp.get("tool_calls") or []:
            fn = tc.get("function") or {}
            if str(fn.get("name") or "") == "decide_candidate":
                args, err = parse_args(fn.get("arguments"))
                if err is None:
                    dec = str(args.get("decision") or "").strip().lower()
                    rat = str(args.get("rationale") or "").strip()[:500]
                    if dec in ("promote", "keep_niche", "reject", "rebuild"):
                        return dec, rat
    except Exception as exc:
        _LOG.warning("Judge LLM failed at g%d (%s); defaulting to promote if mean_delta >= 0 else reject.", gen_idx, exc)
    if metrics.mean_delta > 0.0 or (metrics.mean_delta == 0.0 and cv.mean_score > iv.mean_score):
        return "promote", "judge fallback: positive delta"
    return "reject", "judge fallback: non-positive delta"


def run_retrospective(
    *,
    store: OxStore,
    archive: ParetoArchive,
    architect_llm: Any,
    gen_idx: int,
    packet: DiagnosticPacket,
    base_eps: list[EpisodeRecord],
) -> str:
    """Synthesizes a concise, code-free Retrospective from past epochs & diagnostics."""
    epochs_md = store.render_epochs_md(limit=6)
    failed_md = store.failed_ideas_summary(limit=10)
    knowledge_md = store.render_knowledge_md(limit=16)
    act_sum = _action_summary(base_eps, top_k=10)
    verb_sum = non_compass_action_summary(base_eps, top_k=12)
    bb = archive.slots.get("best_bench")
    bb_fact = (
        f"Best bench ever: g{bb.generation} `{bb.policy_hash[:8]}` bench={bb.vector.mean_depth:.3f} "
        f"p90={bb.vector.p90_depth:.1f} stall={bb.vector.stall_rate:.1%} sloc={bb.vector.total_sloc}"
        if bb is not None
        else "Best bench ever: (none yet)"
    )
    user_msg = "\n\n".join(
        p
        for p in [
            f"Current Generation: {gen_idx} | Stalled gens: {archive.gens_since_promotion} | Trunk SLOC: {archive.trunk.bundle.total_sloc} | Actions: {act_sum}",
            f"### Factual Anchors\n- {bb_fact}\n- Top hazard: {packet.top_hazard or 'unknown'}\n- Non-compass actions: {verb_sum}",
            "### Past Epochs\n" + epochs_md,
            "### Current Archive\n" + archive.format_summary(),
            "### Verified Environment Facts\n" + knowledge_md,
            ("### Recent Failed Ideas\n" + failed_md) if failed_md else "",
            packet.markdown,
            "Write the terse Retrospective across core, meta, macro, meso, and micro. NO code snippets.",
        ]
        if p
    )
    msgs = [
        {"role": "system", "content": RETROSPECT_PROMPT},
        {"role": "user", "content": user_msg},
    ]
    try:
        resp = architect_llm(msgs, None, "retrospect")
        txt = str(resp.get("content") or "").strip()
        if txt:
            return txt[:3000]
    except Exception as exc:
        _LOG.warning("Retrospective LLM failed at g%d (%s); using diagnostic summary.", gen_idx, exc)
    return (
        f"- Top hazard: {packet.top_hazard or 'unknown'}\n"
        f"- Trunk actions: {act_sum}\n"
        f"- Trunk SLOC: {archive.trunk.bundle.total_sloc} (stalled {archive.gens_since_promotion} gens)\n"
        f"- Rebuild cleanly across core, meta, macro, meso, and micro to eliminate stalls and sprawl."
    )


def run_clean_slate_build(
    *,
    cfg: OxConfig,
    ws_dir: Path,
    store: OxStore,
    pool: EvalPool,
    builder_llm: Any,
    gen_idx: int,
    mode: str,
    retro_md: str,
    packet: DiagnosticPacket,
    snaps_map: dict[str, SnapshotRecord],
    dev_seeds: list[int],
) -> BranchResult:
    """Runs a full from-scratch build in an EMPTY workspace (zero old code carried over)."""
    b_dir = ws_dir.parent / f"{ws_dir.name}_g{gen_idx}_{mode.lower()}"
    if b_dir.exists():
        shutil.rmtree(b_dir, ignore_errors=True)
    b_dir.mkdir(parents=True, exist_ok=True)
    tools = OxTools(
        b_dir,
        store,
        role=cfg.role,
        smoke_steps=cfg.smoke_steps,
        generation=gen_idx,
        eval_pool=pool,
        dev_seeds=dev_seeds,
        dev_max_steps=cfg.dev_max_steps,
    )
    tools.active_snapshots = snaps_map
    try:
        knowledge_md = store.render_knowledge_md(limit=16)
        epochs_md = store.render_epochs_md(limit=5)
        user_msg = "\n\n".join(
            p
            for p in [
                f"### Clean-Slate {mode} (Generation {gen_idx}, Epoch {store.next_epoch_idx()})",
                "The workspace is **intentionally EMPTY**. Do NOT ask for or rely on old code. "
                "Design and build a complete modular solution from scratch explicitly broken down across "
                "**core**, **meta**, **macro**, **meso**, and **micro**, then test and refine it with `eval_dev(n=16)`.",
                ("### Past Epochs (metrics & lessons only — no code)\n" + epochs_md) if epochs_md else "",
                ("### Retrospective (what worked / what failed)\n" + retro_md) if retro_md else "",
                "### Verified Environment Facts\n" + knowledge_md,
                packet.markdown,
            ]
            if p
        )
        msgs: list[dict[str, Any]] = [
            {"role": "system", "content": REBUILD_PROMPT},
            {"role": "user", "content": user_msg},
        ]
        role_tag = "build" if mode == "BUILD" else "rebuild"
        notes, turns = _run_tool_loop(
            llm=builder_llm,
            role_tag=role_tag,
            msgs=msgs,
            tools=tools,
            max_turns=cfg.rebuild_turns,
            final_turn_prompt=(
                "Final turn: call `eval_dev(n=16)` (or `validate_workspace`) to verify your clean-slate build, "
                "then summarize across core/meta/macro/meso/micro."
            ),
            log_label=mode,
            retry_on_overflow=True,
        )

        # Verify clean-slate build passes validation; allow up to 2 quick repair turns on failure.
        with _ENV_LOCK:
            v_res = validate_workspace(b_dir, role=cfg.role, smoke_steps=cfg.smoke_steps)
        for fix_i in range(2):
            if v_res.ok:
                break
            turns += 1
            msgs.append(
                {
                    "role": "user",
                    "content": (
                        f"Your build failed validation (repair attempt {fix_i + 1}/2). Fix ONLY the error(s) below and stop:\n"
                        f"{v_res.format()[:1200]}"
                    ),
                }
            )
            try:
                resp = builder_llm(msgs, IMPLEMENTER_TOOLS, role_tag)
            except ReasoningOverflowError as exc:
                notes = f"ReasoningOverflowError: {exc}"
                break
            tcalls = resp.get("tool_calls") or []
            if not tcalls:
                break
            msgs.append(normalize_assistant_message(resp))
            _dispatch_tool_calls(msgs, tcalls, tools)
            with _ENV_LOCK:
                v_res = validate_workspace(b_dir, role=cfg.role, smoke_steps=cfg.smoke_steps)
        hyp = Hypothesis(
            mode=mode,
            parent_slot="scratch",
            target_module="core/meta/macro/meso/micro",
            snapshot_ids=[s.snap_id for s in packet.selected_snapshots[:2]],
            brief=f"Clean-slate {mode} from scratch across core, meta, macro, meso, and micro.",
        )
        if not v_res.ok:
            return BranchResult(1, hyp, "scratch", None, f"INVALID: {v_res.format()[:220]}", turns)

        pass1_bundle = load_bundle_from_dir(b_dir)

        # Pass 2 (within the same generation): run a real eval_dev(n=16) and polish if still
        # stuck below depth 2.0 or stalling — matches multi-iteration early gains.
        dev_n = min(16, max(4, len(dev_seeds)))
        eval_out = tools.eval_dev(n=dev_n, max_steps=cfg.dev_max_steps)
        import re

        m_d = re.search(r"depth=([0-9]+(?:\.[0-9]+)?)", eval_out)
        m_st = re.search(r"stall=([0-9]+)/", eval_out)
        p1_depth = float(m_d.group(1)) if m_d else 0.0
        p1_stalls = int(m_st.group(1)) if m_st else 0
        needs_pass2 = p1_depth < 2.0 or p1_stalls > 0
        if needs_pass2 and cfg.rebuild_turns >= 4:
            msgs.append(
                {
                    "role": "user",
                    "content": (
                        "### Pass 2 — Live Rollout Fix (inside same generation)\n"
                        "Your Pass 1 build validated, now inspect its real `eval_dev` result and failure tails below. "
                        "Fix the top 1–2 concrete bottlenecks (e.g., door-open/locked-door handling, descending stairs, "
                        "WAIT/SEARCH loops, pet-swaps, or tainted corpses via `corpse_monster`), re-run `eval_dev(n=16)`, and stop once improved:\n\n"
                        f"{eval_out[:3600]}"
                    ),
                }
            )
            p2_notes, p2_turns = _run_tool_loop(
                llm=builder_llm,
                role_tag=role_tag,
                msgs=msgs,
                tools=tools,
                max_turns=max(4, cfg.rebuild_turns // 2),
                final_turn_prompt="Final turn: call `eval_dev(n=16)` to verify your Pass 2 fixes, then summarize.",
                log_label=f"{mode}_P2",
                retry_on_overflow=True,
            )
            turns += p2_turns
            if p2_notes:
                notes = p2_notes
            with _ENV_LOCK:
                v_res2 = validate_workspace(b_dir, role=cfg.role, smoke_steps=cfg.smoke_steps)
            if not v_res2.ok:
                return BranchResult(1, hyp, "scratch", pass1_bundle, f"{notes} (P2 invalid; kept P1)", turns)

        return BranchResult(1, hyp, "scratch", load_bundle_from_dir(b_dir), notes, turns)
    finally:
        if b_dir.exists():
            shutil.rmtree(b_dir, ignore_errors=True)


def run_architect(
    *,
    cfg: OxConfig,
    store: OxStore,
    archive: ParetoArchive,
    architect_llm: Any,
    gen_idx: int,
    packet: DiagnosticPacket,
    tools: OxTools,
) -> list[Hypothesis]:
    k = max(1, int(cfg.fan_out))
    history_md = store.recent_history(limit=8)
    failed_md = store.failed_ideas_summary(limit=8)
    knowledge_md = store.render_knowledge_md(limit=16)
    user_msg = "\n\n".join(
        p
        for p in [
            f"Generation: {gen_idx} | Requested hypotheses K={k} | Top hazard: `{packet.top_hazard or 'none'}`",
            "### Behavioral MAP-Elites Archive\n" + archive.format_summary(),
            "### Verified Environment Facts\n" + knowledge_md,
            "### Recent History\n" + history_md,
            ("### Failed Ideas Ledger (do not repeat unchanged)\n" + failed_md) if failed_md else "",
            packet.markdown,
            "### Current Trunk Workspace\n" + tools.describe_workspace(),
            f"Call `submit_hypotheses` with {k} orthogonal, falsifiable hypotheses (Implementers have `eval_dev(n=16)` and may coordinate edits across files).",
        ]
        if p
    )
    msgs: list[dict[str, Any]] = [
        {"role": "system", "content": ARCHITECT_PROMPT},
        {"role": "user", "content": user_msg},
    ]
    max_turns = max(1, int(cfg.architect_turns))
    submit_only = [
        t for t in ARCHITECT_TOOLS if (t.get("function") or {}).get("name") == "submit_hypotheses"
    ]
    for turn in range(max_turns):
        is_last = turn == max_turns - 1
        if is_last and turn > 0:
            msgs.append(
                {
                    "role": "user",
                    "content": f"Turn budget reached: call `submit_hypotheses` now with {k} concise hypotheses.",
                }
            )
        try:
            resp = architect_llm(msgs, submit_only if is_last else ARCHITECT_TOOLS, "architect")
        except ReasoningOverflowError as exc:
            _LOG.warning("Architect reasoning overflow turn %d: %s", turn + 1, exc)
            break
        tcalls = resp.get("tool_calls") or []
        if not tcalls:
            break
        msgs.append(normalize_assistant_message(resp))
        for tc in tcalls:
            fn = tc.get("function") or {}
            nm = str(fn.get("name") or "")
            args, err = parse_args(fn.get("arguments"))
            if err is not None:
                msgs.append({"role": "tool", "tool_call_id": tc.get("id", nm), "name": nm, "content": err})
                continue
            if nm == "submit_hypotheses":
                raw_list = args.get("hypotheses") or []
                hyps: list[Hypothesis] = []
                if isinstance(raw_list, list):
                    for item in raw_list[:k]:
                        if not isinstance(item, dict):
                            continue
                        md = str(item.get("mode") or "PATCH").upper()
                        if md not in ("PATCH", "FEATURE", "DISTILL"):
                            md = "PATCH"
                        ps = str(item.get("parent_slot") or "trunk")
                        tm = str(item.get("target_module") or "").strip()
                        snaps_raw = item.get("snapshot_ids") or []
                        sids = [str(s) for s in snaps_raw[:4]] if isinstance(snaps_raw, list) else []
                        br = str(item.get("brief") or f"Improve ({md}).")
                        hyps.append(Hypothesis(mode=md, parent_slot=ps, target_module=tm, snapshot_ids=sids, brief=br))
                if hyps:
                    if len(hyps) >= 2 and all(h.parent_slot == "trunk" for h in hyps):
                        trunk_h = archive.trunk.policy_hash
                        niches = [
                            sk
                            for sk in ("best_bench", "deepest", "explorer", "fighter", "leanest")
                            if sk in archive.slots
                            and archive.slots[sk].policy_hash != trunk_h
                            and archive.choose_parent(sk).slot_key == sk
                        ]
                        if niches:
                            pick = niches[int(gen_idx) % len(niches)]
                            last = hyps[-1]
                            hyps[-1] = Hypothesis(
                                mode=last.mode,
                                parent_slot=pick,
                                target_module=last.target_module,
                                snapshot_ids=last.snapshot_ids,
                                brief=last.brief,
                            )
                    return hyps
                msgs.append({"role": "tool", "tool_call_id": tc.get("id", nm), "name": nm, "content": "Error: hypotheses list was empty."})
                continue
            reply = tools.dispatch(nm, args)
            msgs.append({"role": "tool", "tool_call_id": tc.get("id", nm), "name": nm, "content": reply})

    snap_ids = [s.snap_id for s in packet.selected_snapshots[:2]]
    return [
        Hypothesis(
            mode="PATCH",
            parent_slot="trunk",
            target_module="",
            snapshot_ids=snap_ids,
            brief=f"Address top hazard ({packet.top_hazard or 'general progression'}) and verify with eval_dev(n=16).",
        )
    ]


def run_implementer_branch(
    *,
    cfg: OxConfig,
    ws_dir: Path,
    store: OxStore,
    archive: ParetoArchive,
    pool: EvalPool,
    builder_llm: Any,
    gen_idx: int,
    branch_idx: int,
    hyp: Hypothesis,
    packet: DiagnosticPacket,
    snaps_map: dict[str, SnapshotRecord],
    active_eps: list[EpisodeRecord],
    dev_seeds: list[int],
) -> BranchResult:
    parent = archive.choose_parent(hyp.parent_slot)
    b_dir = ws_dir.parent / f"{ws_dir.name}_g{gen_idx}_b{branch_idx}"
    if b_dir.exists():
        shutil.rmtree(b_dir, ignore_errors=True)
    materialize_bundle(parent.bundle, b_dir)
    tools = OxTools(
        b_dir,
        store,
        role=cfg.role,
        smoke_steps=cfg.smoke_steps,
        generation=gen_idx,
        eval_pool=pool,
        dev_seeds=dev_seeds,
        dev_max_steps=cfg.dev_max_steps,
    )
    tools.active_episodes = active_eps
    tools.active_snapshots = snaps_map

    try:
        focus = {hyp.target_module} if hyp.target_module else None
        snap_block = ""
        chosen_snaps = [snaps_map[sid] for sid in hyp.snapshot_ids if sid in snaps_map]
        if not chosen_snaps:
            chosen_snaps = packet.selected_snapshots[:2]
        if chosen_snaps:
            s_lines = [
                f"- `{s.snap_id}` (reason=`{s.reason}`, seed={s.seed}, step={s.step}, dnum:dlvl={s.dnum}:{s.dlevel}, hp={s.hp_frac:.0%})"
                for s in chosen_snaps
            ]
            snap_block = "### Target Snapshots (test with `branch_from_snapshot`)\n" + "\n".join(s_lines)

        user_msg = "\n\n".join(
            p
            for p in [
                f"### Hypothesis B{branch_idx} ({hyp.mode} | parent={parent.slot_key} | module={hyp.target_module or '-'})",
                hyp.brief,
                snap_block,
                "### Verified Environment Facts\n" + store.render_knowledge_md(limit=12),
                tools.describe_workspace(focus_files=focus),
                packet.markdown,
            ]
            if p
        )
        msgs: list[dict[str, Any]] = [
            {"role": "system", "content": IMPLEMENTER_PROMPT},
            {"role": "user", "content": user_msg},
        ]
        notes, turns = _run_tool_loop(
            llm=builder_llm,
            role_tag=f"impl_b{branch_idx}",
            msgs=msgs,
            tools=tools,
            max_turns=cfg.builder_turns,
            final_turn_prompt="Final turn: call `eval_dev(n=16)` (or `validate_workspace`) to verify your edit, then summarize.",
            log_label=f"Implementer B{branch_idx}",
        )

        with _ENV_LOCK:
            v_res = validate_workspace(b_dir, role=cfg.role, smoke_steps=cfg.smoke_steps)
        if not v_res.ok:
            return BranchResult(branch_idx, hyp, parent.slot_key, None, f"INVALID: {v_res.format()[:200]}", turns)
        cand_bundle = load_bundle_from_dir(b_dir)
        if cand_bundle.policy_hash == parent.policy_hash:
            return BranchResult(branch_idx, hyp, parent.slot_key, None, "unchanged from parent", turns)
        return BranchResult(branch_idx, hyp, parent.slot_key, cand_bundle, notes, turns)
    finally:
        if b_dir.exists():
            shutil.rmtree(b_dir, ignore_errors=True)
