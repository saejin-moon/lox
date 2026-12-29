"""OX v3 Orchestrator: BUILD -> ITERATE (with eval_dev) -> RETROSPECT & Clean-Slate REBUILD.

Loop philosophy (zero hardcoded game strategy):
1. BUILD (fresh start): plan and build a complete cohesive architecture from scratch
   across core, meta, macro, meso, and micro with live `eval_dev()` feedback.
2. ITERATE: run parallel hypotheses (`K=2` default) where every Implementer sees real
   `eval_dev(n=16)` metrics + failure tail traces BEFORE handing off to the gate.
3. REBUILD (when iteration stalls >= `rebuild_patience`): synthesize a factual
   Retrospective of past epochs (what worked / failed, NO old code), wipe the branch
   workspace clean, and rebuild from scratch broken down across core, meta, macro, meso,
   and micro — gated honestly against `trunk` on strictly unseen paired seeds.
"""

from __future__ import annotations

import json
import logging
import shutil
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ox.archive import ParetoArchive
from ox.diagnoser import (
    DiagnosticPacket,
    aggregate_skill_stats,
    build_diagnostic_packet,
)
from ox.gate import GateVerdict, _one_sided_t_p, _stats_for_pairs, run_adaptive_gate
from ox.llm import (
    ReasoningOverflowError,
    UsageStats,
    normalize_assistant_message,
    parse_args,
)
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
from ox.tuner import tune_bundle_params
from ox.types import (
    BehavioralDescriptor,
    EpisodeRecord,
    PolicyBundle,
    SnapshotRecord,
    VectorScore,
)

_LOG = logging.getLogger(__name__)


@dataclass(frozen=True)
class Hypothesis:
    mode: str
    parent_slot: str
    target_module: str
    snapshot_ids: list[str]
    brief: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "parent_slot": self.parent_slot,
            "target_module": self.target_module,
            "snapshot_ids": self.snapshot_ids,
            "brief": self.brief,
        }


@dataclass(frozen=True)
class BranchResult:
    branch_idx: int
    hyp: Hypothesis
    parent_slot: str
    bundle: PolicyBundle | None
    notes: str
    turns: int


@dataclass(frozen=True)
class OxConfig:
    workspace_dir: str = "data/ox_workspace"
    db_path: str = "data/ox.duckdb"
    role: str = "val-hum-law-fem"
    workers: int = 6
    max_steps: int = 10_000
    dev_max_steps: int = 3_000
    dev_seeds_n: int = 24
    gate_mode: str = "llm"  # "llm" = model decides from raw metrics (no auto gate); "strict" = statistical gate
    judge_n: int = 64
    screen_n: int = 32
    confirm_n: int = 192
    bench_seeds_n: int = 128
    alpha: float = 0.10
    fan_out: int = 2
    architect_turns: int = 2
    builder_turns: int = 10
    rebuild_turns: int = 16
    rebuild_patience: int = 4
    rebuild_margin: float = 0.15
    tune_evals: int = 12
    tune_interval: int = 6
    tune_min_depth: float = 2.0
    distill_interval: int = 6
    distill_sloc_trigger: int = 850
    distill_min_cut: float = 0.15
    distill_margin: float = 0.20
    smoke_steps: int = 200


@dataclass(frozen=True)
class GenResult:
    gen_idx: int
    mode: str
    parent_slot: str
    promoted: bool
    niches_updated: list[str]
    trunk_depth: float
    bench_depth: float | None
    gate: GateVerdict | None
    tuned: bool
    elapsed_secs: float
    cost_usd: float
    branches_tested: int = 0
    hypotheses: list[dict[str, Any]] = field(default_factory=list)


def _dev_seeds(gen_idx: int, n: int) -> list[int]:
    base = 200_000 + int(gen_idx) * 1_000
    return [base + i for i in range(max(1, int(n)))]


def _gate_seed_start(gen_idx: int, offset: int = 0) -> int:
    return 20_000_000 + int(gen_idx) * 100_000 + int(offset)


def _bench_seeds(n: int) -> list[int]:
    return [900_000 + i for i in range(max(0, int(n)))]


def _action_summary(episodes: list[EpisodeRecord], *, top_k: int = 8) -> str:
    agg: Counter[str] = Counter()
    for e in episodes:
        agg.update(e.action_hist or {})
    tot = sum(agg.values()) or 1
    return ", ".join(f"{k}:{v / tot:.0%}" for k, v in agg.most_common(top_k))


def _candidate_rank(
    vec: VectorScore,
    *,
    mode: str,
    trunk_depth: float,
    trunk_stall: float,
    distill_margin: float,
) -> tuple[bool, tuple[int, float, float, float]]:
    if mode == "DISTILL":
        meets = (
            vec.exception_rate == 0.0
            and vec.stall_rate <= trunk_stall + 0.05 + 1e-9
            and vec.mean_depth >= trunk_depth - distill_margin
        )
        return meets, (1 if meets else 0, -float(vec.total_sloc), round(vec.mean_depth, 6), vec.mean_xp)
    ok = vec.exception_rate == 0.0
    stall_safe = vec.stall_rate <= trunk_stall + 0.05 + 1e-9
    tier = 2 if (ok and stall_safe) else (1 if ok else 0)
    return ok, (tier, round(vec.mean_depth, 6), round(vec.mean_dungeons, 4), vec.mean_score)


class OxEngine:
    """OX v3 BUILD -> ITERATE -> RETROSPECT & Clean-Slate REBUILD engine."""

    def __init__(
        self,
        *,
        cfg: OxConfig,
        store: OxStore,
        archive: ParetoArchive,
        pool: EvalPool,
        architect_llm: Any,
        builder_llm: Any,
        usage: UsageStats | None = None,
    ) -> None:
        self.cfg = cfg
        self.store = store
        self.archive = archive
        self.pool = pool
        self.architect_llm = architect_llm
        self.builder_llm = builder_llm
        self.usage = usage if usage is not None else UsageStats()
        self.ws_dir = Path(cfg.workspace_dir).resolve()
        self._inc_cache: dict[tuple[str, int], EpisodeRecord] = {}
        self._bench_cache: dict[str, tuple[float, float]] = {}
        self._last_rebuild_gen: int = store.last_rebuild_gen()
        self._epoch_start_gen: int = 1
        self._epoch_peak_depth: float = float(archive.trunk.vector.mean_depth)
        self._force_rebuild_next: bool = False
        self.current_gen: int = 0

    def _choose_phase(self, gen_idx: int) -> str:
        if self._force_rebuild_next:
            self._force_rebuild_next = False
            return "REBUILD"
        # Fresh starter policy (unmodified tiny stub) -> full cohesive BUILD from scratch.
        if gen_idx == 1 and self.archive.trunk.generation == 0 and self.archive.trunk.bundle.total_sloc <= 50:
            return "BUILD"
        if (
            self.cfg.rebuild_patience > 0
            and self.archive.gens_since_promotion >= self.cfg.rebuild_patience
            and (gen_idx - self._last_rebuild_gen) >= self.cfg.rebuild_patience
        ):
            return "REBUILD"
        return "ITERATE"

    def _eval_paired_metrics(
        self,
        candidate: PolicyBundle,
        incumbent: PolicyBundle,
        *,
        seed_start: int,
        n_pairs: int,
    ) -> GateVerdict:
        """Evaluates `candidate` vs `incumbent` on paired unseen seeds and returns raw metrics (no reject rule)."""
        seeds = [int(seed_start) + i for i in range(max(4, int(n_pairs)))]
        inc_hash = incumbent.policy_hash
        missing = [s for s in seeds if (inc_hash, s) not in self._inc_cache]
        if missing:
            new_inc, _ = self.pool.evaluate(incumbent, missing, cohort_id="judge_inc", max_steps=self.cfg.max_steps)
            for r in new_inc:
                self._inc_cache[(inc_hash, int(r.seed))] = r
        inc_eps = [self._inc_cache[(inc_hash, s)] for s in seeds]
        cand_eps, _ = self.pool.evaluate(candidate, seeds, cohort_id="judge_cand", max_steps=self.cfg.max_steps)
        cand_vec = VectorScore.from_episodes(cand_eps, total_sloc=candidate.total_sloc)
        inc_vec = VectorScore.from_episodes(inc_eps, total_sloc=incumbent.total_sloc)
        cand_desc = BehavioralDescriptor.from_episodes(cand_eps, sloc=candidate.total_sloc)
        wins, losses, ties, deltas = _stats_for_pairs(cand_eps, inc_eps)
        mean_d, t_stat, p_val = _one_sided_t_p(deltas)
        return GateVerdict(
            promoted=False,
            status="RAW_METRICS",
            n_pairs=len(seeds),
            wins=wins,
            losses=losses,
            ties=ties,
            mean_delta=mean_d,
            t_stat=t_stat,
            p_value=p_val,
            cand_vec=cand_vec,
            inc_vec=inc_vec,
            cand_desc=cand_desc,
            reason=f"raw n={len(seeds)} d={mean_d:+.3f} ({wins}W-{losses}L-{ties}T, t={t_stat:.2f}, p={p_val:.4f})",
            cand_episodes=cand_eps,
            inc_episodes=inc_eps,
            metric="depth",
        )

    def _run_judge(
        self,
        *,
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
        c_dc = Counter(str((e.end_state or {}).get("death_cause") or e.terminal_reason) for e in metrics.cand_episodes).most_common(5)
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
                    f"### Paired Unseen-Seed Comparison (n={metrics.n_pairs}, step=0, max_steps={self.cfg.max_steps})\n"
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
                f"### Behavior\n- Trunk actions: {i_acts}\n- Cand actions:  {c_acts}\n- Cand Options:  {sk_md or '(none)'}\n- Cand end causes: {c_dc}",
                "### Archive\n" + self.archive.format_summary(),
                "Call `decide_candidate(decision, rationale)` with one of `promote`, `keep_niche`, `reject`, `rebuild`.",
            ]
        )
        msgs = [
            {"role": "system", "content": JUDGE_PROMPT},
            {"role": "user", "content": user_msg},
        ]
        try:
            resp = self.architect_llm(msgs, JUDGE_TOOLS, "judge")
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

    def _run_retrospective(self, *, gen_idx: int, packet: DiagnosticPacket, base_eps: list[EpisodeRecord]) -> str:
        """Synthesizes a concise, code-free Retrospective from past epochs & diagnostics."""
        epochs_md = self.store.render_epochs_md(limit=6)
        failed_md = self.store.failed_ideas_summary(limit=10)
        knowledge_md = self.store.render_knowledge_md(limit=16)
        act_sum = _action_summary(base_eps, top_k=10)
        user_msg = "\n\n".join(
            p
            for p in [
                f"Current Generation: {gen_idx} | Stalled gens: {self.archive.gens_since_promotion} | Trunk SLOC: {self.archive.trunk.bundle.total_sloc} | Actions: {act_sum}",
                "### Past Epochs\n" + epochs_md,
                "### Current Archive\n" + self.archive.format_summary(),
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
            resp = self.architect_llm(msgs, None, "retrospect")
            txt = str(resp.get("content") or "").strip()
            if txt:
                return txt[:3000]
        except Exception as exc:
            _LOG.warning("Retrospective LLM failed at g%d (%s); using diagnostic summary.", gen_idx, exc)
        return (
            f"- Top hazard: {packet.top_hazard or 'unknown'}\n"
            f"- Trunk actions: {act_sum}\n"
            f"- Trunk SLOC: {self.archive.trunk.bundle.total_sloc} (stalled {self.archive.gens_since_promotion} gens)\n"
            f"- Rebuild cleanly across core, meta, macro, meso, and micro to eliminate stalls and sprawl."
        )

    def _run_clean_slate_build(
        self,
        *,
        gen_idx: int,
        mode: str,
        retro_md: str,
        packet: DiagnosticPacket,
        snaps_map: dict[str, SnapshotRecord],
        dev_seeds: list[int],
    ) -> BranchResult:
        """Runs a full from-scratch build in an EMPTY workspace (zero old code carried over)."""
        b_dir = self.ws_dir.parent / f"{self.ws_dir.name}_g{gen_idx}_{mode.lower()}"
        if b_dir.exists():
            shutil.rmtree(b_dir, ignore_errors=True)
        b_dir.mkdir(parents=True, exist_ok=True)
        tools = OxTools(
            b_dir,
            self.store,
            role=self.cfg.role,
            smoke_steps=self.cfg.smoke_steps,
            generation=gen_idx,
            eval_pool=self.pool,
            dev_seeds=dev_seeds,
            dev_max_steps=self.cfg.dev_max_steps,
        )
        tools.active_snapshots = snaps_map
        try:
            knowledge_md = self.store.render_knowledge_md(limit=16)
            epochs_md = self.store.render_epochs_md(limit=5)
            user_msg = "\n\n".join(
                p
                for p in [
                    f"### Clean-Slate {mode} (Generation {gen_idx}, Epoch {self.store.next_epoch_idx()})",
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
            max_turns = max(1, int(self.cfg.rebuild_turns))
            notes = ""
            turns = 0
            seen_calls: set[tuple[str, str]] = set()
            role_tag = "build" if mode == "BUILD" else "rebuild"
            for turn in range(max_turns):
                turns += 1
                if turn == max_turns - 1 and turn > 0:
                    msgs.append(
                        {
                            "role": "user",
                            "content": "Final turn: call `eval_dev(n=16)` (or `validate_workspace`) to verify your clean-slate build, then summarize across core/meta/macro/meso/micro.",
                        }
                    )
                try:
                    resp = self.builder_llm(msgs, IMPLEMENTER_TOOLS, role_tag)
                except ReasoningOverflowError as exc:
                    _LOG.warning("%s overflow turn %d: %s", mode, turn + 1, exc)
                    notes = f"ReasoningOverflowError: {exc}"
                    break
                content = str(resp.get("content") or "").strip()
                if content:
                    notes = content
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
                    key = (nm, json.dumps(args, sort_keys=True))
                    if nm not in ("write_file", "edit_file", "delete_file", "branch_from_snapshot", "eval_dev") and key in seen_calls:
                        reply = f"Skipped duplicate `{nm}` call; reuse prior output."
                    else:
                        reply = tools.dispatch(nm, args)
                        if nm in ("write_file", "edit_file", "delete_file"):
                            seen_calls.clear()
                        elif not reply.startswith("Error:"):
                            seen_calls.add(key)
                    msgs.append({"role": "tool", "tool_call_id": tc.get("id", nm), "name": nm, "content": reply})

        # Verify clean-slate build passes validation; allow up to 2 quick repair turns on failure.
            with _ENV_LOCK:
                v_res = validate_workspace(b_dir, role=self.cfg.role, smoke_steps=self.cfg.smoke_steps)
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
                    resp = self.builder_llm(msgs, IMPLEMENTER_TOOLS, role_tag)
                except ReasoningOverflowError as exc:
                    notes = f"ReasoningOverflowError: {exc}"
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
                    reply = tools.dispatch(nm, args)
                    msgs.append({"role": "tool", "tool_call_id": tc.get("id", nm), "name": nm, "content": reply})
                with _ENV_LOCK:
                    v_res = validate_workspace(b_dir, role=self.cfg.role, smoke_steps=self.cfg.smoke_steps)
            hyp = Hypothesis(
                mode=mode,
                parent_slot="scratch",
                target_module="core/meta/macro/meso/micro",
                snapshot_ids=[s.snap_id for s in packet.selected_snapshots[:2]],
                brief=f"Clean-slate {mode} from scratch across core, meta, macro, meso, and micro.",
            )
            if not v_res.ok:
                return BranchResult(1, hyp, "scratch", None, f"INVALID: {v_res.format()[:220]}", turns)
            cand_bundle = load_bundle_from_dir(b_dir)
            return BranchResult(1, hyp, "scratch", cand_bundle, notes, turns)
        finally:
            if b_dir.exists():
                shutil.rmtree(b_dir, ignore_errors=True)

    def _run_architect(
        self,
        *,
        gen_idx: int,
        packet: DiagnosticPacket,
        tools: OxTools,
    ) -> list[Hypothesis]:
        k = max(1, int(self.cfg.fan_out))
        history_md = self.store.recent_history(limit=8)
        failed_md = self.store.failed_ideas_summary(limit=8)
        knowledge_md = self.store.render_knowledge_md(limit=16)
        user_msg = "\n\n".join(
            p
            for p in [
                f"Generation: {gen_idx} | Requested hypotheses K={k} | Top hazard: `{packet.top_hazard or 'none'}`",
                "### Behavioral MAP-Elites Archive\n" + self.archive.format_summary(),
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
        max_turns = max(1, int(self.cfg.architect_turns))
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
                resp = self.architect_llm(msgs, submit_only if is_last else ARCHITECT_TOOLS, "architect")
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
                            trunk_h = self.archive.trunk.policy_hash
                            niches = [
                                sk
                                for sk in ("deepest", "explorer", "fighter", "leanest")
                                if sk in self.archive.slots
                                and self.archive.slots[sk].policy_hash != trunk_h
                                and self.archive.choose_parent(sk).slot_key == sk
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

    def _run_implementer_branch(
        self,
        *,
        gen_idx: int,
        branch_idx: int,
        hyp: Hypothesis,
        packet: DiagnosticPacket,
        snaps_map: dict[str, SnapshotRecord],
        active_eps: list[EpisodeRecord],
        dev_seeds: list[int],
    ) -> BranchResult:
        parent = self.archive.choose_parent(hyp.parent_slot)
        b_dir = self.ws_dir.parent / f"{self.ws_dir.name}_g{gen_idx}_b{branch_idx}"
        if b_dir.exists():
            shutil.rmtree(b_dir, ignore_errors=True)
        materialize_bundle(parent.bundle, b_dir)
        tools = OxTools(
            b_dir,
            self.store,
            role=self.cfg.role,
            smoke_steps=self.cfg.smoke_steps,
            generation=gen_idx,
            eval_pool=self.pool,
            dev_seeds=dev_seeds,
            dev_max_steps=self.cfg.dev_max_steps,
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
                    "### Verified Environment Facts\n" + self.store.render_knowledge_md(limit=12),
                    tools.describe_workspace(focus_files=focus),
                    packet.markdown,
                ]
                if p
            )
            msgs: list[dict[str, Any]] = [
                {"role": "system", "content": IMPLEMENTER_PROMPT},
                {"role": "user", "content": user_msg},
            ]
            seen_calls: set[tuple[str, str]] = set()
            notes = ""
            turns = 0
            max_turns = max(1, int(self.cfg.builder_turns))
            for turn in range(max_turns):
                turns += 1
                if turn == max_turns - 1 and turn > 0:
                    msgs.append(
                        {
                            "role": "user",
                            "content": "Final turn: call `eval_dev(n=16)` (or `validate_workspace`) to verify your edit, then summarize.",
                        }
                    )
                try:
                    resp = self.builder_llm(msgs, IMPLEMENTER_TOOLS, f"impl_b{branch_idx}")
                except ReasoningOverflowError as exc:
                    _LOG.warning("Implementer B%d overflow turn %d: %s", branch_idx, turn + 1, exc)
                    notes = f"ReasoningOverflowError: {exc}"
                    break
                content = str(resp.get("content") or "").strip()
                if content:
                    notes = content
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
                    key = (nm, json.dumps(args, sort_keys=True))
                    if nm not in ("write_file", "edit_file", "delete_file", "branch_from_snapshot", "eval_dev") and key in seen_calls:
                        reply = f"Skipped duplicate `{nm}` call; reuse prior output."
                    else:
                        reply = tools.dispatch(nm, args)
                        if nm in ("write_file", "edit_file", "delete_file"):
                            seen_calls.clear()
                        elif not reply.startswith("Error:"):
                            seen_calls.add(key)
                    msgs.append({"role": "tool", "tool_call_id": tc.get("id", nm), "name": nm, "content": reply})

            with _ENV_LOCK:
                v_res = validate_workspace(b_dir, role=self.cfg.role, smoke_steps=self.cfg.smoke_steps)
            if not v_res.ok:
                return BranchResult(branch_idx, hyp, parent.slot_key, None, f"INVALID: {v_res.format()[:200]}", turns)
            cand_bundle = load_bundle_from_dir(b_dir)
            if cand_bundle.policy_hash == parent.policy_hash:
                return BranchResult(branch_idx, hyp, parent.slot_key, None, "unchanged from parent", turns)
            return BranchResult(branch_idx, hyp, parent.slot_key, cand_bundle, notes, turns)
        finally:
            if b_dir.exists():
                shutil.rmtree(b_dir, ignore_errors=True)

    def _eval_bench(self, bundle: PolicyBundle) -> tuple[float | None, float | None]:
        seeds = _bench_seeds(self.cfg.bench_seeds_n)
        if not seeds:
            return None, None
        h = bundle.policy_hash
        if h not in self._bench_cache:
            eps, _ = self.pool.evaluate(bundle, seeds, cohort_id=f"bench_{h[:6]}", store_replay=False, max_steps=self.cfg.max_steps)
            vec = VectorScore.from_episodes(eps, total_sloc=bundle.total_sloc)
            self._bench_cache[h] = (vec.mean_depth, vec.p90_depth)
        return self._bench_cache[h]

    def run_generation(self, gen_idx: int) -> GenResult:
        self.current_gen = int(gen_idx)
        t0 = time.monotonic()
        u_before = self.usage.cost_usd
        trunk_entry = self.archive.trunk
        materialize_bundle(trunk_entry.bundle, self.ws_dir)

        dev_seeds = _dev_seeds(gen_idx, self.cfg.dev_seeds_n)
        base_eps, base_snaps = self.pool.evaluate(
            trunk_entry.bundle,
            dev_seeds,
            cohort_id=f"base_g{gen_idx}",
            generation=gen_idx,
            store_replay=True,
            max_steps=self.cfg.dev_max_steps,
            capture_snapshots=True,
        )
        self.store.save_runs(base_eps, cohort_id=f"base_g{gen_idx}", generation=gen_idx, store_replay=True)
        trunk_vec = VectorScore.from_episodes(base_eps, total_sloc=trunk_entry.bundle.total_sloc)
        trunk_desc = BehavioralDescriptor.from_episodes(base_eps, sloc=trunk_entry.bundle.total_sloc)
        if self.archive.trunk.vector.n_episodes == 0:
            self.archive.update_trunk_vector(trunk_vec, trunk_desc)

        packet = build_diagnostic_packet(base_eps, base_snaps)
        if packet.selected_snapshots:
            self.store.save_snapshots(packet.selected_snapshots)
        snaps_map = {s.snap_id: s for s in packet.selected_snapshots}

        phase = self._choose_phase(gen_idx)
        retro_md = ""
        raw_branches: list[BranchResult] = []
        hyps: list[Hypothesis] = []

        if phase in ("BUILD", "REBUILD"):
            if phase == "REBUILD":
                self._last_rebuild_gen = gen_idx
                retro_md = self._run_retrospective(gen_idx=gen_idx, packet=packet, base_eps=base_eps)
            br = self._run_clean_slate_build(
                gen_idx=gen_idx,
                mode=phase,
                retro_md=retro_md,
                packet=packet,
                snaps_map=snaps_map,
                dev_seeds=dev_seeds,
            )
            raw_branches = [br]
            hyps = [br.hyp]
        else:
            tools = OxTools(
                self.ws_dir,
                self.store,
                role=self.cfg.role,
                smoke_steps=self.cfg.smoke_steps,
                generation=gen_idx,
                eval_pool=self.pool,
                dev_seeds=dev_seeds,
                dev_max_steps=self.cfg.dev_max_steps,
            )
            tools.active_episodes = base_eps
            tools.active_snapshots = snaps_map
            hyps = self._run_architect(gen_idx=gen_idx, packet=packet, tools=tools)
            max_par = min(len(hyps), max(1, int(self.cfg.fan_out)))
            if max_par <= 1:
                for idx, h in enumerate(hyps, 1):
                    raw_branches.append(
                        self._run_implementer_branch(
                            gen_idx=gen_idx, branch_idx=idx, hyp=h,
                            packet=packet, snaps_map=snaps_map, active_eps=base_eps, dev_seeds=dev_seeds,
                        )
                    )
            else:
                with ThreadPoolExecutor(max_workers=max_par) as ex:
                    futs = [
                        ex.submit(
                            self._run_implementer_branch,
                            gen_idx=gen_idx, branch_idx=idx, hyp=h,
                            packet=packet, snaps_map=snaps_map, active_eps=base_eps, dev_seeds=dev_seeds,
                        )
                        for idx, h in enumerate(hyps, 1)
                    ]
                    for f in as_completed(futs):
                        raw_branches.append(f.result())
            raw_branches.sort(key=lambda b: b.branch_idx)

        # Screen unique valid candidates on dev_seeds (dev_max_steps).
        seen_hashes: set[str] = {trunk_entry.policy_hash}
        scored_branches: list[tuple[tuple[int, float, float, float], BranchResult, VectorScore, BehavioralDescriptor]] = []
        for br in raw_branches:
            if br.bundle is None or br.bundle.policy_hash in seen_hashes:
                continue
            seen_hashes.add(br.bundle.policy_hash)
            c_eps, _ = self.pool.evaluate(
                br.bundle,
                dev_seeds,
                cohort_id=f"dev_g{gen_idx}_b{br.branch_idx}",
                generation=gen_idx,
                store_replay=True,
                max_steps=self.cfg.dev_max_steps,
            )
            self.store.save_runs(c_eps, cohort_id=f"dev_g{gen_idx}_b{br.branch_idx}", generation=gen_idx, store_replay=True)
            c_vec = VectorScore.from_episodes(c_eps, total_sloc=br.bundle.total_sloc)
            c_desc = BehavioralDescriptor.from_episodes(c_eps, sloc=br.bundle.total_sloc)
            eligible, rank = _candidate_rank(
                c_vec,
                mode=br.hyp.mode,
                trunk_depth=trunk_vec.mean_depth,
                trunk_stall=trunk_vec.stall_rate,
                distill_margin=self.cfg.distill_margin,
            )
            if eligible:
                scored_branches.append((rank, br, c_vec, c_desc))

        scored_branches.sort(key=lambda x: x[0], reverse=True)
        gate_verdict: GateVerdict | None = None
        promoted = False
        promoted_slot = ""
        niches_updated: list[str] = []
        tuned = False
        sel_mode = phase if phase in ("BUILD", "REBUILD") else (hyps[0].mode if hyps else "PATCH")
        sel_parent = "scratch" if phase in ("BUILD", "REBUILD") else (hyps[0].parent_slot if hyps else "trunk")
        sel_summary = "; ".join(f"B{b.branch_idx}:{b.notes[:120]}" for b in raw_branches)

        if scored_branches:
            if self.cfg.gate_mode == "llm":
                _best_r, winner, _w_vec, _w_desc = scored_branches[0]
                assert winner.bundle is not None
                sel_mode = phase if phase in ("BUILD", "REBUILD") else winner.hyp.mode
                sel_parent = winner.parent_slot
                raw_m = self._eval_paired_metrics(
                    winner.bundle,
                    trunk_entry.bundle,
                    seed_start=_gate_seed_start(gen_idx),
                    n_pairs=self.cfg.judge_n,
                )
                decision, rationale = self._run_judge(
                    gen_idx=gen_idx, phase=phase, winner=winner, metrics=raw_m
                )
                self.store.save_runs(raw_m.cand_episodes, cohort_id=f"gate_cand_g{gen_idx}", generation=gen_idx)
                self.store.save_runs(raw_m.inc_episodes, cohort_id=f"gate_inc_g{gen_idx}", generation=gen_idx)
                is_prom = decision == "promote"
                gate_verdict = GateVerdict(
                    promoted=is_prom,
                    status=f"LLM_{decision.upper()}",
                    n_pairs=raw_m.n_pairs,
                    wins=raw_m.wins,
                    losses=raw_m.losses,
                    ties=raw_m.ties,
                    mean_delta=raw_m.mean_delta,
                    t_stat=raw_m.t_stat,
                    p_value=raw_m.p_value,
                    cand_vec=raw_m.cand_vec,
                    inc_vec=raw_m.inc_vec,
                    cand_desc=raw_m.cand_desc,
                    reason=f"LLM {decision}: {raw_m.reason} | {rationale[:180]}",
                    cand_episodes=raw_m.cand_episodes,
                    inc_episodes=raw_m.inc_episodes,
                    metric="llm",
                )
                if decision == "promote":
                    niches_updated.extend(
                        self.archive.promote_trunk(
                            winner.bundle, raw_m.cand_vec, raw_m.cand_desc, generation=gen_idx, mode=sel_mode
                        )
                    )
                    self._inc_cache.clear()
                    promoted = True
                    promoted_slot = "trunk"
                elif decision == "keep_niche":
                    if raw_m.cand_vec.exception_rate == 0.0:
                        niches_updated.extend(
                            self.archive.maybe_insert_niches(
                                winner.bundle, raw_m.cand_vec, raw_m.cand_desc, generation=gen_idx
                            )
                        )
                    self.archive.record_no_promotion(mode=sel_mode)
                elif decision == "rebuild":
                    self._force_rebuild_next = True
                    self.archive.record_no_promotion(mode=sel_mode)
                else:
                    self.archive.record_no_promotion(mode=sel_mode)
                niches_updated = list(dict.fromkeys(niches_updated))
            else:
                for idx_s, (_best_r, winner, _w_vec, _w_desc) in enumerate(scored_branches):
                    assert winner.bundle is not None
                    gate_mode = "PATCH" if phase in ("BUILD", "REBUILD") else winner.hyp.mode
                    gv = run_adaptive_gate(
                        winner.bundle,
                        trunk_entry.bundle,
                        self.pool,
                        seed_start=_gate_seed_start(gen_idx, offset=idx_s * 1_000),
                        mode=gate_mode,
                        screen_n=self.cfg.screen_n,
                        confirm_n=self.cfg.confirm_n,
                        alpha=self.cfg.alpha,
                        distill_min_cut=self.cfg.distill_min_cut,
                        distill_margin=self.cfg.distill_margin,
                        inc_cache=self._inc_cache,
                    )
                    rebuild_compress_ok = False
                    if (
                        phase == "REBUILD"
                        and not gv.promoted
                        and gv.status not in ("REJECT_EXCEPTION", "REJECT_STALL", "REJECT_SCREEN")
                        and gv.cand_vec.exception_rate == 0.0
                        and gv.mean_delta >= -self.cfg.rebuild_margin
                        and winner.bundle.total_sloc <= int(trunk_entry.bundle.total_sloc * 0.80)
                        and trunk_entry.bundle.total_sloc >= 300
                    ):
                        rebuild_compress_ok = True

                    if gv.n_pairs > 0:
                        self.store.save_runs(gv.cand_episodes, cohort_id=f"gate_cand_g{gen_idx}", generation=gen_idx)
                        self.store.save_runs(gv.inc_episodes, cohort_id=f"gate_inc_g{gen_idx}", generation=gen_idx)
                    if gate_verdict is None or gv.promoted or rebuild_compress_ok:
                        gate_verdict = gv
                        sel_mode = phase if phase in ("BUILD", "REBUILD") else winner.hyp.mode
                        sel_parent = winner.parent_slot
                    if gv.promoted or rebuild_compress_ok:
                        niches_updated.extend(
                            self.archive.promote_trunk(
                                winner.bundle, gv.cand_vec, gv.cand_desc, generation=gen_idx, mode=sel_mode
                            )
                        )
                        self._inc_cache.clear()
                        promoted = True
                        promoted_slot = "trunk+compress" if rebuild_compress_ok else "trunk"
                        break
                    if (
                        gv.n_pairs > 0
                        and gv.status != "REJECT_EXCEPTION"
                        and gv.cand_vec.exception_rate == 0.0
                        and gv.cand_vec.stall_rate <= 0.20
                    ):
                        niches_updated.extend(
                            self.archive.maybe_insert_niches(
                                winner.bundle, gv.cand_vec, gv.cand_desc, generation=gen_idx
                            )
                        )
                    if gv.status != "REJECT_STALL":
                        break
                if not promoted:
                    self.archive.record_no_promotion(mode=sel_mode)
                niches_updated = list(dict.fromkeys(niches_updated))
        else:
            self.archive.record_no_promotion(mode=sel_mode)

        # Only run 0-token Tuner once structure is mature enough (avoid wasting CPU on broken loops).
        cur_tv = self.archive.trunk.vector
        tuner_ready = cur_tv.mean_depth >= float(self.cfg.tune_min_depth) and cur_tv.stall_rate <= 0.05
        if (
            self.cfg.tune_evals > 0
            and tuner_ready
            and (promoted or (self.cfg.tune_interval > 0 and gen_idx % self.cfg.tune_interval == 0))
        ):
            t_res = tune_bundle_params(
                self.archive.trunk.bundle,
                self.pool,
                dev_seeds,
                budget_evals=self.cfg.tune_evals,
                seed=10_000 + gen_idx,
            )
            t_promoted = False
            if t_res.improved:
                tv = run_adaptive_gate(
                    t_res.best_bundle,
                    self.archive.trunk.bundle,
                    self.pool,
                    seed_start=_gate_seed_start(gen_idx, offset=50_000),
                    mode="TUNE",
                    screen_n=self.cfg.screen_n,
                    confirm_n=self.cfg.confirm_n,
                    alpha=self.cfg.alpha,
                    inc_cache=self._inc_cache,
                )
                if tv.promoted:
                    self.archive.promote_trunk(
                        t_res.best_bundle, tv.cand_vec, tv.cand_desc, generation=gen_idx, mode="TUNE"
                    )
                    self._inc_cache.clear()
                    t_promoted = True
                    tuned = True
                    promoted = True
                    promoted_slot = "trunk+tune"
                    gate_verdict = tv
            if t_res.evals > 0:
                self.store.save_tuning(
                    tune_id=f"tune_g{gen_idx}_{self.archive.trunk.policy_hash[:6]}",
                    generation=gen_idx,
                    policy_hash=self.archive.trunk.policy_hash,
                    evals=t_res.evals,
                    base_dev_score=t_res.base_score,
                    best_dev_score=t_res.best_score,
                    best_params=t_res.best_params,
                    promoted=t_promoted,
                )

        materialize_bundle(self.archive.trunk.bundle, self.ws_dir)
        bench_d, bench_p90 = self._eval_bench(self.archive.trunk.bundle)
        if bench_d is not None:
            self._epoch_peak_depth = max(self._epoch_peak_depth, float(bench_d))
            self.archive.update_best_bench(
                self.archive.trunk.bundle,
                self.archive.trunk.vector,
                self.archive.trunk.descriptor,
                bench_depth=float(bench_d),
                generation=gen_idx,
            )

        if phase in ("BUILD", "REBUILD"):
            ep_idx = 1 if (phase == "BUILD" and gen_idx == 1) else self.store.next_epoch_idx()
            ep_vec = gate_verdict.cand_vec.to_dict() if gate_verdict else self.archive.trunk.vector.to_dict()
            ep_hash = (
                raw_branches[0].bundle.policy_hash
                if raw_branches and raw_branches[0].bundle is not None
                else self.archive.trunk.policy_hash
            )
            ep_sloc = (
                raw_branches[0].bundle.total_sloc
                if raw_branches and raw_branches[0].bundle is not None
                else self.archive.trunk.bundle.total_sloc
            )
            ep_acts = (
                _action_summary(gate_verdict.cand_episodes, top_k=8)
                if gate_verdict and gate_verdict.cand_episodes
                else _action_summary(base_eps, top_k=8)
            )
            self.store.save_epoch(
                epoch_idx=ep_idx,
                start_gen=self._epoch_start_gen if phase == "BUILD" else gen_idx,
                end_gen=gen_idx,
                mode=phase,
                policy_hash=ep_hash,
                total_sloc=ep_sloc,
                bench_depth=bench_d,
                peak_depth=self._epoch_peak_depth,
                vector=ep_vec,
                action_summary=ep_acts,
                retro_md=retro_md or sel_summary[:1000],
                promoted=promoted,
            )
            if promoted:
                self._epoch_start_gen = gen_idx
                self._epoch_peak_depth = float(bench_d) if bench_d is not None else 0.0

        self.store.save_generation(
            gen_idx=gen_idx,
            mode=sel_mode,
            parent_slot=sel_parent,
            parent_hash=trunk_entry.policy_hash,
            hypotheses=[h.to_dict() for h in hyps],
            selected_summary=sel_summary,
            promoted=promoted,
            promoted_slot=promoted_slot or (",".join(niches_updated) if niches_updated else ""),
            gate=gate_verdict.to_dict() if gate_verdict else {},
            vector=self.archive.trunk.vector.to_dict(),
            usage=self.usage.to_dict(),
            bench_depth=bench_d,
            bench_p90=bench_p90,
        )
        return GenResult(
            gen_idx=gen_idx,
            mode=sel_mode,
            parent_slot=sel_parent,
            promoted=promoted,
            niches_updated=niches_updated,
            trunk_depth=self.archive.trunk.vector.mean_depth,
            bench_depth=bench_d,
            gate=gate_verdict,
            tuned=tuned,
            elapsed_secs=time.monotonic() - t0,
            cost_usd=self.usage.cost_usd - u_before,
            branches_tested=len(scored_branches),
            hypotheses=[h.to_dict() for h in hyps],
        )

    def run_campaign(self, *, start_gen: int, generations: int) -> list[GenResult]:
        out: list[GenResult] = []
        consec_err = 0
        for g in range(int(start_gen), int(start_gen) + max(0, int(generations))):
            try:
                res = self.run_generation(g)
            except PermissionError:
                raise
            except Exception as exc:
                consec_err += 1
                _LOG.exception("Generation %d failed (%d consecutive)", g, consec_err)
                print(f"[OX g{g:03d}] ERROR ({type(exc).__name__}): {exc}")
                if consec_err >= 5:
                    raise RuntimeError(
                        f"Aborting campaign after {consec_err} consecutive generation failures."
                    ) from exc
                continue
            consec_err = 0
            out.append(res)
            gate_s = res.gate.reason if res.gate else "no-candidate"
            print(
                f"[OX g{g:03d}] {res.mode:7s} K={res.branches_tested} par={res.parent_slot:8s} "
                f"prom={res.promoted} tuned={res.tuned} niches={res.niches_updated} "
                f"trunk={res.trunk_depth:.2f} bench={res.bench_depth} "
                f"{res.elapsed_secs:.1f}s ${res.cost_usd:.4f} | {gate_s}"
            )
        return out
