"""OX v2 Orchestrator: 0-token Diagnoser -> Thin Architect -> Parallel Fan-Out -> Gate -> 0-token Tuner."""

from __future__ import annotations

import json
import logging
import shutil
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ox.archive import ParetoArchive
from ox.diagnoser import DiagnosticPacket, build_diagnostic_packet
from ox.gate import GateVerdict, run_adaptive_gate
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
    vec: VectorScore | None
    desc: BehavioralDescriptor | None
    notes: str
    turns: int


@dataclass(frozen=True)
class OxConfig:
    workspace_dir: str = "data/ox_workspace"
    db_path: str = "data/ox.duckdb"
    role: str = "val-hum-law-fem"
    workers: int = 6
    max_steps: int = 10_000
    dev_seeds_n: int = 32
    screen_n: int = 32
    confirm_n: int = 192
    bench_seeds_n: int = 128
    alpha: float = 0.10
    fan_out: int = 3
    architect_turns: int = 2
    builder_turns: int = 10
    tune_evals: int = 12
    tune_interval: int = 4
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
    # Prefer stall-safe candidates first so a 25%-stall branch never hides a 0%-stall winner.
    tier = 2 if (ok and stall_safe) else (1 if ok else 0)
    return ok, (tier, round(vec.mean_depth, 6), round(vec.mean_dungeons, 4), vec.mean_score)


class OxEngine:
    """OX v2 parallel hypothesis synthesis engine."""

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

    def _default_mode(self) -> str:
        if (
            self.archive.trunk.bundle.total_sloc > self.cfg.distill_sloc_trigger
            and self.archive.promotions_since_distill >= self.cfg.distill_interval
        ):
            return "DISTILL"
        if self.archive.gens_since_promotion >= 3:
            return "FEATURE"
        return "PATCH"

    def _run_architect(
        self,
        *,
        gen_idx: int,
        default_mode: str,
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
                f"Generation: {gen_idx} | Requested hypotheses K={k} | Suggested mode: `{default_mode}` | Top hazard: `{packet.top_hazard or 'none'}`",
                "### Behavioral MAP-Elites Archive\n" + self.archive.format_summary(),
                "### Verified Knowledge Base\n" + knowledge_md,
                "### Recent History\n" + history_md,
                ("### Failed Ideas Ledger (do not repeat unchanged)\n" + failed_md) if failed_md else "",
                packet.markdown,
                "### Current Trunk Workspace\n" + tools.describe_workspace(),
                f"Call `submit_hypotheses` with {k} orthogonal, falsifiable hypotheses (target different Options/mechanisms when possible).",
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
                            md = str(item.get("mode") or default_mode).upper()
                            if md not in ("PATCH", "FEATURE", "DISTILL"):
                                md = default_mode
                            ps = str(item.get("parent_slot") or "trunk")
                            tm = str(item.get("target_module") or "").strip()
                            snaps_raw = item.get("snapshot_ids") or []
                            sids = [str(s) for s in snaps_raw[:4]] if isinstance(snaps_raw, list) else []
                            br = str(item.get("brief") or f"Improve ({md}).")
                            hyps.append(Hypothesis(mode=md, parent_slot=ps, target_module=tm, snapshot_ids=sids, brief=br))
                    if hyps:
                        # Enforce MAP-Elites parent diversity: if K>=3 and every hypothesis
                        # targets trunk while distinct non-trunk niches exist, route the last
                        # branch to a rotating eligible niche (pure island evolution).
                        if len(hyps) >= 3 and all(h.parent_slot == "trunk" for h in hyps):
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
                mode=default_mode,
                parent_slot="trunk",
                target_module="",
                snapshot_ids=snap_ids,
                brief=f"Address top hazard ({packet.top_hazard or 'general progression'}) via a clean Option update.",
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
    ) -> BranchResult:
        parent = self.archive.choose_parent(hyp.parent_slot)
        b_dir = self.ws_dir.parent / f"{self.ws_dir.name}_g{gen_idx}_b{branch_idx}"
        if b_dir.exists():
            shutil.rmtree(b_dir, ignore_errors=True)
        materialize_bundle(parent.bundle, b_dir)
        tools = OxTools(b_dir, self.store, role=self.cfg.role, smoke_steps=self.cfg.smoke_steps, generation=gen_idx)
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
                    "### Verified Knowledge Base\n" + self.store.render_knowledge_md(limit=12),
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
                            "content": "Final turn: call `validate_workspace` now and fix/finalize your edit, then summarize.",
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
                    if nm not in ("write_file", "edit_file", "delete_file", "branch_from_snapshot") and key in seen_calls:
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
                return BranchResult(branch_idx, hyp, parent.slot_key, None, None, None, f"INVALID: {v_res.format()[:200]}", turns)
            cand_bundle = load_bundle_from_dir(b_dir)
            if cand_bundle.policy_hash == parent.policy_hash:
                return BranchResult(branch_idx, hyp, parent.slot_key, None, None, None, "unchanged from parent", turns)
            return BranchResult(branch_idx, hyp, parent.slot_key, cand_bundle, None, None, notes, turns)
        finally:
            if b_dir.exists():
                shutil.rmtree(b_dir, ignore_errors=True)

    def _eval_bench(self, bundle: PolicyBundle) -> tuple[float | None, float | None]:
        seeds = _bench_seeds(self.cfg.bench_seeds_n)
        if not seeds:
            return None, None
        h = bundle.policy_hash
        if h not in self._bench_cache:
            eps, _ = self.pool.evaluate(bundle, seeds, cohort_id=f"bench_{h[:6]}", store_replay=False)
            vec = VectorScore.from_episodes(eps, total_sloc=bundle.total_sloc)
            self._bench_cache[h] = (vec.mean_depth, vec.p90_depth)
        return self._bench_cache[h]

    def run_generation(self, gen_idx: int) -> GenResult:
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

        tools = OxTools(self.ws_dir, self.store, role=self.cfg.role, smoke_steps=self.cfg.smoke_steps, generation=gen_idx)
        tools.active_episodes = base_eps
        tools.active_snapshots = snaps_map

        default_mode = self._default_mode()
        hyps = self._run_architect(gen_idx=gen_idx, default_mode=default_mode, packet=packet, tools=tools)

        # Parallel Implementer Fan-Out across isolated branch workspaces.
        raw_branches: list[BranchResult] = []
        max_par = min(len(hyps), max(1, int(self.cfg.fan_out)))
        if max_par <= 1:
            for idx, h in enumerate(hyps, 1):
                raw_branches.append(
                    self._run_implementer_branch(
                        gen_idx=gen_idx, branch_idx=idx, hyp=h,
                        packet=packet, snaps_map=snaps_map, active_eps=base_eps,
                    )
                )
        else:
            with ThreadPoolExecutor(max_workers=max_par) as ex:
                futs = [
                    ex.submit(
                        self._run_implementer_branch,
                        gen_idx=gen_idx, branch_idx=idx, hyp=h,
                        packet=packet, snaps_map=snaps_map, active_eps=base_eps,
                    )
                    for idx, h in enumerate(hyps, 1)
                ]
                for f in as_completed(futs):
                    raw_branches.append(f.result())
        raw_branches.sort(key=lambda b: b.branch_idx)

        # Screen unique valid candidates on dev_seeds (zero duplicate policy_hash evals!).
        seen_hashes: set[str] = {trunk_entry.policy_hash}
        scored_branches: list[tuple[tuple[int, float, float, float], BranchResult, VectorScore, BehavioralDescriptor]] = []
        for br in raw_branches:
            if br.bundle is None or br.bundle.policy_hash in seen_hashes:
                continue
            seen_hashes.add(br.bundle.policy_hash)
            c_eps, _ = self.pool.evaluate(
                br.bundle, dev_seeds, cohort_id=f"dev_g{gen_idx}_b{br.branch_idx}", generation=gen_idx, store_replay=True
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
        sel_mode = hyps[0].mode if hyps else default_mode
        sel_parent = hyps[0].parent_slot if hyps else "trunk"
        sel_summary = "; ".join(f"B{b.branch_idx}:{b.notes[:90]}" for b in raw_branches)

        if scored_branches:
            # Try top candidate; if it rejects on stall, allow stepping-stone niche incubation
            # (never trunk!) and fall through to the next stall-safe candidate if any.
            for idx_s, (_best_r, winner, _w_vec, _w_desc) in enumerate(scored_branches):
                assert winner.bundle is not None
                gv = run_adaptive_gate(
                    winner.bundle,
                    trunk_entry.bundle,
                    self.pool,
                    seed_start=_gate_seed_start(gen_idx, offset=idx_s * 1_000),
                    mode=winner.hyp.mode,
                    screen_n=self.cfg.screen_n,
                    confirm_n=self.cfg.confirm_n,
                    alpha=self.cfg.alpha,
                    distill_min_cut=self.cfg.distill_min_cut,
                    distill_margin=self.cfg.distill_margin,
                    inc_cache=self._inc_cache,
                )
                if gv.n_pairs > 0:
                    self.store.save_runs(gv.cand_episodes, cohort_id=f"gate_cand_g{gen_idx}", generation=gen_idx)
                    self.store.save_runs(gv.inc_episodes, cohort_id=f"gate_inc_g{gen_idx}", generation=gen_idx)
                if gate_verdict is None or gv.promoted:
                    gate_verdict = gv
                    sel_mode = winner.hyp.mode
                    sel_parent = winner.parent_slot
                if gv.promoted:
                    niches_updated.extend(
                        self.archive.promote_trunk(
                            winner.bundle, gv.cand_vec, gv.cand_desc, generation=gen_idx, mode=sel_mode
                        )
                    )
                    self._inc_cache.clear()
                    promoted = True
                    promoted_slot = "trunk"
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

        # 0-token black-box PARAMS tuning pass only after promotion or every `tune_interval` gens.
        if (
            self.cfg.tune_evals > 0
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
                f"[OX g{g:03d}] {res.mode:7s} K={res.branches_tested} par={res.parent_slot:10s} "
                f"prom={res.promoted} tuned={res.tuned} niches={res.niches_updated} "
                f"trunk={res.trunk_depth:.2f} bench={res.bench_depth} "
                f"{res.elapsed_secs:.1f}s ${res.cost_usd:.4f} | {gate_s}"
            )
        return out
