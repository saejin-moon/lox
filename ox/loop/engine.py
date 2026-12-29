"""OX v3 Orchestrator Engine: BUILD -> ITERATE -> RETROSPECT & Clean-Slate REBUILD."""

from __future__ import annotations

import logging
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from ox.archive import ParetoArchive
from ox.diagnoser import build_diagnostic_packet
from ox.gate import GateVerdict, _one_sided_t_p, _stats_for_pairs, run_adaptive_gate
from ox.llm import UsageStats
from ox.loop.agents import (
    run_architect,
    run_clean_slate_build,
    run_implementer_branch,
    run_judge,
    run_retrospective,
)
from ox.loop.types import (
    BranchResult,
    GenResult,
    Hypothesis,
    OxConfig,
    _action_summary,
    _bench_seeds,
    _candidate_rank,
    _dev_seeds,
    _gate_seed_start,
)
from ox.pool import EvalPool
from ox.sandbox import materialize_bundle
from ox.store import OxStore
from ox.tools import OxTools
from ox.tuner import tune_bundle_params
from ox.types import (
    BehavioralDescriptor,
    EpisodeRecord,
    PolicyBundle,
    VectorScore,
)

_LOG = logging.getLogger(__name__)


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

    def _eval_bench(self, bundle: PolicyBundle) -> tuple[float | None, float | None]:
        seeds = _bench_seeds(self.cfg.bench_seeds_n)
        if not seeds:
            return None, None
        h = bundle.policy_hash
        if h not in self._bench_cache:
            eps, _ = self.pool.evaluate(
                bundle, seeds, cohort_id=f"bench_{h[:6]}", store_replay=False, max_steps=self.cfg.max_steps
            )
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
                retro_md = run_retrospective(
                    store=self.store,
                    archive=self.archive,
                    architect_llm=self.architect_llm,
                    gen_idx=gen_idx,
                    packet=packet,
                    base_eps=base_eps,
                )
            br = run_clean_slate_build(
                cfg=self.cfg,
                ws_dir=self.ws_dir,
                store=self.store,
                pool=self.pool,
                builder_llm=self.builder_llm,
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
            hyps = run_architect(
                cfg=self.cfg,
                store=self.store,
                archive=self.archive,
                architect_llm=self.architect_llm,
                gen_idx=gen_idx,
                packet=packet,
                tools=tools,
            )
            max_par = min(len(hyps), max(1, int(self.cfg.fan_out)))
            if max_par <= 1:
                for idx, h in enumerate(hyps, 1):
                    raw_branches.append(
                        run_implementer_branch(
                            cfg=self.cfg,
                            ws_dir=self.ws_dir,
                            store=self.store,
                            archive=self.archive,
                            pool=self.pool,
                            builder_llm=self.builder_llm,
                            gen_idx=gen_idx,
                            branch_idx=idx,
                            hyp=h,
                            packet=packet,
                            snaps_map=snaps_map,
                            active_eps=base_eps,
                            dev_seeds=dev_seeds,
                        )
                    )
            else:
                with ThreadPoolExecutor(max_workers=max_par) as ex:
                    futs = [
                        ex.submit(
                            run_implementer_branch,
                            cfg=self.cfg,
                            ws_dir=self.ws_dir,
                            store=self.store,
                            archive=self.archive,
                            pool=self.pool,
                            builder_llm=self.builder_llm,
                            gen_idx=gen_idx,
                            branch_idx=idx,
                            hyp=h,
                            packet=packet,
                            snaps_map=snaps_map,
                            active_eps=base_eps,
                            dev_seeds=dev_seeds,
                        )
                        for idx, h in enumerate(hyps, 1)
                    ]
                    for f in as_completed(futs):
                        raw_branches.append(f.result())
            raw_branches.sort(key=lambda b: b.branch_idx)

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
                decision, rationale = run_judge(
                    cfg=self.cfg,
                    archive=self.archive,
                    architect_llm=self.architect_llm,
                    gen_idx=gen_idx,
                    phase=phase,
                    winner=winner,
                    metrics=raw_m,
                )
                self.store.save_runs(raw_m.cand_episodes, cohort_id=f"gate_cand_g{gen_idx}", generation=gen_idx)
                self.store.save_runs(raw_m.inc_episodes, cohort_id=f"gate_inc_g{gen_idx}", generation=gen_idx)
                gate_verdict = GateVerdict(
                    promoted=decision == "promote",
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
                    rebuild_compress_ok = (
                        phase == "REBUILD"
                        and not gv.promoted
                        and gv.status not in ("REJECT_EXCEPTION", "REJECT_STALL", "REJECT_SCREEN")
                        and gv.cand_vec.exception_rate == 0.0
                        and gv.mean_delta >= -self.cfg.rebuild_margin
                        and winner.bundle.total_sloc <= int(trunk_entry.bundle.total_sloc * 0.80)
                        and trunk_entry.bundle.total_sloc >= 300
                    )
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

        cur_tv = self.archive.trunk.vector
        tuner_ready = cur_tv.mean_depth >= float(self.cfg.tune_min_depth) and cur_tv.stall_rate <= 0.08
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
                max_steps=self.cfg.dev_max_steps,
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
            cand_b = raw_branches[0].bundle if raw_branches else None
            if cand_b is None:
                ep_hash = "INVALID"
                ep_sloc = 0
                ep_bd: float | None = None
                ep_vec: dict[str, Any] = {}
                ep_acts = "(failed build)"
            else:
                ep_hash = cand_b.policy_hash
                ep_sloc = cand_b.total_sloc
                ep_bd = bench_d if promoted else None
                ep_vec = gate_verdict.cand_vec.to_dict() if gate_verdict else {}
                ep_acts = (
                    _action_summary(gate_verdict.cand_episodes, top_k=8)
                    if gate_verdict and gate_verdict.cand_episodes
                    else "(unscored)"
                )
            self.store.save_epoch(
                epoch_idx=ep_idx,
                start_gen=self._epoch_start_gen if phase == "BUILD" else gen_idx,
                end_gen=gen_idx,
                mode=phase,
                policy_hash=ep_hash,
                total_sloc=ep_sloc,
                bench_depth=ep_bd,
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
