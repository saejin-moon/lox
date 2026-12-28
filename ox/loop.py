"""Clean 2-role OX synthesis loop (Architect -> Builder -> Mechanical Gatekeeper)."""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ox.archive import ParetoArchive
from ox.autodiff import compute_autodiff
from ox.gate import GateVerdict, run_adaptive_gate
from ox.llm import (
    ReasoningOverflowError,
    UsageStats,
    normalize_assistant_message,
    parse_args,
)
from ox.pool import EvalPool
from ox.prompts import ARCHITECT_PROMPT, ARCHITECT_TOOLS, BUILDER_PROMPT, BUILDER_TOOLS
from ox.sandbox import load_bundle_from_dir, materialize_bundle, validate_workspace
from ox.store import OxStore
from ox.tools import OxTools
from ox.types import EpisodeRecord, PolicyBundle, VectorScore

_LOG = logging.getLogger(__name__)


@dataclass(frozen=True)
class Plan:
    mode: str
    parent_slot: str
    target_module: str
    brief: str


@dataclass(frozen=True)
class OxConfig:
    workspace_dir: str = "data/ox_workspace"
    db_path: str = "data/ox.duckdb"
    role: str = "val-hum-law-fem"
    workers: int = 6
    max_steps: int = 10_000
    dev_seeds_n: int = 48
    screen_n: int = 48
    confirm_n: int = 192
    bench_seeds_n: int = 128
    alpha: float = 0.10
    architect_turns: int = 8
    builder_turns: int = 12
    builder_iters: int = 3
    distill_interval: int = 6
    distill_sloc_trigger: int = 900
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
    elapsed_secs: float
    cost_usd: float


def _dev_seeds(gen_idx: int, n: int) -> list[int]:
    base = 200_000 + int(gen_idx) * 1_000
    return [base + i for i in range(max(1, int(n)))]


def _gate_seed_start(gen_idx: int, offset: int = 0) -> int:
    return 20_000_000 + int(gen_idx) * 100_000 + int(offset)


def _bench_seeds(n: int) -> list[int]:
    return [900_000 + i for i in range(max(0, int(n)))]


def _tail_windows(episodes: list[EpisodeRecord], tools: OxTools, *, max_w: int = 2, tail: int = 15) -> str:
    eligible = [e for e in episodes if e.action_bytes and e.steps > 0]
    if not eligible:
        return ""
    ordered = sorted(
        eligible,
        key=lambda e: (
            0 if e.terminal_reason in ("exception", "zero_turn_stall") else 1,
            float(e.depth),
            int(e.steps),
            int(e.seed),
        ),
    )
    picked: list[EpisodeRecord] = []
    seen_causes: set[tuple[str, str]] = set()
    for e in ordered:
        key = (e.terminal_reason, str((e.end_state or {}).get("death_cause") or ""))
        if picked and key in seen_causes:
            continue
        picked.append(e)
        seen_causes.add(key)
        if len(picked) >= max_w:
            break
    blocks: list[str] = []
    for e in picked:
        s1 = max(0, e.steps - 1)
        s0 = max(0, s1 - (tail - 1))
        w = tools.trace_window(e.run_id, s0, s1)
        if not w.startswith("Error:"):
            blocks.append(w[:3_200])
    return ("\n### Auto Failure Tail Windows\n" + "\n\n".join(blocks)) if blocks else ""


class OxEngine:
    """Self-contained autonomous synthesis orchestrator."""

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

    def _plan_mode(self) -> str:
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
        parent_eps: list[EpisodeRecord],
        tools: OxTools,
    ) -> Plan:
        autodiff_md = compute_autodiff(parent_eps, top_k=10)
        history_md = self.store.recent_history(limit=10)
        user_msg = "\n\n".join(
            [
                f"Generation: {gen_idx} | Suggested mode: `{default_mode}`",
                "### Pareto Archive\n" + self.archive.format_summary(),
                "### Recent History\n" + history_md,
                autodiff_md,
                "### Current Trunk Workspace\n" + tools.describe_workspace(),
                self.store.schema_markdown(),
                "Inspect traces or SQL if helpful, then call `submit_plan(mode, parent_slot, target_module, brief)`.",
            ]
        )
        msgs: list[dict[str, Any]] = [
            {"role": "system", "content": ARCHITECT_PROMPT},
            {"role": "user", "content": user_msg},
        ]
        max_turns = max(1, self.cfg.architect_turns)
        submit_only = [
            t for t in ARCHITECT_TOOLS if (t.get("function") or {}).get("name") == "submit_plan"
        ]
        for turn in range(max_turns):
            is_last = turn == max_turns - 1
            if is_last and turn > 0:
                msgs.append(
                    {
                        "role": "user",
                        "content": (
                            "Turn budget reached: call `submit_plan(mode, parent_slot, target_module, brief)` "
                            "now using the evidence already gathered."
                        ),
                    }
                )
            tools_for_turn = submit_only if is_last else ARCHITECT_TOOLS
            try:
                resp = self.architect_llm(msgs, tools_for_turn, "architect")
            except ReasoningOverflowError as exc:
                _LOG.warning("Architect reasoning overflow on turn %d: %s", turn + 1, exc)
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
                if nm == "submit_plan":
                    mode = str(args.get("mode") or default_mode).upper()
                    if mode not in ("PATCH", "FEATURE", "DISTILL"):
                        mode = default_mode
                    pslot = str(args.get("parent_slot") or "trunk")
                    tmod = str(args.get("target_module") or "").strip()
                    brief = str(args.get("brief") or f"Improve trunk ({mode}).")
                    return Plan(mode=mode, parent_slot=pslot, target_module=tmod, brief=brief)
                reply = tools.dispatch(nm, args)
                msgs.append({"role": "tool", "tool_call_id": tc.get("id", nm), "name": nm, "content": reply})

        return Plan(
            mode=default_mode,
            parent_slot="trunk",
            target_module="",
            brief=f"Default {default_mode} plan grounded in Auto-Diff report.",
        )

    def _run_builder_iter(
        self,
        *,
        plan: Plan,
        it: int,
        tools: OxTools,
        episodes: list[EpisodeRecord],
        ledger: list[str],
    ) -> tuple[int, str]:
        focus = {plan.target_module} if plan.target_module else None
        tails = _tail_windows(episodes, tools)
        user_parts = [
            f"### Plan ({plan.mode} | iter={it} | parent={plan.parent_slot} | module={plan.target_module or '-'})",
            plan.brief,
            "",
            tools.describe_workspace(focus_files=focus),
            compute_autodiff(episodes, top_k=8),
        ]
        if ledger:
            user_parts.append("### Prior Iterations\n" + "\n".join(ledger))
        if tails:
            user_parts.append(tails)
        msgs: list[dict[str, Any]] = [
            {"role": "system", "content": BUILDER_PROMPT},
            {"role": "user", "content": "\n\n".join(user_parts)},
        ]
        seen_calls: set[tuple[str, str]] = set()
        notes = ""
        turns_used = 0
        for turn in range(max(1, self.cfg.builder_turns)):
            turns_used += 1
            try:
                resp = self.builder_llm(msgs, BUILDER_TOOLS, f"builder_it{it}")
            except ReasoningOverflowError as exc:
                _LOG.warning("Builder reasoning overflow iter=%d turn=%d: %s", it, turn + 1, exc)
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
                if nm not in ("write_file", "edit_file", "delete_file") and key in seen_calls:
                    reply = f"Skipped duplicate `{nm}` call with identical args; reuse prior output."
                else:
                    reply = tools.dispatch(nm, args)
                    if nm in ("write_file", "edit_file", "delete_file"):
                        seen_calls.clear()
                    elif not reply.startswith("Error:"):
                        seen_calls.add(key)
                msgs.append({"role": "tool", "tool_call_id": tc.get("id", nm), "name": nm, "content": reply})
        return turns_used, notes

    def _eval_bench(self, bundle: PolicyBundle, gen_idx: int) -> tuple[float | None, float | None]:
        seeds = _bench_seeds(self.cfg.bench_seeds_n)
        if not seeds:
            return None, None
        h = bundle.policy_hash
        if h not in self._bench_cache:
            eps = self.pool.evaluate(bundle, seeds, cohort_id=f"bench_{h[:6]}", store_replay=False)
            vec = VectorScore.from_episodes(eps, total_sloc=bundle.total_sloc)
            self._bench_cache[h] = (vec.mean_depth, vec.p90_depth)
        return self._bench_cache[h]

    def run_generation(self, gen_idx: int) -> GenResult:
        t0 = time.monotonic()
        u_before = self.usage.cost_usd
        trunk_entry = self.archive.trunk
        materialize_bundle(trunk_entry.bundle, self.ws_dir)

        tools = OxTools(self.ws_dir, self.store, role=self.cfg.role, smoke_steps=self.cfg.smoke_steps)
        dev_seeds = _dev_seeds(gen_idx, self.cfg.dev_seeds_n)
        base_eps = self.pool.evaluate(
            trunk_entry.bundle, dev_seeds, cohort_id=f"base_g{gen_idx}", store_replay=True
        )
        self.store.save_runs(base_eps, cohort_id=f"base_g{gen_idx}", generation=gen_idx, store_replay=True)
        trunk_vec = VectorScore.from_episodes(base_eps, total_sloc=trunk_entry.bundle.total_sloc)
        if self.archive.trunk.vector.n_episodes == 0:
            self.archive.update_trunk_vector(trunk_vec)
        tools.active_episodes = base_eps

        default_mode = self._plan_mode()
        plan = self._run_architect(
            gen_idx=gen_idx, default_mode=default_mode, parent_eps=base_eps, tools=tools
        )

        # Materialize Architect's chosen parent slot cleanly (with quality floor built in)
        parent = self.archive.choose_parent(plan.parent_slot)
        materialize_bundle(parent.bundle, self.ws_dir)

        if parent.policy_hash != trunk_entry.policy_hash:
            parent_eps = self.pool.evaluate(
                parent.bundle, dev_seeds, cohort_id=f"parent_g{gen_idx}", store_replay=True
            )
            self.store.save_runs(
                parent_eps, cohort_id=f"parent_g{gen_idx}", generation=gen_idx, store_replay=True
            )
        else:
            parent_eps = base_eps

        best_bundle: PolicyBundle | None = None
        best_vec: VectorScore | None = None
        best_rank: tuple[int, float, float, float] = (-1, -1e9, -1e9, -1e9)
        seen_hashes: set[str] = {parent.policy_hash}
        ledger: list[str] = []
        tot_turns = 0
        last_notes = ""
        cur_eps = parent_eps
        tools.active_episodes = parent_eps
        effective_plan = Plan(
            mode=plan.mode,
            parent_slot=parent.slot_key,
            target_module=plan.target_module,
            brief=plan.brief,
        )

        for it in range(1, max(1, self.cfg.builder_iters) + 1):
            turns_i, notes_i = self._run_builder_iter(
                plan=effective_plan, it=it, tools=tools, episodes=cur_eps, ledger=ledger
            )
            tot_turns += turns_i
            if notes_i.strip():
                last_notes = notes_i

            v_res = validate_workspace(self.ws_dir, role=self.cfg.role, smoke_steps=self.cfg.smoke_steps)
            if not v_res.ok:
                ledger.append(f"iter {it}: VALIDATION FAILED: {v_res.format()[:240]}")
                continue

            cand_bundle = load_bundle_from_dir(self.ws_dir)
            if cand_bundle.policy_hash == parent.policy_hash:
                ledger.append(f"iter {it}: unchanged from parent")
                break
            if cand_bundle.policy_hash in seen_hashes:
                ledger.append(
                    f"iter {it}: unchanged (matches already-evaluated `{cand_bundle.policy_hash[:8]}`); skipping duplicate eval"
                )
                if notes_i.startswith("ReasoningOverflowError"):
                    break
                continue
            seen_hashes.add(cand_bundle.policy_hash)

            cand_eps = self.pool.evaluate(
                cand_bundle, dev_seeds, cohort_id=f"dev_g{gen_idx}_it{it}", store_replay=True
            )
            self.store.save_runs(cand_eps, cohort_id=f"dev_g{gen_idx}_it{it}", generation=gen_idx, store_replay=True)
            cand_vec = VectorScore.from_episodes(cand_eps, total_sloc=cand_bundle.total_sloc)
            cur_eps = cand_eps
            tools.active_episodes = cand_eps

            exc_line = ""
            if cand_vec.exception_rate > 0.0:
                ex0 = next((e for e in cand_eps if e.exception_msg), None)
                if ex0 is not None:
                    exc_line = f" | exc={ex0.exception_msg[:180]}"

            ledger.append(
                f"iter {it}: `{cand_bundle.policy_hash[:8]}` sloc={cand_vec.total_sloc} "
                f"depth={cand_vec.mean_depth:.2f} (base {trunk_vec.mean_depth:.2f}) "
                f"xp={cand_vec.mean_xp:.2f} stall={cand_vec.stall_rate:.1%} exc={cand_vec.exception_rate:.1%}{exc_line}"
            )

            if plan.mode == "DISTILL":
                meets_floor = cand_vec.mean_depth >= trunk_vec.mean_depth - self.cfg.distill_margin
                rank: tuple[int, float, float, float] = (
                    1 if (cand_vec.exception_rate == 0.0 and meets_floor) else 0,
                    -float(cand_vec.total_sloc),
                    round(cand_vec.mean_depth, 6),
                    cand_vec.mean_xp,
                )
                eligible = cand_vec.exception_rate == 0.0 and meets_floor
            else:
                rank = (
                    1 if cand_vec.exception_rate == 0.0 else 0,
                    round(cand_vec.mean_depth, 6),
                    cand_vec.mean_xp,
                    -float(cand_vec.total_sloc),
                )
                eligible = cand_vec.exception_rate == 0.0
            if eligible and rank > best_rank:
                best_rank = rank
                best_bundle = cand_bundle
                best_vec = cand_vec

        gate_verdict: GateVerdict | None = None
        promoted = False
        promoted_slot = ""
        niches_updated: list[str] = []

        if best_bundle is not None and best_vec is not None:
            gate_verdict = run_adaptive_gate(
                best_bundle,
                trunk_entry.bundle,
                self.pool,
                seed_start=_gate_seed_start(gen_idx),
                mode=plan.mode,
                screen_n=self.cfg.screen_n,
                confirm_n=self.cfg.confirm_n,
                alpha=self.cfg.alpha,
                distill_min_cut=self.cfg.distill_min_cut,
                distill_margin=self.cfg.distill_margin,
                inc_cache=self._inc_cache,
            )
            if gate_verdict.n_pairs > 0:
                self.store.save_runs(
                    gate_verdict.cand_episodes,
                    cohort_id=f"gate_cand_g{gen_idx}",
                    generation=gen_idx,
                    store_replay=False,
                )
                self.store.save_runs(
                    gate_verdict.inc_episodes,
                    cohort_id=f"gate_inc_g{gen_idx}",
                    generation=gen_idx,
                    store_replay=False,
                )
            if gate_verdict.promoted:
                niches_updated = self.archive.promote_trunk(
                    best_bundle, gate_verdict.cand_vec, generation=gen_idx, mode=plan.mode
                )
                self._inc_cache.clear()
                promoted = True
                promoted_slot = "trunk"
            else:
                if (
                    gate_verdict.n_pairs > 0
                    and gate_verdict.status not in ("REJECT_EXCEPTION", "REJECT_STALL")
                    and gate_verdict.cand_vec.exception_rate == 0.0
                ):
                    niches_updated = self.archive.maybe_insert_niches(
                        best_bundle, gate_verdict.cand_vec, generation=gen_idx
                    )
                self.archive.record_no_promotion(mode=plan.mode)
        else:
            self.archive.record_no_promotion(mode=plan.mode)

        materialize_bundle(self.archive.trunk.bundle, self.ws_dir)
        bench_d, bench_p90 = self._eval_bench(self.archive.trunk.bundle, gen_idx)
        self.store.save_generation(
            gen_idx=gen_idx,
            mode=plan.mode,
            parent_slot=parent.slot_key,
            parent_hash=parent.policy_hash,
            target_module=plan.target_module,
            brief=plan.brief,
            builder_turns=tot_turns,
            builder_notes=last_notes,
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
            mode=plan.mode,
            parent_slot=parent.slot_key,
            promoted=promoted,
            niches_updated=niches_updated,
            trunk_depth=self.archive.trunk.vector.mean_depth,
            bench_depth=bench_d,
            gate=gate_verdict,
            elapsed_secs=time.monotonic() - t0,
            cost_usd=self.usage.cost_usd - u_before,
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
                f"[OX g{g:03d}] {res.mode:7s} parent={res.parent_slot:16s} "
                f"prom={res.promoted} niches={res.niches_updated} "
                f"trunk={res.trunk_depth:.2f} bench={res.bench_depth} "
                f"{res.elapsed_secs:.1f}s ${res.cost_usd:.4f} | {gate_s}"
            )
        return out
