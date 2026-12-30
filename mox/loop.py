"""Dual-speed MOX orchestrator: Surprise -> Parallel PoE Experts -> Macros/Value -> CausalPlanner Gate."""

from __future__ import annotations

import hashlib
import logging
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from typing import Any

import numpy as np

from mox.bank import MoxLibrary
from mox.core import (
    CausalPlanner,
    CompiledExpert,
    CompiledMacro,
    ExpertReport,
    ReplayBuffer,
    compute_bank_surprise,
    evaluate_expert,
    load_expert,
    load_macro,
    load_value_fn,
)
from mox.critic import JaxValueCritic
from mox.env.protocol import BatchedEnvAdapter
from mox.synth import (
    EXPERT_SYSTEM_PROMPT,
    MACRO_SYSTEM_PROMPT,
    VALUE_SYSTEM_PROMPT,
    LLMAbortError,
    MoxUsage,
    build_surprise_clusters,
    extract_python_block,
    format_no_change_contrast,
)

_LOG = logging.getLogger(__name__)

_DEFAULT_VALUE_CODE = """\
def value(state: dict[str, float]) -> float:
    return 0.0
"""


@dataclass(frozen=True)
class MoxConfig:
    db_path: str = "data/mox.duckdb"
    env_name: str = "Craftax-Classic-Symbolic-v1"
    collect_envs: int = 64
    collect_steps: int = 200
    eval_envs: int = 32
    eval_max_steps: int = 400
    planner_horizon: int = 2
    planner_beam: int = 6
    curiosity_weight: float = 0.05
    experts_per_gen: int = 4
    macros_per_gen: int = 1
    epsilon_explore: float = 0.25
    replay_max: int = 120_000
    grade_limit: int = 2_500
    use_critic: bool = True
    critic_steps: int = 250


@dataclass(frozen=True)
class MoxGenResult:
    gen_idx: int
    n_experts: int
    n_macros: int
    accepted_experts: list[str]
    accepted_macros: list[str]
    mean_surprise: float
    mean_return: float
    mean_achievements: float
    max_achievements: int
    cost_usd: float
    elapsed_secs: float
    summary: str


class MoxEngine:
    """Domain-agnostic Causal Triad synthesis engine (Experts/Macros/Value + Generic Planner)."""

    def __init__(
        self,
        *,
        cfg: MoxConfig,
        adapter: BatchedEnvAdapter,
        library: MoxLibrary,
        llm: Any,
        usage: MoxUsage | None = None,
    ) -> None:
        self.cfg = cfg
        self.adapter = adapter
        self.library = library
        self.llm = llm
        self.usage = usage if usage is not None else MoxUsage()
        self.replay = ReplayBuffer(max_size=cfg.replay_max, state_dim=len(adapter.schema.scalar_fields))
        self.experts: dict[str, CompiledExpert] = {}
        self.macros: dict[str, CompiledMacro] = {}
        self.value_code: str = _DEFAULT_VALUE_CODE
        vfn, _ = load_value_fn(self.value_code)
        assert vfn is not None
        self.value_fn: Any = vfn
        self.best_score: tuple[float, float] = (-1.0, -1e9)
        self.last_eval: dict[str, Any] = {}
        self.current_gen: int = 0
        self._field_cooldown: dict[str, int] = {}
        self._field_fails: dict[str, int] = {}
        self._empirical_deltas: np.ndarray | None = None
        self._last_views: np.ndarray | None = None
        self._last_mobs: np.ndarray | None = None
        self._last_states: np.ndarray | None = None
        self.critic: JaxValueCritic | None = None
        self.critic_weight: float = 0.0
        self.last_critic_loss: float = 0.0
        self._load_existing()

    def _load_existing(self) -> None:
        fields = self.adapter.schema.scalar_fields
        for row in self.library.load_experts():
            exp, _ = load_expert(row["code"], valid_fields=fields)
            if exp is not None:
                self.experts[exp.name] = CompiledExpert(
                    name=exp.name,
                    claims=exp.claims,
                    code=exp.code,
                    predict_fn=exp.predict_fn,
                    heldout_mae=row["expert_mae"],
                    baseline_mae=row["baseline_mae"],
                    event_f1=row["event_f1"],
                )
        for row in self.library.load_macros():
            mac, _ = load_macro(row["code"])
            if mac is not None:
                self.macros[mac.name] = mac
        bv = self.library.load_best_value()
        if bv is not None:
            vfn, _ = load_value_fn(bv["code"])
            if vfn is not None:
                self.value_code = bv["code"]
                self.value_fn = vfn
                self.best_score = (float(bv["mean_achievements"]), float(bv["mean_return"]))

    def _active_value_fn(self) -> Any:
        base_fn = self.value_fn
        crit = self.critic
        cw = float(self.critic_weight)
        if crit is None or cw <= 0.0:
            return base_fn

        def _hybrid(state: dict[str, float]) -> float:
            return float(base_fn(state)) + cw * crit.predict_state(state)

        return _hybrid

    def _update_empirical_deltas(self) -> None:
        """Pure 0-token online effect estimator: mean(next_state - state | action) for uncovered fields."""
        n = len(self.replay)
        if n < 32:
            return
        n_act = self.adapter.schema.num_actions
        f_dim = len(self.adapter.schema.scalar_fields)
        emp = np.zeros((n_act, f_dim), dtype=np.float32)
        s = self.replay.states[:n]
        ns = self.replay.next_states[:n]
        a = self.replay.actions[:n]
        diff = ns - s
        for aid in range(n_act):
            m = a == aid
            cnt = int(m.sum())
            if cnt >= 8:
                mean_d = diff[m].mean(axis=0)
                # Zero out tiny drift noise so planner only follows meaningful effects.
                emp[aid] = np.where(np.abs(mean_d) >= 0.015, mean_d, 0.0)
        self._empirical_deltas = emp

    def _make_planner(self) -> CausalPlanner:
        return CausalPlanner(
            num_actions=self.adapter.schema.num_actions,
            fields=self.adapter.schema.scalar_fields,
            experts=list(self.experts.values()),
            value_fn=self._active_value_fn(),
            macros=list(self.macros.values()),
            empirical_deltas=self._empirical_deltas,
            horizon=self.cfg.planner_horizon,
            beam_width=self.cfg.planner_beam,
            curiosity_weight=self.cfg.curiosity_weight,
        )

    def _draft_expert_candidate(
        self,
        *,
        gen_idx: int,
        cluster_md: str,
        contrast_md: str,
        field_name: str,
        existing_for_field: CompiledExpert | None,
        existing_md: str,
        ho_s: np.ndarray,
        ho_ns: np.ndarray,
        ho_a: np.ndarray,
    ) -> tuple[CompiledExpert, ExpertReport] | None:
        """Synthesizes (or refines in-place) one PoE Expert candidate; thread-safe (no DB writes)."""
        fields = self.adapter.schema.scalar_fields
        refine_block = ""
        if existing_for_field is not None:
            refine_block = (
                f"### Existing Expert Claiming `{field_name}` — REFINE IN PLACE (keep EXPERT_NAME=`{existing_for_field.name}`)\n"
                f"Current held-out MAE={existing_for_field.heldout_mae:.4f} (baseline={existing_for_field.baseline_mae:.4f}), "
                f"F1={existing_for_field.event_f1:.2f}\n"
                f"```python\n{existing_for_field.code}\n```"
            )
        user_msg = "\n\n".join(
            p
            for p in [
                self.adapter.schema.to_markdown(),
                f"Existing PoE Experts: {existing_md}",
                refine_block,
                cluster_md,
                contrast_md,
                f"Write ONE tiny, accurate PoE Expert covering `{field_name}` (cover ALL relevant actions shown, not just one).",
            ]
            if p
        )
        last_err = ""
        for attempt in range(2):
            prompt = user_msg if attempt == 0 else f"{user_msg}\n\n### Repair attempt (previous failed)\n{last_err}"
            try:
                raw = self.llm(EXPERT_SYSTEM_PROMPT, prompt, "expert")
            except LLMAbortError as exc:
                _LOG.warning("g%d expert LLM aborted: %s", gen_idx, exc)
                return None
            code = extract_python_block(raw)
            exp, errs = load_expert(code, valid_fields=fields)
            if exp is None:
                last_err = "\n".join(errs)
                continue
            rep = evaluate_expert(exp, states=ho_s, next_states=ho_ns, actions=ho_a, fields=fields)
            if not rep.ok:
                last_err = rep.error_msg
                continue
            prev_gain = (
                (existing_for_field.baseline_mae - existing_for_field.heldout_mae)
                if existing_for_field is not None
                else 0.0
            )
            # Strictly require positive held-out MAE gain AND beat any prior expert for this exact name/field!
            if rep.mae_gain > 1e-5 and (existing_for_field is None or rep.mae_gain > prev_gain + 1e-5):
                return exp, rep
            last_err = (
                f"Did not improve held-out MAE (gain={rep.mae_gain:+.4f}, target>{prev_gain:.4f}):\n"
                f"{rep.to_markdown()}\nTop misses: {rep.top_misses[:4]}"
            )
        return None

    def _synthesize_macro(self, *, gen_idx: int) -> CompiledMacro | None:
        if self._last_states is None or self._last_views is None or self._last_mobs is None:
            return None
        existing = ", ".join(f"`{m.name}`" for m in self.macros.values()) or "(none yet)"
        exp_md = ", ".join(f"`{e.name}`({list(e.claims)})" for e in self.experts.values()) or "(none yet)"
        ach_md = ""
        if self.last_eval.get("achievement_rates"):
            ar = self.last_eval["achievement_rates"]
            zero = [k for k, v in ar.items() if v <= 0.0][:12]
            done = [f"{k}:{v:.0%}" for k, v in sorted(ar.items(), key=lambda kv: -kv[1]) if v > 0.0][:8]
            ach_md = f"Unlocked: {', '.join(done) or '(none)'} | Zero yet: {', '.join(zero)}"
        user_msg = "\n\n".join(
            p
            for p in [
                self.adapter.schema.to_markdown(),
                f"Existing Macros: {existing}",
                f"Verified PoE Experts: {exp_md}",
                ach_md,
                "Write ONE clean, reusable Macro-Action (`MACRO_NAME`, `can_run(obs, view, mobs)`, `step(obs, view, mobs) -> int`) "
                "that navigates toward or executes a useful interaction using the local `(H, W)` view & `obs` dict.",
            ]
            if p
        )
        try:
            raw = self.llm(MACRO_SYSTEM_PROMPT, user_msg, "macro")
        except LLMAbortError as exc:
            _LOG.warning("g%d macro LLM aborted: %s", gen_idx, exc)
            return None
        mac, errs = load_macro(extract_python_block(raw))
        if mac is None:
            _LOG.warning("g%d invalid macro: %s", gen_idx, errs)
            return None
        # Smoke-verify on up to 2,048 real states/views (0 exceptions, valid action IDs, fires at least once!)
        fields = self.adapter.schema.scalar_fields
        n_chk = min(2048, int(self._last_states.shape[0]))
        n_act = self.adapter.schema.num_actions
        fired = 0
        for i in range(n_chk):
            sd = {fields[j]: float(self._last_states[i, j]) for j in range(len(fields))}
            try:
                if bool(mac.can_run_fn(sd, self._last_views[i], self._last_mobs[i])):
                    a = int(mac.step_fn(sd, self._last_views[i], self._last_mobs[i]))
                    if not (0 <= a < n_act):
                        _LOG.warning("g%d macro `%s` returned invalid action %d", gen_idx, mac.name, a)
                        return None
                    fired += 1
            except Exception as exc:
                _LOG.warning("g%d macro `%s` raised during smoke: %s", gen_idx, mac.name, exc)
                return None
        if fired == 0:
            _LOG.warning("g%d macro `%s` never fired across %d states", gen_idx, mac.name, n_chk)
            return None
        self.macros[mac.name] = mac
        self.library.save_macro(name=mac.name, code=mac.code, generation=gen_idx)
        return mac

    def _synthesize_value(self, *, gen_idx: int) -> tuple[bool, dict[str, Any] | None]:
        schema_md = self.adapter.schema.to_markdown()
        exp_md = "\n".join(
            f"- `{e.name}` claims={list(e.claims)} MAE={e.heldout_mae:.4f} F1={e.event_f1:.2f}"
            for e in self.experts.values()
        ) or "(none yet)"
        mac_md = ", ".join(f"`{m.name}`" for m in self.macros.values()) or "(none yet)"
        ach_md = ""
        if self.last_eval.get("achievement_rates"):
            ar = self.last_eval["achievement_rates"]
            ach_md = "### Current Achievement Rates\n" + ", ".join(
                f"{k}:{v:.1%}" for k, v in sorted(ar.items(), key=lambda kv: -kv[1])[:16]
            )
        user_msg = "\n\n".join(
            p
            for p in [
                schema_md,
                f"### Verified PoE Experts\n{exp_md}",
                f"### Active Macros\n{mac_md}",
                ach_md,
                f"### Current Best Value Function\n```python\n{self.value_code}\n```",
                "Write an improved `value(state: dict[str, float]) -> float` aligned with what our PoE Experts predict and long-horizon achievement progression.",
            ]
            if p
        )
        try:
            raw = self.llm(VALUE_SYSTEM_PROMPT, user_msg, "value")
        except LLMAbortError as exc:
            _LOG.warning("g%d value LLM aborted: %s", gen_idx, exc)
            return False, None
        code = extract_python_block(raw)
        vfn, errs = load_value_fn(code)
        if vfn is None:
            _LOG.warning("g%d invalid value fn: %s", gen_idx, errs)
            return False, None

        old_code, old_fn = self.value_code, self.value_fn
        self.value_code, self.value_fn = code, vfn
        planner = self._make_planner()
        ev = self.adapter.evaluate_policy(
            step_fn=planner.step_batch,
            num_envs=self.cfg.eval_envs,
            max_steps=self.cfg.eval_max_steps,
            seed=900_000 + gen_idx,
        )
        cand_score = (float(ev["mean_achievements"]), float(ev["mean_return"]))
        is_best = cand_score > (self.best_score[0] + 1e-6, self.best_score[1] + 1e-6) or self.best_score[0] < 0.0
        vid = hashlib.blake2b(code.encode("utf-8"), digest_size=6).hexdigest()
        self.library.save_value(
            value_id=vid,
            code=code,
            mean_return=float(ev["mean_return"]),
            mean_achievements=float(ev["mean_achievements"]),
            max_achievements=int(ev["max_achievements"]),
            is_best=is_best,
            generation=gen_idx,
        )
        if is_best:
            self.best_score = cand_score
            self.last_eval = ev
            return True, ev
        self.value_code, self.value_fn = old_code, old_fn
        return False, ev

    def run_generation(self, gen_idx: int) -> MoxGenResult:
        self.current_gen = int(gen_idx)
        t0 = time.monotonic()
        cost0 = self.usage.cost_usd
        fields = self.adapter.schema.scalar_fields

        # 1. Collect transitions (pure random on cold start, else ε-greedy CausalPlanner)
        if len(self.replay) < self.cfg.collect_envs * 10 or not self.experts:
            batch = self.adapter.collect_transitions(
                num_envs=self.cfg.collect_envs,
                num_steps=self.cfg.collect_steps,
                seed=100_000 + gen_idx * 97,
            )
        else:
            planner = self._make_planner()
            rng = np.random.default_rng(100_000 + gen_idx * 97)
            n_act = self.adapter.schema.num_actions
            eps = float(self.cfg.epsilon_explore)

            def _eps_step(s: np.ndarray, v: np.ndarray, m: np.ndarray) -> np.ndarray:
                acts = planner.step_batch(s, v, m)
                rand_mask = rng.random(len(acts)) < eps
                if rand_mask.any():
                    acts[rand_mask] = rng.integers(0, n_act, size=int(rand_mask.sum()), dtype=np.int32)
                return acts

            batch = self.adapter.collect_transitions(
                num_envs=self.cfg.collect_envs,
                num_steps=max(40, self.cfg.collect_steps // 2),
                seed=100_000 + gen_idx * 97,
                action_fn=_eps_step,
            )
        self.replay.add(batch)
        self._update_empirical_deltas()
        if batch.views is not None and batch.mobs is not None:
            n_keep = min(2048, int(batch.states.shape[0]))
            self._last_states = batch.states[:n_keep]
            self._last_views = batch.views[:n_keep]
            self._last_mobs = batch.mobs[:n_keep]

        # 2. Disjoint train/holdout split & bank surprise measurement
        tr_idx, ho_idx = self.replay.split_indices(seed=gen_idx)
        tr_bal = self.replay.event_balanced_indices(tr_idx, limit=self.cfg.grade_limit, seed=gen_idx)
        ho_bal = self.replay.event_balanced_indices(ho_idx, limit=self.cfg.grade_limit, seed=gen_idx + 1)
        tr_s, tr_ns, tr_a, tr_r = self.replay.slice(tr_bal)
        ho_s, ho_ns, ho_a, _ho_r = self.replay.slice(ho_bal)

        surp, _pf_mae = compute_bank_surprise(
            list(self.experts.values()),
            states=ho_s,
            next_states=ho_ns,
            actions=ho_a,
            fields=fields,
        )
        mean_surp = float(surp.mean()) if len(surp) else 0.0

        # 3. Parallel PoE Expert synthesis across diverse uncovered/reward-aware clusters (refine in-place per field!)
        skip_f = {fn for fn, exp_g in self._field_cooldown.items() if gen_idx < exp_g}
        covered_f = {c for e in self.experts.values() for c in e.claims}
        uncovered_f = {f for f in fields if f not in covered_f}
        k_exp = max(1, int(self.cfg.experts_per_gen))
        clusters = build_surprise_clusters(
            states=tr_s,
            next_states=tr_ns,
            actions=tr_a,
            rewards=tr_r,
            schema=self.adapter.schema,
            top_k=k_exp,
            examples_per_cluster=5,
            skip_fields=skip_f,
            uncovered_fields=uncovered_f,
            prefer_one_per_field=True,
        )
        existing_md = (
            ", ".join(f"`{e.name}`(claims={list(e.claims)}, F1={e.event_f1:.2f})" for e in self.experts.values())
            or "(none yet)"
        )
        drafts: list[tuple[str, CompiledExpert, ExpertReport]] = []
        tasks: list[tuple[str, str, str, CompiledExpert | None]] = []
        for cl in clusters[:k_exp]:
            contrast_md = format_no_change_contrast(
                states=tr_s,
                next_states=tr_ns,
                actions=tr_a,
                schema=self.adapter.schema,
                field_name=cl.field_name,
                action_id=cl.action_id,
            )
            ex_match = next((e for e in self.experts.values() if cl.field_name in e.claims and len(e.claims) <= 3), None)
            tasks.append((cl.field_name, cl.to_markdown(), contrast_md, ex_match))
            self._field_cooldown[cl.field_name] = gen_idx + 2

        if len(tasks) == 1:
            fn, cmd, ctd, exm = tasks[0]
            r = self._draft_expert_candidate(
                gen_idx=gen_idx, cluster_md=cmd, contrast_md=ctd, field_name=fn,
                existing_for_field=exm, existing_md=existing_md, ho_s=ho_s, ho_ns=ho_ns, ho_a=ho_a,
            )
            if r is not None:
                drafts.append((fn, r[0], r[1]))
        elif tasks:
            with ThreadPoolExecutor(max_workers=len(tasks)) as pool_ex:
                futs = {
                    pool_ex.submit(
                        self._draft_expert_candidate,
                        gen_idx=gen_idx, cluster_md=cmd, contrast_md=ctd, field_name=fn,
                        existing_for_field=exm, existing_md=existing_md, ho_s=ho_s, ho_ns=ho_ns, ho_a=ho_a,
                    ): fn
                    for fn, cmd, ctd, exm in tasks
                }
                for fut in as_completed(futs):
                    r = fut.result()
                    if r is not None:
                        drafts.append((futs[fut], r[0], r[1]))

        accepted: list[str] = []
        accepted_fields: set[str] = set()
        for _fn, exp, rep in drafts:
            accepted_fields.add(_fn)
            self._field_fails[_fn] = 0
            self.experts[exp.name] = CompiledExpert(
                name=exp.name,
                claims=exp.claims,
                code=exp.code,
                predict_fn=exp.predict_fn,
                heldout_mae=rep.expert_mae,
                baseline_mae=rep.baseline_mae,
                event_f1=rep.nonzero_f1,
            )
            self.library.save_expert(
                name=exp.name,
                claims=exp.claims,
                code=exp.code,
                baseline_mae=rep.baseline_mae,
                expert_mae=rep.expert_mae,
                mae_gain=rep.mae_gain,
                event_f1=rep.nonzero_f1,
                generation=gen_idx,
            )
            accepted.append(f"{exp.name}(+{rep.mae_gain:.3f},F1={rep.nonzero_f1:.2f})")
        # Exponential cooldown on repeatedly failing/unobservable fields (2 -> 4 -> 8 gens).
        for fn, _cmd, _ctd, _exm in tasks:
            if fn not in accepted_fields:
                nf = self._field_fails.get(fn, 0) + 1
                self._field_fails[fn] = nf
                self._field_cooldown[fn] = gen_idx + min(8, 2 ** nf)

        # 4. Synthesize Macro-Action (optional per gen)
        accepted_macros: list[str] = []
        for _ in range(max(0, int(self.cfg.macros_per_gen))):
            mac = self._synthesize_macro(gen_idx=gen_idx)
            if mac is not None:
                accepted_macros.append(mac.name)

        # 5. Synthesize / refine Value function and evaluate CausalPlanner on unseen seeds
        val_improved = False
        ev: dict[str, Any] = self.last_eval
        if self.experts:
            val_improved, cand_ev = self._synthesize_value(gen_idx=gen_idx)
            if cand_ev is not None and (val_improved or not ev):
                ev = cand_ev

        # 5b. Phase 2: Train tiny JAX MLP Critic V_theta(s) on ReplayBuffer & test hybrid value on unseen seeds!
        critic_tag = ""
        if self.cfg.use_critic and self.experts and len(self.replay) >= 512:
            if self.critic is None:
                self.critic = JaxValueCritic(fields=fields, seed=gen_idx)
            c_idx = np.arange(len(self.replay), dtype=np.int32)
            cm = self.critic.fit(
                states=self.replay.states[c_idx],
                next_states=self.replay.next_states[c_idx],
                rewards=self.replay.rewards[c_idx],
                dones=self.replay.dones[c_idx],
                steps=int(self.cfg.critic_steps),
                seed=gen_idx,
            )
            self.last_critic_loss = cm.end_loss
            prev_cw = self.critic_weight
            self.critic_weight = 0.5
            h_planner = self._make_planner()
            h_ev = self.adapter.evaluate_policy(
                step_fn=h_planner.step_batch,
                num_envs=self.cfg.eval_envs,
                max_steps=self.cfg.eval_max_steps,
                seed=900_000 + gen_idx,
            )
            h_score = (float(h_ev["mean_achievements"]), float(h_ev["mean_return"]))
            if h_score > (self.best_score[0] + 1e-6, self.best_score[1] + 1e-6):
                self.best_score = h_score
                self.last_eval = h_ev
                ev = h_ev
                val_improved = True
                critic_tag = f" critic_prom(loss={cm.end_loss:.4f})"
            else:
                self.critic_weight = prev_cw
                critic_tag = f" critic(loss={cm.end_loss:.4f},kept={prev_cw:.1f})"

        mean_ret = float(ev.get("mean_return", 0.0)) if ev else 0.0
        mean_ach = float(ev.get("mean_achievements", 0.0)) if ev else 0.0
        max_ach = int(ev.get("max_achievements", 0)) if ev else 0
        elapsed = time.monotonic() - t0
        cost = self.usage.cost_usd - cost0
        ach_tag = ""
        if ev and ev.get("achievement_rates"):
            top_a = [
                f"{k}:{v:.0%}"
                for k, v in sorted(ev["achievement_rates"].items(), key=lambda kv: -kv[1])
                if v > 0.0
            ][:6]
            if top_a:
                ach_tag = f" top=[{','.join(top_a)}]"
        summary = (
            f"exp+={accepted or ['none']} mac+={accepted_macros or ['none']} val_prom={val_improved}{critic_tag} "
            f"surp={mean_surp:.3f} ach={mean_ach:.2f}(max={max_ach}) ret={mean_ret:.2f}{ach_tag}"
        )
        self.library.save_generation(
            gen_idx=gen_idx,
            phase="TRIAD",
            summary=summary,
            n_experts=len(self.experts),
            n_macros=len(self.macros),
            mean_surprise=mean_surp,
            mean_return=mean_ret,
            mean_achievements=mean_ach,
            max_achievements=max_ach,
            cost_usd=cost,
            elapsed_secs=elapsed,
        )
        return MoxGenResult(
            gen_idx=gen_idx,
            n_experts=len(self.experts),
            n_macros=len(self.macros),
            accepted_experts=accepted,
            accepted_macros=accepted_macros,
            mean_surprise=mean_surp,
            mean_return=mean_ret,
            mean_achievements=mean_ach,
            max_achievements=max_ach,
            cost_usd=cost,
            elapsed_secs=elapsed,
            summary=summary,
        )
