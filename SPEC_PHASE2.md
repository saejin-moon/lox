# LOX Synthesis Control Plane, Verification & Compiler — Phase 2 Specification

- **Compatibility Mode:** `preserve-public-api`
- **Status:** Stage 0B Extracted & Hostile-Critic Audited (Ready for Human Ratification & `.spec-lock-phase2.json`)
- **Scope:** Rescue, modularize, optimize, and overnight-harden the 6 core LOX control-plane/execution modules (`orchestrator.py`, `evalue_gate.py`, `roles.py`, `pool.py`, `validate.py`, `compiler.py`) behind exact `preserve-public-api` facades while preserving 100% caller compatibility across `lox/`, `scripts/`, and `tests/`, and leaving Phase 1's locked `SPEC.md`, `.spec-lock.json`, `lox/env/contracts.py`, and `lox/env/*.pyi` untouched.

---

## 1. Contract Files & Target Module Boundaries

### 1.1 Locked Phase 2 Specification & Interface Files
- [SPEC_PHASE2.md](file:///home/moose/git/lox/SPEC_PHASE2.md) — behavioral specification, legacy hazards, 6 performance optimizations, verification floor, overnight-safety guards, and quantitative invariants.
- [lox/engine/phase2_contracts.py](file:///home/moose/git/lox/lox/engine/phase2_contracts.py) — typed domain contracts, single-source constants, error taxonomy (`LoxPhase2Error` hierarchy), structured verification/budget dataclasses, and cross-module protocols (zero implementation bodies).
- Public boundary declaration stubs (enforcing stub-to-implementation parity via `pyright`):
  - [lox/engine/orchestrator.pyi](file:///home/moose/git/lox/lox/engine/orchestrator.pyi)
  - [lox/engine/evalue_gate.pyi](file:///home/moose/git/lox/lox/engine/evalue_gate.pyi)
  - [lox/author/roles.pyi](file:///home/moose/git/lox/lox/author/roles.pyi)
  - [lox/runner/pool.pyi](file:///home/moose/git/lox/lox/runner/pool.pyi)
  - [lox/lang/validate.pyi](file:///home/moose/git/lox/lox/lang/validate.pyi)
  - [lox/lang/compiler.pyi](file:///home/moose/git/lox/lox/lang/compiler.pyi)

### 1.2 Recommended Stage 2 Internal Decomposition (Unlocked Implementation Layout)
Stage 2 decomposes the monolithic legacy `orchestrator.py` (1,562 LOC, 1,278-line `_run_generation_impl`) and `roles.py` (2,033 LOC) into clean, focused private submodules behind the 6 public `.py` facades:

| Public Facade (Locked `.pyi`) | Recommended Internal Submodules (Stage 2 Owned) | Responsibility |
|---|---|---|
| `lox/engine/orchestrator.py` | `_inner_loop.py`, `_verification.py`, `_benchmark.py`, `_campaign.py` | `Orchestrator`, `OrchestratorConfig`, `GenerationSummary`, 2-tier inner loop, blind split + locked regression floor + CF stress probes, frozen benchmark runner, overnight `run_campaign` fault/budget guard |
| `lox/engine/evalue_gate.py` | `_stats.py` (optional) | `BettingEProcess`, `PolicySnapshot`, `EValueVerdict`, `evaluate_eprocess_deltas`, `evaluate_group_sequential_t`, `run_sequential_evalue_gate` with incumbent cache & single-barrier mixed-policy batching |
| `lox/author/roles.py` | `_contracts.py`, `_telemetry_fmt.py`, `_tool_dispatch.py` | Sandboxed `evaluate_contract` compiler/runner, cohort formatters, `UsageLedger`, `ProactiveStrategist`, `DiagnosticianCoderSession`, anomaly-gated `ExecutionAuditor`, `filter_by_execution_witness` |
| `lox/runner/pool.py` | — | `PersistentEvalPool`, `run_single_episode`, `compute_adaptive_step_budget`, `evaluate_batch` mixed-policy single-barrier dispatch, worker-side replay compression, `trace_calls` flag |
| `lox/lang/validate.py` | `_ast_checks.py` (optional) | `ValidationResult`, pure in-process `validate_file_fast`, `check_workspace_modularity`, persistent-cache `_run_ruff_check`, persistent reusable smoke `NetHackHarness` in `validate_workspace` |
| `lox/lang/compiler.py` | `_sandbox_proxies.py` | `CompiledPolicy`, `PolicyRunner`, `compile_policy_package`, `compile_policy_and_macros`, `trace_calls` AST toggle, `prewarm_numpy_internals`, `reseed_episode_rng`, `make_analysis_builtins` |

### 1.3 Preserved Public & Compatibility Symbols
All existing callers across `lox/`, `scripts/`, and `tests/` rely on exact import paths and parameter signatures:
- **`lox.engine.orchestrator`**: `Orchestrator` (preserving `_select_mode_and_track` called by `tests/integration/test_roles_and_orchestrator.py`), `OrchestratorConfig`, `GenerationSummary`, `dev_seeds`, `benchmark_seeds`, `unseen_seeds`, `materialize_policy`, `select_top_checkpoints`, plus Phase 2 `split_diag_and_blind_seeds`.
- **`lox.engine.evalue_gate`**: `BettingEProcess`, `EValueVerdict`, `GateMethod`, `GateMode`, `GateStatus`, `PolicySnapshot`, `bounded_branch_survival_score`, `evaluate_eprocess_deltas`, `evaluate_group_sequential_t`, `paired_progress_delta`, `run_sequential_evalue_gate` (preserving strict absence of `checkpoint`/`ckpt`/`reference`/`frontier` parameter names).
- **`lox.author.roles`**: `AuditFinding`, `ContractScore`, `ContractValidationError`, `DEFAULT_CAPABILITY_CONTRACT_CODE`, `DEFAULT_PURIFY_CONTRACT_CODE`, `DiagnosticianCoderSession`, `EditSummary`, `ExecutionAuditor`, `ExtraToolHandler`, `GenerationContract`, `InnerCheckpoint`, `LLMCallable`, `LLMConfig`, `ProactiveStrategist`, `UsageLedger`, `execute_contract`, `filter_by_execution_witness`, `validate_contract_callable`, `wrap_llm_with_usage`.
- **`lox.runner.pool`**: `PersistentEvalPool`, `run_single_episode`, `compute_adaptive_step_budget` (imported directly by `tests/integration/test_env_and_runner_regressions.py`), plus new `PersistentEvalPool.evaluate_batch`.
- **`lox.lang.validate`**: `ValidationResult`, `validate_file_fast`, `validate_workspace`, `_run_ruff_check` (imported directly by `lox/author/workspace_tools.py`), plus `check_workspace_modularity` and `close_smoke_harness_cache`.
- **`lox.lang.compiler`**: `CompiledPolicy`, `PolicyRunner`, `SAFE_BUILTINS`, `_SAFE_STDLIB_MODULES` (imported by `lox/author/workspace_tools.py` and `lox/author/roles.py`), `compile_policy_and_macros`, `compile_policy_package`, `make_analysis_builtins`, `prewarm_numpy_internals`, `reseed_episode_rng`.

---

## 2. Legacy Hazards Catalog (Extracted from `legacy_ref_phase2/`)

1. **Monolithic God Functions & Coupled Responsibilities (`orchestrator.py`, `roles.py`)**:
   - `Orchestrator._run_generation_impl` spanned lines 490–1551 (~1,062 lines in a single method; 1,562 LOC total), interleaving baseline rollouts, frontier surface setup, Strategist invocation, inner coder-auditor loop, duplicate-hash caching, DuckDB persistence, outer gate finalist loop, hot-replica updates, and frozen benchmark evaluation.
   - `lox/author/roles.py` spanned 2,033 LOC mixing AST contract sandboxing, telemetry markdown/table formatting, tool dispatch, `UsageLedger`, and all three LLM agent loops.
2. **Redundant Incumbent Re-Evaluation & Double Pool Barrier (`evalue_gate.py`, `orchestrator.py`)**:
   - `orchestrator.py` passed `start_offset=f_idx * 10_000` per finalist (`f0`, `f1`, ...), forcing disjoint seed streams across finalists of the same generation and preventing reuse of `incumbent` rollouts across finalists or across stalled generations where `cold_trunk` did not change.
   - `run_sequential_evalue_gate` invoked `harness_pool.evaluate(incumbent, ...)` and `harness_pool.evaluate(candidate, ...)` sequentially on every mini-batch, paying **2 multiprocessing straggler barriers per batch** instead of 1.
3. **Unconditional `trace_calls` Instrumentation Overhead (`compiler.py`, `pool.py`)**:
   - `CompiledPolicy` unconditionally wrapped every policy and skill function in `try: ... finally: _lox_tracer.exit_fn(...)` with `enter_fn`, `on_return`, and `on_yield` pushes on every turn, even on `outer_gate`, `frozen_benchmark`, and non-diagnostic verification runs that never read `fn_call_counts` or `active_fn`.
4. **Slow Synchronous Validation Overhead (`validate.py`)**:
   - `validate_file_fast` spawned a `ruff --no-cache` subprocess on every single `edit_file` / `write_file` call instead of staying pure in-process.
   - `validate_workspace` passed `--no-cache` to `ruff` and constructed/destroyed a fresh `NetHackHarness` C instance on every single workspace validation.
5. **Single-Fidelity Inner Loop & Full Replay Blob Storage (`orchestrator.py`, `pool.py`)**:
   - Every inner iteration unconditionally evaluated all `dev_seeds_n` seeds with `store_replay_bytes=True` and persisted uncompressed-in-IPC blobs into `RunStore` even on failing/exception/Tier-1 iterations.
   - `run_single_episode` sent raw uncompressed `action_bytes` and `step_byte_offsets` over multiprocessing IPC pipes before `RunStore.save_cohort` compressed them.
6. **Redundant Clean-Pass `ExecutionAuditor` LLM Call (`orchestrator.py`, `roles.py`)**:
   - `orchestrator.py` called `self.auditor.audit(...)` on every clean contract pass (`c_score.passed and purify_loc_miss is None`) just for the Auditor to emit `submit_audit(findings=[])` under Default-to-PASS, adding an extra LLM round-trip per passing iteration.
7. **Soft-Only Modularization Hints & Inner-Seed Overfitting (`validate.py`, `orchestrator.py`)**:
   - `prompts.py` only *suggested* keeping `policy.py < ~350-400 LOC`; nothing mechanically prevented `policy.py` from growing into a 1,000+ LOC monolith.
   - All `dev_seeds` were visible to the Coder via `trace_window` / `python_slice_logs` with no withheld blind verification cohort, no append-only locked regression floor for previously mastered micro-scenarios/checkpoints, and no pre-outer-gate counterfactual stress probe.
8. **Missing Campaign Overnight Fault Isolation & Budget Caps (`orchestrator.py`)**:
   - `Orchestrator.run_campaign()` directly called `self.run_generation(g)` in a bare loop with zero exception handling, zero workspace rollback to `cold_trunk` on transient LLM/API failure, zero `max_cost_usd` cap, and zero `max_wall_hours` cap.
9. **Silent `except Exception: pass` Sites**:
   - `pool.py` lines 65, 493, 637 (`_WORKER_HARNESS.close()`, `_terminate_and_join_pool`), `orchestrator.py` line 383 (frozen benchmark DB hydration), `compiler.py` lines 361, 720, 752, 759 (`_make_safe_module_proxy`, `_close_subgen`, `should_preempt_subgenerator`). Stage 2 must eliminate silent swallowing on lifecycle/persistence paths via explicit warnings or targeted error types while preserving safe policy-sandbox isolation.

---

## 3. Core Phase 2 Contracts

### 3.1 Mechanical Policy Modularization Enforcement (`validate.py`)
1. **Per-File SLOC Cap (`check_workspace_modularity`)**:
   - Uses `_count_sloc(source)` (non-blank, non-`#`-comment lines, matching `PolicySnapshot.total_sloc`).
   - **Activation Guard**: Enforcement activates ONLY when `total_workspace_sloc > activation_threshold_sloc` (default `300`), where `total_workspace_sloc = sloc(policy.py) + sum(sloc(s) for s in skills.values())`.
   - Once active:
     - `sloc(policy.py) > max_policy_sloc` (default `300`) appends a structured violation to `ValidationResult.modularity_errors`.
     - Any skill module with `sloc(skill) > max_skill_sloc` (default `300`) appends a structured violation to `ValidationResult.modularity_errors`.
   - `ValidationResult.ok` MUST be `False` whenever `modularity_errors` is non-empty, and `format_summary()` MUST render `"Modularity errors:"` clearly with exact file and SLOC counts.
   - `PURIFY` mode enforces BOTH the per-file SLOC cap (via `validate_workspace`) and the total LOC/SLOC reduction target (`>= purify_min_loc_reduction`).
2. **In-Process `validate_file_fast` vs. Cached/Pooled `validate_workspace`**:
   - `validate_file_fast(workspace_dir, rel_path)` runs **purely in-process**: syntax + `validate_python_code` AST sandbox + `_check_api_attributes` + `_check_broad_except_swallowing`. It MUST NOT spawn any `ruff` subprocess.
   - `validate_workspace(...)` runs `ruff` **once** across `workspace_dir` **with persistent cache enabled** (`use_cache=True`, removing `--no-cache`), runs AST sandbox + modularity checks, and executes the live smoke rollout using a **persistent reusable `NetHackHarness`** keyed by `(benchmark, role, smoke_steps)` (reset via `harness.reset(seed=smoke_seed)` instead of recreating the NLE C environment on every call; released via `close_smoke_harness_cache()`).

### 3.2 Six Performance Optimizations
1. **Incumbent Cache & Single-Barrier Outer Gate (`evalue_gate.py`, `orchestrator.py`)**:
   - `Orchestrator` maintains `_incumbent_cache: dict[IncumbentCacheKey, RunRecord]` keyed by `(inc_policy_hash, seed, max_steps)`, pruned/bounded or cleared safely if memory exceeds cap (e.g., retaining at least current `cold_trunk` hash).
   - Outer gate evaluation uses a shared per-generation unseen seed stream (`start_offset=0` across finalists of the same generation so cached incumbent runs share the exact same unseen paired seeds across finalists `f_0, f_1, ...`, AND across unchanged-trunk generations if `Orchestrator` reuses unchanged-trunk seeds? Wait — **CRITICAL STATISTICAL BOUNDARY**: see Section 4.1! Unseen seeds for generation `g` MUST remain 100% unseen to *all* candidates of generation `g` from `step = 0`! Sharing `(inc_hash, seed, max_steps)` across `f_0` and `f_1` within generation `g` is valid because `f_0` and `f_1` are both evaluated on generation `g`'s unseen seed stream `unseen_seeds(gen_idx, start_offset=0)`; across generations, `unseen_seeds(gen_idx)` uses disjoint `10_000_000 + gen_idx * 100_000`, so cross-generation reuse only applies if the exact same `(inc_hash, seed, max_steps)` was already evaluated on a shared seed or deterministic lookup, NEVER reusing dev seeds!).
   - On each outer-gate mini-batch `batch_seeds`, `run_sequential_evalue_gate` checks `incumbent_cache` for `(inc_hash, s, max_steps)`:
     - Builds `inc_missing = [s for s in batch_seeds if key(s) not in incumbent_cache]`.
     - If `hasattr(harness_pool, "evaluate_batch")`, submits **one single mixed-policy batch** `[inc_missing tasks] + [cand tasks for all batch_seeds]` to `harness_pool.evaluate_batch(...)`, halving multiprocessing straggler barriers from 2 to 1 per batch!
     - Falls back gracefully to `harness_pool.evaluate(...)` when `harness_pool` is a test stub without `evaluate_batch`.
     - Populates `incumbent_cache[(inc_hash, r.seed, eff_max_steps)] = r` for newly evaluated incumbent runs.
2. **2-Tier Multi-Fidelity Inner Evaluation (`orchestrator.py`)**:
   - Let `diag_seeds, blind_seeds = split_diag_and_blind_seeds(dev_seed_list, blind_n=cfg.blind_verify_seeds_n)` (only splitting when `len(dev_seed_list) >= MIN_DEV_SEEDS_FOR_SPLIT` (`12`) so small unit-test cohorts keep all seeds in `diag_seeds`).
   - When `len(diag_seeds) > cfg.pilot_seeds_n > 0`:
     - **Tier 1 (Pilot + Locked Floor)**: Select `pilot_seeds = diag_seeds[:cfg.pilot_seeds_n]` (prioritizing seeds from top `HazardCliff`s when present in `diag_seeds`). Evaluate `pilot_seeds` with `store_replay_bytes=False` (`cohort_id=f"pilot_g{gen_idx}_it{it}_{cand_hash[:8]}"`).
     - If any pilot run raises a policy exception (`dev_exc > 0`) OR the locked regression floor fails (`enable_regression_floor`), **abort immediately** before running the remaining `diag_seeds` or `blind_seeds`, returning structured `AuditFinding` feedback to `DiagnosticianCoderSession`!
     - **Tier 2 (Full Diag + Optional Blind Verify)**: Evaluate remaining `diag_seeds[len(pilot_seeds):]` (merging with `pilot_runs` into full `diag_runs` ordered by `diag_seeds`).
   - When `len(diag_seeds) <= cfg.pilot_seeds_n` (e.g., unit tests with `dev_seeds_n <= 8`): evaluate all `diag_seeds` in a single `evaluate(...)` call with `cohort_id=f"dev_g{gen_idx}_it{it}_{cand_hash[:8]}"` (zero redundant Tier-1/Tier-2 double call).
3. **Uninstrumented Fast Execution Mode (`compiler.py`, `pool.py`)**:
   - `compile_policy_package(..., trace_calls: bool = True)`, `compile_policy_and_macros(..., trace_calls: bool = True)`, `CompiledPolicy(..., trace_calls: bool = True)`, `PolicyRunner(..., trace_calls: bool = True)`, and `PersistentEvalPool.evaluate(..., trace_calls: bool = True)` accept `trace_calls`.
   - When `trace_calls=False`:
     - `CompiledPolicy` skips AST injection of `enter_fn`, `exit_fn`, `on_return`, and `on_yield` `try..finally` wrappers, while **retaining** `tick_loop`, `guarded_range`, and `guarded_iter` loop-watchdog instrumentation (`PolicyLoopError` enforcement) and `PolicyRunner` exception capture / `last_active_goal` support.
     - Used automatically by `outer_gate`, `frozen_benchmark`, and `blind_verify_seeds` (unless overridden).
4. **Non-Blocking / Fast Frozen Benchmark (`orchestrator.py`)**:
   - `_update_frozen_benchmark` evaluates with `trace_calls=False, store_replay_bytes=False` (only re-evaluating `cold_trunk` when `promoted=True` or `cold_bench_hash != cold_trunk.policy_hash` and DB cache misses).
   - When `cfg.async_frozen_benchmark=True`, runs `_run_benchmark_cohort` in a background thread (`threading.Thread`) so the next generation's Strategist/Base phase doesn't block; `Orchestrator.wait_pending_benchmark()` (called automatically at the end of `run_campaign()` and before reusing `eval_pool` if needed, or using thread-safe `PersistentEvalPool`) drains any in-flight benchmark before campaign exit.
5. **Worker-Side Replay Compression & Selective Blob Storage (`pool.py`, `orchestrator.py`)**:
   - When `workers > 1` and `store_replay_bytes=True`, `PersistentEvalPool` workers compress `action_bytes` and `step_byte_offsets` via `compress_replay_blob(...)` before IPC pickling (`compress_replay_ipc=True`) and the parent decompresses on receipt so `RunRecord.action_bytes` / `RunRecord.step_byte_offsets` match `RunStore.get_run()` 1-to-1 while shrinking IPC bandwidth. Direct `run_single_episode(task)` keeps `compress_replay_ipc=False` by default for 100% caller compatibility.
   - `orchestrator.py` skips `store_replay_bytes=True` on Tier-1 pilot runs, `blind_verify_seeds`, `outer_gate`, and `frozen_benchmark` (`store_replay_bytes=False`). For `diag_runs` persisted to `RunStore`, only `base_runs` and winning/best-checkpoint/finalist cohorts retain `action_bytes` in DuckDB (losing/non-best iterations pass `store_replay_bytes=False` to `run_store.save_cohort`, while keeping in-memory `latest_runs` replayable for the next inner iteration's `trace_window`!).
6. **Anomaly-Gated `ExecutionAuditor` (`orchestrator.py`, `roles.py`)**:
   - `ExecutionAuditor.should_audit(...)` gates LLM calls:
     - **Skip** Auditor LLM call on a **clean pass** (`c_score.passed and purify_loc_miss is None and dev_exc == 0 and not collapse_spike and not zero_signal_pass`) unless `cfg.always_audit_passes=True`!
     - **Always call** Auditor on runtime exceptions (`dev_exc > 0`), entropy-collapse spikes (`collapse_spike`), zero-signal passes (`zero_signal_pass`), or (when `always_audit_passes=True`) clean passes. Still skips clean contract misses (`not c_score.passed and dev_exc == 0 and not collapse_spike`).

### 3.3 Ratify-Inspired Verification & Anti-Regression (`orchestrator.py`, `roles.py`)
1. **Diagnostic vs. Blind Verification Seed Split**:
   - Inner `dev_seeds` split into `diag_seeds` (exposed to `DiagnosticianCoderSession` and `WorkspaceTools.cohort_runs`) and `blind_verify_seeds` (traces and seed IDs NEVER exposed to Coder).
   - Whenever a candidate passes `c_score.passed` and `purify_loc_miss is None` (and `blind_seeds` is non-empty), `Orchestrator` evaluates `blind_seeds` with `trace_calls=False, store_replay_bytes=False` and requires:
     - `blind_exceptions == 0`
     - `blind_mean_primary >= base_blind_mean_primary - DEFAULT_BLIND_NON_INFERIORITY_TOL * max(1.0, abs(base_blind_mean_primary))`
   - Failure blocks `SATISFIED` and emits an aggregate `AuditFinding.from_verification_failure(kind="blind_verify_failure", ...)` without leaking raw blind seed traces.
2. **Append-Only Locked Regression Floor**:
   - Enabled when `cfg.enable_regression_floor is True` or (`cfg.enable_regression_floor is None and self.checkpoint_adapter is not None`).
   - Maintains an **append-only** `RegressionFloorSnapshot(locked_scenarios, pinned_ckpt_ids)`:
     - On baseline / promotion, probes `nethack_scenarios.run_scenario_gate` and appends every scenario the incumbent `cold_trunk` passes (`passed == True`) into `locked_scenarios` (never removed once locked).
     - Pins high-value `FrontierCheckpoint` IDs (`source='self'` or verified `'reference'`) from newly mastered buckets into `pinned_ckpt_ids`.
   - Candidates must pass 100% of `locked_scenarios` (and `0` exceptions / non-regression on `pinned_ckpt_ids`) before `SATISFIED` or outer-gate entry.
3. **Pre-Outer-Gate Counterfactual Stress Probes**:
   - When `self.frontier_store is not None and self.checkpoint_adapter is not None and cfg.pre_gate_probe_ckpts > 0`:
     - Before spending `run_sequential_evalue_gate` rollouts on a `SATISFIED`/finalist candidate, runs up to `cfg.pre_gate_probe_ckpts` targeted cliff checkpoint branches via `run_paired_counterfactuals(...)` (`horizon_steps=200`).
     - Any candidate raising `cand_exception` or `cold_start_errors > 0` on cliff stress probes is flagged/rejected before consuming outer E-value budget (unless no clean finalist remains in `HOT` mode).

### 3.4 Overnight-Safety Guards (`orchestrator.py`)
1. **Per-Generation Fault Isolation in `run_campaign()`**:
   - `run_generation(gen_idx)` continues to persist `ABORTED:<ExcName>` + `UsageLedger` and **re-raise** exceptions (preserving `test_aborted_generation_persists_usage_and_does_not_advance_auto_resume`).
   - `run_campaign(start_gen, num_generations)` wraps each `run_generation(g)` call:
     - Fatal non-transient errors (`PermissionError`, `KeyboardInterrupt`, `SystemExit`) immediately restore `workspace_dir` to `cold_trunk` and re-raise.
     - Transient errors (e.g., exhausted LLM API retries, `httpx.HTTPError`, `TimeoutError`, `RuntimeError`, `ValueError`, `OSError`) log via `ui.warn(...)`, restore `workspace_dir` cleanly via `materialize_policy(self.archive.cold_trunk.to_snapshot(), self.workspace_dir)`, append a failed `GenerationSummary(..., inner_exit_reason=f"ABORTED:{type(exc).__name__}", error=...)`, sleep `cfg.gen_failure_backoff_secs * consecutive_failures` (capped), and continue — stopping cleanly with `OvernightFaultError` logged (and returning summaries or stopping loop) if `consecutive_failures >= cfg.max_consecutive_gen_failures`.
2. **Cumulative Cost & Wall-Clock Budget Caps**:
   - `OrchestratorConfig` adds `max_cost_usd: float | None = None` and `max_wall_hours: float | None = None`.
   - `GenerationSummary` records `cost_usd: float = 0.0`, `elapsed_secs: float = 0.0`, and `error: str | None = None`.
   - Before starting generation `g` in `run_campaign()`, if `max_cost_usd is not None and cumulative_cost_usd >= max_cost_usd` OR `max_wall_hours is not None and elapsed_hours >= max_wall_hours`, `run_campaign()` logs a clean budget stop notice, drains `wait_pending_benchmark()`, and stops cleanly returning all completed `GenerationSummary` rows.

---

## 4. Quantitative Invariants & Regression Floor

1. **Outer-Gate Statistical Validity & Cache Equivalence (`evalue_gate.py`)**:
   - **Type-I / Type-II Error Bounds**: Under $H_0: \mathbb{E}[g_i] \le 0$, `BettingEProcess` satisfies $\mathbb{P}_{H_0}(\exists t \ge 1 : W_t \ge 1/\alpha) \le \alpha$ for all stopping times; `evaluate_group_sequential_t` bounds familywise Type-I error $\le \alpha$ across $K$ scheduled looks via Bonferroni + Wallace Student-t-to-Normal conservative bound.
   - **Cache Equivalence Invariant**: Given deterministic seed evaluation (`reseed_episode_rng(seed)` + `NetHackHarness.reset(seed)`), running `run_sequential_evalue_gate` with `incumbent_cache` populated MUST produce **bit-identical** `(status, wealth, reverse_wealth, n_pairs, wins, losses, ties, mean_delta, cand_mean_primary, inc_mean_primary)` to running with `incumbent_cache=None` on the same seed stream.
   - **Zero Outer-Gate Leakage Invariant**: `run_sequential_evalue_gate` parameter names MUST NOT contain `checkpoint`, `ckpt`, `reference`, or `frontier`; all candidate evaluations run from `step = 0` on unseen seeds.
2. **`trace_calls=False` Behavioral Equivalence (`compiler.py`, `pool.py`)**:
   - For any valid policy without `PolicyLoopError` and not reading `_lox_tracer` directly, `compile_policy_package(..., trace_calls=False)` MUST produce **bit-identical** action sequences, `primary_metric`, `aux_metrics`, `steps`, `terminal_reason`, `action_bytes`, and `step_byte_offsets` to `trace_calls=True` on the same seed.
   - `trace_calls=False` MUST still catch `PolicyLoopError` when a loop exceeds `max_loop_ticks`, and MUST still increment `runner.policy_exceptions` on runtime exceptions.
3. **Modularity SLOC Cap Enforcement (`validate.py`)**:
   - When `total_workspace_sloc <= 300`, `check_workspace_modularity` returns `[]` regardless of file split.
   - When `total_workspace_sloc > 300`, any file with `sloc > max_policy_sloc` (`policy.py`) or `sloc > max_skill_sloc` (`skills/*.py`) causes `ValidationResult.ok == False` and non-empty `ValidationResult.modularity_errors`.
   - `validate_file_fast` executes **0** subprocess calls (`subprocess.run` is never invoked).
4. **Multi-Fidelity Early-Abort & Verification Floor (`orchestrator.py`)**:
   - When `len(diag_seeds) > pilot_seeds_n` and a candidate raises an exception on `pilot_seeds` (or fails `locked_regression_floor`), Tier-2 `diag_seeds[pilot_seeds_n:]` and `blind_verify_seeds` MUST NOT be evaluated (`0` wasted Tier-2 rollouts).
   - `locked_regression_floor` is strictly monotonic (`len(after.locked_scenarios) >= len(before.locked_scenarios)` and `set(before.locked_scenarios) <= set(after.locked_scenarios)`).
   - `blind_verify_runs` MUST NEVER appear in `WorkspaceTools.cohort_runs` or `DiagnosticianCoderSession` prompt/telemetry tables.
5. **Overnight Budget & Fault Isolation Invariants (`orchestrator.py`)**:
   - When `max_cost_usd` or `max_wall_hours` is reached after generation `k`, `run_campaign` starts **0** additional generations (`len(summaries) == k`) and cleans up any pending async benchmark.
   - After a transient error in `run_generation(g)` inside `run_campaign`, `workspace_dir` matches `archive.cold_trunk` byte-for-byte before generation `g + 1` starts.
6. **Backward Compatibility & Zero `ticks` Table Regression Floor**:
   - All existing Phase 1 & Phase 2 tests (`uv run pytest -v`) MUST pass with 0 regressions, including synthetic `_SyntheticEvalPool` / `_StubPool` mocks that lack `evaluate_batch` or `trace_calls` kwargs, `test_aborted_generation_persists_usage_and_does_not_advance_auto_resume`, and `test_orchestrator_live_nle_zero_ticks_written`.

---

## 5. Open Questions for Human Ratification

1. **Cross-Generation Incumbent Cache Seed Stream vs. Fresh Unseen Seeds**:
   - Within a single generation `g`, sharing `start_offset=0` across finalists `f_0, f_1, ...` lets finalist `f_1` reuse 100% of `f_0`'s unseen incumbent rollouts cleanly (since both test against generation `g`'s unseen seed stream).
   - Across *different* generations (`g` vs `g + 1`) when `cold_trunk` did not promote, should `unseen_seeds(gen_idx)` stay strictly disjoint per generation (`10_000_000 + gen_idx * 100_000`, zero cross-generation reuse so every generation gets fresh unseen seeds), OR should stalled generations reuse the previous generation's incumbent seeds (which would violate "unseen" across consecutive candidates)?
   - *Recommended default in this spec*: Keep `unseen_seeds(gen_idx, start_offset=0)` strictly disjoint per `gen_idx` (cache shared across finalists within `gen_idx`, and across `base_runs` if identical seed/policy_hash/max_steps, preserving strict unseen-per-generation validity).
2. **`blind_verify_seeds` Allocation Mode**:
   - Should `blind_verify_seeds` be carved out of `dev_seeds_n` (e.g., `64 = 48 diag + 16 blind` so `base_runs` already contains paired baselines for both at zero extra cost), or allocated from a separate disjoint seed band (`200_000 + gen_idx * 1_000`)?
   - *Recommended default in this spec*: Carved out of `dev_seeds(gen_idx, n=cfg.dev_seeds_n)` when `len >= 12` (`split_diag_and_blind_seeds`) so paired baselines in `base_runs` are free and small test configs (`dev_seeds_n <= 8`) preserve 100% backward compatibility.
3. **`async_frozen_benchmark` Default**:
   - Should `OrchestratorConfig.async_frozen_benchmark` default to `False` (deterministic synchronous execution in unit tests; opt-in `True` in `scripts/run_lox.py` CLI) or `True`?
   - *Recommended default in this spec*: `False` in `OrchestratorConfig` (safe default for single-threaded mocks / deterministic tests; can be flipped to `True` in `scripts/run_lox.py` once verified).
