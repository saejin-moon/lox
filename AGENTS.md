# LOX Operational Guide (`AGENTS.md`)

Welcome to **LOX**, an autonomous, high-throughput empirical policy synthesis engine for **NetHack 3.6.6** (and portable benchmark adapters) built under the architectural motto: **"Hard Code Nothing."**

---

## 1. Core Architectural Philosophy ("Hard Code Nothing")

1. **Zero Hardcoded Strategy in the Harness**:
   - The harness (`lox/env/`), native Rust extension (`crates/lox-core/`), AST sandbox/compiler (`lox/lang/`), unsupervised analytics (`lox/analytics/`), frontier checkpoint store (`lox/engine/frontier_store.py`), counterfactual engine (`lox/engine/counterfactual.py`), and anytime-valid outer gate (`lox/engine/evalue_gate.py`) contain **zero** game heuristics, **zero** hardcoded monster/corpse/item lists, and **zero** hidden macro adapters.
   - `lox/env/` provides a **pure 1-to-1 connection** between policy yields/returns and native NLE C actions (`Action`, `key(ch)`, `seq(...)`, `repeat(...)`, `extcmd(...)`, `DIR_DELTAS`) and exposes complete NetHack game state lazily via `GameState` (`blstats`, 21x79 screen grids, inventory, `WorldMemory`, and direct C symbol table queries over `nle.nethack.permonst` and `nle.nethack.objclass`).
2. **Whole-File / Exact-Diff Modular Policy Language & Mechanical Validation**:
   - Policies (`data/workspace/policy.py`) and modular skill packages (`data/workspace/skills/<module>.py` or `skills/<domain>/<module>.py`) support Python 3.11+ syntax (`class Policy`, `step(state)` or generator `run(state)`, optional `observe_only(state)` warm-up hook, `@dataclass`, allowlisted stdlib + `numpy`).
   - Every workspace edit is mechanically validated by `validate_workspace` (`lox/lang/validate.py`): isolated `ruff` lint (`E,F,B`), minimal AST sandbox (`lox/lang/sandbox.py`), and a live 200-step NLE smoke test (`allow_menu_linger=True` standardized across runs).
3. **2.5-Role Synthesis Loop (`lox/author/roles.py`, `prompts.py`)**:
   - **Role 1 — `ProactiveStrategist`** (called once per generation): Inspects unsupervised `HazardCliff`s (Kaplan-Meier / Nelson-Aalen), `TransitionDAG`, and `FrontierCheckpointStore` bucket coverage, then submits a strategic brief and sandboxed `evaluate_contract(cohort, baseline)` via `submit_contract`.
   - **Role 2 — `DiagnosticianCoderSession`** (continuous multi-turn inner loop): Owns root-cause diagnosis, multi-file structural rewrites, replacement modules, and `PURIFY` dead-code cleanup. **Mechanically enforces a Differential Diagnosis Gate**: file edits are blocked until `record_hypotheses` (`>= 2` distinct hypotheses) + a discriminating evidence tool (`trace_window`, `isolate_minimal_window`, `audit_belief_consistency`, `inspect_checkpoint`, `run_counterfactual`, `python_slice_logs`, or `query_runs_sql`) are called.
   - **Role 3 (0.5) — `ExecutionAuditor`**: Evidence-gated execution verifier with **Default-to-PASS** prior, zero static code-inspection tools (`read_file`/`grep_code` removed), terminal `submit_audit`, and a mechanical `filter_by_execution_witness` stripping any finding lacking a real `seed`, valid `0 <= start_step <= end_step < steps`, and `affected_run_fraction >= 0.05`. Mechanical exit override stops the inner loop as `SATISFIED` when `contract_score.passed`, zero verified findings, and (in `PURIFY` mode) LOC reduction target is met.
4. **Parallel Tempering Archive & Anytime-Valid Sequential E-Value Outer Gate**:
   - **`TemperingArchive`** (`lox/engine/archive.py`): Maintains `cold_trunk` (updated strictly on outer-gate `PROMOTE`), `hot_replica` (activated after `>= 2` stalled generations, surviving `-50%` structural valleys without corrupting `cold_trunk`), and a diverse 5-slot `frontier_archive` (highest primary, deepest tail `p95`, lowest viable LOC). Triggers `PURIFY` every `purify_interval` capability promotions (`>= 20%` LOC reduction + non-inferiority).
   - **Outer Gate (`lox/engine/evalue_gate.py`)**: Anytime-valid ONS betting e-process (`BettingEProcess`, `alpha=0.05`, `beta=0.05`) over strictly unseen paired seeds evaluated from `step = 0`. Never accepts checkpoint or reference-bank inputs.
5. **Lean DuckDB Storage (Zero `ticks` Table), On-Demand C Replay & Frontier Checkpointing**:
   - `data/lox.duckdb` stores 8 lean tables (`runs`, `archive`, `generations`, `iterations`, `frontier_checkpoints`, `expert_runs`, `expert_ticks`, `llm_cost_rates`) with **zero `ticks` table writes** (automatically migrating pre-existing `v2_*` tables on `init_db`).
   - Full step-by-step traces (`trace_window`, RLE-compressed, max 80 steps) are reconstructed on demand in ~14 ms directly from `(seed, action_bytes, step_byte_offsets)` via `NetHackHarness.replay_bytes(exact_mem=True)`.
   - `FrontierCheckpointStore` (`lox/engine/frontier_store.py`) + `NetHackCheckpointAdapter` + `counterfactual.py` provide **self-first, verified-reference-fallback** inner-loop counterfactual branching (`cf:{seq}:{ckpt_id}` ephemeral handles directly inspectable via `trace_window`) with `observe_only(state)` warm-up sync and `options_fingerprint` drift rejection.
   - `crates/lox-core/` (`lox_core` via PyO3/maturin) accelerates BFS/A* routing, floor memory updates, exit extraction, trap masks, and unexplored frontier masks (`path.rs`, `replay.rs`).

---

## 2. Repository Structure

```text
lox/
├── analytics/
│   └── unsupervised.py       # Kaplan-Meier HazardCliffs, TransitionDAG, delta-debug isolator, belief audit
├── author/
│   ├── llm_client.py         # Provider-first API key resolver, HTTP retry, KV-cache-frozen block compaction
│   ├── parsing.py            # Safe LLM tool JSON argument parsing & int coercion
│   ├── prompts.py            # Compact system prompts & slim OpenAI tool schemas for the 2.5 roles
│   ├── roles.py              # ProactiveStrategist, DiagnosticianCoderSession, ExecutionAuditor, contracts
│   ├── workspace_tools.py    # WorkspaceTools, RLE render_trace_window, sandboxed python_slice_logs
│   └── tools/
│       └── frontier_tools.py # list_checkpoints, inspect_checkpoint, run_counterfactual tool surface
├── core/
│   ├── checkpoints.py        # Adapter-agnostic CheckpointPayload, FrontierCheckpoint, zlib blob helpers
│   └── records.py            # Lean RunRecord, uint32 step_byte_offsets, policy_hash, entropy collapse
├── datasets/
│   ├── symbols.py            # C-level permonst/objclass lookup registry
│   ├── wiki.py               # Offline NetHack 3.6.6 Wiki SQLite FTS5 BM25 search engine
│   └── download_experts.py   # Ingests real NAO human ascensions & ttyrecs into expert_runs / expert_ticks
├── db/
│   ├── schema.py             # Lean 8-table DuckDB schema, auto-migration & process-cached init_db
│   ├── sql_guard.py          # Single-pass read-only SQL lexer & host-read blocker
│   └── run_store.py          # Zero-ticks `runs` persistence + ephemeral cf:... ring buffer
├── engine/
│   ├── archive.py            # Parallel Tempering Archive (cold_trunk, hot_replica, diverse frontier)
│   ├── counterfactual.py     # observe_only warm-up sync & paired counterfactual branching engine
│   ├── evalue_gate.py        # Anytime-valid ONS betting E-value outer gate (step=0 unseen seeds only)
│   ├── frontier.py           # FrontierCheckpoint / FrontierCheckpointStore facade
│   ├── frontier_store.py     # DuckDB self-first / verified-reference-fallback checkpoint store
│   ├── orchestrator.py       # End-to-end LOX Orchestrator (CAPABILITY / HOT / PURIFY)
│   └── reference_recorder.py # One-time verified ReferenceBankBuilder (callable & dataset paths)
├── env/
│   ├── actions.py            # 1-to-1 Action IntEnum, key(), seq(), repeat(), extcmd(), DIR_DELTAS
│   ├── base.py               # EnvHarness, BenchmarkAdapter & CheckpointAdapter protocols
│   ├── grid_utils.py         # Rust/Numba BFS distance grids & A* next-step routing
│   ├── harness.py            # Direct C++ nle.nethack.Nethack harness & exact deterministic byte replay
│   ├── memory.py             # Zero-heuristic FloorMemory & WorldMemory (Rust + Python parity)
│   ├── state.py              # Lazy zero-copy GameState, slot-cached blstats, prompt detectors
│   ├── types.py              # MonsterInfo, ObjectInfo, InventoryItem, VisibleMonster, C LUTs
│   ├── nethack/adapter.py    # NetHackAdapter & NetHackCheckpointAdapter (options_fingerprint)
│   └── benchmarks/nethack_scenarios.py # Prompt-torture & archetype MiniHack scenarios
├── lang/
│   ├── bundle.py             # Workspace skills reader/writer, JSON/fence extractors, AST import scanner
│   ├── compiler.py           # Sanitized stdlib proxies, NumPy prewarm, PolicyRunner (+ observe_only)
│   ├── contracts_check.py    # Skill key normalization, undefined-symbol & cross-module checks
│   ├── instrument.py         # ExecutionTracer, read-only _TracerProxy, loop watchdog, frame_id stack
│   ├── sandbox.py            # Python 3.11+ AST sandbox & SAFE_STDLIB_SUBMODULES
│   ├── starter.py            # Clean zero-heuristic Option-A Gen-0 starter package (+ observe_only)
│   ├── validate.py           # Mechanical workspace validator (isolated ruff + AST sandbox + 200-step smoke)
│   └── validator.py          # Thin re-export facade for sandbox, contracts_check & validate
├── runner/
│   └── pool.py               # Persistent multi-core NLE worker pool (run_single_episode / evaluate)
└── ui/
    └── console.py            # Thread-safe compact ANSI console UI
crates/
└── lox-core/                 # Native Rust PyO3/maturin hot-path acceleration (path.rs, replay.rs, lib.rs)
scripts/
├── run_lox.py                        # Main CLI entrypoint for LOX synthesis campaigns
├── record_reference_checkpoints.py   # Offline verified reference checkpoint recorder (callable / dataset)
├── status_lox.py                     # Read-only LOX campaign telemetry dashboard
├── reset_clean.py                    # Clean reset (preserves wiki, expert_runs, & reference checkpoints)
├── download_experts.py               # Populates real expert_runs / expert_ticks in DuckDB
├── build_wiki_db.py                  # Builds data/wiki_index.db from NetHackWiki XML + Guidebook 3.6.6
└── build_core.sh                     # Rebuilds & installs lox-core PyO3 wheel (--release)
tests/                                # Unit, live NLE, Rust, acceptance & adversarial regression suites
```

---

## 3. Engineering Guardrails (Preventative Rules)

Every contribution to LOX **must** adhere to these enforceable rules:

1. **Zero `x or default` on Numeric or Boolean Fields**:
   - Never write `float(d.get("score", 0.0) or 0.0)` or `int(r.get("seed") or idx)`. Values like `0.0`, `0`, and `False` are falsy in Python — always check `is None` explicitly.
2. **Mandatory Static Type Gate (`pyright`) Alongside `ruff` & `pytest`**:
   - `uv run pyright lox/` must pass with **0 errors** before finishing any change.
3. **No Silent `except Exception: pass` on Persistence, Telemetry, Lifecycle, or Guard Logic**:
   - Either propagate the error or log a warning via `ui.warn(...)` / `_LOG.warning(...)` / explicit error return.
4. **Test-Verified Prompt Docs**:
   - Every `GameState` attribute and `RunRecord.to_summary_dict()` key referenced in `lox/author/prompts.py` must be verified against live objects in `tests/integration/test_roles_and_orchestrator.py`.
5. **Cross-Cutting Touchpoint Checklist**:
   - **New DuckDB table**: update `lox/db/schema.py` + `get_schema_markdown()` + `scripts/reset_clean.py` + `scripts/status_lox.py`.
   - **New sandbox builtin or module allowlist entry**: update `lox/lang/sandbox.py`, `lox/lang/compiler.py`, `lox/lang/contracts_check.py`, and `lox/lang/validator.py` together.
6. **Strict Outer-Gate Boundary**:
   - `run_sequential_evalue_gate` MUST NEVER consume `FrontierCheckpoint`, `reference` bank trajectories, or inner-loop dev seeds — always evaluate fresh unseen seeds from `step = 0`.
7. **Live Campaign DB Safety**:
   - Never mutate a real campaign database during tests or ad-hoc inspection; use `connect_db(..., read_only=True)` or `tmp_path` in tests.

---

## 4. Running Commands, Linting, Type-Checking & Tests

Always use `uv`, `ruff`, `pyright`, `maturin`, and `pytest`:

```bash
# 1. Run Rust unit tests & rebuild native lox_core bindings
cargo test --manifest-path crates/lox-core/Cargo.toml
uv run maturin develop --release -m crates/lox-core/Cargo.toml

# 2. Lint, format, and type-check lox/ (target: 0 errors)
uv run ruff check --fix .
uv run ruff format .
uv run pyright lox/

# 3. Run the full automated test suite
uv run pytest -v

# 4. Inspect live campaign status safely in read-only mode
uv run python scripts/status_lox.py --db-path data/lox.duckdb

# 5. Optional: record verified reference checkpoints from a callable or saved policy dir
uv run python scripts/record_reference_checkpoints.py \
  --mode callable \
  --policy-dir data/workspace \
  --source-label ref_baseline \
  --seeds 1..32

# 6. Launch a LOX synthesis campaign
uv run python scripts/run_lox.py \
  --provider openrouter \
  --model z-ai/glm-5.3-flash:nitro \
  --workers 8 \
  --generations 25
```
