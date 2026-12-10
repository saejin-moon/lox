# LOX

**Autonomous empirical policy synthesis under one invariant: _Hard Code Nothing_.**

LOX is an autonomous neurosymbolic policy synthesis engine for long-horizon, partially observable permadeath environments—focused on **NetHack 3.6.6** via the **NetHack Learning Environment (NLE)** and **MiniHack** scenario/prompt-torture verification suites.

Instead of spending LLM tokens on every decision step or training black-box neural weights, LOX **separates synthesis from execution**:

- **Between generations**, a **2.5-role synthesis loop** (`ProactiveStrategist`, `DiagnosticianCoderSession`, and evidence-gated `ExecutionAuditor`) inspects unsupervised `HazardCliff`s, `TransitionDAG`s, on-demand deterministic C replays, paired frontier counterfactuals, real human run summaries (`expert_runs`), and an offline NetHackWiki + NetHack 3.6.6 Guidebook index to evolve Python 3.11+ policies (`policy.py` and optional `skills/**/*.py`).
- **During evaluation**, policies compile into an AST-sandboxed Python module accelerated by a native Rust PyO3 core (`lox_core`) and execute directly against NLE C bindings at CPU speed under an **anytime-valid sequential betting e-process outer gate** on unseen paired seeds.

> **Scope note:** Default campaigns evaluate episodes with `--max-steps 10000` (`OrchestratorConfig.max_steps = 10_000`), optimizing early-to-mid dungeon progression (`max_depth`, with zero policy exceptions) rather than full ~100k-step NetHack ascension runs.

---

## Contents

1. [Core Invariant: Hard Code Nothing](#1-core-invariant-hard-code-nothing)
2. [Synthesis Loop & Anytime-Valid Outer Gate](#2-synthesis-loop--anytime-valid-outer-gate)
3. [Policy Language, Sandbox & Validation](#3-policy-language-sandbox--validation)
4. [Environment Harness, Native Rust Core (`lox_core`) & Checkpoints](#4-environment-harness-native-rust-core-lox_core--checkpoints)
5. [Lean DuckDB Storage (Zero `ticks` Table)](#5-lean-duckdb-storage-zero-ticks-table)
6. [Repository Layout](#6-repository-layout)
7. [Installation, Verification & CLI Workflows](#7-installation-verification--cli-workflows)

---

## 1. Core Invariant: Hard Code Nothing

The harness, Rust extension, AST sandbox/compiler, unsupervised analytics, frontier checkpoint store, counterfactual engine, and sequential outer gate ([`lox/env/`](lox/env/), [`crates/lox-core/`](crates/lox-core/), [`lox/lang/`](lox/lang/), [`lox/analytics/`](lox/analytics/), [`lox/engine/`](lox/engine/)) contain **zero** gameplay heuristics, **zero** hardcoded monster/corpse/item lists, and **zero** hidden macro adapters. Domain strategy lives exclusively inside synthesized policies (`data/workspace/policy.py` and `data/workspace/skills/**/*.py`).

| Layer | Responsibility | Key Modules |
| :--- | :--- | :--- |
| **1-to-1 NLE Actions** | Direct mapping between policy outputs and native NLE C keystrokes (`Action` IntEnum, `key(ch)`, `seq(...)`, `repeat(...)`, `extcmd(...)`, `DIR_DELTAS`). | [`lox/env/actions.py`](lox/env/actions.py) |
| **Zero-Copy `GameState` & `WorldMemory`** | Lazy `__slots__`-cached `blstats`, 21x79 grids, per-floor `FloorMemory` (`passable_mask`, `safe_passable_mask`, `door_mask`, `level_exits`, `locked_doors`), and UI prompt detectors. | [`lox/env/state.py`](lox/env/state.py), [`lox/env/memory.py`](lox/env/memory.py), [`lox/env/types.py`](lox/env/types.py) |
| **NLE C Symbol Truth** | Direct C-level queries over `nle.nethack.permonst` and `nle.nethack.objclass` (`state.monster_info_by_name`, `state.object_info_by_name`). | [`lox/datasets/symbols.py`](lox/datasets/symbols.py) |
| **Safe Harness I/O** | Enforces `noautopickup` (`DEFAULT_NETHACKOPTIONS`), auto-dismisses `--More--` pagers, lingers/aborts unhandled interactive prompts cleanly, and catches consecutive zero-turn stalls. | [`lox/env/harness.py`](lox/env/harness.py) |

---

## 2. Synthesis Loop & Anytime-Valid Outer Gate

Every campaign runs via [`scripts/run_lox.py`](scripts/run_lox.py) and [`Orchestrator`](lox/engine/orchestrator.py):

```mermaid
flowchart TB
    ARCH["TemperingArchive\ncold_trunk / hot_replica / frontier_archive"] --> BASE["Baseline Cohort (base_seeds=64)\n+ HazardCliffs & TransitionDAG"]
    BASE --> STRAT["1. ProactiveStrategist (1x per gen)\nsubmit_contract(brief, target_cliff_id, evaluate_contract)"]
    STRAT --> CODER["2. DiagnosticianCoderSession (inner loop, reset per attempt)\nDifferential Diagnosis Gate -> edit/write/delete -> validate_workspace"]
    CODER --> DEV["Dev Rollouts (dev_seeds=64)\n+ frontier_checkpoints (source='self')"]
    DEV --> AUD["3. ExecutionAuditor (0.5 role, gated on pass/exc/collapse)\nDefault-to-PASS + filter_by_execution_witness"]
    AUD -->|contract miss / witness / PURIFY LOC miss| CODER
    AUD -->|SATISFIED / PLATEAU / max_iters| TOP["Select Top Checkpoints (k=2)"]
    TOP --> EGATE["Anytime-Valid ONS Betting E-Value Gate\nStrictly unseen paired seeds from step=0 (no checkpoints)"]
    EGATE -->|W >= 1/alpha & 0 exceptions| PROM["PROMOTE -> update cold_trunk & hot_replica"]
    EGATE -->|REJECT on HOT track within valley| HOT["Update hot_replica"]
    PROM --> ARCH
    HOT --> ARCH
```

### Key Mechanisms

1. **Unsupervised Analytics ([`unsupervised.py`](lox/analytics/unsupervised.py))**:
   - Computes Kaplan-Meier / Nelson-Aalen `HazardCliff` clusters, `TransitionDAG` bottleneck transitions, delta-debugging (`isolate_minimal_window`), and policy belief-consistency audits (`audit_belief_consistency`) with zero game-specific rules.
2. **2.5-Role Synthesis Loop ([`roles.py`](lox/author/roles.py), [`prompts.py`](lox/author/prompts.py))**:
   - **`ProactiveStrategist`**: Runs once per generation over cohort summaries, hazard cliffs, archive history, and traces; emits a strategic brief and sandboxed `evaluate_contract(cohort, baseline)`. Rejects `CAPABILITY` contracts that already return `passed=True` on unchanged baseline.
   - **`DiagnosticianCoderSession`**: Multi-turn workspace editor gated by a mechanical **Differential Diagnosis Gate** requiring `record_hypotheses` (`>= 2` hypotheses) plus at least one discriminating evidence tool before code edits.
   - **`ExecutionAuditor`** (`0.5` role): Default-to-PASS verification with zero static code-inspection tools (`read_file`/`grep_code` removed) and a mechanical `filter_by_execution_witness` stripping any finding lacking a valid `seed`, valid step range, and `affected_run_fraction >= 0.05`.
3. **Parallel Tempering Archive ([`archive.py`](lox/engine/archive.py))**:
   - Maintains `cold_trunk` (strictly updated only on outer-gate `PROMOTE`), `hot_replica` (explored after `>= hot_stall_threshold` unpromoted generations, tolerating temporary `-50%` structural valleys without corrupting `cold_trunk`), and a diverse 5-slot `frontier_archive`.
   - Promotion-cadence `PURIFY` mode triggers after `purify_interval` capability promotions, enforcing non-inferiority plus `>= 20%` LOC compression.
4. **Anytime-Valid Sequential Betting E-Value Gate ([`evalue_gate.py`](lox/engine/evalue_gate.py))**:
   - Evaluates top inner checkpoints against `cold_trunk` on strictly unseen paired seeds from `step = 0` (never accepting checkpoints or reference trajectories) via an Online Newton Step (ONS) betting e-process (`alpha = 0.05`, `beta = 0.05`, `F_{i-1}`-predictable adaptive `scale_r`).
   - Stops early on promotion (`W >= 1/alpha`), futility (`W_rev >= 1/beta`), or any policy exception (`REJECT_SAFETY`).

---

## 3. Policy Language, Sandbox & Validation

- **Starter Policy ([`starter.py`](lox/lang/starter.py))**: Zero-bias single-file 22-LOC `Policy` (`step(state)` + `observe_only(state)`) handling only bare prompt dismissal and returning `Action.WAIT`; policies can stay single-file or evolve into modular `skills/<domain>/<mod>.py` packages (depth `<= 2`).
- **AST Sandbox & Compiler ([`sandbox.py`](lox/lang/sandbox.py), [`compiler.py`](lox/lang/compiler.py), [`instrument.py`](lox/lang/instrument.py))**: Supports Python 3.11+ syntax (`step(state)` or generator `run(state)`), sanitized stdlib proxies + `numpy`, read-only `_TracerProxy` loop watchdog, and zero-tolerance policy exception tracking.
- **Mechanical Validation ([`validate.py`](lox/lang/validate.py))**: Runs on workspace edits via isolated `ruff check --select E,F,B --ignore E501`, AST sandbox & invalid `Action`/`WorldMemory` attribute checks, and a 200-step live NLE smoke rollout (`allow_menu_linger=True`).

---

## 4. Environment Harness, Native Rust Core (`lox_core`) & Checkpoints

- **Native Rust Core ([`crates/lox-core/src/`](crates/lox-core/src/))**: Compiled via PyO3/maturin ([`scripts/build_core.sh`](scripts/build_core.sh)) exposing 6 kernels across [`path.rs`](crates/lox-core/src/path.rs) and [`replay.rs`](crates/lox-core/src/replay.rs): `fast_bfs_distance_grid`, `fast_astar_next_step`, `fast_update_floor_memory`, `fast_extract_exits`, `fast_trap_mask`, and `fast_unexplored_frontier_mask`.
- **Frontier Checkpoints & Paired Counterfactuals ([`frontier_store.py`](lox/engine/frontier_store.py), [`counterfactual.py`](lox/engine/counterfactual.py), [`frontier_tools.py`](lox/author/tools/frontier_tools.py))**: Stores self-discovered and optional reference checkpoints keyed by `options_fingerprint`, supports warm-up state sync via `observe_only(state)`, and runs paired incumbent-vs-candidate continuations returning ephemeral `cf:{seq}:{ckpt_id}` handles inspectable via `trace_window`.
- **Offline Knowledge**: Offline SQLite FTS5 BM25 search over NetHackWiki XML + NetHack 3.6.6 Guidebook ([`wiki.py`](lox/datasets/wiki.py)) and ingested human runs in `expert_runs` ([`download_experts.py`](lox/datasets/download_experts.py)).
- **Persistent Worker Pool ([`pool.py`](lox/runner/pool.py))**: Multi-core NLE evaluation pool producing lean [`RunRecord`](lox/core/records.py) episodes with compact `(action_bytes, step_byte_offsets)`.

---

## 5. Lean DuckDB Storage (Zero `ticks` Table)

`data/lox.duckdb` ([`schema.py`](lox/db/schema.py), [`run_store.py`](lox/db/run_store.py)) stores 8 lean tables with **zero per-step `ticks` table writes**:

| Table | Purpose |
| :--- | :--- |
| `runs` | Per-episode summaries (`primary_metric`, `aux_metrics_json`, `terminal_reason`, `action_hist_json`, `fn_call_counts_json`, `entropy_collapse_step`) plus `action_bytes` and `step_byte_offsets` for ~14 ms on-demand C replay. |
| `archive` | Parallel tempering slots (`cold_trunk`, `hot_replica`, diverse `frontier_*` slots). |
| `generations` | Per-generation synthesis telemetry (`mode`, `track`, `strategic_brief`, `contract_code`, `verdicts_json`, `usage_json`). |
| `iterations` | Per-iteration inner-loop events (`hypotheses_json`, `evidence_tools_json`, `tool_trace_json`, `contract_score`, auditor findings). |
| `frontier_checkpoints` | Verified `self` and `reference` frontier checkpoints with `options_fingerprint` and compressed blobs/prefix offsets. |
| `expert_runs` / `expert_ticks` | Ingested reference human run summaries (`expert_ticks` is empty by default and unused). |
| `llm_cost_rates` | Optional per-model token pricing overrides. |

Read-only SQL queries from LLM tools are guarded by [`sql_guard.py`](lox/db/sql_guard.py) (`SELECT`-only, external access disabled).

---

## 6. Repository Layout

```text
crates/lox-core/src/            # PyO3 Rust kernels (lib.rs, path.rs, replay.rs)
lox/
├── analytics/unsupervised.py   # HazardCliffs, TransitionDAG, delta-debug & belief audit
├── author/                     # llm_client, parsing, prompts, roles, workspace_tools, tools/frontier_tools
├── core/                       # checkpoints.py, records.py (RunRecord, byte offsets, policy_hash)
├── datasets/                   # symbols.py, wiki.py, download_experts.py
├── db/                         # schema.py, sql_guard.py, run_store.py
├── engine/                     # archive.py, counterfactual.py, evalue_gate.py, frontier_store.py,
│                               # frontier.py, orchestrator.py, reference_recorder.py
├── env/                        # actions.py, base.py, grid_utils.py, harness.py, memory.py,
│                               # state.py, types.py, nethack/adapter.py, benchmarks/nethack_scenarios.py
├── lang/                       # bundle.py, compiler.py, contracts_check.py, instrument.py,
│                               # sandbox.py, starter.py, validate.py, validator.py
├── runner/pool.py              # Persistent multi-process NLE evaluation pool
└── ui/console.py               # Thread-safe compact ANSI console UI
scripts/
├── run_lox.py                  # Main CLI entrypoint for LOX synthesis campaigns
├── status_lox.py               # Read-only campaign status & telemetry inspector
├── record_reference_checkpoints.py  # Optional verified reference checkpoint recorder
├── reset_clean.py              # Clean reset (preserves wiki, expert_runs & reference checkpoints)
├── download_experts.py         # Populate expert_runs in DuckDB
├── build_wiki_db.py            # Build data/wiki_index.db from NetHackWiki XML + Guidebook 3.6.6
└── build_core.sh               # Rebuild & install lox_core PyO3 wheel (--release)
tests/                          # Unit, NLE harness, Rust, DB, counterfactual & orchestrator tests
```

---

## 7. Installation, Verification & CLI Workflows

### 1. Install Dependencies, Build Rust Core & Run All Gates

```bash
uv sync
./scripts/build_core.sh
cargo test --manifest-path crates/lox-core/Cargo.toml
uv run ruff check .
uv run ruff format --check .
uv run pyright lox/
uv run pytest -v
```

### 2. Optional One-Time Knowledge Setup

```bash
# Build offline NetHackWiki + NetHack 3.6.6 Guidebook FTS5 index (data/wiki_index.db)
uv run python scripts/build_wiki_db.py --download-xml

# Populate real expert_runs summaries in DuckDB
uv run python scripts/download_experts.py --max-ascensions 1000 --fetch-dumplogs 25
```

### 3. Run or Resume a LOX Campaign

Set `OPENROUTER_API_KEY` (or your chosen provider key) in `.env`:

```bash
# Start fresh or auto-resume from last completed generation + 1
uv run python scripts/run_lox.py \
  --provider openrouter \
  --model z-ai/glm-5.3-flash:nitro \
  --workers 8 \
  --generations 25

# Optionally use a stronger Strategist model while keeping a fast Coder model
uv run python scripts/run_lox.py \
  --provider openrouter \
  --model z-ai/glm-5.3-flash:nitro \
  --strategist-model <strategist-model> \
  --workers 8 \
  --generations 40
```

### 4. Read-Only Campaign Telemetry Check

```bash
uv run python scripts/status_lox.py --db-path data/lox.duckdb --recent-gens 15
```
