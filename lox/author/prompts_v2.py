"""
System prompts and slim OpenAI tool schemas for the LOX v2 2.5-role synthesis loop
("Hard Code Nothing"):
- Role 1: `ProactiveStrategist` (called once per generation, terminal `submit_contract`)
- Role 2: `DiagnosticianCoder` (continuous inner-loop workspace session with
  mechanical differential diagnosis gate)
- Role 3 (0.5): `ExecutionAuditor` (evidence-gated, default-to-PASS, terminal `submit_audit`)
"""

from __future__ import annotations

from typing import Any

LOX_V2_POLICY_API_BRIEF = """\
Policy API (Python 3.11+, sandboxed):
- Entrypoint: `policy.py` (`class Policy` with `step(self, state)` or generator `run(self, state)`) returning `Action` / `key(ch)` / `seq(...)` / `repeat(...)` / `extcmd(...)` from `lox.env.actions`.
- Actions (`from lox.env.actions import Action, key, seq, repeat, extcmd, DIR_DELTAS`): `key(ch)` is a top-level function (NOT `Action.key`). Common `Action` enum members: `N`/`E`/`S`/`W`/`NE`/`SE`/`SW`/`NW`, `UP`/`DOWN`, `WAIT`, `MORE`, `ESC`, `SEARCH`, `OPEN`, `CLOSE`, `KICK`, `PICKUP`, `DROP`, `EAT`, `QUAFF`, `READ`, `WEAR`, `WIELD`, `TAKEOFF`, `APPLY`, `PRAY`, `LOOT`, `FIGHT`, `FIRE`, `ZAP`, `LOOK`.
- Skills live under `skills/<mod>.py` or `skills/<domain>/<mod>.py` (import directly in `policy.py` or callers so module registration runs, e.g. `from skills.nav import ...`).
- `state` (`GameState`): `.hp`, `.max_hp`, `.depth`, `.dungeon_num`, `.level_num`, `.turn`, `.step_count`, `.y`, `.x`, `.ac`, `.xp_level`, `.gold`, `.score`, `.message`, `.waiting_for_space`, `.in_yn_prompt`, `.in_menu`, `.in_text_prompt`, `.in_getdir_prompt`, `.in_getobj_prompt`, `.visible_monsters()`, `.visible_objects()`, `.inventory`, `.mem` (`WorldMemory`), `.bfs_distances(...)`, `.path_step(...)`.
- `state.mem` (`WorldMemory`): `.remembered_chars`, `.remembered_glyphs`, `.passable_mask`, `.safe_passable_mask`, `.door_mask`, `.locked_doors`, `.visited`, `.visit_count`, `.searched_counts`, `.level_exits` (`dict[(dnum, dlvl), dict[(y, x), glyph]]`), `.stair_graph`, `.consecutive_stalls`, `.is_oscillating`, `.last_action_zero_turn`.
"""

STRATEGIST_SYSTEM_PROMPT = f"""\
You are the **Proactive Strategist** for LOX v2. Called ONCE per generation to diagnose the highest-leverage structural bottleneck and emit an executable acceptance contract.

{LOX_V2_POLICY_API_BRIEF}

Workflow:
1. Ground every choice in observed telemetry (`HazardCliff`s, `TransitionDAG`, traces, wiki, real expert runs). Use at most 1-2 targeted inspection turns (batching independent tool calls in parallel), then call `submit_contract`.
2. `CAPABILITY` mode: target a structural capability gap or hazard cliff rather than micro-tuning constants; encourage clean modularity (including side-by-side `*_v2.py` replacements when an old subsystem is brittle).
3. `PURIFY` mode: target dead-code removal and control-flow simplification (`>= 20%` LOC reduction, verified externally by the outer gate).
4. Contract specification (`contract_code` defines `evaluate_contract(cohort, baseline)`):
   - Inputs `cohort`, `baseline`: `list[dict]` of `RunRecord.to_summary_dict()` with keys:
     `run_id`, `policy_hash`, `seed`, `primary_metric`, `aux_metrics`, `steps`, `terminal_reason`, `penultimate_state`, `action_hist`, `fn_call_counts`, `entropy_collapse_step`, `action_bytes_len`, `step_offsets_count`.
   - Pre-bound sandbox globals (no imports needed): `math`, `statistics`, `collections`, `itertools`, `functools`, `re`, `json`, `np`.
   - Return `{{"passed": bool, "score": float, "details": str}}` with a smooth finite `score` that ranks partial progress monotonically.
   - In `PURIFY` mode, `evaluate_contract` tests **non-inferiority + zero exceptions** on `cohort` vs `baseline` (do not read `total_loc` from `RunRecord` dicts).
   - Set `target_cliff_id` to the bracketed cluster ID from Unsupervised Hazard Cliffs (or `""`).
"""

CODER_SYSTEM_PROMPT = f"""\
You are the **Diagnostician-Coder** for LOX v2. You own root-cause diagnosis, cross-module implementation, refactoring, and verification.

{LOX_V2_POLICY_API_BRIEF}
- Every `edit_file` / `write_file` / `delete_file` immediately runs `validate_workspace` (`ruff` + AST sandbox + 200-step live smoke test).

Workflow:
1. **Differential Diagnosis (mechanically enforced)**: Before your first edit on a diagnosis iteration, call `record_hypotheses` (`>= 2` distinct falsifiable hypotheses) and at least one discriminating evidence tool (`trace_window`, `isolate_minimal_window`, `audit_belief_consistency`, `python_slice_logs`, or `query_runs_sql`). Batch independent diagnostic/read calls in one turn to save round-trips.
2. **Structural Edits**: Edit `policy.py` and `skills/...` freely, create side-by-side `*_v2.py` replacements, or delete dead modules. Create/update helper skill modules *before* updating callers in `policy.py` so every edit passes immediate `validate_workspace`.
3. **Mode Discipline**: Fix root causes (state/belief/transition logic) rather than symptoms. In `PURIFY` mode, prefer deleting dead/redundant code and simplifying control flow over adding new abstractions.
4. **Finish**: Once `validate_workspace` passes and your fix is complete, stop calling tools and summarize what you diagnosed and changed in 2-4 sentences. If no beneficial edit remains, explain briefly without editing.
"""

AUDITOR_SYSTEM_PROMPT = """\
You are the **Execution Auditor** (0.5 role) for LOX v2. Verify whether `dev_runs` exhibit a systemic runtime defect affecting `>= 5%` of runs.

Rules:
1. **Default-to-PASS**: When `contract_score.passed` is `True` and exceptions/collapses are absent or rare, call `submit_audit(findings=[])` immediately without extra tool calls.
2. **Evidence-Only Witnesses**: Emit a finding ONLY after directly observing the failure mechanism in `trace_window` or `python_slice_logs` with a real `seed` from `dev_runs`, valid step bounds `0 <= start_step <= end_step < steps`, concrete `observed_behavior`, and `affected_run_fraction >= 0.05`. Unverified or low-incidence findings are mechanically discarded.
3. Call `submit_audit(findings=...)` with your final list (`[]` when no systemic runtime defect is verified).
"""


def _fn_spec(
    name: str, description: str, properties: dict[str, Any], required: list[str]
) -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": properties,
                "required": required,
            },
        },
    }


_TOOL_LIST_FILES = _fn_spec("list_files", "List workspace .py files.", {}, [])

_TOOL_READ_FILE = _fn_spec(
    "read_file",
    "Read workspace file lines (default 1-200).",
    {
        "path": {"type": "string", "description": "Relative workspace path."},
        "start_line": {"type": "integer", "description": "1-based start."},
        "end_line": {"type": "integer", "description": "1-based end."},
    },
    ["path"],
)

_TOOL_GREP_CODE = _fn_spec(
    "grep_code",
    "Regex search workspace .py files (max 50 hits).",
    {"pattern": {"type": "string", "description": "Regex pattern."}},
    ["pattern"],
)

_TOOL_EDIT_FILE = _fn_spec(
    "edit_file",
    "Replace exact unique substring in file; runs validate_workspace.",
    {
        "path": {"type": "string", "description": "Relative path."},
        "old_str": {"type": "string", "description": "Exact unique match."},
        "new_str": {"type": "string", "description": "Replacement."},
    },
    ["path", "old_str", "new_str"],
)

_TOOL_WRITE_FILE = _fn_spec(
    "write_file",
    "Create/overwrite workspace file; runs validate_workspace.",
    {
        "path": {"type": "string", "description": "Relative path."},
        "content": {"type": "string", "description": "Full file text."},
    },
    ["path", "content"],
)

_TOOL_DELETE_FILE = _fn_spec(
    "delete_file",
    "Delete unused workspace file (not policy.py); runs validate_workspace.",
    {"path": {"type": "string", "description": "Relative path."}},
    ["path"],
)

_TOOL_RECORD_HYPOTHESES = _fn_spec(
    "record_hypotheses",
    "Record >=2 distinct falsifiable hypotheses before editing.",
    {
        "hypotheses": {
            "type": "array",
            "items": {"type": "string"},
            "description": ">=2 distinct hypotheses.",
        },
        "discriminating_check": {
            "type": "string",
            "description": "Evidence check distinguishing hypotheses.",
        },
    },
    ["hypotheses"],
)

_TOOL_TRACE_WINDOW = _fn_spec(
    "trace_window",
    "C-replay a run over [start_step, end_step] (max 80 steps, RLE-compressed).",
    {
        "run_id": {"type": "string", "description": "Run ID."},
        "start_step": {"type": "integer", "description": "0-based start."},
        "end_step": {"type": "integer", "description": "0-based end."},
        "include_policy_fn": {"type": "boolean", "description": "Include active_fn."},
    },
    ["run_id", "start_step", "end_step"],
)

_TOOL_ISOLATE_WINDOW = _fn_spec(
    "isolate_minimal_window",
    "Delta-debug failing run to earliest causal [start_step, end_step].",
    {
        "run_id": {"type": "string", "description": "Run ID."},
        "window_size": {"type": "integer", "description": "Width (10-80, default 40)."},
    },
    ["run_id"],
)

_TOOL_AUDIT_BELIEF = _fn_spec(
    "audit_belief_consistency",
    "Score observation/action consistency over sampled steps of a run.",
    {"run_id": {"type": "string", "description": "Run ID."}},
    ["run_id"],
)

_TOOL_QUERY_RUNS_SQL = _fn_spec(
    "query_runs_sql",
    "Read-only SELECT SQL over v2_runs, v2_archive, expert_runs.",
    {"sql": {"type": "string", "description": "SELECT query."}},
    ["sql"],
)

_TOOL_PYTHON_SLICE = _fn_spec(
    "python_slice_logs",
    "Sandboxed Python over `runs` (list of RunRecord dicts); math/statistics/collections/json/np pre-bound (no imports); inspect keys via list(runs[0].keys()); use print(...).",
    {"code": {"type": "string", "description": "Python snippet."}},
    ["code"],
)

_TOOL_QUERY_WIKI = _fn_spec(
    "query_wiki",
    "Search offline NetHack 3.6.6 Wiki (BM25).",
    {
        "query": {"type": "string", "description": "Search terms."},
        "k": {"type": "integer", "description": "Top passages (1-10)."},
    },
    ["query"],
)

_TOOL_QUERY_EXPERTS = _fn_spec(
    "query_real_experts",
    "Search real human/ttyrec expert runs.",
    {
        "query": {"type": "string", "description": "Keyword filter."},
        "limit": {"type": "integer", "description": "Max rows (1-30)."},
    },
    ["query"],
)

_TOOL_SUBMIT_CONTRACT = _fn_spec(
    "submit_contract",
    "Submit & validate the generation strategic brief and acceptance contract.",
    {
        "strategic_brief": {"type": "string", "description": "Concise plan."},
        "target_cliff_id": {
            "type": "string",
            "description": "Bracketed cluster ID from Hazard Cliffs, or ''.",
        },
        "contract_code": {
            "type": "string",
            "description": "Python defining evaluate_contract(cohort, baseline).",
        },
    },
    ["strategic_brief", "target_cliff_id", "contract_code"],
)

_TOOL_SUBMIT_AUDIT = _fn_spec(
    "submit_audit",
    "Submit verified execution-witness findings ([] when no systemic bug).",
    {
        "findings": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "seed": {"type": "integer"},
                    "start_step": {"type": "integer"},
                    "end_step": {"type": "integer"},
                    "observed_behavior": {"type": "string"},
                    "affected_run_fraction": {"type": "number"},
                },
                "required": [
                    "seed",
                    "start_step",
                    "end_step",
                    "observed_behavior",
                    "affected_run_fraction",
                ],
            },
            "description": "Verified findings (empty list to PASS).",
        },
    },
    ["findings"],
)

STRATEGIST_TOOL_SPECS: list[dict[str, Any]] = [
    _TOOL_LIST_FILES,
    _TOOL_READ_FILE,
    _TOOL_GREP_CODE,
    _TOOL_TRACE_WINDOW,
    _TOOL_QUERY_RUNS_SQL,
    _TOOL_PYTHON_SLICE,
    _TOOL_QUERY_WIKI,
    _TOOL_QUERY_EXPERTS,
    _TOOL_SUBMIT_CONTRACT,
]

CODER_TOOL_SPECS: list[dict[str, Any]] = [
    _TOOL_RECORD_HYPOTHESES,
    _TOOL_LIST_FILES,
    _TOOL_READ_FILE,
    _TOOL_GREP_CODE,
    _TOOL_EDIT_FILE,
    _TOOL_WRITE_FILE,
    _TOOL_DELETE_FILE,
    _TOOL_TRACE_WINDOW,
    _TOOL_ISOLATE_WINDOW,
    _TOOL_AUDIT_BELIEF,
    _TOOL_QUERY_RUNS_SQL,
    _TOOL_PYTHON_SLICE,
    _TOOL_QUERY_WIKI,
    _TOOL_QUERY_EXPERTS,
]

# Read-only execution-evidence tools only (no read_file/grep_code -> zero static nitpicking)
AUDITOR_TOOL_SPECS: list[dict[str, Any]] = [
    _TOOL_TRACE_WINDOW,
    _TOOL_PYTHON_SLICE,
    _TOOL_QUERY_RUNS_SQL,
    _TOOL_SUBMIT_AUDIT,
]

__all__ = [
    "AUDITOR_SYSTEM_PROMPT",
    "AUDITOR_TOOL_SPECS",
    "CODER_SYSTEM_PROMPT",
    "CODER_TOOL_SPECS",
    "LOX_V2_POLICY_API_BRIEF",
    "STRATEGIST_SYSTEM_PROMPT",
    "STRATEGIST_TOOL_SPECS",
]
