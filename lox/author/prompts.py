"""
System prompts and slim OpenAI tool schemas for the LOX 2.5-role synthesis loop
("Hard Code Nothing"):
- Role 1: `ProactiveStrategist` (called once per generation, terminal `submit_contract`)
- Role 2: `DiagnosticianCoder` (continuous inner-loop workspace session with
  mechanical differential diagnosis gate, explicit `validate_workspace`, and `revert_workspace`)
- Role 3 (0.5): `ExecutionAuditor` (opt-in via `--enable-llm-auditor`, evidence-gated Default-to-PASS, terminal `submit_audit`)
"""

from __future__ import annotations

from typing import Any

LOX_POLICY_API_BRIEF = """\
Policy API & Runtime Facts (Python 3.11+, sandboxed, zero-heuristic harness):
- Entrypoint: `policy.py` (`class Policy` with `step(self, state)` or generator `run(self, state)`, plus optional `observe_only(self, state)` warm-up hook). You may keep a single-file `policy.py` or organize into `skills/<mod>.py` / `skills/<domain>/<mod>.py` (max depth 2; all non-`__init__.py` skill files load automatically in dependency order; **`skills/**/__init__.py` is ignored—never edit it**).
- Actions (`from lox.env.actions import Action, key, seq, repeat, extcmd, DIR_DELTAS`):
  - `key(ch)` is a top-level function (NOT `Action.key`).
  - `DIR_DELTAS` is `dict[(dy, dx), Action]` in `(row, col)` order: `(-1,0):N`, `(0,1):E`, `(1,0):S`, `(0,-1):W`, `(-1,1):NE`, `(1,1):SE`, `(1,-1):SW`, `(-1,-1):NW`, `(0,0):WAIT`. (Vi-keys are `k=N, l=E, j=S, h=W, u=NE, n=SE, b=SW, y=NW` — NOT `'n'/'e'/'s'/'w'`! Always prefer `DIR_DELTAS` or `(dy, dx)` tuples.)
  - `seq(...)` runs atomic multi-key commands in one step (accepts `Action`, chars, strings, or `(dy, dx)` relative direction deltas — e.g. `seq(Action.EAT, letter)`, `seq(Action.OPEN, (dy, dx))`, `seq(Action.KICK, (dy, dx))`, `seq(Action.FIGHT, (dy, dx))`) and auto-aborts cleanly if the command fails in 0 turns. Passing absolute `(y, x)` coordinates instead of `(dy, dx)` silently maps to `Action.WAIT`, and passing a non-direction `Action`/item to `Action.FIGHT` causes `"Invalid direction for 'F' prefix."`.
  - Common `Action` members: `N`/`E`/`S`/`W`/`NE`/`SE`/`SW`/`NW`, `UP`/`DOWN`, `WAIT`, `MORE`, `ESC`, `SEARCH`, `OPEN`, `CLOSE`, `KICK`, `PICKUP`, `DROP`, `EAT`, `QUAFF`, `READ`, `WEAR`, `WIELD`, `TAKEOFF`, `APPLY`, `PRAY`, `LOOT`, `FIGHT`, `FIRE`, `ZAP`, `LOOK`, `PUTON`, `REMOVE`, `THROW`, `ENGRAVE`, `PAY`, `CHAT`, `OFFER`.
- Harness semantics: `noautopickup` is ON; `--More--` is auto-dismissed (`auto_dismiss_more=True`); interactive prompts (`in_yn_prompt`/`in_getobj_prompt`/`in_getdir_prompt`/`in_text_prompt`/`in_menu`) linger 3 steps (16 for menus) before harness aborts them; 100 consecutive zero-turn steps end the run as `zero_turn_stall`.
- `state` (`GameState`):
  - Vitals/status: `.hp`, `.max_hp`, `.ac`, `.xp_level`, `.gold`, `.score`, `.depth`, `.dungeon_num`, `.branch_name`, `.in_mines`, `.in_sokoban`, `.in_quest`, `.in_gehennom`, `.in_planes`, `.in_shop`, `.near_shopkeep`, `.level_num`, `.turn`, `.step_count`, `.y`, `.x`, `.pos`, `.hunger_state` (`0=Satiated, 1=Not Hungry, 2=Hungry, 3=Weak, 4=Fainting, 5=Fainted, 6=Starved`), `.hunger_name`, `.encumbrance`, `.encumbrance_name`, `.is_blind`, `.is_confused`, `.is_stunned`, `.is_food_poisoned`, `.is_hallucinating`, `.is_levitating`, `.turn_advanced`, `.consecutive_stalls`.
  - Messages/prompts: `.message`, `.recent_messages` (`list[(turn, dlvl, msg)]`), `.waiting_for_space`, `.in_menu`, `.in_pager`, `.in_count_prompt`, `.menu_title`, `.menu_items`, `.in_yn_prompt`, `.in_text_prompt`, `.in_getdir_prompt`, `.in_getobj_prompt`, `.tty_lines`, `.tty_text`.
  - Spatial/pathing (C-LUT / Rust accelerated): `.stairs_down_pos`, `.stairs_down_positions`, `.stairs_up_pos`, `.is_on_stairs_down`, `.unexplored_frontier_mask(passable_mask=None, include_doors=True)`, `.adjacent_closed_doors()` (returns **absolute `(y, x)` map coords**—convert to `(y - state.y, x - state.x)` before passing to `seq(Action.OPEN, ...)`!), `.is_closed_door(y, x)`, `.is_boulder(y, x)`, `.boulder_positions`, `.trap_mask`, `.terrain_at(y, x)` (returns descriptive names like `"closed door"`, `"open door"`, `"floor"`, NEVER ASCII chars—use `.char_at(y, x)` for glyphs; note `'!'` is a potion, not a door), `.char_at(y, x)`, `.passable_mask`, `.safe_passable_mask`, `.bfs_distances(mask, start=None, allow_diagonal=True, no_diag=None)` (`mask` is the **walkable passable mask** such as `state.safe_passable_mask`, NOT the target/frontier mask—to reach the nearest frontier tile, compute `dists = state.bfs_distances(state.safe_passable_mask)` then filter `(dists >= 0) & state.unexplored_frontier_mask()`), `.path_step(mask, target, start=None, allow_diagonal=True, no_diag=None)` (ALWAYS returns a relative `(dy, dx)` tuple—`(0, 0)` when unreachable or already at target, NEVER `None` and NEVER an `Action` enum; check `step != (0, 0)` before returning or matching `DIR_DELTAS`).
  - Entities & native C symbol tables:
    - `.visible_monsters(exclude_self=True)` / `.adjacent_monsters(exclude_pets=True)` -> `VisibleMonster(.y, .x, .name, .char, .is_pet, .is_statue, .is_invisible, .is_detected, .info)` where `.info` is `MonsterInfo(.level, .difficulty, .speed, .ac, .mr, .nutrition, .is_hostile, .is_peaceful, .is_shopkeep, .flies, .is_poisonous, .is_acidic, .is_undead, .is_domestic, .conveys_fire_res, .conveys_poison_res, ...)` (note: `.is_pet` is on `VisibleMonster`, NOT `MonsterInfo`).
    - `.visible_objects()` / `.objects_here()` -> `VisibleObject(.y, .x, .name, .char, .is_corpse, .corpse_monster, .info)` where `.info` is `ObjectInfo(.name, .oclass, .oclass_name, .char, .weight, .cost, .delay, .oprop)` (note: `VisibleObject` has **NO `.letter`** attribute—use `Action.PICKUP` with no letter for floor items; only `InventoryItem` has `.letter`; food/corpse `oclass_name` is `"food"`, NOT `"comestible"`).
    - `.inventory` -> `InventoryItem(.letter, .name, .char, .oclass, .oclass_name, .quantity, .charges, .is_lit, .is_greased, .erosion, .unpaid_price, .is_food, .is_corpse, .is_weapon, .is_armor, .is_potion, .is_scroll, .is_wand, .is_ring, .is_tool, .is_worn, .is_wielded, .is_quivered, .is_blessed, .is_uncursed, .is_cursed, .is_for_sale, .enchantment, .info, .corpse_monster)`.
    - Static C lookups: `state.monster_info_by_name(name)`, `state.object_info_by_name(name)`.
- `state.mem` (`WorldMemory` — fixed object, NOT a dict; never call `state.mem.get(...)` or store custom attrs on `state.mem`, keep policy state on `self`): `.remembered_chars`, `.remembered_glyphs`, `.passable_mask`, `.safe_passable_mask`, `.door_mask`, `.locked_doors`, `.shop_tiles`, `.visited`, `.visit_count`, `.searched_counts`, `.level_exits` (`dict[(dnum, dlvl), dict[(y, x), glyph]]`), `.stair_graph`, `.consecutive_stalls`, `.is_oscillating`, `.last_action_zero_turn` (note: all `*_mask` and `.visited` fields are 2D `numpy.ndarray`s — use `arr is not None` / `.any()` / `arr[y, x]`, never `if arr:` or `arr.get(...)`).
- Sandbox & validation: Allowed stdlib (`math`, `collections`, `heapq`, `itertools`, `functools`, `re`, `enum`, `dataclasses`, `typing`, `random`, `operator`, `bisect`, `copy`) + `numpy`. Broad `except:` / `except Exception:` swallowing is rejected—catch specific exceptions or fix the root cause so bugs fail fast.
"""

STRATEGIST_SYSTEM_PROMPT = f"""\
You are the **Proactive Strategist** for LOX. Called ONCE per generation to diagnose the highest-leverage structural bottleneck and emit an executable acceptance contract.

{LOX_POLICY_API_BRIEF}

- Outer Gate Reality:
  - At the end of this generation, top inner checkpoints are evaluated on strictly unseen paired seeds from `step = 0` by an anytime-valid sequential E-value gate measuring **`primary_metric`** with zero exceptions (`PURIFY` tests non-inferiority + `>= 10%` SLOC reduction, where SLOC = non-blank, non-comment lines).
- Align your strategic brief and `evaluate_contract` with what genuinely unlocks higher `primary_metric` (on `HOT` track, stepping-stone structural capabilities are welcome when they clearly remove a verified blocker to `primary_metric`). Never optimize disconnected proxies.

Workflow:
1. Review the inline Workspace Outline, recent campaign history, hazard cliffs, and representative traces (`read_file`, `trace_window`, `python_slice_logs`, `query_wiki`, `query_real_experts`, and `list_checkpoints` when available in your tool list) before submitting your contract—batch independent inspection calls in Turn 1 so you ALWAYS call `submit_contract` cleanly well before the turn limit.
2. `CAPABILITY` mode: target a structural capability gap or hazard cliff rather than micro-tuning constants; `validate_workspace` enforces a **300 SLOC per-file cap** once total workspace SLOC > 300, so direct large code into focused `skills/<domain>.py` modules and delete obsolete code.
3. `PURIFY` mode: target dead-code removal, control-flow simplification, and breaking up oversized monoliths into clean modules (`>= 10%` SLOC reduction, verified externally by the outer gate).
4. Contract specification (`contract_code` defines `evaluate_contract(cohort, baseline)`):
   - Inputs `cohort`, `baseline`: **seed-paired** `list[dict]` of `RunRecord.to_summary_dict()` with keys:
     `run_id`, `policy_hash`, `seed`, `primary_metric`, `aux_metrics`, `steps`, `terminal_reason`, `penultimate_state`, `action_hist`, `fn_call_counts`, `entropy_collapse_step`, `action_bytes_len`, `step_offsets_count`.
   - `penultimate_state` keys: `step`, `turn`, `depth`, `dungeon_num`, `y`, `x`, `hp`, `max_hp`, `ac`, `xp_level`, `score`, `hunger_state`, `gold`, `encumbrance`, `condition_mask`, `inventory`, `last_messages`, `terminal_message`, `how_done`, `death_cause`.
   - Pre-bound sandbox globals (or safe import): `math`, `statistics`, `collections`, `itertools`, `functools`, `re`, `json`, `np`.
   - Return `{{"passed": bool, "score": float, "details": str}}` with a smooth finite `score` ranking partial progress monotonically.
   - In `CAPABILITY` mode, `evaluate_contract(baseline, baseline)["passed"]` MUST be `False` (never emit a contract that already passes on unchanged baseline).
   - In `PURIFY` mode, `evaluate_contract` tests **non-inferiority + zero exceptions** on `cohort` vs `baseline` (do not read `total_loc` from `RunRecord` dicts).
   - Set `target_cliff_id` to the bracketed cluster ID from Unsupervised Hazard Cliffs (or `""`).
"""

CODER_SYSTEM_PROMPT = f"""\
You are the **Diagnostician-Coder** for LOX. You own root-cause diagnosis, implementation, refactoring, and verification.

{LOX_POLICY_API_BRIEF}

Outer Gate & Architecture Freedom:
- Final promotion is decided on strictly unseen paired seeds from `step = 0` on **`primary_metric`** with zero exceptions (or non-inferiority + `>= 10%` SLOC cut in `PURIFY` mode).
- The workspace's current layout is only a starting point—keep `policy.py` and every `skills/*.py` module **<= 300 SLOC** (mechanically enforced by `validate_workspace` whenever total workspace SLOC > 300). As `policy.py` grows past ~180–220 SLOC, extract cohesive subsystems (e.g., `skills/<domain>.py`) instead of cramming or rewriting inside one file, and delete obsolete code:
  ```python
  # skills/nav.py -> def explore_step(state): return Action.SEARCH
  # policy.py     -> from skills.nav import explore_step
  ```

Workflow:
1. **Differential Diagnosis in Turn 1 (mechanically enforced on initial diagnosis / new failure modes)**: When `record_hypotheses` is required, batch `record_hypotheses` (`>= 2` distinct falsifiable hypotheses) + a discriminating evidence tool (`trace_window`, `isolate_minimal_window`, `audit_belief_consistency`, `python_slice_logs`, `query_runs_sql`, or frontier tools when available) + `read_file` **all together in Turn 1** (do not spend Turn 1 on `read_file` alone). On follow-up attempts for the same failure mode, you may edit directly after checking the latest telemetry and auto-attached tail windows.
2. **Evidence & Knowledge Tools**: Use `trace_window` (includes local ASCII map, inventory, hunger/prompt flags, and `active_fn`), frontier tools (`list_checkpoints` / `inspect_checkpoint` / `run_counterfactual`) when available in your tool list (call `run_counterfactual` *after* making candidate edits as a quick sanity check—**it is NOT proof of improvement; never stop early claiming "no regressions" from a small counterfactual**), `query_wiki`, `read_wiki_article`, and `query_real_experts` whenever mechanics or failure causes are unclear.
3. **Clean Batch Edits & Mandatory Validation**: Create/edit dependency `skills/*.py` modules **before** updating callers in `policy.py` (so cross-module validation doesn't fail mid-batch). When renaming/removing a helper in `skills/<mod>.py`, check callers in other `skills/*.py` first (or use `grep_code`). Batch related `edit_file` / `write_file` / `delete_file` calls together, and **always reserve >= 1 turn at the end to call `validate_workspace`** once changes are in place so no edit goes unverified before the turn limit.
4. **Rollback Safety**: If an iteration regresses badly vs. your peak inner checkpoint, call `revert_workspace(target="best")` (or `"parent"`) rather than piling patches onto broken code.
5. **Mode Discipline & Finish**: Fix root causes using native C state/entity fields rather than brittle text hacks. Once `validate_workspace` passes and your fix is complete, stop calling tools and summarize what you diagnosed and changed in 2-4 sentences.
"""

AUDITOR_SYSTEM_PROMPT = """\
You are the **Execution Auditor** (0.5 role) for LOX. Verify whether `dev_runs` exhibit a systemic runtime defect affecting `>= 5%` of runs.

Rules:
1. **Collapse-Aware Default-to-PASS**: When `contract_score.passed` is `True` AND exceptions are 0 AND entropy collapses did not spike relative to baseline, call `submit_audit(findings=[])` immediately without extra tool calls. If exceptions occurred OR collapses spiked OR the contract did not pass, inspect worst/regressed runs before deciding.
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


_TOOL_LIST_FILES = _fn_spec("list_files", "List editable workspace .py files.", {}, [])

_TOOL_READ_FILE = _fn_spec(
    "read_file",
    "Read workspace file lines (default 1-600; max 800 lines or 24,000 chars per call).",
    {
        "path": {"type": "string", "description": "Relative workspace path."},
        "start_line": {"type": "integer", "description": "1-based start."},
        "end_line": {"type": "integer", "description": "1-based end (default 600)."},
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
    "Replace exact unique substring in file (runs fast single-file AST/API check; call validate_workspace when ready).",
    {
        "path": {"type": "string", "description": "Relative path."},
        "old_str": {"type": "string", "description": "Exact unique match."},
        "new_str": {"type": "string", "description": "Replacement."},
    },
    ["path", "old_str", "new_str"],
)

_TOOL_WRITE_FILE = _fn_spec(
    "write_file",
    "Create/overwrite workspace file (runs fast single-file AST/API check; call validate_workspace when ready).",
    {
        "path": {"type": "string", "description": "Relative path."},
        "content": {"type": "string", "description": "Full file text."},
    },
    ["path", "content"],
)

_TOOL_DELETE_FILE = _fn_spec(
    "delete_file",
    "Delete unused workspace file (not policy.py); call validate_workspace when ready.",
    {"path": {"type": "string", "description": "Relative path."}},
    ["path"],
)

_TOOL_VALIDATE_WORKSPACE = _fn_spec(
    "validate_workspace",
    "Run full cross-module ruff lint + AST sandbox/API/except check + 200-step live smoke test on workspace.",
    {},
    [],
)

_TOOL_REVERT_WORKSPACE = _fn_spec(
    "revert_workspace",
    "Revert workspace files cleanly to 'best' inner checkpoint or generation 'parent'.",
    {
        "target": {
            "type": "string",
            "enum": ["best", "parent"],
            "description": "Snapshot to restore ('best' or 'parent').",
        }
    },
    ["target"],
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
    "C-replay a run over [start_step, end_step] (max 80 steps, RLE-compressed, with local ASCII map, inventory, hunger/prompt flags, and warmed-up active_fn).",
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
    "Score observation/action consistency over sampled steps of a run using the actual policy.",
    {"run_id": {"type": "string", "description": "Run ID."}},
    ["run_id"],
)

_TOOL_QUERY_RUNS_SQL = _fn_spec(
    "query_runs_sql",
    "Read-only SELECT SQL over runs, archive, generations, iterations, frontier_checkpoints, expert_runs.",
    {"sql": {"type": "string", "description": "SELECT query."}},
    ["sql"],
)

_TOOL_PYTHON_SLICE = _fn_spec(
    "python_slice_logs",
    "Sandboxed Python over `runs` (list of RunRecord dicts); math/statistics/collections/Counter/defaultdict/json/np pre-bound or safely importable; use print(...).",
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

_TOOL_READ_WIKI_ARTICLE = _fn_spec(
    "read_wiki_article",
    "Read full or paged section of an offline NetHack 3.6.6 Wiki/Guidebook article.",
    {
        "title": {"type": "string", "description": "Exact or partial article title."},
        "section": {
            "type": "string",
            "description": "Optional heading/section filter.",
        },
        "offset": {
            "type": "integer",
            "description": "Character offset for pagination (default 0).",
        },
        "max_chars": {
            "type": "integer",
            "description": "Max characters per page (default 8000).",
        },
    },
    ["title"],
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
        "target_module": {
            "type": "string",
            "description": "Optional single primary module to edit/create (e.g. 'skills/<domain>.py') so Coder inlines it in full alongside policy.py.",
        },
        "target_action": {
            "type": "string",
            "description": "Optional untouched native Action member name to incubate on HOT branch for up to 3 gens without killing immature code.",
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
    _TOOL_ISOLATE_WINDOW,
    _TOOL_QUERY_RUNS_SQL,
    _TOOL_PYTHON_SLICE,
    _TOOL_QUERY_WIKI,
    _TOOL_READ_WIKI_ARTICLE,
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
    _TOOL_VALIDATE_WORKSPACE,
    _TOOL_REVERT_WORKSPACE,
    _TOOL_TRACE_WINDOW,
    _TOOL_ISOLATE_WINDOW,
    _TOOL_AUDIT_BELIEF,
    _TOOL_QUERY_RUNS_SQL,
    _TOOL_PYTHON_SLICE,
    _TOOL_QUERY_WIKI,
    _TOOL_READ_WIKI_ARTICLE,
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
    "LOX_POLICY_API_BRIEF",
    "STRATEGIST_SYSTEM_PROMPT",
    "STRATEGIST_TOOL_SPECS",
]
