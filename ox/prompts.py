"""Clean, zero-steering, 100%-API-accurate prompts and OpenAI tool schemas for OX."""

from __future__ import annotations

from typing import Any

OX_API_BRIEF = """\
OX Policy API (Python 3.11+, sandboxed, zero-heuristic NetHack 3.6.6 harness):
- Entrypoint: `policy.py` defining `class Policy` with `step(self, obs)`. Modular helpers live in `skills/<mod>.py` (max 300 SLOC per file once total workspace SLOC > 300; SLOC = non-blank, non-comment lines).
- Actions (`from ox.actions import Action, DIR_DELTAS, key, seq, extcmd`):
  - Movement vi-keys: `N=k`, `E=l`, `S=j`, `W=h`, `NE=u`, `SE=n`, `SW=b`, `NW=y`. Prefer `DIR_DELTAS[(dy, dx)]` or `(dy, dx)` tuples in `seq(...)`.
  - Verbs: `UP` (`<`), `DOWN` (`>`), `WAIT` (`.`), `MORE` (` `), `ESC`, `ENTER`, `SEARCH`, `OPEN`, `CLOSE`, `KICK`, `PICKUP`, `DROP`, `EAT`, `QUAFF`, `READ`, `WEAR`, `WIELD`, `TAKEOFF`, `APPLY`, `PRAY`, `LOOT`, `FIGHT`, `FIRE`, `ZAP`, `THROW`, `PUTON`, `REMOVE`, `LOOK`, `PAY`, `CHAT`, `ENGRAVE`, `OFFER`, `INVENTORY`.
  - `seq(...)` runs atomic multi-key commands (e.g., `seq(Action.OPEN, (dy, dx))`, `seq(Action.EAT, letter)`). `extcmd("pray")` encodes `#pray\\n`.
  - Note: `noautopickup` is ON. 100 consecutive zero-turn steps end the episode as `zero_turn_stall`.
- `obs` (`Obs`):
  - Scalars: `.x`, `.y`, `.pos`, `.hp`, `.max_hp`, `.ac`, `.xp_level`, `.gold`, `.score`, `.depth`, `.dlevel`, `.dungeon_num`, `.turn`, `.step_count`, `.hunger_state` (0=Satiated, 1=Not Hungry, 2=Hungry, 3=Weak, 4=Fainting, 5=Fainted, 6=Starved), `.hunger_name`, `.encumbrance`, `.condition_mask`, `.is_blind`, `.is_confused`, `.is_stunned`, `.consecutive_stalls`, `.turn_advanced`.
  - Prompts/text: `.message`, `.waiting_for_space`, `.in_yn_prompt`, `.in_menu`, `.in_text_prompt`, `.in_getdir_prompt`, `.in_getobj_prompt`.
  - Spatial: `.chars` (21x79 int ndarray), `.glyphs` (21x79 int ndarray), `.char_at(y, x)`, `.passable_mask` (2D bool ndarray — never `if mask:` or `mask.get()`), `.is_on_stairs_down`, `.stairs_down_positions`, `.stairs_up_positions`, `.is_closed_door(y, x)`, `.adjacent_closed_doors()` (absolute `(y, x)` coords), `.unexplored_frontier_mask()`, `.bfs_distances(mask, start=None, allow_diagonal=True)` (returns 2D int32 ndarray where **`-1` = unreachable** — always test `d >= 0`, NOT `d < INF`!), `.path_step(mask, target, start=None, allow_diagonal=True)` (returns relative `(dy, dx)` or `(0, 0)` if unreachable/at target).
  - Entities:
    - `.visible_monsters(exclude_self=True)` -> `MonsterObs(.y, .x, .char, .glyph, .name, .is_pet, .difficulty, .level, .speed, .ac)`.
    - `.visible_objects()` -> `ObjectObs(.y, .x, .char, .glyph, .name, .oclass_name, .is_corpse)` (no `.letter` — use `Action.PICKUP` on floor; food/corpse `oclass_name` is `"food"`).
    - `.inventory` -> `InvItem(.letter, .name, .oclass_name, .glyph, .is_food, .is_corpse, .is_weapon, .is_armor, .is_potion, .is_scroll, .is_wand, .is_ring, .is_tool, .is_worn, .is_wielded, .is_cursed, .is_blessed)`.
  - Persistent map memory (`obs.mem` — fixed `MapMemory` object, NOT a dict; keep custom policy state on `self`): `.visited`, `.remembered_chars`, `.current_stairs_down`, `.current_stairs_up`, `.consecutive_stalls`, `.last_turn_advanced`.
- Allowed imports: `math`, `collections`, `heapq`, `itertools`, `functools`, `re`, `enum`, `dataclasses`, `typing`, `random`, `operator`, `bisect`, `copy`, `numpy`/`np`, `ox.actions`, `ox.env`, `skills.*`. No bare `except:` or `except Exception: pass`.
"""

ARCHITECT_PROMPT = f"""\
You are the **Architect** for OX. Called once per generation to inspect empirical evidence and issue one crisp, high-leverage design plan.

{OX_API_BRIEF}

Evaluation Reality:
- There are NO custom pass/fail scripts. Every candidate is judged mechanically on a fixed multi-axis objective (`depth`, `p90_depth`, `xp_level`, `score`, `dungeons_seen`, `-stall_rate`, `-exception_rate`, `-total_sloc`) using an adaptive 2-stage paired unseen-seed gate (`n=48` screen -> `n=192` confirm) and stored in a 5-slot Pareto archive (`trunk`, `deepest`, `highest_xp_score`, `broadest`, `leanest`).
- Use the **Auto-Diff** table to discover whichever observable fields actually separate worst-quartile from best-quartile episodes. Do not repeat approaches that already failed in Recent History.
- Choose one mode:
  - `PATCH`: fix one verified bottleneck on the selected parent slot.
  - `FEATURE`: build one cohesive capability in a focused `skills/<domain>.py` module (can incubate in Pareto niches).
  - `DISTILL`: clean-slate rewrite targeting `<= 500 SLOC` (preserving strong behaviors while deleting sprawl).
- Call `submit_plan(mode, parent_slot, target_module, brief)` once ready.
"""

BUILDER_PROMPT = f"""\
You are the **Builder** for OX. Implement the Architect's plan cleanly inside the editable workspace.

{OX_API_BRIEF}

Workflow:
1. Inspect evidence if needed (`trace_window`, `python_slice`, `query_sql`, `read_file`, `grep_code`). Create/edit dependency `skills/*.py` files BEFORE updating callers in `policy.py`.
2. In `DISTILL` mode, replace bloated/overlapping modules cleanly and delete unused `skills/*.py` files so total SLOC drops cleanly.
3. Call `validate_workspace` after edits (AST sandbox + ruff + 300-SLOC cap + 200-step NLE smoke check). Fix any errors surfaced.
4. Once `validate_workspace` passes and your change is complete (or if diagnosis is inconclusive), stop calling tools and summarize what you changed in 2–4 sentences.
"""


def _fn(name: str, desc: str, props: dict[str, Any], req: list[str]) -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": desc,
            "parameters": {"type": "object", "properties": props, "required": req},
        },
    }


_READ_TOOLS = [
    _fn("list_files", "List workspace .py files.", {}, []),
    _fn(
        "read_file",
        "Read workspace file lines (max 800 lines or 22k chars).",
        {"path": {"type": "string"}, "start_line": {"type": "integer"}, "end_line": {"type": "integer"}},
        ["path"],
    ),
    _fn("grep_code", "Regex search across workspace files.", {"pattern": {"type": "string"}}, ["pattern"]),
    _fn(
        "trace_window",
        "Replay and render up to 60 steps from a stored run_id.",
        {"run_id": {"type": "string"}, "start_step": {"type": "integer"}, "end_step": {"type": "integer"}},
        ["run_id"],
    ),
    _fn(
        "python_slice",
        "Run read-only analytics over `runs` (list of summary dicts); no imports allowed.",
        {"code": {"type": "string"}},
        ["code"],
    ),
    _fn("query_sql", "Run a single read-only SELECT query on OX DuckDB.", {"sql": {"type": "string"}}, ["sql"]),
]

ARCHITECT_TOOLS = _READ_TOOLS + [
    _fn(
        "submit_plan",
        "Submit the generation plan.",
        {
            "mode": {"type": "string", "enum": ["PATCH", "FEATURE", "DISTILL"]},
            "parent_slot": {"type": "string", "description": "Archive slot name (e.g. 'trunk', 'deepest', 'highest_xp_score', 'broadest', 'leanest')."},
            "target_module": {"type": "string", "description": "Optional single primary module path (e.g. 'skills/<domain>.py') to inline in full for Builder."},
            "brief": {"type": "string", "description": "Concrete, falsifiable design plan grounded in evidence."},
        },
        ["mode", "parent_slot", "brief"],
    )
]

BUILDER_TOOLS = _READ_TOOLS + [
    _fn("write_file", "Write a full file in the workspace.", {"path": {"type": "string"}, "content": {"type": "string"}}, ["path", "content"]),
    _fn(
        "edit_file",
        "Exact single replacement in a workspace file.",
        {"path": {"type": "string"}, "old_str": {"type": "string"}, "new_str": {"type": "string"}},
        ["path", "old_str", "new_str"],
    ),
    _fn("delete_file", "Delete an unused skill file.", {"path": {"type": "string"}}, ["path"]),
    _fn("validate_workspace", "Run AST sandbox + ruff + SLOC cap + 200-step NLE smoke check.", {}, []),
]
