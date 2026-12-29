"""Crisp, zero-steering, 100%-API-accurate prompts and tool schemas for OX v2."""

from __future__ import annotations

from typing import Any

OX_API_BRIEF = """\
OX v2 Policy API (Python 3.11+, sandboxed, zero-heuristic NetHack 3.6.6):
- **Composable Option architecture (preferred)**:
  - `policy.py` defines `PARAMS = {name: (default, lo, hi)}` (numeric thresholds/weights tuned automatically by the 0-token Tuner!) and `OPTIONS = [OptA(), OptB(), ...]`.
  - Each Option implements: `name: str`, `can_run(self, obs, mem) -> bool`, `score(self, obs, mem) -> float`, `step(self, obs, mem) -> Action`, optional `done(self, obs, mem) -> bool`.
  - The core scheduler selects the highest-scoring runnable Option (with small commitment bonus) and automatically collects **per-Option telemetry** (activations, `mean_dt`, `mean_dhp`, `move%`, `zturn%`, `osc`, `overrides`).
  - Access tuned parameters via `obs.params["name"]` (or `mem.params["name"]`). Do NOT waste turns guessing magic float thresholds; declare them in `PARAMS` and let the Tuner optimize them!
  - Modular Option files live in `skills/<domain>.py` (max 220 SLOC per file once total workspace SLOC > 300). `class Policy: def step(self, obs)` is also supported if needed.
- **Actions** (`from ox.actions import Action, DIR_DELTAS, key, seq, extcmd`):
  - Movement vi-keys: `N=k`, `E=l`, `S=j`, `W=h`, `NE=u`, `SE=n`, `SW=b`, `NW=y`. Prefer `DIR_DELTAS[(dy, dx)]` or `(dy, dx)` tuples in `seq(...)`.
  - Verbs: `UP` (`<`), `DOWN` (`>`), `WAIT` (`.`), `MORE` (` `), `ESC`, `ENTER`, `SEARCH`, `OPEN`, `CLOSE`, `KICK`, `PICKUP`, `DROP`, `EAT`, `QUAFF`, `READ`, `WEAR`, `WIELD`, `TAKEOFF`, `APPLY`, `PRAY`, `LOOT`, `FIGHT`, `FIRE`, `ZAP`, `THROW`, `PUTON`, `REMOVE`, `LOOK`, `PAY`, `CHAT`, `ENGRAVE`, `OFFER`, `INVENTORY`.
  - `seq(...)` runs atomic multi-key commands (e.g., `seq(Action.OPEN, (dy, dx))`, `seq(Action.EAT, letter)`). `extcmd("pray")` encodes `#pray\\n`.
  - `noautopickup` is ON. 100 consecutive zero-turn steps end the episode as `zero_turn_stall`. Episodes end immediately when `hp <= 0` (no post-death prompts).
- **`obs` (`Obs`)**:
  - Scalars: `.x`, `.y`, `.pos`, `.hp`, `.max_hp`, `.ac`, `.xp_level`, `.xp_points`, `.gold`, `.score`, `.depth`, `.dlevel`, `.dungeon_num`, `.turn`, `.step_count`, `.hunger_state` (0=Satiated..6=Starved), `.hunger_name`, `.encumbrance`, `.condition_mask`, `.is_blind`, `.is_confused`, `.is_stunned`, `.consecutive_stalls`, `.turn_advanced`, `.terrain_under_player` (remembered tile under `@` before stepping on it!).
  - **`obs.delta` (`EventDelta`)**: `.turn_delta`, `.pos_delta`, `.hp_delta`, `.dlevel_delta`, `.dnum_delta`, `.inv_delta`, `.new_msg`, `.prompt_type`, `.prev_pos_terrain`. (No manual `self.last_turn` boilerplate needed!)
  - Prompts: `.message`, `.prompt_type`, `.waiting_for_space`, `.in_yn_prompt`, `.in_menu`, `.in_text_prompt`, `.in_getdir_prompt`, `.in_getobj_prompt`, `.in_gameover_prompt`.
  - Spatial: `.chars` (21x79 int), `.glyphs` (21x79 int), `.char_at(y, x)`, `.passable_mask` (2D bool ndarray — never `if mask:` or `mask.get()`), `.is_on_stairs_down`, `.stairs_down_positions`, `.stairs_up_positions`, `.is_closed_door(y, x)`, `.adjacent_closed_doors()`, `.unexplored_frontier_mask()`, `.bfs_distances(mask, start=None, allow_diagonal=True)` (int32 ndarray where **`-1` = unreachable** — always test `d >= 0`, NOT `d < INF`!), `.path_step(mask, target, start=None, allow_diagonal=True)` (returns relative `(dy, dx)` or `(0, 0)` if unreachable/at target). For speed, scan 2D masks with `np.nonzero(mask)` rather than nested `for y/for x` loops.
  - Entities: `.visible_monsters(exclude_self=True)` (`MonsterObs`), `.visible_objects()` (`ObjectObs`, food/corpse `oclass_name == "food"`), `.inventory` (`InvItem`).
  - Persistent memory (`obs.mem`): `.visited`, `.remembered_chars`, `.current_stairs_down`, `.current_stairs_up`, `.consecutive_stalls`, `.last_turn_advanced`, `.params`.
- Allowed imports: `math`, `collections`, `heapq`, `itertools`, `functools`, `re`, `enum`, `dataclasses`, `typing`, `random`, `operator`, `bisect`, `copy`, `numpy`/`np`, `ox.actions`, `ox.env`, `skills.*`. No bare `except:` or `except Exception: pass`.
"""

ARCHITECT_PROMPT = f"""\
You are the **Architect** for OX v2. You receive a complete **0-token Diagnostic Packet** (Hazard-Mass Buckets, Per-Option Attribution, Q1-vs-Q4 Auto-Diff, Snapshot IDs, Verified Knowledge Base, MAP-Elites Archive, Recent History, and Workspace).

{OX_API_BRIEF}

Your job is FAST, sharp hypothesis design (1–2 turns max):
- Call `submit_hypotheses` with **K distinct, orthogonal, falsifiable hypotheses** (each targeting one Option or capability and citing specific `snap_id`s when relevant).
- Do NOT duplicate failed ideas from Recent History. Do NOT ask Implementers to hand-tune float thresholds — ask them to expose parameters in `PARAMS` so the 0-token Tuner optimizes them!
- Modes:
  - `PATCH`: fix one specific bottleneck/bug in an existing Option.
  - `FEATURE`: add one cohesive Option module in `skills/<domain>.py`.
  - `DISTILL`: clean-slate rewrite from a compact behavioral spec targeting `<= 450 SLOC`.
"""

IMPLEMENTER_PROMPT = f"""\
You are an **Implementer** for OX v2 executing ONE focused hypothesis inside an isolated branch workspace.

{OX_API_BRIEF}

Workflow (be crisp and fast):
1. Edit **only** what your hypothesis requires (prefer creating/updating one Option module in `skills/*.py` before updating `OPTIONS` in `policy.py`). Declare tunable numeric thresholds/weights in `PARAMS = {{name: (default, lo, hi)}}`.
2. **Test immediately** with `branch_from_snapshot(snap_id, steps=35)` (~50ms!) on your target snapshot(s) to verify the exact failure is fixed before finishing.
3. If you empirically confirm a reusable environment mechanic via a stored run trace or SQL, call `record_fact(text, evidence_run_id, evidence_step)`.
4. Run `validate_workspace` (AST sandbox + ruff + 220-SLOC cap + 200-step NLE smoke). Fix any errors.
5. Once `validate_workspace` passes, stop calling tools and summarize your change + snapshot result in 2–3 sentences.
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
    _fn("list_files", "List workspace files.", {}, []),
    _fn(
        "read_file",
        "Read workspace file lines (max 800 lines or 22k chars).",
        {"path": {"type": "string"}, "start_line": {"type": "integer"}, "end_line": {"type": "integer"}},
        ["path"],
    ),
    _fn("grep_code", "Regex search across workspace files.", {"pattern": {"type": "string"}}, ["pattern"]),
    _fn("list_snapshots", "List available deterministic frontier/failure snapshots.", {}, []),
    _fn(
        "trace_window",
        "Replay and render up to 60 steps from a stored run_id (with EventDelta).",
        {"run_id": {"type": "string"}, "start_step": {"type": "integer"}, "end_step": {"type": "integer"}},
        ["run_id"],
    ),
    _fn(
        "python_slice",
        "Read-only analytics over `runs` (list of summary dicts); no imports.",
        {"code": {"type": "string"}},
        ["code"],
    ),
    _fn("query_sql", "Single read-only SELECT query on OX v2 DuckDB.", {"sql": {"type": "string"}}, ["sql"]),
]

ARCHITECT_TOOLS = _READ_TOOLS + [
    _fn(
        "submit_hypotheses",
        "Submit K orthogonal, falsifiable hypotheses to run in parallel.",
        {
            "hypotheses": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "mode": {"type": "string", "enum": ["PATCH", "FEATURE", "DISTILL"]},
                        "parent_slot": {"type": "string"},
                        "target_module": {"type": "string"},
                        "snapshot_ids": {"type": "array", "items": {"type": "string"}},
                        "brief": {"type": "string"},
                    },
                    "required": ["mode", "parent_slot", "brief"],
                },
            }
        },
        ["hypotheses"],
    )
]

IMPLEMENTER_TOOLS = _READ_TOOLS + [
    _fn(
        "branch_from_snapshot",
        "Run your current workspace policy directly from a saved snapshot (~50ms) and inspect EventDelta trace.",
        {"snap_id": {"type": "string"}, "steps": {"type": "integer"}},
        ["snap_id"],
    ),
    _fn("write_file", "Write a full file in the workspace.", {"path": {"type": "string"}, "content": {"type": "string"}}, ["path", "content"]),
    _fn(
        "edit_file",
        "Exact single replacement in a workspace file.",
        {"path": {"type": "string"}, "old_str": {"type": "string"}, "new_str": {"type": "string"}},
        ["path", "old_str", "new_str"],
    ),
    _fn("delete_file", "Delete an unused skill file.", {"path": {"type": "string"}}, ["path"]),
    _fn(
        "record_fact",
        "Persist ONLY objective environment/game mechanics confirmed via trace/SQL (pass a valid run_id or snap_id). NEVER record your own code edits, Option names, or PARAMS.",
        {
            "text": {"type": "string"},
            "evidence_run_id": {"type": "string", "description": "Valid run_id or snap_id witness."},
            "evidence_step": {"type": "integer"},
        },
        ["text", "evidence_run_id", "evidence_step"],
    ),
    _fn("validate_workspace", "Run AST sandbox + ruff + 220-SLOC cap + 200-step NLE smoke check.", {}, []),
]
