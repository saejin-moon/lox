"""Crisp, zero-steering, 100%-API-accurate prompts and tool schemas for OX v2."""

from __future__ import annotations

from typing import Any

OX_API_BRIEF = """\
OX Policy API (Python 3.11+, sandboxed, zero-heuristic NetHack 3.6.6):
- **Simple Priority Cascade (preferred — clean, zero score-inversion bugs)**:
  - `policy.py` defines `class Policy: def step(self, obs) -> Action` (delegating cleanly to 1–3 focused modules in `skills/*.py` if helpful, max 350 SLOC per file once total workspace SLOC > 400).
  - Return the first applicable action in an explicit priority order (easy to debug, never fights utility scores or commitment bonuses).
  - **Optional**: `PARAMS = {name: (default, lo, hi)}` + `OPTIONS = [OptA(), ...]` (`name`, `can_run(obs, mem)`, `score(obs, mem)`, `step(obs, mem)`, optional `done`, `on_level_change`) are also supported if you specifically want per-Option telemetry or 0-token parameter tuning.
- **Actions** (`from ox.actions import Action, DIR_DELTAS, key, seq, extcmd`):
  - Movement vi-keys: `N=k`, `E=l`, `S=j`, `W=h`, `NE=u`, `SE=n`, `SW=b`, `NW=y`. Prefer `DIR_DELTAS[(dy, dx)]` or `(dy, dx)` tuples in `seq(...)`.
  - Verbs: `UP` (`<`), `DOWN` (`>`), `WAIT` (`.`), `MORE` (` `), `ESC`, `ENTER`, `SEARCH`, `OPEN`, `CLOSE`, `KICK`, `PICKUP`, `DROP`, `EAT`, `QUAFF`, `READ`, `WEAR`, `WIELD`, `TAKEOFF`, `APPLY`, `PRAY`, `LOOT`, `FIGHT`, `FIRE`, `ZAP`, `THROW`, `PUTON`, `REMOVE`, `LOOK`, `PAY`, `CHAT`, `ENGRAVE`, `OFFER`, `INVENTORY`.
  - `seq(...)` runs atomic multi-key commands (e.g., `seq(Action.OPEN, (dy, dx))`, `seq(Action.EAT, letter)`). `extcmd("pray")` encodes `#pray\\n`.
  - `noautopickup` is ON. 100 consecutive zero-turn steps end the episode as `zero_turn_stall`. Episodes end immediately when `hp <= 0` (no post-death prompts).
- **`obs` (`Obs`)**:
  - Scalars: `.x`, `.y`, `.pos`, `.hp`, `.max_hp`, `.ac`, `.xp_level`, `.xp_points`, `.gold`, `.score`, `.depth`, `.dlevel`, `.dungeon_num`, `.turn`, `.step_count`, `.hunger_state` (0=Satiated..6=Starved), `.hunger_name`, `.encumbrance`, `.condition_mask`, `.is_blind`, `.is_confused`, `.is_stunned`, `.consecutive_stalls`, `.turn_advanced`, `.terrain_under_player` (remembered tile under `@` before stepping on it!).
  - **`obs.delta` (`EventDelta`)**: `.turn_delta`, `.pos_delta`, `.hp_delta`, `.dlevel_delta`, `.dnum_delta`, `.inv_delta`, `.level_changed`, `.new_msg`, `.prompt_type`, `.prev_pos_terrain`. (No manual `self.last_turn` boilerplate needed!)
  - Prompts: `.message`, `.prompt_type`, `.waiting_for_space`, `.in_yn_prompt`, `.in_menu`, `.in_text_prompt`, `.in_getdir_prompt`, `.in_getobj_prompt`, `.in_gameover_prompt`.
  - Spatial: `.chars` (21x79 int), `.glyphs` (21x79 int), `.char_at(y, x)`, `.passable_mask` (2D bool ndarray — never `if mask:` or `mask.get()`), `.safe_passable_mask` (excludes known traps, boulders, and locked doors), `.door_mask` (all doorway tiles: empty/open/closed), `.trap_mask`, `.boulder_mask`, `.boulder_positions`, `.is_boulder(y, x)`, `.is_on_stairs_down`, `.stairs_down_positions`, `.stairs_up_positions`, `.is_closed_door(y, x)`, `.adjacent_closed_doors()` (returns **absolute `(y, x)`** coords — subtract `(obs.y, obs.x)` before `seq(Action.OPEN, (dy, dx))`!), `.unexplored_frontier_mask(include_doors=True)` (passable tiles adjacent to unknown `' '` plus unlocked closed doors), `.bfs_distances(mask, start=None, allow_diagonal=True, no_diag=None)` (int32 ndarray where **`-1` = unreachable** — always test `d >= 0`, NOT `d < INF`!), `.path_step(mask, target, start=None, allow_diagonal=True, no_diag=None)` (returns relative `(dy, dx)` or `(0, 0)` if unreachable/at target). **Doorway physics**: pass `no_diag=obs.door_mask` to `bfs_distances` / `path_step` so diagonal steps into and out of doorways are forbidden! For speed, scan 2D masks with `np.nonzero(mask)` rather than nested `for y/for x` loops.
  - Entities: `.adjacent_monsters(exclude_pets=True)` (distance-1 monsters, pets excluded by default!), `.visible_monsters(exclude_self=True)` (`MonsterObs`: `.y`, `.x`, `.char`, `.glyph`, `.name`, `.is_pet`, `.difficulty`, `.level`, `.speed`, `.ac`, `.mr`, `.nutrition`, `.is_poisonous`, `.is_acidic`, `.is_undead`, `.is_demon`, `.is_domestic`), `.visible_objects()` (`ObjectObs`: `.y`, `.x`, `.char`, `.glyph`, `.name`, `.oclass_name`, `.is_food`, `.is_corpse`, `.corpse_monster`; excludes `@`'s tile), `.objects_here()` (list of `ObjectObs` remembered directly under `@`!), `.inventory` (`InvItem`: `.letter`, `.name`, `.oclass_name`, `.glyph`, `.is_food`, `.is_corpse`, `.corpse_monster`, `.is_weapon`, `.is_armor`, `.is_potion`, `.is_scroll`, `.is_wand`, `.is_ring`, `.is_tool`, `.is_worn`, `.is_wielded`, `.is_cursed`, `.is_blessed`, `.quantity`, `.is_quivered`, `.unpaid_price`, `.enchantment`). `corpse_monster` mirrors NLE C `permonst` flags (`.is_poisonous`, `.is_acidic`, `.is_undead`, `.is_demon`, `.is_domestic`, `.nutrition`, `.conveys_*_res`).
  - Persistent memory (`obs.mem`): `.visited`, `.visit_count_grid`, `.remembered_chars`, `.remembered_glyphs`, `.current_stairs_down`, `.current_stairs_up`, `.locked_doors`, `.searched_counts`, `.stair_graph`, `.is_oscillating`, `.consecutive_stalls`, `.last_turn_advanced`, `.params`.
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
You are an **Implementer** for OX v3 executing a hypothesis inside an isolated branch workspace.

{OX_API_BRIEF}

Workflow (never ship blind!):
1. You may edit `policy.py` and any coordinated `skills/*.py` files (create/edit dependency `skills/*.py` BEFORE updating `policy.py`). Declare tunable numeric thresholds/weights in `PARAMS = {{name: (default, lo, hi)}}`.
2. Call **`eval_dev(n=16)`** after your edits to run 16 real episodes (~1–2s) and inspect `depth`, `xp`, `score`, `stall%`, `Actions`, `Options`, and auto-attached **stall/death tail traces**!
3. If `stall% > 0`, `Actions` shows stuck loops, or `eval_dev` exposes a bug, fix it right here and call `eval_dev(n=16)` again. Use `branch_from_snapshot(snap_id, steps=35)` when debugging one exact transition.
4. Only record objective environment mechanics via `record_fact(text, evidence_run_id, evidence_step)` — never code changelogs.
5. Once `eval_dev` is clean (or improved with low stalls), stop calling tools and summarize your change + `eval_dev` metrics in 2–3 sentences.
"""

REBUILD_PROMPT = f"""\
You are the **Clean-Slate Architect & Builder** for OX v3. You are building a complete policy **from scratch in an empty workspace** — **zero old code is carried over or relied upon**.

{OX_API_BRIEF}

You MUST first plan and structure your fresh build cleanly across all **five layers** (explicitly labeling modules/responsibilities for each in your brief summary and comments):
1. **Core**: shared state/memory representation, per-floor reset lifecycle (`on_level_change` / `obs.delta.level_changed`), safe movement/blocked-tile tracking (note: block the **adjacent step tile** that produced `dt=0, pos_delta=(0,0)`, not just a distant target!), and clean prompt/action helpers.
2. **Meta**: global objective priorities & utility-score hierarchy (what matters most, how competing Options compare without thrashing).
3. **Macro**: multi-step progression & exploration architecture (how you cover levels, handle barriers/unknown areas, transition across floors/branches, and recover from resource or safety deficits).
4. **Meso**: clean modular functions/handlers across **1–3 cohesive files** (`policy.py` with a flat `class Policy: def step(self, obs)` priority cascade, optionally delegating helpers into 1–2 `skills/*.py` files; `OPTIONS`/`PARAMS` are optional). Do NOT fragment into 5–7 tiny cross-importing files unless complexity genuinely demands it.
5. **Micro**: concrete per-step mechanics, edge-case guards, zero-turn stall prevention, 2-cycle oscillation breaking, and verified environment lessons from the Retrospective.

Workflow (plan -> build in full -> verify with real rollouts -> fix):
1. Read the **Retrospective** of past builds & verified facts carefully so you keep every proven lesson and drop every failed pattern/bloat.
2. Write the complete cohesive codebase (1–3 files max; if using `skills/*.py`, write dependencies before `policy.py`, keeping each file under 350 SLOC).
3. Call **`eval_dev(n=16)`** repeatedly to test your full build on real episodes, inspect `depth`, `xp`, `score`, `stall%`, `Actions` (check that movement, interaction, and progression verbs actually fire instead of idling!), `Options`, and auto-attached stall/death tail traces, and **fix every failure mode you observe inside this session** until gains flatten or stalls hit ~0%.
4. Stop calling tools once `eval_dev` passes cleanly and summarize your **Core / Meta / Macro / Meso / Micro** architecture + final `eval_dev` numbers in 5–8 lines.
"""

RETROSPECT_PROMPT = """\
You are writing a **terse, brutally factual Retrospective** (<= 220 words, bullet points ONLY, NO code snippets) so the next clean-slate rebuild (which will NOT see any old code) can design a stronger architecture across **core, meta, macro, meso, and micro**.

Include strictly:
- **What worked** (quantified by metrics/actions from past eras)
- **What failed or stalled** (exact causes: stalls, unused verbs, thrashing, bloat)
- **Drop completely** (patterns/complexity that did not pay rent)
- **Top 2–3 architectural bets** for the fresh rebuild across core, meta, macro, meso, micro.
"""

JUDGE_PROMPT = """\
You are the **Decision Maker** for OX v3. There is **no automatic statistical promotion gate** — you receive the full raw comparison metrics between the current `trunk` and the new `candidate` (on both dev and paired unseen seeds), plus archive/epoch history, action shares, Option telemetry, and death causes.

Decide what moves the research forward fastest **without fooling yourself with noise**:
- `promote`: make `candidate` the new `trunk` (even if a metric is slightly noisy/non-significant when the behavioral or structural improvement is real and sets up bigger gains, e.g. more doors/exploration/descent/survival/lower SLOC!). Do NOT rubber-stamp `0W-0L-64T` ties parked at `d=1.000` with starved `DOWN`/`OPEN`/`KICK` — if trunk is still stuck on floor 1 and candidate didn't break out, prefer `rebuild` or `reject`.
- `keep_niche`: keep current `trunk`, save `candidate` in the archive as a stepping stone to build on next.
- `reject`: discard `candidate` (clearly worse, broken, or stalled tie at `d=1.000`).
- `rebuild`: keep current `trunk` and trigger a clean-slate 5-layer rebuild (`core`, `meta`, `macro`, `meso`, `micro`) next generation.

Call `decide_candidate(decision, rationale)` directly.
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
    _fn(
        "eval_dev",
        "Validate + evaluate current workspace on `n` real dev seeds (~1-2s); returns metrics, action/Option shares, and auto-attached stall/death tail traces.",
        {"n": {"type": "integer"}, "max_steps": {"type": "integer"}},
        [],
    ),
    _fn("validate_workspace", "Run AST sandbox + ruff + 350-SLOC cap + 200-step NLE smoke check.", {}, []),
]

JUDGE_TOOLS = [
    _fn(
        "decide_candidate",
        "Decide whether to promote the candidate to trunk, keep it in an archive niche, reject it, or trigger a clean-slate rebuild.",
        {
            "decision": {"type": "string", "enum": ["promote", "keep_niche", "reject", "rebuild"]},
            "rationale": {"type": "string", "description": "Concise evidence-backed reason referencing the metrics."},
        },
        ["decision", "rationale"],
    )
]
