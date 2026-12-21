# LOX NetHack Environment Harness (`lox/env/`) — Phase 1 Specification

- **Compatibility Mode:** `preserve-public-api`
- **Status:** Stage 0B Ratified (Decisions 1–6 Resolved; Ready for `spec_lock.py lock`)
- **Scope:** Redesign and modularize the 5 legacy `lox/env/` modules (`harness.py`, `memory.py`, `state.py`, `grid_utils.py`, `nethack/adapter.py`) while maintaining 100% caller compatibility across `lox/`, `scripts/`, and `tests/`, and preserving exact alignment with `crates/lox-core/src/{lib,path,replay}.rs` and untouched sibling modules (`actions.py`, `types.py`, `base.py`, `__init__.py`, `nethack/__init__.py`, `benchmarks/nethack_scenarios.py`).

---

## 1. Contract Files & Target Module Boundaries

### 1.1 Locked Specification & Interface Files
- [SPEC.md](file:///home/moose/git/lox/SPEC.md) — behavioral specification, invariants, hazards, and regression floor.
- [lox/env/contracts.py](file:///home/moose/git/lox/lox/env/contracts.py) — typed domain protocols, error taxonomy (`LoxEnvError` hierarchy), `StepInfo` / `PromptFlags` types, and single-source-of-truth constants.
- Public boundary declaration stubs (enforcing stub-to-implementation parity via `pyright`):
  - [lox/env/grid_utils.pyi](file:///home/moose/git/lox/lox/env/grid_utils.pyi)
  - [lox/env/memory.pyi](file:///home/moose/git/lox/lox/env/memory.pyi)
  - [lox/env/state.pyi](file:///home/moose/git/lox/lox/env/state.pyi)
  - [lox/env/harness.pyi](file:///home/moose/git/lox/lox/env/harness.pyi)
  - [lox/env/nethack/adapter.pyi](file:///home/moose/git/lox/lox/env/nethack/adapter.pyi)

### 1.2 Recommended Stage 2 Internal Decomposition (Unlocked Implementation Layout)
Stage 2 may decompose the monolithic legacy `state.py` (1,915 LOC) and `harness.py` (916 LOC) into focused private submodules behind the 5 public `.py` facades:

| Public Facade (Locked `.pyi`) | Recommended Internal Submodules (Stage 2 Owned) | Responsibility |
|---|---|---|
| `lox/env/grid_utils.py` | `_grid_numba.py` (or inline lazy Numba kernels) | Contiguous array coercion, Rust `lox_core` dispatch, exact Numba/Python fallback |
| `lox/env/memory.py` | `_passability.py` | `FloorMemory`, `WorldMemory`, single-source passability math, unified frame-memory updater |
| `lox/env/state.py` | `_state_prompts.py`, `_state_entities.py`, `_state_spatial.py` | Lazy `GameState` (`__slots__`), prompt/menu classifiers, entity/inventory decoding, spatial queries & LUT re-exports |
| `lox/env/harness.py` | `_prompt_engine.py`, `_vardir.py`, `_replay.py` | `NetHackHarness` NLE lifecycle, prompt/sequence state machine, `_vardir/record` & `xlogfile` management, unified byte replay |
| `lox/env/nethack/adapter.py` | — | `NetHackAdapter` (`BenchmarkAdapter`), `NetHackCheckpointAdapter` (`CheckpointAdapter`) |

### 1.3 Preserved Public & Compatibility Symbols
All callers across `lox/`, `scripts/`, and `tests/` rely on exact import paths and attribute contracts:
- **`lox.env.grid_utils`**: `HAS_RUST_CORE`, `lox_core`, `bfs_distance_grid`, `astar_next_step`, `multi_source_bfs_distance_grid`, `weighted_dijkstra_grid`, plus test-imported Numba fallbacks `_numba_bfs_distance_grid`, `_numba_astar_next_step`.
- **`lox.env.memory`**: `FloorMemory`, `WorldMemory` (including `_cached_floor`, `_inv_sig`, `_inv_items_cache` used by `GameState.inventory` and existing unit tests).
- **`lox.env.state`**: `GameState` (using `__slots__`, inspected by `lox/lang/validate.py`), re-exports of `FloorMemory`, `WorldMemory`, `InventoryItem`, `MonsterInfo`, `ObjectInfo`, `VisibleMonster`, `VisibleObject`, `lookup_object_info_by_name`, `bfs_distance_grid`, `astar_next_step`, `multi_source_bfs_distance_grid`, `weighted_dijkstra_grid`, `lox_core`, plus test-imported LUTs from `lox.env.types` (`_IS_TRAP_LUT`, `_TRAP_NAME_BY_GLYPH`, `_FLOOR_GLYPH_FLAGS_LUT`, etc.).
- **`lox.env.harness`**: `NetHackHarness`, `DEFAULT_NETHACKOPTIONS`, `ALL_OBSERVATION_KEYS`, `LEAN_OBSERVATION_KEYS`, `ASCII_SPACE`, `ASCII_ESC`, `ASCII_CR`, `ASCII_N`, `nh`, `policy_handles_menus`, plus compatibility hooks (`_obs_keys`, `_idx_map`, `_prog_state_idx`, `_msg_idx`, `_internal_idx`, `_blstats_idx`, `_prev_turn`, `_last_raw_tuple`, `_extract_raw_message`, `_extract_turn`) and clean public equivalents (`obs_keys`, `obs_idx_map`, `last_raw_tuple`, `extract_raw_message`, `replay_steps`).
- **`lox.env.nethack.adapter`**: `NetHackAdapter`, `NetHackCheckpointAdapter`.

---

## 2. Legacy Hazards Catalog (Extracted from `legacy_ref/`)

1. **Live `step()` vs `replay_bytes(..., exact_mem=True)` Divergence (`harness.py` vs `memory.py`)**:
   - `replay_bytes` duplicated `WorldMemory.update()` inline instead of invoking a shared memory-update path.
   - `replay_bytes` passed `is_on_stairs_down=False` and omitted `stairs_down_glyph` in `lox_core.fast_update_floor_memory(...)`, failing to record `>` / `_STAIRS_DOWN_GLYPH` and `level_exits` when the hero stood on downstairs.
   - `replay_bytes` unconditionally linked `stair_graph[prev] = now; stair_graph[now] = prev` on any floor change, corrupting `stair_graph` on trap doors, pits, holes, and level teleports.
   - `replay_bytes` omitted `shop_tiles`, `locked_doors` pruning, `remembered_obj_glyphs` clearing on pickup/eat/empty-tile messages, `recent_messages`, `prev_turn` / `consecutive_stalls` tracking, and `floor.ensure_shape(gh, gw)`.
   - `replay_bytes` called `self.mem.update(state)` at `step=0` before initial spaces were dismissed and again at the end of replay on a frame already updated inside the byte loop (double-counting `visit_count` and duplicating `pos_history`).
   - `replay_bytes` Python fallback skipped Step 3 (marking object/monster/hero tiles as `.` and clearing stale `2359` `S_stone` or closed-door glyphs).
   - `memory.py` Python fallback did not set `remembered_glyphs[sy, sx] = _STAIRS_DOWN_GLYPH` when `on_down=True` (unlike Rust `fast_update_floor_memory`) and only cleared stale `2359` on `non_cmap_floor` tiles rather than matching Rust lines 108–112.
2. **`step_byte_offsets` & `step_ctr` Drift in `replay_bytes()`**:
   - `reset()` anchors `step_byte_offsets = [len(action_bytes)]` *after* dismissing initial non-moveloop frames, whereas `replay_bytes()` initialized `step_byte_offsets = [0]` before reset spaces.
   - `replay_bytes()` incremented `step_ctr` on every single byte landing in `in_moveloop and not waiting_for_space`, drifting whenever multi-byte `seq(...)` commands or lingering interactive prompts (`in_yn`, `in_getlin`, `in_menu`) occurred.
3. **Duplicated Passability Definitions**:
   - Passable char sets and glyph/trap/hazard rules were duplicated across `crates/lox-core/src/replay.rs` (`is_passable_byte`), `memory.py` (`FloorMemory._recompute_passability`), `state.py` (`GameState.passable_mask` / `safe_passable_mask`), and `types.py` (`_WALKABLE_CMAP_NAMES`).
   - `GameState.safe_passable_mask` (when `mem is None`) indexed `_IS_HAZARD_CMAP_LUT[self.glyphs]` without bounds clamping (`0 <= g < _MAX_GLYPH`).
4. **Silent `except Exception: pass` Swallowing (11+ sites)**:
   - `memory.py`: 6 silent `except Exception: pass/return` blocks hid attribute/shape errors during `update()`.
   - `grid_utils.py`: `bfs_distance_grid` and `astar_next_step` silently swallowed non-`ValueError` Rust exceptions and fell back to Numba without logging, whereas `multi_source_bfs_distance_grid` and `weighted_dijkstra_grid` did not.
   - `state.py` (`screen_description_at`), `harness.py` (`nh.how_done`, `nh.close`), `adapter.py` (`snapshot_state` inventory formatting) silently swallowed exceptions.
5. **Hardcoded `21x79` Bounds vs Dynamic Floor Shapes**:
   - `FloorMemory.ensure_shape` dynamically expands grids, yet `WorldMemory.update` (`locked_doors` pruning) and `GameState` (`char_at`, `glyph_at`, `terrain_at`, `trap_at`, `is_trap`, `adjacent_closed_doors`, `description_at`, `ascii_map`) hardcoded `21` and `79` while `is_closed_door` / `is_water` / etc. used `self.glyphs.shape`.
6. **Duplicated Prompt/Menu Classifiers & Incomplete `step()` Done Info**:
   - `_in_menu` / `_is_pager_lines` in `harness.py` duplicated `in_menu` / `in_pager` in `state.py`; `_has_more_banner` in `harness.py` ignored `message` fallback unlike `_has_more_on_topline` in `state.py`.
   - `NetHackHarness.step()` when already `self.done` returned a partial info dict (`{"action_name": "DONE", "is_ascended": False}`) omitting the other `StepInfo` keys.
7. **Mutable Global / Disk State**:
   - NLE reuses `<vardir>/record` and `<vardir>/xlogfile` across `reset()` calls on the same harness; stale `record` entries poison death-cause extraction unless truncated before every episode.
   - `grid_utils.py` caches lazy Numba JIT kernels in module globals (`_NUMBA_BFS_KERNEL`, `_NUMBA_ASTAR_KERNEL`).

---

## 3. Core Domain Contracts & State Machines

### 3.1 Single-Source-of-Truth Passability Contract
Passability is defined uniformly across `contracts.py`, `types.py`, `memory.py`, `state.py`, and `crates/lox-core/src/replay.rs`:
1. **Fallback ASCII chars** (`PASSABLE_CHARS_BYTES` in `contracts.py`): `{ord('.'), ord('#'), ord('>'), ord('<'), ord('_'), ord('{'), ord('\\'), ord('^')}`.
2. **Unseen stone sentinel**: `S_STONE_GLYPH = 2359`. Whenever a tile has a visible object, visible monster, or hero (`(y, x) == (sy, sx)`):
   - If `remembered_chars[y, x] in (0, ord('+'))`, set `remembered_chars[y, x] = ord('.')` and clear `remembered_glyphs[y, x] = 0` if `remembered_glyphs[y, x] == 2359` or a closed-door/doorway glyph.
   - Else if `remembered_glyphs[y, x] == 2359`, clear `remembered_glyphs[y, x] = 0`.
3. **Terrain passability (`passable_mask`)**:
   - If `has_rg = (0 < remembered_glyphs[y, x] < _MAX_GLYPH) and (remembered_glyphs[y, x] != S_STONE_GLYPH)`: `bool(_IS_PASSABLE_CMAP_LUT[remembered_glyphs[y, x]])`.
   - Else: `remembered_chars[y, x] in PASSABLE_CHARS_BYTES`.
4. **Safe passability (`safe_passable_mask`)**:
   - `passable_mask[y, x] and (not (has_rg and _IS_HAZARD_CMAP_LUT[rg])) and (remembered_trap_glyphs[y, x] == 0)`.
5. **Hero on downstairs override (`is_on_stairs_down=True`)**:
   - Sets `remembered_chars[sy, sx] = ord('>')`, `remembered_glyphs[sy, sx] = _STAIRS_DOWN_GLYPH` (if `> 0`), `door_mask[sy, sx] = False`, `passable_mask[sy, sx] = True`, `safe_passable_mask[sy, sx] = (remembered_trap_glyphs[sy, sx] == 0)`, and records `(sy, sx)` in `level_exits[(dnum, dlvl)]`.
6. **`GameState` without `mem` (synthetic/standalone `GameState` when `mem=None`)**:
   - Note: `GameState.__init__` constructs and updates `WorldMemory()` automatically when `mem is None`. If `self.mem` is later detached or mocked as `None`, `GameState.passable_mask` / `safe_passable_mask` MUST apply the exact same glyph-first + char-fallback + bounds-safe `_IS_HAZARD_CMAP_LUT` logic.
7. **`FloorMemory` Read-Only Views**:
   - `passable_mask` and `safe_passable_mask` MUST return non-writeable NumPy views (`flags.writeable == False`); callers mutate only via `copy_passable_mask()` / `copy_safe_passable_mask()`.

### 3.2 `WorldMemory.update()` & `replay_bytes(..., exact_mem=True)` Unification Contract
1. **No Inline Duplication**: `replay_bytes` MUST NOT duplicate `FloorMemory` or `WorldMemory` update logic inline. Both live `step()`/`reset()` and `replay_bytes()` MUST execute the exact same `WorldMemory.update(...)` (or shared internal helper called by both).
2. **Inputs & Fail-Fast**:
   - `WorldMemory.update(state, action_name="", messages=None)` validates that `state` provides integer `dungeon_num`, `level_num`, `y`, `x` (raising `MemoryUpdateError` if missing/invalid rather than silently returning).
   - Grid dimensions `(gh, gw)` are derived from `state.chars.shape` (or `state.map.shape`, or `max(21, sy + 1), max(79, sx + 1)`), and `floor.ensure_shape(gh, gw)` is called before any grid indexing.
   - All grid writes (`visited`, `visit_count`, `searched_counts`, `locked_doors` pruning, `shop_tiles`, `remembered_obj_glyphs` clearing) use dynamic `(gh, gw)` bounds (`0 <= y < gh and 0 <= x < gw`), never hardcoded `(21, 79)`.
3. **Rust vs Python Parity**:
   - Input read-only arrays (`glyphs`, `chars`, `colors`) with wrong contiguity or dtype are coerced via `np.ascontiguousarray(...)` (zero-copy when already contiguous + matching dtype) so Rust `fast_update_floor_memory` and `fast_extract_exits` run deterministically on sliced/non-contiguous arrays.
   - Python fallback MUST produce bit-identical `remembered_chars`, `remembered_glyphs`, `remembered_colors`, `door_mask`, `remembered_obj_glyphs`, `remembered_trap_glyphs`, `passable_mask`, `safe_passable_mask`, and `level_exits` to Rust `fast_update_floor_memory` + `fast_extract_exits`.
4. **Stair Graph Protection**:
   - Floor transitions `(prev_dnum, prev_dlvl, prev_y, prev_x) -> (dnum, dlvl, sy, sx)` link bidirectionally in `stair_graph` ONLY when NOT an involuntary drop (`INVOLUNTARY_DROP_KEYWORDS` absent from joined messages) AND (`(prev_y, prev_x) in level_exits[(prev_dnum, prev_dlvl)]` OR `abs(dlvl - prev_dlvl) <= 1`).
5. **Replay Parity Modes & `replay_steps`**:
   - `replay_bytes(seed, recorded_bytes=None, stop_at_byte_idx=None, action_bytes=None, exact_mem=False, settle_prompts=True, step_count_override=None)` keeps its exact 8-parameter signature matching `EnvHarness` and subclass `NetHackScenarioHarness`:
   - `replay_bytes(..., exact_mem=True)`: executes the initial reset-prefix bytes until entering idle moveloop, updates `mem` once at `step=0`, then updates `mem` once per moveloop frame via the **exact same `WorldMemory.update()` path** as live `step()` (with `on_down=bool(obs_tuple[internal_idx][4])`, `_STAIRS_DOWN_GLYPH`, extracted frame message, `"SEARCH"` action inference on `ord('s')`, `locked_doors` pruning, `shop_tiles` flood-fill, `remembered_obj_glyphs` clearing, and involuntary-drop `stair_graph` guard), and NEVER double-calls `mem.update(state)` at the tail if the final frame was already updated.
   - `replay_bytes(..., exact_mem=False)`: fast-path C replay updating floor memory only at `floor_changed`, `(i & 31) == 0`, and tail `i >= limit - 48`, then syncing final `state`.
   - `replay_steps(seed, recorded_bytes, step_byte_offsets, stop_at_step=None, exact_mem=True, settle_prompts=False) -> GameState` (added on `NetHackHarness`, alongside public `obs_keys`, `obs_idx_map`, `last_raw_tuple`, `extract_raw_message`): replays byte slices `[step_byte_offsets[s-1]:step_byte_offsets[s]]` per recorded policy step so `step_count`, `step_byte_offsets`, and `WorldMemory` match live `step()`-by-`step()` execution 1-to-1 across multi-byte `seq(...)` commands and lingering prompts/menus. `step_byte_offsets` is anchored at `[len(reset_prefix_bytes)]` after reset settles.

### 3.3 Prompt, Menu, Count-Prompt & Multi-Byte Sequence State Machine
1. **Canonical Observation-Frame Disambiguation (`PromptFlags`)**:
   - `waiting_for_space`: `bool(internal[3])` if `internal` present else `False`.
   - `has_more_banner`: `"--more--" in tty_chars[0].lower()` if `tty_chars` present and non-empty, else `"--more--" in message.lower()`.
   - `is_in_moveloop`: `bool(program_state[3])` if `program_state` present else `True`.
   - `is_game_over`: `bool(program_state[0])` if `program_state` present else `False`.
   - `in_pager` / `in_menu`: requires `waiting_for_space` AND `not has_more_banner` AND `tty_chars is not None`; matches `"pick up what"`, `"what would you like"`, `"for what"`, `"(end)"`, `r"\(\d+\s+of\s+\d+\)"`, indented `"  --more--"` in rows `1..20`, or colon-terminated row `0` with indented rows.
   - `in_getlin` / `in_text_prompt`: `bool(internal[2])` (or `program_state[2]`, or fallback call/name text match when `internal` absent).
   - `in_yn` (`internal[1]`): suppressed whenever `waiting_for_space and has_more_banner` (NLE `internal[1]`/`internal[3]` collision!). Otherwise mutually dispatched in order:
     1. `in_getobj_prompt` (`[?*`, `?*]`, `what do you want to `, `for what`)
     2. `in_getdir_prompt` (`in what direction`, `direction?`)
     3. `in_yn_prompt` (remaining `is_in_yn`, or fallback `[yn]`/`[ynq]`/`(yn)`/`really attack` when `internal` is absent and message does not end with echoed `) n`/`) y`/`) q`/`] n`/`] y`/`] q`).
   - `in_count_prompt`: `is_in_moveloop and not is_in_yn and not is_in_getlin and not waiting_for_space` and `_RE_COUNT_PROMPT` matches `message.lower()`.
2. **Multi-Byte Sequence Execution (`step(policy_action)`)**:
   - Normalizes `policy_action` via `normalize_action_to_bytes`.
   - Iterates `idx, b` in `bytes_seq`: appends `b` to `action_bytes` and calls `nh.step(b)`. Catches NLE finished `RuntimeError` (`"Called step on finished NetHack"` / `"finished"`), setting `self.done = True` and breaking cleanly.
   - Between bytes (`idx < len(bytes_seq) - 1`):
     - Auto-dismisses transient `--More--` banners (`waiting_for_space and has_more_banner`) with `ASCII_SPACE` up to `MID_SEQ_MORE_SAFETY_LIMIT = 8` steps.
     - If `allow_menu_linger and _in_menu(obs_tuple)`: sets `seq_aborted = True` and breaks.
     - If not `in_extcmd_header`, not `in_repeat_header`, not `_in_count_prompt`, `turn_before >= 0`, `turn_after == turn_before`, `_in_moveloop`, and no active prompt (`!in_yn`, `!in_getlin`, `!waiting_for_space`): sets `seq_aborted = True` and breaks (cleanly aborting failed commands like `ZAP` with empty wand inventory).
3. **`_settle_prompts` State Machine**:
   - Runs when `auto_dismiss_more=True` and `not done` and (`waiting_for_space or not in_moveloop or in_yn or in_getlin`), bounded by `SETTLE_PROMPTS_SAFETY_LIMIT = 64`:
     - `is_game_over` -> send `ASCII_SPACE`.
     - `waiting_for_space and has_more_banner` -> send `ASCII_SPACE` (clears `--More--` before checking `in_yn`).
     - `in_yn or in_getlin or (allow_menu_linger and in_menu)`:
       - `linger_limit = max(max_prompt_linger, MENU_MAX_PROMPT_LINGER)` if `menu_linger` else `max_prompt_linger`.
       - If `prompt_linger_steps < linger_limit`: increment `prompt_linger_steps` and break (surface prompt to policy!).
       - Else: abort prompt (`ASCII_ESC` for `in_getlin`, `menu_linger`, or getobj/getdir prompts; `ASCII_N` for other `in_yn`), increment `prompt_aborts`, reset `prompt_linger_steps = 0`.
     - Else -> send `ASCII_SPACE`.
   - Resets `prompt_linger_steps = 0` whenever returning in idle moveloop with no active prompt/menu.
4. **Zero-Turn Stall & Horizon Truncation**:
   - Increments `consecutive_zero_turn_steps` if `prev_turn >= 0 and curr_turn == prev_turn`, else resets to `0`.
   - If `consecutive_zero_turn_steps >= max_zero_turn_stalls` and not `done`: sets `done = True`, `stalled_zero_turn = True`.
   - If `step_count >= max_steps` and not `done`: sets `done = True`, `truncated = True`.
   - Always returns complete `StepInfo` keys (`action_name`, `truncated`, `is_ascended`, `how_done`, `death_cause`, `stalled_zero_turn`, `seq_aborted`), including when `step()` is called after `self.done` is already `True`.

### 3.4 `_vardir/record` Reset & `xlogfile` Death-Cause Extraction
- Before every `reset()` and `replay_bytes()`:
  - Truncates `<vardir>/record` to `b""` (preventing stale high-score lines from leaking across sequential episodes on the same harness).
  - Anchors `_xlogfile_offset = xlogfile.stat().st_size` (or `0` if absent).
- On terminal non-ascended, non-truncated, non-stalled death:
  1. Reads newly appended bytes from `<vardir>/xlogfile[self._xlogfile_offset:]` and extracts `death=` field from the last non-empty tab-delimited line.
  2. Falls back to `tty_chars` lines `2..11` regex `_RE_DEATH_CAUSE` / `"died in"` / `"killed by"`.
  3. Falls back to last non-`--More--` message, then `how_done.lower()`.

### 3.5 `shop_tiles`, `in_shop`, and `near_shopkeep` Contract
- `FloorMemory.shop_tiles: set[Coord]` records `(y, x)` on the current floor whenever `WorldMemory.update()` observes `_RE_SHOP_MSG` (`welcome to ... store/shop/...`, `for sale`, `unpaid`, `will you pay`, `shoplifters`), AND flood-fills contiguous interior walkable room tiles (4-connected tiles whose remembered char is `ord('.')` or currently visible floor/object/monster/hero without walls/corridors/doors, bounded by walls `-`, `|`, closed/open doors `+`, or corridor `#`) starting from `(y, x)` within `(gh, gw)` bounds. (When the grid around `(y, x)` has no remembered walls/non-`.` boundary yet or `(y, x)` is a doorway/uninitialized tile, at minimum `(y, x)` is recorded.)
- `GameState.in_shop` is `True` if `(self.y, self.x) in self.mem.shop_tiles`, OR any `InventoryItem` has `unpaid_price > 0` or `is_for_sale`, OR `self.message` matches shop keywords (`"for sale"`, `"unpaid"`, `"will you pay"`, `"shoplifters"` — plus `"welcome to ..."` aligned with `_RE_SHOP_MSG`).
- `GameState.near_shopkeep` is `True` if any visible monster (excluding self) has `m.info is not None and m.info.is_shopkeep and max(abs(m.y - self.y), abs(m.x - self.x)) <= 3`.

### 3.6 `crates/lox-core` Rust Binding Contract
The 8 PyO3 functions exported by `lox_core` MUST maintain exact signature, dtype, and behavioral parity with Python/Numba fallbacks:
1. `fast_bfs_distance_grid(passable: bool[H,W], sy: i32, sx: i32, allow_diagonal: bool = True, no_diag: bool[H,W] | None = None) -> i32[H,W]` (`-1` unreachable)
2. `fast_multi_source_bfs_distance_grid(passable: bool[H,W], sources: list[(i32,i32)], allow_diagonal: bool = True, no_diag: bool[H,W] | None = None) -> i32[H,W]` (`-1` unreachable)
3. `fast_weighted_dijkstra_grid(cost_grid: f32[H,W], sy: i32, sx: i32, allow_diagonal: bool = True, no_diag: bool[H,W] | None = None) -> f32[H,W]` (`<= 0` or non-finite impassable; `-1.0` unreachable)
4. `fast_astar_next_step(passable: bool[H,W], sy: i32, sx: i32, ty: i32, tx: i32, allow_diagonal: bool = True, no_diag: bool[H,W] | None = None) -> (i32, i32)` (`(0,0)` if at target, OOB, unreachable, or already adjacent to an impassable target)
5. `fast_update_floor_memory(glyphs: i16[H,W], chars: u8[H,W], colors: u8[H,W], flags_lut: u16[N], remembered_chars: u8[H,W], remembered_glyphs: i16[H,W], remembered_colors: u8[H,W], door_mask: bool[H,W], remembered_obj_glyphs: i32[H,W], remembered_trap_glyphs: i32[H,W], passable_mask: bool[H,W], safe_passable_mask: bool[H,W], sy: i32, sx: i32, is_on_stairs_down: bool, stairs_down_glyph: i16 | None = None) -> None`
6. `fast_extract_exits(glyphs: i16[H,W], exit_lut: bool[N]) -> list[(usize, usize, i16)]`
7. `fast_trap_mask(remembered_trap_glyphs: i32[H,W], glyphs: i16[H,W], is_trap_lut: bool[N]) -> bool[H,W]`
8. `fast_unexplored_frontier_mask(visited: bool[H,W], passable: bool[H,W], remembered_chars: u8[H,W], include_doors: bool, closed_door_mask: bool[H,W] | None = None) -> bool[H,W]`

### 3.7 `NetHackCheckpointAdapter`, `in_planes` & Monotonic Planes Metric
- `options_fingerprint(harness=None)` hashes sorted JSON of `{"allow_menu_linger", "auto_dismiss_more", "fix_moon_phase": True, "nle_version", "options", "role", "spawn_monsters": True}` via SHA-256 hex `[:32]`.
- `restore_checkpoint(harness, payload)` checks in order: `options_fingerprint` match (`ReplayError` / `ValueError`), `kind == "byte_prefix"`, `seed is not None`, `step_idx >= 0`, valid zlib decompression (`ReplayError` / `ValueError` on `zlib.error`), `0 <= byte_offset <= len(raw_bytes)`.
- `primary_metric_from_state(state)`:
  - When `dnum == 7` and `d <= 0` (Endgame Elemental Planes / Astral): strictly monotonic above main dungeon depths via `50.0 + float(abs(d))` for `d < 0` (Earth `-1` -> `51.0`, Air `-2` -> `52.0`, Fire `-3` -> `53.0`, Water `-4` -> `54.0`, Astral `-5` -> `55.0`) and `56.0` for `d == 0`.
  - Otherwise: `float(max(1, d))` (or `1.0` if `depth is None`).
- `GameState.in_planes`: restricted to `self.dungeon_num == 7 or self.depth < 0` so synthetic zero-filled `blstats` (`depth == 0, dungeon_num == 0`) does NOT report `in_planes == True`.

---

## 4. Error Handling Policy (Zero Silent Swallowing)

1. **`WorldMemory.update`**: No `except Exception: pass`. Missing/invalid spatial attributes (`dungeon_num`, `level_num`, `y`, `x`) raise `MemoryUpdateError`; `chars`/`glyphs` shape mismatches raise `GridShapeError`.
2. **`grid_utils` Rust Dispatch**: `ValueError` / `GridShapeError` (non-2D arrays, `no_diag` shape mismatch, dims > `MAX_PATH_GRID_DIM`) always propagate immediately. Only `ImportError` (when `lox_core` is absent) selects Numba/Python fallback; unexpected non-`ImportError` runtime errors from `lox_core` in all four functions (`bfs_distance_grid`, `astar_next_step`, `multi_source_bfs_distance_grid`, `weighted_dijkstra_grid`) MUST be logged via `_LOG.warning(...)` and re-raised rather than silently swallowed or falling back.
3. **`NetHackHarness.close()` / `nh.how_done()`**: Log unexpected errors at `warning` level via `_LOG.warning(...)` instead of `except Exception: pass`.
4. **`NetHackCheckpointAdapter.restore_checkpoint()`**: Raises `ReplayError` (subclass of `ValueError`) with contextual message on corrupt zlib blob, negative/oversized `byte_offset`, negative `step_idx`, or `options_fingerprint` mismatch.

---

## 5. Quantitative Invariants & Regression Floor

1. **Deterministic Replay Parity (100% Bit-Exact)**:
   - Over multi-seed live rollouts (e.g., seeds `42`, `77`, `12345`, including downstairs descent, item pickups, searches, doors, traps, and multi-key `seq(...)` commands):
     - `replay_bytes(seed, recorded_bytes, stop_at_byte_idx=..., exact_mem=True, settle_prompts=False, step_count_override=...)` MUST produce **bit-identical** `glyphs`, `chars`, `blstats`, `inv_strs`, `remembered_chars`, `remembered_glyphs`, `remembered_obj_glyphs`, `remembered_trap_glyphs`, `passable_mask`, `safe_passable_mask`, `level_exits`, `stair_graph`, `shop_tiles`, `locked_doors`, and next-100-step continuation `action_bytes`.
2. **Rust-vs-Fallback Numerical Parity (0 Mismatched Cells)**:
   - Across randomized `21x79` and non-canonical `(H, W)` grids (including non-contiguous sliced views, impassable targets, `no_diag` doorway masks, and `NaN`/`Inf`/`<=0` cost tiles):
     - `lox_core` outputs MUST match Numba/Python fallbacks cell-for-cell (`0` differing elements / `< 1e-6` float32 tolerance for Dijkstra).
3. **Prompt & Stall Bounds**:
   - `SETTLE_PROMPTS_SAFETY_LIMIT = 64`, `MID_SEQ_MORE_SAFETY_LIMIT = 8`, `RESET_SETTLE_SAFETY_LIMIT = 100`.
   - Default `max_prompt_linger = 3`; menu `linger_limit = max(max_prompt_linger, 16)`.
   - Zero-turn stall termination fires deterministically at `consecutive_zero_turn_steps >= max_zero_turn_stalls` (default `100`).
   - Prompt-aware baseline policy achieves `exceptions == 0`, `prompt_livelocks == 0`, and `11/11` pass on `ALL_SCENARIOS` (`run_scenario_gate`).
4. **Throughput & Memory Allocation Floor**:
   - Live `NetHackHarness.step()` with `GameState` + `WorldMemory.update`: `>= 2,000 steps/sec` single-core.
   - C-level `replay_bytes(exact_mem=False)` over ~4,000 action bytes: Python harness overhead `<= 25 ms` over raw C `nh.step()` calls (`<= 65 ms` total on mixed bytes).
   - Rust BFS/A* stack fast path: `0` heap queue allocations for `H * W <= 2048`.

---

## 6. Hostile Critic Edge-Case Audit

1. **Empty / Non-Canonical `(0, 0)` or `(H, W)` Grids**:
   - `GameState` spatial methods (`char_at`, `glyph_at`, `terrain_at`, `trap_at`, `is_trap`, `adjacent_closed_doors`, `description_at`, `ascii_map`) and `WorldMemory.update` (`locked_doors` pruning) MUST inspect `self.chars.shape` / `self.glyphs.shape` rather than hardcoding `(21, 79)`.
   - `grid_utils` on `(0, 0)` grids returns `(0, 0)` `-1`/`-1.0` arrays (BFS/Dijkstra) or `(0, 0)` delta (A*); on non-2D arrays raises `GridShapeError`.
   - Grids with `H > 65535` or `W > 65535` raise `GridShapeError` before invoking `u16`-indexed Rust kernels.
2. **Out-of-Bounds `(y, x)` Queries**:
   - All `GameState.*_at(y, x)` and `is_*(y, x)` helpers return safe defaults (`" "`, `NO_GLYPH`, `None`, `False`) for negative or `>= H/W` coordinates without raising `IndexError`.
3. **Finished NLE `RuntimeError`**:
   - Every `nh.step(b)` call site (in `reset`, `step`, mid-seq `--More--`, `_settle_prompts`, `replay_bytes`) catches `"Called step on finished NetHack"` (case-insensitive `"finished"`), sets `self.done = True`, and returns cleanly; unrelated `RuntimeError`s propagate.
4. **`dlvl=0` / `dnum=7` (Elemental Planes) vs Uninitialized `blstats`**:
   - `WorldMemory.update` keys floors by `(dungeon_num, level_num)` unconditionally (never dropping `(7, 0)` Astral Plane).
   - `NetHackCheckpointAdapter.primary_metric_from_state`: monotonic Planes score (`50.0 + abs(d)` for `d < 0`, `56.0` for `d == 0` when `dnum == 7`).
   - `GameState.in_planes`: restricted to `dungeon_num == 7 or depth < 0` so synthetic zero-filled `blstats` (`depth == 0, dungeon_num == 0`) reports `in_planes == False`.
5. **`internal[1]` (`in_yn`) vs `internal[3]` (`waiting_for_space`) Collision**:
   - `--More--` on row 0 (or `message` fallback when `tty_chars is None`) MUST take strict precedence over `in_yn_prompt`, `in_getobj_prompt`, `in_getdir_prompt`, and `in_menu` both in `GameState` and `_settle_prompts`.
6. **Corrupt Zlib Blobs, Negative `byte_offset`, & `options_fingerprint` Drift**:
   - `restore_checkpoint` rejects `options_fingerprint` mismatch, non-`byte_prefix` kind, `seed is None`, negative `step_idx`, corrupt zlib blobs, and `byte_offset < 0` or `byte_offset > len(raw_bytes)` with `ReplayError` (`ValueError`).
7. **Non-Contiguous / Wrong-Dtype NumPy Arrays**:
   - Sliced views passed into `grid_utils`, `WorldMemory.update`, `GameState.trap_mask`, or `GameState.unexplored_frontier_mask` are coerced via `np.ascontiguousarray(..., dtype=...)` before calling Rust `lox_core`, preventing silent Python fallback or PyO3 buffer errors.

---

## 7. Ratified Decisions (Open Questions Resolved)

1. **Replay step alignment (`replay_bytes` vs `replay_steps`)**: **Ratified (`Recommended`)** — keep `NetHackHarness.replay_bytes` strictly 8-parameter for `EnvHarness`/`NetHackScenarioHarness` override compatibility, and add `NetHackHarness.replay_steps(...)` for step-boundary-aligned multi-byte/prompt replay.
2. **`shop_tiles` semantics**: **Ratified (`Recommended`)** — flood-fill contiguous `.` room interior tiles bounded by walls/doors/corridors on shop greeting/message (always including hero `(y, x)`).
3. **Elemental Planes `primary_metric_from_state`**: **Ratified (`Monotonic`)** — `50.0 + float(abs(d))` for `d < 0` and `56.0` for `d == 0` when `dnum == 7`.
4. **`GameState.in_planes` on `depth == 0`**: **Ratified (`Restrict`)** — `self.dungeon_num == 7 or self.depth < 0`.
5. **Unexpected `lox_core` errors in `grid_utils`**: **Ratified (`Recommended`)** — log via `_LOG.warning(...)` and re-raise across all 4 pathing functions; only `ImportError` triggers Numba fallback.
6. **Public harness accessors alongside legacy `_` hooks**: **Ratified (`Recommended`)** — preserve `_obs_keys`, `_idx_map`, `_last_raw_tuple`, `_extract_raw_message` in `harness.pyi` and expose clean public `obs_keys`, `obs_idx_map`, `last_raw_tuple`, `extract_raw_message`, and `replay_steps`.
