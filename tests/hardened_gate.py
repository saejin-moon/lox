"""Stage 3B Blind Hardened Gate for Phase 1 `lox/env/`.

Targets each of the 11 surviving mutants (M02, M03, M05, M11, M13, M14, M16,
M19, M23, M27, M28) using only `SPEC.md`, `lox/env/contracts.py`, `.pyi` stubs,
and public APIs (`FloorMemory`, `WorldMemory`, `GameState`, `NetHackHarness`,
`NetHackCheckpointAdapter`).
"""

from __future__ import annotations

import hashlib
import json
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import nle
import numpy as np
import pytest
from nle import nethack as _nle_nh

nh: Any = _nle_nh


# ---------------------------------------------------------------------------
# Local Test Helpers (Public NLE + Synthetic Observation Construction)
# ---------------------------------------------------------------------------


def _find_cmap_glyph(explanation: str) -> int:
    """Locate a cmap glyph by exact NLE symdef explanation."""
    for g in range(nh.MAX_GLYPH):
        if nh.glyph_is_cmap(g):
            sd = nh.symdef.from_idx(nh.glyph_to_cmap(g))
            if sd.explanation == explanation:
                return int(g)
    raise AssertionError(f"Missing cmap glyph for {explanation!r}")


def _find_first_trap_glyph() -> int:
    """Locate a trap cmap glyph via NLE."""
    for g in range(nh.MAX_GLYPH):
        if nh.glyph_is_trap(g):
            return int(g)
    raise AssertionError("No trap glyph found in NLE")


def _find_first_non_boulder_object_glyph() -> int:
    """Locate a regular non-boulder object glyph via NLE."""
    for g in range(nh.MAX_GLYPH):
        if (
            nh.glyph_is_object(g)
            and not nh.glyph_is_body(g)
            and not nh.glyph_is_statue(g)
        ):
            oc = nh.objclass(nh.glyph_to_obj(g))
            if nh.OBJ_NAME(oc) != "boulder":
                return int(g)
    raise AssertionError("No regular object glyph found in NLE")


def _find_monster_glyph(name: str) -> int:
    """Locate the monster glyph for `name` via NLE permonst."""
    mon_off = int(getattr(nh, "GLYPH_MON_OFF", 0))
    for mid in range(nh.NUMMONS):
        pm = nh.permonst(mid)
        if (pm.mname or "").lower() == name.lower():
            return mon_off + mid
    raise AssertionError(f"Missing monster {name!r}")


def _encode_ascii_row(text: str, width: int) -> np.ndarray:
    """Encode an ASCII string into a zero-padded uint8 buffer of length `width`."""
    arr = np.zeros(width, dtype=np.uint8)
    raw = text.encode("latin-1", errors="replace")[:width]
    if raw:
        arr[: len(raw)] = np.frombuffer(raw, dtype=np.uint8)
    return arr


def _make_raw_obs(
    height: int = 21,
    width: int = 79,
    *,
    y: int = 10,
    x: int = 20,
    depth: int = 1,
    dungeon_num: int = 0,
    level_num: int = 1,
    turn: int = 1,
    message: str = "",
    internal: list[int] | None = None,
    program_state: list[int] | None = None,
    tty_rows: list[str] | None = None,
) -> dict[str, np.ndarray]:
    """Build a valid synthetic NLE observation dict."""
    from lox.env.contracts import S_STONE_GLYPH

    blstats = np.zeros(27, dtype=np.int64)
    blstats[0] = x
    blstats[1] = y
    blstats[10] = 14
    blstats[11] = 14
    blstats[12] = depth
    blstats[20] = turn
    blstats[23] = dungeon_num
    blstats[24] = level_num

    obs: dict[str, np.ndarray] = {
        "glyphs": np.full((height, width), S_STONE_GLYPH, dtype=np.int16),
        "chars": np.full((height, width), ord(" "), dtype=np.uint8),
        "colors": np.zeros((height, width), dtype=np.uint8),
        "specials": np.zeros((height, width), dtype=np.uint8),
        "blstats": blstats,
        "message": _encode_ascii_row(message, 256),
        "inv_glyphs": np.zeros(55, dtype=np.int16),
        "inv_strs": np.zeros((55, 80), dtype=np.uint8),
        "inv_letters": np.zeros(55, dtype=np.uint8),
        "inv_oclasses": np.zeros(55, dtype=np.uint8),
    }
    if internal is not None:
        arr = np.zeros(9, dtype=np.int32)
        arr[: len(internal)] = internal[:9]
        obs["internal"] = arr
    if program_state is not None:
        arr = np.zeros(6, dtype=np.int32)
        arr[: len(program_state)] = program_state[:6]
        obs["program_state"] = arr
    if tty_rows is not None:
        tty = np.full((24, 80), ord(" "), dtype=np.uint8)
        for r_idx, row_str in enumerate(tty_rows[:24]):
            raw = row_str.encode("latin-1", errors="replace")[:80]
            if raw:
                tty[r_idx, : len(raw)] = np.frombuffer(raw, dtype=np.uint8)
        obs["tty_chars"] = tty
        obs["tty_colors"] = np.zeros((24, 80), dtype=np.int8)
        obs["tty_cursor"] = np.array([0, 0], dtype=np.uint8)
    return obs


@contextmanager
def _force_python_fallback(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Temporarily disable `lox_core` and `_HAS_RUST_FLOOR_MEM` across `lox.env`."""
    from lox.env import memory as mem_mod
    from lox.env import state as state_mod
    from lox.env import types as types_mod

    with monkeypatch.context() as mp:
        for mod_name, mod_obj in list(sys.modules.items()):
            if mod_name.startswith("lox.env") and mod_obj is not None:
                if hasattr(mod_obj, "_HAS_RUST_FLOOR_MEM"):
                    mp.setattr(mod_obj, "_HAS_RUST_FLOOR_MEM", False)
                if hasattr(mod_obj, "lox_core"):
                    mp.setattr(mod_obj, "lox_core", None)
        mp.setattr(mem_mod, "_HAS_RUST_FLOOR_MEM", False, raising=False)
        mp.setattr(mem_mod, "lox_core", None, raising=False)
        mp.setattr(types_mod, "_HAS_RUST_FLOOR_MEM", False, raising=False)
        mp.setattr(types_mod, "lox_core", None, raising=False)
        mp.setattr(state_mod, "_HAS_RUST_FLOOR_MEM", False, raising=False)
        mp.setattr(state_mod, "lox_core", None, raising=False)
        yield


# ---------------------------------------------------------------------------
# M02: `compute_passability_masks` `is_on_stairs_down` hero-tile override
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_m02_is_on_stairs_down_overrides_non_stairs_and_hazard_on_hero_tile(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """is_on_stairs_down=True forces passable & non-hazard on hero tile in Python fallback."""
    from lox.env.memory import WorldMemory
    from lox.env.state import GameState

    hero_g = _find_monster_glyph("valkyrie")
    wall_g = _find_cmap_glyph("wall")
    poison_cloud_g = _find_cmap_glyph("poison cloud")
    trap_g = _find_first_trap_glyph()
    sy, sx = 10, 20

    with _force_python_fallback(monkeypatch):
        # 1. Detached GameState (mem=None) with is_on_stairs_down=True and non-'>' hero glyph
        obs_hero = _make_raw_obs(
            y=sy,
            x=sx,
            internal=[1, 0, 0, 0, 1, 0, 0, 0, 0],
            program_state=[0, 0, 0, 1, 0, 1],
        )
        obs_hero["glyphs"][sy, sx] = hero_g
        obs_hero["chars"][sy, sx] = ord("@")
        gs_hero = GameState(obs_hero)
        gs_hero.mem = None  # type: ignore[assignment]
        assert gs_hero.is_on_stairs_down is True
        assert bool(gs_hero.passable_mask[sy, sx]) is True
        assert bool(gs_hero.safe_passable_mask[sy, sx]) is True

        # 2. Detached GameState (mem=None) with hazard glyph on hero tile while on stairs down
        obs_haz = _make_raw_obs(
            y=sy,
            x=sx,
            internal=[1, 0, 0, 0, 1, 0, 0, 0, 0],
            program_state=[0, 0, 0, 1, 0, 1],
        )
        obs_haz["glyphs"][sy, sx] = poison_cloud_g
        obs_haz["chars"][sy, sx] = ord("#")
        gs_haz = GameState(obs_haz)
        gs_haz.mem = None  # type: ignore[assignment]
        assert bool(gs_haz.passable_mask[sy, sx]) is True
        assert bool(gs_haz.safe_passable_mask[sy, sx]) is True

        # 3. WorldMemory.update in Python fallback when remembered tile was previously wall
        mem = WorldMemory()
        floor = mem.get_floor(0, 1, shape=(21, 79))
        floor.remembered_chars[sy, sx] = ord("-")
        floor.remembered_glyphs[sy, sx] = wall_g
        _ = GameState(obs_hero, mem=mem)
        assert mem.remembered_chars[sy, sx] == ord(">")
        assert bool(mem.passable_mask[sy, sx]) is True
        assert bool(mem.safe_passable_mask[sy, sx]) is True

        # 4. Remembered trap on stairs down keeps passable=True while safe_passable=False
        mem_trap = WorldMemory()
        floor_trap = mem_trap.get_floor(0, 1, shape=(21, 79))
        floor_trap.remembered_trap_glyphs[sy, sx] = trap_g
        _ = GameState(obs_hero, mem=mem_trap)
        assert bool(mem_trap.passable_mask[sy, sx]) is True
        assert bool(mem_trap.safe_passable_mask[sy, sx]) is False


# ---------------------------------------------------------------------------
# M03: `compute_passability_masks` `~hazard` check in `safe_passable_mask`
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_m03_safe_passable_mask_excludes_passable_non_trap_hazard(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Passable non-trap hazard cmap tiles (e.g. poison cloud) are passable=True, safe=False."""
    from lox.env.memory import FloorMemory, WorldMemory
    from lox.env.state import GameState
    from lox.env.types import (
        _IS_HAZARD_CMAP_LUT,
        _IS_PASSABLE_CMAP_LUT,
        _IS_TRAP_LUT,
    )

    poison_cloud_g = _find_cmap_glyph("poison cloud")
    assert bool(_IS_PASSABLE_CMAP_LUT[poison_cloud_g]) is True
    assert bool(_IS_HAZARD_CMAP_LUT[poison_cloud_g]) is True
    assert bool(_IS_TRAP_LUT[poison_cloud_g]) is False

    with _force_python_fallback(monkeypatch):
        # 1. Direct FloorMemory recompute
        fm = FloorMemory()
        fm.ensure_shape(21, 79)
        fm.remembered_chars[4, 4] = ord("#")
        fm.remembered_glyphs[4, 4] = poison_cloud_g
        fm.remembered_trap_glyphs[4, 4] = 0
        fm._passable_dirty = True
        assert bool(fm.passable_mask[4, 4]) is True
        assert bool(fm.safe_passable_mask[4, 4]) is False

        # 2. WorldMemory.update Python fallback & detached GameState
        obs = _make_raw_obs(y=10, x=20)
        obs["glyphs"][4, 5] = poison_cloud_g
        obs["chars"][4, 5] = ord("#")
        mem = WorldMemory()
        gs = GameState(obs, mem=mem)
        assert mem.remembered_trap_glyphs[4, 5] == 0
        assert bool(mem.passable_mask[4, 5]) is True
        assert bool(mem.safe_passable_mask[4, 5]) is False

        gs.mem = None  # type: ignore[assignment]
        assert bool(gs.passable_mask[4, 5]) is True
        assert bool(gs.safe_passable_mask[4, 5]) is False


# ---------------------------------------------------------------------------
# M05: `flood_fill_shop_tiles` corridor '#' containment without '+' door
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_m05_shop_tiles_flood_fill_stops_at_adjacent_corridor_without_door() -> None:
    """Shop flood-fill must not spill from '.' interior into directly adjacent '#' corridor."""
    from lox.env.memory import WorldMemory
    from lox.env.state import GameState

    wall_g = _find_cmap_glyph("wall")
    floor_g = _find_cmap_glyph("floor of a room")
    corridor_g = _find_cmap_glyph("corridor")

    # Shop room: rows 4..8, cols 10..18; doorway at (6, 18) is corridor '#' (no '+')
    obs = _make_raw_obs(
        y=6,
        x=14,
        dungeon_num=0,
        level_num=2,
        turn=10,
        message="Welcome to Izchak's lighting store!",
    )
    for r in range(4, 9):
        for c in range(10, 19):
            if r in (4, 8) or c in (10, 18):
                obs["chars"][r, c] = ord("-") if r in (4, 8) else ord("|")
                obs["glyphs"][r, c] = wall_g
            else:
                obs["chars"][r, c] = ord(".")
                obs["glyphs"][r, c] = floor_g

    # Direct '#' corridor touching interior '.' at (6, 17) -> (6, 18) -> exterior room
    for c in range(18, 22):
        obs["chars"][6, c] = ord("#")
        obs["glyphs"][6, c] = corridor_g
    for r in range(5, 8):
        for c in range(22, 25):
            obs["chars"][r, c] = ord(".")
            obs["glyphs"][r, c] = floor_g

    mem = WorldMemory()
    gs = GameState(obs, mem=mem)

    expected_interior = {(r, c) for r in range(5, 8) for c in range(11, 18)}
    assert mem.shop_tiles == expected_interior
    assert (6, 18) not in mem.shop_tiles
    assert (6, 19) not in mem.shop_tiles
    assert (6, 23) not in mem.shop_tiles
    assert gs.in_shop is True


# ---------------------------------------------------------------------------
# M11: `WorldMemory.update` clears stale `remembered_obj_glyphs[sy, sx]`
# ---------------------------------------------------------------------------


@pytest.mark.unit
@pytest.mark.parametrize("use_python_fallback", [False, True])
@pytest.mark.parametrize(
    ("action_name", "msg"),
    [
        ("LOOK", "You see no objects here."),
        ("PICKUP", "You pick up a food ration."),
    ],
)
def test_m11_world_memory_clears_remembered_obj_glyphs_on_empty_pickup(
    monkeypatch: pytest.MonkeyPatch,
    use_python_fallback: bool,
    action_name: str,
    msg: str,
) -> None:
    """WorldMemory.update clears stale remembered_obj_glyphs[sy, sx] on empty/pickup/eat."""
    from contextlib import nullcontext

    from lox.env.memory import WorldMemory
    from lox.env.state import GameState

    obj_g = _find_first_non_boulder_object_glyph()
    hero_g = _find_monster_glyph("valkyrie")
    floor_g = _find_cmap_glyph("floor of a room")

    ctx = _force_python_fallback(monkeypatch) if use_python_fallback else nullcontext()
    with ctx:
        mem = WorldMemory()

        # Step 1: Object is visible at (10, 20) while hero stands at (10, 19)
        obs1 = _make_raw_obs(y=10, x=19, turn=1)
        obs1["glyphs"][10, 19] = hero_g
        obs1["chars"][10, 19] = ord("@")
        obs1["glyphs"][10, 20] = obj_g
        obs1["chars"][10, 20] = ord(")")
        _ = GameState(obs1, mem=mem)
        assert int(mem.remembered_obj_glyphs[10, 20]) == obj_g

        # Step 2: Hero moves onto (10, 20) -> hero glyph hides underlying object
        obs2 = _make_raw_obs(y=10, x=20, turn=2)
        obs2["glyphs"][10, 19] = floor_g
        obs2["chars"][10, 19] = ord(".")
        obs2["glyphs"][10, 20] = hero_g
        obs2["chars"][10, 20] = ord("@")
        _ = GameState(obs2, mem=mem)
        assert int(mem.remembered_obj_glyphs[10, 20]) == obj_g

        # Step 3: Empty-tile / pickup / eat message clears remembered_obj_glyphs[sy, sx]
        obs3 = _make_raw_obs(y=10, x=20, turn=3, message=msg)
        obs3["glyphs"][10, 20] = hero_g
        obs3["chars"][10, 20] = ord("@")
        st3 = GameState(obs3, mem=mem)
        mem.update(st3, action_name=action_name, messages=[msg])
        assert int(mem.remembered_obj_glyphs[10, 20]) == 0


# ---------------------------------------------------------------------------
# M13: `in_count_prompt` suppressed when `in_yn` (`internal[1] == 1`) is active
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_m13_in_count_prompt_suppressed_when_in_yn_active() -> None:
    """in_count_prompt must be False whenever internal[1] (in_yn) is active."""
    from lox.env.state import GameState

    for msg in ("Count: 5", "What do you want to drop? [abcd or ?*] 1"):
        gs_collision = GameState(
            _make_raw_obs(
                message=msg,
                internal=[1, 1, 0, 0, 0, 0, 0, 900, 0],
                program_state=[0, 0, 0, 1, 0, 1],
            )
        )
        assert gs_collision.is_in_moveloop is True
        assert gs_collision.is_in_yn is True
        assert gs_collision.in_count_prompt is False

        gs_count = GameState(
            _make_raw_obs(
                message=msg,
                internal=[1, 0, 0, 0, 0, 0, 0, 900, 0],
                program_state=[0, 0, 0, 1, 0, 1],
            )
        )
        assert gs_count.is_in_yn is False
        assert gs_count.in_count_prompt is True


# ---------------------------------------------------------------------------
# M14: `safe_nh_step` catches finished `RuntimeError` and propagates others
# ---------------------------------------------------------------------------


@pytest.mark.gym
def test_m14_safe_nh_step_handles_finished_runtime_error_and_propagates_other(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Finished NetHack RuntimeError sets done=True cleanly; unrelated RuntimeError propagates."""
    from lox.env.actions import Action
    from lox.env.contracts import StepInfo
    from lox.env.harness import NetHackHarness

    expected_keys = set(StepInfo.__annotations__.keys())

    h = NetHackHarness(max_steps=50, auto_dismiss_more=True)
    try:
        for err_msg in (
            "Called step on finished NetHack",
            "NetHack simulator already FINISHED",
        ):
            h.reset(seed=42)
            assert h.done is False
            real_nh = h.nh

            class _FinishedProxy:
                def __init__(self, target: Any, msg: str) -> None:
                    self._target = target
                    self._msg = msg

                def __getattr__(self, name: str) -> Any:
                    return getattr(self._target, name)

                def step(self, b: int) -> Any:
                    raise RuntimeError(self._msg)

            monkeypatch.setattr(h, "nh", _FinishedProxy(real_nh, err_msg))
            st, done, info = h.step(Action.WAIT)
            assert done is True
            assert h.done is True
            assert st is not None
            assert expected_keys.issubset(set(info.keys()))
            monkeypatch.setattr(h, "nh", real_nh)

        # Unrelated RuntimeError must propagate
        h.reset(seed=42)
        real_nh = h.nh

        class _CrashProxy:
            def __getattr__(self, name: str) -> Any:
                return getattr(real_nh, name)

            def step(self, b: int) -> Any:
                raise RuntimeError("unexpected NLE crash")

        monkeypatch.setattr(h, "nh", _CrashProxy())
        with pytest.raises(RuntimeError, match="unexpected NLE crash"):
            h.step(Action.WAIT)
        monkeypatch.setattr(h, "nh", real_nh)
    finally:
        h.close()


# ---------------------------------------------------------------------------
# M16: `NetHackHarness.step(seq(...))` does not abort on real count prompt
# ---------------------------------------------------------------------------


@pytest.mark.gym
def test_m16_seq_drop_with_count_prompt_completes_without_seq_aborted() -> None:
    """Real NLE count-prompt sequence seq(Action.DROP, '1', letter) sets seq_aborted=False."""
    from lox.env.actions import Action, seq
    from lox.env.harness import NetHackHarness

    h = NetHackHarness(max_steps=50, auto_dismiss_more=True)
    try:
        st0 = h.reset(seed=42)
        ration_items = [item for item in st0.inventory if item.is_food]
        assert len(ration_items) >= 1
        ration_letter = ration_items[0].letter

        bytes_before = len(h.action_bytes)
        st1, done, info = h.step(seq(Action.DROP, "1", ration_letter))

        assert done is False
        assert info["seq_aborted"] is False
        assert st1.turn > st0.turn
        assert "you drop" in st1.message.lower()
        assert len(h.action_bytes) == bytes_before + 3
        assert ration_letter not in {item.letter for item in st1.inventory}
    finally:
        h.close()


# ---------------------------------------------------------------------------
# M19: `xlogfile` death-cause extraction respects `_xlogfile_offset`
# ---------------------------------------------------------------------------


@pytest.mark.gym
def test_m19_xlogfile_offset_ignores_pre_reset_death_line(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Pre-reset xlogfile death= line must be ignored when current episode appends no entry."""
    from lox.env.actions import Action
    from lox.env.harness import NetHackHarness

    h = NetHackHarness(max_steps=50, auto_dismiss_more=True)
    try:
        h.reset(seed=42)
        vardir_attr = getattr(h.nh, "_vardir", None)
        assert vardir_attr is not None
        xlog_path = Path(vardir_attr) / "xlogfile"
        xlog_path.write_bytes(b"version=3.6.7\tdeath=killed by a stale newt\n")

        # reset() anchors _xlogfile_offset at EOF of the stale line
        h.reset(seed=42)
        real_nh = h.nh
        ps_idx = h.obs_idx_map["program_state"]
        msg_idx = h.obs_idx_map["message"]
        tty_idx = h.obs_idx_map.get("tty_chars")

        class _SuddenDeathProxy:
            def __getattr__(self, name: str) -> Any:
                return getattr(real_nh, name)

            def step(self, b: int) -> tuple[tuple[np.ndarray, ...], Any]:
                obs, _ = real_nh.step(b)
                obs_list = list(obs)
                ps = obs_list[ps_idx].copy()
                ps[0] = 1  # is_game_over = True
                obs_list[ps_idx] = ps
                obs_list[msg_idx] = _encode_ascii_row("You die...", 256)
                if tty_idx is not None:
                    tty = obs_list[tty_idx].copy()
                    tty[3] = _encode_ascii_row("killed by a grid bug", 80)
                    obs_list[tty_idx] = tty
                return tuple(obs_list), True

        monkeypatch.setattr(h, "nh", _SuddenDeathProxy())
        _, done, info = h.step(Action.WAIT)
        assert done is True
        assert info["death_cause"] != "killed by a stale newt"
        assert "stale newt" not in info["death_cause"]
        monkeypatch.setattr(h, "nh", real_nh)
    finally:
        h.close()


# ---------------------------------------------------------------------------
# M23: `NetHackCheckpointAdapter.options_fingerprint` canonical JSON (`fix_moon_phase: True`)
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_m23_options_fingerprint_matches_spec_canonical_sha256() -> None:
    """options_fingerprint matches SPEC §3.7 SHA-256[:32] with fix_moon_phase=True."""
    from lox.env.nethack.adapter import NetHackCheckpointAdapter

    adapter = NetHackCheckpointAdapter()
    h = adapter.make_harness(max_steps=50)
    try:
        base_payload: dict[str, Any] = {
            "allow_menu_linger": bool(h.allow_menu_linger),
            "auto_dismiss_more": bool(h.auto_dismiss_more),
            "fix_moon_phase": True,
            "nle_version": getattr(nle, "__version__", ""),
            "options": list(h.options),
            "role": h.role,
            "spawn_monsters": True,
        }
        expected = hashlib.sha256(
            json.dumps(base_payload, sort_keys=True, separators=(",", ":")).encode(
                "utf-8"
            )
        ).hexdigest()[:32]

        mutated_payload = dict(base_payload)
        mutated_payload["fix_moon_phase"] = False
        mutated_expected = hashlib.sha256(
            json.dumps(mutated_payload, sort_keys=True, separators=(",", ":")).encode(
                "utf-8"
            )
        ).hexdigest()[:32]

        fp_with_harness = adapter.options_fingerprint(h)
        fp_default = adapter.options_fingerprint()
        assert fp_with_harness == expected
        assert fp_default == expected
        assert fp_with_harness != mutated_expected
    finally:
        h.close()


# ---------------------------------------------------------------------------
# M27: `GameState.monster_info_by_name` trailing `'s'` plural stripping
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_m27_monster_info_by_name_plural_stripping() -> None:
    """GameState.monster_info_by_name resolves plural monster names via trailing-'s' strip."""
    from lox.env.state import GameState

    for plural, singular in (
        ("jackals", "jackal"),
        ("kobolds", "kobold"),
        ("newts", "newt"),
        ("bats", "bat"),
        ("grid bugs", "grid bug"),
    ):
        info = GameState.monster_info_by_name(plural)
        assert info is not None, f"Failed plural lookup for {plural!r}"
        assert info.name.lower() == singular

    # Short <= 3 char strings do not trigger invalid stripping
    assert GameState.monster_info_by_name("xs") is None


# ---------------------------------------------------------------------------
# M28: `GameState.unexplored_frontier_mask` Python fallback `include_doors`
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_m28_unexplored_frontier_mask_python_fallback_includes_closed_doors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Python fallback of unexplored_frontier_mask(include_doors=True) includes closed doors '+'."""
    from lox.env import grid_utils
    from lox.env.memory import WorldMemory
    from lox.env.state import GameState

    wall_g = _find_cmap_glyph("wall")
    floor_g = _find_cmap_glyph("floor of a room")
    closed_door_g = _find_cmap_glyph("closed door")

    # Build a fully explored room with a single unvisited closed door '+' at (10, 22)
    obs = _make_raw_obs(y=10, x=20, dungeon_num=0, level_num=1, turn=1)
    obs["chars"][:, :] = ord("-")
    obs["glyphs"][:, :] = wall_g

    for r in range(9, 12):
        for c in range(19, 22):
            obs["chars"][r, c] = ord(".")
            obs["glyphs"][r, c] = floor_g

    obs["chars"][10, 22] = ord("+")
    obs["glyphs"][10, 22] = closed_door_g

    mem = WorldMemory()
    gs = GameState(obs, mem=mem)
    mem.current_floor.visited[:, :] = True
    mem.current_floor.visited[10, 22] = False  # Closed door not stepped onto yet

    rust_incl = gs.unexplored_frontier_mask(include_doors=True)
    rust_excl = gs.unexplored_frontier_mask(include_doors=False)

    with _force_python_fallback(monkeypatch):
        py_incl = gs.unexplored_frontier_mask(include_doors=True)
        py_excl = gs.unexplored_frontier_mask(include_doors=False)

    # Tile (10, 21) borders only explored tiles plus closed door (10, 22)
    assert bool(py_incl[10, 21]) is True
    assert bool(py_excl[10, 21]) is False

    if grid_utils.HAS_RUST_CORE:
        assert np.array_equal(py_incl, rust_incl)
        assert np.array_equal(py_excl, rust_excl)
