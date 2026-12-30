"""Lazy zero-copy observation view exposed to OX Options and Policies."""

from __future__ import annotations

from typing import Any

import numpy as np

from ox.env.luts import (
    _BODY_OFF,
    _DIRS4,
    _DIRS8,
    _ENCH_RE,
    _IS_BODY_LUT,
    _IS_BOULDER_LUT,
    _IS_CLOSED_DOOR_LUT,
    _IS_DOORWAY_LUT,
    _IS_MONSTER_LUT,
    _IS_PET_LUT,
    _IS_TRAP_LUT,
    _IS_VIS_OBJ_LUT,
    _MAX_GLYPH,
    _MON_IDX_LUT,
    _MON_INFO_LUT,
    _NUM_MONS,
    _NUM_OBJS,
    _OBJ_IDX_LUT,
    _OBJ_INFO_LUT,
    _PASSABLE_CHAR_LUT,
    _QTY_RE,
    _UNPAID_RE,
    _WALKABLE_GLYPH_LUT,
    BL_AC,
    BL_CAP,
    BL_CONDITION,
    BL_DEPTH,
    BL_DLEVEL,
    BL_DNUM,
    BL_EXP,
    BL_GOLD,
    BL_HP,
    BL_HPMAX,
    BL_HUNGER,
    BL_SCORE,
    BL_TIME,
    BL_X,
    BL_XP,
    BL_Y,
    HUNGER_NAMES,
    OBS_IDX,
    OCLASS_NAMES,
    _decode_cstr,
    _prompt_type_of,
    nh,
)
from ox.env.memory import (
    InvItem,
    MapMemory,
    MonsterObs,
    ObjectObs,
    monster_meta_by_idx,
    monster_meta_from_corpse_name,
)
from ox.env.path import bfs_distances, path_step
from ox.types import EventDelta


class Obs:
    """Lazy zero-copy observation exposed to OX Options/Policies."""

    def __init__(
        self,
        tup: tuple[Any, ...],
        *,
        step_count: int,
        memory: MapMemory,
        message_override: str | None = None,
        delta: EventDelta | None = None,
        prompt_cache: str | None = None,
    ) -> None:
        self._t = tup
        self._bl: np.ndarray = tup[OBS_IDX["blstats"]]
        self._chars: np.ndarray = tup[OBS_IDX["chars"]]
        self._glyphs: np.ndarray = tup[OBS_IDX["glyphs"]]
        self._y = int(self._bl[BL_Y])
        self._x = int(self._bl[BL_X])
        self.step_count = int(step_count)
        self.mem = memory
        self.delta: EventDelta = delta if delta is not None else EventDelta()
        self.params: dict[str, float | int] = memory.params
        self._msg_override = message_override
        self._passable_cache: np.ndarray | None = None
        self._safe_passable_cache: np.ndarray | None = None
        self._door_mask_cache: np.ndarray | None = None
        self._trap_mask_cache: np.ndarray | None = None
        self._boulder_mask_cache: np.ndarray | None = None
        self._frontier_cache_incl: np.ndarray | None = None
        self._frontier_cache_excl: np.ndarray | None = None
        self._bfs_cache: dict[tuple[bool, bool], np.ndarray] = {}
        self._mons_cache_excl: list[MonsterObs] | None = None
        self._mons_cache_all: list[MonsterObs] | None = None
        self._objs_cache: list[ObjectObs] | None = None
        self._inv_cache: list[InvItem] | None = None
        self._prompt_cache: str | None = prompt_cache

    @property
    def blstats(self) -> np.ndarray:
        return self._bl

    @property
    def chars(self) -> np.ndarray:
        return self._chars

    @property
    def glyphs(self) -> np.ndarray:
        return self._glyphs

    @property
    def y(self) -> int:
        return self._y

    @property
    def x(self) -> int:
        return self._x

    @property
    def pos(self) -> tuple[int, int]:
        return (self._y, self._x)

    @property
    def hp(self) -> int:
        return int(self.blstats[BL_HP])

    @property
    def max_hp(self) -> int:
        return int(self.blstats[BL_HPMAX])

    @property
    def ac(self) -> int:
        return int(self.blstats[BL_AC])

    @property
    def xp_level(self) -> int:
        return int(self.blstats[BL_XP])

    @property
    def xp_points(self) -> int:
        return int(self.blstats[BL_EXP])

    @property
    def gold(self) -> int:
        return int(self.blstats[BL_GOLD])

    @property
    def score(self) -> int:
        return int(self.blstats[BL_SCORE])

    @property
    def depth(self) -> int:
        return int(self.blstats[BL_DEPTH])

    @property
    def dlevel(self) -> int:
        return int(self.blstats[BL_DLEVEL])

    @property
    def dungeon_num(self) -> int:
        return int(self.blstats[BL_DNUM])

    @property
    def turn(self) -> int:
        return int(self.blstats[BL_TIME])

    @property
    def hunger_state(self) -> int:
        return int(self.blstats[BL_HUNGER])

    @property
    def hunger_name(self) -> str:
        idx = self.hunger_state
        return HUNGER_NAMES[idx] if 0 <= idx < len(HUNGER_NAMES) else "Unknown"

    @property
    def encumbrance(self) -> int:
        return int(self.blstats[BL_CAP])

    @property
    def condition_mask(self) -> int:
        return int(self.blstats[BL_CONDITION])

    @property
    def is_blind(self) -> bool:
        return bool(self.condition_mask & int(nh.BL_MASK_BLIND))

    @property
    def is_confused(self) -> bool:
        return bool(self.condition_mask & int(nh.BL_MASK_CONF))

    @property
    def is_stunned(self) -> bool:
        return bool(self.condition_mask & int(nh.BL_MASK_STUN))

    @property
    def consecutive_stalls(self) -> int:
        return int(self.mem.consecutive_stalls)

    @property
    def turn_advanced(self) -> bool:
        return bool(self.mem.last_turn_advanced)

    @property
    def terrain_under_player(self) -> str:
        """Terrain/item char remembered under `@` right before the player stepped onto it."""
        return self.mem.under_char.get((self.dungeon_num, self.dlevel), "")

    @property
    def in_moveloop(self) -> bool:
        return bool(self._t[OBS_IDX["program_state"]][3])

    @property
    def message(self) -> str:
        if self._msg_override is not None:
            return self._msg_override
        return _decode_cstr(self._t[OBS_IDX["message"]])

    @property
    def prompt_type(self) -> str:
        if self._prompt_cache is None:
            self._prompt_cache = _prompt_type_of(self._t)
        return self._prompt_cache

    @property
    def waiting_for_space(self) -> bool:
        return bool(self._t[OBS_IDX["internal"]][3])

    @property
    def in_text_prompt(self) -> bool:
        return bool(self._t[OBS_IDX["internal"]][2])

    @property
    def in_yn_prompt(self) -> bool:
        return self.prompt_type == "yn"

    @property
    def in_gameover_prompt(self) -> bool:
        return self.prompt_type == "gameover"

    @property
    def in_menu(self) -> bool:
        return self.prompt_type == "menu"

    @property
    def in_getdir_prompt(self) -> bool:
        return self.prompt_type == "getdir"

    @property
    def in_getobj_prompt(self) -> bool:
        return self.prompt_type == "getobj"

    def char_at(self, y: int, x: int) -> str:
        h, w = int(self.chars.shape[0]), int(self.chars.shape[1])
        if 0 <= y < h and 0 <= x < w:
            return chr(int(self.chars[y, x]))
        return " "

    def _merged_glyphs(self) -> np.ndarray:
        mem_g = self.mem.remembered_glyphs
        cur_c = self._chars
        cur_g = self._glyphs
        return np.where(cur_c != ord(" "), cur_g, mem_g)

    @property
    def door_mask(self) -> np.ndarray:
        """2D bool mask of all remembered/visible doorway tiles (open, closed, empty) — forbid diag."""
        if self._door_mask_cache is not None:
            return self._door_mask_cache
        mg = self._merged_glyphs()
        in_range = (mg >= 0) & (mg < _MAX_GLYPH)
        safe_g = np.where(in_range, mg, 0)
        dm = in_range & _IS_DOORWAY_LUT[safe_g]
        self._door_mask_cache = dm
        return dm

    @property
    def trap_mask(self) -> np.ndarray:
        if self._trap_mask_cache is not None:
            return self._trap_mask_cache
        mg = self._merged_glyphs()
        in_range = (mg >= 0) & (mg < _MAX_GLYPH)
        safe_g = np.where(in_range, mg, 0)
        self._trap_mask_cache = in_range & _IS_TRAP_LUT[safe_g]
        return self._trap_mask_cache

    @property
    def boulder_mask(self) -> np.ndarray:
        if self._boulder_mask_cache is not None:
            return self._boulder_mask_cache
        mg = self._merged_glyphs()
        in_range = (mg >= 0) & (mg < _MAX_GLYPH)
        safe_g = np.where(in_range, mg, 0)
        self._boulder_mask_cache = in_range & _IS_BOULDER_LUT[safe_g]
        return self._boulder_mask_cache

    @property
    def boulder_positions(self) -> list[tuple[int, int]]:
        ys, xs = np.nonzero(self.boulder_mask)
        return [(int(y), int(x)) for y, x in zip(ys.tolist(), xs.tolist(), strict=False)]

    def is_boulder(self, y: int, x: int) -> bool:
        bm = self.boulder_mask
        h, w = int(bm.shape[0]), int(bm.shape[1])
        return 0 <= y < h and 0 <= x < w and bool(bm[y, x])

    @property
    def passable_mask(self) -> np.ndarray:
        if self._passable_cache is not None:
            return self._passable_cache
        mem_c = self.mem.remembered_chars
        cur_c = self._chars
        merged = np.where(cur_c != ord(" "), cur_c, mem_c)
        mask = _PASSABLE_CHAR_LUT[merged & 0xFF]
        glyphs = self._glyphs
        in_range = (glyphs >= 0) & (glyphs < _MAX_GLYPH)
        safe_g = np.where(in_range, glyphs, 0)
        mask = mask | (in_range & _WALKABLE_GLYPH_LUT[safe_g])
        h, w = int(glyphs.shape[0]), int(glyphs.shape[1])
        if 0 <= self._y < h and 0 <= self._x < w:
            mask[self._y, self._x] = True
        self._passable_cache = mask
        return mask

    @property
    def safe_passable_mask(self) -> np.ndarray:
        """Passable mask excluding known traps, boulders, and locked doors (self always True)."""
        if self._safe_passable_cache is not None:
            return self._safe_passable_cache
        mask = self.passable_mask & (~self.trap_mask) & (~self.boulder_mask)
        ld = self.mem.locked_doors
        if ld:
            mask = mask.copy()
            h, w = int(mask.shape[0]), int(mask.shape[1])
            for ly, lx in ld:
                if 0 <= ly < h and 0 <= lx < w:
                    mask[ly, lx] = False
        if 0 <= self._y < int(mask.shape[0]) and 0 <= self._x < int(mask.shape[1]):
            mask[self._y, self._x] = True
        self._safe_passable_cache = mask
        return mask

    @property
    def is_on_stairs_down(self) -> bool:
        return (self._y, self._x) in self.mem.stairs_down.get(self.mem.last_level, set())

    @property
    def stairs_down_positions(self) -> list[tuple[int, int]]:
        return self.mem.current_stairs_down

    @property
    def stairs_up_positions(self) -> list[tuple[int, int]]:
        return self.mem.current_stairs_up

    def is_closed_door(self, y: int, x: int) -> bool:
        h, w = int(self._glyphs.shape[0]), int(self._glyphs.shape[1])
        if not (0 <= y < h and 0 <= x < w):
            return False
        g = int(self._glyphs[y, x])
        return 0 <= g < _MAX_GLYPH and bool(_IS_CLOSED_DOOR_LUT[g])

    def adjacent_closed_doors(self) -> list[tuple[int, int]]:
        """Returns **absolute `(y, x)`** coords of adjacent closed doors (convert to `(y - obs.y, x - obs.x)` for `seq(Action.OPEN, ...)`)."""
        out: list[tuple[int, int]] = []
        for dy, dx in _DIRS8:
            ny, nx = self._y + dy, self._x + dx
            if self.is_closed_door(ny, nx):
                out.append((ny, nx))
        return out

    def objects_here(self) -> list[ObjectObs]:
        """Returns floor objects/corpses remembered under `@` (since `visible_objects()` hides `@`'s tile)."""
        return list(self.mem.objects_by_level.get(self.mem.last_level, {}).get((self._y, self._x), ()))

    def unexplored_frontier_mask(self, *, include_doors: bool = True) -> np.ndarray:
        """Boolean mask of passable tiles adjacent to unknown (`' '`) tiles (optionally incl. closed doors)."""
        cached = self._frontier_cache_incl if include_doors else self._frontier_cache_excl
        if cached is not None:
            return cached
        mem_c = self.mem.remembered_chars
        cur_c = self._chars
        merged = np.where(cur_c != ord(" "), cur_c, mem_c)
        unknown = merged == ord(" ")
        h, w = int(unknown.shape[0]), int(unknown.shape[1])
        adj_unk = np.zeros((h, w), dtype=bool)
        for dy, dx in _DIRS4:
            ys = slice(max(0, -dy), h - max(0, dy))
            xs = slice(max(0, -dx), w - max(0, dx))
            yd = slice(max(0, dy), h - max(0, -dy))
            xd = slice(max(0, dx), w - max(0, -dx))
            adj_unk[yd, xd] |= unknown[ys, xs]
        res = self.passable_mask & adj_unk
        mg = self._merged_glyphs()
        in_range = (mg >= 0) & (mg < _MAX_GLYPH)
        safe_g = np.where(in_range, mg, 0)
        closed_doors = in_range & _IS_CLOSED_DOOR_LUT[safe_g]
        if include_doors:
            res = res | closed_doors
            ld = self.mem.locked_doors
            if ld:
                res = res.copy()
                for ly, lx in ld:
                    if 0 <= ly < h and 0 <= lx < w:
                        res[ly, lx] = False
            self._frontier_cache_incl = res
        else:
            res = res & (~closed_doors)
            self._frontier_cache_excl = res
        return res

    def bfs_distances(
        self,
        mask: np.ndarray,
        start: tuple[int, int] | None = None,
        *,
        allow_diagonal: bool = True,
        no_diag: np.ndarray | None = None,
    ) -> np.ndarray:
        if (
            start is None
            and mask is self._passable_cache
            and (no_diag is None or no_diag is self._door_mask_cache)
        ):
            key = (bool(allow_diagonal), no_diag is not None)
            cached = self._bfs_cache.get(key)
            if cached is not None:
                return cached
            arr = bfs_distances(mask, (self._y, self._x), allow_diagonal=allow_diagonal, no_diag=no_diag)
            arr.setflags(write=False)
            self._bfs_cache[key] = arr
            return arr
        return bfs_distances(mask, start or (self._y, self._x), allow_diagonal=allow_diagonal, no_diag=no_diag)

    def path_step(
        self,
        mask: np.ndarray,
        target: tuple[int, int],
        start: tuple[int, int] | None = None,
        *,
        allow_diagonal: bool = True,
        no_diag: np.ndarray | None = None,
    ) -> tuple[int, int]:
        return path_step(
            mask,
            start or (self._y, self._x),
            target,
            allow_diagonal=allow_diagonal,
            no_diag=no_diag,
        )

    def visible_monsters(self, *, exclude_self: bool = True) -> list[MonsterObs]:
        cached = self._mons_cache_excl if exclude_self else self._mons_cache_all
        if cached is not None:
            return cached
        glyphs = self._glyphs
        chars = self._chars
        in_range = (glyphs >= 0) & (glyphs < _MAX_GLYPH)
        safe_g = np.where(in_range, glyphs, 0)
        ys, xs = np.nonzero(in_range & _IS_MONSTER_LUT[safe_g])
        out: list[MonsterObs] = []
        sy, sx = self._y, self._x
        for yy, xx in zip(ys.tolist(), xs.tolist(), strict=False):
            if exclude_self and yy == sy and xx == sx:
                continue
            g = int(glyphs[yy, xx])
            m_idx = int(_MON_IDX_LUT[g])
            if 0 <= m_idx < _NUM_MONS:
                mname, diff, lvl, spd, ac, mr, nut, f1, f2, f3, conv, res = _MON_INFO_LUT[m_idx]
            else:
                mname, diff, lvl, spd, ac, mr, nut, f1, f2, f3, conv, res = (
                    "unknown", 0, 0, 0, 10, 0, 0, 0, 0, 0, 0, 0,
                )
            out.append(
                MonsterObs(
                    y=yy,
                    x=xx,
                    char=chr(int(chars[yy, xx])),
                    glyph=g,
                    name=mname,
                    is_pet=bool(_IS_PET_LUT[g]),
                    difficulty=diff,
                    level=lvl,
                    speed=spd,
                    ac=ac,
                    mr=mr,
                    nutrition=nut,
                    flags1=f1,
                    flags2=f2,
                    flags3=f3,
                    conveys=conv,
                    resists=res,
                )
            )
        if exclude_self:
            self._mons_cache_excl = out
        else:
            self._mons_cache_all = out
        return out

    def adjacent_monsters(self, *, exclude_pets: bool = True) -> list[MonsterObs]:
        """Returns Chebyshev-distance-1 monsters (excluding pets by default)."""
        sy, sx = self._y, self._x
        return [
            m
            for m in self.visible_monsters(exclude_self=True)
            if max(abs(m.y - sy), abs(m.x - sx)) == 1 and (not exclude_pets or not m.is_pet)
        ]

    def visible_objects(self) -> list[ObjectObs]:
        if self._objs_cache is not None:
            return self._objs_cache
        glyphs = self._glyphs
        chars = self._chars
        in_range = (glyphs >= 0) & (glyphs < _MAX_GLYPH)
        safe_g = np.where(in_range, glyphs, 0)
        ys, xs = np.nonzero(in_range & _IS_VIS_OBJ_LUT[safe_g])
        out: list[ObjectObs] = []
        for yy, xx in zip(ys.tolist(), xs.tolist(), strict=False):
            g = int(glyphs[yy, xx])
            if _IS_BODY_LUT[g]:
                m_idx = g - _BODY_OFF
                cm = monster_meta_by_idx(m_idx)
                cname = f"{cm.name} corpse" if cm is not None else "corpse"
                out.append(
                    ObjectObs(
                        y=yy,
                        x=xx,
                        char=chr(int(chars[yy, xx])),
                        glyph=g,
                        name=cname,
                        oclass_name="food",
                        is_corpse=True,
                        corpse_monster=cm,
                    )
                )
            else:
                o_idx = int(_OBJ_IDX_LUT[g])
                oname, oc_name = _OBJ_INFO_LUT[o_idx] if 0 <= o_idx < _NUM_OBJS else ("unknown", "unknown")
                out.append(
                    ObjectObs(
                        y=yy,
                        x=xx,
                        char=chr(int(chars[yy, xx])),
                        glyph=g,
                        name=oname,
                        oclass_name=oc_name,
                        is_corpse=False,
                    )
                )
        self._objs_cache = out
        return out

    @property
    def inventory(self) -> list[InvItem]:
        if self._inv_cache is not None:
            return self._inv_cache
        inv_strs = self._t[OBS_IDX["inv_strs"]]
        inv_lets = self._t[OBS_IDX["inv_letters"]]
        inv_oclasses = self._t[OBS_IDX["inv_oclasses"]]
        inv_glyphs = self._t[OBS_IDX["inv_glyphs"]]
        items: list[InvItem] = []
        for i in range(len(inv_lets)):
            let_i = int(inv_lets[i])
            if let_i == 0:
                continue
            name = _decode_cstr(inv_strs[i])
            if not name:
                continue
            oc_n = OCLASS_NAMES.get(int(inv_oclasses[i]), "unknown")
            low = name.lower()
            m_q = _QTY_RE.match(name)
            qty = int(m_q.group(1)) if m_q else 1
            m_e = _ENCH_RE.search(name)
            ench = int(m_e.group(1)) if m_e else None
            m_u = _UNPAID_RE.search(name)
            unpaid = int(m_u.group(1)) if m_u else 0
            is_corpse = "corpse" in low
            cm = monster_meta_from_corpse_name(name) if is_corpse else None
            items.append(
                InvItem(
                    letter=chr(let_i),
                    name=name,
                    oclass_name=oc_n,
                    glyph=int(inv_glyphs[i]),
                    is_food=oc_n == "food",
                    is_corpse=is_corpse,
                    is_weapon=oc_n == "weapon",
                    is_armor=oc_n == "armor",
                    is_potion=oc_n == "potion",
                    is_scroll=oc_n == "scroll",
                    is_wand=oc_n == "wand",
                    is_ring=oc_n == "ring",
                    is_tool=oc_n == "tool",
                    is_worn=("(being worn)" in low) or ("(on left hand)" in low) or ("(on right hand)" in low),
                    is_wielded=("(weapon in hand)" in low) or ("(in hand)" in low),
                    is_cursed="cursed" in low and "uncursed" not in low,
                    is_blessed="blessed" in low,
                    quantity=qty,
                    is_quivered="(in quiver)" in low,
                    unpaid_price=unpaid,
                    enchantment=ench,
                    corpse_monster=cm,
                )
            )
        self._inv_cache = items
        return items
