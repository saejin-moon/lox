"""Persistent per-episode floor memory and frozen entity observation dataclasses."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np

from ox.env.luts import (
    _BODY_OFF,
    _IS_BODY_LUT,
    _IS_CLOSED_DOOR_LUT,
    _IS_MONSTER_LUT,
    _IS_VIS_OBJ_LUT,
    _MAX_GLYPH,
    _MON_INFO_LUT,
    _MON_NAME_TO_IDX,
    _MON_NAMES_BY_LEN,
    _NUM_MONS,
    _NUM_OBJS,
    _OBJ_IDX_LUT,
    _OBJ_INFO_LUT,
    _STAIR_DOWN_CHAR,
    _STAIR_UP_CHAR,
    nh,
)


@dataclass(frozen=True)
class MonsterMeta:
    """1-to-1 mirror of NLE's C `permonst` struct flags/stats (zero hardcoded heuristics)."""

    name: str
    difficulty: int
    level: int
    speed: int
    ac: int
    mr: int = 0
    nutrition: int = 0
    flags1: int = 0
    flags2: int = 0
    flags3: int = 0
    conveys: int = 0
    resists: int = 0

    @property
    def is_acidic(self) -> bool:
        return bool(self.flags1 & 0x08000000)

    @property
    def is_poisonous(self) -> bool:
        return bool(self.flags1 & 0x10000000)

    @property
    def is_undead(self) -> bool:
        return bool(self.flags2 & 0x00000002)

    @property
    def is_human(self) -> bool:
        return bool(self.flags2 & 0x00000008)

    @property
    def is_demon(self) -> bool:
        return bool(self.flags2 & 0x00000100)

    @property
    def is_giant(self) -> bool:
        return bool(self.flags2 & 0x00002000)

    @property
    def is_domestic(self) -> bool:
        return bool(self.flags2 & 0x00400000)

    @property
    def conveys_fire_res(self) -> bool:
        return bool(self.conveys & 0x01)

    @property
    def conveys_cold_res(self) -> bool:
        return bool(self.conveys & 0x02)

    @property
    def conveys_sleep_res(self) -> bool:
        return bool(self.conveys & 0x04)

    @property
    def conveys_disint_res(self) -> bool:
        return bool(self.conveys & 0x08)

    @property
    def conveys_shock_res(self) -> bool:
        return bool(self.conveys & 0x10)

    @property
    def conveys_poison_res(self) -> bool:
        return bool(self.conveys & 0x20)


def monster_meta_by_idx(mon_idx: int) -> MonsterMeta | None:
    if 0 <= mon_idx < _NUM_MONS:
        mname, diff, lvl, spd, ac, mr, nut, f1, f2, f3, conv, res = _MON_INFO_LUT[mon_idx]
        return MonsterMeta(
            name=mname,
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
    return None


def monster_meta_from_corpse_name(item_name: str) -> MonsterMeta | None:
    """Resolves a corpse description (e.g. 'a fresh kobold corpse') via exact C `permonst.mname`."""
    low = item_name.lower()
    idx_c = low.find(" corpse")
    if idx_c < 0:
        return None
    head = low[:idx_c]
    for nm in _MON_NAMES_BY_LEN:
        if head.endswith(nm):
            return monster_meta_by_idx(_MON_NAME_TO_IDX[nm])
    return None


@dataclass(frozen=True)
class MonsterObs:
    y: int
    x: int
    char: str
    glyph: int
    name: str
    is_pet: bool
    difficulty: int
    level: int
    speed: int
    ac: int
    mr: int = 0
    nutrition: int = 0
    flags1: int = 0
    flags2: int = 0
    flags3: int = 0
    conveys: int = 0
    resists: int = 0

    @property
    def is_acidic(self) -> bool:
        return bool(self.flags1 & 0x08000000)

    @property
    def is_poisonous(self) -> bool:
        return bool(self.flags1 & 0x10000000)

    @property
    def is_undead(self) -> bool:
        return bool(self.flags2 & 0x00000002)

    @property
    def is_demon(self) -> bool:
        return bool(self.flags2 & 0x00000100)

    @property
    def is_domestic(self) -> bool:
        return bool(self.flags2 & 0x00400000)

    @property
    def info(self) -> MonsterObs:
        return self


@dataclass(frozen=True)
class ObjectObs:
    y: int
    x: int
    char: str
    glyph: int
    name: str
    oclass_name: str
    is_corpse: bool
    corpse_monster: MonsterMeta | None = None

    @property
    def is_food(self) -> bool:
        return self.oclass_name == "food"


@dataclass(frozen=True)
class InvItem:
    letter: str
    name: str
    oclass_name: str
    glyph: int
    is_food: bool
    is_corpse: bool
    is_weapon: bool
    is_armor: bool
    is_potion: bool
    is_scroll: bool
    is_wand: bool
    is_ring: bool
    is_tool: bool
    is_worn: bool
    is_wielded: bool
    is_cursed: bool
    is_blessed: bool
    quantity: int = 1
    is_quivered: bool = False
    unpaid_price: int = 0
    enchantment: int | None = None
    corpse_monster: MonsterMeta | None = None


class MapMemory:
    """Minimal per-episode persistent floor memory (fixed object, NOT a dict)."""

    def __init__(self, shape: tuple[int, int] = (21, 79)) -> None:
        self._shape = shape
        self.visited_by_level: dict[tuple[int, int], np.ndarray] = {}
        self.seen_by_level: dict[tuple[int, int], np.ndarray] = {}
        self.glyphs_by_level: dict[tuple[int, int], np.ndarray] = {}
        self.stairs_down: dict[tuple[int, int], set[tuple[int, int]]] = {}
        self.stairs_up: dict[tuple[int, int], set[tuple[int, int]]] = {}
        self.locked_doors_by_level: dict[tuple[int, int], set[tuple[int, int]]] = {}
        self.searched_by_level: dict[tuple[int, int], dict[tuple[int, int], int]] = {}
        self.objects_by_level: dict[tuple[int, int], dict[tuple[int, int], list[ObjectObs]]] = {}
        self.stair_graph: dict[tuple[int, int], set[tuple[int, int]]] = {}
        self.visit_count: dict[tuple[int, int], np.ndarray] = {}
        self.under_char: dict[tuple[int, int], str] = {}
        self.under_glyph: dict[tuple[int, int], int] = {}
        self.pos_history: deque[tuple[int, int, int, int]] = deque(maxlen=6)
        self.last_level: tuple[int, int] = (0, 1)
        self.consecutive_stalls: int = 0
        self.last_turn_advanced: bool = True
        self.params: dict[str, float | int] = {}

    def _ensure_level(self, level_key: tuple[int, int]) -> None:
        if level_key not in self.visited_by_level:
            self.visited_by_level[level_key] = np.zeros(self._shape, dtype=bool)
            self.seen_by_level[level_key] = np.full(self._shape, ord(" "), dtype=np.int16)
            self.glyphs_by_level[level_key] = np.full(self._shape, int(nh.GLYPH_CMAP_OFF), dtype=np.int32)
            self.visit_count[level_key] = np.zeros(self._shape, dtype=np.int32)
            self.stairs_down[level_key] = set()
            self.stairs_up[level_key] = set()
            self.locked_doors_by_level[level_key] = set()
            self.searched_by_level[level_key] = {}
            self.objects_by_level[level_key] = {}

    def update(
        self,
        *,
        level_key: tuple[int, int],
        y: int,
        x: int,
        chars: np.ndarray,
        glyphs: np.ndarray,
        turn_advanced: bool,
    ) -> str:
        """Updates remembered floor arrays and returns remembered terrain char under `(y, x)`."""
        prev_lvl = self.last_level
        self._ensure_level(level_key)
        if level_key != prev_lvl:
            self.stair_graph.setdefault(prev_lvl, set()).add(level_key)
            self.pos_history.clear()
        self.last_level = level_key
        h, w = self._shape
        vis = self.visited_by_level[level_key]
        seen = self.seen_by_level[level_key]
        mg = self.glyphs_by_level[level_key]
        vc = self.visit_count[level_key]

        # Capture what was at (y, x) BEFORE overwriting with '@'
        prev_ch = chr(int(seen[y, x])) if (0 <= y < h and 0 <= x < w and int(seen[y, x]) != ord(" ")) else ""
        if 0 <= y < h and 0 <= x < w:
            vis[y, x] = True
            vc[y, x] += 1
            if prev_ch and prev_ch != "@":
                self.under_char[level_key] = prev_ch
                self.under_glyph[level_key] = int(mg[y, x])
            self.pos_history.append((level_key[0], level_key[1], int(y), int(x)))

        non_blank = chars != ord(" ")
        is_self = np.zeros_like(non_blank)
        if 0 <= y < h and 0 <= x < w:
            is_self[y, x] = True
        upd = non_blank & (~is_self)
        seen[upd] = chars[upd]
        mg[upd] = glyphs[upd]

        # Track visible objects/corpses per tile (excluding self tile since '@' masks it).
        in_range = (glyphs >= 0) & (glyphs < _MAX_GLYPH) & (~is_self)
        safe_g = np.where(in_range, glyphs, 0)
        obj_map = self.objects_by_level[level_key]
        oys, oxs = np.nonzero(in_range & _IS_VIS_OBJ_LUT[safe_g])
        for oy, ox in zip(oys.tolist(), oxs.tolist(), strict=False):
            g = int(glyphs[oy, ox])
            if _IS_BODY_LUT[g]:
                m_idx = g - _BODY_OFF
                cm = monster_meta_by_idx(m_idx)
                cname = f"{cm.name} corpse" if cm is not None else "corpse"
                obj_map[(oy, ox)] = [
                    ObjectObs(
                        y=oy,
                        x=ox,
                        char=chr(int(chars[oy, ox])),
                        glyph=g,
                        name=cname,
                        oclass_name="food",
                        is_corpse=True,
                        corpse_monster=cm,
                    )
                ]
            else:
                o_idx = int(_OBJ_IDX_LUT[g])
                oname, oc_name = _OBJ_INFO_LUT[o_idx] if 0 <= o_idx < _NUM_OBJS else ("unknown", "unknown")
                obj_map[(oy, ox)] = [
                    ObjectObs(y=oy, x=ox, char=chr(int(chars[oy, ox])), glyph=g, name=oname, oclass_name=oc_name, is_corpse=False)
                ]
        # Clear cached floor object when we now directly see a bare non-object tile (except '@').
        if obj_map:
            for pos in list(obj_map.keys()):
                py, px = pos
                if (py, px) != (y, x) and 0 <= py < h and 0 <= px < w and bool(upd[py, px]):
                    gv = int(glyphs[py, px])
                    if not (0 <= gv < _MAX_GLYPH and bool(_IS_VIS_OBJ_LUT[gv] or _IS_MONSTER_LUT[gv])):
                        del obj_map[pos]

        # Clear locked door status if we now see it opened (no longer a closed door glyph).
        ld = self.locked_doors_by_level[level_key]
        if ld:
            for dpos in list(ld):
                dy, dx = dpos
                if 0 <= dy < h and 0 <= dx < w and bool(upd[dy, dx]):
                    gv = int(glyphs[dy, dx])
                    if not (0 <= gv < _MAX_GLYPH and bool(_IS_CLOSED_DOOR_LUT[gv])):
                        ld.discard(dpos)

        # Fast C memchr gate before allocating np.nonzero arrays for stairs.
        raw_chars = chars.tobytes()
        if b">" in raw_chars:
            sd = self.stairs_down[level_key]
            ys_d, xs_d = np.nonzero((chars == _STAIR_DOWN_CHAR) & (~is_self))
            for sy, sx in zip(ys_d.tolist(), xs_d.tolist(), strict=False):
                sd.add((int(sy), int(sx)))
        if b"<" in raw_chars:
            su = self.stairs_up[level_key]
            ys_u, xs_u = np.nonzero((chars == _STAIR_UP_CHAR) & (~is_self))
            for sy, sx in zip(ys_u.tolist(), xs_u.tolist(), strict=False):
                su.add((int(sy), int(sx)))

        self.last_turn_advanced = bool(turn_advanced)
        if turn_advanced:
            self.consecutive_stalls = 0
        else:
            self.consecutive_stalls += 1
        return self.under_char.get(level_key, "")

    @property
    def visited(self) -> np.ndarray:
        self._ensure_level(self.last_level)
        return self.visited_by_level[self.last_level]

    @property
    def visit_count_grid(self) -> np.ndarray:
        self._ensure_level(self.last_level)
        return self.visit_count[self.last_level]

    @property
    def remembered_chars(self) -> np.ndarray:
        self._ensure_level(self.last_level)
        return self.seen_by_level[self.last_level]

    @property
    def remembered_glyphs(self) -> np.ndarray:
        self._ensure_level(self.last_level)
        return self.glyphs_by_level[self.last_level]

    @property
    def locked_doors(self) -> set[tuple[int, int]]:
        self._ensure_level(self.last_level)
        return self.locked_doors_by_level[self.last_level]

    @property
    def searched_counts(self) -> dict[tuple[int, int], int]:
        self._ensure_level(self.last_level)
        return self.searched_by_level[self.last_level]

    @property
    def is_oscillating(self) -> bool:
        if len(self.pos_history) < 4:
            return False
        p0, p1, p2, p3 = (
            self.pos_history[-4],
            self.pos_history[-3],
            self.pos_history[-2],
            self.pos_history[-1],
        )
        return p0 == p2 and p1 == p3 and p0 != p1

    @property
    def current_stairs_down(self) -> list[tuple[int, int]]:
        return sorted(self.stairs_down.get(self.last_level, set()))

    @property
    def current_stairs_up(self) -> list[tuple[int, int]]:
        return sorted(self.stairs_up.get(self.last_level, set()))
