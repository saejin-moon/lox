"""Clean zero-heuristic NetHack 3.6.6 environment wrapper with EventDelta & snapshot branching."""

from __future__ import annotations

import re
from collections import deque
from dataclasses import dataclass
from typing import Any

import nle.nethack as _nh_mod
import numpy as np

from ox.actions import Action, encode_action, format_action_bytes
from ox.types import EventDelta

nh: Any = _nh_mod  # C extension module with dynamic runtime constants

OBS_KEYS: tuple[str, ...] = tuple(nh.OBSERVATION_DESC)
OBS_IDX: dict[str, int] = {k: i for i, k in enumerate(OBS_KEYS)}

BL_X = int(nh.NLE_BL_X)
BL_Y = int(nh.NLE_BL_Y)
BL_SCORE = int(nh.NLE_BL_SCORE)
BL_HP = int(nh.NLE_BL_HP)
BL_HPMAX = int(nh.NLE_BL_HPMAX)
BL_GOLD = int(nh.NLE_BL_GOLD)
BL_AC = int(nh.NLE_BL_AC)
BL_XP = int(nh.NLE_BL_XP)
BL_EXP = int(nh.NLE_BL_EXP)
BL_TIME = int(nh.NLE_BL_TIME)
BL_HUNGER = int(nh.NLE_BL_HUNGER)
BL_CAP = int(nh.NLE_BL_CAP)
BL_DNUM = int(nh.NLE_BL_DNUM)
BL_DLEVEL = int(nh.NLE_BL_DLEVEL)
BL_DEPTH = int(nh.NLE_BL_DEPTH)
BL_CONDITION = int(nh.NLE_BL_CONDITION)

HUNGER_NAMES = (
    "Satiated",
    "Not Hungry",
    "Hungry",
    "Weak",
    "Fainting",
    "Fainted",
    "Starved",
)

OCLASS_NAMES: dict[int, str] = {
    0: "unknown",
    1: "illobj",
    2: "weapon",
    3: "armor",
    4: "ring",
    5: "amulet",
    6: "tool",
    7: "food",
    8: "potion",
    9: "scroll",
    10: "spellbook",
    11: "wand",
    12: "gold",
    13: "gem",
    14: "rock",
    15: "ball",
    16: "chain",
    17: "venom",
}

_PASSABLE_CHARS = frozenset({".", "#", "+", "<", ">", "_", "^", "\\", "{", "}", "`"})
_STAIR_DOWN_CHAR = ord(">")
_STAIR_UP_CHAR = ord("<")

# Precomputed vectorized glyph & char LUTs (built once at import; eliminates ~7.7M C calls/1k steps!)
_MAX_GLYPH = int(nh.MAX_GLYPH)
_NUM_MONS = int(nh.NUMMONS)
_NUM_OBJS = int(nh.NUM_OBJECTS)
_BODY_OFF = int(nh.GLYPH_BODY_OFF)

_PASSABLE_CHAR_LUT = np.zeros(256, dtype=bool)
for _ch_s in _PASSABLE_CHARS:
    _PASSABLE_CHAR_LUT[ord(_ch_s)] = True

_IS_MONSTER_LUT = np.zeros(_MAX_GLYPH, dtype=bool)
_IS_OBJECT_LUT = np.zeros(_MAX_GLYPH, dtype=bool)
_IS_BODY_LUT = np.zeros(_MAX_GLYPH, dtype=bool)
_IS_CMAP_LUT = np.zeros(_MAX_GLYPH, dtype=bool)
_IS_PET_LUT = np.zeros(_MAX_GLYPH, dtype=bool)
_WALKABLE_GLYPH_LUT = np.zeros(_MAX_GLYPH, dtype=bool)
_MON_IDX_LUT = np.full(_MAX_GLYPH, -1, dtype=np.int32)
_OBJ_IDX_LUT = np.full(_MAX_GLYPH, -1, dtype=np.int32)

for _g in range(_MAX_GLYPH):
    _is_m = bool(nh.glyph_is_monster(_g))
    _is_o = bool(nh.glyph_is_object(_g))
    if _is_m:
        _IS_MONSTER_LUT[_g] = True
        _IS_PET_LUT[_g] = bool(nh.glyph_is_pet(_g))
        _MON_IDX_LUT[_g] = int(nh.glyph_to_mon(_g))
        _WALKABLE_GLYPH_LUT[_g] = True
    elif _is_o:
        _IS_OBJECT_LUT[_g] = True
        _OBJ_IDX_LUT[_g] = int(nh.glyph_to_obj(_g))
        _WALKABLE_GLYPH_LUT[_g] = True
    if bool(nh.glyph_is_body(_g)):
        _IS_BODY_LUT[_g] = True
    if bool(nh.glyph_is_cmap(_g)):
        _IS_CMAP_LUT[_g] = True

_MON_INFO_LUT: list[tuple[str, int, int, int, int]] = []
for _mi in range(_NUM_MONS):
    _pm = nh.permonst(_mi)
    _MON_INFO_LUT.append(
        (str(_pm.mname), int(_pm.difficulty), int(_pm.mlevel), int(_pm.mmove), int(_pm.ac))
    )

_OBJ_INFO_LUT: list[tuple[str, str]] = []
for _oi in range(_NUM_OBJS):
    _oc = nh.objclass(_oi)
    _oc_raw = _oc.oc_class
    _oc_num = ord(_oc_raw) if isinstance(_oc_raw, str) and _oc_raw else int(_oc_raw)
    _OBJ_INFO_LUT.append((str(nh.OBJ_NAME(_oc)), OCLASS_NAMES.get(_oc_num, "unknown")))

_IS_VIS_OBJ_LUT = _IS_BODY_LUT | _IS_OBJECT_LUT

_DEATH_RE = re.compile(
    r"(killed by [^.,!|?]+|died of [^.,!|?]+|you die from [^.,!|?]+|poisoned by [^.,!|?]+|"
    r"starved|starvation|petrified by [^.,!|?]+|turned to stone[^.,!|?]*|"
    r"chok(?:ed|e) on [^.,!|?]+|drowned[^.,!|?]*|fell [^.,!|?]+|you die(?!d\?)[^.,!|?]*)",
    re.IGNORECASE,
)

_COMBAT_VERBS = (
    " bites",
    " hits",
    " strikes",
    " kicks",
    " stings",
    " claws",
    " butts",
    " zapped",
    " burns",
    " freezes",
    " poisons",
    " drains",
    " explodes",
    " crushes",
)

_DIRS8: tuple[tuple[int, int], ...] = (
    (-1, 0),
    (0, 1),
    (1, 0),
    (0, -1),
    (-1, 1),
    (1, 1),
    (1, -1),
    (-1, -1),
)
_DIRS4: tuple[tuple[int, int], ...] = ((-1, 0), (0, 1), (1, 0), (0, -1))


def _decode_cstr(arr: Any) -> str:
    try:
        raw = bytes(arr)
    except Exception:
        return ""
    nul = raw.find(b"\x00")
    if nul >= 0:
        raw = raw[:nul]
    return raw.decode("latin-1", errors="ignore").strip()


def _extract_death_cause(messages: list[str], *, hp: int) -> str:
    """Finds the most specific NetHack death phrase across recent messages."""
    generic = ""
    killer_hint = ""
    for text in messages:
        low = text.lower()
        if not killer_hint and any(k in low for k in _COMBAT_VERBS):
            parts = [p.strip() for p in re.split(r"[|!.]", text) if p.strip()]
            for p in reversed(parts):
                pl = p.lower()
                if any(v in pl for v in _COMBAT_VERBS):
                    killer_hint = pl[:48]
                    break
        for m_hit in _DEATH_RE.finditer(text):
            cand = m_hit.group(1).strip().lower()
            if cand and cand != "you die":
                return cand
            if cand:
                generic = cand
    if generic:
        return f"{generic} ({killer_hint})" if killer_hint else generic
    if hp <= 0:
        return f"died ({killer_hint})" if killer_hint else "died"
    return ""


def _prompt_type_of(tup: tuple[Any, ...]) -> str:
    internal = tup[OBS_IDX["internal"]]
    if bool(internal[3]):
        return "more"
    if bool(internal[2]):
        return "text"
    msg = _decode_cstr(tup[OBS_IDX["message"]]).lower()
    if msg:
        if "possessions identified" in msg or "see your attributes" in msg or "creatures vanquished" in msg or "see your conduct" in msg:
            return "gameover"
        if "in what direction" in msg:
            return "getdir"
        if any(p in msg for p in ("what do you want to ", "which ", "drop what", "eat what", "quaff what", "read what", "wield what", "wear what")):
            return "getobj"
    if bool(internal[1]):
        return "yn"
    # Fast byte scan over upper tty rows (1 bytes call instead of 10 _decode_cstr calls).
    tty = tup[OBS_IDX["tty_chars"]]
    rows = min(10, int(tty.shape[0]))
    if rows > 1:
        blob = tty[1:rows].tobytes()
        if b"(end)" in blob or b"--More--" in blob or b"--more--" in blob:
            return "menu"
        if b" - " in blob:
            for r in range(1, rows):
                raw_ln = tty[r].tobytes().lstrip(b" \x00")
                if b" - " in raw_ln[:8]:
                    return "menu"
    return "none"


def bfs_distances(
    walkable: np.ndarray,
    start: tuple[int, int],
    *,
    allow_diagonal: bool = True,
) -> np.ndarray:
    """Fast padded 1D-list BFS returning int32 distance grid (**-1 = unreachable**)."""
    h, w = int(walkable.shape[0]), int(walkable.shape[1])
    sy, sx = int(start[0]), int(start[1])
    if not (0 <= sy < h and 0 <= sx < w):
        return np.full((h, w), -1, dtype=np.int32)
    pw = w + 2
    padded = np.zeros((h + 2, pw), dtype=bool)
    padded[1 : h + 1, 1 : w + 1] = walkable
    wf = padded.ravel().tolist()
    df = [-1] * ((h + 2) * pw)
    si = (sy + 1) * pw + (sx + 1)
    df[si] = 0
    q = [si]
    qi = 0
    q_len = 1
    offs = (
        (-pw - 1, -pw, -pw + 1, -1, 1, pw - 1, pw, pw + 1)
        if allow_diagonal
        else (-pw, -1, 1, pw)
    )
    while qi < q_len:
        ci = q[qi]
        qi += 1
        nd = df[ci] + 1
        for o in offs:
            ni = ci + o
            if df[ni] == -1 and wf[ni]:
                df[ni] = nd
                q.append(ni)
                q_len += 1
    return np.asarray(df, dtype=np.int32).reshape((h + 2, pw))[1 : h + 1, 1 : w + 1]


def path_step(
    walkable: np.ndarray,
    start: tuple[int, int],
    target: tuple[int, int],
    *,
    allow_diagonal: bool = True,
) -> tuple[int, int]:
    """Returns first relative `(dy, dx)` step from `start` toward `target`, or `(0, 0)` if unreachable."""
    sy, sx = int(start[0]), int(start[1])
    ty, tx = int(target[0]), int(target[1])
    dy0, dx0 = ty - sy, tx - sx
    if dy0 == 0 and dx0 == 0:
        return (0, 0)
    h, w = int(walkable.shape[0]), int(walkable.shape[1])
    if not (0 <= ty < h and 0 <= tx < w) or not bool(walkable[ty, tx]):
        return (0, 0)
    # Instant return for directly adjacent walkable targets (skips BFS entirely).
    if abs(dy0) <= 1 and abs(dx0) <= 1 and (allow_diagonal or dy0 == 0 or dx0 == 0):
        return (dy0, dx0)
    dists = bfs_distances(walkable, (ty, tx), allow_diagonal=allow_diagonal)
    dirs = _DIRS8 if allow_diagonal else _DIRS4
    best_d = 10**9
    best_step = (0, 0)
    for dy, dx in dirs:
        ny, nx = sy + dy, sx + dx
        if 0 <= ny < h and 0 <= nx < w:
            dv = int(dists[ny, nx])
            if 0 <= dv < best_d:
                best_d = dv
                best_step = (dy, dx)
    return best_step


class MapMemory:
    """Minimal per-episode persistent floor memory (fixed object, NOT a dict)."""

    def __init__(self, shape: tuple[int, int] = (21, 79)) -> None:
        self._shape = shape
        self.visited_by_level: dict[tuple[int, int], np.ndarray] = {}
        self.seen_by_level: dict[tuple[int, int], np.ndarray] = {}
        self.glyphs_by_level: dict[tuple[int, int], np.ndarray] = {}
        self.stairs_down: dict[tuple[int, int], set[tuple[int, int]]] = {}
        self.stairs_up: dict[tuple[int, int], set[tuple[int, int]]] = {}
        self.visit_count: dict[tuple[int, int], np.ndarray] = {}
        self.under_char: dict[tuple[int, int], str] = {}
        self.under_glyph: dict[tuple[int, int], int] = {}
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
        self._ensure_level(level_key)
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

        non_blank = chars != ord(" ")
        is_self = np.zeros_like(non_blank)
        if 0 <= y < h and 0 <= x < w:
            is_self[y, x] = True
        upd = non_blank & (~is_self)
        seen[upd] = chars[upd]
        mg[upd] = glyphs[upd]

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
    def remembered_chars(self) -> np.ndarray:
        self._ensure_level(self.last_level)
        return self.seen_by_level[self.last_level]

    @property
    def current_stairs_down(self) -> list[tuple[int, int]]:
        return sorted(self.stairs_down.get(self.last_level, set()))

    @property
    def current_stairs_up(self) -> list[tuple[int, int]]:
        return sorted(self.stairs_up.get(self.last_level, set()))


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


@dataclass(frozen=True)
class ObjectObs:
    y: int
    x: int
    char: str
    glyph: int
    name: str
    oclass_name: str
    is_corpse: bool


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
        self._frontier_cache: np.ndarray | None = None
        self._bfs_cache: dict[tuple[bool], np.ndarray] = {}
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
        if int(self._chars[y, x]) != 43:  # ord('+')
            return False
        g = int(self._glyphs[y, x])
        return 0 <= g < _MAX_GLYPH and bool(_IS_CMAP_LUT[g])

    def adjacent_closed_doors(self) -> list[tuple[int, int]]:
        out: list[tuple[int, int]] = []
        for dy, dx in _DIRS8:
            ny, nx = self._y + dy, self._x + dx
            if self.is_closed_door(ny, nx):
                out.append((ny, nx))
        return out

    def unexplored_frontier_mask(self) -> np.ndarray:
        if self._frontier_cache is not None:
            return self._frontier_cache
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
        self._frontier_cache = self.passable_mask & adj_unk
        return self._frontier_cache

    def bfs_distances(
        self, mask: np.ndarray, start: tuple[int, int] | None = None, *, allow_diagonal: bool = True
    ) -> np.ndarray:
        if start is None and mask is self._passable_cache:
            key = (bool(allow_diagonal),)
            cached = self._bfs_cache.get(key)
            if cached is not None:
                return cached
            arr = bfs_distances(mask, (self._y, self._x), allow_diagonal=allow_diagonal)
            arr.setflags(write=False)
            self._bfs_cache[key] = arr
            return arr
        return bfs_distances(mask, start or (self._y, self._x), allow_diagonal=allow_diagonal)

    def path_step(
        self,
        mask: np.ndarray,
        target: tuple[int, int],
        start: tuple[int, int] | None = None,
        *,
        allow_diagonal: bool = True,
    ) -> tuple[int, int]:
        return path_step(mask, start or (self._y, self._x), target, allow_diagonal=allow_diagonal)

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
                mname, diff, lvl, spd, ac = _MON_INFO_LUT[m_idx]
            else:
                mname, diff, lvl, spd, ac = "unknown", 0, 0, 0, 10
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
                )
            )
        if exclude_self:
            self._mons_cache_excl = out
        else:
            self._mons_cache_all = out
        return out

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
                cname = f"{_MON_INFO_LUT[m_idx][0]} corpse" if 0 <= m_idx < _NUM_MONS else "corpse"
                out.append(
                    ObjectObs(
                        y=yy,
                        x=xx,
                        char=chr(int(chars[yy, xx])),
                        glyph=g,
                        name=cname,
                        oclass_name="food",
                        is_corpse=True,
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
            items.append(
                InvItem(
                    letter=chr(let_i),
                    name=name,
                    oclass_name=oc_n,
                    glyph=int(inv_glyphs[i]),
                    is_food=oc_n == "food",
                    is_corpse="corpse" in low,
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
                )
            )
        self._inv_cache = items
        return items


class NetHackEnv:
    """Direct, pure 1-to-1 NLE wrapper with EventDelta, clean death cutoff, and snapshot replay."""

    def __init__(self, *, role: str = "val-hum-law-fem", max_steps: int = 10_000) -> None:
        self.role = role
        self.max_steps = int(max_steps)
        opts = (
            "noautopickup",
            "color",
            "lit_corridor",
            "showexp",
            "time",
            "number_pad:0",
            "hilite_pet",
            "runmode:teleport",
        )
        self.nh = nh.Nethack(
            playername=f"Agent-{self.role}",
            fix_moon_phase=True,
            options=opts,
        )
        self.mem = MapMemory()
        self.done = False
        self.step_count = 0
        self.action_bytes = bytearray()
        self.step_offsets: list[int] = [0]
        self._last_tuple: tuple[Any, ...] | None = None
        self._last_turn = 0
        self._last_hp = 0
        self._last_pos = (0, 0)
        self._last_dlevel = 1
        self._last_dnum = 0
        self._last_inv_n = 0
        self._last_msg = ""
        self._recent_msgs: deque[str] = deque(maxlen=12)

    def close(self) -> None:
        self.nh.close()

    def _split_seed(self, seed: int) -> tuple[int, int]:
        s = int(seed) & 0xFFFFFFFF
        return (s, (s ^ 0x9E3779B9) & 0xFFFFFFFF)

    def reset(self, seed: int) -> Obs:
        s1, s2 = self._split_seed(seed)
        self.nh.set_initial_seeds(s1, s2)
        tup = self.nh.reset()
        self.done = False
        for _ in range(16):
            if bool(tup[OBS_IDX["program_state"]][3]):
                break
            if bool(tup[OBS_IDX["internal"]][3]):
                tup, self.done = self.nh.step(int(Action.MORE))
            else:
                break
        self.mem = MapMemory()
        self.done = False
        self.step_count = 0
        self.action_bytes = bytearray()
        self.step_offsets = [0]
        self._last_tuple = tup
        bl = tup[OBS_IDX["blstats"]]
        self._last_turn = int(bl[BL_TIME])
        self._last_hp = int(bl[BL_HP])
        self._last_pos = (int(bl[BL_Y]), int(bl[BL_X]))
        self._last_dlevel = int(bl[BL_DLEVEL])
        self._last_dnum = int(bl[BL_DNUM])
        self._last_inv_n = int(np.count_nonzero(tup[OBS_IDX["inv_letters"]]))
        self._last_msg = _decode_cstr(tup[OBS_IDX["message"]])
        self._recent_msgs.clear()
        if self._last_msg:
            self._recent_msgs.append(self._last_msg)
        under = self.mem.update(
            level_key=(self._last_dnum, self._last_dlevel),
            y=self._last_pos[0],
            x=self._last_pos[1],
            chars=tup[OBS_IDX["chars"]],
            glyphs=tup[OBS_IDX["glyphs"]],
            turn_advanced=True,
        )
        pt = _prompt_type_of(tup)
        delta = EventDelta(new_msg=self._last_msg, prompt_type=pt, prev_pos_terrain=under)
        return Obs(tup, step_count=0, memory=self.mem, message_override=self._last_msg, delta=delta, prompt_cache=pt)

    def step(self, action: Any, *, auto_more: bool = True) -> tuple[Obs, bool, dict[str, Any]]:
        raw_bytes, act_name = encode_action(action)
        if self.done:
            assert self._last_tuple is not None
            return (
                Obs(self._last_tuple, step_count=self.step_count, memory=self.mem),
                True,
                {
                    "action_name": act_name,
                    "truncated": False,
                    "stalled_zero_turn": False,
                    "death_cause": "",
                },
            )

        msgs: list[str] = []
        tup = self._last_tuple
        prev_turn, prev_hp, prev_pos = self._last_turn, self._last_hp, self._last_pos
        prev_dlevel, prev_dnum, prev_inv_n = self._last_dlevel, self._last_dnum, self._last_inv_n

        for b in raw_bytes:
            if self.done:
                break
            self.action_bytes.append(int(b))
            try:
                tup, self.done = self.nh.step(int(b))
            except RuntimeError as err:
                if "finished NetHack" in str(err):
                    self.done = True
                    break
                raise
            m = _decode_cstr(tup[OBS_IDX["message"]])
            if m and (not msgs or msgs[-1] != m):
                msgs.append(m)
            if m and (not self._recent_msgs or self._recent_msgs[-1] != m):
                self._recent_msgs.append(m)
            # Clean game-over cutoff: stop immediately if hp<=0 and game entered post-death prompt
            bl_mid = tup[OBS_IDX["blstats"]]
            if not self.done and int(bl_mid[BL_HP]) <= 0 and _prompt_type_of(tup) == "gameover":
                self.done = True
                break
            if auto_more and not self.done and bool(tup[OBS_IDX["internal"]][3]):
                self.action_bytes.append(int(Action.MORE))
                try:
                    tup, self.done = self.nh.step(int(Action.MORE))
                except RuntimeError:
                    self.done = True
                    break
                m2 = _decode_cstr(tup[OBS_IDX["message"]])
                if m2 and (not msgs or msgs[-1] != m2):
                    msgs.append(m2)
                if m2 and (not self._recent_msgs or self._recent_msgs[-1] != m2):
                    self._recent_msgs.append(m2)
                bl_m2 = tup[OBS_IDX["blstats"]]
                if not self.done and int(bl_m2[BL_HP]) <= 0 and _prompt_type_of(tup) == "gameover":
                    self.done = True
                    break

        assert tup is not None
        self.step_count += 1
        self.step_offsets.append(len(self.action_bytes))
        self._last_tuple = tup
        bl = tup[OBS_IDX["blstats"]]
        cur_turn = int(bl[BL_TIME])
        cur_hp = int(bl[BL_HP])
        cur_pos = (int(bl[BL_Y]), int(bl[BL_X]))
        cur_dlevel = int(bl[BL_DLEVEL])
        cur_dnum = int(bl[BL_DNUM])
        cur_inv_n = int(np.count_nonzero(tup[OBS_IDX["inv_letters"]]))
        turn_adv = cur_turn > prev_turn

        # Clean cutoff if HP hit <= 0 (no wasting 100 steps on tombstone prompts).
        if not self.done and cur_hp <= 0:
            self.done = True

        self._last_turn = cur_turn
        self._last_hp = cur_hp
        self._last_pos = cur_pos
        self._last_dlevel = cur_dlevel
        self._last_dnum = cur_dnum
        self._last_inv_n = cur_inv_n

        joined_msg = " | ".join(msgs) if msgs else _decode_cstr(tup[OBS_IDX["message"]])
        self._last_msg = joined_msg

        under = self.mem.update(
            level_key=(cur_dnum, cur_dlevel),
            y=cur_pos[0],
            x=cur_pos[1],
            chars=tup[OBS_IDX["chars"]],
            glyphs=tup[OBS_IDX["glyphs"]],
            turn_advanced=turn_adv,
        )

        stalled = (not self.done) and self.mem.consecutive_stalls >= 100
        truncated = (not self.done) and (not stalled) and self.step_count >= self.max_steps
        if stalled or truncated:
            self.done = True

        death_cause = ""
        if self.done and not truncated and not stalled:
            death_cause = _extract_death_cause(
                [joined_msg, *reversed(self._recent_msgs)], hp=cur_hp
            )

        pt = _prompt_type_of(tup)
        delta = EventDelta(
            turn_delta=cur_turn - prev_turn,
            pos_delta=(cur_pos[0] - prev_pos[0], cur_pos[1] - prev_pos[1]),
            hp_delta=cur_hp - prev_hp,
            dlevel_delta=cur_dlevel - prev_dlevel,
            dnum_delta=cur_dnum - prev_dnum,
            inv_delta=cur_inv_n - prev_inv_n,
            new_msg=joined_msg,
            prompt_type=pt,
            prev_pos_terrain=under,
        )
        obs = Obs(tup, step_count=self.step_count, memory=self.mem, message_override=joined_msg, delta=delta, prompt_cache=pt)
        return obs, self.done, {
            "action_name": act_name,
            "action_bytes_label": format_action_bytes(raw_bytes),
            "turn_advanced": turn_adv,
            "truncated": truncated,
            "stalled_zero_turn": stalled,
            "death_cause": death_cause,
        }

    def replay_to_step(self, *, seed: int, action_bytes: bytes, offsets: list[int], target_step: int) -> Obs:
        obs = self.reset(seed)
        limit_step = min(max(0, int(target_step)), max(0, len(offsets) - 1))
        for s in range(limit_step):
            b0 = offsets[s]
            b1 = offsets[s + 1] if s + 1 < len(offsets) else len(action_bytes)
            if self.done or b0 >= b1:
                continue
            obs, _, _ = self.step(action_bytes[b0:b1], auto_more=False)
        return obs
