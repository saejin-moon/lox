"""Clean, zero-heuristic NetHack 3.6.6 environment wrapper, observation object, and numpy BFS."""

from __future__ import annotations

import re
from collections import deque
from dataclasses import dataclass
from typing import Any

import nle.nethack as _nh_mod
import numpy as np

from ox.actions import Action, encode_action, format_action_bytes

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

_DEATH_RE = re.compile(
    r"(killed by [^.,!|?]+|died of [^.,!|?]+|you die from [^.,!|?]+|poisoned by [^.,!|?]+|"
    r"starved|starvation|petrified by [^.,!|?]+|turned to stone[^.,!|?]*|"
    r"chok(?:ed|e) on [^.,!|?]+|drowned[^.,!|?]*|fell [^.,!|?]+|you die(?!d\?)[^.,!|?]*)",
    re.IGNORECASE,
)


def _extract_death_cause(messages: list[str], *, hp: int) -> str:
    """Finds the most specific NetHack death phrase across recent messages."""
    generic = ""
    killer_hint = ""
    for text in messages:
        low = text.lower()
        if not killer_hint and any(
            k in low
            for k in (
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
                " misses",
            )
        ):
            parts = [p.strip() for p in re.split(r"[|!.]", text) if p.strip()]
            for p in reversed(parts):
                pl = p.lower()
                if any(
                    v in pl
                    for v in (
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
                ):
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
    return raw.decode("latin1", errors="ignore").strip()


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


def bfs_distances(
    walkable: np.ndarray,
    start: tuple[int, int],
    *,
    allow_diagonal: bool = True,
) -> np.ndarray:
    """Fast numpy/deque BFS returning int32 distance grid (-1 = unreachable)."""
    h, w = int(walkable.shape[0]), int(walkable.shape[1])
    dists = np.full((h, w), -1, dtype=np.int32)
    sy, sx = int(start[0]), int(start[1])
    if not (0 <= sy < h and 0 <= sx < w):
        return dists
    dists[sy, sx] = 0
    q: deque[tuple[int, int]] = deque([(sy, sx)])
    dirs = _DIRS8 if allow_diagonal else _DIRS4
    while q:
        cy, cx = q.popleft()
        nd = int(dists[cy, cx]) + 1
        for dy, dx in dirs:
            ny, nx = cy + dy, cx + dx
            if 0 <= ny < h and 0 <= nx < w and dists[ny, nx] == -1 and walkable[ny, nx]:
                dists[ny, nx] = nd
                q.append((ny, nx))
    return dists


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
    if (sy, sx) == (ty, tx):
        return (0, 0)
    h, w = int(walkable.shape[0]), int(walkable.shape[1])
    if not (0 <= ty < h and 0 <= tx < w):
        return (0, 0)
    # Reverse BFS from target so first matching neighbor gives shortest path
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
        self.last_level: tuple[int, int] = (0, 1)
        self.consecutive_stalls: int = 0
        self.last_turn_advanced: bool = True

    def update(
        self,
        *,
        level_key: tuple[int, int],
        y: int,
        x: int,
        chars: np.ndarray,
        glyphs: np.ndarray,
        turn_advanced: bool,
    ) -> None:
        self.last_level = level_key
        self.last_turn_advanced = bool(turn_advanced)
        if turn_advanced:
            self.consecutive_stalls = 0
        else:
            self.consecutive_stalls += 1
        h, w = int(chars.shape[0]), int(chars.shape[1])
        vis = self.visited_by_level.get(level_key)
        if vis is None:
            vis = np.zeros((h, w), dtype=bool)
            self.visited_by_level[level_key] = vis
            self.seen_by_level[level_key] = np.full((h, w), ord(" "), dtype=np.int32)
            self.glyphs_by_level[level_key] = np.full((h, w), int(nh.MAX_GLYPH), dtype=np.int32)
            self.visit_count[level_key] = np.zeros((h, w), dtype=np.int32)
            self.stairs_down[level_key] = set()
            self.stairs_up[level_key] = set()
        if 0 <= y < h and 0 <= x < w:
            vis[y, x] = True
            self.visit_count[level_key][y, x] += 1
        seen = self.seen_by_level[level_key]
        g_mem = self.glyphs_by_level[level_key]
        non_space = chars != ord(" ")
        seen[non_space] = chars[non_space]
        g_mem[non_space] = glyphs[non_space]
        ys_d, xs_d = np.where(chars == _STAIR_DOWN_CHAR)
        for yy, xx in zip(ys_d.tolist(), xs_d.tolist()):
            self.stairs_down[level_key].add((yy, xx))
        ys_u, xs_u = np.where(chars == _STAIR_UP_CHAR)
        for yy, xx in zip(ys_u.tolist(), xs_u.tolist()):
            self.stairs_up[level_key].add((yy, xx))

    @property
    def visited(self) -> np.ndarray:
        arr = self.visited_by_level.get(self.last_level)
        return arr if arr is not None else np.zeros(self._shape, dtype=bool)

    @property
    def remembered_chars(self) -> np.ndarray:
        arr = self.seen_by_level.get(self.last_level)
        return arr if arr is not None else np.full(self._shape, ord(" "), dtype=np.int32)

    @property
    def current_stairs_down(self) -> list[tuple[int, int]]:
        return sorted(self.stairs_down.get(self.last_level, set()))

    @property
    def current_stairs_up(self) -> list[tuple[int, int]]:
        return sorted(self.stairs_up.get(self.last_level, set()))


class Obs:
    """Lazy zero-copy view over one NetHack step observation + MapMemory."""

    def __init__(
        self,
        raw_tuple: tuple[Any, ...],
        *,
        step_count: int,
        memory: MapMemory,
        message_override: str | None = None,
    ) -> None:
        self._t = raw_tuple
        self.step_count = int(step_count)
        self.mem = memory
        self._bl = raw_tuple[OBS_IDX["blstats"]]
        self.chars: np.ndarray = raw_tuple[OBS_IDX["chars"]]
        self.glyphs: np.ndarray = raw_tuple[OBS_IDX["glyphs"]]
        self._msg_override = message_override
        self._inv_cache: list[InvItem] | None = None
        self._passable_cache: np.ndarray | None = None

    @property
    def x(self) -> int:
        return int(self._bl[BL_X])

    @property
    def y(self) -> int:
        return int(self._bl[BL_Y])

    @property
    def pos(self) -> tuple[int, int]:
        return (self.y, self.x)

    @property
    def hp(self) -> int:
        return int(self._bl[BL_HP])

    @property
    def max_hp(self) -> int:
        return int(self._bl[BL_HPMAX])

    @property
    def ac(self) -> int:
        return int(self._bl[BL_AC])

    @property
    def xp_level(self) -> int:
        return int(self._bl[BL_XP])

    @property
    def xp_points(self) -> int:
        return int(self._bl[BL_EXP])

    @property
    def gold(self) -> int:
        return int(self._bl[BL_GOLD])

    @property
    def score(self) -> int:
        return int(self._bl[BL_SCORE])

    @property
    def depth(self) -> int:
        return int(self._bl[BL_DEPTH])

    @property
    def dlevel(self) -> int:
        return int(self._bl[BL_DLEVEL])

    @property
    def dungeon_num(self) -> int:
        return int(self._bl[BL_DNUM])

    @property
    def turn(self) -> int:
        return int(self._bl[BL_TIME])

    @property
    def hunger_state(self) -> int:
        return int(self._bl[BL_HUNGER])

    @property
    def hunger_name(self) -> str:
        idx = self.hunger_state
        return HUNGER_NAMES[idx] if 0 <= idx < len(HUNGER_NAMES) else f"h{idx}"

    @property
    def encumbrance(self) -> int:
        return int(self._bl[BL_CAP])

    @property
    def condition_mask(self) -> int:
        return int(self._bl[BL_CONDITION])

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
    def message(self) -> str:
        if self._msg_override is not None:
            return self._msg_override
        return _decode_cstr(self._t[OBS_IDX["message"]])

    @property
    def internal(self) -> Any:
        return self._t[OBS_IDX["internal"]]

    @property
    def program_state(self) -> Any:
        return self._t[OBS_IDX["program_state"]]

    @property
    def in_moveloop(self) -> bool:
        return bool(self.program_state[3])

    @property
    def waiting_for_space(self) -> bool:
        # NLE internal[3] == xwaitforspace (--More--); internal[2] == in_getlin (text prompt)
        return bool(self.internal[3])

    @property
    def in_yn_prompt(self) -> bool:
        return bool(self.internal[1]) and not self.waiting_for_space

    @property
    def in_text_prompt(self) -> bool:
        return bool(self.internal[2])

    @property
    def in_menu(self) -> bool:
        if self.in_moveloop or self.waiting_for_space or self.in_yn_prompt or self.in_text_prompt:
            return False
        tty = self._t[OBS_IDX["tty_chars"]]
        if tty is not None:
            for r in range(min(int(tty.shape[0]), 23)):
                line = _decode_cstr(tty[r])
                if "(end)" in line or " - " in line or "(1 of " in line:
                    return True
        return False

    @property
    def in_getdir_prompt(self) -> bool:
        ml = self.message.lower()
        return "in what direction" in ml or "direction?" in ml

    @property
    def in_getobj_prompt(self) -> bool:
        ml = self.message.lower()
        return ("what do you want to " in ml) or ("[ynq]" not in ml and "(* for list)" in ml)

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
        cur_c = self.chars
        merged = np.where(cur_c != ord(" "), cur_c, mem_c)
        mask = np.zeros(merged.shape, dtype=bool)
        for ch_s in _PASSABLE_CHARS:
            mask |= merged == ord(ch_s)
        # Also mark visible monsters/objects as walkable targets so BFS can route to them
        glyphs = self.glyphs
        h, w = int(glyphs.shape[0]), int(glyphs.shape[1])
        for yy in range(h):
            for xx in range(w):
                g = int(glyphs[yy, xx])
                if g < int(nh.MAX_GLYPH) and (
                    nh.glyph_is_monster(g) or nh.glyph_is_object(g)
                ):
                    mask[yy, xx] = True
        mask[self.y, self.x] = True
        self._passable_cache = mask
        return mask

    @property
    def is_on_stairs_down(self) -> bool:
        return (self.y, self.x) in set(self.mem.current_stairs_down)

    @property
    def stairs_down_positions(self) -> list[tuple[int, int]]:
        return self.mem.current_stairs_down

    @property
    def stairs_up_positions(self) -> list[tuple[int, int]]:
        return self.mem.current_stairs_up

    def is_closed_door(self, y: int, x: int) -> bool:
        h, w = int(self.glyphs.shape[0]), int(self.glyphs.shape[1])
        if not (0 <= y < h and 0 <= x < w):
            return False
        ch = chr(int(self.chars[y, x]))
        if ch != "+":
            return False
        return bool(nh.glyph_is_cmap(int(self.glyphs[y, x])))

    def adjacent_closed_doors(self) -> list[tuple[int, int]]:
        """Returns absolute `(y, x)` coordinates of orthogonally/diagonally adjacent closed doors."""
        out: list[tuple[int, int]] = []
        for dy, dx in _DIRS8:
            ny, nx = self.y + dy, self.x + dx
            if self.is_closed_door(ny, nx):
                out.append((ny, nx))
        return out

    def unexplored_frontier_mask(self) -> np.ndarray:
        """Boolean mask of walkable tiles adjacent to at least one unknown (' ') tile."""
        mem_c = self.mem.remembered_chars
        cur_c = self.chars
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
        return self.passable_mask & adj_unk

    def bfs_distances(
        self, mask: np.ndarray, start: tuple[int, int] | None = None, *, allow_diagonal: bool = True
    ) -> np.ndarray:
        return bfs_distances(mask, start or self.pos, allow_diagonal=allow_diagonal)

    def path_step(
        self,
        mask: np.ndarray,
        target: tuple[int, int],
        start: tuple[int, int] | None = None,
        *,
        allow_diagonal: bool = True,
    ) -> tuple[int, int]:
        return path_step(mask, start or self.pos, target, allow_diagonal=allow_diagonal)

    def visible_monsters(self, *, exclude_self: bool = True) -> list[MonsterObs]:
        out: list[MonsterObs] = []
        h, w = int(self.glyphs.shape[0]), int(self.glyphs.shape[1])
        for yy in range(h):
            for xx in range(w):
                if exclude_self and yy == self.y and xx == self.x:
                    continue
                g = int(self.glyphs[yy, xx])
                if g >= int(nh.MAX_GLYPH) or not nh.glyph_is_monster(g):
                    continue
                is_pet = bool(nh.glyph_is_pet(g))
                m_idx = int(nh.glyph_to_mon(g))
                pm = nh.permonst(m_idx)
                name = str(getattr(pm, "mname", None) or "monster")
                diff = int(getattr(pm, "difficulty", 0))
                lvl = int(getattr(pm, "mlevel", 0))
                spd = int(getattr(pm, "mmove", 12))
                ac = int(getattr(pm, "ac", 10))
                out.append(
                    MonsterObs(
                        y=yy,
                        x=xx,
                        char=chr(int(self.chars[yy, xx])),
                        glyph=g,
                        name=name,
                        is_pet=is_pet,
                        difficulty=diff,
                        level=lvl,
                        speed=spd,
                        ac=ac,
                    )
                )
        return out

    def visible_objects(self) -> list[ObjectObs]:
        out: list[ObjectObs] = []
        h, w = int(self.glyphs.shape[0]), int(self.glyphs.shape[1])
        for yy in range(h):
            for xx in range(w):
                g = int(self.glyphs[yy, xx])
                if g >= int(nh.MAX_GLYPH) or not nh.glyph_is_object(g):
                    continue
                is_corpse = bool(nh.glyph_is_body(g))
                if is_corpse:
                    m_idx = g - int(nh.GLYPH_BODY_OFF)
                    if 0 <= m_idx < int(nh.NUMMONS):
                        name = f"{nh.permonst(m_idx).mname} corpse"
                    else:
                        name = "corpse"
                    oc_name = "food"
                else:
                    o_idx = int(nh.glyph_to_obj(g))
                    if 0 <= o_idx < int(nh.NUM_OBJECTS):
                        oc = nh.objclass(o_idx)
                        name = str(nh.OBJ_NAME(oc) or "item")
                        oc_raw = oc.oc_class
                        oc_id = ord(oc_raw) if isinstance(oc_raw, str) and oc_raw else int(oc_raw)
                        oc_name = OCLASS_NAMES.get(oc_id, "unknown")
                    else:
                        name, oc_name = "item", "unknown"
                out.append(
                    ObjectObs(
                        y=yy,
                        x=xx,
                        char=chr(int(self.chars[yy, xx])),
                        glyph=g,
                        name=name,
                        oclass_name=oc_name,
                        is_corpse=is_corpse,
                    )
                )
        return out

    @property
    def inventory(self) -> list[InvItem]:
        if self._inv_cache is not None:
            return self._inv_cache
        inv_l = self._t[OBS_IDX["inv_letters"]]
        inv_g = self._t[OBS_IDX["inv_glyphs"]]
        inv_oc = self._t[OBS_IDX["inv_oclasses"]]
        inv_s = self._t[OBS_IDX["inv_strs"]]
        items: list[InvItem] = []
        for i in range(len(inv_l)):
            lb = int(inv_l[i])
            if lb == 0:
                continue
            name = _decode_cstr(inv_s[i])
            low = name.lower()
            oc_id = int(inv_oc[i])
            oc_nm = OCLASS_NAMES.get(oc_id, "unknown")
            g = int(inv_g[i])
            is_corpse = "corpse" in low
            items.append(
                InvItem(
                    letter=chr(lb),
                    name=name,
                    oclass_name=oc_nm,
                    glyph=g,
                    is_food=(oc_nm == "food"),
                    is_corpse=is_corpse,
                    is_weapon=(oc_nm == "weapon"),
                    is_armor=(oc_nm == "armor"),
                    is_potion=(oc_nm == "potion"),
                    is_scroll=(oc_nm == "scroll"),
                    is_wand=(oc_nm == "wand"),
                    is_ring=(oc_nm == "ring"),
                    is_tool=(oc_nm == "tool"),
                    is_worn=("being worn" in low),
                    is_wielded=("weapon in hand" in low),
                    is_cursed=("cursed" in low and "uncursed" not in low),
                    is_blessed=("blessed" in low),
                )
            )
        self._inv_cache = items
        return items


class NetHackEnv:
    """Thin, zero-heuristic NetHack 3.6.6 environment with exact byte recording & replay."""

    def __init__(self, *, role: str = "val-hum-law-fem", max_steps: int = 10_000) -> None:
        self.role = str(role)
        self.max_steps = max(1, int(max_steps))
        opts = (
            "noautopickup",
            "color",
            "time",
            "showexp",
            "showscore",
            "nobones",
            "nolegacy",
            "nocmdassist",
            "nosparkle",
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
        # Advance past startup welcome `--More--` (internal[3]) until in_moveloop (program_state[3])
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
        self._last_turn = int(tup[OBS_IDX["blstats"]][BL_TIME])
        self._last_msg = _decode_cstr(tup[OBS_IDX["message"]])
        self._recent_msgs.clear()
        if self._last_msg:
            self._recent_msgs.append(self._last_msg)
        bl = tup[OBS_IDX["blstats"]]
        self.mem.update(
            level_key=(int(bl[BL_DNUM]), int(bl[BL_DLEVEL])),
            y=int(bl[BL_Y]),
            x=int(bl[BL_X]),
            chars=tup[OBS_IDX["chars"]],
            glyphs=tup[OBS_IDX["glyphs"]],
            turn_advanced=True,
        )
        return Obs(tup, step_count=0, memory=self.mem, message_override=self._last_msg)

    def step(self, action: Any, *, auto_more: bool = True) -> tuple[Obs, bool, dict[str, Any]]:
        raw_bytes, act_name = encode_action(action)
        if self.done:
            assert self._last_tuple is not None
            return Obs(self._last_tuple, step_count=self.step_count, memory=self.mem), True, {
                "action_name": act_name,
                "truncated": False,
                "stalled_zero_turn": False,
                "death_cause": "",
            }

        msgs: list[str] = []
        tup = self._last_tuple
        prev_turn = self._last_turn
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
            # Auto-dismiss --More-- (internal[3], NOT internal[2] text prompt!) on live steps only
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

        assert tup is not None
        self.step_count += 1
        self.step_offsets.append(len(self.action_bytes))
        self._last_tuple = tup
        cur_turn = int(tup[OBS_IDX["blstats"]][BL_TIME])
        turn_adv = cur_turn > prev_turn
        self._last_turn = cur_turn
        joined_msg = " | ".join(msgs) if msgs else _decode_cstr(tup[OBS_IDX["message"]])
        self._last_msg = joined_msg

        bl = tup[OBS_IDX["blstats"]]
        self.mem.update(
            level_key=(int(bl[BL_DNUM]), int(bl[BL_DLEVEL])),
            y=int(bl[BL_Y]),
            x=int(bl[BL_X]),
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
                [joined_msg, *reversed(self._recent_msgs)], hp=int(bl[BL_HP])
            )

        obs = Obs(tup, step_count=self.step_count, memory=self.mem, message_override=joined_msg)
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
