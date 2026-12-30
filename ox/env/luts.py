"""Precomputed NetHack 3.6.6 C constants, vectorized glyph LUTs, and prompt/death helpers."""

from __future__ import annotations

import re
from typing import Any

import nle.nethack as _nh_mod
import numpy as np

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
_IS_TRAP_LUT = np.zeros(_MAX_GLYPH, dtype=bool)
_IS_DOORWAY_LUT = np.zeros(_MAX_GLYPH, dtype=bool)
_IS_CLOSED_DOOR_LUT = np.zeros(_MAX_GLYPH, dtype=bool)
_IS_BOULDER_LUT = np.zeros(_MAX_GLYPH, dtype=bool)
_IS_PET_LUT = np.zeros(_MAX_GLYPH, dtype=bool)
_WALKABLE_GLYPH_LUT = np.zeros(_MAX_GLYPH, dtype=bool)
_MON_IDX_LUT = np.full(_MAX_GLYPH, -1, dtype=np.int32)
_OBJ_IDX_LUT = np.full(_MAX_GLYPH, -1, dtype=np.int32)

_CMAP_OFF = int(nh.GLYPH_CMAP_OFF)
# Verified directly against live NLE 3.6.6: 12=ndoor, 13=hodoor(-), 14=vodoor(|), 15=vcdoor(+), 16=hcdoor(+)
for _d_off in (12, 13, 14, 15, 16):
    if 0 <= _CMAP_OFF + _d_off < _MAX_GLYPH:
        _IS_DOORWAY_LUT[_CMAP_OFF + _d_off] = True
for _cd_off in (15, 16):
    if 0 <= _CMAP_OFF + _cd_off < _MAX_GLYPH:
        _IS_CLOSED_DOOR_LUT[_CMAP_OFF + _cd_off] = True

for _g in range(_MAX_GLYPH):
    _is_m = bool(nh.glyph_is_monster(_g))
    _is_o = bool(nh.glyph_is_object(_g))
    if _is_m:
        _IS_MONSTER_LUT[_g] = True
        _IS_PET_LUT[_g] = bool(nh.glyph_is_pet(_g))
        _MON_IDX_LUT[_g] = int(nh.glyph_to_mon(_g))
        _WALKABLE_GLYPH_LUT[_g] = True
    elif _is_o:
        _oi = int(nh.glyph_to_obj(_g))
        _IS_OBJECT_LUT[_g] = True
        _OBJ_IDX_LUT[_g] = _oi
        _oc_nm = str(nh.OBJ_NAME(nh.objclass(_oi))).lower() if 0 <= _oi < _NUM_OBJS else ""
        if _oc_nm == "boulder":
            _IS_BOULDER_LUT[_g] = True
        else:
            _WALKABLE_GLYPH_LUT[_g] = True
    if bool(nh.glyph_is_body(_g)):
        _IS_BODY_LUT[_g] = True
    if bool(nh.glyph_is_cmap(_g)):
        _IS_CMAP_LUT[_g] = True
    if bool(nh.glyph_is_trap(_g)):
        _IS_TRAP_LUT[_g] = True

_QTY_RE = re.compile(r"^(?:a|an|the|\s)*(\d+)\s+")
_ENCH_RE = re.compile(r"(?:^|\s)([+-]\d+)\s")
_UNPAID_RE = re.compile(r"\(unpaid,\s*(\d+)\s*zm", re.IGNORECASE)
_LOCKED_DOOR_RE = re.compile(r"\b(this door is locked|the door is locked)\b", re.IGNORECASE)
_MOVE_DELTA_BY_BYTE: dict[int, tuple[int, int]] = {
    ord("k"): (-1, 0),
    ord("j"): (1, 0),
    ord("h"): (0, -1),
    ord("l"): (0, 1),
    ord("y"): (-1, -1),
    ord("u"): (-1, 1),
    ord("b"): (1, -1),
    ord("n"): (1, 1),
}

_MON_INFO_LUT: list[tuple[str, int, int, int, int, int, int, int, int, int, int, int]] = []
_MON_NAME_TO_IDX: dict[str, int] = {}
for _mi in range(_NUM_MONS):
    _pm = nh.permonst(_mi)
    _mname = str(_pm.mname)
    _MON_INFO_LUT.append(
        (
            _mname,
            int(_pm.difficulty),
            int(_pm.mlevel),
            int(_pm.mmove),
            int(_pm.ac),
            int(_pm.mr),
            int(_pm.cnutrit),
            int(_pm.mflags1),
            int(_pm.mflags2),
            int(_pm.mflags3),
            int(_pm.mconveys),
            int(_pm.mresists),
        )
    )
    _ml = _mname.lower().strip()
    if _ml and _ml not in _MON_NAME_TO_IDX:
        _MON_NAME_TO_IDX[_ml] = _mi
_MON_NAMES_BY_LEN: tuple[str, ...] = tuple(sorted(_MON_NAME_TO_IDX.keys(), key=len, reverse=True))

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
