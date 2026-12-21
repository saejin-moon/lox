"""Inventory, visible monster, visible object, and C symbol decoding helpers."""

from __future__ import annotations

import re
from typing import Any

import numpy as np

from lox.env._state_prompts import decode_c_string
from lox.env.types import (
    _CHAR_LUT,
    _CORPSE_MON_BY_GLYPH,
    _IS_BODY_LUT,
    _IS_MONSTER_LUT,
    _IS_OBJECT_LUT,
    _IS_PET_LUT,
    _IS_STATUE_LUT,
    _MAX_GLYPH,
    _MG_DETECT,
    _MG_INVIS,
    _MG_PET,
    _MG_RIDDEN,
    _MG_STATUE,
    _MON_INFO_BY_GLYPH,
    _MON_INFO_BY_NAME,
    _OBJ_INFO_BY_GLYPH,
    _OCLASS_TO_CHAR,
    _STATUE_MON_BY_GLYPH,
    InventoryItem,
    MonsterInfo,
    ObjectInfo,
    VisibleMonster,
    VisibleObject,
    lookup_object_info_by_name,
    nh,
)

_RE_LEAD_QTY = re.compile(r"^(\d+)\s+")
_RE_CALLED_NAMED = re.compile(r"\s+(?:called|named)\s+.*$")
_GLYPH_INVIS_OFF: int = int(getattr(nh, "GLYPH_INVIS_OFF", -1))
_GLYPH_DETECT_OFF: int = int(getattr(nh, "GLYPH_DETECT_OFF", -1))
_GLYPH_RIDDEN_OFF: int = int(getattr(nh, "GLYPH_RIDDEN_OFF", -1))


def _parse_quantity(name: str) -> int:
    m = _RE_LEAD_QTY.match(name)
    if m is not None:
        return max(1, int(m.group(1)))
    return 1


def monster_info_by_name(name: str) -> MonsterInfo | None:
    """Normalizes corpse/statue/article prefixes and resolves `MonsterInfo` in O(1)."""
    if not name:
        return None
    s = name.lower().strip()
    paren = s.find(" (")
    if paren != -1:
        s = s[:paren].strip()
    s = _RE_CALLED_NAMED.sub("", s).strip()

    changed = True
    while changed and s:
        changed = False
        m_qty = _RE_LEAD_QTY.match(s)
        if m_qty is not None:
            s = s[m_qty.end() :].strip()
            changed = True
        for prefix in (
            "a ",
            "an ",
            "the ",
            "blessed ",
            "uncursed ",
            "cursed ",
            "partly eaten ",
            "fresh ",
            "tainted ",
            "rotting ",
            "half-eaten ",
            "corpse of ",
            "statue of ",
            "tin of ",
            "figurine of ",
        ):
            if s.startswith(prefix):
                s = s[len(prefix) :].strip()
                changed = True
        for suffix in (" corpse", " statue", " figurine"):
            if s.endswith(suffix):
                s = s[: -len(suffix)].strip()
                changed = True

    hit = _MON_INFO_BY_NAME.get(s)
    if hit is not None:
        return hit
    if s.endswith("s") and len(s) > 3:
        return _MON_INFO_BY_NAME.get(s[:-1])
    return None


def decode_inventory_cached(
    inv_letters: np.ndarray,
    inv_glyphs: np.ndarray,
    inv_oclasses: np.ndarray,
    inv_strs: np.ndarray,
    mem: Any,
) -> tuple[InventoryItem, ...]:
    """Decodes inventory arrays with signature memoization on `WorldMemory`."""
    sig = (
        inv_letters.tobytes(),
        inv_glyphs.tobytes(),
        inv_oclasses.tobytes(),
        inv_strs.tobytes(),
    )
    if mem is not None and mem._inv_sig == sig and mem._inv_items_cache is not None:
        return mem._inv_items_cache

    items: list[InventoryItem] = []
    n = min(len(inv_letters), len(inv_glyphs), len(inv_oclasses), len(inv_strs))
    for i in range(n):
        let_b = int(inv_letters[i])
        if let_b == 0:
            continue
        letter = chr(let_b)
        name = decode_c_string(inv_strs[i])
        glyph = int(inv_glyphs[i])
        oclass = int(inv_oclasses[i])
        char = _OCLASS_TO_CHAR.get(oclass, "?")
        qty = _parse_quantity(name)

        corpse_mon: MonsterInfo | None = None
        if 0 <= glyph < _MAX_GLYPH and bool(_IS_BODY_LUT[glyph]):
            corpse_mon = _CORPSE_MON_BY_GLYPH[glyph]
        elif "corpse" in name.lower():
            corpse_mon = monster_info_by_name(name)

        obj_info: ObjectInfo | None = lookup_object_info_by_name(name)
        if obj_info is None and 0 <= glyph < _MAX_GLYPH:
            cand = _OBJ_INFO_BY_GLYPH[glyph]
            if cand is not None and (
                not cand.descr
                or oclass in (12, 14, 15, 16, 17)
                or cand.descr == cand.name
            ):
                obj_info = cand

        items.append(
            InventoryItem(
                letter=letter,
                name=name,
                glyph=glyph,
                oclass=oclass,
                char=char,
                quantity=qty,
                info=obj_info,
                corpse_monster=corpse_mon,
            )
        )

    out = tuple(items)
    if mem is not None:
        mem._inv_sig = sig
        mem._inv_items_cache = out
    return out


def extract_visible_monsters(
    glyphs: np.ndarray,
    chars: np.ndarray,
    colors: np.ndarray,
    hy: int,
    hx: int,
    exclude_self: bool = True,
) -> list[VisibleMonster]:
    """Vectorized extraction of visible monsters from `(glyphs, chars, colors)`."""
    h, w = glyphs.shape
    if h == 0 or w == 0:
        return []
    in_lut = (glyphs >= 0) & (glyphs < _MAX_GLYPH)
    g_safe = np.where(in_lut, glyphs, 0)
    mask = in_lut & _IS_MONSTER_LUT[g_safe]
    ys, xs = np.nonzero(mask)
    out: list[VisibleMonster] = []
    for y_np, x_np in zip(ys, xs):
        y = int(y_np)
        x = int(x_np)
        if exclude_self and y == hy and x == hx:
            continue
        g = int(glyphs[y, x])
        ch = _CHAR_LUT[int(chars[y, x]) & 0xFF]
        col = int(colors[y, x])
        info = _MON_INFO_BY_GLYPH[g]
        name = info.name if info is not None else ""
        is_pet = bool(_IS_PET_LUT[g])
        is_statue = bool(_IS_STATUE_LUT[g])
        is_ridden = (
            bool(nh.glyph_is_ridden_monster(g))
            if hasattr(nh, "glyph_is_ridden_monster")
            else (
                _MG_RIDDEN != 0
                and _GLYPH_RIDDEN_OFF >= 0
                and _GLYPH_RIDDEN_OFF <= g < _IS_STATUE_LUT.size
            )
        )
        is_invisible = (
            bool(nh.glyph_is_invisible(g))
            if hasattr(nh, "glyph_is_invisible")
            else (_MG_INVIS != 0 and g == int(getattr(nh, "GLYPH_INVISIBLE", -1)))
        )
        is_detected = (
            bool(nh.glyph_is_detected_monster(g))
            if hasattr(nh, "glyph_is_detected_monster")
            else (
                _MG_DETECT != 0
                and _GLYPH_DETECT_OFF >= 0
                and g >= _GLYPH_DETECT_OFF
                and g < _GLYPH_DETECT_OFF + int(getattr(nh, "NUMMONS", 381))
            )
        )
        _ = (_MG_PET, _MG_STATUE)
        out.append(
            VisibleMonster(
                y=y,
                x=x,
                glyph=g,
                char=ch,
                color=col,
                is_pet=is_pet,
                is_statue=is_statue,
                is_ridden=is_ridden,
                is_invisible=is_invisible,
                name=name,
                info=info,
                is_detected=is_detected,
            )
        )
    return out


def extract_visible_objects(
    glyphs: np.ndarray,
    chars: np.ndarray,
    colors: np.ndarray,
) -> list[VisibleObject]:
    """Vectorized extraction of visible objects/corpses/statues from `(glyphs, chars, colors)`."""
    h, w = glyphs.shape
    if h == 0 or w == 0:
        return []
    in_lut = (glyphs >= 0) & (glyphs < _MAX_GLYPH)
    g_safe = np.where(in_lut, glyphs, 0)
    mask = in_lut & _IS_OBJECT_LUT[g_safe]
    ys, xs = np.nonzero(mask)
    out: list[VisibleObject] = []
    for y_np, x_np in zip(ys, xs):
        y = int(y_np)
        x = int(x_np)
        g = int(glyphs[y, x])
        ch = _CHAR_LUT[int(chars[y, x]) & 0xFF]
        col = int(colors[y, x])
        is_corpse = bool(_IS_BODY_LUT[g])
        corpse_mon = _CORPSE_MON_BY_GLYPH[g] if is_corpse else None
        info = _OBJ_INFO_BY_GLYPH[g]
        if is_corpse and corpse_mon is not None:
            name = f"{corpse_mon.name} corpse"
        elif bool(_IS_STATUE_LUT[g]) and _STATUE_MON_BY_GLYPH[g] is not None:
            st_mon = _STATUE_MON_BY_GLYPH[g]
            name = f"statue of {st_mon.name}" if st_mon is not None else "statue"
        elif info is not None:
            name = info.name
        else:
            name = ""
        out.append(
            VisibleObject(
                y=y,
                x=x,
                glyph=g,
                char=ch,
                color=col,
                is_corpse=is_corpse,
                corpse_monster=corpse_mon,
                name=name,
                info=info,
            )
        )
    return out
