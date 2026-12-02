"""
Offline C Symbol Table Queries over NetHack 3.6.6 C Structs via NLE.
Provides zero-latency, ground-truth queries over `nle.nethack.permonst` (monsters)
and `nle.nethack.objclass` (items) without wiki scraping or guessing.
"""

from __future__ import annotations

from typing import Any

RESISTANCE_FLAGS: dict[int, str] = {
    0x01: "fire_resistance",
    0x02: "cold_resistance",
    0x04: "sleep_resistance",
    0x08: "disintegration_resistance",
    0x10: "shock_resistance",
    0x20: "poison_resistance",
    0x40: "acid_resistance",
    0x80: "petrification_resistance",
}

OCLASS_NAMES: dict[int, str] = {
    1: "ILLOBJ",
    2: "WEAPON",
    3: "ARMOR",
    4: "RING",
    5: "AMULET",
    6: "TOOL",
    7: "FOOD",
    8: "POTION",
    9: "SCROLL",
    10: "SPELLBOOK",
    11: "WAND",
    12: "COIN",
    13: "GEM",
    14: "ROCK",
    15: "BALL",
    16: "CHAIN",
    17: "VENOM",
}


CLASS_PREFIXES: dict[int, str] = {
    4: "ring of",
    5: "amulet of",
    8: "potion of",
    9: "scroll of",
    10: "spellbook of",
    11: "wand of",
}


def _decode_resistances(mask: int) -> list[str]:
    res = []
    for bit, name in RESISTANCE_FLAGS.items():
        if mask & bit:
            res.append(name)
    return res


class NetHackSymbolRegistry:
    """Pre-indexed registry of all native NetHack 3.6.6 permonst and objclass entries."""

    def __init__(self) -> None:
        self._monsters_by_name: dict[str, dict[str, Any]] = {}
        self._objects_by_name: dict[str, dict[str, Any]] = {}
        self._load_symbols()

    def _load_symbols(self) -> None:
        try:
            import nle.nethack as _nle_nh

            nh: Any = _nle_nh
        except Exception:
            return

        # Index monsters from nh.permonst
        num_mons = int(getattr(nh, "NUMMONS", 381))
        for i in range(num_mons):
            try:
                pm = nh.permonst(i)
                mname = str(pm.mname).strip().lower()
                if not mname or mname in self._monsters_by_name:
                    continue
                mlet_raw = getattr(pm, "mlet", 0)
                mlet_val = (
                    ord(mlet_raw[0])
                    if isinstance(mlet_raw, str) and mlet_raw
                    else int(mlet_raw or 0)
                )
                self._monsters_by_name[mname] = {
                    "id": i,
                    "name": mname,
                    "level": int(pm.mlevel),
                    "speed": int(pm.mmove),
                    "ac": int(pm.ac),
                    "magic_resistance": int(pm.mr),
                    "nutrition": int(pm.cnutrit),
                    "corpse_weight": int(pm.cwt),
                    "conveys": _decode_resistances(int(pm.mconveys)),
                    "resists": _decode_resistances(int(pm.mresists)),
                    "difficulty": int(getattr(pm, "difficulty", pm.mlevel)),
                    "size": int(getattr(pm, "msize", 0)),
                    "mlet": mlet_val,
                    "geno": int(getattr(pm, "geno", 0)),
                    "msound": int(getattr(pm, "msound", 0)),
                    "flags1": hex(int(getattr(pm, "mflags1", 0))),
                    "flags2": hex(int(getattr(pm, "mflags2", 0))),
                    "flags3": hex(int(getattr(pm, "mflags3", 0))),
                }
            except Exception:
                break

        # Index objects from nh.objclass
        num_objs = int(getattr(nh, "NUM_OBJECTS", 500))
        for i in range(num_objs):
            try:
                oc = nh.objclass(i)
                raw_name = str(nh.OBJ_NAME(oc)).strip().lower()
                if not raw_name:
                    continue
                oc_descr = str(nh.OBJ_DESCR(oc) or "").strip().lower()
                oc_class_int = (
                    int(oc.oc_class)
                    if isinstance(oc.oc_class, int)
                    else ord(str(oc.oc_class or " "))
                )
                cls_name = OCLASS_NAMES.get(oc_class_int, f"CLASS_{oc_class_int}")
                prefix = CLASS_PREFIXES.get(oc_class_int)
                full_name = f"{prefix} {raw_name}" if prefix else raw_name
                obj_data = {
                    "id": i,
                    "name": full_name,
                    "raw_name": raw_name,
                    "descr": oc_descr,
                    "class": cls_name,
                    "cost": int(oc.oc_cost),
                    "weight": int(oc.oc_weight),
                    "delay": int(getattr(oc, "oc_delay", 0)),
                    "prob": int(getattr(oc, "oc_prob", 0)),
                    "oprop": int(getattr(oc, "oc_oprop", 0)),
                }
                if full_name not in self._objects_by_name:
                    self._objects_by_name[full_name] = obj_data
                if raw_name not in self._objects_by_name:
                    self._objects_by_name[raw_name] = obj_data
                if oc_descr and oc_descr not in self._objects_by_name:
                    self._objects_by_name[oc_descr] = obj_data
            except Exception:
                break

    @staticmethod
    def _normalize_monster_query(name: str) -> str:
        s = str(name or "").strip().lower()
        changed = True
        while changed and s:
            changed = False
            for prefix in (
                "a ",
                "an ",
                "the ",
                "blessed ",
                "uncursed ",
                "cursed ",
                "partly eaten ",
                "corpse of a ",
                "corpse of an ",
                "corpse of ",
                "statue of a ",
                "statue of an ",
                "statue of ",
            ):
                if s.startswith(prefix):
                    s = s[len(prefix) :].strip()
                    changed = True
        if s.endswith(" corpse"):
            s = s[:-7].strip()
        elif s.endswith(" corpses") and len(s) > 8:
            s = s[:-8].strip()
        return s

    @staticmethod
    def _normalize_item_query(name: str) -> str:
        import re

        s = str(name or "").strip().lower()
        # Strip leading quantity or enchantment prefixes iteratively
        changed = True
        while changed and s:
            changed = False
            m_qty = re.match(r"^\d+\s+", s)
            if m_qty:
                s = s[m_qty.end() :].strip()
                changed = True
            for prefix in (
                "a ",
                "an ",
                "the ",
                "blessed ",
                "uncursed ",
                "cursed ",
                "rusty ",
                "corroded ",
                "burnt ",
                "rotted ",
                "thoroughly ",
                "very ",
                "diluted ",
                "partially used ",
            ):
                if s.startswith(prefix):
                    s = s[len(prefix) :].strip()
                    changed = True
            m_ench = re.match(r"^[+-]\d+\s+", s)
            if m_ench:
                s = s[m_ench.end() :].strip()
                changed = True
        paren_idx = s.find(" (")
        if paren_idx != -1:
            s = s[:paren_idx].strip()
        return s

    def query_monster(self, name: str) -> dict[str, Any] | None:
        q = self._normalize_monster_query(name)
        if not q:
            return None
        if q in self._monsters_by_name:
            return self._monsters_by_name[q]
        # Partial prefix or substring match
        for mname, data in self._monsters_by_name.items():
            if q == mname or q in mname.split():
                return data
        for mname, data in self._monsters_by_name.items():
            if q in mname:
                return data
        return None

    def query_item(self, name: str) -> dict[str, Any] | None:
        q = self._normalize_item_query(name)
        if not q:
            return None
        candidates = [q]
        if q.endswith("s") and len(q) > 3:
            candidates.append(q[:-1])
        for cand in candidates:
            if cand in self._objects_by_name:
                return self._objects_by_name[cand]
        for cand in candidates:
            for oname, data in self._objects_by_name.items():
                if cand == oname or cand in oname.split():
                    return data
        for cand in candidates:
            for oname, data in self._objects_by_name.items():
                if cand in oname:
                    return data
        return None

    def search_monsters(self, query: str, limit: int = 5) -> list[dict[str, Any]]:
        q = self._normalize_monster_query(query)
        if not q:
            return []
        matches: list[dict[str, Any]] = []
        seen_ids: set[int] = set()
        for mname, data in self._monsters_by_name.items():
            if q in mname:
                mid = int(data["id"])
                if mid in seen_ids:
                    continue
                seen_ids.add(mid)
                matches.append(data)
                if len(matches) >= limit:
                    break
        return matches

    def search_items(self, query: str, limit: int = 5) -> list[dict[str, Any]]:
        q = self._normalize_item_query(query)
        if not q:
            return []
        matches: list[dict[str, Any]] = []
        seen_ids: set[int] = set()
        for oname, data in self._objects_by_name.items():
            if q in oname:
                oid = int(data["id"])
                if oid in seen_ids:
                    continue
                seen_ids.add(oid)
                matches.append(data)
                if len(matches) >= limit:
                    break
        return matches


# Global singleton instance
SYMBOL_REGISTRY = NetHackSymbolRegistry()
