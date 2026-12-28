"""Pure 1-to-1 native NetHack action enum and sequence builders (zero heuristics)."""

from __future__ import annotations

from enum import IntEnum
from typing import Any


class Action(IntEnum):
    """Direct NetHack ASCII key mappings (vi-keys for movement)."""

    # Movement (vi-keys)
    K = ord("k")
    N = ord("k")
    L = ord("l")
    E = ord("l")
    J = ord("j")
    S = ord("j")
    H = ord("h")
    W = ord("h")
    U = ord("u")
    NE = ord("u")
    SE = ord("n")
    B = ord("b")
    SW = ord("b")
    Y = ord("y")
    NW = ord("y")

    # Stairs / waiting / prompts
    UP = ord("<")
    DOWN = ord(">")
    WAIT = ord(".")
    MORE = ord(" ")
    ESC = 27
    ENTER = ord("\n")

    # Core verbs
    SEARCH = ord("s")
    OPEN = ord("o")
    CLOSE = ord("c")
    KICK = 4  # Ctrl-D
    PICKUP = ord(",")
    DROP = ord("d")
    EAT = ord("e")
    QUAFF = ord("q")
    READ = ord("r")
    WEAR = ord("W")
    WIELD = ord("w")
    TAKEOFF = ord("T")
    APPLY = ord("a")
    PRAY = 20  # Ctrl-T? No, extended '#pray' handled via extcmd('pray')
    LOOT = 12  # Ctrl-L is redraw; use extcmd('loot')
    FIGHT = ord("F")
    FIRE = ord("f")
    ZAP = ord("z")
    THROW = ord("t")
    PUTON = ord("P")
    REMOVE = ord("R")
    LOOK = ord(":")
    PAY = ord("p")
    CHAT = 3  # Ctrl-C; prefer extcmd('chat')
    ENGRAVE = ord("E")
    OFFER = 15  # Ctrl-O; prefer extcmd('offer')
    INVENTORY = ord("i")
    ENHANCE = 5  # Ctrl-E; prefer extcmd('enhance')


# Override extended commands cleanly so policy code can call `extcmd("pray")` or `Action.PRAY`.
EXT_CMD_BY_ACTION: dict[int, str] = {
    int(Action.PRAY): "pray",
    int(Action.LOOT): "loot",
    int(Action.CHAT): "chat",
    int(Action.OFFER): "offer",
    int(Action.ENHANCE): "enhance",
}


DIR_DELTAS: dict[tuple[int, int], Action] = {
    (-1, 0): Action.N,
    (0, 1): Action.E,
    (1, 0): Action.S,
    (0, -1): Action.W,
    (-1, 1): Action.NE,
    (1, 1): Action.SE,
    (1, -1): Action.SW,
    (-1, -1): Action.NW,
    (0, 0): Action.WAIT,
}

ACTION_NAME_BY_BYTE: dict[int, str] = {
    ord("k"): "N",
    ord("l"): "E",
    ord("j"): "S",
    ord("h"): "W",
    ord("u"): "NE",
    ord("n"): "SE",
    ord("b"): "SW",
    ord("y"): "NW",
    ord("<"): "UP",
    ord(">"): "DOWN",
    ord("."): "WAIT",
    ord(" "): "MORE",
    27: "ESC",
    ord("\n"): "ENTER",
    ord("s"): "SEARCH",
    ord("o"): "OPEN",
    ord("c"): "CLOSE",
    4: "KICK",
    ord(","): "PICKUP",
    ord("d"): "DROP",
    ord("e"): "EAT",
    ord("q"): "QUAFF",
    ord("r"): "READ",
    ord("W"): "WEAR",
    ord("w"): "WIELD",
    ord("T"): "TAKEOFF",
    ord("a"): "APPLY",
    ord("F"): "FIGHT",
    ord("f"): "FIRE",
    ord("z"): "ZAP",
    ord("t"): "THROW",
    ord("P"): "PUTON",
    ord("R"): "REMOVE",
    ord(":"): "LOOK",
    ord("p"): "PAY",
    ord("E"): "ENGRAVE",
    ord("i"): "INVENTORY",
}

NATIVE_VERBS: tuple[str, ...] = (
    "UP",
    "DOWN",
    "SEARCH",
    "OPEN",
    "CLOSE",
    "KICK",
    "PICKUP",
    "DROP",
    "EAT",
    "QUAFF",
    "READ",
    "WEAR",
    "WIELD",
    "TAKEOFF",
    "APPLY",
    "PRAY",
    "LOOT",
    "FIGHT",
    "FIRE",
    "ZAP",
    "THROW",
    "PUTON",
    "REMOVE",
    "LOOK",
    "PAY",
    "CHAT",
    "ENGRAVE",
    "OFFER",
    "INVENTORY",
)


def key(ch: str | int) -> int:
    """Converts a single character or byte code to an integer key byte."""
    if isinstance(ch, int):
        return ch & 0xFF
    if not ch:
        return int(Action.WAIT)
    return ord(ch[0]) & 0xFF


def extcmd(cmd: str) -> bytes:
    """Encodes an extended NetHack command `#<cmd>\\n`."""
    clean = str(cmd or "").strip().lstrip("#")
    return f"#{clean}\n".encode("ascii", errors="ignore")


def _to_bytes(item: Any) -> bytes:
    if isinstance(item, (bytes, bytearray)):
        return bytes(item)
    if isinstance(item, Action):
        ext = EXT_CMD_BY_ACTION.get(int(item))
        if ext is not None:
            return extcmd(ext)
        return bytes([int(item) & 0xFF])
    if isinstance(item, int):
        return bytes([item & 0xFF])
    if isinstance(item, tuple) and len(item) == 2:
        dy, dx = int(item[0]), int(item[1])
        act = DIR_DELTAS.get((dy, dx), Action.WAIT)
        return bytes([int(act) & 0xFF])
    if isinstance(item, str):
        return item.encode("ascii", errors="ignore")
    return bytes([int(Action.WAIT)])


def seq(*items: Any) -> bytes:
    """Encodes a multi-key command sequence executed atomically in one step."""
    parts = [_to_bytes(it) for it in items]
    return b"".join(parts)


def encode_action(action: Any) -> tuple[bytes, str]:
    """Converts any policy return value (`Action`, `int`, `str`, `bytes`, `seq(...)`) into `(bytes, label)`."""
    if action is None or isinstance(action, bool):
        return bytes([int(Action.WAIT)]), "WAIT"
    if isinstance(action, Action):
        ext = EXT_CMD_BY_ACTION.get(int(action))
        if ext is not None:
            return extcmd(ext), action.name
        b = int(action) & 0xFF
        return bytes([b]), ACTION_NAME_BY_BYTE.get(b, action.name)
    raw = _to_bytes(action)
    if not raw:
        return bytes([int(Action.WAIT)]), "WAIT"
    if raw.startswith(b"#") and b"\n" in raw:
        nl = raw.find(b"\n")
        cmd = raw[1:nl].decode("ascii", errors="ignore").upper()
        return raw, cmd or "EXTCMD"
    if len(raw) == 1:
        b = raw[0]
        return raw, ACTION_NAME_BY_BYTE.get(b, f"KEY({chr(b) if 32 <= b <= 126 else b})")
    # Verbs whose 2nd byte is an inventory item letter (not a direction/action key)
    _INV_LETTER_VERBS = {
        ord("e"), ord("q"), ord("r"), ord("W"), ord("w"), ord("T"),
        ord("a"), ord("P"), ord("R"), ord("d"), ord("t"), ord("z"), ord("f"),
    }
    head = ACTION_NAME_BY_BYTE.get(raw[0], chr(raw[0]) if 32 <= raw[0] <= 126 else hex(raw[0]))
    if len(raw) == 2 and raw[0] in _INV_LETTER_VERBS and 32 <= raw[1] <= 126:
        return raw, f"seq({head},{chr(raw[1])})"
    names = [head] + [
        ACTION_NAME_BY_BYTE.get(b, chr(b) if 32 <= b <= 126 else hex(b)) for b in raw[1:4]
    ]
    return raw, f"seq({','.join(names)})"


def format_action_bytes(raw: bytes) -> str:
    if not raw:
        return "NOOP"
    if raw.startswith(b"#") and raw.endswith(b"\n"):
        return "#" + raw[1:-1].decode("ascii", errors="ignore")
    toks: list[str] = []
    for b in raw:
        nm = ACTION_NAME_BY_BYTE.get(int(b))
        if nm is not None and len(raw) == 1:
            toks.append(nm)
        elif b == 27:
            toks.append("ESC")
        elif b in (10, 13):
            toks.append("CR")
        elif b == 32:
            toks.append("SPACE")
        elif 1 <= b <= 26:
            toks.append(f"C-{chr(b + 96)}")
        elif 33 <= b <= 126:
            toks.append(chr(b))
        else:
            toks.append(f"0x{b:02x}")
    return "+".join(toks)
