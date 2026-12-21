"""Observation-frame prompt, menu, pager, and count-prompt classifiers (SPEC §3.3)."""

from __future__ import annotations

import re

import numpy as np

from lox.env.contracts import PromptFlags
from lox.env.types import _ASCII_TRANS_TABLE

_RE_PAGER_OF = re.compile(r"\(\d+\s+of\s+\d+\)")
_RE_INDENTED_MORE = re.compile(r"^\s+--more--", re.IGNORECASE)
_RE_COUNT_PROMPT = re.compile(r"\bcount:\s*\d*|how many\b|\[[^\]\n]+\]\s*\d+$")
_RE_MENU_ITEM = re.compile(r"^\s*([a-zA-Z0-9])\s+-\s+(.+?)\s*$")
_RE_ECHOED_YN_END = re.compile(r"[\)\]]\s+[ynq]$")


def decode_c_string(arr: np.ndarray | None) -> str:
    """Decodes a 1D uint8 zero-terminated C byte array into an ASCII/Latin-1 string."""
    if arr is None:
        return ""
    raw = np.asarray(arr, dtype=np.uint8).tobytes()
    nul = raw.find(0)
    if nul != -1:
        raw = raw[:nul]
    return raw.decode("latin-1", errors="replace").strip()


def decode_tty_lines(tty_chars: np.ndarray | None) -> list[str]:
    """Decodes a `(rows, cols)` uint8 `tty_chars` screen buffer into stripped lines."""
    if tty_chars is None:
        return []
    arr = np.asarray(tty_chars, dtype=np.uint8)
    if arr.ndim != 2 or arr.shape[0] == 0:
        return []
    return [
        arr[r].tobytes().translate(_ASCII_TRANS_TABLE).decode("ascii").rstrip()
        for r in range(arr.shape[0])
    ]


def _is_menu_or_pager(
    waiting_for_space: bool,
    has_more_banner: bool,
    tty_lines: list[str],
) -> bool:
    if not waiting_for_space or has_more_banner or not tty_lines:
        return False
    row0 = tty_lines[0]
    row0_l = row0.lower()
    if (
        "pick up what" in row0_l
        or "what would you like" in row0_l
        or "for what" in row0_l
    ):
        return True
    scan_limit = min(len(tty_lines), 22)
    for r_idx in range(scan_limit):
        ln = tty_lines[r_idx]
        ln_l = ln.lower()
        if "(end)" in ln_l or _RE_PAGER_OF.search(ln_l):
            return True
        if 1 <= r_idx <= 20 and _RE_INDENTED_MORE.search(ln):
            return True
    if row0.strip().endswith(":"):
        for r_idx in range(1, min(len(tty_lines), 21)):
            ln = tty_lines[r_idx]
            if ln.strip() and (ln.startswith(" ") or ln.startswith("\t")):
                return True
    return False


def classify_prompts(
    internal: np.ndarray | None,
    program_state: np.ndarray | None,
    message: str,
    tty_lines: list[str],
    has_tty: bool,
) -> PromptFlags:
    """
    Mutually disambiguates NetHack UI prompt state for a single observation frame.
    Enforces strict `--More--` precedence over `internal[1]` (`in_yn`).
    """
    msg_l = message.lower()
    msg_r = msg_l.rstrip()

    waiting_for_space = (
        bool(internal[3]) if internal is not None and len(internal) > 3 else False
    )
    if has_tty and tty_lines:
        has_more_banner = ("--more--" in tty_lines[0].lower()) or ("--more--" in msg_l)
    else:
        has_more_banner = "--more--" in msg_l

    in_moveloop = (
        bool(program_state[3])
        if program_state is not None and len(program_state) > 3
        else True
    )
    is_game_over = (
        bool(program_state[0])
        if program_state is not None and len(program_state) > 0
        else False
    )

    in_menu = _is_menu_or_pager(waiting_for_space, has_more_banner, tty_lines)
    in_pager = in_menu

    if internal is not None and len(internal) > 2:
        in_getlin = bool(internal[2])
    elif program_state is not None and len(program_state) > 2:
        in_getlin = bool(program_state[2])
    else:
        in_getlin = (
            ("call " in msg_l or "name " in msg_l or "engrave what" in msg_l)
            and (msg_r.endswith(":") or msg_r.endswith("?"))
            and "[yn" not in msg_l
            and "(yn" not in msg_l
        )

    if waiting_for_space and has_more_banner:
        in_yn = False
    elif internal is not None and len(internal) > 1:
        in_yn = bool(internal[1])
    else:
        if _RE_ECHOED_YN_END.search(msg_r):
            in_yn = False
        else:
            in_yn = (
                "[yn" in msg_l
                or "(yn" in msg_l
                or "really attack" in msg_l
                or "what do you want to " in msg_l
                or "for what" in msg_l
                or "in what direction" in msg_l
                or "direction?" in msg_l
            )

    if in_yn:
        in_getobj = (
            "[?*" in msg_l
            or "?*]" in msg_l
            or "what do you want to " in msg_l
            or "for what" in msg_l
        )
        in_getdir = (not in_getobj) and (
            "in what direction" in msg_l or "direction?" in msg_l
        )
        in_yn_prompt = (not in_getobj) and (not in_getdir)
    else:
        in_getobj = False
        in_getdir = False
        in_yn_prompt = False

    in_count = (
        in_moveloop
        and (not in_yn)
        and (not in_getlin)
        and (not waiting_for_space)
        and bool(_RE_COUNT_PROMPT.search(msg_l))
    )

    return PromptFlags(
        in_moveloop=in_moveloop,
        is_game_over=is_game_over,
        waiting_for_space=waiting_for_space,
        has_more_banner=has_more_banner,
        in_yn=in_yn,
        in_getlin=in_getlin,
        in_menu=in_menu,
        in_pager=in_pager,
        in_count_prompt=in_count,
        in_getobj_prompt=in_getobj,
        in_getdir_prompt=in_getdir,
        in_yn_prompt=in_yn_prompt,
        in_text_prompt=in_getlin,
    )


def extract_menu_title_and_items(
    tty_lines: list[str], is_menu: bool
) -> tuple[str, list[tuple[str, str]]]:
    """Extracts stripped menu/pager title and `(letter, label)` pairs."""
    if not is_menu or not tty_lines:
        return "", []
    title = ""
    limit = min(len(tty_lines), 22)
    for ln in tty_lines[:limit]:
        s = ln.strip()
        if s:
            title = s
            break
    items: list[tuple[str, str]] = []
    for ln in tty_lines[1:limit]:
        m = _RE_MENU_ITEM.match(ln)
        if m is not None:
            items.append((m.group(1), m.group(2).strip()))
    return title, items
