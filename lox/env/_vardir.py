"""NLE `_vardir/record` truncation and `xlogfile` death-cause extraction."""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Any

_LOG = logging.getLogger(__name__)

_RE_DEATH_CAUSE = re.compile(
    r"(?:killed by|died in|petrified by|poisoned by|drowned in|burned by|choked on|starved|quit|escaped)\b.*",
    re.IGNORECASE,
)


def truncate_vardir_record(nh_obj: Any) -> None:
    """Truncates `<vardir>/record` so sequential episodes never inherit stale high-score lines."""
    if nh_obj is None:
        return
    vardir = getattr(nh_obj, "_vardir", None)
    if not vardir:
        return
    vdir = Path(str(vardir))
    if not vdir.is_dir():
        return
    rec_path = vdir / "record"
    try:
        rec_path.write_bytes(b"")
    except OSError as exc:
        _LOG.warning("Failed truncating NLE vardir record %s: %s", rec_path, exc)


def anchor_xlogfile_offset(nh_obj: Any) -> int:
    """Returns current byte size of `<vardir>/xlogfile` (or 0 if absent)."""
    if nh_obj is None:
        return 0
    vardir = getattr(nh_obj, "_vardir", None)
    if not vardir:
        return 0
    xlog = Path(str(vardir)) / "xlogfile"
    if not xlog.is_file():
        return 0
    try:
        return int(xlog.stat().st_size)
    except OSError as exc:
        _LOG.warning("Failed reading NLE xlogfile size %s: %s", xlog, exc)
        return 0


def _read_xlogfile_death(nh_obj: Any, offset: int) -> str:
    if nh_obj is None:
        return ""
    vardir = getattr(nh_obj, "_vardir", None)
    if not vardir:
        return ""
    xlog = Path(str(vardir)) / "xlogfile"
    if not xlog.is_file():
        return ""
    try:
        data = xlog.read_bytes()
    except OSError as exc:
        _LOG.warning("Failed reading NLE xlogfile %s: %s", xlog, exc)
        return ""
    tail = data[offset:] if 0 <= offset <= len(data) else data
    if not tail:
        return ""
    text = tail.decode("latin-1", errors="replace")
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if not lines:
        return ""
    last_line = lines[-1]
    for field in last_line.split("\t"):
        if field.startswith("death="):
            return field[6:].strip()
    return ""


def extract_death_cause(
    nh_obj: Any,
    xlogfile_offset: int,
    tty_lines: list[str],
    message: str,
    how_done: str,
) -> str:
    """Extracts terminal death cause: `xlogfile` -> `tty_lines[2..11]` -> message -> `how_done`."""
    xlog_death = _read_xlogfile_death(nh_obj, xlogfile_offset)
    if xlog_death:
        return xlog_death

    for ln in tty_lines[2:12]:
        s = ln.strip()
        if not s:
            continue
        m = _RE_DEATH_CAUSE.search(s)
        if m is not None:
            return m.group(0).strip()

    clean_msg = message.replace("--More--", "").strip()
    if clean_msg:
        return clean_msg
    return how_done.lower()
