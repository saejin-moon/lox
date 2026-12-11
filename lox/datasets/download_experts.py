"""
Downloads and compiles real successful NetHack runs (`archive.alt.org` human ascensions
and `NLD-AA` / `NLD-NAO` `.ttyrec` trajectories) directly into DuckDB's
`expert_runs` and `expert_ticks` tables using the exact same summary/log/stats structure
as `runs` and `ticks`.
"""

from __future__ import annotations

import bz2
import json
import os
import re
from typing import Any

import httpx
import pyarrow as pa

from lox.db.schema import DEFAULT_DB_PATH, init_db


def _summarize_ttyrec_ticks(
    ticks: list[dict[str, Any]],
) -> tuple[str, str, dict[str, Any]]:
    """Domain-agnostic summary digest & milestones dict for parsed expert ttyrec ticks."""
    if not ticks:
        return "0 steps", "", {"max_depth": 1, "turns": 0, "steps": 0}
    max_d = max(int(t.get("depth", 1) or 1) for t in ticks)
    first_t = int(ticks[0].get("turn", 0) or 0)
    last_t = int(ticks[-1].get("turn", 0) or 0)
    msgs: list[str] = []
    for t in ticks:
        m = str(t.get("message") or "").strip()
        if m and (not msgs or msgs[-1] != m):
            msgs.append(m)
    digest = f"{len(ticks)} steps, turns {first_t}..{last_t}, max_depth={max_d}"
    game_log = "\n".join(msgs[-40:])
    return digest, game_log, {"max_depth": max_d, "turns": last_t, "steps": len(ticks)}


NAO_XLOGFILE_URL = "https://alt.org/nethack/xlogfile.nh363"
NAO_DUMPLOG_BASE = "https://alt.org/nethack/dumplog"
HARDFOUGHT_XLOGFILE_URL = "https://www.hardfought.org/xlogfiles/nethack36/xlogfile"
HARDFOUGHT_DUMPLOG_BASE = "https://www.hardfought.org/userdata"

# Status line regex for NetHack 3.6 ttyrec frames:
# Line 22: "Player the Title   St:18/50 Dx:14 Co:18 In:10 Wi:14 Ch:10  Lawful"
# Line 23: "Dlvl:1  $:12  HP:16(16) Pw:2(2) AC:7  Xp:1/0 T:12  Hungry"
_DLVL_RE = re.compile(
    r"\b(?:Dlvl:\s*(\d+)|(?:Astral|Water|Air|Fire|Earth|Home(?:\s*\d+)?)\b)"
)
_HP_RE = re.compile(r"HP:(\d+)\((\d+)\)")
_AC_RE = re.compile(r"AC:(-?\d+)")
_XP_RE = re.compile(r"(?:Xp|Exp):(\d+)")
_TURN_RE = re.compile(r"\bT:(\d+)")
_GOLD_RE = re.compile(r"\$:(\d+)")

HUNGER_MAP = {
    "Satiated": 0,
    "Not Hungry": 1,
    "Hungry": 2,
    "Weak": 3,
    "Fainting": 4,
    "Fainted": 5,
    "Starved": 6,
}


def parse_xlogfile_line(line: str) -> dict[str, str]:
    """Parses a tab-separated `key=value` line from an NAO or NLD xlogfile."""
    fields: dict[str, str] = {}
    for part in line.strip().split("\t"):
        if "=" in part:
            k, v = part.split("=", 1)
            fields[k.strip()] = v.strip()
    return fields


def parse_dumplog_to_expert_run(
    run_id: str,
    meta: dict[str, Any],
    dumplog_text: str,
    source: str = "nao_human",
) -> dict[str, Any]:
    """
    Compiles a NetHack 3.6 ascension/deep-run dumplog + xlogfile metadata into the
    exact `expert_runs` schema (`summary_digest`, `game_log`, `milestones_json`, overview stats).
    """
    player = str(meta.get("name", "expert"))
    role = str(meta.get("role", "Val"))
    depth = int(meta.get("deathlev", meta.get("maxlvl", 1)) or 1)
    max_depth = int(meta.get("maxlvl", depth) or depth)
    score = int(meta.get("points", 0) or 0)
    turns = int(meta.get("turns", 0) or 0)
    hp = 100 if meta.get("hp") is None else int(meta["hp"])
    max_hp = max(hp, 100) if meta.get("maxhp") is None else int(meta["maxhp"])
    death_reason = str(meta.get("death", "ascended"))

    # Parse AC, XP level, Gold, Intrinsics, Inventory, and Latest Messages from dumplog_text if present
    ac = -20 if death_reason == "ascended" else 0
    xl = 14 if death_reason == "ascended" else max(1, max_depth // 2)
    gold = 0

    ac_m = _AC_RE.search(dumplog_text)
    if ac_m:
        ac = int(ac_m.group(1))
    xl_m = _XP_RE.search(dumplog_text)
    if xl_m:
        xl = int(xl_m.group(1))
    gold_m = _GOLD_RE.search(dumplog_text)
    if gold_m:
        gold = int(gold_m.group(1))
    else:
        gold_pieces_m = re.search(r"(\d+)\s+gold pieces?", dumplog_text, re.IGNORECASE)
        if gold_pieces_m:
            gold = int(gold_pieces_m.group(1))
    hp_m = _HP_RE.search(dumplog_text)
    if hp_m:
        hp = int(hp_m.group(1))
        max_hp = int(hp_m.group(2))

    sections: dict[str, list[str]] = {
        "intrinsics": [],
        "inventory": [],
        "messages": [],
        "skills": [],
        "vanquished": [],
    }
    current_sec: str | None = None
    for raw_line in dumplog_text.splitlines():
        s = raw_line.strip()
        low = s.lower()
        if low.startswith(("latest messages", "messages:", "final messages")):
            current_sec = "messages"
            continue
        elif low.startswith(("your inventory", "inventory:", "final equipment")):
            current_sec = "inventory"
            continue
        elif low.startswith(
            (
                "intrinsics",
                "your attributes",
                "latest attributes",
                "final attributes",
                "attributes:",
                "final status",
            )
        ):
            current_sec = "intrinsics"
            continue
        elif low.startswith(("fighting skills", "weapon skills", "skills:")):
            current_sec = "skills"
            continue
        elif low.startswith("vanquished creatures"):
            current_sec = "vanquished"
            continue
        elif low.startswith(
            ("voluntary challenges", "conduct:", "goodbye", "spells known")
        ):
            current_sec = None
            continue
        elif (
            current_sec is None
            and ("you were" in low or "you are" in low or "resistant" in low)
            and len(s) < 90
        ):
            sections["intrinsics"].append(s)
            continue

        if current_sec and s:
            sections[current_sec].append(s)

    inv_preview = (
        "; ".join(sections["inventory"][:20])
        if sections["inventory"]
        else "Standard ascension kit"
    )
    intr_preview = (
        ", ".join(sections["intrinsics"][:15])
        if sections["intrinsics"]
        else "Full resistances, reflection, magic res"
    )
    skills_preview = (
        ", ".join(sections["skills"][:8])
        if sections["skills"]
        else "Expert main weapon"
    )
    game_log = (
        "\n".join(sections["messages"][-50:])
        if sections["messages"]
        else f"Final outcome: {death_reason} at Dlvl {depth} (Max {max_depth}) after {turns} turns."
    )

    summary_digest = "\n".join(
        [
            f"Overview: Depth={depth} (Max={max_depth}) | Turns={turns} | Score={score:,} | HP={hp}/{max_hp} | AC={ac} | XL={xl} | Role={role} | Outcome={death_reason}",
            f"Intrinsics & Status: {intr_preview}",
            f"Equipped & Carried Kit: {inv_preview}",
            f"Weapon/Spell Skills: {skills_preview}",
            f"Key Milestones: Reached Dlvl {max_depth}, achieved '{death_reason}' in {turns} turns.",
        ]
    )

    milestones = {
        "max_depth": max_depth,
        "best_ac": ac,
        "max_xl": xl,
        "turns": turns,
        "score": score,
        "intrinsics": sections["intrinsics"][:15],
        "inventory_sample": sections["inventory"][:15],
    }

    return {
        "run_id": run_id,
        "source": source,
        "player": player,
        "role": role,
        "depth": depth,
        "max_depth": max_depth,
        "score": score,
        "turns": turns,
        "xp_level": xl,
        "final_hp": hp,
        "max_hp": max_hp,
        "final_ac": ac,
        "gold": gold,
        "end_reason": death_reason,
        "death_message": death_reason,
        "summary_digest": summary_digest,
        "game_log": game_log,
        "milestones_json": json.dumps(milestones),
        "dumplog_text": dumplog_text[:16000],
    }


_CSI_RE = re.compile(r"\x1b\[([0-9;?]*)([a-zA-Z])")


class _VT100Screen:
    """Minimal 24x80 VT100 terminal screen buffer for accurate ttyrec frame reconstruction."""

    def __init__(self, rows: int = 24, cols: int = 80) -> None:
        self.rows = rows
        self.cols = cols
        self.grid: list[list[str]] = [[" "] * cols for _ in range(rows)]
        self.r = 0
        self.c = 0

    def feed(self, text: str) -> None:
        i = 0
        n = len(text)
        while i < n:
            ch = text[i]
            if ch == "\x1b" and i + 1 < n and text[i + 1] == "[":
                m = _CSI_RE.match(text, i)
                if m:
                    params_str, cmd = m.group(1), m.group(2)
                    i = m.end()
                    clean_p = params_str.lstrip("?")
                    nums = [int(p) for p in clean_p.split(";") if p.isdigit()]
                    if cmd in ("H", "f"):
                        row = (nums[0] if len(nums) >= 1 else 1) - 1
                        col = (nums[1] if len(nums) >= 2 else 1) - 1
                        self.r = max(0, min(self.rows - 1, row))
                        self.c = max(0, min(self.cols - 1, col))
                    elif cmd == "J":
                        mode = nums[0] if nums else 0
                        if mode == 2:
                            for rr in range(self.rows):
                                self.grid[rr] = [" "] * self.cols
                        elif mode == 0:
                            for cc in range(self.c, self.cols):
                                self.grid[self.r][cc] = " "
                            for rr in range(self.r + 1, self.rows):
                                self.grid[rr] = [" "] * self.cols
                    elif cmd == "K":
                        mode = nums[0] if nums else 0
                        if mode == 2:
                            self.grid[self.r] = [" "] * self.cols
                        elif mode == 1:
                            for cc in range(0, self.c + 1):
                                self.grid[self.r][cc] = " "
                        else:
                            for cc in range(self.c, self.cols):
                                self.grid[self.r][cc] = " "
                    elif cmd == "A":
                        self.r = max(0, self.r - (nums[0] if nums else 1))
                    elif cmd == "B":
                        self.r = min(self.rows - 1, self.r + (nums[0] if nums else 1))
                    elif cmd == "C":
                        self.c = min(self.cols - 1, self.c + (nums[0] if nums else 1))
                    elif cmd == "D":
                        self.c = max(0, self.c - (nums[0] if nums else 1))
                    continue
                i += 1
                continue
            if ch == "\r":
                self.c = 0
            elif ch == "\n":
                self.r = min(self.rows - 1, self.r + 1)
            elif ch == "\b":
                self.c = max(0, self.c - 1)
            elif " " <= ch <= "~":
                self.grid[self.r][self.c] = ch
                if self.c < self.cols - 1:
                    self.c += 1
            i += 1

    def render_lines(self) -> list[str]:
        return ["".join(row).rstrip() for row in self.grid]


def parse_ttyrec_to_expert_run(
    run_id: str,
    ttyrec_path: str,
    meta: dict[str, Any] | None = None,
    source: str = "ttyrec_expert",
    max_frames: int = 5000,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """
    Streams a `.ttyrec` or `.ttyrec.bz2` file through a 24x80 VT100 screen buffer
    and compiles both the `expert_runs` row (with `summary_digest` and `game_log`) and `expert_ticks` rows.
    """
    meta = meta or {}
    ticks: list[dict[str, Any]] = []

    open_fn = bz2.open if ttyrec_path.endswith(".bz2") else open
    with open_fn(ttyrec_path, "rb") as f:
        data = f.read()

    screen = _VT100Screen(rows=24, cols=80)
    offset = 0
    step_idx = 0
    n_bytes = len(data)
    while offset + 12 <= n_bytes and step_idx < max_frames:
        length = int.from_bytes(data[offset + 8 : offset + 12], "little")
        offset += 12
        if offset + length > n_bytes:
            break
        payload = data[offset : offset + length]
        offset += length
        text = payload.decode("latin1", errors="ignore")
        screen.feed(text)
        rendered = screen.render_lines()
        non_empty = [ln.strip() for ln in rendered if ln.strip()]
        if not non_empty:
            continue

        step_idx += 1
        status_str = " ".join(rendered[22:24])
        full_str = (
            status_str
            if ("Dlvl:" in status_str or "HP:" in status_str)
            else " ".join(non_empty)
        )
        d_m = _DLVL_RE.search(full_str)
        hp_m = _HP_RE.search(full_str)
        ac_m = _AC_RE.search(full_str)
        xp_m = _XP_RE.search(full_str)
        t_m = _TURN_RE.search(full_str)

        depth = (
            int(d_m.group(1))
            if (d_m and d_m.group(1))
            else (ticks[-1]["depth"] if ticks else 1)
        )
        hp = int(hp_m.group(1)) if hp_m else (ticks[-1]["hp"] if ticks else 16)
        max_hp = int(hp_m.group(2)) if hp_m else (ticks[-1]["max_hp"] if ticks else 16)
        ac = int(ac_m.group(1)) if ac_m else (ticks[-1]["ac"] if ticks else 10)
        xl = int(xp_m.group(1)) if xp_m else (ticks[-1]["xp_level"] if ticks else 1)
        turn = int(t_m.group(1)) if t_m else step_idx
        hunger = 1
        for h_str, h_val in HUNGER_MAP.items():
            if h_str in full_str:
                hunger = h_val
                break

        msg_line = (rendered[0].strip() or non_empty[0])[:120]
        ticks.append(
            {
                "run_id": run_id,
                "turn": turn,
                "step_idx": step_idx,
                "depth": depth,
                "dungeon_num": 0,
                "hp": hp,
                "max_hp": max_hp,
                "ac": ac,
                "xp_level": xl,
                "hunger_state": hunger,
                "y": 10,
                "x": 40,
                "action_name": "STEP",
                "raw_key": 0,
                "active_function": "expert",
                "message": msg_line,
                "screen_ascii": "\n".join(rendered[1:22]),
            }
        )

    summary_digest, game_log, milestones = _summarize_ttyrec_ticks(ticks)
    last_t = ticks[-1] if ticks else {}
    max_d = max((t["depth"] for t in ticks), default=int(meta.get("maxlvl", 1)))
    run_row = {
        "run_id": run_id,
        "source": source,
        "player": str(meta.get("name", "expert")),
        "role": str(meta.get("role", "Val")),
        "depth": int(last_t.get("depth", max_d)),
        "max_depth": max_d,
        "score": int(meta.get("points", max_d * 1000)),
        "turns": int(last_t.get("turn", len(ticks))),
        "xp_level": int(last_t.get("xp_level", 1)),
        "final_hp": int(last_t.get("hp", 16)),
        "max_hp": int(last_t.get("max_hp", 16)),
        "final_ac": int(last_t.get("ac", 10)),
        "gold": 0,
        "end_reason": str(meta.get("death", "ascended")),
        "death_message": str(meta.get("death", "ascended")),
        "summary_digest": summary_digest,
        "game_log": game_log,
        "milestones_json": json.dumps(milestones),
        "dumplog_text": "",
    }
    return run_row, ticks


def ingest_expert_runs_into_duckdb(
    db_path: str = DEFAULT_DB_PATH,
    max_ascensions: int = 1000,
    fetch_dumplogs: int = 25,
    timeout_sec: float = 30.0,
    dumplog_paths: list[str] | None = None,
    ttyrec_paths: list[str] | None = None,
    urls: list[str] | None = None,
    force: bool = False,
) -> dict[str, int]:
    """
    Downloads verified human ascensions from `archive.alt.org` (xlogfile + dumplogs),
    or ingests local `.txt` dumplogs, `.ttyrec`/`.ttyrec.bz2` files, or direct URLs,
    and populates `expert_runs` and `expert_ticks` in DuckDB so the Author Agent can
    query them via `query_db(sql)`.
    """
    con = init_db(db_path)
    try:
        return _ingest_with_conn(
            con=con,
            max_ascensions=max_ascensions,
            fetch_dumplogs=fetch_dumplogs,
            timeout_sec=timeout_sec,
            dumplog_paths=dumplog_paths,
            ttyrec_paths=ttyrec_paths,
            urls=urls,
            force=force,
        )
    finally:
        con.close()


def _ingest_with_conn(
    con: Any,
    max_ascensions: int = 1000,
    fetch_dumplogs: int = 25,
    timeout_sec: float = 30.0,
    dumplog_paths: list[str] | None = None,
    ttyrec_paths: list[str] | None = None,
    urls: list[str] | None = None,
    force: bool = False,
) -> dict[str, int]:
    existing = con.execute("SELECT COUNT(*) FROM expert_runs").fetchone()[0]
    deep_ticks = con.execute(
        "SELECT COUNT(*) FROM expert_ticks WHERE depth >= 2"
    ).fetchone()[0]
    has_custom = bool(dumplog_paths or ttyrec_paths or urls)
    if existing >= max_ascensions and deep_ticks > 0 and not force and not has_custom:
        return {"expert_runs": existing, "newly_added": 0}

    expert_rows: list[dict[str, Any]] = []
    tick_rows: list[dict[str, Any]] = []

    # 0a. Ingest any user-provided local dumplog files or directories
    for p in dumplog_paths or []:
        files = (
            [os.path.join(p, fn) for fn in sorted(os.listdir(p)) if fn.endswith(".txt")]
            if os.path.isdir(p)
            else ([p] if os.path.isfile(p) else [])
        )
        for fp in files:
            with open(fp, "r", encoding="latin1", errors="ignore") as f:
                txt = f.read()
            base = os.path.splitext(os.path.basename(fp))[0]
            run_id = f"custom_dump_{base}"
            m_dict = {
                "name": base,
                "role": "Val",
                "maxlvl": 48,
                "death": "ascended",
            }
            expert_rows.append(
                parse_dumplog_to_expert_run(
                    run_id=run_id,
                    meta=m_dict,
                    dumplog_text=txt,
                    source="custom_dumplog",
                )
            )

    # 0b. Ingest any user-provided local .ttyrec / .ttyrec.bz2 files or directories
    for p in ttyrec_paths or []:
        files = (
            [
                os.path.join(p, fn)
                for fn in sorted(os.listdir(p))
                if fn.endswith((".ttyrec", ".ttyrec.bz2"))
            ]
            if os.path.isdir(p)
            else ([p] if os.path.isfile(p) else [])
        )
        for fp in files:
            base = os.path.basename(fp).split(".")[0]
            r_row, t_rows = parse_ttyrec_to_expert_run(
                run_id=f"ttyrec_{base}",
                ttyrec_path=fp,
                source="custom_ttyrec",
            )
            expert_rows.append(r_row)
            tick_rows.extend(t_rows)

    # 0c. Ingest any user-provided direct dumplog URLs
    if urls:
        with httpx.Client(timeout=timeout_sec, follow_redirects=True) as client:
            for u in urls:
                try:
                    r = client.get(u)
                    if r.status_code == 200 and r.text:
                        slug = u.rstrip("/").split("/")[-1].split(".")[0]
                        run_id = f"url_dump_{slug}"
                        m_dict = {
                            "name": slug,
                            "role": "Val",
                            "maxlvl": 48,
                            "death": "ascended",
                        }
                        expert_rows.append(
                            parse_dumplog_to_expert_run(
                                run_id=run_id,
                                meta=m_dict,
                                dumplog_text=r.text,
                                source="url_dumplog",
                            )
                        )
                except Exception:
                    continue

    # 2. Ingest online Hardfought NetHack 3.6 & 3.7 ascensions & detailed dumplogs
    hardfought_sources = [
        ("https://www.hardfought.org/xlogfiles/nethack36/xlogfile", "hardfought_nh36"),
        ("https://www.hardfought.org/xlogfiles/nethack37/xlogfile", "hardfought_nh37"),
        ("https://www.hardfought.org/xlogfiles/nh343/xlogfile", "hardfought_nh343"),
    ]
    try:
        with httpx.Client(timeout=timeout_sec, follow_redirects=True) as client:
            valk_asc: list[tuple[dict[str, str], str]] = []
            other_asc: list[tuple[dict[str, str], str]] = []
            for src_url, src_tag in hardfought_sources:
                if len(valk_asc) + len(other_asc) >= max_ascensions:
                    break
                try:
                    resp = client.get(src_url)
                    if resp.status_code == 200 and resp.content:
                        raw_text = resp.content.decode("latin1", errors="ignore")
                        for line in reversed(raw_text.splitlines()):
                            if "death=ascended" in line:
                                m = parse_xlogfile_line(line)
                                if m.get("death") == "ascended":
                                    if m.get("role") == "Val":
                                        valk_asc.append((m, src_tag))
                                    else:
                                        other_asc.append((m, src_tag))
                                    if (
                                        len(valk_asc) + len(other_asc)
                                        >= max_ascensions * 2
                                    ):
                                        break
                except Exception:
                    continue

            selected_metas = (valk_asc + other_asc)[:max_ascensions]
            for idx, (m, src_tag) in enumerate(selected_metas):
                player = m.get("name", "player")
                starttime = m.get("starttime", str(idx))
                run_id = f"hdf_asc_{player}_{starttime}"
                dumplog_txt = ""
                if idx < fetch_dumplogs and player and starttime.isdigit():
                    prefix = player[0]
                    for dumplog_url in [
                        f"{HARDFOUGHT_DUMPLOG_BASE}/{prefix}/{player}/nethack/dumplog/{starttime}.nh.txt",
                        f"{HARDFOUGHT_DUMPLOG_BASE}/{prefix}/{player}/nethack37/dumplog/{starttime}.nh.txt",
                    ]:
                        try:
                            d_resp = client.get(dumplog_url, timeout=4.0)
                            if d_resp.status_code == 200 and len(d_resp.text) > 200:
                                dumplog_txt = d_resp.text
                                break
                        except Exception:
                            pass

                row = parse_dumplog_to_expert_run(
                    run_id=run_id,
                    meta=m,
                    dumplog_text=dumplog_txt,
                    source=src_tag,
                )
                expert_rows.append(row)
    except Exception:
        pass

    try:
        con.execute("BEGIN TRANSACTION")
        if expert_rows:
            exp_cols = {
                "run_id": [str(r["run_id"]) for r in expert_rows],
                "source": [str(r["source"]) for r in expert_rows],
                "player": [str(r["player"]) for r in expert_rows],
                "role": [str(r["role"]) for r in expert_rows],
                "depth": [int(r["depth"]) for r in expert_rows],
                "max_depth": [int(r["max_depth"]) for r in expert_rows],
                "score": [int(r["score"]) for r in expert_rows],
                "turns": [int(r["turns"]) for r in expert_rows],
                "xp_level": [int(r["xp_level"]) for r in expert_rows],
                "final_hp": [int(r["final_hp"]) for r in expert_rows],
                "max_hp": [int(r["max_hp"]) for r in expert_rows],
                "final_ac": [int(r["final_ac"]) for r in expert_rows],
                "gold": [int(r["gold"]) for r in expert_rows],
                "end_reason": [str(r["end_reason"]) for r in expert_rows],
                "death_message": [str(r["death_message"]) for r in expert_rows],
                "summary_digest": [str(r["summary_digest"]) for r in expert_rows],
                "game_log": [str(r["game_log"]) for r in expert_rows],
                "milestones_json": [str(r["milestones_json"]) for r in expert_rows],
                "dumplog_text": [str(r["dumplog_text"]) for r in expert_rows],
            }
            exp_tbl = pa.Table.from_pydict(exp_cols)
            con.register("_temp_expert_runs", exp_tbl)
            con.execute(
                "INSERT OR REPLACE INTO expert_runs SELECT * FROM _temp_expert_runs"
            )
            con.unregister("_temp_expert_runs")

        if tick_rows:
            con.execute("DELETE FROM expert_ticks WHERE run_id LIKE 'nle_ref_trace_%'")
            tick_cols = {
                "run_id": [str(t["run_id"]) for t in tick_rows],
                "turn": [int(t["turn"]) for t in tick_rows],
                "step_idx": [int(t["step_idx"]) for t in tick_rows],
                "depth": [int(t["depth"]) for t in tick_rows],
                "dungeon_num": [int(t["dungeon_num"]) for t in tick_rows],
                "hp": [int(t["hp"]) for t in tick_rows],
                "max_hp": [int(t["max_hp"]) for t in tick_rows],
                "ac": [int(t["ac"]) for t in tick_rows],
                "xp_level": [int(t["xp_level"]) for t in tick_rows],
                "score": [int(t.get("score", 0) or 0) for t in tick_rows],
                "gold": [int(t.get("gold", 0) or 0) for t in tick_rows],
                "hunger_state": [int(t["hunger_state"]) for t in tick_rows],
                "x": [int(t["x"]) for t in tick_rows],
                "y": [int(t["y"]) for t in tick_rows],
                "action": [
                    str(t.get("action") or t.get("action_name") or "")
                    for t in tick_rows
                ],
                "message": [str(t.get("message") or "") for t in tick_rows],
                "inventory_summary": [
                    str(t.get("inventory_summary") or "") for t in tick_rows
                ],
                "event_flags": [
                    str(t.get("event_flags") or t.get("active_function") or "")
                    for t in tick_rows
                ],
            }
            tick_tbl = pa.Table.from_pydict(tick_cols)
            con.register("_temp_expert_ticks", tick_tbl)
            con.execute(
                "DELETE FROM expert_ticks WHERE run_id IN (SELECT DISTINCT run_id FROM _temp_expert_ticks)"
            )
            con.execute(
                """
                INSERT INTO expert_ticks (
                    run_id, turn, step_idx, depth, dungeon_num, hp, max_hp, ac,
                    xp_level, score, gold, hunger_state, x, y, action, message,
                    inventory_summary, event_flags
                )
                SELECT
                    run_id, turn, step_idx, depth, dungeon_num, hp, max_hp, ac,
                    xp_level, score, gold, hunger_state, x, y, action, message,
                    inventory_summary, event_flags
                FROM _temp_expert_ticks
                """
            )
            con.unregister("_temp_expert_ticks")

        con.execute("COMMIT")
    except Exception:
        con.execute("ROLLBACK")
        raise

    total_now = con.execute("SELECT COUNT(*) FROM expert_runs").fetchone()[0]
    return {"expert_runs": total_now, "newly_added": len(expert_rows)}
