"""Minimal, high-signal tool surface for OX Architect & Builder."""

from __future__ import annotations

import ast
import io
import json
import re
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from ox.actions import format_action_bytes
from ox.env import NetHackEnv
from ox.sandbox import _SAFE_NP, load_bundle_from_dir, validate_workspace
from ox.store import OxStore
from ox.types import EpisodeRecord, count_sloc, unpack_offsets


def _render_ascii_map(obs: Any, *, ry: int = 5, rx: int = 16) -> str:
    chars = obs.chars
    h, w = int(chars.shape[0]), int(chars.shape[1])
    y0, y1 = max(0, obs.y - ry), min(h - 1, obs.y + ry)
    x0, x1 = max(0, obs.x - rx), min(w - 1, obs.x + rx)
    rows: list[str] = []
    for yy in range(y0, y1 + 1):
        row = "".join("@" if (yy == obs.y and xx == obs.x) else chr(int(chars[yy, xx])) for xx in range(x0, x1 + 1))
        rows.append(row)
    return "\n".join(rows)


class OxTools:
    """Shared workspace + diagnostic tools (zero hardcoded strategy)."""

    def __init__(
        self,
        ws_dir: Path,
        store: OxStore,
        *,
        role: str = "val-hum-law-fem",
        smoke_steps: int = 200,
    ) -> None:
        self.ws_dir = Path(ws_dir).resolve()
        self.ws_dir.mkdir(parents=True, exist_ok=True)
        self.store = store
        self.role = role
        self.smoke_steps = int(smoke_steps)
        self.active_episodes: list[EpisodeRecord] = []
        self._last_pass_hash: str | None = None

    def _safe_path(self, rel: str) -> Path:
        clean = str(rel or "").strip()
        if not clean:
            raise ValueError("Path must be non-empty.")
        p = Path(clean)
        if p.is_absolute():
            raise ValueError("Absolute paths are forbidden.")
        resolved = (self.ws_dir / p).resolve()
        resolved.relative_to(self.ws_dir)
        return resolved

    def list_files(self) -> list[str]:
        return [
            p.relative_to(self.ws_dir).as_posix()
            for p in sorted(self.ws_dir.rglob("*.py"))
            if "__pycache__" not in p.parts and p.name != "__init__.py"
        ]

    def describe_workspace(
        self,
        *,
        focus_files: set[str] | None = None,
        inline_cap_sloc: int = 550,
        inline_cap_chars: int = 22_000,
    ) -> str:
        files = self.list_files()
        if not files:
            return "(empty workspace)"
        entries: list[tuple[str, str, int, list[str], list[str]]] = []
        defined: list[tuple[str, str]] = []
        refs: dict[str, int] = {}
        tot_sloc = 0
        tot_chars = 0
        for rel in files:
            src = (self.ws_dir / rel).read_text(encoding="utf-8")
            sloc = count_sloc(src)
            tot_sloc += sloc
            tot_chars += len(src)
            syms: list[str] = []
            edges: list[str] = []
            try:
                tree = ast.parse(src)
                for sub in ast.walk(tree):
                    if isinstance(sub, ast.Name):
                        refs[sub.id] = refs.get(sub.id, 0) + 1
                    elif isinstance(sub, ast.Attribute):
                        refs[sub.attr] = refs.get(sub.attr, 0) + 1
                for node in tree.body:
                    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        syms.append(f"{node.name}@L{node.lineno}")
                        if rel != "policy.py" and not node.name.startswith("__"):
                            defined.append((rel, node.name))
                        called = sorted(
                            {
                                s.func.id
                                for s in ast.walk(node)
                                if isinstance(s, ast.Call) and isinstance(s.func, ast.Name)
                            }
                        )
                        if called:
                            edges.append(f"{node.name}->[{','.join(called[:6])}]")
                    elif isinstance(node, ast.ClassDef):
                        ms = [m.name for m in node.body if isinstance(m, ast.FunctionDef)]
                        syms.append(f"class {node.name}({','.join(ms[:8])})")
            except SyntaxError:
                pass
            entries.append((rel, src, sloc, syms, edges))

        dead = [f"{r}:{fn}" for r, fn in defined if refs.get(fn, 0) == 0]
        out = [f"Workspace: {tot_sloc} SLOC across {len(entries)} file(s)"]
        for rel, _src, sloc, syms, edges in entries:
            warn = " [>=270 SLOC: split soon]" if sloc >= 270 else ""
            out.append(f"- `{rel}` ({sloc} SLOC){warn} | {', '.join(syms[:12])}")
            if tot_sloc > inline_cap_sloc and edges:
                out.append(f"  calls: {'; '.join(edges[:8])}")
        if dead:
            out.append(f"Unreferenced defs (0 Name/Attr refs, excl policy.py): {', '.join(dead[:20])}")

        if tot_sloc <= inline_cap_sloc and tot_chars <= inline_cap_chars:
            out.append("")
            for rel, src, _s, _sy, _e in entries:
                out.append(f"```python:{rel}\n{src.rstrip()}\n```")
        elif focus_files:
            wanted = {"policy.py", *focus_files}
            used = 0
            out.append("")
            for rel, src, _s, _sy, _e in entries:
                if rel in wanted and used + len(src) <= inline_cap_chars:
                    out.append(f"```python:{rel}\n{src.rstrip()}\n```")
                    used += len(src)
        return "\n".join(out)

    def read_file(self, path: str, start_line: int = 1, end_line: int = 600) -> str:
        try:
            tgt = self._safe_path(path)
        except ValueError as exc:
            return f"Error: {exc}"
        if not tgt.is_file():
            return f"Error: `{path}` does not exist."
        lines = tgt.read_text(encoding="utf-8").splitlines()
        s = max(1, int(start_line))
        e = min(len(lines), max(s, int(end_line)), s + 799)
        body = "\n".join(f"{i}: {lines[i - 1]}" for i in range(s, e + 1))
        if len(body) > 22_000:
            body = body[:22_000] + "\n... [capped at 22k chars]"
        return f"### {tgt.relative_to(self.ws_dir).as_posix()} ({s}-{e}/{len(lines)})\n{body}"

    def write_file(self, path: str, content: str) -> str:
        try:
            tgt = self._safe_path(path)
        except ValueError as exc:
            return f"Error: {exc}"
        tgt.parent.mkdir(parents=True, exist_ok=True)
        tgt.write_text(str(content), encoding="utf-8")
        self._last_pass_hash = None
        return f"Wrote `{tgt.relative_to(self.ws_dir).as_posix()}` ({count_sloc(content)} SLOC)."

    def edit_file(self, path: str, old_str: str, new_str: str) -> str:
        try:
            tgt = self._safe_path(path)
        except ValueError as exc:
            return f"Error: {exc}"
        if not tgt.is_file():
            return f"Error: `{path}` does not exist."
        text = tgt.read_text(encoding="utf-8")
        cnt = text.count(old_str)
        if cnt == 0:
            first = next((ln.strip() for ln in old_str.splitlines() if ln.strip()), "")
            hint = ""
            if first:
                needle = first[:28]
                hits = [i + 1 for i, ln in enumerate(text.splitlines()) if needle in ln]
                if hits:
                    hint = f" Closest line(s) matching `{needle}`: {hits[:5]}."
            return f"Error: `old_str` not found in `{path}`.{hint}"
        if cnt > 1:
            return f"Error: `old_str` matches {cnt} times in `{path}`; include more context."
        tgt.write_text(text.replace(old_str, new_str, 1), encoding="utf-8")
        self._last_pass_hash = None
        return f"Edited `{tgt.relative_to(self.ws_dir).as_posix()}`."

    def delete_file(self, path: str) -> str:
        try:
            tgt = self._safe_path(path)
        except ValueError as exc:
            return f"Error: {exc}"
        if tgt == self.ws_dir / "policy.py":
            return "Error: cannot delete `policy.py`."
        if not tgt.is_file():
            return f"Error: `{path}` does not exist."
        tgt.unlink()
        self._last_pass_hash = None
        return f"Deleted `{path}`."

    def grep_code(self, pattern: str) -> str:
        try:
            rx = re.compile(str(pattern))
        except re.error as exc:
            return f"Error: invalid regex: {exc}"
        hits: list[str] = []
        for rel in self.list_files():
            for idx, ln in enumerate((self.ws_dir / rel).read_text(encoding="utf-8").splitlines(), 1):
                if rx.search(ln):
                    hits.append(f"{rel}:{idx}: {ln.strip()}")
                    if len(hits) >= 60:
                        return "\n".join(hits) + "\n... [capped at 60 hits]"
        return "\n".join(hits) if hits else "(no matches)"

    def validate(self) -> str:
        cur_hash = load_bundle_from_dir(self.ws_dir).policy_hash
        if self._last_pass_hash is not None and cur_hash == self._last_pass_hash:
            return "Validation PASSED (ok=True, unchanged workspace)."
        res = validate_workspace(self.ws_dir, role=self.role, smoke_steps=self.smoke_steps)
        if res.ok:
            self._last_pass_hash = cur_hash
        return res.format()

    def trace_window(self, run_id: str, start_step: int = 0, end_step: int = 40) -> str:
        ep = next((e for e in self.active_episodes if e.run_id == run_id), None)
        if ep is None:
            ep = self.store.get_run(run_id)
        if ep is None:
            return f"Error: run `{run_id}` not found."
        if not ep.action_bytes or not ep.step_offsets:
            return f"Error: run `{run_id}` has no replay bytes stored."
        offsets = unpack_offsets(ep.step_offsets)
        total = max(0, len(offsets) - 1)
        s0 = max(0, int(start_step))
        s1 = min(total - 1, max(s0, int(end_step)), s0 + 59)
        env = NetHackEnv(role=self.role, max_steps=max(total + 32, 500))
        try:
            obs = env.replay_to_step(seed=ep.seed, action_bytes=ep.action_bytes, offsets=offsets, target_step=s0)
            lines = [
                f"### Trace `{ep.run_id}` (seed={ep.seed}, steps={s0}..{s1}/{total}, depth={ep.depth}, end={ep.terminal_reason})",
                f"```text\n{_render_ascii_map(obs)}\n```",
                "| step | turn | dnum:dlvl | pos | hp | hng | action | msg |",
                "| ---: | ---: | --- | --- | --- | ---: | --- | --- |",
            ]
            for st in range(s0, s1 + 1):
                b0 = offsets[st]
                b1 = offsets[st + 1] if st + 1 < len(offsets) else len(ep.action_bytes)
                raw = ep.action_bytes[b0:b1]
                obs, done, _info = env.step(raw)
                msg = str(obs.message).replace("|", "/")[:80]
                lines.append(
                    f"| {st} | {obs.turn} | {obs.dungeon_num}:{obs.dlevel} | {obs.y},{obs.x} | "
                    f"{obs.hp}/{obs.max_hp} | {obs.hunger_state} | {format_action_bytes(raw)} | {msg} |"
                )
                if done:
                    break
            return "\n".join(lines)[:12_000]
        finally:
            env.close()

    def python_slice(self, code: str) -> str:
        """Read-only python analytics snippet over `runs` (list of summary dicts)."""
        try:
            tree = ast.parse(str(code))
        except SyntaxError as exc:
            return f"Error: SyntaxError: {exc}"
        for node in ast.walk(tree):
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                return "Error: imports are disabled inside python_slice (use Counter, defaultdict, statistics, np, json, re)."
            if isinstance(node, ast.Attribute) and node.attr.startswith("__") and node.attr.endswith("__"):
                return f"Error: access to dunder attribute `{node.attr}` is forbidden inside python_slice."
            if isinstance(node, ast.Name) and node.id in (
                "getattr",
                "setattr",
                "delattr",
                "eval",
                "exec",
                "compile",
                "open",
                "__import__",
            ):
                return f"Error: `{node.id}` is forbidden inside python_slice."
        buf = io.StringIO()
        ns: dict[str, Any] = {
            "__builtins__": {
                "len": len,
                "sum": sum,
                "min": min,
                "max": max,
                "sorted": sorted,
                "list": list,
                "dict": dict,
                "set": set,
                "tuple": tuple,
                "float": float,
                "int": int,
                "str": str,
                "bool": bool,
                "enumerate": enumerate,
                "zip": zip,
                "range": range,
                "abs": abs,
                "round": round,
                "any": any,
                "all": all,
                "print": lambda *a, **k: print(*a, file=buf, **k),
            },
            "runs": [e.to_summary_dict() for e in self.active_episodes],
            "Counter": Counter,
            "defaultdict": defaultdict,
            "statistics": statistics,
            "np": _SAFE_NP,
            "json": json,
            "re": re,
            "result": None,
        }
        try:
            exec(compile(tree, "<slice>", "exec"), ns)
        except Exception as exc:
            return f"Error: {type(exc).__name__}: {exc}"
        out = buf.getvalue().strip()
        if not out and ns["result"] is not None:
            out = repr(ns["result"])
        return (out or "(no output)")[:10_000]

    def dispatch(self, name: str, args: dict[str, Any]) -> str:
        if name == "list_files":
            return "\n".join(self.list_files()) or "(empty)"
        if name == "read_file":
            s_raw = args.get("start_line")
            e_raw = args.get("end_line")
            p_raw = args.get("path")
            return self.read_file(
                "" if p_raw is None else str(p_raw),
                1 if s_raw is None else int(s_raw),
                600 if e_raw is None else int(e_raw),
            )
        if name == "write_file":
            p_raw = args.get("path")
            c_raw = args.get("content")
            return self.write_file(
                "" if p_raw is None else str(p_raw),
                "" if c_raw is None else str(c_raw),
            )
        if name == "edit_file":
            p_raw = args.get("path")
            o_raw = args.get("old_str")
            n_raw = args.get("new_str")
            return self.edit_file(
                "" if p_raw is None else str(p_raw),
                "" if o_raw is None else str(o_raw),
                "" if n_raw is None else str(n_raw),
            )
        if name == "delete_file":
            p_raw = args.get("path")
            return self.delete_file("" if p_raw is None else str(p_raw))
        if name == "grep_code":
            pat = args.get("pattern")
            return self.grep_code("" if pat is None else str(pat))
        if name == "validate_workspace":
            return self.validate()
        if name == "trace_window":
            r_raw = args.get("run_id")
            s_raw = args.get("start_step")
            e_raw = args.get("end_step")
            return self.trace_window(
                "" if r_raw is None else str(r_raw),
                0 if s_raw is None else int(s_raw),
                40 if e_raw is None else int(e_raw),
            )
        if name == "python_slice":
            c_raw = args.get("code")
            return self.python_slice("" if c_raw is None else str(c_raw))
        if name == "query_sql":
            s_raw = args.get("sql")
            return self.store.query_sql("" if s_raw is None else str(s_raw))
        return f"Error: unknown tool `{name}`."
