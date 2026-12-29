"""Implementer & Architect tool surface for OX v2 (includes live Snapshot Counterfactual REPL)."""

from __future__ import annotations

import ast
import io
import json
import re
import statistics
import threading
import traceback
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from ox.actions import format_action_bytes
from ox.diagnoser import aggregate_skill_stats
from ox.env import NetHackEnv
from ox.pool import EvalPool
from ox.sandbox import (
    _SAFE_NP,
    compile_policy,
    load_bundle_from_dir,
    validate_workspace,
)
from ox.store import OxStore
from ox.types import (
    EpisodeRecord,
    SnapshotRecord,
    VectorScore,
    count_sloc,
    unpack_offsets,
)

_ENV_LOCK = threading.Lock()
_POOL_LOCK = threading.Lock()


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
    """Shared workspace, diagnostic, snapshot REPL, and witness-gated knowledge tools."""

    def __init__(
        self,
        ws_dir: Path,
        store: OxStore,
        *,
        role: str = "val-hum-law-fem",
        smoke_steps: int = 200,
        generation: int = 0,
        eval_pool: EvalPool | None = None,
        dev_seeds: list[int] | None = None,
        dev_max_steps: int = 3_000,
    ) -> None:
        self.ws_dir = Path(ws_dir).resolve()
        self.ws_dir.mkdir(parents=True, exist_ok=True)
        self.store = store
        self.role = role
        self.smoke_steps = int(smoke_steps)
        self.generation = int(generation)
        self.eval_pool = eval_pool
        self.dev_seeds = list(dev_seeds) if dev_seeds else [200_000 + int(generation) * 1_000 + i for i in range(16)]
        self.dev_max_steps = int(dev_max_steps)
        self.active_episodes: list[EpisodeRecord] = []
        self.active_snapshots: dict[str, SnapshotRecord] = {}
        self._last_pass_hash: str | None = None
        self.last_eval_cache: dict[str, tuple[list[EpisodeRecord], VectorScore]] = {}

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
        out: list[str] = []
        for p in sorted(self.ws_dir.rglob("*.py")):
            if "__pycache__" in p.parts or p.name == "__init__.py":
                continue
            out.append(p.relative_to(self.ws_dir).as_posix())
        if (self.ws_dir / "params.json").is_file():
            out.append("params.json")
        return out

    def describe_workspace(
        self,
        *,
        focus_files: set[str] | None = None,
        inline_cap_sloc: int = 950,
        inline_cap_chars: int = 38_000,
    ) -> str:
        files = [f for f in self.list_files() if f.endswith(".py")]
        if not files:
            return "(empty workspace)"
        entries: list[tuple[str, str, int, list[str], list[str]]] = []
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
                for node in tree.body:
                    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        syms.append(f"{node.name}@L{node.lineno}")
                    elif isinstance(node, ast.ClassDef):
                        ms = [m.name for m in node.body if isinstance(m, ast.FunctionDef)]
                        syms.append(f"class {node.name}({','.join(ms[:8])})")
                        called = sorted(
                            {
                                s.func.id
                                for s in ast.walk(node)
                                if isinstance(s, ast.Call) and isinstance(s.func, ast.Name)
                            }
                        )
                        if called:
                            edges.append(f"{node.name}->[{','.join(called[:6])}]")
            except SyntaxError:
                pass
            entries.append((rel, src, sloc, syms, edges))

        out = [f"Workspace: {tot_sloc} SLOC across {len(entries)} file(s)"]
        for rel, _src, sloc, syms, edges in entries:
            warn = " [>=310 SLOC: split soon]" if sloc >= 310 else ""
            out.append(f"- `{rel}` ({sloc} SLOC){warn} | {', '.join(syms[:12])}")
            if tot_sloc > inline_cap_sloc and edges:
                out.append(f"  calls: {'; '.join(edges[:6])}")

        p_path = self.ws_dir / "params.json"
        if p_path.is_file():
            out.append(f"- `params.json`: {p_path.read_text(encoding='utf-8').strip()[:600]}")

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
        with _ENV_LOCK:
            res = validate_workspace(self.ws_dir, role=self.role, smoke_steps=self.smoke_steps)
        if res.ok:
            self._last_pass_hash = cur_hash
        return res.format()

    def _resolve_snapshot(self, snap_id: str) -> SnapshotRecord | None:
        s = self.active_snapshots.get(snap_id)
        if s is not None:
            return s
        return self.store.get_snapshot(snap_id)

    def list_snapshots(self) -> str:
        snaps = list(self.active_snapshots.values()) or self.store.list_snapshots(limit=16)
        if not snaps:
            return "(no snapshots available yet)"
        lines = ["snap_id | reason | seed | step | dnum:dlvl | depth | hp | hng"]
        for s in snaps[:20]:
            lines.append(
                f"{s.snap_id} | {s.reason} | {s.seed} | {s.step} | {s.dnum}:{s.dlevel} | {s.depth:.0f} | {s.hp_frac:.0%} | {s.hunger_state}"
            )
        return "\n".join(lines)

    def branch_from_snapshot(self, snap_id: str, steps: int = 35) -> str:
        """Live counterfactual REPL: runs current workspace policy directly from `snap_id` (~50ms)."""
        snap = self._resolve_snapshot(snap_id)
        if snap is None:
            return f"Error: snapshot `{snap_id}` not found."
        if not snap.action_bytes or not snap.step_offsets:
            return f"Error: snapshot `{snap_id}` has no replay bytes."
        bundle = load_bundle_from_dir(self.ws_dir)
        try:
            runner = compile_policy(bundle)
        except Exception as exc:
            return f"Error compiling workspace policy: {type(exc).__name__}: {exc}"

        offsets = unpack_offsets(snap.step_offsets)
        n_steps = max(1, min(60, int(steps)))
        with _ENV_LOCK:
            env = NetHackEnv(role=self.role, max_steps=max(snap.step + n_steps + 32, 500))
            try:
                obs = env.replay_to_step(
                    seed=snap.seed, action_bytes=snap.action_bytes, offsets=offsets, target_step=snap.step
                )
                lines = [
                    f"### Counterfactual `{snap.snap_id}` ({snap.reason}, seed={snap.seed}, start_step={snap.step}, hp={obs.hp}/{obs.max_hp}, hng={obs.hunger_state})",
                    f"```text\n{_render_ascii_map(obs)}\n```",
                    "| +step | turn | dnum:dlvl | pos | hp | hng | action | delta | msg |",
                    "| ---: | ---: | --- | --- | --- | ---: | --- | --- | --- |",
                ]
                end_note = "running"
                for i in range(1, n_steps + 1):
                    try:
                        act = runner.step(obs)
                    except Exception as exc:
                        tb_last = [ln.strip() for ln in traceback.format_exc().splitlines() if ln.strip()][-2:]
                        lines.append(f"EXCEPTION at +{i}: {type(exc).__name__}: {exc} ({' | '.join(tb_last)})")
                        end_note = "exception"
                        break
                    obs, done, info = env.step(act)
                    msg = str(obs.message).replace("|", "/")[:64]
                    lines.append(
                        f"| +{i} | {obs.turn} | {obs.dungeon_num}:{obs.dlevel} | {obs.y},{obs.x} | "
                        f"{obs.hp}/{obs.max_hp} | {obs.hunger_state} | {info.get('action_name')} | "
                        f"{obs.delta.to_compact()} | {msg} |"
                    )
                    if done:
                        end_note = f"done({info.get('death_cause') or 'stop'})"
                        break
                lines.append(f"\nOutcome: {end_note} | skills={runner.skill_stats_dict()} | osc={runner.osc_count}")
                return "\n".join(lines)[:12_000]
            finally:
                env.close()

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
        with _ENV_LOCK:
            env = NetHackEnv(role=self.role, max_steps=max(total + 32, 500))
            try:
                obs = env.replay_to_step(seed=ep.seed, action_bytes=ep.action_bytes, offsets=offsets, target_step=s0)
                lines = [
                    f"### Trace `{ep.run_id}` (seed={ep.seed}, steps={s0}..{s1}/{total}, depth={ep.depth}, end={ep.terminal_reason})",
                    f"```text\n{_render_ascii_map(obs)}\n```",
                    "| step | turn | dnum:dlvl | pos | hp | hng | action | delta | msg |",
                    "| ---: | ---: | --- | --- | --- | ---: | --- | --- | --- |",
                ]
                for st in range(s0, s1 + 1):
                    b0 = offsets[st]
                    b1 = offsets[st + 1] if st + 1 < len(offsets) else len(ep.action_bytes)
                    raw = ep.action_bytes[b0:b1]
                    obs, done, _info = env.step(raw)
                    msg = str(obs.message).replace("|", "/")[:68]
                    lines.append(
                        f"| {st} | {obs.turn} | {obs.dungeon_num}:{obs.dlevel} | {obs.y},{obs.x} | "
                        f"{obs.hp}/{obs.max_hp} | {obs.hunger_state} | {format_action_bytes(raw)} | "
                        f"{obs.delta.to_compact()} | {msg} |"
                    )
                    if done:
                        break
                return "\n".join(lines)[:12_000]
            finally:
                env.close()

    def python_slice(self, code: str) -> str:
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
                "getattr", "setattr", "delattr", "eval", "exec", "compile", "open", "__import__",
            ):
                return f"Error: `{node.id}` is forbidden inside python_slice."
        buf = io.StringIO()
        ns: dict[str, Any] = {
            "__builtins__": {
                "len": len, "sum": sum, "min": min, "max": max, "sorted": sorted,
                "list": list, "dict": dict, "set": set, "tuple": tuple,
                "float": float, "int": int, "str": str, "bool": bool,
                "enumerate": enumerate, "zip": zip, "range": range,
                "abs": abs, "round": round, "any": any, "all": all,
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

    def record_fact(self, text: str, evidence_run_id: str, evidence_step: int) -> str:
        _ok, msg = self.store.record_fact(
            text=text,
            evidence_run_id=evidence_run_id,
            evidence_step=evidence_step,
            created_gen=self.generation,
        )
        return msg

    def _render_tail_from_ep(self, ep: EpisodeRecord, *, tail: int = 10) -> str:
        if not ep.action_bytes or not ep.step_offsets or ep.steps <= 0:
            return ""
        offsets = unpack_offsets(ep.step_offsets)
        total = max(0, len(offsets) - 1)
        if total <= 0:
            return ""
        s1 = total - 1
        s0 = max(0, s1 - (tail - 1))
        with _ENV_LOCK:
            env = NetHackEnv(role=self.role, max_steps=max(total + 32, 500))
            try:
                obs = env.replay_to_step(seed=ep.seed, action_bytes=ep.action_bytes, offsets=offsets, target_step=s0)
                lines = [
                    f"#### Tail `{ep.run_id}` (seed={ep.seed}, depth={ep.depth:.0f}, steps={ep.steps}, end={ep.terminal_reason}, cause={str((ep.end_state or {}).get('death_cause') or '-')})",
                    "| step | turn | d:l | pos | hp | hng | action | delta | msg |",
                    "| ---: | ---: | --- | --- | --- | ---: | --- | --- | --- |",
                ]
                for st in range(s0, s1 + 1):
                    b0 = offsets[st]
                    b1 = offsets[st + 1] if st + 1 < len(offsets) else len(ep.action_bytes)
                    raw = ep.action_bytes[b0:b1]
                    obs, done, _info = env.step(raw)
                    msg = str(obs.message).replace("|", "/")[:56]
                    lines.append(
                        f"| {st} | {obs.turn} | {obs.dungeon_num}:{obs.dlevel} | {obs.y},{obs.x} | "
                        f"{obs.hp}/{obs.max_hp} | {obs.hunger_state} | {format_action_bytes(raw)} | "
                        f"{obs.delta.to_compact()} | {msg} |"
                    )
                    if done:
                        break
                return "\n".join(lines)[:2_600]
            finally:
                env.close()

    def eval_dev(self, n: int = 16, max_steps: int | None = None) -> str:
        """Validates and evaluates the current workspace on `n` real dev seeds (~1-2s) with failure tails."""
        with _ENV_LOCK:
            v_res = validate_workspace(self.ws_dir, role=self.role, smoke_steps=self.smoke_steps)
        if not v_res.ok:
            return v_res.format()

        bundle = load_bundle_from_dir(self.ws_dir)
        self._last_pass_hash = bundle.policy_hash
        use_n = max(4, min(len(self.dev_seeds), int(n)))
        seeds = self.dev_seeds[:use_n]
        ms = int(max_steps) if max_steps is not None else self.dev_max_steps

        if self.eval_pool is not None:
            with _POOL_LOCK:
                eps, _snaps = self.eval_pool.evaluate(
                    bundle,
                    seeds,
                    cohort_id=f"ie_g{self.generation}_{bundle.policy_hash[:6]}",
                    generation=self.generation,
                    store_replay=True,
                    max_steps=ms,
                    capture_snapshots=False,
                )
        else:
            tmp_pool = EvalPool(workers=1, role=self.role, max_steps=ms)
            try:
                eps, _snaps = tmp_pool.evaluate(
                    bundle,
                    seeds,
                    cohort_id=f"ie_g{self.generation}_{bundle.policy_hash[:6]}",
                    generation=self.generation,
                    store_replay=True,
                    max_steps=ms,
                    capture_snapshots=False,
                )
            finally:
                tmp_pool.close()

        vec = VectorScore.from_episodes(eps, total_sloc=bundle.total_sloc)
        self.last_eval_cache[bundle.policy_hash] = (eps, vec)
        self.active_episodes = eps

        act_agg: Counter[str] = Counter()
        dc_agg: Counter[str] = Counter()
        for e in eps:
            act_agg.update(e.action_hist or {})
            dc = str((e.end_state or {}).get("death_cause") or e.terminal_reason)
            dc_agg[dc] += 1
        tot_act = sum(act_agg.values()) or 1
        top_acts = ", ".join(f"{k}:{v / tot_act:.0%}" for k, v in act_agg.most_common(10))
        top_dc = ", ".join(f"{k}:{v}" for k, v in dc_agg.most_common(5))
        sk_agg = aggregate_skill_stats(eps)
        tot_sk = sum(s.activations for s in sk_agg.values()) or 1
        sk_lines = [
            f"{nm}:{s.activations / tot_sk:.0%}(mv={s.pos_moves / max(1, s.activations):.0%},zt={s.zero_turn_stalls / max(1, s.activations):.0%},osc={s.oscillations})"
            for nm, s in sorted(sk_agg.items(), key=lambda kv: -kv[1].activations)[:6]
        ]

        out = [
            f"### `eval_dev` `{bundle.policy_hash[:8]}` (n={len(eps)}, max_steps={ms}, {vec.total_sloc} SLOC)",
            f"depth={vec.mean_depth:.2f} (p90={vec.p90_depth:.1f}, max={max(e.depth for e in eps):.0f}) | "
            f"xp={vec.mean_xp:.2f} | score={vec.mean_score:.0f} | br={vec.mean_dungeons:.2f} | "
            f"stall={vec.stall_rate:.1%} | osc={vec.osc_rate:.3f} | exc={vec.exception_rate:.1%}",
            f"Actions: {top_acts}",
            f"Options: {', '.join(sk_lines)}" if sk_lines else "Options: (none)",
            f"End causes: {top_dc}",
        ]
        excs = [e for e in eps if e.terminal_reason == "exception"]
        if excs:
            out.append(f"Exception sample: {excs[0].exception_msg[:260]}")
        stalls = [e for e in eps if e.terminal_reason == "zero_turn_stall"]
        if stalls:
            t_s = self._render_tail_from_ep(stalls[0], tail=10)
            if t_s:
                out.append(t_s)
        deaths = sorted(
            [e for e in eps if e.terminal_reason == "death"],
            key=lambda e: (float(e.depth), int(e.steps)),
        )
        if deaths:
            t_d = self._render_tail_from_ep(deaths[0], tail=10)
            if t_d:
                out.append(t_d)
        return "\n".join(out)[:10_000]

    def dispatch(self, name: str, args: dict[str, Any]) -> str:
        if name == "list_files":
            return "\n".join(self.list_files()) or "(empty)"
        if name == "read_file":
            s_raw, e_raw, p_raw = args.get("start_line"), args.get("end_line"), args.get("path")
            return self.read_file(
                "" if p_raw is None else str(p_raw),
                1 if s_raw is None else int(s_raw),
                600 if e_raw is None else int(e_raw),
            )
        if name == "write_file":
            p_raw, c_raw = args.get("path"), args.get("content")
            return self.write_file("" if p_raw is None else str(p_raw), "" if c_raw is None else str(c_raw))
        if name == "edit_file":
            p_raw, o_raw, n_raw = args.get("path"), args.get("old_str"), args.get("new_str")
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
        if name == "eval_dev":
            n_raw, ms_raw = args.get("n"), args.get("max_steps")
            return self.eval_dev(
                16 if n_raw is None else int(n_raw),
                None if ms_raw is None else int(ms_raw),
            )
        if name == "list_snapshots":
            return self.list_snapshots()
        if name == "branch_from_snapshot":
            sid_raw, st_raw = args.get("snap_id"), args.get("steps")
            return self.branch_from_snapshot(
                "" if sid_raw is None else str(sid_raw),
                35 if st_raw is None else int(st_raw),
            )
        if name == "trace_window":
            r_raw, s_raw, e_raw = args.get("run_id"), args.get("start_step"), args.get("end_step")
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
        if name == "record_fact":
            t_raw, r_raw, st_raw = args.get("text"), args.get("evidence_run_id"), args.get("evidence_step")
            return self.record_fact(
                "" if t_raw is None else str(t_raw),
                "" if r_raw is None else str(r_raw),
                0 if st_raw is None else int(st_raw),
            )
        return f"Error: unknown tool `{name}`."
