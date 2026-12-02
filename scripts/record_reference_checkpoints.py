#!/usr/bin/env python3
"""
One-Time Replayable Reference Bank CLI (`scripts/record_reference_checkpoints.py`).

Populates verified `source="reference"` rows into DuckDB `frontier_checkpoints`:
- Path A (`--mode callable`): Runs any Python callable (`--policy mod:fn`) OR saved LOX
  workspace directory (`--policy-dir path/to/ws`) directly inside `NetHackHarness`.
- Path B (`--mode dataset`): Imports serialized JSON/JSONL recordings (`seed`,
  `action_bytes_b64`, `step_idx`, `byte_offset`, `options_fingerprint`, `expected_primary`),
  validating every payload via `adapter.verify_replayable()` and cleanly rejecting
  observation-only `.ttyrec` streams or option-drifted payloads.
"""

from __future__ import annotations

import argparse
import base64
import importlib
import json
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from lox.core.checkpoints import CheckpointPayload, compress_blob
from lox.db.schema import DEFAULT_DB_PATH
from lox.engine.frontier_store import FrontierCheckpointStore
from lox.engine.reference_recorder import ReferenceBankBuilder
from lox.env.nethack.adapter import NetHackCheckpointAdapter
from lox.lang.bundle import load_skills_dir
from lox.lang.compiler import compile_policy_package
from lox.ui.console import ui


def _parse_seed_spec(spec: str) -> list[int]:
    raw = str(spec or "").strip()
    if not raw:
        return [1, 2, 3]
    out: list[int] = []
    for part in raw.split(","):
        tok = part.strip()
        if not tok:
            continue
        if ".." in tok:
            lo_s, hi_s = tok.split("..", 1)
            lo_i, hi_i = int(lo_s), int(hi_s)
            out.extend(range(lo_i, hi_i + 1))
        else:
            out.append(int(tok))
    return out


def _load_callable(spec: str) -> Callable[[Any], Any]:
    if ":" not in spec:
        raise ValueError(
            f"--policy must use 'module.path:callable' format, got {spec!r}"
        )
    mod_name, attr_name = spec.split(":", 1)
    mod = importlib.import_module(mod_name)
    obj = getattr(mod, attr_name)
    if callable(obj):
        return obj
    raise TypeError(f"{spec!r} is not callable.")


def _load_policy_dir_callable(ws_dir: Path) -> Callable[[Any], Any]:
    pol_path = ws_dir / "policy.py"
    if not pol_path.is_file():
        raise FileNotFoundError(f"No policy.py found in {ws_dir}")
    pol_code = pol_path.read_text(encoding="utf-8")
    sk_dir = ws_dir / "skills"
    skills = load_skills_dir(sk_dir) if sk_dir.is_dir() else {}
    compiled = compile_policy_package(pol_code, "", skills=skills)

    # Fresh runner per episode (reset when step_count == 0)
    state_box: dict[str, Any] = {"runner": compiled.create_runner()}

    def _step(st: Any) -> Any:
        if int(getattr(st, "step_count", 0) or 0) == 0:
            state_box["runner"] = compiled.create_runner()
        act, _fn = state_box["runner"].next_action(st)
        return act

    return _step


def _iter_dataset_records(
    path: Path, env_id: str
) -> list[tuple[str, CheckpointPayload, float | None]]:
    files = [path] if path.is_file() else sorted(path.rglob("*"))
    out: list[tuple[str, CheckpointPayload, float | None]] = []
    for f in files:
        if not f.is_file():
            continue
        # Observation-only ttyrec files lack deterministic seeds/keypresses: emit an
        # unreplayable sentinel so `ingest_verified_dataset` rejects and counts them cleanly.
        if f.suffix in (".ttyrec", ".ttyrec2", ".bz2"):
            out.append(
                (
                    f.name,
                    CheckpointPayload(
                        kind="byte_prefix",
                        env_id=env_id,
                        options_fingerprint="unreplayable_ttyrec",
                        seed=None,
                        step_idx=0,
                        byte_offset=0,
                        blob=b"",
                    ),
                    None,
                )
            )
            continue
        if f.suffix not in (".json", ".jsonl"):
            continue
        raw_lines = (
            [f.read_text(encoding="utf-8")]
            if f.suffix == ".json"
            else f.read_text(encoding="utf-8").splitlines()
        )
        for idx, line in enumerate(raw_lines):
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            items = item if isinstance(item, list) else [item]
            for j, rec in enumerate(items):
                if not isinstance(rec, dict):
                    continue
                rid = str(rec.get("source_run_id") or f"{f.stem}_{idx}_{j}")
                raw_b64 = str(rec.get("action_bytes_b64") or "")
                raw_bytes = base64.b64decode(raw_b64) if raw_b64 else b""
                blob = (
                    base64.b64decode(str(rec["blob_b64"]))
                    if rec.get("blob_b64")
                    else compress_blob(raw_bytes)
                )
                seed_raw = rec.get("seed")
                seed_val = int(seed_raw) if seed_raw is not None else None
                step_idx = int(
                    rec.get("step_idx") if rec.get("step_idx") is not None else 0
                )
                bo_raw = rec.get("byte_offset")
                byte_off = int(bo_raw) if bo_raw is not None else len(raw_bytes)
                wu_raw = rec.get("warmup_byte_offsets") or []
                wu_tup = (
                    tuple(int(x) for x in wu_raw) if isinstance(wu_raw, list) else ()
                )
                exp_raw = rec.get("expected_primary")
                exp_pm = float(exp_raw) if exp_raw is not None else None
                payload = CheckpointPayload(
                    kind=str(rec.get("kind") or "byte_prefix"),  # type: ignore[arg-type]
                    env_id=str(rec.get("env_id") or env_id),
                    options_fingerprint=str(rec.get("options_fingerprint") or ""),
                    seed=seed_val,
                    step_idx=step_idx,
                    byte_offset=byte_off,
                    blob=blob,
                    warmup_byte_offsets=wu_tup,
                )
                out.append((rid, payload, exp_pm))
    return out


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Record or import verified replayable reference frontier checkpoints."
    )
    p.add_argument("--db-path", default=DEFAULT_DB_PATH)
    p.add_argument("--env", default="nethack:val-hum-law-fem")
    p.add_argument("--mode", choices=("callable", "dataset"), required=True)
    p.add_argument(
        "--policy", default=None, help="Callable spec 'module:attr' (mode=callable)."
    )
    p.add_argument(
        "--policy-dir", default=None, help="LOX workspace dir (mode=callable)."
    )
    p.add_argument(
        "--path", default=None, help="Dataset file or directory (mode=dataset)."
    )
    p.add_argument("--source-label", default="reference_bot")
    p.add_argument(
        "--seeds", default="1..16", help="Seed range/list, e.g. '1..64' or '1,2,3'."
    )
    p.add_argument("--max-steps", type=int, default=30_000)
    p.add_argument("--stride-steps", type=int, default=250)
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    role = (
        args.env.split(":", 1)[1]
        if str(args.env).startswith("nethack:")
        else "val-hum-law-fem"
    )
    adapter = NetHackCheckpointAdapter(role=role, max_steps=int(args.max_steps))
    store = FrontierCheckpointStore(db_path=args.db_path)
    builder = ReferenceBankBuilder()

    if args.mode == "callable":
        if args.policy_dir:
            policy_fn = _load_policy_dir_callable(Path(args.policy_dir).resolve())
        elif args.policy:
            policy_fn = _load_callable(str(args.policy))
        else:
            ui.error("mode=callable requires --policy or --policy-dir")
            return 2
        seeds = _parse_seed_spec(args.seeds)
        n = builder.record_from_callable(
            reference_policy_fn=policy_fn,
            source_label=str(args.source_label),
            adapter=adapter,
            harness_factory=lambda: adapter.make_harness(max_steps=int(args.max_steps)),
            store=store,
            seeds=seeds,
            max_steps=int(args.max_steps),
            stride_steps=int(args.stride_steps),
        )
        ui.info(f"Recorded {n} verified reference checkpoints into {args.db_path}")
        return 0

    if not args.path:
        ui.error("mode=dataset requires --path")
        return 2
    records = _iter_dataset_records(Path(args.path).resolve(), adapter.env_id)
    accepted, rejected = builder.ingest_verified_dataset(
        records=records,
        source_label=str(args.source_label),
        adapter=adapter,
        store=store,
    )
    ui.info(
        f"Dataset import complete: accepted={accepted}, rejected={rejected} ({args.db_path})"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
