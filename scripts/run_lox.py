#!/usr/bin/env python3
"""
LOX CLI Entrypoint — 2.5-Role Synthesis + Parallel Tempering + Sequential E-Value Gate.

Usage example:
  uv run python scripts/run_lox.py \
    --provider openrouter \
    --model z-ai/glm-5.3-flash:nitro \
    --workers 8 \
    --generations 25
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from dotenv import load_dotenv

from lox.author.llm_client import (
    probe_openai_compat_models,
    resolve_chat_completions_url,
)
from lox.author.roles import (
    ExecutionAuditor,
    LLMConfig,
    ProactiveStrategist,
)
from lox.db.run_store import RunStore
from lox.db.schema import DEFAULT_DB_PATH, connect_db
from lox.engine.archive import TemperingArchive
from lox.engine.evalue_gate import PolicySnapshot
from lox.engine.frontier_store import FrontierCheckpointStore
from lox.engine.orchestrator import (
    Orchestrator,
    OrchestratorConfig,
    materialize_policy,
)
from lox.engine.phase2_contracts import DEFAULT_MAX_POLICY_SLOC
from lox.env.nethack.adapter import NetHackCheckpointAdapter
from lox.lang.bundle import load_skills_dir
from lox.lang.starter import build_clean_option_a_starter
from lox.runner.pool import PersistentEvalPool
from lox.ui.console import ui


def _load_policy_from_dir(src_dir: Path) -> PolicySnapshot | None:
    pol_file = src_dir / "policy.py"
    if not pol_file.is_file():
        return None
    pol_code = pol_file.read_text(encoding="utf-8")
    if not pol_code.strip():
        return None
    sk_dir = src_dir / "skills"
    skills = load_skills_dir(sk_dir) if sk_dir.is_dir() else {}
    return PolicySnapshot(policy_code=pol_code, skills=skills)


def _resolve_start_gen(
    db_path: str, explicit_start_gen: int | None, fresh_archive: bool
) -> int:
    """Auto-resumes at `MAX(completed gen) + 1` unless `--start-gen` or `--fresh-archive` is set."""
    if explicit_start_gen is not None:
        return int(explicit_start_gen)
    if fresh_archive or not os.path.exists(db_path):
        return 1
    con = connect_db(db_path, read_only=True)
    try:
        tables = {str(r[0]) for r in con.execute("SHOW TABLES").fetchall()}
        for g_tbl in ("generations", "v2_generations"):
            if g_tbl in tables:
                row = con.execute(
                    f"SELECT MAX(gen_idx) FROM {g_tbl} WHERE COALESCE(inner_exit_reason, '') NOT LIKE 'ABORTED:%'"
                ).fetchone()
                if row is not None and row[0] is not None:
                    return int(row[0]) + 1
        for a_tbl in ("archive", "v2_archive"):
            if a_tbl in tables:
                row_a = con.execute(f"SELECT MAX(generation) FROM {a_tbl}").fetchone()
                if row_a is not None and row_a[0] is not None and int(row_a[0]) > 0:
                    return int(row_a[0]) + 1
        return 1
    finally:
        con.close()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run LOX synthesis campaign.")
    p.add_argument("--db-path", default=DEFAULT_DB_PATH, help="DuckDB path.")
    p.add_argument(
        "--workspace-dir",
        default="data/workspace",
        help="Active policy workspace directory.",
    )
    p.add_argument(
        "--seed-workspace",
        default=None,
        help="Optional existing policy directory (e.g. g186 snapshot) to seed cold_trunk.",
    )
    p.add_argument(
        "--fresh-archive",
        action="store_true",
        help="Ignore existing archive rows and seed fresh from workspace/starter.",
    )
    p.add_argument(
        "--provider",
        default="openrouter",
        help="Primary LLM provider (openrouter, openai, gemini, polystrata, openai_compat).",
    )
    p.add_argument(
        "--model",
        default="z-ai/glm-5.3-flash:nitro",
        help="Primary LLM model (used by Diagnostician-Coder and default for others).",
    )
    p.add_argument(
        "--strategist-provider",
        default=None,
        help="Optional provider override for ProactiveStrategist (e.g. openrouter while Coder runs polystrata).",
    )
    p.add_argument(
        "--strategist-model",
        default=None,
        help="Optional override model for ProactiveStrategist.",
    )
    p.add_argument(
        "--strategist-base-url",
        default=None,
        help="Optional base URL override for ProactiveStrategist.",
    )
    p.add_argument(
        "--strategist-api-key",
        default=None,
        help="Optional API key override for ProactiveStrategist.",
    )
    p.add_argument(
        "--auditor-provider",
        default=None,
        help="Optional provider override for ExecutionAuditor.",
    )
    p.add_argument(
        "--auditor-model",
        default=None,
        help="Optional override model for ExecutionAuditor.",
    )
    p.add_argument(
        "--auditor-base-url",
        default=None,
        help="Optional base URL override for ExecutionAuditor.",
    )
    p.add_argument(
        "--auditor-api-key",
        default=None,
        help="Optional API key override for ExecutionAuditor.",
    )
    p.add_argument("--api-key", default=None, help="Explicit API key override.")
    p.add_argument("--base-url", default=None, help="Optional custom OpenAI base URL.")
    p.add_argument(
        "--reasoning-effort",
        default="medium",
        help="Reasoning effort (none/low/medium/high).",
    )
    p.add_argument(
        "--max-tokens",
        type=int,
        default=8192,
        help="Max completion tokens (including reasoning) per Builder/Coder turn.",
    )
    p.add_argument(
        "--strategist-reasoning-effort",
        default=None,
        help="Optional reasoning effort override for ProactiveStrategist (none/low/medium/high/xhigh).",
    )
    p.add_argument(
        "--strategist-max-tokens",
        type=int,
        default=None,
        help="Optional max completion tokens override for ProactiveStrategist (e.g. 16384).",
    )
    p.add_argument(
        "--strategist-turns",
        type=int,
        default=8,
        help="Max turns per generation for ProactiveStrategist.",
    )
    p.add_argument(
        "--enable-llm-auditor",
        action="store_true",
        help="Enable optional LLM ExecutionAuditor calls (default: mechanical-only verification).",
    )
    p.add_argument(
        "--auditor-max-tokens",
        type=int,
        default=4096,
        help="Max completion tokens for ExecutionAuditor (when enabled).",
    )
    p.add_argument("--routing", default="", help="OpenRouter routing suffix.")
    p.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) // 2))
    p.add_argument("--role", default="val-hum-law-fem", help="NetHack role string.")
    p.add_argument(
        "--start-gen",
        type=int,
        default=None,
        help="Starting generation index (default: auto-resume from last completed generation + 1).",
    )
    p.add_argument("--generations", type=int, default=20, help="Number of generations.")
    p.add_argument("--max-inner-iters", type=int, default=6)
    p.add_argument("--coder-turns", type=int, default=14)
    p.add_argument("--plateau-patience", type=int, default=3)
    p.add_argument("--base-seeds", type=int, default=64)
    p.add_argument("--dev-seeds", type=int, default=64)
    p.add_argument(
        "--max-steps",
        type=int,
        default=10_000,
        help="Base episode step budget at Dlvl 1.",
    )
    p.add_argument(
        "--steps-per-dlvl",
        type=int,
        default=2_500,
        help="Extra steps unlocked per additional depth or dungeon branch reached (0 disables adaptive budget).",
    )
    p.add_argument(
        "--hard-max-steps",
        type=int,
        default=100_000,
        help="Maximum adaptive step budget cap per episode.",
    )
    p.add_argument(
        "--evalue-gate-method",
        default="gs_t",
        choices=["gs_t", "ons", "permissive"],
        help="Outer promotion test: 'gs_t', 'ons', or fast non-catastrophic 'permissive'.",
    )
    p.add_argument("--evalue-batch-size", type=int, default=16)
    p.add_argument(
        "--evalue-max-n",
        type=int,
        default=None,
        help="Max outer-gate paired seeds (defaults to 48 for permissive, 512 for gs_t/ons).",
    )
    p.add_argument("--evalue-midcheck-n", type=int, default=128)
    p.add_argument("--evalue-alpha", type=float, default=0.10)
    p.add_argument("--evalue-beta", type=float, default=0.10)
    p.add_argument(
        "--no-evalue-tiebreaker",
        action="store_true",
        help="Disable bounded branch/XP/score tiebreaking on equal-depth pairs.",
    )
    p.add_argument(
        "--evalue-scale-r",
        type=float,
        default=None,
        help="Optional fixed E-value payoff scale R (only used when --evalue-gate-method ons).",
    )
    p.add_argument(
        "--purify-interval",
        type=int,
        default=5,
        help="Trigger PURIFY after this many capability promotions.",
    )
    p.add_argument("--hot-stall-threshold", type=int, default=2)
    p.add_argument(
        "--max-cost-usd",
        type=float,
        default=None,
        help="Optional cumulative campaign USD cost cap.",
    )
    p.add_argument(
        "--max-wall-hours",
        type=float,
        default=None,
        help="Optional cumulative campaign wall-clock limit in hours.",
    )
    p.add_argument(
        "--async-frozen-benchmark",
        action="store_true",
        help="Run frozen benchmark asynchronously in a background thread.",
    )
    p.add_argument(
        "--regression-floor",
        action="store_true",
        help="Enable append-only locked scenario/checkpoint regression floor (off by default to avoid blocking depth breakthroughs on prompt_torture edge cases).",
    )
    p.add_argument(
        "--no-regression-floor",
        action="store_true",
        help="Deprecated compat flag (regression floor is already disabled by default unless --regression-floor is passed).",
    )
    p.add_argument(
        "--max-policy-sloc",
        type=int,
        default=DEFAULT_MAX_POLICY_SLOC,
        help="Per-file SLOC cap for policy.py once workspace exceeds modularity threshold.",
    )
    return p.parse_args(argv)


def build_role_llm_configs(
    args: argparse.Namespace,
) -> tuple[LLMConfig, LLMConfig, LLMConfig]:
    """Builds `(coder_cfg, strategist_cfg, auditor_cfg)` with optional per-role overrides."""
    coder_cfg = LLMConfig(
        provider=args.provider,
        model=args.model,
        api_key=args.api_key,
        base_url=args.base_url,
        max_tokens=max(1024, int(args.max_tokens)),
        reasoning_effort=args.reasoning_effort,
        routing=args.routing,
    )
    strat_prov = args.strategist_provider or args.provider
    # Only inherit --base-url / --api-key when Strategist shares the primary provider;
    # otherwise let the Strategist provider resolve its own default endpoint and env key.
    strat_same_prov = (
        str(strat_prov).strip().lower() == str(args.provider).strip().lower()
    )
    strat_cfg = LLMConfig(
        provider=strat_prov,
        model=args.strategist_model or args.model,
        api_key=(
            args.strategist_api_key
            if args.strategist_api_key is not None
            else (args.api_key if strat_same_prov else None)
        ),
        base_url=(
            args.strategist_base_url
            if args.strategist_base_url is not None
            else (args.base_url if strat_same_prov else None)
        ),
        max_tokens=max(
            1024,
            int(
                args.strategist_max_tokens
                if args.strategist_max_tokens is not None
                else args.max_tokens
            ),
        ),
        reasoning_effort=(
            args.strategist_reasoning_effort
            if args.strategist_reasoning_effort is not None
            else args.reasoning_effort
        ),
        routing=args.routing
        if strat_same_prov or str(strat_prov).lower() == "openrouter"
        else "",
    )
    aud_prov = args.auditor_provider or args.provider
    aud_same_prov = str(aud_prov).strip().lower() == str(args.provider).strip().lower()
    aud_cfg = LLMConfig(
        provider=aud_prov,
        model=args.auditor_model or args.model,
        api_key=(
            args.auditor_api_key
            if args.auditor_api_key is not None
            else (args.api_key if aud_same_prov else None)
        ),
        base_url=(
            args.auditor_base_url
            if args.auditor_base_url is not None
            else (args.base_url if aud_same_prov else None)
        ),
        max_tokens=max(1024, int(args.auditor_max_tokens)),
        reasoning_effort="low" if args.reasoning_effort != "none" else "none",
        routing=args.routing
        if aud_same_prov or str(aud_prov).lower() == "openrouter"
        else "",
    )
    return coder_cfg, strat_cfg, aud_cfg


def _probe_local_endpoints(configs: tuple[LLMConfig, ...]) -> None:
    """Checks `/v1/models` once per unique local/OpenAI-compat endpoint for early startup diagnostics."""
    seen: set[tuple[str, str]] = set()
    for cfg in configs:
        prov = str(cfg.provider or "").strip().lower()
        url = resolve_chat_completions_url(prov, cfg.base_url)
        if prov not in ("polystrata", "local", "openai_compat") and not (
            "127.0.0.1" in url or "localhost" in url or "::1" in url
        ):
            continue
        key = (url, cfg.model)
        if key in seen:
            continue
        seen.add(key)
        models = probe_openai_compat_models(prov, cfg.base_url, cfg.api_key)
        if models:
            ui.info(f"[lox llm probe] {prov} -> {url} (loaded models={models[:5]})")
            if cfg.model not in models:
                ui.warn(
                    f"[lox llm probe] Requested model '{cfg.model}' not in {prov} /models list: {models}"
                )


def main(argv: list[str] | None = None) -> int:
    load_dotenv()
    args = parse_args(argv)

    workspace_dir = Path(args.workspace_dir).resolve()
    seed_snap: PolicySnapshot | None = None
    if args.seed_workspace:
        seed_snap = _load_policy_from_dir(Path(args.seed_workspace).resolve())
        if seed_snap is None:
            ui.error(
                f"Could not load policy.py from --seed-workspace={args.seed_workspace}"
            )
            return 2
    if seed_snap is None:
        seed_snap = _load_policy_from_dir(workspace_dir)
    if seed_snap is None:
        pol_code, sk_dict = build_clean_option_a_starter()
        seed_snap = PolicySnapshot(policy_code=pol_code, skills=sk_dict)
        materialize_policy(seed_snap, workspace_dir)

    run_store = RunStore(db_path=args.db_path)
    archive = TemperingArchive(
        initial_policy=seed_snap,
        db_path=args.db_path,
        load_existing=not bool(args.fresh_archive),
    )
    materialize_policy(archive.cold_trunk.to_snapshot(), workspace_dir)

    coder_cfg, strat_cfg, aud_cfg = build_role_llm_configs(args)
    _probe_local_endpoints((coder_cfg, strat_cfg, aud_cfg))

    eff_evalue_max_n = (
        int(args.evalue_max_n)
        if args.evalue_max_n is not None
        else (48 if args.evalue_gate_method == "permissive" else 512)
    )
    cfg = OrchestratorConfig(
        max_inner_iters=int(args.max_inner_iters),
        coder_max_turns_per_step=int(args.coder_turns),
        plateau_patience=int(args.plateau_patience),
        base_seeds_n=int(args.base_seeds),
        dev_seeds_n=int(args.dev_seeds),
        max_steps=int(args.max_steps),
        steps_per_dlvl=max(0, int(args.steps_per_dlvl)),
        hard_max_steps=max(int(args.max_steps), int(args.hard_max_steps)),
        evalue_gate_method=args.evalue_gate_method,
        evalue_alpha=float(args.evalue_alpha),
        evalue_beta=float(args.evalue_beta),
        evalue_batch_size=int(args.evalue_batch_size),
        evalue_max_n=eff_evalue_max_n,
        evalue_midcheck_n=int(args.evalue_midcheck_n)
        if int(args.evalue_midcheck_n) > 0
        else None,
        evalue_use_tiebreaker=not bool(args.no_evalue_tiebreaker),
        evalue_scale_r=args.evalue_scale_r,
        purify_interval=int(args.purify_interval),
        hot_stall_threshold=int(args.hot_stall_threshold),
        role=str(args.role),
        max_policy_sloc=int(args.max_policy_sloc),
        enable_regression_floor=bool(args.regression_floor)
        and not bool(args.no_regression_floor),
        async_frozen_benchmark=bool(args.async_frozen_benchmark),
        enable_llm_auditor=bool(args.enable_llm_auditor),
        max_cost_usd=args.max_cost_usd,
        max_wall_hours=args.max_wall_hours,
    )

    start_gen = _resolve_start_gen(
        args.db_path, args.start_gen, bool(args.fresh_archive)
    )
    ui.header("LOX Autonomous Policy Synthesis Campaign")
    ui.phase(
        "BOOT",
        f"start_gen={start_gen} gens={int(args.generations)} role={args.role} "
        f"workers={int(args.workers)} max_steps={int(args.max_steps)}+{int(args.steps_per_dlvl)}/dlvl "
        f"(cap {max(int(args.max_steps), int(args.hard_max_steps))})",
        ui.BRIGHT_CYAN,
    )
    ui.detail(
        f"coder={coder_cfg.provider}:{coder_cfg.model} │ "
        f"strategist={strat_cfg.provider}:{strat_cfg.model} │ "
        f"auditor={aud_cfg.provider}:{aud_cfg.model}",
        branch="├─",
    )
    ui.detail(
        f"cold_trunk={archive.cold_trunk.policy_hash[:10]} (primary={archive.cold_trunk.primary_metric:.3f}, loc={archive.cold_trunk.total_loc}) │ "
        f"gate={cfg.evalue_gate_method or ('ons' if cfg.evalue_scale_r is not None else 'gs_t')} "
        f"(alpha={cfg.evalue_alpha}, max_n={cfg.evalue_max_n}, bench={cfg.benchmark_seeds_n})",
        branch="└─",
    )

    eval_pool = PersistentEvalPool(
        workers=max(1, int(args.workers)),
        role=str(args.role),
        max_steps=int(args.max_steps),
        steps_per_dlvl=max(0, int(args.steps_per_dlvl)),
        hard_max_steps=max(int(args.max_steps), int(args.hard_max_steps)),
    )
    frontier_store = FrontierCheckpointStore(db_path=args.db_path)
    ckpt_adapter = NetHackCheckpointAdapter(
        role=str(args.role),
        max_steps=max(int(args.max_steps), int(args.hard_max_steps)),
    )
    try:
        orch = Orchestrator(
            archive=archive,
            run_store=run_store,
            eval_pool=eval_pool,
            strategist=ProactiveStrategist(
                strat_cfg.make_caller(),
                max_turns=max(2, int(args.strategist_turns)),
            ),
            auditor=ExecutionAuditor(aud_cfg.make_caller()),
            coder_llm_fn=coder_cfg.make_caller(),
            workspace_dir=workspace_dir,
            config=cfg,
            frontier_store=frontier_store,
            checkpoint_adapter=ckpt_adapter,
        )
        summaries = orch.run_campaign(
            start_gen=start_gen,
            num_generations=int(args.generations),
        )
        promoted_cnt = sum(1 for s in summaries if s.promoted)
        ui.info(
            f"[lox campaign complete] gens={len(summaries)} promoted={promoted_cnt} "
            f"cold_trunk={archive.cold_trunk.policy_hash[:10]} "
            f"primary={archive.cold_trunk.primary_metric:.3f} "
            f"loc={archive.cold_trunk.total_loc}"
        )
    finally:
        eval_pool.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
