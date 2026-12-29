"""CLI entrypoint for OX v2 (`python -m ox.cli` / `scripts/run_ox.py`)."""

from __future__ import annotations

import argparse
import os
import sys

from dotenv import load_dotenv

from ox.archive import ParetoArchive
from ox.llm import ModelConfig, UsageStats
from ox.loop import OxConfig, OxEngine
from ox.pool import EvalPool
from ox.sandbox import STARTER_POLICY
from ox.store import DEFAULT_DB_PATH, OxStore
from ox.types import PolicyBundle


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run OX v2 autonomous synthesis campaign.")
    p.add_argument("--db-path", default=DEFAULT_DB_PATH)
    p.add_argument("--workspace-dir", default="data/ox_workspace")
    p.add_argument("--role", default="val-hum-law-fem")
    p.add_argument("--generations", type=int, default=30)
    p.add_argument("--start-gen", type=int, default=None)
    p.add_argument("--fresh", action="store_true")
    p.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) // 2))
    p.add_argument("--max-steps", type=int, default=10_000)
    p.add_argument("--dev-max-steps", type=int, default=3_000)
    p.add_argument("--dev-seeds", type=int, default=24)
    p.add_argument("--gate-mode", choices=("llm", "strict"), default="llm")
    p.add_argument("--judge-n", type=int, default=64)
    p.add_argument("--screen-n", type=int, default=32)
    p.add_argument("--confirm-n", type=int, default=192)
    p.add_argument("--bench-seeds", type=int, default=128)
    p.add_argument("--alpha", type=float, default=0.10)
    p.add_argument("--fan-out", type=int, default=2)
    p.add_argument("--architect-turns", type=int, default=2)
    p.add_argument("--builder-turns", type=int, default=10)
    p.add_argument("--rebuild-turns", type=int, default=16)
    p.add_argument("--rebuild-patience", type=int, default=4)
    p.add_argument("--rebuild-margin", type=float, default=0.15)
    p.add_argument("--tune-evals", type=int, default=12)
    p.add_argument("--tune-interval", type=int, default=6)
    p.add_argument("--tune-min-depth", type=float, default=2.0)
    p.add_argument("--distill-interval", type=int, default=6)
    p.add_argument("--distill-sloc", type=int, default=850)

    # Implementer (default) model
    p.add_argument("--provider", default="openrouter")
    p.add_argument("--model", default="deepseek/deepseek-v4.1-flash-1214")
    p.add_argument("--base-url", default=None)
    p.add_argument("--api-key", default=None)
    p.add_argument("--reasoning-effort", default="medium")
    p.add_argument("--reasoning-max-tokens", type=int, default=131072)
    p.add_argument("--max-tokens", type=int, default=262144)

    # Optional Architect overrides
    p.add_argument("--architect-provider", default=None)
    p.add_argument("--architect-model", default=None)
    p.add_argument("--architect-base-url", default=None)
    p.add_argument("--architect-api-key", default=None)
    p.add_argument("--architect-reasoning-effort", default="high")
    p.add_argument("--architect-reasoning-max-tokens", type=int, default=131072)
    p.add_argument("--architect-max-tokens", type=int, default=262144)
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    load_dotenv()
    args = parse_args(argv)

    cfg = OxConfig(
        workspace_dir=str(args.workspace_dir),
        db_path=str(args.db_path),
        role=str(args.role),
        workers=max(1, int(args.workers)),
        max_steps=int(args.max_steps),
        dev_max_steps=int(args.dev_max_steps),
        dev_seeds_n=int(args.dev_seeds),
        gate_mode=str(args.gate_mode),
        judge_n=int(args.judge_n),
        screen_n=int(args.screen_n),
        confirm_n=int(args.confirm_n),
        bench_seeds_n=int(args.bench_seeds),
        alpha=float(args.alpha),
        fan_out=max(1, int(args.fan_out)),
        architect_turns=int(args.architect_turns),
        builder_turns=int(args.builder_turns),
        rebuild_turns=int(args.rebuild_turns),
        rebuild_patience=max(0, int(args.rebuild_patience)),
        rebuild_margin=float(args.rebuild_margin),
        tune_evals=max(0, int(args.tune_evals)),
        tune_interval=max(0, int(args.tune_interval)),
        tune_min_depth=float(args.tune_min_depth),
        distill_interval=int(args.distill_interval),
        distill_sloc_trigger=int(args.distill_sloc),
    )

    store = OxStore(db_path=cfg.db_path)
    archive = ParetoArchive(
        store,
        PolicyBundle(policy_code=STARTER_POLICY),
        load_existing=not bool(args.fresh),
    )
    usage = UsageStats() if bool(args.fresh) else UsageStats.from_dict(store.load_last_usage())
    b_rmax = int(args.reasoning_max_tokens)
    a_rmax = int(args.architect_reasoning_max_tokens)
    builder_cfg = ModelConfig(
        provider=str(args.provider),
        model=str(args.model),
        base_url=args.base_url,
        api_key=args.api_key,
        max_tokens=int(args.max_tokens),
        reasoning_effort=str(args.reasoning_effort),
        reasoning_max_tokens=b_rmax if b_rmax > 0 else None,
    )
    arch_prov = args.architect_provider or args.provider
    same_prov = arch_prov.strip().lower() == str(args.provider).strip().lower()
    architect_cfg = ModelConfig(
        provider=str(arch_prov),
        model=str(args.architect_model or args.model),
        base_url=args.architect_base_url if args.architect_base_url is not None else (args.base_url if same_prov else None),
        api_key=args.architect_api_key if args.architect_api_key is not None else (args.api_key if same_prov else None),
        max_tokens=int(args.architect_max_tokens),
        reasoning_effort=str(args.architect_reasoning_effort),
        reasoning_max_tokens=a_rmax if a_rmax > 0 else None,
    )

    start_gen = int(args.start_gen) if args.start_gen is not None else (1 if args.fresh else store.next_gen_idx())
    gen_box = {"g": start_gen}
    pool = EvalPool(workers=cfg.workers, role=cfg.role, max_steps=cfg.max_steps)
    try:
        engine = OxEngine(
            cfg=cfg,
            store=store,
            archive=archive,
            pool=pool,
            architect_llm=architect_cfg.make_caller(
                usage, call_logger=store.log_llm_call, gen_getter=lambda: gen_box["g"]
            ),
            builder_llm=builder_cfg.make_caller(
                usage, call_logger=store.log_llm_call, gen_getter=lambda: gen_box["g"]
            ),
            usage=usage,
        )
        # Keep gen_box synced with engine.current_gen for thread-safe llm_calls logging.
        orig_run_gen = engine.run_generation

        def _tracked_run_gen(g: int) -> object:
            gen_box["g"] = int(g)
            return orig_run_gen(g)

        engine.run_generation = _tracked_run_gen  # type: ignore[method-assign]
        print(
            f"[OX v3 boot] start_gen={start_gen} gens={args.generations} gate={cfg.gate_mode} judge_n={cfg.judge_n} "
            f"K={cfg.fan_out} rebuild_pat={cfg.rebuild_patience} dev_max={cfg.dev_max_steps} "
            f"tune={cfg.tune_evals}(>=d{cfg.tune_min_depth:.1f}) rmax={builder_cfg.reasoning_max_tokens}/{architect_cfg.reasoning_max_tokens} "
            f"builder={builder_cfg.provider}:{builder_cfg.model} "
            f"architect={architect_cfg.provider}:{architect_cfg.model} "
            f"workers={cfg.workers} screen={cfg.screen_n} confirm={cfg.confirm_n}"
        )
        engine.run_campaign(start_gen=start_gen, generations=int(args.generations))
    finally:
        pool.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
