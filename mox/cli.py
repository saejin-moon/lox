"""CLI entrypoint for MOX (`python -m mox.cli` / `scripts/run_mox.py`)."""

from __future__ import annotations

import argparse
import sys

from dotenv import load_dotenv

from mox.bank import DEFAULT_MOX_DB, MoxLibrary
from mox.env import CraftaxClassicAdapter
from mox.loop import MoxConfig, MoxEngine
from mox.synth import MoxLLMConfig, MoxUsage


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run MOX Causal World-Model & Planner synthesis on Craftax.")
    p.add_argument("--db-path", default=DEFAULT_MOX_DB)
    p.add_argument("--env", default="Craftax-Classic-Symbolic-v1")
    p.add_argument("--generations", type=int, default=12)
    p.add_argument("--start-gen", type=int, default=1)
    p.add_argument("--collect-envs", type=int, default=64)
    p.add_argument("--collect-steps", type=int, default=200)
    p.add_argument("--eval-envs", type=int, default=32)
    p.add_argument("--eval-max-steps", type=int, default=500)
    p.add_argument("--horizon", type=int, default=2)
    p.add_argument("--beam", type=int, default=6)
    p.add_argument("--experts-per-gen", type=int, default=4)
    p.add_argument("--macros-per-gen", type=int, default=1)
    p.add_argument("--provider", default="openrouter")
    p.add_argument("--model", default="deepseek/deepseek-v4.1-flash-1214")
    p.add_argument("--base-url", default=None)
    p.add_argument("--api-key", default=None)
    p.add_argument("--reasoning-effort", default="low")
    p.add_argument("--reasoning-max-tokens", type=int, default=32768)
    p.add_argument("--max-tokens", type=int, default=32768)
    p.add_argument("--use-critic", action="store_true", default=True)
    p.add_argument("--no-critic", action="store_false", dest="use_critic")
    p.add_argument("--critic-steps", type=int, default=250)
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    load_dotenv()
    args = parse_args(argv)
    cfg = MoxConfig(
        db_path=str(args.db_path),
        env_name=str(args.env),
        collect_envs=int(args.collect_envs),
        collect_steps=int(args.collect_steps),
        eval_envs=int(args.eval_envs),
        eval_max_steps=int(args.eval_max_steps),
        planner_horizon=int(args.horizon),
        planner_beam=int(args.beam),
        experts_per_gen=int(args.experts_per_gen),
        macros_per_gen=int(args.macros_per_gen),
        use_critic=bool(args.use_critic),
        critic_steps=int(args.critic_steps),
    )
    adapter = CraftaxClassicAdapter(env_name=cfg.env_name)
    library = MoxLibrary(db_path=cfg.db_path)
    usage = MoxUsage()
    gen_box = {"g": int(args.start_gen)}
    llm_cfg = MoxLLMConfig(
        provider=str(args.provider),
        model=str(args.model),
        base_url=args.base_url,
        api_key=args.api_key,
        max_tokens=int(args.max_tokens),
        reasoning_effort=str(args.reasoning_effort).strip() or None,
        reasoning_max_tokens=int(args.reasoning_max_tokens),
    )
    caller = llm_cfg.make_caller(usage=usage, call_logger=library.log_llm_call, gen_getter=lambda: gen_box["g"])
    engine = MoxEngine(cfg=cfg, adapter=adapter, library=library, llm=caller, usage=usage)
    print(
        f"[MOX boot] env={cfg.env_name} gens={args.generations} collect={cfg.collect_envs}x{cfg.collect_steps} "
        f"eval={cfg.eval_envs}x{cfg.eval_max_steps} H={cfg.planner_horizon} B={cfg.planner_beam} "
        f"model={llm_cfg.provider}:{llm_cfg.model}"
    )
    for g in range(int(args.start_gen), int(args.start_gen) + int(args.generations)):
        gen_box["g"] = g
        res = engine.run_generation(g)
        print(
            f"[MOX g{g:02d}] exp={res.n_experts} mac={res.n_macros} "
            f"surp={res.mean_surprise:.3f} ach={res.mean_achievements:.2f}(max={res.max_achievements}) "
            f"ret={res.mean_return:.2f} {res.elapsed_secs:.1f}s ${res.cost_usd:.4f} | "
            f"exp+={res.accepted_experts} mac+={res.accepted_macros}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
