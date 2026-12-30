"""CLI runner for MOX Milestone 5 (Pure-JAX GPU PPO + LLM-evolved RL hooks)."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dotenv import load_dotenv

from mox.rl.loop import MoxRLEngine
from mox.rl.ppo import PPOConfig
from mox.synth import MoxLLMConfig, MoxUsage


def main(argv: list[str] | None = None) -> int:
    load_dotenv()
    p = argparse.ArgumentParser(description="Run MOX Milestone 5 evolutionary pure-JAX PPO on Craftax.")
    p.add_argument("--db-path", default="data/mox_rl.duckdb")
    p.add_argument("--env", default="Craftax-Classic-Symbolic-v1")
    p.add_argument("--generations", type=int, default=8)
    p.add_argument("--num-envs", type=int, default=256)
    p.add_argument("--rollout-len", type=int, default=64)
    p.add_argument("--num-updates", type=int, default=80)
    p.add_argument("--eval-envs", type=int, default=128)
    p.add_argument("--eval-max-steps", type=int, default=1000)
    p.add_argument("--shaping-coef", type=float, default=0.10)
    p.add_argument("--provider", default="openrouter")
    p.add_argument("--model", default="deepseek/deepseek-v4.1-flash-1214")
    p.add_argument("--reasoning-effort", default="medium")
    p.add_argument("--max-tokens", type=int, default=32768)
    args = p.parse_args(argv)

    cfg = PPOConfig(
        env_name=str(args.env),
        num_envs=int(args.num_envs),
        rollout_len=int(args.rollout_len),
        num_updates=int(args.num_updates),
        shaping_coef=float(args.shaping_coef),
        eval_envs=int(args.eval_envs),
        eval_max_steps=int(args.eval_max_steps),
    )
    usage = MoxUsage()
    gen_box = {"g": 0}
    llm_cfg = MoxLLMConfig(
        provider=str(args.provider),
        model=str(args.model),
        reasoning_effort=str(args.reasoning_effort).strip() or None,
        max_tokens=int(args.max_tokens),
        reasoning_timeout_secs=90.0,
    )
    eng = MoxRLEngine(db_path=str(args.db_path), ppo_cfg=cfg, llm=None, usage=usage)
    eng.llm = llm_cfg.make_caller(usage=usage, call_logger=eng.log_llm_call, gen_getter=lambda: gen_box["g"])
    print(
        f"[MOX-RL boot] env={cfg.env_name} gens={args.generations} envs={cfg.num_envs} "
        f"rollout={cfg.rollout_len} updates={cfg.num_updates} total_steps={cfg.num_envs*cfg.rollout_len*cfg.num_updates:,}"
    )
    for g in range(0, int(args.generations) + 1):
        gen_box["g"] = g
        rec = eng.run_generation(g)
        r = rec.result
        print(
            f"[MOX-RL g{g:02d}] {rec.axis:9s} prom={str(rec.promoted):5s} "
            f"ach={r.mean_achievements:.2f}(max={r.max_achievements}) ret={r.mean_return:+.2f} "
            f"sps={r.steps_per_sec:,.0f} {r.elapsed_secs:.1f}s ${rec.cost_usd:.4f} | top=[{r.top_achievements_str()}]"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
