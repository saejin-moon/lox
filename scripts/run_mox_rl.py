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


def _parse_int_tuple(raw: str) -> tuple[int, ...]:
    parts = [p.strip() for p in str(raw).split(",") if p.strip()]
    return tuple(int(p) for p in parts)


def _parse_axes(raw: str) -> tuple[str, ...]:
    valid = {"shaping", "advantage", "loss"}
    parts = [p.strip().lower() for p in str(raw).split(",") if p.strip()]
    out = tuple(p for p in parts if p in valid)
    if not out:
        raise ValueError(f"Invalid --axes '{raw}'; expected comma-separated subset of {sorted(valid)}.")
    return out


def main(argv: list[str] | None = None) -> int:
    load_dotenv()
    p = argparse.ArgumentParser(description="Run MOX Milestone 5 evolutionary pure-JAX PPO on Craftax.")
    p.add_argument("--db-path", default="data/mox_rl.duckdb")
    p.add_argument("--env", default="Craftax-Classic-Symbolic-v1")
    p.add_argument("--generations", type=int, default=12)
    p.add_argument("--num-envs", type=int, default=1024)
    p.add_argument("--rollout-len", type=int, default=64)
    p.add_argument("--num-updates", type=int, default=160)
    p.add_argument("--update-epochs", type=int, default=4)
    p.add_argument("--num-minibatches", type=int, default=8)
    p.add_argument("--hidden-dim", type=int, default=512)
    p.add_argument("--shared-trunks", action="store_true")
    p.add_argument("--activation", default="tanh", choices=("tanh", "relu", "silu"))
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--gae-lambda", type=float, default=0.95)
    p.add_argument("--ent-coef", type=float, default=0.01)
    p.add_argument("--vf-coef", type=float, default=0.5)
    p.add_argument("--clip-eps", type=float, default=0.2)
    p.add_argument("--shaping-coef", type=float, default=0.25)
    p.add_argument("--shaping-anneal", default="cosine", choices=("none", "linear", "cosine"))
    p.add_argument("--rnd-coef", type=float, default=0.0)
    p.add_argument("--rnd-dim", type=int, default=64)
    p.add_argument("--eval-envs", type=int, default=256)
    p.add_argument("--eval-max-steps", type=int, default=2000)
    p.add_argument("--train-seeds", default="42,43")
    p.add_argument("--axes", default="shaping,shaping,advantage,loss")
    p.add_argument("--provider", default="openrouter")
    p.add_argument("--model", default="deepseek/deepseek-v4.1-flash-1214")
    p.add_argument("--reasoning-effort", default="low")
    p.add_argument("--reasoning-timeout", type=float, default=75.0)
    p.add_argument("--max-tokens", type=int, default=32768)
    p.add_argument("--resume", action="store_true")
    args = p.parse_args(argv)

    train_seeds = _parse_int_tuple(args.train_seeds)
    axes = _parse_axes(args.axes)
    cfg = PPOConfig(
        env_name=str(args.env),
        num_envs=int(args.num_envs),
        rollout_len=int(args.rollout_len),
        num_updates=int(args.num_updates),
        update_epochs=int(args.update_epochs),
        num_minibatches=int(args.num_minibatches),
        hidden_dim=int(args.hidden_dim),
        separate_trunks=not bool(args.shared_trunks),
        activation=str(args.activation),
        lr=float(args.lr),
        gamma=float(args.gamma),
        gae_lambda=float(args.gae_lambda),
        clip_eps=float(args.clip_eps),
        vf_coef=float(args.vf_coef),
        ent_coef=float(args.ent_coef),
        shaping_coef=float(args.shaping_coef),
        shaping_anneal=str(args.shaping_anneal),
        rnd_coef=float(args.rnd_coef),
        rnd_dim=int(args.rnd_dim),
        eval_envs=int(args.eval_envs),
        eval_max_steps=int(args.eval_max_steps),
        seed=train_seeds[0] if train_seeds else 42,
    )
    usage = MoxUsage()
    gen_box = {"g": 0}
    llm_cfg = MoxLLMConfig(
        provider=str(args.provider),
        model=str(args.model),
        reasoning_effort=str(args.reasoning_effort).strip() or None,
        max_tokens=int(args.max_tokens),
        reasoning_timeout_secs=float(args.reasoning_timeout),
    )
    eng = MoxRLEngine(
        db_path=str(args.db_path),
        ppo_cfg=cfg,
        llm=None,
        usage=usage,
        axes=axes,
        train_seeds=train_seeds,
        resume=bool(args.resume),
    )
    eng.llm = llm_cfg.make_caller(usage=usage, call_logger=eng.log_llm_call, gen_getter=lambda: gen_box["g"])
    steps_per_seed = cfg.num_envs * cfg.rollout_len * cfg.num_updates
    obs_dim_est = eng._ensure_obs_dim()
    obs_buf_gb = (cfg.num_envs * cfg.rollout_len * obs_dim_est * 4) / 1e9
    if obs_buf_gb >= 3.0:
        print(
            f"[MOX-RL WARN] rollout obs_b is ~{obs_buf_gb:.2f} GB float32 "
            f"(peak ~{obs_buf_gb * 2:.1f} GB w/ scan/grad copies) — risk of OOM on 12 GiB VRAM!"
        )
    print(
        f"[MOX-RL boot] env={cfg.env_name} obs_dim={obs_dim_est} gens={args.generations} start={eng.start_gen} "
        f"envs={cfg.num_envs} rollout={cfg.rollout_len} updates={cfg.num_updates} "
        f"hidden={cfg.hidden_dim}({'sep' if cfg.separate_trunks else 'shared'}) "
        f"seeds={train_seeds} steps/seed={steps_per_seed:,} axes={axes} "
        f"shaping_coef={cfg.shaping_coef}({cfg.shaping_anneal}) rnd_coef={cfg.rnd_coef}"
    )
    for g in range(eng.start_gen, int(args.generations) + 1):
        gen_box["g"] = g
        rec = eng.run_generation(g)
        r = rec.result
        if r is None:
            print(f"[MOX-RL g{g:02d}] {rec.axis:9s} status={rec.status:7s} prom=False ${rec.cost_usd:.4f} | {rec.notes}")
            continue
        n_ach = len(r.achievement_rates)
        rnd_s = f" rnd={r.mean_rnd_bonus:.3f}" if cfg.rnd_coef > 0.0 else ""
        print(
            f"[MOX-RL g{g:02d}] {rec.axis:9s} prom={str(rec.promoted):5s} "
            f"ach={r.mean_achievements:.2f}±{r.ach_se:.2f}/{n_ach}(max={r.max_achievements}) "
            f"ret={r.mean_return:+.2f} surv={r.survival_rate:.0%} len={r.mean_length:.0f} "
            f"ent={r.last_entropy:.2f} vf={r.last_vf_loss:.3f} shap={r.mean_shaping_abs:.3f}|{r.shaping_clip_frac:.0%}{rnd_s} "
            f"sps={r.steps_per_sec:,.0f} {r.elapsed_secs:.1f}s ${rec.cost_usd:.4f} | top=[{r.top_achievements_str()}]"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
