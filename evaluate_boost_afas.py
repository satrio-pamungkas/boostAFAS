"""CLI benchmark comparing any existing SEM-FASTGym model with and without BoostAFASPolicy."""

from __future__ import annotations

import argparse
import dataclasses
import json
from pathlib import Path

from boost_afas import BoostAFASPolicy, run_verified_episode
from sem_fastgym.agent import algorithms, artifacts
from sem_fastgym.agent.env_factory import EnvFactory
from sem_fastgym.agent.evaluation import compute_metrics, enumerate_starts, evaluate_model


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate an existing RL checkpoint with BoostAFASPolicy.")
    parser.add_argument("--run-dir", required=True, help="Path to trained run folder")
    parser.add_argument("--split", default="val", choices=["train", "val"], help="Dataset split")
    parser.add_argument("--cap", type=int, default=50, help="Maximum microscope steps per episode")
    parser.add_argument("--max-per-grid", type=int, default=20, help="Starts per volume (0 = exhaustive)")
    parser.add_argument("--seed", type=int, default=0, help="Random seed")
    parser.add_argument("--out", default="", help="Optional path to save JSON metrics")
    args = parser.parse_args()

    max_per_grid = None if args.max_per_grid == 0 else args.max_per_grid

    base_loaded = artifacts.load_run(args.run_dir)
    cfg = base_loaded.config.with_overrides(max_episode_steps=args.cap)
    loaded = dataclasses.replace(base_loaded, config=cfg)

    env = EnvFactory.from_loaded_run(loaded).make_eval_env(args.split)
    model = algorithms.load_model(
        loaded.config.algorithm, str(loaded.model_path), device=loaded.config.device
    )

    _, base_metrics = evaluate_model(
        model, env, deterministic=True, max_per_grid=max_per_grid, seed=args.seed
    )

    policy = BoostAFASPolicy(model, max_steps=args.cap)
    starts = enumerate_starts(env, max_per_grid=max_per_grid, seed=args.seed)
    ver_episodes = [run_verified_episode(policy, env, gid, st) for gid, st in starts]
    ver_metrics = compute_metrics(ver_episodes, getattr(env.unwrapped, "action_set", None))

    print(f"\nRun: {args.run_dir} | Split: {args.split} | Step Cap: {args.cap} | Episodes: {len(starts)}")
    print(f"{'Controller':<26} | {'Success':<8} | {'WrongStop':<9} | {'Truncated':<9} | {'MeanDist':<8} | {'MeanSteps'}")
    print("-" * 82)
    for label, m in [("Baseline PPO", base_metrics), ("BoostAFASPolicy", ver_metrics)]:
        steps_mean = m["successful_steps_mean"] or 0.0
        print(
            f"{label:<26} | {m['success']['rate']*100:>6.1f}% | "
            f"{m['wrong_stop']['rate']*100:>7.1f}% | {m['truncated']['rate']*100:>7.1f}% | "
            f"{m['final_distance']['mean']:>8.2f} | {steps_mean:>8.1f}"
        )

    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(
            json.dumps({"baseline": base_metrics, "verified": ver_metrics}, indent=2),
            encoding="utf-8",
        )
        print(f"Saved metrics JSON -> {out_path}")


if __name__ == "__main__":
    main()
