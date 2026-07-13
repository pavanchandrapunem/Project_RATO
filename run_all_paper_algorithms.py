#!/usr/bin/env python3
"""Train all no-GNN schemes required for the paper's Figs. 6 and 7."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PKG = Path(__file__).resolve().parent
ROOT = PKG.parent
for path in (str(ROOT), str(PKG)):
    if path not in sys.path:
        sys.path.insert(0, path)

from paper_reproduction.config import PaperConfig
from paper_reproduction.plotting import plot_reward_curves
from paper_reproduction.runner import run_training


FIG6_RUNS = ("dt_maddpg", "edge_only", "cloud_only", "no_dt")
FIG7_RUNS = ("dt_maddpg", "d3qn", "ddpg", "madqn")
ALL_UNIQUE_RUNS = ("dt_maddpg", "edge_only", "cloud_only", "no_dt", "maddpg", "ddpg", "d3qn", "madqn")


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Run every paper baseline without GNN")
    p.add_argument("--episodes", type=int, default=None)
    p.add_argument("--steps", type=int, default=None)
    p.add_argument("--eval-episodes", type=int, default=None)
    p.add_argument("--task-size-mb", type=float, default=None)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--device", choices=("auto", "cpu", "cuda"), default=None)
    p.add_argument("--output", default=str(PKG / "paper_results" / "all_algorithms"))
    p.add_argument("--config-json", default=None)
    p.add_argument("--smoke-test", action="store_true")
    return p


def main() -> None:
    args = parser().parse_args()
    cfg = PaperConfig.from_json(args.config_json) if args.config_json else PaperConfig()
    if args.episodes is not None:
        cfg.num_episodes = args.episodes
    if args.steps is not None:
        cfg.steps_per_episode = args.steps
    if args.eval_episodes is not None:
        cfg.evaluation_episodes = args.eval_episodes
    if args.seed is not None:
        cfg.seed = args.seed
    if args.device is not None:
        cfg.device = args.device
    if args.smoke_test:
        cfg.num_episodes = 3
        cfg.steps_per_episode = 1
        cfg.evaluation_episodes = 2
        cfg.batch_size = 64
        cfg.replay_capacity = 128
        cfg.hidden_dim = 32
        cfg.save_every = 3

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    task_size = cfg.training_task_size_mb if args.task_size_mb is None else args.task_size_mb

    manifest = {}
    for index, algorithm in enumerate(ALL_UNIQUE_RUNS):
        # Use the same base seed for fairness. Environment episode seeds are
        # deterministic and identical across algorithms.
        artifacts = run_training(
            algorithm=algorithm,
            config=cfg,
            output_base=output / "runs",
            task_size_mb=task_size,
        )
        manifest[algorithm] = {
            "run_dir": str(artifacts.run_dir),
            "training_csv": str(artifacts.training_csv),
            "evaluation_csv": str(artifacts.evaluation_csv),
            "checkpoint": str(artifacts.checkpoint),
        }

    fig6_inputs = {name: manifest[name]["training_csv"] for name in FIG6_RUNS}
    fig7_inputs = {name: manifest[name]["training_csv"] for name in FIG7_RUNS}
    figures = output / "figures"
    figures.mkdir(exist_ok=True)
    fig6 = plot_reward_curves(fig6_inputs, figures / "Fig6_reward_schemes.png", average_every=10)
    fig7 = plot_reward_curves(fig7_inputs, figures / "Fig7_reward_algorithms.png", average_every=10)

    manifest["figures"] = {"fig6": str(fig6), "fig7": str(fig7)}
    with (output / "all_algorithms_manifest.json").open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2)
    print(f"\nManifest: {output / 'all_algorithms_manifest.json'}")


if __name__ == "__main__":
    main()
