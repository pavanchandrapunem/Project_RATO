#!/usr/bin/env python3
"""Run one no-GNN algorithm or ablation from the journal reproduction.

Examples
--------
python DT_MADDPG_NOMA/run_simulation_paper.py --algorithm dt_maddpg
python DT_MADDPG_NOMA/run_simulation_paper.py --algorithm d3qn --episodes 1000
python DT_MADDPG_NOMA/run_simulation_paper.py --algorithm edge_only
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PKG = Path(__file__).resolve().parent
ROOT = PKG.parent
for path in (str(ROOT), str(PKG)):
    if path not in sys.path:
        sys.path.insert(0, path)

from paper_reproduction.config import PaperConfig
from paper_reproduction.runner import run_training


ALGORITHMS = (
    "dt_maddpg",
    "maddpg",
    "ddpg",
    "d3qn",
    "madqn",
    "edge_only",
    "cloud_only",
    "no_dt",
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Paper-faithful cloud-edge-end RATO simulation without GNN"
    )
    parser.add_argument("--algorithm", choices=ALGORITHMS, default="dt_maddpg")
    parser.add_argument("--episodes", type=int, default=None)
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--eval-episodes", type=int, default=None)
    parser.add_argument("--task-size-mb", type=float, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default=None)
    parser.add_argument("--output", default=str(PKG / "paper_results"))
    parser.add_argument("--config-json", default=None)
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Run 3 episodes, 1 step, and 2 evaluation episodes for validation.",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    cfg = (
        PaperConfig.from_json(args.config_json)
        if args.config_json
        else PaperConfig()
    )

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
        cfg.save_every = 3
        cfg.hidden_dim = 32

    cfg.validate()
    print("\nPaper-reported topology and radio parameters are enabled.")
    print("The following values are not numerically reported by the paper:")
    for item in cfg.unreported_parameter_report():
        print(f"  - {item}")
    print()

    artifacts = run_training(
        algorithm=args.algorithm,
        config=cfg,
        output_base=args.output,
        task_size_mb=args.task_size_mb,
        checkpoint_to_load=args.checkpoint,
    )
    print(f"\nRun directory : {artifacts.run_dir}")
    print(f"Training CSV  : {artifacts.training_csv}")
    print(f"Evaluation CSV: {artifacts.evaluation_csv}")
    print(f"Checkpoint    : {artifacts.checkpoint}")


if __name__ == "__main__":
    main()
