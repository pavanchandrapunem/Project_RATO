#!/usr/bin/env python3
"""Train and evaluate every algorithm at 30/40/50/60 MB for Figs. 8-10."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd

PKG = Path(__file__).resolve().parent
ROOT = PKG.parent
for path in (str(ROOT), str(PKG)):
    if path not in sys.path:
        sys.path.insert(0, path)

from paper_reproduction.config import PaperConfig
from paper_reproduction.plotting import (
    plot_fig8_load_balance,
    plot_fig9_offloading_success,
    plot_fig10_qos,
)
from paper_reproduction.runner import run_task_size_evaluations, run_training


DEFAULT_ALGORITHMS = ("dt_maddpg", "maddpg", "ddpg", "d3qn", "madqn")


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Independent actual-simulation task-size sweep for paper Figs. 8-10"
    )
    p.add_argument("--algorithms", nargs="+", default=list(DEFAULT_ALGORITHMS))
    p.add_argument("--task-sizes", nargs="+", type=float, default=None)
    p.add_argument("--episodes", type=int, default=None)
    p.add_argument("--steps", type=int, default=None)
    p.add_argument("--eval-episodes", type=int, default=None)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--device", choices=("auto", "cpu", "cuda"), default=None)
    p.add_argument("--output", default=str(PKG / "paper_results" / "task_size_sweep"))
    p.add_argument("--config-json", default=None)
    p.add_argument(
        "--checkpoint-manifest",
        default=None,
        help="Manifest from run_all_paper_algorithms.py. When supplied, policies are evaluated at each task size without retraining.",
    )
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
        if not args.checkpoint_manifest:
            cfg.hidden_dim = 32
        cfg.save_every = 3

    task_sizes = list(cfg.task_sizes_mb if args.task_sizes is None else args.task_sizes)
    algorithms = [item.lower() for item in args.algorithms]
    invalid = sorted(set(algorithms).difference(DEFAULT_ALGORITHMS))
    if invalid:
        raise ValueError(f"Unsupported task-sweep algorithms: {invalid}")

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    rows: List[dict] = []
    manifest = {}

    checkpoint_manifest = None
    if args.checkpoint_manifest:
        with Path(args.checkpoint_manifest).open("r", encoding="utf-8") as handle:
            checkpoint_manifest = json.load(handle)
        missing_checkpoints = [
            algorithm
            for algorithm in algorithms
            if algorithm not in checkpoint_manifest
            or "checkpoint" not in checkpoint_manifest[algorithm]
        ]
        if missing_checkpoints:
            raise ValueError(
                f"Checkpoint manifest does not contain checkpoints for: {missing_checkpoints}"
            )

    def append_summary_row(algorithm, task_size, evaluation, artifacts, training_csv, checkpoint):
        subset = evaluation[evaluation["task_size_mb"] == float(task_size)]
        if subset.empty:
            raise ValueError(
                f"No evaluation rows for {algorithm} at {task_size} MB"
            )
        row = {
            "algorithm": algorithm,
            "task_size_mb": float(task_size),
            "mean_reward": float(subset["mean_reward"].mean()),
            "system_reward": float(subset["system_reward"].mean()),
            "mean_latency_s": float(subset["mean_latency_s"].mean()),
            "mean_energy_j": float(subset["mean_energy_j"].mean()),
            "load_variance": float(subset["load_variance"].mean()),
            "offload_success_rate": float(subset["offload_success_rate"].mean()),
            "mean_qos": float(subset["mean_qos"].mean()),
            "noma_sum_rate_mbps": float(subset["noma_sum_rate_mbps"].mean()),
            "overload_count": float(subset["overload_count"].mean()),
            "run_dir": str(artifacts.run_dir),
            "training_csv": training_csv,
            "evaluation_csv": str(artifacts.evaluation_csv),
            "checkpoint": checkpoint,
        }
        rows.append(row)
        manifest[f"{algorithm}_{task_size:g}MB"] = row
        pd.DataFrame(rows).to_csv(
            output / "task_size_sweep_summary.csv", index=False
        )

    if checkpoint_manifest is not None:
        # Load each trained network only once, then evaluate all task sizes.
        for algorithm in algorithms:
            checkpoint_entry = checkpoint_manifest[algorithm]
            checkpoint = checkpoint_entry["checkpoint"]
            source_run_dir = Path(
                checkpoint_entry.get("run_dir", Path(checkpoint).parent)
            )
            source_config_path = source_run_dir / "paper_config.json"
            if not source_config_path.exists():
                raise FileNotFoundError(
                    f"Cannot reconstruct network architecture: {source_config_path} is missing"
                )
            eval_cfg = PaperConfig.from_json(source_config_path)
            eval_cfg.evaluation_episodes = cfg.evaluation_episodes
            eval_cfg.device = cfg.device
            eval_cfg.seed = cfg.seed
            eval_cfg.steps_per_episode = cfg.steps_per_episode
            eval_cfg.deterministic_torch = cfg.deterministic_torch
            artifacts = run_task_size_evaluations(
                algorithm=algorithm,
                config=eval_cfg,
                checkpoint=checkpoint,
                output_base=output / "evaluations",
                task_sizes_mb=task_sizes,
            )
            evaluation = pd.read_csv(artifacts.evaluation_csv)
            training_csv = checkpoint_entry.get("training_csv", "")
            for task_size in task_sizes:
                append_summary_row(
                    algorithm,
                    float(task_size),
                    evaluation,
                    artifacts,
                    training_csv,
                    checkpoint,
                )
    else:
        # Strict independent mode: train a fresh policy at every task size.
        for task_size in task_sizes:
            for algorithm in algorithms:
                artifacts = run_training(
                    algorithm=algorithm,
                    config=cfg,
                    output_base=output / "runs",
                    task_size_mb=float(task_size),
                )
                evaluation = pd.read_csv(artifacts.evaluation_csv)
                append_summary_row(
                    algorithm,
                    float(task_size),
                    evaluation,
                    artifacts,
                    str(artifacts.training_csv),
                    str(artifacts.checkpoint),
                )

    summary = output / "task_size_sweep_summary.csv"
    pd.DataFrame(rows).to_csv(summary, index=False)
    figures = output / "figures"
    figures.mkdir(exist_ok=True)

    required = set(DEFAULT_ALGORITHMS)
    if required.issubset(set(algorithms)):
        fig8 = plot_fig8_load_balance(summary, figures / "Fig8_load_balancing.png")
        fig9 = plot_fig9_offloading_success(summary, figures / "Fig9_offloading_success.png")
        fig10 = plot_fig10_qos(summary, figures / "Fig10_QoS_cost_tolerance.png")
        manifest["figures"] = {
            "fig8": str(fig8),
            "fig9": str(fig9),
            "fig10": str(fig10),
        }
    else:
        manifest["figures"] = {
            "status": "not generated because all five paper algorithms were not run"
        }

    with (output / "task_size_sweep_manifest.json").open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2)
    print(f"\nTask-size summary: {summary}")


if __name__ == "__main__":
    main()
