#!/usr/bin/env python3
"""Orchestrate all paper experiments (Figs. 3-10) without GNN.

This script intentionally invokes the stage scripts as separate processes so
GPU memory is released between algorithms.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

PKG = Path(__file__).resolve().parent


def run(command: list[str]) -> None:
    print("\n$ " + " ".join(command), flush=True)
    subprocess.run(command, check=True, cwd=PKG.parent)


def main() -> None:
    p = argparse.ArgumentParser(description="Run paper Figs. 3-10 without GNN")
    p.add_argument("--output", default=str(PKG / "paper_results" / "complete"))
    p.add_argument("--episodes", type=int, default=1000)
    p.add_argument("--steps", type=int, default=1)
    p.add_argument("--eval-episodes", type=int, default=100)
    p.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    p.add_argument("--trials", type=int, default=1000)
    p.add_argument("--config-json", default=None)
    p.add_argument("--skip-noma", action="store_true")
    p.add_argument("--skip-reward-curves", action="store_true")
    p.add_argument("--skip-task-sweep", action="store_true")
    p.add_argument(
        "--reuse-checkpoints-for-sweep",
        action="store_true",
        help=(
            "Faster diagnostic mode: evaluate policies trained at the reward-curve "
            "task size across 30/40/50/60 MB. Omit this flag for the strict paper "
            "experiment, which retrains every algorithm at every task size."
        ),
    )
    p.add_argument("--smoke-test", action="store_true")
    args = p.parse_args()

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    python = sys.executable

    common = [
        "--episodes", str(args.episodes),
        "--steps", str(args.steps),
        "--eval-episodes", str(args.eval_episodes),
        "--device", args.device,
    ]
    if args.smoke_test:
        common = ["--smoke-test", "--device", args.device]
    if args.config_json:
        common.extend(["--config-json", args.config_json])

    if not args.skip_noma:
        noma_command = [
            python,
            str(PKG / "run_noma_experiments.py"),
            "--trials", str(10 if args.smoke_test else args.trials),
            "--output", str(output / "noma"),
        ]
        if args.config_json:
            noma_command.extend(["--config-json", args.config_json])
        run(noma_command)

    if not args.skip_reward_curves:
        run([
            python,
            str(PKG / "run_all_paper_algorithms.py"),
            *common,
            "--output", str(output / "reward_curves"),
        ])

    if not args.skip_task_sweep:
        task_command = [
            python,
            str(PKG / "run_task_size_sweep.py"),
            *common,
            "--output", str(output / "task_sweep"),
        ]
        checkpoint_manifest = output / "reward_curves" / "all_algorithms_manifest.json"
        if args.reuse_checkpoints_for_sweep:
            if args.skip_reward_curves or not checkpoint_manifest.exists():
                raise FileNotFoundError(
                    "--reuse-checkpoints-for-sweep requires the reward-curve stage "
                    f"and its manifest: {checkpoint_manifest}"
                )
            task_command.extend(["--checkpoint-manifest", str(checkpoint_manifest)])
        run(task_command)

    print(f"\nAll requested stages completed under: {output}")


if __name__ == "__main__":
    main()
