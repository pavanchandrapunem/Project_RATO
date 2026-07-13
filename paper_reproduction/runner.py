"""Training and evaluation orchestration for paper algorithms."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple
import csv
import gc
import json
import random
import time

import numpy as np
import pandas as pd
import torch

from .config import PaperConfig
from .controllers import BaseController, build_controller
from .environment import PaperRATOEnv


ALGORITHM_TO_VARIANT = {
    "dt_maddpg": "dt_maddpg",
    "maddpg": "maddpg",
    "ddpg": "ddpg",
    "d3qn": "d3qn",
    "madqn": "madqn",
    # Fig. 6 scheme ablations all use MADDPG controller.
    "edge_only": "edge_only",
    "cloud_only": "cloud_only",
    "no_dt": "no_dt",
}

CONTROLLER_FOR_RUN = {
    "edge_only": "dt_maddpg",
    "cloud_only": "dt_maddpg",
    "no_dt": "dt_maddpg",
}


@dataclass
class RunArtifacts:
    run_dir: Path
    training_csv: Path
    evaluation_csv: Path
    checkpoint: Path


def set_global_seed(
    seed: int,
    deterministic: bool = False,
    torch_num_threads: int = 1,
    torch_num_interop_threads: int = 1,
) -> None:
    # Small per-agent networks are much faster with bounded PyTorch thread
    # pools; unrestricted OpenMP threads cause severe oversubscription.
    torch.set_num_threads(max(1, int(torch_num_threads)))
    try:
        torch.set_num_interop_threads(max(1, int(torch_num_interop_threads)))
    except RuntimeError:
        # PyTorch allows this value to be set only once per process.
        pass
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        try:
            torch.use_deterministic_algorithms(True, warn_only=True)
        except TypeError:
            torch.use_deterministic_algorithms(True)
    else:
        torch.use_deterministic_algorithms(False)


def create_run_directory(base_dir: str | Path, run_name: str) -> Path:
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S-%f")
    path = Path(base_dir) / f"{timestamp}_{run_name}"
    path.mkdir(parents=True, exist_ok=False)
    return path


def _epsilon_of(controller: BaseController) -> float:
    return float(getattr(controller, "epsilon", 0.0))


def _mean_info(step_infos: List[Dict[str, object]]) -> Dict[str, float]:
    if not step_infos:
        return {
            "mean_latency_s": 0.0,
            "mean_energy_j": 0.0,
            "load_variance": 0.0,
            "offload_success_rate": 0.0,
            "mean_qos": 0.0,
            "noma_sum_rate_mbps": 0.0,
            "overload_count": 0.0,
        }
    return {
        "mean_latency_s": float(
            np.mean([np.mean(info["latency_s"]) for info in step_infos])
        ),
        "mean_energy_j": float(
            np.mean([np.mean(info["energy_j"]) for info in step_infos])
        ),
        "load_variance": float(
            np.mean([float(info["load_variance"]) for info in step_infos])
        ),
        "offload_success_rate": float(
            np.mean([float(info["offload_success_rate"]) for info in step_infos])
        ),
        "mean_qos": float(
            np.mean([np.mean(info["qos"]) for info in step_infos])
        ),
        "noma_sum_rate_mbps": float(
            np.mean([float(info["noma_sum_rate_bps"]) for info in step_infos])
            / 1e6
        ),
        "overload_count": float(
            np.mean([float(info["overload_count"]) for info in step_infos])
        ),
    }


def _run_episode(
    env: PaperRATOEnv,
    controller: BaseController,
    config: PaperConfig,
    task_size_mb: float,
    episode_seed: int,
    explore: bool,
    train: bool,
) -> Tuple[Dict[str, float], Dict[str, float]]:
    observations = env.reset(task_size_mb=task_size_mb, episode_seed=episode_seed)
    rewards_by_step: List[np.ndarray] = []
    infos: List[Dict[str, object]] = []
    losses: List[Dict[str, float]] = []

    done = False
    while not done:
        actions = controller.act(observations, explore=explore)
        if controller.continuous_actions:
            decoded = env.decode_continuous_actions(actions)
            replay_actions = decoded.raw
        else:
            decoded = env.decode_discrete_actions(actions)
            replay_actions = np.asarray(actions, dtype=np.int64)

        next_observations, rewards, done, info = env.step(decoded)
        dones = np.full(config.num_ues, float(done), dtype=np.float32)

        if train:
            controller.observe(
                observations,
                replay_actions,
                rewards,
                next_observations,
                dones,
            )
            update_losses = controller.update()
            if update_losses:
                losses.append(update_losses)

        observations = next_observations
        rewards_by_step.append(np.asarray(rewards, dtype=np.float64))
        infos.append(info)

    reward_array = np.stack(rewards_by_step, axis=0)
    metrics = {
        "mean_reward": float(np.mean(reward_array)),
        "system_reward": float(np.mean(np.sum(reward_array, axis=1))),
        **_mean_info(infos),
    }
    loss_metrics: Dict[str, float] = {}
    if losses:
        keys = sorted({key for item in losses for key in item})
        for key in keys:
            values = [item[key] for item in losses if key in item]
            loss_metrics[key] = float(np.mean(values))
    return metrics, loss_metrics


def run_training(
    algorithm: str,
    config: PaperConfig,
    output_base: str | Path,
    task_size_mb: Optional[float] = None,
    checkpoint_to_load: Optional[str | Path] = None,
    run_name_suffix: str = "",
) -> RunArtifacts:
    algorithm = algorithm.lower()
    if algorithm not in ALGORITHM_TO_VARIANT:
        raise ValueError(f"Unsupported run {algorithm!r}")
    config.validate()
    set_global_seed(
        config.seed,
        deterministic=config.deterministic_torch,
        torch_num_threads=config.torch_num_threads,
        torch_num_interop_threads=config.torch_num_interop_threads,
    )

    task_size = float(
        config.training_task_size_mb if task_size_mb is None else task_size_mb
    )
    variant = ALGORITHM_TO_VARIANT[algorithm]
    controller_name = CONTROLLER_FOR_RUN.get(algorithm, algorithm)
    env = PaperRATOEnv(config, variant=variant)
    controller = build_controller(controller_name, config, env.observation_dim)
    if checkpoint_to_load is not None:
        controller.load(checkpoint_to_load)

    safe_task = str(task_size).replace(".", "p")
    suffix = f"_{run_name_suffix}" if run_name_suffix else ""
    run_dir = create_run_directory(
        output_base,
        f"{algorithm}_task{safe_task}MB{suffix}",
    )
    config_path = run_dir / "paper_config.json"
    config.save_json(config_path)
    (run_dir / "paper_unreported_parameters.txt").write_text(
        "The following numerical inputs are not reported by the journal paper.\n"
        "They must be documented in any thesis or publication that uses this run.\n\n"
        + "\n".join(config.unreported_parameter_report())
        + "\n",
        encoding="utf-8",
    )

    training_csv = run_dir / "training_metrics.csv"
    evaluation_csv = run_dir / "evaluation_metrics.csv"
    checkpoint = run_dir / f"{algorithm}_checkpoint.pt"

    rows: List[Dict[str, object]] = []
    start_time = time.time()
    for episode in range(1, config.num_episodes + 1):
        metrics, loss_metrics = _run_episode(
            env=env,
            controller=controller,
            config=config,
            task_size_mb=task_size,
            episode_seed=config.seed + episode,
            explore=True,
            train=True,
        )
        row: Dict[str, object] = {
            "episode": episode,
            "algorithm": algorithm,
            "controller": controller_name,
            "environment_variant": variant,
            "task_size_mb": task_size,
            "epsilon": _epsilon_of(controller),
            "elapsed_seconds": time.time() - start_time,
            **metrics,
            **loss_metrics,
        }
        rows.append(row)

        if episode % 10 == 0 or episode == 1:
            pd.DataFrame(rows).to_csv(training_csv, index=False)
            print(
                f"[{algorithm}] episode={episode:4d}/{config.num_episodes} "
                f"reward={metrics['mean_reward']:+.6f} "
                f"success={metrics['offload_success_rate']:.4f} "
                f"load_var={metrics['load_variance']:.6f} "
                f"qos={metrics['mean_qos']:.4f} "
                f"epsilon={_epsilon_of(controller):.4f}"
            )

        if episode % config.save_every == 0:
            controller.save(checkpoint)

    pd.DataFrame(rows).to_csv(training_csv, index=False)
    controller.save(checkpoint)

    eval_rows: List[Dict[str, object]] = []
    for episode in range(1, config.evaluation_episodes + 1):
        metrics, _ = _run_episode(
            env=env,
            controller=controller,
            config=config,
            task_size_mb=task_size,
            episode_seed=config.seed + 1_000_000 + episode,
            explore=False,
            train=False,
        )
        eval_rows.append(
            {
                "evaluation_episode": episode,
                "algorithm": algorithm,
                "controller": controller_name,
                "environment_variant": variant,
                "task_size_mb": task_size,
                **metrics,
            }
        )
    pd.DataFrame(eval_rows).to_csv(evaluation_csv, index=False)

    summary = {
        "algorithm": algorithm,
        "controller": controller_name,
        "variant": variant,
        "task_size_mb": task_size,
        "training_episodes": config.num_episodes,
        "evaluation_episodes": config.evaluation_episodes,
        "training_csv": str(training_csv),
        "evaluation_csv": str(evaluation_csv),
        "checkpoint": str(checkpoint),
        "evaluation_mean": pd.DataFrame(eval_rows)
        .select_dtypes(include=[np.number])
        .mean()
        .to_dict(),
    }
    with (run_dir / "run_summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)

    del controller, env
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return RunArtifacts(
        run_dir=run_dir,
        training_csv=training_csv,
        evaluation_csv=evaluation_csv,
        checkpoint=checkpoint,
    )


def summarise_evaluation(evaluation_csv: str | Path) -> Dict[str, float]:
    frame = pd.read_csv(evaluation_csv)
    numeric = frame.select_dtypes(include=[np.number])
    return {key: float(value) for key, value in numeric.mean().items()}

@dataclass
class EvaluationArtifacts:
    run_dir: Path
    evaluation_csv: Path
    checkpoint: Path


def run_evaluation(
    algorithm: str,
    config: PaperConfig,
    checkpoint: str | Path,
    output_base: str | Path,
    task_size_mb: float,
    run_name_suffix: str = "evaluation",
) -> EvaluationArtifacts:
    """Evaluate a previously trained policy at one task size without retraining."""
    algorithm = algorithm.lower()
    if algorithm not in ALGORITHM_TO_VARIANT:
        raise ValueError(f"Unsupported run {algorithm!r}")
    config.validate()
    set_global_seed(
        config.seed,
        deterministic=config.deterministic_torch,
        torch_num_threads=config.torch_num_threads,
        torch_num_interop_threads=config.torch_num_interop_threads,
    )

    variant = ALGORITHM_TO_VARIANT[algorithm]
    controller_name = CONTROLLER_FOR_RUN.get(algorithm, algorithm)
    env = PaperRATOEnv(config, variant=variant)
    controller = build_controller(controller_name, config, env.observation_dim)
    controller.load(checkpoint)

    safe_task = str(float(task_size_mb)).replace(".", "p")
    run_dir = create_run_directory(
        output_base,
        f"{algorithm}_task{safe_task}MB_{run_name_suffix}",
    )
    config.save_json(run_dir / "paper_config.json")

    rows: List[Dict[str, object]] = []
    for episode in range(1, config.evaluation_episodes + 1):
        metrics, _ = _run_episode(
            env=env,
            controller=controller,
            config=config,
            task_size_mb=float(task_size_mb),
            episode_seed=config.seed + 2_000_000 + episode,
            explore=False,
            train=False,
        )
        rows.append(
            {
                "evaluation_episode": episode,
                "algorithm": algorithm,
                "controller": controller_name,
                "environment_variant": variant,
                "task_size_mb": float(task_size_mb),
                **metrics,
            }
        )

    evaluation_csv = run_dir / "evaluation_metrics.csv"
    pd.DataFrame(rows).to_csv(evaluation_csv, index=False)
    with (run_dir / "evaluation_summary.json").open("w", encoding="utf-8") as handle:
        json.dump(
            {
                "algorithm": algorithm,
                "task_size_mb": float(task_size_mb),
                "source_checkpoint": str(checkpoint),
                "evaluation_csv": str(evaluation_csv),
                "evaluation_mean": pd.DataFrame(rows)
                .select_dtypes(include=[np.number])
                .mean()
                .to_dict(),
            },
            handle,
            indent=2,
        )

    del controller, env
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return EvaluationArtifacts(
        run_dir=run_dir,
        evaluation_csv=evaluation_csv,
        checkpoint=Path(checkpoint),
    )


def run_task_size_evaluations(
    algorithm: str,
    config: PaperConfig,
    checkpoint: str | Path,
    output_base: str | Path,
    task_sizes_mb: Iterable[float],
) -> EvaluationArtifacts:
    """Load one checkpoint once and evaluate it across several task sizes."""
    algorithm = algorithm.lower()
    if algorithm not in ALGORITHM_TO_VARIANT:
        raise ValueError(f"Unsupported run {algorithm!r}")
    config.validate()
    set_global_seed(
        config.seed,
        deterministic=config.deterministic_torch,
        torch_num_threads=config.torch_num_threads,
        torch_num_interop_threads=config.torch_num_interop_threads,
    )

    variant = ALGORITHM_TO_VARIANT[algorithm]
    controller_name = CONTROLLER_FOR_RUN.get(algorithm, algorithm)
    env = PaperRATOEnv(config, variant=variant)
    controller = build_controller(controller_name, config, env.observation_dim)
    controller.load(checkpoint)

    run_dir = create_run_directory(output_base, f"{algorithm}_task_size_sweep")
    config.save_json(run_dir / "paper_config.json")
    rows: List[Dict[str, object]] = []
    for size_index, task_size in enumerate(task_sizes_mb):
        task_size = float(task_size)
        for episode in range(1, config.evaluation_episodes + 1):
            metrics, _ = _run_episode(
                env=env,
                controller=controller,
                config=config,
                task_size_mb=task_size,
                episode_seed=config.seed + 3_000_000 + 10_000 * size_index + episode,
                explore=False,
                train=False,
            )
            rows.append(
                {
                    "evaluation_episode": episode,
                    "algorithm": algorithm,
                    "controller": controller_name,
                    "environment_variant": variant,
                    "task_size_mb": task_size,
                    **metrics,
                }
            )

    evaluation_csv = run_dir / "evaluation_metrics.csv"
    frame = pd.DataFrame(rows)
    frame.to_csv(evaluation_csv, index=False)
    grouped = (
        frame.groupby(["algorithm", "task_size_mb"], as_index=False)
        .mean(numeric_only=True)
    )
    grouped.to_csv(run_dir / "evaluation_summary_by_task_size.csv", index=False)

    del controller, env
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return EvaluationArtifacts(
        run_dir=run_dir,
        evaluation_csv=evaluation_csv,
        checkpoint=Path(checkpoint),
    )
