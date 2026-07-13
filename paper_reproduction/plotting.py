"""Plot original-paper figures exclusively from generated CSV outputs."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Mapping, Sequence
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


PAPER_LABELS = {
    "dt_maddpg": "Proposed Scheme",
    "maddpg": "MADDPG",
    "ddpg": "DDPG",
    "d3qn": "D3QN",
    "madqn": "MADQN",
    "edge_only": "Edge Only",
    "cloud_only": "Cloud Only",
    "no_dt": "No DT Deviation",
}

COLORS = {
    "dt_maddpg": "#F2A900",
    "maddpg": "#FFD23F",
    "ddpg": "#8ECAE6",
    "d3qn": "#4C78A8",
    "madqn": "#253494",
    "edge_only": "#90BE6D",
    "cloud_only": "#577590",
    "no_dt": "#7AA6C2",
}


def _configure_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Serif",
            "font.size": 11,
            "axes.labelsize": 11,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
            "legend.fontsize": 9,
            "figure.dpi": 150,
        }
    )


def _read_training(path: str | Path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    required = {"episode", "algorithm", "mean_reward"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"{path} is missing required columns: {sorted(missing)}")
    return frame


def plot_reward_curves(
    training_csv_by_algorithm: Mapping[str, str | Path],
    output_path: str | Path,
    average_every: int = 10,
    title: str | None = None,
) -> Path:
    """Create Fig. 6 or Fig. 7 from actual episode rewards.

    No curve reconstruction, interpolation, generated noise, or predefined
    points are used.  Each plotted point is a block mean of recorded episodes.
    """
    _configure_style()
    fig, ax = plt.subplots(figsize=(6.5, 4.8))

    for algorithm, csv_path in training_csv_by_algorithm.items():
        frame = _read_training(csv_path).sort_values("episode")
        block = (frame["episode"].astype(int) - 1) // int(average_every)
        grouped = frame.groupby(block, as_index=False).agg(
            episode=("episode", "mean"),
            mean_reward=("mean_reward", "mean"),
        )
        ax.plot(
            np.arange(1, len(grouped) + 1, dtype=float),
            grouped["mean_reward"],
            label=PAPER_LABELS.get(algorithm, algorithm),
            color=COLORS.get(algorithm),
            linewidth=1.6,
            marker="o" if len(grouped) == 1 else None,
        )

    ax.set_xlabel(f"Episode (Averaged every {average_every} episodes)")
    ax.set_ylabel("Average Rewards")
    if title:
        ax.set_title(title)
    ax.legend(loc="best", frameon=True, edgecolor="black")
    ax.grid(False)
    fig.tight_layout()
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return output


def _plot_grouped_bar(
    summary_csv: str | Path,
    metric: str,
    ylabel: str,
    output_path: str | Path,
    algorithms: Sequence[str],
) -> Path:
    _configure_style()
    frame = pd.read_csv(summary_csv)
    required = {"algorithm", "task_size_mb", metric}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"{summary_csv} is missing required columns: {sorted(missing)}")

    task_sizes = sorted(frame["task_size_mb"].unique().tolist())
    x = np.arange(len(task_sizes), dtype=float)
    width = 0.80 / max(len(algorithms), 1)
    fig, ax = plt.subplots(figsize=(6.5, 4.8))

    for index, algorithm in enumerate(algorithms):
        subset = frame[frame["algorithm"] == algorithm].set_index("task_size_mb")
        absent = [size for size in task_sizes if size not in subset.index]
        if absent:
            raise ValueError(
                f"No actual {algorithm} result for task sizes {absent} in {summary_csv}"
            )
        values = [float(subset.loc[size, metric]) for size in task_sizes]
        offset = (index - (len(algorithms) - 1) / 2.0) * width
        ax.bar(
            x + offset,
            values,
            width=width,
            label=PAPER_LABELS.get(algorithm, algorithm),
            color=COLORS.get(algorithm),
        )

    ax.set_xlabel("Task Size (MB)")
    ax.set_ylabel(ylabel)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{size:g}" for size in task_sizes])
    ax.legend(loc="best", frameon=True, edgecolor="black")
    fig.tight_layout()
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return output


def plot_fig8_load_balance(
    summary_csv: str | Path,
    output_path: str | Path,
) -> Path:
    return _plot_grouped_bar(
        summary_csv,
        metric="load_variance",
        ylabel="Variance of Load Occupancy Rate",
        output_path=output_path,
        algorithms=("dt_maddpg", "maddpg", "ddpg", "d3qn", "madqn"),
    )


def plot_fig9_offloading_success(
    summary_csv: str | Path,
    output_path: str | Path,
) -> Path:
    return _plot_grouped_bar(
        summary_csv,
        metric="offload_success_rate",
        ylabel="Offloading Success Rate",
        output_path=output_path,
        algorithms=("dt_maddpg", "maddpg", "ddpg", "d3qn", "madqn"),
    )


def plot_fig10_qos(
    summary_csv: str | Path,
    output_path: str | Path,
) -> Path:
    return _plot_grouped_bar(
        summary_csv,
        metric="mean_qos",
        ylabel="Average Ratio of Cost Tolerance",
        output_path=output_path,
        algorithms=("dt_maddpg", "maddpg", "ddpg", "d3qn", "madqn"),
    )


def plot_all_algorithm_figures(
    fig6_training: Mapping[str, str | Path],
    fig7_training: Mapping[str, str | Path],
    task_sweep_summary_csv: str | Path,
    output_dir: str | Path,
) -> Dict[str, str]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    outputs = {
        "fig6": str(
            plot_reward_curves(
                fig6_training,
                output_dir / "Fig6_reward_schemes.png",
                average_every=10,
            )
        ),
        "fig7": str(
            plot_reward_curves(
                fig7_training,
                output_dir / "Fig7_reward_algorithms.png",
                average_every=10,
            )
        ),
        "fig8": str(
            plot_fig8_load_balance(
                task_sweep_summary_csv,
                output_dir / "Fig8_load_balancing.png",
            )
        ),
        "fig9": str(
            plot_fig9_offloading_success(
                task_sweep_summary_csv,
                output_dir / "Fig9_offloading_success.png",
            )
        ),
        "fig10": str(
            plot_fig10_qos(
                task_sweep_summary_csv,
                output_dir / "Fig10_QoS_cost_tolerance.png",
            )
        ),
    }
    with (output_dir / "plot_manifest.json").open("w", encoding="utf-8") as handle:
        json.dump(outputs, handle, indent=2)
    return outputs
