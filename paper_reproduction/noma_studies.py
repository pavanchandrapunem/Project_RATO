"""Monte-Carlo reproduction of the NOMA/OMA studies in Figs. 3-5."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterable, Sequence, Tuple
import math

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .config import PaperConfig


def _draw_channel_gains(rng: np.random.Generator, count: int, cfg: PaperConfig) -> np.ndarray:
    db = rng.uniform(cfg.channel_gain_db_min, cfg.channel_gain_db_max, size=count)
    return np.power(10.0, db / 10.0)


def noma_cluster_sum_rate(
    gains: np.ndarray,
    cluster_power_w: float,
    bandwidth_hz: float,
    noise_power_w: float,
) -> float:
    """Eqs. (8)-(9), with users ordered by ascending channel gain."""
    ordered = np.sort(np.asarray(gains, dtype=np.float64))
    total = 0.0
    for m, gain in enumerate(ordered):
        interference = cluster_power_w * float(np.sum(ordered[:m]))
        sinr = gain * cluster_power_w / max(noise_power_w + interference, 1e-30)
        total += bandwidth_hz * math.log2(1.0 + max(sinr, 0.0))
    return total


def oma_cluster_sum_rate(
    gains: np.ndarray,
    cluster_power_w: float,
    bandwidth_hz: float,
    noise_power_w: float,
) -> float:
    """Fair OMA comparator using equal bandwidth and power per UE."""
    gains = np.asarray(gains, dtype=np.float64)
    n = max(int(gains.size), 1)
    user_bandwidth = bandwidth_hz / n
    user_power = cluster_power_w / n
    snr = gains * user_power / max(noise_power_w, 1e-30)
    return float(np.sum(user_bandwidth * np.log2(1.0 + snr)))


def _equal_cluster_power(total_power_w: float, clusters: int) -> np.ndarray:
    return np.full(clusters, total_power_w / max(clusters, 1), dtype=np.float64)


def _linear_cluster_power(total_power_w: float, clusters: int) -> np.ndarray:
    k = np.arange(1, clusters + 1, dtype=np.float64)
    return 2.0 * k * total_power_w / (clusters * (clusters + 1.0))


def _exponential_cluster_power(total_power_w: float, clusters: int) -> np.ndarray:
    k = np.arange(clusters, dtype=np.float64)
    return np.power(2.0, k) * total_power_w / (np.power(2.0, clusters) - 1.0)


def _system_rates_once(
    rng: np.random.Generator,
    cfg: PaperConfig,
    num_clusters: int,
    users_per_cluster: int,
    bandwidth_hz: float,
    total_power_w: float,
    cluster_power: np.ndarray | None = None,
) -> Tuple[float, float]:
    if cluster_power is None:
        cluster_power = _equal_cluster_power(total_power_w, num_clusters)
    noma_total = 0.0
    oma_total = 0.0
    subchannel_bandwidth_hz = bandwidth_hz / max(num_clusters, 1)
    for k in range(num_clusters):
        gains = _draw_channel_gains(rng, users_per_cluster, cfg)
        noma_total += noma_cluster_sum_rate(
            gains,
            float(cluster_power[k]),
            subchannel_bandwidth_hz,
            cfg.gaussian_noise_power_w,
        )
        oma_total += oma_cluster_sum_rate(
            gains,
            float(cluster_power[k]),
            subchannel_bandwidth_hz,
            cfg.gaussian_noise_power_w,
        )
    return noma_total, oma_total


def _mc_mean(
    cfg: PaperConfig,
    num_clusters: int,
    users_per_cluster: int,
    bandwidth_hz: float,
    total_power_w: float,
    trials: int,
    seed: int,
    cluster_power_factory=None,
) -> Tuple[float, float]:
    rng = np.random.default_rng(seed)
    noma, oma = [], []
    for _ in range(trials):
        cluster_power = (
            None
            if cluster_power_factory is None
            else cluster_power_factory(total_power_w, num_clusters)
        )
        n, o = _system_rates_once(
            rng,
            cfg,
            num_clusters,
            users_per_cluster,
            bandwidth_hz,
            total_power_w,
            cluster_power=cluster_power,
        )
        noma.append(n)
        oma.append(o)
    return float(np.mean(noma)), float(np.mean(oma))


def run_noma_studies(
    cfg: PaperConfig,
    output_dir: str | Path,
    monte_carlo_trials: int = 1000,
) -> Dict[str, Path]:
    cfg.validate()
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    users_per_cluster = max(cfg.num_ues // cfg.num_edge_servers, 1)

    # Fig. 3(a): bandwidth sweep.
    rows = []
    for index, bandwidth_mhz in enumerate(cfg.bandwidth_grid_mhz):
        noma, oma = _mc_mean(
            cfg,
            cfg.num_edge_servers,
            users_per_cluster,
            float(bandwidth_mhz) * 1e6,
            cfg.total_transmit_power_w,
            monte_carlo_trials,
            cfg.seed + 10_000 + index,
        )
        rows.append(
            {
                "bandwidth_mhz": float(bandwidth_mhz),
                "noma_total_throughput_mbps": noma / 1e6,
                "oma_total_throughput_mbps": oma / 1e6,
                "monte_carlo_trials": monte_carlo_trials,
            }
        )
    fig3a_csv = output / "Fig3a_bandwidth_noma_oma.csv"
    pd.DataFrame(rows).to_csv(fig3a_csv, index=False)

    # Fig. 3(b): total-power sweep.
    rows = []
    for index, power_w in enumerate(cfg.power_grid_w):
        noma, oma = _mc_mean(
            cfg,
            cfg.num_edge_servers,
            users_per_cluster,
            cfg.channel_bandwidth_hz,
            float(power_w),
            monte_carlo_trials,
            cfg.seed + 20_000 + index,
        )
        rows.append(
            {
                "total_power_w": float(power_w),
                "noma_total_throughput_mbps": noma / 1e6,
                "oma_total_throughput_mbps": oma / 1e6,
                "monte_carlo_trials": monte_carlo_trials,
            }
        )
    fig3b_csv = output / "Fig3b_power_noma_oma.csv"
    pd.DataFrame(rows).to_csv(fig3b_csv, index=False)

    # Fig. 4(a): number of subchannels/ESs, 20 UEs distributed uniformly.
    rows = []
    for index, clusters in enumerate(cfg.subchannel_grid):
        per_cluster = max(int(round(cfg.num_ues / int(clusters))), 1)
        noma, oma = _mc_mean(
            cfg,
            int(clusters),
            per_cluster,
            cfg.channel_bandwidth_hz,
            cfg.total_transmit_power_w,
            monte_carlo_trials,
            cfg.seed + 30_000 + index,
        )
        rows.append(
            {
                "num_subchannels": int(clusters),
                "users_per_subchannel": per_cluster,
                "noma_total_throughput_mbps": noma / 1e6,
                "oma_total_throughput_mbps": oma / 1e6,
                "monte_carlo_trials": monte_carlo_trials,
            }
        )
    fig4a_csv = output / "Fig4a_subchannels_noma_oma.csv"
    pd.DataFrame(rows).to_csv(fig4a_csv, index=False)

    # Fig. 4(b): UEs per subchannel, fixed K=5.
    rows = []
    for index, users in enumerate(cfg.users_per_subchannel_grid):
        noma, oma = _mc_mean(
            cfg,
            cfg.num_edge_servers,
            int(users),
            cfg.channel_bandwidth_hz,
            cfg.total_transmit_power_w,
            monte_carlo_trials,
            cfg.seed + 40_000 + index,
        )
        rows.append(
            {
                "users_per_subchannel": int(users),
                "num_subchannels": cfg.num_edge_servers,
                "noma_total_throughput_mbps": noma / 1e6,
                "oma_total_throughput_mbps": oma / 1e6,
                "monte_carlo_trials": monte_carlo_trials,
            }
        )
    fig4b_csv = output / "Fig4b_users_noma_oma.csv"
    pd.DataFrame(rows).to_csv(fig4b_csv, index=False)

    # Fig. 5: NOMA throughput for Eq. (46) power strategies.
    strategies = {
        "Equal": _equal_cluster_power,
        "Linear Increase": _linear_cluster_power,
        "Exponential Increase": _exponential_cluster_power,
    }
    rows = []
    for p_index, power_w in enumerate(cfg.power_grid_w):
        for s_index, (name, factory) in enumerate(strategies.items()):
            noma, _ = _mc_mean(
                cfg,
                cfg.num_edge_servers,
                users_per_cluster,
                cfg.channel_bandwidth_hz,
                float(power_w),
                monte_carlo_trials,
                cfg.seed + 50_000 + 100 * p_index + s_index,
                cluster_power_factory=factory,
            )
            rows.append(
                {
                    "total_power_w": float(power_w),
                    "strategy": name,
                    "noma_total_throughput_mbps": noma / 1e6,
                    "monte_carlo_trials": monte_carlo_trials,
                }
            )
    fig5_csv = output / "Fig5_power_allocation_noma.csv"
    pd.DataFrame(rows).to_csv(fig5_csv, index=False)

    plots = plot_noma_studies(
        fig3a_csv,
        fig3b_csv,
        fig4a_csv,
        fig4b_csv,
        fig5_csv,
        output,
    )
    return {
        "fig3a_csv": fig3a_csv,
        "fig3b_csv": fig3b_csv,
        "fig4a_csv": fig4a_csv,
        "fig4b_csv": fig4b_csv,
        "fig5_csv": fig5_csv,
        **plots,
    }


def _line_pair(ax, frame: pd.DataFrame, x: str) -> None:
    ax.plot(frame[x], frame["noma_total_throughput_mbps"], marker="o", label="NOMA")
    ax.plot(frame[x], frame["oma_total_throughput_mbps"], marker="o", label="OMA")
    ax.set_ylabel("Total Throughput (Mbps)")
    ax.legend()


def plot_noma_studies(
    fig3a_csv: str | Path,
    fig3b_csv: str | Path,
    fig4a_csv: str | Path,
    fig4b_csv: str | Path,
    fig5_csv: str | Path,
    output_dir: str | Path,
) -> Dict[str, Path]:
    output = Path(output_dir)
    plt.rcParams.update({"font.family": "DejaVu Serif", "font.size": 10})

    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.8))
    a = pd.read_csv(fig3a_csv)
    b = pd.read_csv(fig3b_csv)
    _line_pair(axes[0], a, "bandwidth_mhz")
    axes[0].set_xlabel("Bandwidth (MHz)")
    _line_pair(axes[1], b, "total_power_w")
    axes[1].set_xlabel("Transmit Power (W)")
    fig.tight_layout()
    fig3 = output / "Fig3_NOMA_vs_OMA_conditions.png"
    fig.savefig(fig3, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.8))
    a = pd.read_csv(fig4a_csv)
    b = pd.read_csv(fig4b_csv)
    _line_pair(axes[0], a, "num_subchannels")
    axes[0].set_xlabel("Number of Sub-channels")
    _line_pair(axes[1], b, "users_per_subchannel")
    axes[1].set_xlabel("Number of Users per Sub-channel")
    fig.tight_layout()
    fig4 = output / "Fig4_NOMA_vs_OMA_environment.png"
    fig.savefig(fig4, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    frame = pd.read_csv(fig5_csv)
    for strategy, subset in frame.groupby("strategy", sort=False):
        subset = subset.sort_values("total_power_w")
        ax.plot(
            subset["total_power_w"],
            subset["noma_total_throughput_mbps"],
            marker="o",
            label=strategy,
        )
    ax.set_xlabel("Total Transmission Power (W)")
    ax.set_ylabel("Total Throughput (Mbps)")
    ax.legend()
    fig.tight_layout()
    fig5 = output / "Fig5_NOMA_power_allocation.png"
    fig.savefig(fig5, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    return {"fig3_plot": fig3, "fig4_plot": fig4, "fig5_plot": fig5}
