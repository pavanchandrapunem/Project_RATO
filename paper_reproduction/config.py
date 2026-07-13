"""Configuration for the paper-faithful, no-GNN reproduction pipeline.

Only values explicitly reported in Hu et al. (IEEE TGCN, 2026) are marked
``reported_in_paper=True`` in the comments below.  Values that the paper does
not numerically disclose are intentionally grouped under the
``UNREPORTED / REQUIRED FOR NUMERICAL REPRODUCTION`` section so that they are
never confused with journal-specified parameters.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Sequence
import json


@dataclass
class PaperConfig:
    # ------------------------------------------------------------------
    # Reproducibility / execution
    # ------------------------------------------------------------------
    seed: int = 42
    device: str = "auto"  # auto | cpu | cuda
    deterministic_torch: bool = False
    torch_num_threads: int = 1
    torch_num_interop_threads: int = 1
    num_episodes: int = 1000
    steps_per_episode: int = 1
    evaluation_episodes: int = 100
    save_every: int = 50

    # ------------------------------------------------------------------
    # Topology and communication parameters reported in Section V-A
    # ------------------------------------------------------------------
    num_ues: int = 20
    num_edge_servers: int = 5
    num_cloud_servers: int = 1
    channel_bandwidth_hz: float = 20e6
    edge_cloud_rate_bps: float = 100e6
    total_transmit_power_w: float = 10.0
    channel_gain_db_min: float = -20.0
    channel_gain_db_max: float = -14.0
    gaussian_noise_power_w: float = 2e-12

    # ------------------------------------------------------------------
    # Computing parameters reported in Section V-A
    # ------------------------------------------------------------------
    ue_effective_capacitance: float = 1e-27
    ue_cpu_hz_min: float = 0.1e9
    ue_cpu_hz_max: float = 2.5e9
    edge_cpu_hz_min: float = 5e9
    edge_cpu_hz_max: float = 12e9
    edge_energy_per_cycle_j: float = 1e-9
    cloud_cpu_hz: float = 100e9

    # ------------------------------------------------------------------
    # Algorithm parameters reported in Table II
    # ------------------------------------------------------------------
    tau: float = 0.0003
    batch_size: int = 64
    gamma_discount: float = 0.99
    replay_capacity: int = 10_000
    epsilon_start: float = 1.0
    epsilon_end: float = 0.1
    epsilon_decay: float = 0.99

    # D3QN discretisation explicitly stated in Section V-B.3
    discrete_levels: int = 17

    # ------------------------------------------------------------------
    # Network sizes and optimiser values NOT numerically reported by paper.
    # They are implementation controls, not journal parameters.
    # ------------------------------------------------------------------
    actor_learning_rate: float = 3e-4
    critic_learning_rate: float = 1e-3
    dqn_learning_rate: float = 3e-4
    hidden_dim: int = 128
    gaussian_noise_std: float = 0.10
    updates_per_step: int = 1
    gradient_clip_actor: float = 0.5
    gradient_clip_critic: float = 1.0
    target_update_interval_dqn: int = 10

    # ------------------------------------------------------------------
    # UNREPORTED / REQUIRED FOR NUMERICAL REPRODUCTION
    # ------------------------------------------------------------------
    # The paper varies task data size in Figs. 8-10 but does not report a
    # data-to-CPU-cycle conversion.  This engineering default is isolated here.
    cycles_per_bit: float = 10.0

    # Paper states ES-ES links are fibre but gives only ES-CS=100 Mbps.
    edge_edge_rate_bps: float = 100e6

    # Authentication delay/energy and fibre-link powers are modelled in
    # Eqs. (12), (14), and (17), but no numerical values are disclosed.
    authentication_latency_s: float = 0.0
    authentication_energy_j: float = 0.0
    edge_edge_link_power_w: float = 0.0
    edge_cloud_link_power_w: float = 0.0

    # The cloud energy coefficient is not disclosed.  The default follows the
    # paper's stated per-cycle interpretation for ES energy.
    cloud_energy_per_cycle_j: float = 1e-9

    # DT deviation distribution is not numerically reported.
    dt_frequency_deviation_std_fraction: float = 0.05

    # Time-slot duration is needed to convert CPU frequency to per-slot capacity.
    slot_duration_s: float = 1.0

    # Initial/background ES occupancy and episode randomisation are not
    # specified. They are explicit here rather than hidden in environment code.
    initial_edge_load_ratio_min: float = 0.10
    initial_edge_load_ratio_max: float = 0.35
    inter_step_background_load_ratio_min: float = 0.05
    inter_step_background_load_ratio_max: float = 0.20
    inter_step_residual_load_fraction: float = 0.25
    resample_physical_heterogeneity_each_episode: bool = False

    # The paper gives each UE a lambda_k action but does not specify how
    # multiple UEs in one NOMA cluster combine their proposals.
    cluster_power_aggregation: str = "mean_member_preference"

    # Task latency and energy tolerances are not tabulated in the paper.
    latency_tolerance_s_min: float = 0.5
    latency_tolerance_s_max: float = 1.5
    energy_tolerance_multiplier: float = 1.20

    # Reward penalty coefficients are described but not numerically reported.
    latency_penalty_coefficient: float = 1.0
    load_balance_alpha: float = 0.2
    overload_penalty_per_server: float = 3.0

    # The paper's Section V-A calls e_k "energy per CPU cycle" although Eq. (21)
    # multiplies it by f^2.  "per_cycle" is dimensionally consistent with the
    # stated unit.  Set "literal_equation" to apply Eq. (21) verbatim.
    edge_energy_model: str = "per_cycle"  # per_cycle | literal_equation
    cloud_energy_model: str = "per_cycle"

    # ------------------------------------------------------------------
    # Experiment grids matching the axes shown in the paper
    # ------------------------------------------------------------------
    task_sizes_mb: Sequence[float] = field(
        default_factory=lambda: (30.0, 40.0, 50.0, 60.0)
    )
    bandwidth_grid_mhz: Sequence[float] = field(
        default_factory=lambda: (10.0, 15.0, 20.0, 25.0, 30.0)
    )
    power_grid_w: Sequence[float] = field(
        default_factory=lambda: (10.0, 15.0, 20.0, 25.0, 30.0)
    )
    subchannel_grid: Sequence[int] = field(
        default_factory=lambda: (2, 4, 6, 8, 10)
    )
    users_per_subchannel_grid: Sequence[int] = field(
        default_factory=lambda: (2, 3, 4, 5, 6)
    )

    # Default training task size for reward-convergence figures.
    training_task_size_mb: float = 40.0

    # Explicit list of fields not numerically disclosed by the journal.
    unreported_fields: Sequence[str] = field(
        default_factory=lambda: (
            "actor_learning_rate",
            "critic_learning_rate",
            "dqn_learning_rate",
            "hidden_dim",
            "gaussian_noise_std",
            "updates_per_step",
            "cycles_per_bit",
            "edge_edge_rate_bps",
            "authentication_latency_s",
            "authentication_energy_j",
            "edge_edge_link_power_w",
            "edge_cloud_link_power_w",
            "cloud_energy_per_cycle_j",
            "dt_frequency_deviation_std_fraction",
            "slot_duration_s",
            "initial_edge_load_ratio_min",
            "initial_edge_load_ratio_max",
            "inter_step_background_load_ratio_min",
            "inter_step_background_load_ratio_max",
            "inter_step_residual_load_fraction",
            "resample_physical_heterogeneity_each_episode",
            "cluster_power_aggregation",
            "latency_tolerance_s_min",
            "latency_tolerance_s_max",
            "energy_tolerance_multiplier",
            "latency_penalty_coefficient",
            "load_balance_alpha",
            "overload_penalty_per_server",
            "steps_per_episode",
            "deterministic_torch",
            "torch_num_threads",
            "torch_num_interop_threads",
        )
    )

    def validate(self) -> None:
        if self.num_ues <= 0 or self.num_edge_servers <= 0:
            raise ValueError("num_ues and num_edge_servers must be positive")
        if self.num_cloud_servers != 1:
            raise ValueError("The paper model contains exactly one cloud server")
        if self.discrete_levels < 2:
            raise ValueError("discrete_levels must be at least 2")
        if not 0.0 < self.tau <= 1.0:
            raise ValueError("tau must be in (0, 1]")
        if self.replay_capacity < self.batch_size:
            raise ValueError("replay_capacity must be >= batch_size")
        if self.edge_energy_model not in {"per_cycle", "literal_equation"}:
            raise ValueError("edge_energy_model must be per_cycle or literal_equation")
        if self.cloud_energy_model not in {"per_cycle", "literal_equation"}:
            raise ValueError("cloud_energy_model must be per_cycle or literal_equation")
        if self.latency_tolerance_s_min <= 0:
            raise ValueError("latency tolerances must be positive")
        if self.latency_tolerance_s_max < self.latency_tolerance_s_min:
            raise ValueError("latency_tolerance_s_max must be >= minimum")
        if self.torch_num_threads <= 0 or self.torch_num_interop_threads <= 0:
            raise ValueError("PyTorch thread counts must be positive")
        if not 0.0 <= self.initial_edge_load_ratio_min <= self.initial_edge_load_ratio_max:
            raise ValueError("Invalid initial edge-load ratio range")
        if not 0.0 <= self.inter_step_background_load_ratio_min <= self.inter_step_background_load_ratio_max:
            raise ValueError("Invalid inter-step background-load ratio range")
        if not 0.0 <= self.inter_step_residual_load_fraction <= 1.0:
            raise ValueError("inter_step_residual_load_fraction must be in [0, 1]")
        if self.cluster_power_aggregation != "mean_member_preference":
            raise ValueError("Only mean_member_preference aggregation is implemented")

    @property
    def continuous_action_dim_per_ue(self) -> int:
        # gamma + cluster-power preference + 3 association probabilities
        # + one collaborative-server probability per ES
        return 2 + 3 + self.num_edge_servers

    @property
    def discrete_action_count(self) -> int:
        # 17 gamma levels × 17 power levels × 3 modes × K target ESs
        return (
            self.discrete_levels
            * self.discrete_levels
            * 3
            * self.num_edge_servers
        )

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)

    def save_json(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as handle:
            json.dump(self.to_dict(), handle, indent=2)

    @classmethod
    def from_json(cls, path: str | Path) -> "PaperConfig":
        with Path(path).open("r", encoding="utf-8") as handle:
            data = json.load(handle)
        cfg = cls(**data)
        cfg.validate()
        return cfg

    def unreported_parameter_report(self) -> List[str]:
        report = []
        for name in self.unreported_fields:
            report.append(f"{name}={getattr(self, name)!r}")
        return report
