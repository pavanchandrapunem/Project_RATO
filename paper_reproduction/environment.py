"""Equation-driven cloud-edge-end environment for the journal reproduction.

This environment does not use the GNN and does not reinterpret EdgeSimPy
service migration as task offloading.  It directly implements the paper's
partial-offloading, NOMA, DT-deviation, latency, energy, load-balance, success,
and QoS equations.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple
import math
import numpy as np

from .config import PaperConfig


MODE_LOCAL_EDGE = 0
MODE_COLLAB_EDGE = 1
MODE_CLOUD = 2


@dataclass
class PaperActionBatch:
    """Decoded action for every UE."""

    gamma: np.ndarray          # [M], Eq. (1)-(4)
    power_preference: np.ndarray  # [M], aggregated to cluster lambda_k
    mode: np.ndarray           # [M], 0 local ES, 1 collaborative ES, 2 cloud
    target_edge: np.ndarray    # [M], collaborative target ES index
    raw: np.ndarray            # [M, A] or integer actions expanded for logging


class PaperRATOEnv:
    """Paper-specific multi-agent environment with one agent per UE."""

    VALID_VARIANTS = {
        "dt_maddpg",     # proposed: DT observation + load-balance reward
        "maddpg",        # no DT observation, no load-balance reward
        "ddpg",          # same physical environment as benchmark DDPG
        "d3qn",          # same physical environment as benchmark D3QN
        "madqn",         # same physical environment as benchmark MADQN
        "edge_only",     # Fig. 6 ablation, cloud action disabled
        "cloud_only",    # Fig. 6 ablation, all offloaded work goes to cloud
        "no_dt",         # Fig. 6 ablation, balance retained but DT bias hidden
    }

    def __init__(self, config: PaperConfig, variant: str = "dt_maddpg"):
        config.validate()
        if variant not in self.VALID_VARIANTS:
            raise ValueError(f"Unknown variant {variant!r}; expected {sorted(self.VALID_VARIANTS)}")

        self.cfg = config
        self.variant = variant
        self.rng = np.random.default_rng(config.seed)
        self.step_index = 0
        self.episode_index = 0
        self.task_size_mb = float(config.training_task_size_mb)

        self.M = config.num_ues
        self.K = config.num_edge_servers
        self.action_dim = config.continuous_action_dim_per_ue

        # Arrays are initialised in reset().
        self.local_edge = np.zeros(self.M, dtype=np.int64)
        self.channel_gain_db = np.zeros(self.M, dtype=np.float64)
        self.channel_gain = np.zeros(self.M, dtype=np.float64)
        self.ue_cpu_hz = np.zeros(self.M, dtype=np.float64)
        self.edge_cpu_hz = np.zeros(self.K, dtype=np.float64)
        self.cloud_cpu_hz = float(config.cloud_cpu_hz)
        self.dt_ue_delta_hz = np.zeros(self.M, dtype=np.float64)
        self.dt_edge_delta_hz = np.zeros(self.K, dtype=np.float64)
        self.dt_cloud_delta_hz = 0.0
        self.edge_capacity_cycles = np.zeros(self.K, dtype=np.float64)
        self.edge_used_cycles = np.zeros(self.K, dtype=np.float64)
        self.task_data_bits = np.zeros(self.M, dtype=np.float64)
        self.task_cpu_cycles = np.zeros(self.M, dtype=np.float64)
        self.latency_tolerance_s = np.zeros(self.M, dtype=np.float64)
        self.energy_tolerance_j = np.zeros(self.M, dtype=np.float64)
        self.w_time = np.zeros(self.M, dtype=np.float64)
        self.w_energy = np.zeros(self.M, dtype=np.float64)
        self.prev_lambda = np.full(self.K, 1.0 / self.K, dtype=np.float64)
        self._physical_heterogeneity_initialised = False

        # Determine observation dimension once using a reset.
        obs = self.reset(task_size_mb=self.task_size_mb, episode_seed=config.seed)
        self.observation_dim = int(obs.shape[1])

    # ------------------------------------------------------------------
    # Episode construction
    # ------------------------------------------------------------------

    def reset(
        self,
        task_size_mb: Optional[float] = None,
        episode_seed: Optional[int] = None,
    ) -> np.ndarray:
        if episode_seed is not None:
            self.rng = np.random.default_rng(int(episode_seed))
        self.step_index = 0
        self.episode_index += 1
        if task_size_mb is not None:
            self.task_size_mb = float(task_size_mb)
        if self.task_size_mb <= 0:
            raise ValueError("task_size_mb must be positive")

        if (
            not self._physical_heterogeneity_initialised
            or self.cfg.resample_physical_heterogeneity_each_episode
        ):
            # Uniform UE distribution among K ES coverage areas, as stated in V-A.
            local = np.arange(self.M, dtype=np.int64) % self.K
            self.rng.shuffle(local)
            self.local_edge = local

            self.channel_gain_db = self.rng.uniform(
                self.cfg.channel_gain_db_min,
                self.cfg.channel_gain_db_max,
                size=self.M,
            )
            self.channel_gain = np.power(10.0, self.channel_gain_db / 10.0)

            self.ue_cpu_hz = self.rng.uniform(
                self.cfg.ue_cpu_hz_min,
                self.cfg.ue_cpu_hz_max,
                size=self.M,
            )
            self.edge_cpu_hz = self.rng.uniform(
                self.cfg.edge_cpu_hz_min,
                self.cfg.edge_cpu_hz_max,
                size=self.K,
            )
            self.cloud_cpu_hz = float(self.cfg.cloud_cpu_hz)
            self._physical_heterogeneity_initialised = True

        self._sample_dt_deviations()

        self.edge_capacity_cycles = self.edge_cpu_hz * self.cfg.slot_duration_s
        # Heterogeneous background occupancy.  This is not specified by the
        # journal and is therefore controlled entirely by the configuration.
        initial_load_ratio = self.rng.uniform(
            self.cfg.initial_edge_load_ratio_min,
            self.cfg.initial_edge_load_ratio_max,
            size=self.K,
        )
        self.edge_used_cycles = initial_load_ratio * self.edge_capacity_cycles

        bits = self.task_size_mb * 1e6 * 8.0
        self.task_data_bits.fill(bits)
        self.task_cpu_cycles.fill(bits * self.cfg.cycles_per_bit)

        self.latency_tolerance_s = self.rng.uniform(
            self.cfg.latency_tolerance_s_min,
            self.cfg.latency_tolerance_s_max,
            size=self.M,
        )

        # Energy tolerance is derived from the all-local nominal execution
        # energy because E_m^max is required by Eq. (47) but not tabulated.
        local_reference = (
            self.task_cpu_cycles
            * self.cfg.ue_effective_capacitance
            * np.square(self.ue_cpu_hz)
        )
        self.energy_tolerance_j = np.maximum(
            local_reference * self.cfg.energy_tolerance_multiplier,
            1e-9,
        )
        self._derive_sensitivity_weights()

        self.prev_lambda = np.full(self.K, 1.0 / self.K, dtype=np.float64)
        return self._build_observations()

    def _sample_dt_deviations(self) -> None:
        std = self.cfg.dt_frequency_deviation_std_fraction
        self.dt_ue_delta_hz = self.rng.normal(0.0, std, self.M) * self.ue_cpu_hz
        self.dt_edge_delta_hz = self.rng.normal(0.0, std, self.K) * self.edge_cpu_hz
        self.dt_cloud_delta_hz = float(
            self.rng.normal(0.0, std) * self.cloud_cpu_hz
        )

    def _derive_sensitivity_weights(self) -> None:
        """Map heterogeneous tolerances to dimensionless weights.

        The paper states the rule qualitatively but does not provide a numeric
        mapping.  We use inverse population-normalised tolerance: stricter
        tolerance means larger sensitivity.
        """
        t_norm = self.latency_tolerance_s / max(
            float(np.mean(self.latency_tolerance_s)), 1e-12
        )
        e_norm = self.energy_tolerance_j / max(
            float(np.mean(self.energy_tolerance_j)), 1e-12
        )
        t_sens = 1.0 / np.maximum(t_norm, 1e-9)
        e_sens = 1.0 / np.maximum(e_norm, 1e-9)
        denom = np.maximum(t_sens + e_sens, 1e-12)
        self.w_time = t_sens / denom
        self.w_energy = e_sens / denom

    # ------------------------------------------------------------------
    # State space, Eq. (34)
    # ------------------------------------------------------------------

    def _variant_observes_dt(self) -> bool:
        # Algorithm-comparison baselines receive the same DT state so Fig. 7
        # isolates the learning algorithm. Only the explicit Fig. 6 no-DT
        # ablation masks deviation information.
        return self.variant != "no_dt"

    def _variant_uses_balance(self) -> bool:
        return self.variant in {"dt_maddpg", "edge_only", "cloud_only", "no_dt"}

    def _build_observations(self) -> np.ndarray:
        max_task_bits = max(self.cfg.task_sizes_mb) * 1e6 * 8.0
        max_task_cycles = max_task_bits * self.cfg.cycles_per_bit
        max_tolerance = max(self.cfg.latency_tolerance_s_max, 1e-9)
        max_ue_hz = max(self.cfg.ue_cpu_hz_max, 1.0)
        max_es_hz = max(self.cfg.edge_cpu_hz_max, 1.0)

        load_ratio = self.edge_used_cycles / np.maximum(
            self.edge_capacity_cycles, 1.0
        )
        remaining_ratio = np.clip(1.0 - load_ratio, 0.0, 1.0)

        if self._variant_observes_dt():
            ue_delta = self.dt_ue_delta_hz / max_ue_hz
            edge_delta = self.dt_edge_delta_hz / max_es_hz
            cloud_delta = np.array(
                [self.dt_cloud_delta_hz / max(self.cfg.cloud_cpu_hz, 1.0)],
                dtype=np.float64,
            )
        else:
            ue_delta = np.zeros(self.M, dtype=np.float64)
            edge_delta = np.zeros(self.K, dtype=np.float64)
            cloud_delta = np.zeros(1, dtype=np.float64)

        edge_global = np.concatenate(
            [
                self.edge_cpu_hz / max_es_hz,
                edge_delta,
                load_ratio,
                remaining_ratio,
                self.prev_lambda,
                np.array([self.cloud_cpu_hz / max(self.cfg.cloud_cpu_hz, 1.0)]),
                cloud_delta,
            ]
        )

        observations = []
        gain_range = max(
            self.cfg.channel_gain_db_max - self.cfg.channel_gain_db_min, 1e-9
        )
        for m in range(self.M):
            local_one_hot = np.zeros(self.K, dtype=np.float64)
            local_one_hot[self.local_edge[m]] = 1.0
            local_features = np.concatenate(
                [
                    np.array(
                        [
                            self.task_data_bits[m] / max(max_task_bits, 1.0),
                            self.task_cpu_cycles[m] / max(max_task_cycles, 1.0),
                            self.latency_tolerance_s[m] / max_tolerance,
                            self.energy_tolerance_j[m]
                            / max(float(np.max(self.energy_tolerance_j)), 1e-9),
                            self.w_time[m],
                            self.w_energy[m],
                            self.ue_cpu_hz[m] / max_ue_hz,
                            ue_delta[m],
                            (
                                self.channel_gain_db[m]
                                - self.cfg.channel_gain_db_min
                            )
                            / gain_range,
                        ],
                        dtype=np.float64,
                    ),
                    local_one_hot,
                ]
            )
            observations.append(np.concatenate([local_features, edge_global]))

        return np.asarray(observations, dtype=np.float32)

    # ------------------------------------------------------------------
    # Action decoding, Eq. (35) and Section IV-B softmax discretisation
    # ------------------------------------------------------------------

    def decode_continuous_actions(self, raw_actions: np.ndarray) -> PaperActionBatch:
        raw = np.asarray(raw_actions, dtype=np.float64)
        if raw.shape != (self.M, self.action_dim):
            raise ValueError(
                f"Expected raw actions {(self.M, self.action_dim)}, got {raw.shape}"
            )

        gamma = np.clip(raw[:, 0], 0.0, 1.0)
        power_pref = np.clip(raw[:, 1], 0.0, 1.0)
        mode_scores = raw[:, 2:5]
        target_scores = raw[:, 5 : 5 + self.K]

        if self.variant == "cloud_only":
            gamma = np.ones(self.M, dtype=np.float64)
            mode = np.full(self.M, MODE_CLOUD, dtype=np.int64)
        elif self.variant == "edge_only":
            mode = np.argmax(mode_scores[:, :2], axis=1).astype(np.int64)
        else:
            mode = np.argmax(mode_scores, axis=1).astype(np.int64)

        target = np.argmax(target_scores, axis=1).astype(np.int64)
        target = self._force_different_collaborative_target(mode, target, target_scores)

        return PaperActionBatch(
            gamma=gamma,
            power_preference=power_pref,
            mode=mode,
            target_edge=target,
            raw=raw.astype(np.float32),
        )

    def decode_discrete_actions(self, action_ids: np.ndarray) -> PaperActionBatch:
        action_ids = np.asarray(action_ids, dtype=np.int64).reshape(self.M)
        if np.any(action_ids < 0) or np.any(
            action_ids >= self.cfg.discrete_action_count
        ):
            raise ValueError("Discrete action ID outside configured action space")

        levels = self.cfg.discrete_levels
        ids = action_ids.copy()
        target = ids % self.K
        ids //= self.K
        mode = ids % 3
        ids //= 3
        power_idx = ids % levels
        ids //= levels
        gamma_idx = ids % levels

        gamma = gamma_idx.astype(np.float64) / float(levels - 1)
        power_pref = power_idx.astype(np.float64) / float(levels - 1)

        if self.variant == "cloud_only":
            gamma.fill(1.0)
            mode.fill(MODE_CLOUD)
        elif self.variant == "edge_only":
            mode = np.where(mode == MODE_CLOUD, MODE_LOCAL_EDGE, mode)

        # There are no target scores in discrete actions.  Move a collaborative
        # action aimed at its local ES to the next ES deterministically.
        same = (mode == MODE_COLLAB_EDGE) & (target == self.local_edge)
        target[same] = (target[same] + 1) % self.K

        raw = np.zeros((self.M, self.action_dim), dtype=np.float32)
        raw[:, 0] = gamma
        raw[:, 1] = power_pref
        raw[np.arange(self.M), 2 + mode] = 1.0
        raw[np.arange(self.M), 5 + target] = 1.0

        return PaperActionBatch(
            gamma=gamma,
            power_preference=power_pref,
            mode=mode.astype(np.int64),
            target_edge=target.astype(np.int64),
            raw=raw,
        )

    def _force_different_collaborative_target(
        self,
        mode: np.ndarray,
        target: np.ndarray,
        target_scores: np.ndarray,
    ) -> np.ndarray:
        target = target.copy()
        for m in range(self.M):
            if mode[m] != MODE_COLLAB_EDGE or target[m] != self.local_edge[m]:
                continue
            order = np.argsort(target_scores[m])[::-1]
            replacement = next(
                (int(k) for k in order if int(k) != int(self.local_edge[m])),
                int((self.local_edge[m] + 1) % self.K),
            )
            target[m] = replacement
        return target

    # ------------------------------------------------------------------
    # Environment transition and paper equations
    # ------------------------------------------------------------------

    def step(self, actions: PaperActionBatch) -> Tuple[np.ndarray, np.ndarray, bool, Dict[str, object]]:
        if actions.gamma.shape != (self.M,):
            raise ValueError("Action batch does not match number of UEs")

        # Eq. (7): aggregate UE preferences to K cluster coefficients and
        # normalise so sum_k lambda_k = 1 (constraint 33g).
        if self.cfg.cluster_power_aggregation != "mean_member_preference":
            raise ValueError(
                f"Unsupported cluster aggregation {self.cfg.cluster_power_aggregation!r}"
            )
        cluster_score = np.zeros(self.K, dtype=np.float64)
        for k in range(self.K):
            members = np.where(self.local_edge == k)[0]
            cluster_score[k] = (
                float(np.mean(actions.power_preference[members]))
                if members.size
                else 0.0
            )
        cluster_score = np.maximum(cluster_score, 1e-8)
        lambda_k = cluster_score / float(np.sum(cluster_score))
        self.prev_lambda = lambda_k.copy()

        rates_bps, effective_ue_tx_power = self._noma_rates(lambda_k)

        D = self.task_data_bits
        C = self.task_cpu_cycles
        gamma = np.clip(actions.gamma, 0.0, 1.0)
        D_off = gamma * D
        C_off = gamma * C
        C_local = (1.0 - gamma) * C

        ue_freq_actual = np.maximum(self.ue_cpu_hz + self.dt_ue_delta_hz, 1.0)
        edge_freq_actual = np.maximum(self.edge_cpu_hz + self.dt_edge_delta_hz, 1.0)
        cloud_freq_actual = max(self.cloud_cpu_hz + self.dt_cloud_delta_hz, 1.0)

        # Eq. (18)-(19): local execution.
        T_local = C_local / ue_freq_actual
        E_local = (
            C_local
            * self.cfg.ue_effective_capacitance
            * np.square(ue_freq_actual)
        )

        T_edge_path = np.zeros(self.M, dtype=np.float64)
        T_cloud_path = np.zeros(self.M, dtype=np.float64)
        E_trans = np.zeros(self.M, dtype=np.float64)
        E_edge = np.zeros(self.M, dtype=np.float64)
        E_cloud = np.zeros(self.M, dtype=np.float64)
        selected_edge = np.full(self.M, -1, dtype=np.int64)
        offload_attempt = gamma > 1e-6
        offload_success = np.ones(self.M, dtype=np.float64)

        remaining_before = np.maximum(
            self.edge_capacity_cycles - self.edge_used_cycles, 0.0
        )

        # Process larger offloaded loads first so the capacity test is
        # deterministic and independent of Python object order.
        order = np.argsort(C_off)[::-1]
        for m in order:
            local_k = int(self.local_edge[m])
            mode = int(actions.mode[m])
            T_up = D_off[m] / max(rates_bps[m], 1.0)  # Eq. (10)
            ue_tx_energy = effective_ue_tx_power[m] * T_up

            if mode == MODE_CLOUD:
                # Eqs. (15)-(17), (26)-(31)
                T_backhaul = D_off[m] / max(self.cfg.edge_cloud_rate_bps, 1.0)
                T_exec_cloud = C_off[m] / cloud_freq_actual
                T_cloud_path[m] = T_up + T_backhaul + T_exec_cloud
                T_edge_path[m] = T_up
                E_trans[m] = (
                    ue_tx_energy
                    + self.cfg.edge_cloud_link_power_w * T_backhaul
                )
                E_cloud[m] = self._server_execution_energy(
                    C_off[m],
                    cloud_freq_actual,
                    self.cfg.cloud_energy_per_cycle_j,
                    self.cfg.cloud_energy_model,
                )
                selected_edge[m] = local_k  # relay ES
                offload_success[m] = 1.0
                continue

            if mode == MODE_COLLAB_EDGE:
                target_k = int(actions.target_edge[m])
                T_mig = (
                    D_off[m] / max(self.cfg.edge_edge_rate_bps, 1.0)
                    + self.cfg.authentication_latency_s
                )
                migration_energy = (
                    self.cfg.edge_edge_link_power_w
                    * D_off[m]
                    / max(self.cfg.edge_edge_rate_bps, 1.0)
                    + self.cfg.authentication_energy_j
                )
            else:
                target_k = local_k
                T_mig = 0.0
                migration_energy = 0.0

            selected_edge[m] = target_k
            remaining = max(
                self.edge_capacity_cycles[target_k]
                - self.edge_used_cycles[target_k],
                0.0,
            )
            # Paper's Fig. 9 definition: failure if task load exceeds 120% of
            # remaining ES capacity.
            success = C_off[m] <= 1.2 * remaining + 1e-9
            offload_success[m] = 1.0 if success else 0.0

            # The load-balance and overload terms evaluate the complete
            # proposed allocation, including infeasible attempts. This allows
            # ratio_k > 1 and therefore activates eta_over as in Eq. (39).
            self.edge_used_cycles[target_k] += C_off[m]

            T_exec_edge = C_off[m] / edge_freq_actual[target_k]
            T_edge_path[m] = T_up + T_mig + T_exec_edge
            E_trans[m] = ue_tx_energy + migration_energy
            E_edge[m] = self._server_execution_energy(
                C_off[m],
                edge_freq_actual[target_k],
                self.cfg.edge_energy_per_cycle_j,
                self.cfg.edge_energy_model,
            )

        # Eq. (29): parallel local / edge / cloud completion time.
        total_latency = np.maximum.reduce([T_local, T_edge_path, T_cloud_path])
        total_energy = E_trans + E_local + E_edge + E_cloud  # Eq. (31)

        load_ratio = self.edge_used_cycles / np.maximum(
            self.edge_capacity_cycles, 1.0
        )
        balance_variance = float(np.var(load_ratio))  # Eqs. (37)-(38)
        overload_count = int(np.count_nonzero(load_ratio > 1.0))
        if self._variant_uses_balance():
            eta_balance = -(
                self.cfg.load_balance_alpha * balance_variance
                + self.cfg.overload_penalty_per_server * overload_count
            )
        else:
            eta_balance = 0.0

        eta_time = -self.cfg.latency_penalty_coefficient * np.maximum(
            0.0,
            total_latency - self.latency_tolerance_s,
        ) / np.maximum(self.latency_tolerance_s, 1e-9)

        # Eq. (36): negative weighted latency-energy cost + penalties.
        rewards = -(
            self.w_time * total_latency + self.w_energy * total_energy
        ) + eta_time + eta_balance

        qos = (
            total_latency / np.maximum(total_energy, 1e-12)
        ) / (
            self.latency_tolerance_s
            / np.maximum(self.energy_tolerance_j, 1e-12)
        )  # Eq. (47)

        self.step_index += 1
        done = self.step_index >= self.cfg.steps_per_episode

        # For multi-step episodes, completed work leaves the servers and a
        # small background load remains.  This does not affect the default
        # one-slot reproduction setting.
        if not done:
            background = self.rng.uniform(
                self.cfg.inter_step_background_load_ratio_min,
                self.cfg.inter_step_background_load_ratio_max,
                size=self.K,
            )
            self.edge_used_cycles = (
                self.edge_used_cycles * self.cfg.inter_step_residual_load_fraction
                + background * self.edge_capacity_cycles
            )
            self._sample_dt_deviations()

        next_obs = self._build_observations()
        attempts = int(np.count_nonzero(offload_attempt))
        successes = int(np.count_nonzero(offload_success[offload_attempt] > 0.5))
        success_rate = successes / attempts if attempts else 1.0

        info: Dict[str, object] = {
            "latency_s": total_latency.astype(np.float64),
            "energy_j": total_energy.astype(np.float64),
            "qos": qos.astype(np.float64),
            "offload_attempt": offload_attempt.astype(bool),
            "offload_success": offload_success.astype(np.float64),
            "offload_success_rate": float(success_rate),
            "load_ratio": load_ratio.astype(np.float64),
            "load_variance": balance_variance,
            "overload_count": overload_count,
            "eta_balance": float(eta_balance),
            "eta_time": eta_time.astype(np.float64),
            "noma_rate_bps": rates_bps.astype(np.float64),
            "noma_sum_rate_bps": float(np.sum(rates_bps)),
            "cluster_power_coefficients": lambda_k.astype(np.float64),
            "selected_edge": selected_edge,
            "mode": actions.mode.copy(),
            "gamma": gamma.copy(),
            "remaining_edge_cycles_before": remaining_before,
        }
        return next_obs, rewards.astype(np.float32), done, info

    def _noma_rates(self, lambda_k: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Implement Eqs. (6)-(10) for all NOMA clusters."""
        rates = np.zeros(self.M, dtype=np.float64)
        tx_power = np.zeros(self.M, dtype=np.float64)

        active_clusters = max(
            sum(1 for k in range(self.K) if np.any(self.local_edge == k)),
            1,
        )
        cluster_bandwidth_hz = self.cfg.channel_bandwidth_hz / active_clusters
        for k in range(self.K):
            members = np.where(self.local_edge == k)[0]
            if members.size == 0:
                continue
            p_k = float(lambda_k[k] * self.cfg.total_transmit_power_w)
            # Ascending channel gain, as specified before Eq. (6).
            ordered = members[np.argsort(self.channel_gain[members])]
            gains = self.channel_gain[ordered]
            gain_sum = max(float(np.sum(gains)), 1e-30)
            for position, m in enumerate(ordered):
                interference = p_k * float(np.sum(gains[:position]))
                signal = gains[position] * p_k
                sinr = signal / (self.cfg.gaussian_noise_power_w + interference)
                rates[m] = cluster_bandwidth_hz * math.log2(1.0 + max(sinr, 0.0))
                # Eq. (14) allocates effective UE power in proportion to gain.
                tx_power[m] = p_k * gains[position] / gain_sum
        return rates, tx_power

    @staticmethod
    def _server_execution_energy(
        cycles: float,
        frequency_hz: float,
        coefficient: float,
        model: str,
    ) -> float:
        if model == "per_cycle":
            return float(cycles * coefficient)
        if model == "literal_equation":
            return float(cycles * coefficient * frequency_hz * frequency_hz)
        raise ValueError(f"Unsupported energy model {model!r}")
