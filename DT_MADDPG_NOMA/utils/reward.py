# =============================================================================
# utils/reward.py
# Reward function for DT-GNN-MADDPG-NOMA.
#
# Implements paper Equations 36–39:
#   R_m(t) = -(w_time · T_m + w_energy · E_m) + η_time + η_balance
#
# Where:
#   T_m   = max(T_local, T_edge, T_cloud)      total task latency
#   E_m   = E_trans + E_local + E_edge         total energy
#   η_time    = penalty for SLA violation
#   η_balance = penalty for unequal server load
# =============================================================================

import numpy as np

from configs.config import (
    W_TIME, W_ENERGY, ALPHA_BALANCE, OVERLOAD_PENALTY, LATENCY_PENALTY,
    UE_TX_POWER_W, ES_ENERGY_EFF, CS_ENERGY_EFF, BACKHAUL_BW,
    UE_CPU_FREQ_MIN_HZ, UE_CPU_FREQ_MAX_HZ,
    EDGE_CPU_FREQ_MIN_HZ, EDGE_CPU_FREQ_MAX_HZ, CLOUD_CPU_FREQ_HZ,
    UE_SWITCHED_CAPACITANCE, TOTAL_TRANSMISSION_POWER_W, REWARD_SCALE
)
from env.edge_server import load_variance, count_overloaded
from env.user_equipment import get_task, get_latency_budget, get_sensitivity_weights


# ── Internal latency helpers ──────────────────────────────────────────────────

def _exec_lat(cpu_cycles: float, freq: float, bias: float = 0.0) -> float:
    return cpu_cycles / max(freq + bias, 1.0)

def _upload_lat(data_bits: float, rate_bps: float) -> float:
    return data_bits / max(rate_bps, 1.0)

def _backhaul_lat(data_bits: float) -> float:
    return data_bits / max(BACKHAUL_BW, 1.0)


def _ue_freq(agent_id: int) -> float:
    span = UE_CPU_FREQ_MAX_HZ - UE_CPU_FREQ_MIN_HZ
    return UE_CPU_FREQ_MIN_HZ + span * ((agent_id % 20) / 19.0)


def _edge_freq(es_idx: int) -> float:
    span = EDGE_CPU_FREQ_MAX_HZ - EDGE_CPU_FREQ_MIN_HZ
    return EDGE_CPU_FREQ_MIN_HZ + span * ((es_idx % 5) / 4.0)


def _remote_destination(action: "np.ndarray") -> str:
    """
    Convert paper destination indicators into one discrete remote destination.

    Scores are:
      associated edge: residual score 1 - max(xi_kk, xi_cs)
      collaborative edge: xi_kk actor output
      cloud: xi_cs actor output
    """
    xi_kk = float(np.clip(action[2], 0.0, 1.0))
    xi_cs = float(np.clip(action[3], 0.0, 1.0))
    associated = 1.0 - max(xi_kk, xi_cs)
    idx = int(np.argmax([associated, xi_kk, xi_cs]))
    return ("associated_edge", "collaborative_edge", "cloud")[idx]


# ── Per-agent reward ──────────────────────────────────────────────────────────

def compute_reward(
    agent_id:       int,
    action:         "np.ndarray",   # [gamma, lambda_k, xi_kk, xi_cs, sel_0..K-1]
    digital_twin,                   # DigitalTwin instance
    es_idx:         int,            # index into DT._es_list assigned to this agent
) -> float:
    """
    Compute scalar reward for one agent given its action vector.

    Action layout:
      action[0]  gamma    ∈ [0,1]  task offloading ratio
      action[1]  lambda_k ∈ [0,1]  NOMA power coefficient
      action[2]  xi_kk   ∈ [0,1]  collaborative-ES destination score
      action[3]  xi_cs   ∈ [0,1]  cloud destination score
      action[4:] sel     ∈ [0,1]  soft server selection logits

    Returns:
      float : reward value (higher = better)
    """
    return compute_reward_detail(agent_id, action, digital_twin, es_idx)["reward"]


def compute_reward_detail(
    agent_id:       int,
    action:         "np.ndarray",
    digital_twin,
    es_idx:         int,
) -> dict:
    """Return reward plus task-execution diagnostics for one UE."""
    dt = digital_twin

    # ── Parse action ──────────────────────────────────────────────────────────
    gamma  = float(np.clip(action[0], 0.0, 1.0))
    noma_lambda = float(np.clip(action[1], 0.0, 1.0)) if len(action) > 1 else 0.0
    destination = _remote_destination(action)

    # ── Task parameters ───────────────────────────────────────────────────────
    task = get_task(agent_id)
    D_m, C_m = task["data_bits"], task["cpu_cycles"]
    task_size_bytes = D_m / 8.0

    # Split into local vs offloaded portions
    D_off   = gamma * D_m
    C_off   = gamma * C_m
    D_local = (1.0 - gamma) * D_m
    C_local = (1.0 - gamma) * C_m

    # Latency deadline from EdgeSimPy User SLA
    user = dt.get_user(agent_id)
    T_max = get_latency_budget(user, agent_id) if user is not None else 0.5
    w_time, w_energy = get_sensitivity_weights(agent_id)

    # DT bias (Δf) for this edge server
    dt_bias = float(dt._bias[es_idx]) if es_idx < len(dt._bias) else 0.0

    # ── Latency ───────────────────────────────────────────────────────────────

    # 1. Local computation
    f_local = _ue_freq(agent_id)
    f_edge = _edge_freq(es_idx)
    T_local = _exec_lat(C_local, f_local)

    # 2. Edge computation (upload + execute on edge server)
    user_id  = user.id if user else agent_id
    es       = dt.get_edge_server(es_idx)
    es_id    = es.id if es else -1
    rate_bps = dt.get_upload_rate(user_id, es_id)
    T_up     = _upload_lat(D_off, rate_bps)
    T_exec_e = _exec_lat(C_off, f_edge, dt_bias)
    T_edge = T_up + T_exec_e if destination != "cloud" else 0.0

    # 3. Cloud computation (upload + backhaul + execute on cloud)
    if destination == "cloud":
        T_bh    = _backhaul_lat(D_off)
        T_exec_c = _exec_lat(C_off, CLOUD_CPU_FREQ_HZ)
        T_cloud = T_up + T_bh + T_exec_c
        T_remote_exec = T_bh + T_exec_c
    else:
        T_cloud = 0.0
        T_remote_exec = T_exec_e

    # Total latency = bottleneck across parallel paths (Eq. 29)
    T_m = max(T_local, T_edge, T_cloud)

    # ── Energy ────────────────────────────────────────────────────────────────

    # Transmission energy  E_trans = P_tx · T_upload
    E_trans = UE_TX_POWER_W * T_up

    # Local execution energy (Eq. 20)
    E_local = UE_SWITCHED_CAPACITANCE * C_local * (f_local ** 2)

    # Edge execution energy (Eq. 21)
    E_edge = 0.0 if destination == "cloud" else ES_ENERGY_EFF * C_off * (f_edge ** 2)

    # Cloud execution energy (Eq. 27)
    E_cloud = CS_ENERGY_EFF * C_off * (CLOUD_CPU_FREQ_HZ ** 2) \
        if destination == "cloud" else 0.0

    E_m = E_trans + E_local + E_edge + E_cloud

    # ── Penalties ─────────────────────────────────────────────────────────────

    # SLA violation penalty  η_time  (Eq. 37)
    eta_time = -LATENCY_PENALTY * max(0.0, T_m - T_max) / max(T_max, 1e-6)

    # Load-balance penalty  η_balance  (Eq. 38–39)
    es_list   = [dt.get_edge_server(i) for i in range(dt.num_edge_servers())
                 if dt.get_edge_server(i) is not None]
    var       = load_variance(es_list)
    n_over    = count_overloaded(es_list)
    eta_bal   = -(ALPHA_BALANCE * var + OVERLOAD_PENALTY * n_over)

    # ── Final reward (Eq. 36) ─────────────────────────────────────────────────
    raw_physical_cost = float(w_time * T_m + w_energy * E_m)
    unscaled_reward = float(-raw_physical_cost + eta_time + eta_bal)
    scaled_reward = unscaled_reward / max(REWARD_SCALE, 1e-12)
    return {
        "agent_id": agent_id,
        "task_size_bytes": float(task_size_bytes),
        "task_size_MB": float(task["data_MB"]),
        "cpu_cycles": float(C_m),
        "gamma": gamma,
        "local_fraction": float(1.0 - gamma),
        "offloaded_fraction": gamma,
        "destination": destination,
        "noma_lambda": noma_lambda,
        "allocated_transmission_power": float(noma_lambda * TOTAL_TRANSMISSION_POWER_W),
        "upload_rate": float(rate_bps),
        "upload_latency": float(T_up),
        "local_execution_latency": float(T_local),
        "remote_execution_latency": float(T_remote_exec),
        "edge_execution_latency": float(T_exec_e),
        "cloud_execution_latency": float(T_cloud),
        "total_latency": float(T_m),
        "total_energy": float(E_m),
        "sla_deadline": float(T_max),
        "sla_success": bool(T_m <= T_max),
        "raw_physical_cost": raw_physical_cost,
        "unscaled_reward": unscaled_reward,
        "reward": float(scaled_reward),
    }


# ── Vectorised helper ─────────────────────────────────────────────────────────

def compute_all_rewards(
    actions:  list,
    digital_twin,
    es_assignments: list,
) -> list:
    """
    Compute rewards for all agents at once.
    Args:
        actions        : list of np.ndarray, one per agent
        digital_twin   : DigitalTwin instance
        es_assignments : list of int, edge-server index per agent
    Returns:
        list of float
    """
    return [
        compute_reward(i, actions[i], digital_twin, es_assignments[i])
        for i in range(len(actions))
    ]


def compute_all_reward_details(
    actions:  list,
    digital_twin,
    es_assignments: list,
) -> list:
    """Compute detailed reward diagnostics for all agents."""
    return [
        compute_reward_detail(i, actions[i], digital_twin, es_assignments[i])
        for i in range(len(actions))
    ]
