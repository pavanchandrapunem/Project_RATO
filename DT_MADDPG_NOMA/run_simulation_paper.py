# =============================================================================
# DT_MADDPG_NOMA/run_simulation_paper.py
# DT-MADDPG-NOMA — Exact Paper Implementation (NO GNN)
#
# This file reproduces the paper's original DT-MADDPG-NOMA system exactly,
# without the GNN encoder extension.
#
# Difference from run_simulation.py:
#   - NO gnn_encoder.py import
#   - NO GNNEncoder instantiation
#   - State vector = raw edge-server features concatenated with UE local
#     features (exactly as the paper describes in Section IV-A)
#   - Checkpoint saved as maddpg_paper_checkpoint.pt (separate from GNN run)
#   - Results saved to results_paper/ folder (separate from GNN results)
#
# HOW TO RUN (from the EdgeAISIM root directory):
#
#   cd ~/Desktop/EdgeAISIM
#   conda activate edge_env
#   python DT_MADDPG_NOMA/run_simulation_paper.py
#
# Optional flags:
#   --dataset   sample_dataset3.json    (default)
#   --episodes  1000                    (paper used 1000)
#   --steps     1000                    (paper used 1000)
#   --eval                              load checkpoint, no training
#   --checkpoint maddpg_paper_checkpoint.pt
#
# Paper state vector per agent (Section IV-A):
#   [ cpu_free_0..K-1,          K values — each ES CPU availability
#     mem_free_0..K-1,          K values — each ES memory availability
#     disk_free_0..K-1,         K values — each ES disk availability
#     power_norm_0..K-1,        K values — each ES power (normalised)
#     load_ratio_0..K-1,        K values — each ES CPU load ratio
#     task_data_norm,           1 value  — UE task data size
#     task_cpu_norm,            1 value  — UE task CPU demand
#     latency_budget_norm,      1 value  — UE SLA deadline
#     remaining_power_norm,     1 value  — UE energy proxy
#     w_time,                   1 value  — latency sensitivity weight
#     w_energy ]                1 value  — energy sensitivity weight
#
#   Total = 5*K + 6   (K = number of edge servers)
#
# Outputs (written to results_paper/):
#   • DT_MADDPG_NOMA_paper_training_results.csv
#   • Fig7_reward_convergence.png
#   • Fig8_load_balancing.png
#   • Fig9_offloading_success.png
#   • Fig10_QoS_cost_tolerance.png
#   • convergence.png
#   • reward_ep<N>.png
#   • power_ep<N>.png
#   • es_power_ep<N>.png
#   • maddpg_paper_checkpoint.pt
# =============================================================================

import sys
import os
import argparse
from datetime import datetime
import numpy as np
import torch
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ── Path setup ────────────────────────────────────────────────────────────────
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PKG  = os.path.dirname(os.path.abspath(__file__))
for p in (ROOT, PKG):
    if p not in sys.path:
        sys.path.insert(0, p)

# ── EdgeSimPy ─────────────────────────────────────────────────────────────────
from edge_sim_py import (
    Simulator, EdgeServer, NetworkSwitch, NetworkLink,
    Service, User, BaseStation
)

# ── Project modules (NO gnn_encoder import) ───────────────────────────────────
from env.digital_twin        import DigitalTwin
from env.edge_server         import load_variance, count_overloaded
from env.user_equipment      import get_task, get_latency_budget, get_sensitivity_weights
from agents.maddpg           import MADDPGController
from utils.reward            import compute_all_reward_details
from utils.metrics_collector import MetricsCollector
from utils.training_diagnostics import (
    EpisodeDiagnostics, controller_changed, controller_snapshots,
    print_episode_diagnostics, append_episode_diagnostics_csv
)
from utils.unit_audit import print_unit_audit
from configs.config import (
    SIMULATION_STEPS, NUM_EPISODES, DATASET_FILE, LOG_INTERVAL, EVAL_MODE,
    BANDWIDTH_HZ, NUM_UES, NUM_EDGE_SERVERS, NUM_CLOUD_SERVERS,
    TOTAL_TRANSMISSION_POWER_W, EDGE_CLOUD_RATE_BPS, RANDOM_SEED,
    TASK_DATA_SIZES_MB, paper_reported_summary,
    implementation_assumption_summary
)

# ── Paper-specific output paths (separate from GNN run) ──────────────────────
RUN_TIMESTAMP   = datetime.now().strftime("%Y%m%d_%I-%M-%S_%p_%f").lower()
RESULTS_DIR     = os.path.join(os.getcwd(), "results_paper", RUN_TIMESTAMP)
CHECKPOINT_PATH = "maddpg_paper_checkpoint.pt"

# ── CLI arguments ─────────────────────────────────────────────────────────────
parser = argparse.ArgumentParser(
    description="DT-MADDPG-NOMA exact paper implementation (no GNN)"
)
parser.add_argument("--dataset",    default=DATASET_FILE)
parser.add_argument("--episodes",   type=int, default=NUM_EPISODES)
parser.add_argument("--steps",      type=int, default=SIMULATION_STEPS)
parser.add_argument("--eval",       action="store_true", default=EVAL_MODE)
parser.add_argument("--checkpoint", default=CHECKPOINT_PATH)
args, _ = parser.parse_known_args()
np.random.seed(RANDOM_SEED)
torch.manual_seed(RANDOM_SEED)

# ── Module-level singletons ───────────────────────────────────────────────────
_dt:      DigitalTwin      = None
_maddpg:  MADDPGController = None
_metrics: MetricsCollector = MetricsCollector(
    csv_filename="DT_MADDPG_NOMA_paper_training_results.csv",
    include_gnn_scheme=False,
)

# ── Per-episode step buffers ──────────────────────────────────────────────────
_prev_states:  list = None
_prev_actions: list = None
_es_assign:    list = []
_step_rewards: list = []
_power_log:    list = []
_episode_diag: EpisodeDiagnostics = EpisodeDiagnostics()

# Agent state dimension is computed once after simulator loads
# = 5 * num_edge_servers + 6 local UE features
_AGENT_STATE_DIM: int = 0


# =============================================================================
# Paper state vector builder
# Replaces the GNN-encoded state from run_simulation.py.
# Directly concatenates raw edge server resource features + UE local features.
# This matches Section IV-A of the paper exactly.
# =============================================================================

def _build_state_paper(agent_id: int) -> np.ndarray:
    """
    Build the raw feature state vector for agent agent_id.

    Paper state space (Section IV-A, Eq. 30):
      s_m(t) = { x_k(t) for all k=1..K,  local UE features }

    where x_k(t) per edge server k:
      - cpu_free_ratio   = (cpu - cpu_demand) / cpu
      - mem_free_ratio   = (memory - memory_demand) / memory
      - disk_free_ratio  = (disk - disk_demand) / disk
      - power_norm       = power_consumption / 300.0
      - load_ratio       = cpu_demand / cpu

    Local UE features (6 values):
      - task_data_norm
      - task_cpu_norm
      - latency_budget_norm
      - remaining_power_norm
      - w_time
      - w_energy

    Returns:
        np.ndarray of shape [5*K + 6]
    """
    es_list = list(EdgeServer.all())
    K       = len(es_list)

    # ── Per-ES feature vectors ────────────────────────────────────────────────
    cpu_free  = np.zeros(K, dtype=np.float32)
    mem_free  = np.zeros(K, dtype=np.float32)
    disk_free = np.zeros(K, dtype=np.float32)
    pwr_norm  = np.zeros(K, dtype=np.float32)
    load_rat  = np.zeros(K, dtype=np.float32)

    for k, es in enumerate(es_list):
        cpu_free[k]  = max(es.cpu    - es.cpu_demand,    0.0) / max(es.cpu,    1.0)
        mem_free[k]  = max(es.memory - es.memory_demand, 0.0) / max(es.memory, 1.0)
        disk_free[k] = max(es.disk   - es.disk_demand,   0.0) / max(es.disk,   1.0)
        pwr_norm[k]  = es.get_power_consumption() / 300.0
        load_rat[k]  = es.cpu_demand / max(es.cpu, 1.0)

    # ── Local UE features ─────────────────────────────────────────────────────
    user = _dt.get_user(agent_id)

    if user is not None:
        lat_budget = get_latency_budget(user, agent_id) # seconds
        # user.delays values can be None before the first tick — default to 0
        raw_delay  = list(user.delays.values())[0] if user.delays else None
        cur_delay  = float(raw_delay) / 1000.0 if raw_delay is not None else 0.0
        task       = get_task(agent_id)
        data_norm  = task["data_MB"] / max(TASK_DATA_SIZES_MB)
        cpu_norm   = (task["cpu_cycles"] / 1e9) / 10.0 # normalise by 10 Gcycles
        rem_power  = max(0.0, 1.0 - cur_delay / max(lat_budget, 1e-6))
        w_time, w_energy = get_sensitivity_weights(agent_id)
    else:
        lat_budget = 0.5
        data_norm  = 0.5
        cpu_norm   = 0.3
        rem_power  = 1.0
        w_time     = 0.5
        w_energy   = 0.5

    local = np.array(
        [data_norm, cpu_norm, lat_budget, rem_power, w_time, w_energy],
        dtype=np.float32
    )

    # ── Concatenate: [cpu_free | mem_free | disk_free | pwr | load | local] ──
    return np.concatenate([cpu_free, mem_free, disk_free,
                           pwr_norm, load_rat, local])


# =============================================================================
# EdgeSimPy custom collect method
# =============================================================================

def custom_collect_method(self) -> dict:
    return {
        "Instance ID":       self.id,
        "Power Consumption": self.get_power_consumption(),
    }


def _repair_user_request_state() -> int:
    """
    Ensure EdgeSimPy users have the initial making_requests timestep.

    EdgeSimPy rebuilds future request keys during User.step(), but after
    dataset loading it relies on the serialized User.making_requests state for
    the current timestep. Some exported/generated datasets omit that initial
    key, which makes User.step() fail before it can create future entries.
    """
    repaired = 0
    for user in User.all():
        for app in user.applications:
            app_id = str(app.id)
            access_pattern = user.access_patterns.get(app_id)
            if access_pattern is None or not access_pattern.history:
                continue

            first_access = access_pattern.history[-1]
            start = int(first_access.get("start", 1))

            user.making_requests.setdefault(app_id, {})
            for tick in range(1, start):
                if str(tick) not in user.making_requests[app_id]:
                    user.making_requests[app_id][str(tick)] = False
                    repaired += 1
            if str(start) not in user.making_requests[app_id]:
                user.making_requests[app_id][str(start)] = True
                repaired += 1
    print(f"  Dataset request-state repairs: {repaired}")
    return repaired


def _softmax(values: np.ndarray) -> np.ndarray:
    vals = np.asarray(values, dtype=np.float64)
    vals = vals - np.max(vals)
    exp = np.exp(vals)
    total = exp.sum()
    if total <= 0.0 or not np.isfinite(total):
        return np.ones_like(vals) / max(len(vals), 1)
    return exp / total


def _print_config_summary():
    print("  Paper-reported parameters:")
    for key, value in paper_reported_summary().items():
        print(f"    {key}: {value}")
    print("  Implementation-assumed parameters:")
    for key, value in implementation_assumption_summary().items():
        print(f"    {key}: {value}")


def _validate_loaded_configuration():
    n_ues = len(User.all())
    n_es = len(EdgeServer.all())
    errors = []
    if n_ues != NUM_UES:
        errors.append(f"UE count {n_ues} != expected {NUM_UES}")
    if n_es != NUM_EDGE_SERVERS:
        errors.append(f"edge-server count {n_es} != expected {NUM_EDGE_SERVERS}")
    if NUM_CLOUD_SERVERS != 1:
        errors.append(f"logical cloud-server count {NUM_CLOUD_SERVERS} != expected 1")
    if errors:
        raise ValueError("Invalid paper configuration: " + "; ".join(errors))
    print(f"  Verified config: {n_ues} UEs | {n_es} edge servers | "
          f"{NUM_CLOUD_SERVERS} logical cloud server | "
          f"{BANDWIDTH_HZ/1e6:.0f} MHz | "
          f"{TOTAL_TRANSMISSION_POWER_W:.1f} W NOMA power | "
          f"{EDGE_CLOUD_RATE_BPS/1e6:.0f} Mbps edge-cloud")


# =============================================================================
# Step-level metric helpers
# =============================================================================

def _calc_load_variance() -> float:
    return load_variance(list(EdgeServer.all()))


def _calc_offload_success() -> float:
    services = list(Service.all())
    if not services:
        return 0.0
    return sum(1 for s in services if not s.being_provisioned) / len(services)


def _calc_noma_throughput_mbps(n_ues: int, n_es: int) -> float:
    if _dt is None or n_ues == 0:
        return 0.0
    es_list   = list(EdgeServer.all())
    user_list = list(User.all())
    total     = 0.0
    for i, user in enumerate(user_list):
        es_idx = i % max(n_es, 1)
        es     = es_list[es_idx] if es_idx < len(es_list) else None
        es_id  = es.id if es else -1
        total += _dt.get_upload_rate(user.id, es_id)
    return round((total / max(n_ues, 1)) / 1e6, 4)


# =============================================================================
# Resource management algorithm — called every tick by EdgeSimPy
# =============================================================================

def dt_maddpg_noma_paper(parameters):
    """
    Exact paper implementation callback.
    No GNN — state is built directly from raw EdgeSimPy resource features.
    """
    global _dt, _maddpg, _prev_states, _prev_actions, _es_assign

    step  = parameters["current_step"]
    n_ues = _dt.num_users()
    n_es  = _dt.num_edge_servers()

    if n_ues == 0 or n_es == 0:
        return

    # ── 1. Digital Twin update ────────────────────────────────────────────────
    _dt.update(step)

    # ── 2. Build raw paper state vectors (one per agent) ─────────────────────
    # This is the KEY difference from run_simulation.py:
    # Instead of passing graph_emb from GNN, we build the raw feature vector
    # directly from EdgeSimPy server states + UE task parameters.
    states    = []
    es_assign = []
    for i in range(n_ues):
        es_idx = i % n_es
        es_assign.append(es_idx)
        states.append(_build_state_paper(i))
    _es_assign = es_assign

    # ── 3. MADDPG actions ─────────────────────────────────────────────────────
    explore = not args.eval
    actions = _maddpg.act(states, explore=explore)

    # ── 4. Execute offloading decisions ───────────────────────────────────────
    target_indices, noma_sums, noma_lambdas, exec_stats = _execute_actions(actions, es_assign)

    # ── 5. Compute rewards (same paper reward function) ───────────────────────
    reward_details = compute_all_reward_details(actions, _dt, target_indices)
    for i, lam in enumerate(noma_lambdas[:len(reward_details)]):
        reward_details[i]["noma_lambda"] = float(lam)
        reward_details[i]["allocated_transmission_power"] = float(lam * TOTAL_TRANSMISSION_POWER_W)
    rewards     = [item["reward"] for item in reward_details]
    mean_reward = float(np.mean(rewards))
    _step_rewards.append(mean_reward)

    # ── 6. Collect step-level metrics ─────────────────────────────────────────
    total_power = _dt.get_all_power()
    lv          = _calc_load_variance()
    off_succ    = _calc_offload_success()
    noma_mbps   = _calc_noma_throughput_mbps(n_ues, n_es)

    _power_log.append(total_power)
    _episode_diag.record_reward_details(reward_details)
    _episode_diag.offload_success.append(off_succ)
    _episode_diag.successful_migrations += exec_stats["successful_migrations"]
    _episode_diag.failed_migrations += exec_stats["failed_migrations"]
    _episode_diag.capacity_rejections += exec_stats["capacity_rejections"]
    _episode_diag.record_noma(
        lambdas=noma_lambdas,
        lambda_sums=noma_sums,
        tx_power=TOTAL_TRANSMISSION_POWER_W,
        compute_power=total_power,
    )

    _metrics.record_step(
        step            = step,
        rewards         = rewards,
        load_variance   = lv,
        offload_success = off_succ,
        noma_rate_mbps  = noma_mbps,
        total_power     = total_power,
    )

    if noma_sums and not all(abs(v - 1.0) <= 1e-6 for v in noma_sums):
        raise ValueError(f"NOMA power coefficients not normalized: {noma_sums}")
    if noma_sums and (step == 1 or step % LOG_INTERVAL == 0):
        max_dev = max(abs(v - 1.0) for v in noma_sums)
        print(f"  [NOMA] max |sum(lambda)-1| = {max_dev:.2e}")

    # ── 7. Store transition and update networks ───────────────────────────────
    if _prev_states is not None and not args.eval:
        dones  = [0.0] * n_ues
        _maddpg.store(_prev_states, _prev_actions, rewards, states, dones)
        losses = _maddpg.update()
        _episode_diag.record_losses(losses, step)

        if step % LOG_INTERVAL == 0 and losses:
            c_avg = np.mean([v for k, v in losses.items() if k.endswith("/critic")])
            a_avg = np.mean([v for k, v in losses.items() if k.endswith("/actor")])
            print(f"  [Step {step:4d}]  "
                  f"reward={mean_reward:+.4f}  "
                  f"lv={lv:.3f}  "
                  f"off={off_succ:.2f}  "
                  f"noma={noma_mbps:.1f} Mbps  "
                  f"critic={c_avg:.5f}  actor={a_avg:.5f}")

    _prev_states  = states
    _prev_actions = actions


# =============================================================================
# Action execution  (identical to run_simulation.py)
# =============================================================================

def _execute_actions(actions: list, es_assign: list):
    """
    Translate MADDPG action vectors into EdgeSimPy service migrations.

    action[0]  gamma    — task splitting ratio
    action[1]  lambda_k — NOMA power coefficient
    action[2]  xi_kk   — collaborative-ES offload weight
    action[3]  xi_cs   — cloud offload weight
    action[4:] sel_k   — soft server selection logits
    """
    es_list  = list(EdgeServer.all())
    n_es     = len(es_list)
    services = [s for s in Service.all() if not s.being_provisioned]
    target_indices = []
    noma_sums = []
    noma_lambdas = []
    stats = {
        "successful_migrations": 0,
        "failed_migrations": 0,
        "capacity_rejections": 0,
    }

    for idx, service in enumerate(services):
        if idx >= len(actions):
            break

        action = actions[idx]

        # Server selection: argmax of logits
        sel_logits = action[4: 4 + n_es] if len(action) > 4 else np.ones(n_es) / n_es
        target_idx = int(np.argmax(sel_logits))
        target_es  = es_list[target_idx]
        target_indices.append(target_idx)

        if service.server != target_es:
            print(f"  [MADDPG] Migrating {service} "
                  f"{service.server} → {target_es}")
            try:
                service.provision(target_server=target_es)
                stats["successful_migrations"] += 1
            except Exception:
                stats["failed_migrations"] += 1
                stats["capacity_rejections"] += 1

        # NOMA power allocation update: raw actor outputs → softmax λ values.
        n_cluster = max(1, _dt.get_noma_cluster_size(target_es.id))
        raw_power = np.resize(np.asarray(action[1:], dtype=np.float32), n_cluster)
        alloc = _softmax(raw_power)
        _dt.set_noma_power(target_es.id, alloc)
        noma_sums.append(_dt.get_noma_power_sum(target_es.id))
        noma_lambdas.extend(float(v) for v in alloc)

    while len(target_indices) < len(actions):
        target_indices.append(es_assign[len(target_indices)])
        noma_lambdas.append(1.0)

    return target_indices, noma_sums, noma_lambdas, stats


# =============================================================================
# Stopping criterion
# =============================================================================

def stopping_criterion(model: object) -> bool:
    return model.schedule.steps >= args.steps


# =============================================================================
# Plotting helpers
# =============================================================================

def _plot_episode(sim, episode: int):
    os.makedirs(RESULTS_DIR, exist_ok=True)

    if _step_rewards:
        fig, ax = plt.subplots(figsize=(9, 4))
        ax.plot(_step_rewards, linewidth=0.8, color="steelblue")
        ax.set_title(f"Mean Agent Reward — Episode {episode}")
        ax.set_xlabel("Step");  ax.set_ylabel("Mean Reward")
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(f"{RESULTS_DIR}/reward_ep{episode:04d}.png", dpi=120)
        plt.close()

    if _power_log:
        fig, ax = plt.subplots(figsize=(9, 4))
        ax.plot(_power_log, linewidth=0.8, color="coral")
        ax.set_title(f"Total Edge Power — Episode {episode}")
        ax.set_xlabel("Step");  ax.set_ylabel("Power [W]")
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(f"{RESULTS_DIR}/power_ep{episode:04d}.png", dpi=120)
        plt.close()

    try:
        logs   = pd.DataFrame(sim.agent_metrics["EdgeServer"])
        es_ids = logs["Instance ID"].unique()
        n_sub  = len(es_ids) + 1
        fig, axes = plt.subplots(n_sub, 1,
                                 figsize=(8, 4 * n_sub), sharex=True)
        if n_sub == 1:
            axes = [axes]

        for i, eid in enumerate(es_ids):
            sub = logs[logs["Instance ID"] == eid]
            axes[i].plot(sub["Time Step"], sub["Power Consumption"],
                         label=f"EdgeServer {eid}", linewidth=0.8)
            axes[i].set_title(f"Power Consumption — EdgeServer {eid}")
            axes[i].set_ylabel("Power Consumption")
            axes[i].legend()

        power_steps = list(range(1, len(_power_log) + 1))
        axes[-1].plot(power_steps, _power_log, linewidth=0.8, color="black")
        axes[-1].set_title("Total System Power")
        axes[-1].set_xlabel("Step");  axes[-1].set_ylabel("Power [W]")
        plt.tight_layout()
        plt.subplots_adjust(hspace=0.2)
        plt.savefig(f"{RESULTS_DIR}/es_power_ep{episode:04d}.png", dpi=120)
        plt.close()
    except Exception as e:
        print(f"  [WARN] ES power plot skipped: {e}")


def _plot_convergence():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    results = _metrics._load_results_csv(RESULTS_DIR)
    rewards = results["mean_reward"].to_list() if not results.empty else []

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(rewards, linewidth=1.0, color="steelblue",
            label="Episode reward", alpha=0.6)
    if len(rewards) >= 10:
        smooth = pd.Series(rewards).rolling(10, min_periods=1).mean()
        ax.plot(smooth, linewidth=2.0, color="darkorange",
                label="10-ep rolling avg")
    ax.set_title("DT-MADDPG-NOMA (Paper Exact) — Reward Convergence")
    ax.set_xlabel("Episode");  ax.set_ylabel("Mean Reward")
    ax.legend();  ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(f"{RESULTS_DIR}/convergence.png", dpi=150)
    plt.close()
    print(f"[✓] Convergence plot → {RESULTS_DIR}/convergence.png")


# =============================================================================
# Episode runner
# =============================================================================

def run_episode(episode: int) -> float:
    global _dt, _maddpg, _prev_states, _prev_actions, _AGENT_STATE_DIM, _episode_diag

    if _metrics.csv_path is None:
        _metrics.set_output_dir(RESULTS_DIR)

    print(f"\n{'='*60}")
    print(f"  EPISODE {episode + 1} / {args.episodes}  [Paper Exact — No GNN]")
    print(f"{'='*60}")

    _step_rewards.clear()
    _power_log.clear()
    _prev_states  = None
    _prev_actions = None
    _episode_diag.reset_episode()

    # ── Resolve dataset path ──────────────────────────────────────────────────
    dataset_path = os.path.join(ROOT, args.dataset)
    if not os.path.exists(dataset_path):
        dataset_path = args.dataset
    if not os.path.exists(dataset_path):
        raise FileNotFoundError(
            f"Dataset not found: {args.dataset}\n"
            f"Make sure you run from ~/Desktop/EdgeAISIM\n"
            f"Looked in: {os.path.join(ROOT, args.dataset)}"
        )

    # ── Initialise EdgeSimPy ──────────────────────────────────────────────────
    sim = Simulator(
        tick_duration=1,
        tick_unit="seconds",
        stopping_criterion=stopping_criterion,
        resource_management_algorithm=dt_maddpg_noma_paper,
    )
    sim.initialize(input_file=dataset_path)
    _repair_user_request_state()
    _validate_loaded_configuration()
    EdgeServer.collect = custom_collect_method

    # ── Initialise Digital Twin ───────────────────────────────────────────────
    _dt = DigitalTwin(sim)

    n_ues = _dt.num_users()
    n_es  = _dt.num_edge_servers()

    # ── Compute agent state dimension from actual loaded data ─────────────────
    # Paper state = 5 features per ES × K servers + 6 local UE features
    _AGENT_STATE_DIM = 5 * n_es + 6

    print(f"  Dataset        : {args.dataset}")
    print(f"  UEs            : {n_ues}")
    print(f"  Edge Servers   : {n_es}")
    print(f"  Steps/episode  : {args.steps}")
    print(f"  Agent state dim: {_AGENT_STATE_DIM}  (5×{n_es} ES features + 6 UE features)")

    # ── Initialise MADDPG once ────────────────────────────────────────────────
    if _maddpg is None:
        _maddpg = MADDPGController(
            num_agents       = n_ues,
            state_dim        = _AGENT_STATE_DIM,
            num_edge_servers = n_es,
        )
        ckpt = os.path.join(ROOT, args.checkpoint)
        if not os.path.exists(ckpt):
            ckpt = args.checkpoint
        if os.path.exists(ckpt):
            mode = "EVAL" if args.eval else "Resuming training from"
            print(f"  [{mode} checkpoint]: {ckpt}")
            _maddpg.load(ckpt)

    param_before = controller_snapshots(_maddpg)

    # ── Run simulation ────────────────────────────────────────────────────────
    sim.run_model()

    # ── Episode summary ───────────────────────────────────────────────────────
    ep_r = float(np.mean(_step_rewards)) if _step_rewards else 0.0
    ep_p = float(np.mean(_power_log))    if _power_log    else 0.0

    _metrics.end_episode()
    ep_metrics = _metrics.last_episode

    print(f"\n  ✓  Episode {episode + 1} done")
    print(f"     mean_reward = {ep_r:+.4f}")
    print(f"     mean_power  = {ep_p:.1f} W")
    print(f"     load_var    = {ep_metrics['load_variance']:.4f}")
    print(f"     off_success = {ep_metrics['offload_success_rate']:.4f}")
    print(f"     noma_rate   = {ep_metrics['noma_throughput_Mbps']:.2f} Mbps")

    exploration = float(np.mean([agent._noise for agent in _maddpg.agents]))
    diag_summary = _episode_diag.summary(
        buffer_size=len(_maddpg.buffer),
        exploration=exploration,
        actor_changed=controller_changed(param_before, _maddpg, "actor"),
        critic_changed=controller_changed(param_before, _maddpg, "critic"),
        target_actor_changed=controller_changed(param_before, _maddpg, "target_actor"),
        target_critic_changed=controller_changed(param_before, _maddpg, "target_critic"),
    )
    print_episode_diagnostics(
        "DT-MADDPG-NOMA paper runner",
        episode + 1,
        diag_summary,
        include_gnn=False,
    )
    append_episode_diagnostics_csv(
        os.path.join(RESULTS_DIR, "training_diagnostics_paper.csv"),
        episode + 1,
        diag_summary,
        include_gnn=False,
    )

    if (episode + 1) % 50 == 0 or episode == args.episodes - 1:
        _plot_episode(sim, episode + 1)
        if not args.eval:
            ckpt_out = os.path.join(ROOT, args.checkpoint)
            _maddpg.save(ckpt_out)

    return ep_r


# =============================================================================
# Entry point
# =============================================================================

def main():
    print("\n" + "=" * 60)
    print("  DT-MADDPG-NOMA  (Exact Paper Implementation — No GNN)")
    print("  Bandwidth Optimisation for Latency-Critical Edge AI")
    print("=" * 60)
    print(f"  Dataset    : {args.dataset}")
    print(f"  Episodes   : {args.episodes}")
    print(f"  Steps/ep   : {args.steps}")
    print(f"  Mode       : {'EVAL (no training)' if args.eval else 'TRAIN'}")
    print(f"  Checkpoint : {args.checkpoint}")
    print(f"  Results    : {RESULTS_DIR}/")
    print("  GNN usage  : not imported, not instantiated, not used")
    if torch.cuda.is_available():
        print(f"  GPU        : {torch.cuda.get_device_name(0)}")
    else:
        print(f"  GPU        : not available (running on CPU)")
    _print_config_summary()
    print_unit_audit()
    print("=" * 60 + "\n")

    _metrics.set_output_dir(RESULTS_DIR)

    for ep in range(args.episodes):
        run_episode(ep)

    # ── Final outputs ─────────────────────────────────────────────────────────
    _plot_convergence()
    _metrics.save_all(RESULTS_DIR)

    if _maddpg and not args.eval:
        ckpt_out = os.path.join(ROOT, args.checkpoint)
        _maddpg.save(ckpt_out)

    # ── Summary ───────────────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("  TRAINING COMPLETE  (Paper Exact — No GNN)")
    print("=" * 60)
    results = _metrics._load_results_csv(RESULTS_DIR)
    if not results.empty:
        rewards = results["mean_reward"].to_numpy(dtype=float)
        best_idx = int(np.argmax(rewards))
        print(f"  Best episode reward  : {rewards[best_idx]:+.4f}  "
              f"(ep {int(results.iloc[best_idx]['episode'])})")
        print(f"  Final episode reward : {rewards[-1]:+.4f}")
        print(f"  Mean reward (last 10): "
              f"{float(np.mean(rewards[-10:])):+.4f}")
        print(f"  Final load variance  : {results.iloc[-1]['load_variance']:.4f}")
        print(f"  Final offload success: {results.iloc[-1]['offload_success_rate']:.4f}")
        print(f"  Final NOMA rate      : {results.iloc[-1]['noma_throughput_Mbps']:.2f} Mbps")
    print(f"\n  All results saved to : {RESULTS_DIR}/")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    main()
