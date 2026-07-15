# =============================================================================
# DT_MADDPG_NOMA/run_simulation.py
# DT-GNN-MADDPG-NOMA — Main Simulation Entry Point
#
# HOW TO RUN (from the EdgeAISIM root directory):
#
#   cd ~/Desktop/EdgeAISIM
#   conda activate edge_env
#   python DT_MADDPG_NOMA/run_simulation.py
#
# Optional flags:
#   --dataset   sample_dataset3.json   (default)
#   --episodes  300                    (default)
#   --steps     1000                   (default)
#   --eval                             load checkpoint, no training
#   --checkpoint maddpg_checkpoint.pt  (default)
#
# What this file does (one callback per EdgeSimPy tick):
#   1. Digital Twin update      — sync DT with live EdgeSimPy state
#   2. GNN encode               — build graph embedding from DT
#   3. Build per-agent states   — graph_emb + local UE features
#   4. MADDPG act               — each UE agent picks its action
#   5. Execute actions          — migrate services in EdgeSimPy
#   6. Compute rewards          — paper Eq. 36–39
#   7. Collect metrics          — load variance, offload success, NOMA rate
#   8. Store & update networks  — replay buffer + actor/critic gradient step
#
# Outputs (written to results/):
#   • DT_GNN_MADDPG_NOMA_training_results.csv  — per-episode metrics
#   • Fig7_reward_convergence.png              — paper Fig 7 style
#   • Fig8_load_balancing.png                  — paper Fig 8 style
#   • Fig9_offloading_success.png              — paper Fig 9 style
#   • Fig10_QoS_cost_tolerance.png             — paper Fig 10 style
#   • convergence.png                          — full reward curve
#   • reward_ep<N>.png                         — per-step reward (every 50 eps)
#   • power_ep<N>.png                          — per-step power  (every 50 eps)
#   • es_power_ep<N>.png                       — per-ES power breakdown
#   • maddpg_checkpoint.pt                     — saved every 50 episodes
# =============================================================================

import sys
import os
import argparse
from datetime import datetime
import numpy as np
import torch
import torch.nn.functional as F
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ── Path setup ────────────────────────────────────────────────────────────────
# ROOT = ~/Desktop/EdgeAISIM   (where GNN.py, datasets etc. live)
# PKG  = ~/Desktop/EdgeAISIM/DT_MADDPG_NOMA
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

# ── Project modules ───────────────────────────────────────────────────────────
from gnn_encoder              import GNNEncoder
from env.digital_twin         import DigitalTwin
from env.edge_server          import load_variance, count_overloaded
from agents.maddpg            import MADDPGController
from utils.reward             import compute_all_reward_details
from utils.metrics_collector  import MetricsCollector
from utils.training_diagnostics import (
    EpisodeDiagnostics, any_parameter_changed, controller_changed,
    controller_snapshots, grad_norm, parameters_snapshot,
    print_episode_diagnostics, append_episode_diagnostics_csv
)
from utils.unit_audit import print_unit_audit
from configs.config import (
    SIMULATION_STEPS, NUM_EPISODES, DATASET_FILE, RESULTS_DIR,
    CHECKPOINT_PATH, LOG_INTERVAL, EVAL_MODE,
    GNN_EMBED_DIM, BATCH_SIZE, BANDWIDTH_HZ,
    NUM_UES, NUM_EDGE_SERVERS, NUM_CLOUD_SERVERS,
    TOTAL_TRANSMISSION_POWER_W, EDGE_CLOUD_RATE_BPS, RANDOM_SEED,
    paper_reported_summary, implementation_assumption_summary
)

# ── CLI arguments ─────────────────────────────────────────────────────────────
parser = argparse.ArgumentParser(
    description="DT-GNN-MADDPG-NOMA simulation"
)
parser.add_argument("--dataset",    default=DATASET_FILE,
                    help="JSON dataset filename (relative to EdgeAISIM root)")
parser.add_argument("--episodes",   type=int, default=NUM_EPISODES,
                    help="Number of training episodes")
parser.add_argument("--steps",      type=int, default=SIMULATION_STEPS,
                    help="Simulation steps per episode")
parser.add_argument("--eval",       action="store_true", default=EVAL_MODE,
                    help="Evaluation mode: no training, load checkpoint")
parser.add_argument("--checkpoint", default=CHECKPOINT_PATH,
                    help="Path to save/load MADDPG checkpoint")
args, _ = parser.parse_known_args()
np.random.seed(RANDOM_SEED)
torch.manual_seed(RANDOM_SEED)

# Each run writes results under the current working directory:
#   ./results/YYYYMMDD_hh-mm-ss_am_ffffff/
RUN_TIMESTAMP = datetime.now().strftime("%Y%m%d_%I-%M-%S_%p_%f").lower()
RESULTS_DIR = os.path.join(os.getcwd(), "results", RUN_TIMESTAMP)

# State dimension: GNN global embedding (32-d) + 6 local UE features
AGENT_STATE_DIM = GNN_EMBED_DIM + 6

# ── Module-level singletons (reset / created per episode where noted) ─────────
_dt:      DigitalTwin      = None   # reset each episode
_gnn:     GNNEncoder       = None   # persistent trainable encoder
_gnn_opt: torch.optim.Optimizer = None
_maddpg:  MADDPGController = None   # created ONCE, reused across episodes
_metrics: MetricsCollector = MetricsCollector()  # lives for the whole run

# ── Per-episode step buffers (cleared at episode start) ───────────────────────
_prev_states:  list = None
_prev_actions: list = None
_es_assign:    list = []
_step_rewards: list = []
_power_log:    list = []
_episode_diag: EpisodeDiagnostics = EpisodeDiagnostics()

# =============================================================================
# EdgeSimPy custom collect method
# (identical pattern to GCN_Q_learning.py)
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


def _train_gnn_reconstruction(graph_data):
    """
    Train the GNN with an auxiliary Digital Twin reconstruction objective.

    The GNN embedding is used as the policy's graph-state summary. This objective
    forces the encoder to preserve the normalized resource features it receives
    from the Digital Twin graph.
    """
    if args.eval or _gnn is None or _gnn_opt is None:
        return 0.0, 0.0
    _gnn.train()
    _gnn_opt.zero_grad()
    node_emb, _ = _gnn(graph_data.x, graph_data.edge_index)
    recon = _gnn.reconstruct_node_features(node_emb)
    loss = F.mse_loss(recon, graph_data.x)
    loss.backward()
    gnorm = grad_norm(_gnn.parameters())
    _gnn_opt.step()
    return float(loss.detach().cpu()), float(gnorm)


# =============================================================================
# Step-level metric helpers
# =============================================================================

def _calc_load_variance() -> float:
    """Variance of CPU utilisation across all edge servers (η_balance proxy)."""
    es_list = list(EdgeServer.all())
    return load_variance(es_list)


def _calc_offload_success(actions: list, es_list: list) -> float:
    """
    Fraction of services successfully hosted on their chosen target server.
    A service is 'successfully offloaded' if it is not being provisioned
    (i.e., the migration completed or it was already on the target).
    """
    services = list(Service.all())
    if not services:
        return 0.0
    success = sum(1 for s in services if not s.being_provisioned)
    return success / len(services)


def _calc_noma_throughput_mbps(n_ues: int, n_es: int) -> float:
    """
    Approximate mean NOMA upload throughput across all UEs [Mbps].
    Uses the DT cluster upload rates computed from current channel gains.
    """
    if _dt is None or n_ues == 0:
        return 0.0
    total_rate = 0.0
    es_list = list(EdgeServer.all())
    user_list = list(User.all())
    for i, user in enumerate(user_list):
        es_idx  = i % max(n_es, 1)
        es      = es_list[es_idx] if es_idx < len(es_list) else None
        es_id   = es.id if es else -1
        rate    = _dt.get_upload_rate(user.id, es_id)   # bits/s
        total_rate += rate
    mean_mbps = (total_rate / max(n_ues, 1)) / 1e6
    return round(mean_mbps, 4)


# =============================================================================
# Resource management algorithm — called every tick by EdgeSimPy
# (mirrors my_algorithm() pattern from GCN_Q_learning.py)
# =============================================================================

def dt_gnn_maddpg_noma(parameters):
    global _dt, _gnn, _maddpg, _prev_states, _prev_actions, _es_assign

    step  = parameters["current_step"]
    n_ues = _dt.num_users()
    n_es  = _dt.num_edge_servers()

    if n_ues == 0 or n_es == 0:
        return

    # ── 1. Digital Twin update ────────────────────────────────────────────────
    _dt.update(step)

    # ── 2. GNN encode ─────────────────────────────────────────────────────────
    graph_data          = _dt.graph_data()
    gnn_loss, gnn_grad = _train_gnn_reconstruction(graph_data)
    if not args.eval:
        _episode_diag.record_gnn_update(gnn_loss, gnn_grad)
    node_emb, graph_emb = _gnn.encode(graph_data)
    # graph_emb : np.ndarray [GNN_EMBED_DIM]

    # ── 3. Build per-agent states ─────────────────────────────────────────────
    states    = []
    es_assign = []
    for i in range(n_ues):
        es_idx = i % n_es
        es_assign.append(es_idx)
        states.append(_dt.state_for_agent(i, graph_emb).astype(np.float32))
    _es_assign = es_assign

    # ── 4. MADDPG actions ─────────────────────────────────────────────────────
    explore = not args.eval
    actions = _maddpg.act(states, explore=explore)

    # ── 5. Execute offloading / migration decisions ───────────────────────────
    target_indices, noma_sums, noma_lambdas, exec_stats = _execute_actions(actions, es_assign)

    # ── 6. Compute rewards ────────────────────────────────────────────────────
    reward_details = compute_all_reward_details(actions, _dt, target_indices)
    for i, lam in enumerate(noma_lambdas[:len(reward_details)]):
        reward_details[i]["noma_lambda"] = float(lam)
        reward_details[i]["allocated_transmission_power"] = float(lam * TOTAL_TRANSMISSION_POWER_W)
    rewards     = [item["reward"] for item in reward_details]
    mean_reward = float(np.mean(rewards))
    _step_rewards.append(mean_reward)

    # ── 7. Collect step-level metrics ─────────────────────────────────────────
    total_power    = _dt.get_all_power()
    lv             = _calc_load_variance()
    off_succ       = _calc_offload_success(actions, list(EdgeServer.all()))
    noma_mbps      = _calc_noma_throughput_mbps(n_ues, n_es)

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
        step           = step,
        rewards        = rewards,
        load_variance  = lv,
        offload_success= off_succ,
        noma_rate_mbps = noma_mbps,
        total_power    = total_power,
    )

    if noma_sums and not all(abs(v - 1.0) <= 1e-6 for v in noma_sums):
        raise ValueError(f"NOMA power coefficients not normalized: {noma_sums}")
    if noma_sums and (step == 1 or step % LOG_INTERVAL == 0):
        max_dev = max(abs(v - 1.0) for v in noma_sums)
        print(f"  [NOMA] max |sum(lambda)-1| = {max_dev:.2e}")

    # ── 8. Store transition & update networks ─────────────────────────────────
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
# Action execution
# =============================================================================

def _execute_actions(actions: list, es_assign: list):
    """
    Translate continuous MADDPG action vectors into EdgeSimPy service migrations.

    action layout:
      [0] gamma    — task splitting ratio
      [1] lambda_k — NOMA power coefficient
      [2] xi_kk   — collaborative-ES offload weight
      [3] xi_cs   — cloud offload weight
      [4:] sel_k  — server selection logits (one per ES)

    Server selection  : argmax(action[4:])
    NOMA power update : action[1] applied to DT cluster for chosen ES
    Migration call    : service.provision(target_server=...) if server changed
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

        # ── Server selection ─────────────────────────────────────────────────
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

        # ── NOMA power allocation update ─────────────────────────────────────
        es_id     = target_es.id
        n_cluster = max(1, _dt.get_noma_cluster_size(es_id))
        raw_power = np.resize(np.asarray(action[1:], dtype=np.float32), n_cluster)
        alloc = _softmax(raw_power)
        _dt.set_noma_power(es_id, alloc)
        noma_sums.append(_dt.get_noma_power_sum(es_id))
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
    """Save per-step reward, power, and per-ES power plots for this episode."""
    os.makedirs(RESULTS_DIR, exist_ok=True)

    # Per-step mean reward
    if _step_rewards:
        fig, ax = plt.subplots(figsize=(9, 4))
        ax.plot(_step_rewards, linewidth=0.8, color="steelblue")
        ax.set_title(f"Mean Agent Reward — Episode {episode}")
        ax.set_xlabel("Step");  ax.set_ylabel("Mean Reward")
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(f"{RESULTS_DIR}/reward_ep{episode:04d}.png", dpi=120)
        plt.close()

    # Per-step total power
    if _power_log:
        fig, ax = plt.subplots(figsize=(9, 4))
        ax.plot(_power_log, linewidth=0.8, color="coral")
        ax.set_title(f"Total Edge Power — Episode {episode}")
        ax.set_xlabel("Step");  ax.set_ylabel("Power [W]")
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(f"{RESULTS_DIR}/power_ep{episode:04d}.png", dpi=120)
        plt.close()

    # Per-EdgeServer power breakdown (mirrors GCN_Q_learning.py plot style)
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

        # Total power in final subplot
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
    """Full reward convergence curve across all episodes."""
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
    ax.set_title("DT-GNN-MADDPG-NOMA — Reward Convergence")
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
    global _dt, _gnn, _gnn_opt, _maddpg, _prev_states, _prev_actions, _episode_diag

    if _metrics.csv_path is None:
        _metrics.set_output_dir(RESULTS_DIR)

    print(f"\n{'='*60}")
    print(f"  EPISODE {episode + 1} / {args.episodes}")
    print(f"{'='*60}")

    # Clear per-episode buffers
    _step_rewards.clear()
    _power_log.clear()
    _prev_states  = None
    _prev_actions = None
    _episode_diag.reset_episode()

    # ── Resolve dataset path ──────────────────────────────────────────────────
    # Datasets live in the EdgeAISIM root (same folder as GNN.py)
    dataset_path = os.path.join(ROOT, args.dataset)
    if not os.path.exists(dataset_path):
        dataset_path = args.dataset     # fallback: relative to cwd
    if not os.path.exists(dataset_path):
        raise FileNotFoundError(
            f"Dataset not found: {args.dataset}\n"
            f"Looked in: {os.path.join(ROOT, args.dataset)}\n"
            f"Make sure you run from ~/Desktop/EdgeAISIM"
        )

    # ── Initialise EdgeSimPy simulator ────────────────────────────────────────
    sim = Simulator(
        tick_duration=1,
        tick_unit="seconds",
        stopping_criterion=stopping_criterion,
        resource_management_algorithm=dt_gnn_maddpg_noma,
    )
    sim.initialize(input_file=dataset_path)
    _repair_user_request_state()
    _validate_loaded_configuration()
    EdgeServer.collect = custom_collect_method

    # ── Initialise Digital Twin (must come after sim.initialize) ──────────────
    _dt = DigitalTwin(sim)

    n_ues = _dt.num_users()
    n_es  = _dt.num_edge_servers()
    print(f"  Dataset   : {args.dataset}")
    print(f"  UEs       : {n_ues}  |  Edge Servers: {n_es}  |  Steps: {args.steps}")

    # ── Initialise trainable GNN encoder once and reuse across episodes ───────
    if _gnn is None:
        _gnn = GNNEncoder()
        _gnn_opt = torch.optim.Adam(_gnn.parameters(), lr=1e-3)
        print("  GNN optimizer: Adam over all GNNEncoder parameters")

    # ── Initialise MADDPG once; reuse across all episodes ─────────────────────
    if _maddpg is None:
        _maddpg = MADDPGController(
            num_agents       = n_ues,
            state_dim        = AGENT_STATE_DIM,
            num_edge_servers = n_es,
        )
        # Load checkpoint in eval mode (or resume training if file exists)
        ckpt = os.path.join(ROOT, args.checkpoint)
        if not os.path.exists(ckpt):
            ckpt = args.checkpoint
        if args.eval and os.path.exists(ckpt):
            _maddpg.load(ckpt)
        elif not args.eval and os.path.exists(ckpt):
            print(f"  [INFO] Resuming from checkpoint: {ckpt}")
            _maddpg.load(ckpt)

    param_before = controller_snapshots(_maddpg)
    gnn_before = parameters_snapshot(_gnn)

    # ── Run simulation ────────────────────────────────────────────────────────
    sim.run_model()

    # ── Episode summary ───────────────────────────────────────────────────────
    ep_r = float(np.mean(_step_rewards)) if _step_rewards else 0.0
    ep_p = float(np.mean(_power_log))    if _power_log    else 0.0

    # Tell MetricsCollector the episode is done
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
        gnn_changed=any_parameter_changed(gnn_before, _gnn),
    )
    print("     gnn_parameters_in_optimizer: True")
    print_episode_diagnostics(
        "DT-GNN-MADDPG-NOMA runner",
        episode + 1,
        diag_summary,
        include_gnn=True,
    )
    append_episode_diagnostics_csv(
        os.path.join(RESULTS_DIR, "training_diagnostics_gnn.csv"),
        episode + 1,
        diag_summary,
        include_gnn=True,
    )

    # ── Save plots and checkpoint every 50 episodes, and at the very end ──────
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
    print("  DT-GNN-MADDPG-NOMA")
    print("  Bandwidth Optimisation for Latency-Critical Edge AI")
    print("=" * 60)
    print(f"  Dataset    : {args.dataset}")
    print(f"  Episodes   : {args.episodes}")
    print(f"  Steps/ep   : {args.steps}")
    print(f"  Mode       : {'EVAL (no training)' if args.eval else 'TRAIN'}")
    print(f"  Checkpoint : {args.checkpoint}")
    if torch.cuda.is_available():
        print(f"  GPU        : {torch.cuda.get_device_name(0)}")
    else:
        print(f"  GPU        : not available (running on CPU)")
    print(f"  Results    : {RESULTS_DIR}/")
    _print_config_summary()
    print_unit_audit()
    print("=" * 60 + "\n")

    _metrics.set_output_dir(RESULTS_DIR)

    # ── Main training / evaluation loop ───────────────────────────────────────
    for ep in range(args.episodes):
        run_episode(ep)

    # ── Final outputs ─────────────────────────────────────────────────────────

    # 1. Reward convergence plot (all episodes)
    _plot_convergence()

    # 2. Paper-style figures (Fig 7–10) + training CSV via MetricsCollector
    _metrics.save_all(RESULTS_DIR)

    # 3. Final checkpoint
    if _maddpg and not args.eval:
        ckpt_out = os.path.join(ROOT, args.checkpoint)
        _maddpg.save(ckpt_out)

    # ── Summary table ─────────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("  TRAINING COMPLETE")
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
