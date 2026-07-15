# =============================================================================
# configs/config.py
# Central configuration for DT-MADDPG-NOMA and DT-GNN-MADDPG-NOMA.
#
# Values are grouped by source:
#   1. PAPER-REPORTED PARAMETERS
#   2. IMPLEMENTATION-ASSUMED PARAMETERS
#   3. PROPOSED GNN EXTENSION PARAMETERS
# =============================================================================

# =============================================================================
# PAPER-REPORTED PARAMETERS
# Paper: "Joint Resource Allocation and Task Offloading for Heterogeneous
# Cloud-Edge-End Networks Assisted by NOMA"
# =============================================================================

# ── System topology ──────────────────────────────────────────────────────────
NUM_UES = 20
NUM_EDGE_SERVERS = 5
NUM_CLOUD_SERVERS = 1

# ── Wireless communication ───────────────────────────────────────────────────
BANDWIDTH_HZ = 20e6
TOTAL_TRANSMISSION_POWER_W = 10.0
NOISE_POWER_W = 2e-12
CHANNEL_GAIN_DB_MIN = -20.0
CHANNEL_GAIN_DB_MAX = -14.0

# Backward-compatible aliases used by existing modules.
MAX_TX_POWER = TOTAL_TRANSMISSION_POWER_W
NOISE_POWER = NOISE_POWER_W

# ── Wired communication ──────────────────────────────────────────────────────
EDGE_CLOUD_RATE_BPS = 100e6
BACKHAUL_BW = EDGE_CLOUD_RATE_BPS

# ── UE computation ───────────────────────────────────────────────────────────
UE_CPU_FREQ_MIN_HZ = 0.1e9
UE_CPU_FREQ_MAX_HZ = 2.5e9
UE_SWITCHED_CAPACITANCE = 1e-27

# ── Edge computation ─────────────────────────────────────────────────────────
EDGE_CPU_FREQ_MIN_HZ = 5e9
EDGE_CPU_FREQ_MAX_HZ = 12e9

# ── Cloud computation ────────────────────────────────────────────────────────
CLOUD_CPU_FREQ_HZ = 100e9

# Backward-compatible aliases used by reward/cloud helpers. The paper reports
# ranges for UE/edge CPU frequencies; the implementation samples per-agent and
# per-edge values from those ranges when needed.
F_LOCAL = UE_CPU_FREQ_MAX_HZ
F_EDGE = EDGE_CPU_FREQ_MIN_HZ
F_CLOUD = CLOUD_CPU_FREQ_HZ

# ── Task sizes used in paper experiments ─────────────────────────────────────
TASK_DATA_SIZES_MB = [30, 40, 50, 60]

# ── MADDPG configuration ─────────────────────────────────────────────────────
REPLAY_BUFFER_SIZE = 10_000
BATCH_SIZE = 64
DISCOUNT_FACTOR = 0.99
SOFT_UPDATE_TAU = 0.0003
EXPLORATION_START = 1.0
EXPLORATION_MIN = 0.1
EXPLORATION_DECAY = 0.99

# Backward-compatible aliases used by existing MADDPG code.
BUFFER_SIZE = REPLAY_BUFFER_SIZE
GAMMA = DISCOUNT_FACTOR
TAU = SOFT_UPDATE_TAU
NOISE_SIGMA = EXPLORATION_START
NOISE_DECAY = EXPLORATION_DECAY


# =============================================================================
# IMPLEMENTATION-ASSUMED PARAMETERS
# These values are required by the simulator but are not numerically reported by
# the paper. Existing reasonable values are retained unless a change is required
# to align the implementation with the paper-reported configuration.
# =============================================================================

# ── Simulation control; not numerically reported by the paper ────────────────
SIMULATION_STEPS = 1000
NUM_EPISODES = 300
DATASET_FILE = "paper_dataset.json"
RESULTS_DIR = "results"
CHECKPOINT_PATH = "maddpg_checkpoint.pt"
LOG_INTERVAL = 50
EVAL_MODE = False
RANDOM_SEED = 42

# ── Neural-network optimization; not numerically reported by the paper ───────
LR_ACTOR = 3e-4
LR_CRITIC = 1e-3
HIDDEN_DIM = 256
UPDATE_EVERY = 4

# ── Digital Twin deviation; not numerically reported by the paper ───────────
DT_BIAS_STD = 0.05

# ── Reward weights; not numerically reported by the paper ────────────────────
W_TIME = 0.5
W_ENERGY = 0.5
ALPHA_BALANCE = 0.1
OVERLOAD_PENALTY = 2.0
LATENCY_PENALTY = 1.0

# ── Task CPU cycles and SLA deadlines; not numerically reported by the paper ─
# The paper reports 30/40/50/60 MB task sizes but does not report CPU cycles per
# bit or exact SLA deadlines. A moderate edge-AI workload of 20 cycles/bit keeps
# CPU demand physically meaningful without making every task infeasible under
# the reported 20 MHz NOMA and 100 Mbps edge-cloud links.
TASK_CPU_CYCLES_PER_BIT = 20.0
ASSUMED_SLA_DEADLINES_S = {
    30: 12.0,
    40: 20.0,
    50: 30.0,
    60: 45.0,
}
DEFAULT_LATENCY_BUDGET_S = 20.0

# Reward scaling preserves the objective ordering while keeping critic targets
# numerically stable. Physical unscaled costs are still reported by diagnostics.
REWARD_SCALE = 1000.0

# ── Energy model assumptions not fully specified numerically in the paper ────
UE_TX_POWER_W = TOTAL_TRANSMISSION_POWER_W
ES_ENERGY_EFF = 1e-27
CS_ENERGY_EFF = 5e-28

# ── EdgeSimPy compatibility; not used by paper channel-gain model ────────────
PATH_LOSS_EXP = 3.5


# =============================================================================
# PROPOSED GNN EXTENSION PARAMETERS
# These parameters are used only by run_simulation.py, not by the paper-style
# run_simulation_paper.py baseline.
# =============================================================================

GNN_IN_CHANNELS = 6
GNN_HIDDEN_DIM = 64
GNN_EMBED_DIM = 32
GNN_NUM_LAYERS = 3


def paper_reported_summary() -> dict:
    """Return paper-reported values printed at simulation startup."""
    return {
        "NUM_UES": NUM_UES,
        "NUM_EDGE_SERVERS": NUM_EDGE_SERVERS,
        "NUM_CLOUD_SERVERS": NUM_CLOUD_SERVERS,
        "BANDWIDTH_HZ": BANDWIDTH_HZ,
        "TOTAL_TRANSMISSION_POWER_W": TOTAL_TRANSMISSION_POWER_W,
        "NOISE_POWER_W": NOISE_POWER_W,
        "CHANNEL_GAIN_DB_RANGE": (CHANNEL_GAIN_DB_MIN, CHANNEL_GAIN_DB_MAX),
        "EDGE_CLOUD_RATE_BPS": EDGE_CLOUD_RATE_BPS,
        "UE_CPU_FREQ_RANGE_HZ": (UE_CPU_FREQ_MIN_HZ, UE_CPU_FREQ_MAX_HZ),
        "EDGE_CPU_FREQ_RANGE_HZ": (EDGE_CPU_FREQ_MIN_HZ, EDGE_CPU_FREQ_MAX_HZ),
        "CLOUD_CPU_FREQ_HZ": CLOUD_CPU_FREQ_HZ,
        "TASK_DATA_SIZES_MB": TASK_DATA_SIZES_MB,
        "REPLAY_BUFFER_SIZE": REPLAY_BUFFER_SIZE,
        "BATCH_SIZE": BATCH_SIZE,
        "DISCOUNT_FACTOR": DISCOUNT_FACTOR,
        "SOFT_UPDATE_TAU": SOFT_UPDATE_TAU,
        "EXPLORATION": (EXPLORATION_START, EXPLORATION_MIN, EXPLORATION_DECAY),
    }


def implementation_assumption_summary() -> dict:
    """Return simulator assumptions not numerically reported by the paper."""
    return {
        "SIMULATION_STEPS": SIMULATION_STEPS,
        "NUM_EPISODES": NUM_EPISODES,
        "LR_ACTOR": LR_ACTOR,
        "LR_CRITIC": LR_CRITIC,
        "HIDDEN_DIM": HIDDEN_DIM,
        "UPDATE_EVERY": UPDATE_EVERY,
        "DT_BIAS_STD": DT_BIAS_STD,
        "REWARD_WEIGHTS": (W_TIME, W_ENERGY),
        "TASK_CPU_CYCLES_PER_BIT": TASK_CPU_CYCLES_PER_BIT,
        "ASSUMED_SLA_DEADLINES_S": ASSUMED_SLA_DEADLINES_S,
        "DEFAULT_LATENCY_BUDGET_S": DEFAULT_LATENCY_BUDGET_S,
        "REWARD_SCALE": REWARD_SCALE,
        "RANDOM_SEED": RANDOM_SEED,
    }
