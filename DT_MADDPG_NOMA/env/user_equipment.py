# =============================================================================
# env/user_equipment.py
# User Equipment (UE) task model.
#
# In EdgeSimPy, a "User" has:
#   - coordinates           : [x, y]
#   - delay_slas            : {service_id: max_latency_ms}
#   - delays                : {service_id: current_latency_ms}
#   - making_requests       : {service_id: {app_id: True/False}}
#
# We extend this with a task generation model:
#   - data_bits   D_m   (task input size)
#   - cpu_cycles  C_m   (task computation load)
#   - latency_max T_max (from delay_sla)
# =============================================================================

from configs.config import (
    TASK_DATA_SIZES_MB, TASK_CPU_CYCLES_PER_BIT,
    DEFAULT_LATENCY_BUDGET_S, ASSUMED_SLA_DEADLINES_S
)


def get_task(agent_id: int) -> dict:
    """
    Return a deterministic task for agent_id.

    The paper reports task data sizes of 30, 40, 50, and 60 MB. CPU cycles
    per bit are not numerically reported, so TASK_CPU_CYCLES_PER_BIT is kept
    as an implementation assumption in config.py.
    """
    data_mb = TASK_DATA_SIZES_MB[agent_id % len(TASK_DATA_SIZES_MB)]
    data_bits = data_mb * 1e6 * 8
    return {
        "data_MB": data_mb,
        "data_bits": data_bits,
        "cpu_cycles": data_bits * TASK_CPU_CYCLES_PER_BIT,
    }


def _agent_index_from_user(user) -> int:
    try:
        return max(int(user.id) - 1, 0)
    except Exception:
        return 0


def get_latency_budget(user, agent_id: int = None) -> float:
    """
    Return the assumed SLA deadline in seconds.

    The paper does not numerically report exact SLA deadlines. EdgeSimPy sample
    datasets contain 500 ms delay_slas, which are inconsistent with 30--60 MB
    task uploads over the paper-reported 20 MHz NOMA link. We therefore use the
    task-size SLA assumptions defined in config.py.
    """
    idx = agent_id if agent_id is not None else _agent_index_from_user(user)
    task_size = TASK_DATA_SIZES_MB[idx % len(TASK_DATA_SIZES_MB)]
    return float(ASSUMED_SLA_DEADLINES_S.get(task_size, DEFAULT_LATENCY_BUDGET_S))


def get_current_delay(user) -> float:
    """Current experienced latency (seconds) from EdgeSimPy User object."""
    try:
        svc_id = str(list(user.delays.keys())[0])
        return float(user.delays.get(svc_id, 0)) / 1000.0
    except Exception:
        return 0.0


def get_sensitivity_weights(agent_id: int) -> tuple:
    """
    Return (w_time, w_energy) for this agent.
    Heterogeneous UEs have different preferences.
    """
    w_time   = 0.4 + 0.1 * (agent_id % 3)   # 0.4, 0.5, 0.6
    w_energy = 1.0 - w_time
    return float(w_time), float(w_energy)
