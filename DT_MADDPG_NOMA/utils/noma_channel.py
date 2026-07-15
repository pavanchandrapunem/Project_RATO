# =============================================================================
# utils/noma_channel.py
# NOMA channel model utilities.
#
# Implements the physical-layer model from Section III-C of the paper:
#   - Free-space + path-loss channel gain  |h_mk|²
#   - SINR calculation with Successive Interference Cancellation (SIC)
#   - Shannon upload rate  R = B · log₂(1 + SINR)
#   - NOMA sum-rate and fairness metrics
# =============================================================================

import numpy as np
from configs.config import BANDWIDTH_HZ, NOISE_POWER, MAX_TX_POWER, PATH_LOSS_EXP


def channel_gain(distance: float) -> float:
    """
    Path-loss channel gain  |h|² = d^{-α}.
    Args:
        distance : metres between UE and base station
    Returns:
        float : dimensionless channel gain
    """
    return 1.0 / (max(distance, 1.0) ** PATH_LOSS_EXP)


def sinr_noma(h_k: float, p_k: float, interference_power: float) -> float:
    """
    SINR for a single UE after SIC removes stronger users.
    Args:
        h_k               : channel gain of target UE
        p_k               : transmit power allocated to target UE  [W]
        interference_power: sum of h_j * p_j for weaker UEs (j < k)
    Returns:
        float : SINR (linear)
    """
    signal = h_k * p_k
    return signal / (interference_power + NOISE_POWER)


def shannon_rate(sinr: float) -> float:
    """Shannon capacity  R = B · log₂(1 + SINR)  [bits/s]."""
    return BANDWIDTH_HZ * np.log2(1.0 + max(sinr, 0.0))


def noma_sum_rate(channel_gains: list, power_allocs: list) -> float:
    """
    Total cluster upload capacity using NOMA-SIC.
    Args:
        channel_gains : list of |h_k|² sorted ascending (weakest first)
        power_allocs  : list of power fractions λ_k (sum to 1)
    Returns:
        float : sum rate  [bits/s]
    """
    n = len(channel_gains)
    total = 0.0
    for k in range(n):
        interference = sum(
            channel_gains[j] * power_allocs[j] * MAX_TX_POWER
            for j in range(k)
        )
        s = sinr_noma(channel_gains[k], power_allocs[k] * MAX_TX_POWER, interference)
        total += shannon_rate(s)
    return total


def noma_fairness(rates: list) -> float:
    """
    Jain's fairness index  J = (Σr_k)² / (n · Σr_k²).
    Returns 1.0 for perfect fairness, 1/n for max unfairness.
    """
    if not rates:
        return 1.0
    n   = len(rates)
    s1  = sum(rates)
    s2  = sum(r ** 2 for r in rates)
    return (s1 ** 2) / (n * s2 + 1e-12)


def upload_latency(data_bits: float, rate_bps: float) -> float:
    """T_upload = D / R  [seconds]."""
    return data_bits / max(rate_bps, 1.0)
