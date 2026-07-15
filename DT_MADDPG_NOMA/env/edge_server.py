# =============================================================================
# env/edge_server.py
# Edge Server utility functions used by the Digital Twin and reward module.
# Wraps EdgeSimPy EdgeServer objects with helper methods needed by our pipeline.
# =============================================================================


def get_es_features(es) -> dict:
    """
    Return a dict of normalised edge server resource metrics.
    es : EdgeSimPy EdgeServer object
    """
    cpu_util  = es.cpu_demand    / max(es.cpu,    1)
    mem_util  = es.memory_demand / max(es.memory, 1)
    disk_util = es.disk_demand   / max(es.disk,   1)
    cpu_free  = 1.0 - cpu_util
    mem_free  = 1.0 - mem_util
    disk_free = 1.0 - disk_util
    power     = es.get_power_consumption()

    return {
        "id":         es.id,
        "cpu_util":   cpu_util,
        "mem_util":   mem_util,
        "disk_util":  disk_util,
        "cpu_free":   cpu_free,
        "mem_free":   mem_free,
        "disk_free":  disk_free,
        "power":      power,
        "overloaded": cpu_util > 1.0 or mem_util > 1.0,
    }


def load_variance(es_list) -> float:
    """
    Variance of CPU utilisation across all edge servers.
    Used as the load-balance term η_balance in the reward.
    """
    import numpy as np
    ratios = [es.cpu_demand / max(es.cpu, 1) for es in es_list]
    return float(np.var(ratios)) if ratios else 0.0


def count_overloaded(es_list) -> int:
    """Number of edge servers where cpu_demand > cpu capacity."""
    return sum(1 for es in es_list if es.cpu_demand > es.cpu)
