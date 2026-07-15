# =============================================================================
# env/cloud.py
# Cloud server model for the three-tier (UE / Edge / Cloud) offloading system.
#
# EdgeSimPy does not natively model a cloud tier.
# We represent it as a virtual, always-available server with:
#   - very high compute capacity
#   - non-negligible backhaul latency to any edge server
#   - lower energy efficiency than edge servers
# =============================================================================

from configs.config import CLOUD_CPU_FREQ_HZ, CS_ENERGY_EFF, EDGE_CLOUD_RATE_BPS


class CloudServer:
    """
    Singleton-style cloud server. Instantiate once and pass to reward.py.
    """
    def __init__(self):
        self.freq          = CLOUD_CPU_FREQ_HZ
        self.energy_eff    = CS_ENERGY_EFF  # energy per cycle  [J/cycle]
        self.backhaul_bw   = EDGE_CLOUD_RATE_BPS
        self._is_available = True

    def exec_latency(self, cpu_cycles: float) -> float:
        """T_exec = C / f_cloud  [seconds]."""
        return cpu_cycles / self.freq

    def backhaul_latency(self, data_bits: float) -> float:
        """T_backhaul = D / BW_backhaul  [seconds]."""
        return data_bits / max(self.backhaul_bw, 1.0)

    def exec_energy(self, cpu_cycles: float) -> float:
        """E = κ · C · f²  [Joules]."""
        return self.energy_eff * cpu_cycles * (self.freq ** 2)

    @property
    def available(self) -> bool:
        return self._is_available


# Module-level singleton
cloud = CloudServer()
