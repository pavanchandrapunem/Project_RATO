# =============================================================================
# env/digital_twin.py
# Digital Twin Layer
#
# Responsibilities:
#   1. Mirror the live EdgeSimPy environment each tick
#   2. Build the node-feature matrix and edge_index for the GNN
#   3. Model NOMA clusters (UE → nearest ES assignment, SIC ordering)
#   4. Expose state vectors consumed by each MADDPG agent
#
# Pipeline stage:  End Devices → Digital Twin Layer → GNN Encoder
# =============================================================================

import numpy as np
import torch
from torch_geometric.data import Data

from configs.config import (
    BANDWIDTH_HZ, NOISE_POWER, MAX_TX_POWER, PATH_LOSS_EXP, DT_BIAS_STD,
    GNN_IN_CHANNELS, GNN_EMBED_DIM,
    CHANNEL_GAIN_DB_MIN, CHANNEL_GAIN_DB_MAX, RANDOM_SEED, NUM_CLOUD_SERVERS,
    TASK_DATA_SIZES_MB
)
from env.user_equipment import get_latency_budget


# ── Helpers ───────────────────────────────────────────────────────────────────

def _dist(a, b) -> float:
    """Euclidean distance between two [x,y] coordinate pairs."""
    return float(np.linalg.norm(np.array(a) - np.array(b)))


def _channel_gain(distance: float) -> float:
    """Simplified path-loss channel gain  |h|² = d^{-α}."""
    return 1.0 / (max(distance, 1.0) ** PATH_LOSS_EXP)


def _db_to_linear(db_value: float) -> float:
    """Convert channel gain in dB to linear scale."""
    return 10.0 ** (db_value / 10.0)


# ── NOMA Cluster ──────────────────────────────────────────────────────────────

class NOMACluster:
    """
    Represents one NOMA cluster: a group of UEs served by the same edge server
    on a shared sub-channel.

    SIC decoding order: ascending channel gain (weakest UE decoded last).
    Power allocation: higher power to weaker channels (standard NOMA).
    """

    def __init__(self, ue_ids: list, channel_gains: list):
        # Sort ascending: weakest channel first → decoded last (most power)
        order = np.argsort(channel_gains)
        self.ue_ids        = [ue_ids[i]        for i in order]
        self.channel_gains = [channel_gains[i] for i in order]
        self.power_alloc   = self._default_alloc()

    # ------------------------------------------------------------------

    def _default_alloc(self) -> np.ndarray:
        n = len(self.ue_ids)
        if n == 0:
            return np.array([])
        # Exponential allocation: more power to weaker channels
        w = np.array([2 ** (n - i) for i in range(n)], dtype=float)
        return w / w.sum()

    def set_power_alloc(self, alloc: np.ndarray):
        """Override from MADDPG action. Clip and re-normalise."""
        a = np.clip(alloc, 0.0, 1.0)
        s = a.sum()
        self.power_alloc = a / s if s > 1e-8 else self._default_alloc()

    def sinr(self, ue_index: int) -> float:
        """
        SINR at the base-station for UE at ue_index after SIC.
        UEs with index > ue_index are NOT yet decoded (they remain as interference).
        UEs with index < ue_index have been decoded and cancelled.
        """
        h  = self.channel_gains[ue_index]
        pk = self.power_alloc[ue_index] * MAX_TX_POWER
        # Interference: UEs with lower index (stronger channels, decoded later in SIC)
        # Wait — in standard NOMA: decode weakest (lowest |h|²) last.
        # So for UE at ue_index, UEs 0..ue_index-1 (weaker) have NOT been decoded yet
        # and cause interference; UEs ue_index+1..N-1 (stronger) already decoded.
        interference = sum(
            self.channel_gains[j] * self.power_alloc[j] * MAX_TX_POWER
            for j in range(ue_index)           # weaker UEs not yet cancelled
        )
        return (h * pk) / (interference + NOISE_POWER)

    def upload_rate(self, ue_index: int) -> float:
        """Shannon capacity R = B · log₂(1 + SINR)  [bits/s]."""
        return BANDWIDTH_HZ * np.log2(1.0 + self.sinr(ue_index))


# ── Digital Twin ──────────────────────────────────────────────────────────────

class DigitalTwin:
    """
    Mirrors the EdgeSimPy physical layer and exposes:
      • graph_data()        → torch_geometric.data.Data  (fed to GNN)
      • state_for_agent()   → flat numpy array           (fed to MADDPG actor)
      • update()            → sync with current sim tick
    """

    def __init__(self, simulator, dt_bias_std: float = DT_BIAS_STD):
        self.sim        = simulator
        self.bias_std   = dt_bias_std
        self._bias      = np.zeros(1)   # updated each tick
        self._step      = 0

        # Populated by _build_topology (called once after simulator.initialize)
        self._es_list   = []            # ordered list of EdgeServer objects
        self._us_list   = []            # ordered list of User objects
        self._ns_index  = {}            # NetworkSwitch → int index
        self._adj_src   = []            # edge_index source  list
        self._adj_dst   = []            # edge_index dest    list
        self._clusters  = {}            # es_id → NOMACluster
        self._rng       = np.random.default_rng(RANDOM_SEED)

        self._build_topology()

    # ── One-time topology construction ──────────────────────────────────────

    def _build_topology(self):
        from edge_sim_py import EdgeServer, User, NetworkSwitch, NetworkLink

        self._es_list = list(EdgeServer.all())
        self._us_list = list(User.all())

        # Map every NetworkSwitch to an integer index (graph node index)
        for i, ns in enumerate(NetworkSwitch.all()):
            self._ns_index[ns] = i

        # Build COO adjacency list from NetworkLinks (bidirectional)
        for link in NetworkLink.all():
            n0, n1 = link.nodes
            i0 = self._ns_index.get(n0)
            i1 = self._ns_index.get(n1)
            if i0 is not None and i1 is not None:
                self._adj_src.extend([i0, i1])
                self._adj_dst.extend([i1, i0])

        self._build_noma_clusters()

    def _build_noma_clusters(self):
        """
        Assign each UE to the nearest EdgeServer and form NOMA clusters.

        The paper reports channel gains sampled between -20 dB and -14 dB.
        Distance is used only for association; the channel gain itself is
        sampled from the reported dB range.
        """
        from edge_sim_py import EdgeServer, User

        buckets = {es.id: {"ue_ids": [], "gains": []} for es in EdgeServer.all()}

        for user in User.all():
            best_es, best_g = None, -1.0
            for es in EdgeServer.all():
                association_gain = _channel_gain(_dist(user.coordinates, es.coordinates))
                if association_gain > best_g:
                    best_g, best_es = association_gain, es
            if best_es is not None:
                channel_gain_db = self._rng.uniform(CHANNEL_GAIN_DB_MIN,
                                                    CHANNEL_GAIN_DB_MAX)
                buckets[best_es.id]["ue_ids"].append(user.id)
                buckets[best_es.id]["gains"].append(_db_to_linear(channel_gain_db))

        for es in self._es_list:
            b = buckets[es.id]
            if b["ue_ids"]:
                self._clusters[es.id] = NOMACluster(b["ue_ids"], b["gains"])

    # ── Per-tick update ──────────────────────────────────────────────────────

    def update(self, step: int):
        """Call at the start of each simulation tick."""
        self._step = step
        # Inject small Gaussian DT modelling bias Δf (per edge server)
        self._bias = np.random.normal(0.0, self.bias_std, len(self._es_list))

    # ── Node features for GNN ────────────────────────────────────────────────

    def _node_features(self, idx: int) -> np.ndarray:
        """
        6-dimensional feature vector for edge server at index idx:
          [cpu_free_ratio, mem_free_ratio, disk_free_ratio,
           power_norm, load_ratio, dt_bias]
        """
        es = self._es_list[idx]
        bias = float(self._bias[idx]) if idx < len(self._bias) else 0.0

        cpu_free  = max(es.cpu    - es.cpu_demand,    0) / max(es.cpu,    1)
        mem_free  = max(es.memory - es.memory_demand, 0) / max(es.memory, 1)
        disk_free = max(es.disk   - es.disk_demand,   0) / max(es.disk,   1)
        pwr_norm  = es.get_power_consumption() / 300.0   # normalise by ~max
        load      = es.cpu_demand / max(es.cpu, 1)

        return np.array([cpu_free, mem_free, disk_free, pwr_norm, load, bias],
                        dtype=np.float32)

    # ── PyG graph (for GNN) ──────────────────────────────────────────────────

    def graph_data(self) -> Data:
        """
        Returns a torch_geometric.data.Data object:
          x          : [num_nodes, 6]   node feature matrix
          edge_index : [2, num_edges]   COO adjacency (long)
        num_nodes = number of NetworkSwitches (each ES maps to its NS).
        """
        num_ns = len(self._ns_index)
        if num_ns == 0:
            return Data(x=torch.zeros(1, GNN_IN_CHANNELS),
                        edge_index=torch.zeros(2, 0, dtype=torch.long))

        # Build per-NS feature by summing its attached edge servers
        ns_feats = np.zeros((num_ns, GNN_IN_CHANNELS), dtype=np.float32)
        for idx, es in enumerate(self._es_list):
            # Find the NS attached to this ES
            from edge_sim_py import NetworkSwitch
            for ns in NetworkSwitch.all():
                if any(getattr(e, 'id', None) == es.id for e in ns.edge_servers):
                    ni = self._ns_index.get(ns, None)
                    if ni is not None:
                        ns_feats[ni] += self._node_features(idx)
                    break

        x = torch.tensor(ns_feats, dtype=torch.float32)

        if self._adj_src:
            edge_index = torch.tensor([self._adj_src, self._adj_dst],
                                      dtype=torch.long)
        else:
            # No links — self-loops only
            idx_list = list(range(num_ns))
            edge_index = torch.tensor([idx_list, idx_list], dtype=torch.long)

        return Data(x=x, edge_index=edge_index)

    # ── Per-agent state vector (for MADDPG actor) ────────────────────────────

    def state_for_agent(self, agent_id: int,
                        graph_emb: np.ndarray) -> np.ndarray:
        """
        Flat state vector for agent agent_id (one agent per UE):
          [graph_embedding (GNN_EMBED_DIM),
           task_data_norm, task_cpu_norm, latency_budget_norm,
           remaining_power_norm, w_time, w_energy]

        graph_emb : 1-D numpy array of length GNN_EMBED_DIM
        """
        local_feats = np.zeros(6, dtype=np.float32)

        if agent_id < len(self._us_list):
            user = self._us_list[agent_id]
            try:
                svc_id = str(list(user.delay_slas.keys())[0])
                lat_budget = get_latency_budget(user, agent_id)
                raw_delay = user.delays.get(svc_id, 0)
                cur_delay = float(raw_delay or 0.0) / 1000.0
            except Exception:
                lat_budget, cur_delay = 0.5, 0.0

            # Task parameters synthesised per agent (heterogeneous UEs)
            task_data = TASK_DATA_SIZES_MB[agent_id % len(TASK_DATA_SIZES_MB)]
            task_data = task_data / max(TASK_DATA_SIZES_MB)
            task_cpu  = 0.3 + 0.05 * (agent_id % 4)  # assumed CPU-cycle proxy
            w_time    = 0.5 + 0.05 * (agent_id % 3)
            w_energy  = 1.0 - w_time
            rem_power = max(0.0, 1.0 - cur_delay)

            local_feats = np.array(
                [task_data, task_cpu, lat_budget, rem_power, w_time, w_energy],
                dtype=np.float32
            )

        return np.concatenate([graph_emb.flatten().astype(np.float32),
                               local_feats])

    # ── NOMA helpers (used by reward.py) ─────────────────────────────────────

    def get_upload_rate(self, user_id: int, es_id: int) -> float:
        """Upload rate [bits/s] for user→ES via NOMA SIC."""
        cluster = self._clusters.get(es_id)
        if cluster is None or user_id not in cluster.ue_ids:
            return BANDWIDTH_HZ        # fallback: full BW
        idx = cluster.ue_ids.index(user_id)
        return cluster.upload_rate(idx)

    def set_noma_power(self, es_id: int, alloc: np.ndarray):
        """Update NOMA power allocation for a cluster (from MADDPG action)."""
        cluster = self._clusters.get(es_id)
        if cluster is not None:
            cluster.set_power_alloc(alloc)

    def get_noma_power_sum(self, es_id: int) -> float:
        """Return the current sum of NOMA power coefficients for validation."""
        cluster = self._clusters.get(es_id)
        if cluster is None or len(cluster.power_alloc) == 0:
            return 1.0
        return float(np.sum(cluster.power_alloc))

    def get_noma_cluster_size(self, es_id: int) -> int:
        """Return number of UEs in the NOMA cluster attached to es_id."""
        cluster = self._clusters.get(es_id)
        return len(cluster.ue_ids) if cluster is not None else 0

    # ── Accessors ────────────────────────────────────────────────────────────

    def num_edge_servers(self) -> int:
        return len(self._es_list)

    def num_users(self) -> int:
        return len(self._us_list)

    def num_cloud_servers(self) -> int:
        return NUM_CLOUD_SERVERS

    def get_edge_server(self, idx: int):
        return self._es_list[idx] if idx < len(self._es_list) else None

    def get_user(self, idx: int):
        return self._us_list[idx] if idx < len(self._us_list) else None

    def get_all_power(self) -> float:
        return sum(es.get_power_consumption() for es in self._es_list)
