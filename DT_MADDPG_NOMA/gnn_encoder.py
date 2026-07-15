# =============================================================================
# DT_MADDPG_NOMA/gnn_encoder.py
# GNN Encoder — Graph Convolutional Network for the Digital Twin graph.
#
# Extends the MyGNN pattern from EdgeAISIM/GNN.py with:
#   - Batch normalisation for stable training
#   - Global mean pooling for a single graph-level embedding
#   - Clean encode() wrapper consumed by the main simulation loop
#
# Input  : (x, edge_index) from DigitalTwin.graph_data()
#           x          : [num_nodes, GNN_IN_CHANNELS=6]
#           edge_index : [2, num_edges]
# Output : node_emb   : [num_nodes, GNN_EMBED_DIM]
#           graph_emb  : [GNN_EMBED_DIM]   (global mean pool)
# =============================================================================

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import MessagePassing
from torch_geometric.utils import add_self_loops

from configs.config import GNN_IN_CHANNELS, GNN_HIDDEN_DIM, GNN_EMBED_DIM, GNN_NUM_LAYERS


class GCNLayer(MessagePassing):
    """
    Single graph convolutional layer with mean aggregation.
    Mirrors the message-passing structure of EdgeAISIM's MyGNN.
    Adds BatchNorm for training stability.
    """

    def __init__(self, in_ch: int, out_ch: int):
        super().__init__(aggr="mean")
        self.lin = nn.Linear(in_ch, out_ch)
        self.bn  = nn.BatchNorm1d(out_ch)

    def forward(self, x, edge_index):
        edge_index, _ = add_self_loops(edge_index, num_nodes=x.size(0))
        x = self.lin(x)
        return self.propagate(edge_index, x=x)

    def message(self, x_j):
        return x_j

    def update(self, aggr_out):
        # BatchNorm requires >1 sample; skip in single-graph inference mode
        if aggr_out.size(0) > 1:
            return F.relu(self.bn(aggr_out))
        return F.relu(aggr_out)


class GNNEncoder(nn.Module):
    """
    Multi-layer GCN that encodes the Digital Twin topology graph.

    Architecture:
        GCNLayer(6  → 64)
        GCNLayer(64 → 64)
        GCNLayer(64 → 32)
        Linear projection(32 → 32) + ReLU
        Global mean pool → graph_emb [32]
    """

    def __init__(self):
        super().__init__()
        dims = [GNN_IN_CHANNELS] + [GNN_HIDDEN_DIM] * (GNN_NUM_LAYERS - 1) + [GNN_EMBED_DIM]
        self.layers = nn.ModuleList([
            GCNLayer(dims[i], dims[i + 1]) for i in range(GNN_NUM_LAYERS)
        ])
        self.proj = nn.Linear(GNN_EMBED_DIM, GNN_EMBED_DIM)
        self.reconstruction_head = nn.Linear(GNN_EMBED_DIM, GNN_IN_CHANNELS)

    def forward(self, x, edge_index):
        for layer in self.layers:
            x = layer(x, edge_index)
        node_emb  = F.relu(self.proj(x))          # [N, embed_dim]
        graph_emb = node_emb.mean(dim=0)           # [embed_dim]
        return node_emb, graph_emb

    def reconstruct_node_features(self, node_emb):
        """Decode node embeddings back to normalized Digital Twin node features."""
        return self.reconstruction_head(node_emb)

    def encode(self, graph_data):
        """
        Convenience wrapper used by the main simulation loop.
        Args:
            graph_data : torch_geometric.data.Data from DigitalTwin.graph_data()
        Returns:
            node_emb  : np.ndarray [N, embed_dim]
            graph_emb : np.ndarray [embed_dim]
        """
        self.eval()
        with torch.no_grad():
            ne, ge = self.forward(graph_data.x, graph_data.edge_index)
        return ne.cpu().numpy(), ge.cpu().numpy()
