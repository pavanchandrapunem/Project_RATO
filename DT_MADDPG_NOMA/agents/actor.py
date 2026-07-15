# =============================================================================
# agents/actor.py
# Actor network for MADDPG.
#
# Input  : agent's own GNN-encoded state  [state_dim]
# Output : continuous action vector       [action_dim]  ∈ (0, 1) via Sigmoid
#
# Action layout (action_dim = 4 + num_edge_servers):
#   [0]  gamma    – task offloading ratio
#   [1]  lambda_k – NOMA power coefficient
#   [2]  xi_kk   – collaborative-ES offload weight
#   [3]  xi_cs   – cloud offload weight
#   [4:] sel_k   – soft server selection logits (one per ES)
# =============================================================================

import torch
import torch.nn as nn
import torch.nn.functional as F


class Actor(nn.Module):
    """
    Three-hidden-layer MLP actor.
    Uses LayerNorm for training stability with continuous actions.
    Output is sigmoid-squashed to (0, 1).
    """

    def __init__(self, state_dim: int, action_dim: int, hidden_dim: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, action_dim),
            nn.Sigmoid(),   # all outputs in (0, 1)
        )
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=0.01)
                nn.init.zeros_(m.bias)

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        """
        Args:
            state : Tensor [B, state_dim] or [state_dim]
        Returns:
            action : Tensor [B, action_dim] in (0, 1)
        """
        return self.net(state)
