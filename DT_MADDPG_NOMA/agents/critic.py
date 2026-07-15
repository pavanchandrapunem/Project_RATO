# =============================================================================
# agents/critic.py
# Centralised Critic network for MADDPG.
#
# CTDE principle (Centralised Training, Decentralised Execution):
#   - At TRAINING time, the critic sees ALL agents' states + ALL agents' actions.
#   - At EXECUTION time, only the actor is used (decentralised).
#
# Input  : concatenation of [all_states, all_actions]
#           total_state_dim  = state_dim  × N_agents
#           total_action_dim = action_dim × N_agents
# Output : scalar Q-value
# =============================================================================

import torch
import torch.nn as nn
import torch.nn.functional as F


class Critic(nn.Module):
    """
    Three-hidden-layer MLP critic.
    Injects actions after the first layer (a common trick for stability).
    """

    def __init__(self,
                 total_state_dim:  int,
                 total_action_dim: int,
                 hidden_dim:       int = 256):
        super().__init__()

        # First layer: process states only
        self.fc_s = nn.Sequential(
            nn.Linear(total_state_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
        )

        # Second+ layers: process states + actions jointly
        self.fc_sa = nn.Sequential(
            nn.Linear(hidden_dim + total_action_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1),
        )

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=1.0)
                nn.init.zeros_(m.bias)

    def forward(self,
                all_states:  torch.Tensor,
                all_actions: torch.Tensor) -> torch.Tensor:
        """
        Args:
            all_states  : Tensor [B, total_state_dim]
            all_actions : Tensor [B, total_action_dim]
        Returns:
            q_value     : Tensor [B, 1]
        """
        s = self.fc_s(all_states)
        sa = torch.cat([s, all_actions], dim=-1)
        return self.fc_sa(sa)
