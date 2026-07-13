"""Neural networks for DT-MADDPG, MADDPG, DDPG, D3QN, and MADQN."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def _initialise_linear_layers(module: nn.Module, gain: float = 1.0) -> None:
    """Fast Xavier initialisation; the paper does not prescribe an initializer."""
    for layer in module.modules():
        if isinstance(layer, nn.Linear):
            nn.init.xavier_uniform_(layer.weight, gain=gain)
            nn.init.zeros_(layer.bias)


def _hybrid_action_transform(raw: torch.Tensor) -> torch.Tensor:
    """Apply paper-compatible activations to one or more UE action vectors.

    Layout per UE:
      [gamma, lambda_preference, local-edge, collaborative-edge, cloud,
       target_ES_0, ..., target_ES_{K-1}]

    The paper specifies continuous gamma/lambda and Softmax probabilities for
    discrete association decisions.
    """
    if raw.size(-1) < 6:
        raise ValueError("Hybrid action vector is too short")
    continuous = torch.sigmoid(raw[..., :2])
    association = torch.softmax(raw[..., 2:5], dim=-1)
    target_server = torch.softmax(raw[..., 5:], dim=-1)
    return torch.cat([continuous, association, target_server], dim=-1)


class ContinuousActor(nn.Module):
    """Decentralised actor producing the paper's hybrid action representation."""

    def __init__(self, observation_dim: int, action_dim: int, hidden_dim: int):
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Linear(observation_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
        )
        self.output = nn.Linear(hidden_dim // 2, action_dim)
        _initialise_linear_layers(self, gain=0.01)

    def forward(self, observation: torch.Tensor) -> torch.Tensor:
        return _hybrid_action_transform(self.output(self.backbone(observation)))


class CentralisedCritic(nn.Module):
    """Critic receiving all agents' observations and actions (CTDE)."""

    def __init__(self, total_observation_dim: int, total_action_dim: int, hidden_dim: int):
        super().__init__()
        self.state_net = nn.Sequential(
            nn.Linear(total_observation_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
        )
        self.joint_net = nn.Sequential(
            nn.Linear(hidden_dim + total_action_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1),
        )
        _initialise_linear_layers(self, gain=1.0)

    def forward(self, observations: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        state_features = self.state_net(observations)
        return self.joint_net(torch.cat([state_features, actions], dim=-1))


class GlobalActor(nn.Module):
    """Single DDPG actor controlling all UEs in one high-dimensional action."""

    def __init__(
        self,
        global_state_dim: int,
        num_agents: int,
        action_dim_per_agent: int,
        hidden_dim: int,
    ):
        super().__init__()
        self.num_agents = int(num_agents)
        self.action_dim_per_agent = int(action_dim_per_agent)
        global_action_dim = self.num_agents * self.action_dim_per_agent
        wide = max(hidden_dim * 2, 256)
        self.backbone = nn.Sequential(
            nn.Linear(global_state_dim, wide),
            nn.LayerNorm(wide),
            nn.ReLU(),
            nn.Linear(wide, wide),
            nn.LayerNorm(wide),
            nn.ReLU(),
            nn.Linear(wide, hidden_dim),
            nn.ReLU(),
        )
        self.output = nn.Linear(hidden_dim, global_action_dim)
        _initialise_linear_layers(self, gain=0.01)

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        raw = self.output(self.backbone(state))
        shaped = raw.reshape(-1, self.num_agents, self.action_dim_per_agent)
        transformed = _hybrid_action_transform(shaped)
        return transformed.reshape(raw.shape[0], -1)


class GlobalCritic(nn.Module):
    """Single DDPG critic for the flattened system state and joint action."""

    def __init__(self, global_state_dim: int, global_action_dim: int, hidden_dim: int):
        super().__init__()
        wide = max(hidden_dim * 2, 256)
        self.net = nn.Sequential(
            nn.Linear(global_state_dim + global_action_dim, wide),
            nn.LayerNorm(wide),
            nn.ReLU(),
            nn.Linear(wide, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1),
        )
        _initialise_linear_layers(self, gain=1.0)

    def forward(self, state: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([state, action], dim=-1))


class DuelingQNetwork(nn.Module):
    """Dueling Q architecture used by the D3QN benchmark."""

    def __init__(self, observation_dim: int, action_count: int, hidden_dim: int):
        super().__init__()
        self.feature = nn.Sequential(
            nn.Linear(observation_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        self.value = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1),
        )
        self.advantage = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, action_count),
        )
        _initialise_linear_layers(self, gain=1.0)

    def forward(self, observation: torch.Tensor) -> torch.Tensor:
        features = self.feature(observation)
        value = self.value(features)
        advantage = self.advantage(features)
        return value + advantage - advantage.mean(dim=-1, keepdim=True)


class QNetwork(nn.Module):
    """Standard Q network used by each MADQN agent."""

    def __init__(self, observation_dim: int, action_count: int, hidden_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(observation_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_count),
        )
        _initialise_linear_layers(self, gain=1.0)

    def forward(self, observation: torch.Tensor) -> torch.Tensor:
        return self.net(observation)
