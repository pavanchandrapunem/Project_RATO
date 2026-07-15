# =============================================================================
# agents/replay_buffer.py
# Shared experience replay buffer for MADDPG (centralised training).
# Stores (states, actions, rewards, next_states, dones) tuples for all agents.
# =============================================================================

import numpy as np
import random
from collections import deque


class ReplayBuffer:
    """
    Fixed-capacity circular replay buffer.
    Each transition stores data for ALL agents simultaneously,
    enabling centralised critic training.
    """

    def __init__(self, capacity: int):
        self.buf      = deque(maxlen=capacity)
        self.capacity = capacity

    def push(self,
             states:      list,   # list of np.ndarray, one per agent
             actions:     list,   # list of np.ndarray, one per agent
             rewards:     list,   # list of float
             next_states: list,   # list of np.ndarray, one per agent
             dones:       list):  # list of float (0.0 or 1.0)
        self.buf.append((states, actions, rewards, next_states, dones))

    def sample(self, batch_size: int):
        """
        Returns:
            batch_states      : list of np.ndarray [B, state_dim] per agent
            batch_actions     : list of np.ndarray [B, action_dim] per agent
            batch_rewards     : np.ndarray [B, N]
            batch_next_states : list of np.ndarray [B, state_dim] per agent
            batch_dones       : np.ndarray [B]
        """
        batch = random.sample(self.buf, batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)

        n_agents = len(states[0])

        # Per-agent stacked arrays
        b_states  = [np.stack([s[i] for s in states])      for i in range(n_agents)]
        b_actions = [np.stack([a[i] for a in actions])     for i in range(n_agents)]
        b_next    = [np.stack([s[i] for s in next_states]) for i in range(n_agents)]

        b_rewards = np.array(rewards,  dtype=np.float32)   # [B, N]
        b_dones   = np.array(dones,    dtype=np.float32)   # [B, N]

        return b_states, b_actions, b_rewards, b_next, b_dones

    def __len__(self) -> int:
        return len(self.buf)

    def ready(self, batch_size: int) -> bool:
        return len(self) >= batch_size
