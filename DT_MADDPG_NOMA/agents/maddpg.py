# =============================================================================
# agents/maddpg.py
# MADDPG Controller — manages N agents, one per UE.
#
# Follows the CTDE (Centralised Training / Decentralised Execution) paradigm:
#   - Each agent has its own Actor  (acts on own state only)
#   - Each agent has its own Critic (trained on ALL states + ALL actions)
#   - One shared ReplayBuffer
#
# Paper reference: Section IV-B  DT-Driven MADDPG Algorithm
# =============================================================================

import os
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F

from agents.actor        import Actor
from agents.critic       import Critic
from agents.replay_buffer import ReplayBuffer
from utils.training_diagnostics import grad_norm
from configs.config import (
    GAMMA, TAU, LR_ACTOR, LR_CRITIC, HIDDEN_DIM,
    BUFFER_SIZE, BATCH_SIZE, UPDATE_EVERY, NOISE_SIGMA, NOISE_DECAY,
    EXPLORATION_MIN
)


class MADDPGAgent:
    """Single MADDPG agent (one per UE)."""

    def __init__(self,
                 agent_id:         int,
                 state_dim:        int,
                 action_dim:       int,
                 total_state_dim:  int,
                 total_action_dim: int,
                 device:           torch.device):

        self.id         = agent_id
        self.action_dim = action_dim
        self.device     = device
        self._noise     = NOISE_SIGMA

        # ── Actor (online + target) ────────────────────────────────────────
        self.actor        = Actor(state_dim, action_dim, HIDDEN_DIM).to(device)
        self.actor_target = Actor(state_dim, action_dim, HIDDEN_DIM).to(device)
        self.actor_target.load_state_dict(self.actor.state_dict())
        self.actor_opt    = optim.Adam(self.actor.parameters(), lr=LR_ACTOR)

        # ── Critic (online + target) ───────────────────────────────────────
        self.critic        = Critic(total_state_dim, total_action_dim, HIDDEN_DIM).to(device)
        self.critic_target = Critic(total_state_dim, total_action_dim, HIDDEN_DIM).to(device)
        self.critic_target.load_state_dict(self.critic.state_dict())
        self.critic_opt    = optim.Adam(self.critic.parameters(), lr=LR_CRITIC)

    # ── Act ───────────────────────────────────────────────────────────────────

    def act(self, state: np.ndarray, explore: bool = True) -> np.ndarray:
        """
        Return action given the agent's own state.
        explore=True adds Gaussian noise for ε-greedy-style exploration.
        """
        s = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        self.actor.eval()
        with torch.no_grad():
            action = self.actor(s).cpu().numpy().flatten()
        self.actor.train()

        if explore:
            noise  = np.random.normal(0.0, self._noise, size=action.shape)
            action = np.clip(action + noise, 0.0, 1.0)
            self._noise = max(self._noise * NOISE_DECAY, EXPLORATION_MIN)

        return action.astype(np.float32)

    # ── Soft update ───────────────────────────────────────────────────────────

    def soft_update(self):
        """Polyak averaging: θ_target ← τ·θ + (1-τ)·θ_target."""
        for p, pt in zip(self.actor.parameters(),  self.actor_target.parameters()):
            pt.data.copy_(TAU * p.data + (1.0 - TAU) * pt.data)
        for p, pt in zip(self.critic.parameters(), self.critic_target.parameters()):
            pt.data.copy_(TAU * p.data + (1.0 - TAU) * pt.data)


# ═════════════════════════════════════════════════════════════════════════════

class MADDPGController:
    """
    Manages all N MADDPG agents + shared replay buffer.

    Action space per agent:
        [gamma, lambda_k, xi_kk, xi_cs, sel_0, ..., sel_{K-1}]
        dimension = 4 + num_edge_servers

    State per agent:
        GNN graph embedding  (GNN_EMBED_DIM)
      + local UE features    (6)
        dimension = GNN_EMBED_DIM + 6
    """

    def __init__(self,
                 num_agents:       int,
                 state_dim:        int,
                 num_edge_servers: int):

        self.n          = num_agents
        self.state_dim  = state_dim
        self.action_dim = 4 + num_edge_servers

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"[MADDPG] device = {self.device} | "
              f"agents = {num_agents} | action_dim = {self.action_dim}")

        total_s = state_dim      * num_agents
        total_a = self.action_dim * num_agents

        self.agents = [
            MADDPGAgent(i, state_dim, self.action_dim, total_s, total_a, self.device)
            for i in range(num_agents)
        ]

        self.buffer  = ReplayBuffer(BUFFER_SIZE)
        self._step   = 0

    # ── Act ───────────────────────────────────────────────────────────────────

    def act(self, states: list, explore: bool = True) -> list:
        """
        Args:
            states  : list of np.ndarray, one per agent [state_dim]
            explore : whether to add exploration noise
        Returns:
            list of np.ndarray actions, one per agent [action_dim]
        """
        return [self.agents[i].act(states[i], explore) for i in range(self.n)]

    # ── Store transition ──────────────────────────────────────────────────────

    def store(self, states, actions, rewards, next_states, dones):
        """Push one environment transition to the replay buffer."""
        self.buffer.push(states, actions, rewards, next_states, dones)

    # ── Update ────────────────────────────────────────────────────────────────

    def update(self) -> dict:
        """
        Sample a mini-batch and update all agents' actor + critic networks.
        Returns dict of losses (empty if buffer not ready).
        """
        self._step += 1
        if not self.buffer.ready(BATCH_SIZE):
            return {}
        if self._step % UPDATE_EVERY != 0:
            return {}

        b_states, b_actions, b_rewards, b_next, b_dones = \
            self.buffer.sample(BATCH_SIZE)

        # Convert to tensors
        t_s  = [torch.FloatTensor(s).to(self.device) for s in b_states]
        t_a  = [torch.FloatTensor(a).to(self.device) for a in b_actions]
        t_ns = [torch.FloatTensor(s).to(self.device) for s in b_next]
        t_r  = torch.FloatTensor(b_rewards).to(self.device)   # [B, N]
        t_d  = torch.FloatTensor(b_dones).to(self.device)     # [B, N]

        all_s  = torch.cat(t_s,  dim=1)   # [B, total_state_dim]
        all_a  = torch.cat(t_a,  dim=1)   # [B, total_action_dim]
        all_ns = torch.cat(t_ns, dim=1)

        losses = {}

        for i, agent in enumerate(self.agents):
            r = t_r[:, i].unsqueeze(1)     # [B, 1]
            d = t_d[:, i].unsqueeze(1)

            # ── Critic update ──────────────────────────────────────────────
            with torch.no_grad():
                next_actions = torch.cat([
                    self.agents[j].actor_target(t_ns[j]) for j in range(self.n)
                ], dim=1)
                q_target = r + GAMMA * (1.0 - d) * \
                           agent.critic_target(all_ns, next_actions)

            q_current   = agent.critic(all_s, all_a)
            critic_loss = F.mse_loss(q_current, q_target)

            agent.critic_opt.zero_grad()
            critic_loss.backward()
            nn.utils.clip_grad_norm_(agent.critic.parameters(), 1.0)
            critic_grad_norm = grad_norm(agent.critic.parameters())
            agent.critic_opt.step()

            # ── Actor update ───────────────────────────────────────────────
            # Re-compute all actions, replacing agent i's with current policy
            new_actions_list = []
            for j in range(self.n):
                if j == i:
                    new_actions_list.append(agent.actor(t_s[i]))
                else:
                    new_actions_list.append(t_a[j].detach())
            new_all_a = torch.cat(new_actions_list, dim=1)

            actor_loss = -agent.critic(all_s, new_all_a).mean()

            agent.actor_opt.zero_grad()
            actor_loss.backward()
            nn.utils.clip_grad_norm_(agent.actor.parameters(), 0.5)
            actor_grad_norm = grad_norm(agent.actor.parameters())
            agent.actor_opt.step()

            # ── Soft update target networks ────────────────────────────────
            agent.soft_update()

            losses[f"agent_{i}/critic"] = float(critic_loss)
            losses[f"agent_{i}/actor"]  = float(actor_loss)
            losses[f"agent_{i}/critic_grad_norm"] = float(critic_grad_norm)
            losses[f"agent_{i}/actor_grad_norm"] = float(actor_grad_norm)

        return losses

    # ── Checkpoint ────────────────────────────────────────────────────────────

    def save(self, path: str = "maddpg_checkpoint.pt"):
        data = {
            "_meta": {
                "num_agents": self.n,
                "state_dim": self.state_dim,
                "action_dim": self.action_dim,
            }
        }
        for i, ag in enumerate(self.agents):
            data[f"actor_{i}"]  = ag.actor.state_dict()
            data[f"critic_{i}"] = ag.critic.state_dict()
        torch.save(data, path)
        print(f"[MADDPG] Checkpoint saved → {path}")

    def _checkpoint_compatible(self, data: dict) -> tuple:
        meta = data.get("_meta", {})
        if meta:
            expected = {
                "num_agents": self.n,
                "state_dim": self.state_dim,
                "action_dim": self.action_dim,
            }
            mismatches = [
                f"{k}: checkpoint={meta.get(k)} current={v}"
                for k, v in expected.items()
                if meta.get(k) != v
            ]
            return len(mismatches) == 0, mismatches

        actor_keys = [k for k in data if k.startswith("actor_")]
        if len(actor_keys) != self.n:
            return False, [f"num_agents: checkpoint={len(actor_keys)} current={self.n}"]

        first_actor = data.get("actor_0", {})
        if "net.0.weight" in first_actor and first_actor["net.0.weight"].shape[1] != self.state_dim:
            return False, [
                "state_dim: checkpoint="
                f"{first_actor['net.0.weight'].shape[1]} current={self.state_dim}"
            ]
        if "net.8.weight" in first_actor and first_actor["net.8.weight"].shape[0] != self.action_dim:
            return False, [
                "action_dim: checkpoint="
                f"{first_actor['net.8.weight'].shape[0]} current={self.action_dim}"
            ]
        return True, []

    def load(self, path: str = "maddpg_checkpoint.pt") -> bool:
        if not os.path.exists(path):
            print(f"[MADDPG] No checkpoint found at {path}")
            return False
        data = torch.load(path, map_location=self.device)
        compatible, mismatches = self._checkpoint_compatible(data)
        if not compatible:
            print("[MADDPG] Checkpoint skipped due to incompatible shape/config:")
            for mismatch in mismatches:
                print(f"  - {mismatch}")
            return False
        for i, ag in enumerate(self.agents):
            if f"actor_{i}" in data:
                ag.actor.load_state_dict(data[f"actor_{i}"])
                ag.critic.load_state_dict(data[f"critic_{i}"])
        print(f"[MADDPG] Checkpoint loaded ← {path}")
        return True
