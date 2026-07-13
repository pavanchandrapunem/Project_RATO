"""Paper-specific implementations of DT-MADDPG, MADDPG, DDPG, D3QN and MADQN."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional
import copy
import random
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn, optim

from .config import PaperConfig
from .networks import (
    CentralisedCritic,
    ContinuousActor,
    DuelingQNetwork,
    GlobalActor,
    GlobalCritic,
    QNetwork,
)
from .replay import MultiAgentReplayBuffer, SingleAgentReplayBuffer


def resolve_device(config: PaperConfig) -> torch.device:
    if config.device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if config.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but torch.cuda.is_available() is False")
    return torch.device(config.device)


def soft_update(source: nn.Module, target: nn.Module, tau: float) -> None:
    with torch.no_grad():
        for src, dst in zip(source.parameters(), target.parameters()):
            dst.mul_(1.0 - tau).add_(src, alpha=tau)


def cpu_state_dict(module: nn.Module) -> Dict[str, torch.Tensor]:
    return {name: tensor.detach().cpu() for name, tensor in module.state_dict().items()}


def normalise_hybrid_actions_np(actions: np.ndarray) -> np.ndarray:
    """Restore bounds and probability-simplex constraints after exploration."""
    output = np.asarray(actions, dtype=np.float32).copy()
    output[..., :2] = np.clip(output[..., :2], 0.0, 1.0)
    for start, end in ((2, 5), (5, output.shape[-1])):
        segment = np.maximum(output[..., start:end], 0.0)
        sums = segment.sum(axis=-1, keepdims=True)
        width = max(end - start, 1)
        fallback = np.full_like(segment, 1.0 / width)
        output[..., start:end] = np.where(sums > 1e-8, segment / np.maximum(sums, 1e-8), fallback)
    return output


class BaseController:
    continuous_actions: bool = True

    def act(self, observations: np.ndarray, explore: bool) -> np.ndarray:
        raise NotImplementedError

    def observe(self, observations, actions, rewards, next_observations, dones) -> None:
        raise NotImplementedError

    def update(self) -> Dict[str, float]:
        raise NotImplementedError

    def save(self, path: str | Path) -> None:
        raise NotImplementedError

    def load(self, path: str | Path) -> None:
        raise NotImplementedError


class MADDPGController(BaseController):
    """One actor and one centralised critic per UE (CTDE)."""

    continuous_actions = True

    def __init__(self, config: PaperConfig, observation_dim: int):
        self.cfg = config
        self.M = config.num_ues
        self.obs_dim = observation_dim
        self.act_dim = config.continuous_action_dim_per_ue
        self.device = resolve_device(config)
        self.rng = np.random.default_rng(config.seed)
        self.epsilon = float(config.epsilon_start)

        total_obs = self.M * self.obs_dim
        total_act = self.M * self.act_dim

        self.actors = nn.ModuleList(
            [ContinuousActor(self.obs_dim, self.act_dim, config.hidden_dim) for _ in range(self.M)]
        ).to(self.device)
        self.target_actors = copy.deepcopy(self.actors).to(self.device)
        self.critics = nn.ModuleList(
            [CentralisedCritic(total_obs, total_act, config.hidden_dim) for _ in range(self.M)]
        ).to(self.device)
        self.target_critics = copy.deepcopy(self.critics).to(self.device)

        self.actor_optimisers = [
            optim.Adam(actor.parameters(), lr=config.actor_learning_rate)
            for actor in self.actors
        ]
        self.critic_optimisers = [
            optim.Adam(critic.parameters(), lr=config.critic_learning_rate)
            for critic in self.critics
        ]
        self.buffer = MultiAgentReplayBuffer(config.replay_capacity, config.seed)

    def act(self, observations: np.ndarray, explore: bool = True) -> np.ndarray:
        observations = np.asarray(observations, dtype=np.float32)
        if observations.shape != (self.M, self.obs_dim):
            raise ValueError(f"Expected observations {(self.M, self.obs_dim)}, got {observations.shape}")

        actions = []
        for m, actor in enumerate(self.actors):
            tensor = torch.as_tensor(observations[m], device=self.device).unsqueeze(0)
            actor.eval()
            with torch.no_grad():
                action = actor(tensor).squeeze(0).cpu().numpy()
            actor.train()
            actions.append(action)
        output = np.asarray(actions, dtype=np.float32)

        # Eqs. (40)-(41): epsilon-gated Gaussian exploration.
        if explore:
            mask = self.rng.random(self.M) <= self.epsilon
            noise = self.rng.normal(
                0.0,
                self.cfg.gaussian_noise_std,
                size=output.shape,
            ).astype(np.float32)
            output[mask] = np.clip(output[mask] + noise[mask], 0.0, 1.0)
            self.epsilon = max(
                self.cfg.epsilon_end,
                self.epsilon * self.cfg.epsilon_decay,
            )
        return normalise_hybrid_actions_np(output)

    def observe(self, observations, actions, rewards, next_observations, dones) -> None:
        self.buffer.push(observations, actions, rewards, next_observations, dones)

    def update(self) -> Dict[str, float]:
        if len(self.buffer) < self.cfg.batch_size:
            return {}
        collected: Dict[str, List[float]] = {"actor_loss": [], "critic_loss": []}

        for _ in range(self.cfg.updates_per_step):
            obs, act, rew, next_obs, done = self.buffer.sample(self.cfg.batch_size)
            t_obs = torch.as_tensor(obs, device=self.device)
            t_act = torch.as_tensor(act, device=self.device)
            t_rew = torch.as_tensor(rew, device=self.device)
            t_next = torch.as_tensor(next_obs, device=self.device)
            t_done = torch.as_tensor(done, device=self.device)

            batch = t_obs.shape[0]
            flat_obs = t_obs.reshape(batch, -1)
            flat_act = t_act.reshape(batch, -1)
            flat_next = t_next.reshape(batch, -1)

            with torch.no_grad():
                target_actions = torch.cat(
                    [self.target_actors[j](t_next[:, j, :]) for j in range(self.M)],
                    dim=-1,
                )

            for m in range(self.M):
                # Critic, Eqs. (42)-(43)
                with torch.no_grad():
                    target_q = self.target_critics[m](flat_next, target_actions)
                    y = t_rew[:, m : m + 1] + self.cfg.gamma_discount * (
                        1.0 - t_done[:, m : m + 1]
                    ) * target_q
                current_q = self.critics[m](flat_obs, flat_act)
                critic_loss = F.mse_loss(current_q, y)
                self.critic_optimisers[m].zero_grad(set_to_none=True)
                critic_loss.backward()
                nn.utils.clip_grad_norm_(
                    self.critics[m].parameters(),
                    self.cfg.gradient_clip_critic,
                )
                self.critic_optimisers[m].step()

                # Actor, Eq. (44).  Only actor m receives gradients.
                policy_actions = []
                for j in range(self.M):
                    if j == m:
                        policy_actions.append(self.actors[j](t_obs[:, j, :]))
                    else:
                        with torch.no_grad():
                            policy_actions.append(self.actors[j](t_obs[:, j, :]))
                joint_policy = torch.cat(policy_actions, dim=-1)
                for parameter in self.critics[m].parameters():
                    parameter.requires_grad_(False)
                actor_loss = -self.critics[m](flat_obs, joint_policy).mean()
                self.actor_optimisers[m].zero_grad(set_to_none=True)
                actor_loss.backward()
                nn.utils.clip_grad_norm_(
                    self.actors[m].parameters(),
                    self.cfg.gradient_clip_actor,
                )
                self.actor_optimisers[m].step()
                for parameter in self.critics[m].parameters():
                    parameter.requires_grad_(True)

                soft_update(self.actors[m], self.target_actors[m], self.cfg.tau)
                soft_update(self.critics[m], self.target_critics[m], self.cfg.tau)
                collected["actor_loss"].append(float(actor_loss.detach().cpu()))
                collected["critic_loss"].append(float(critic_loss.detach().cpu()))

        return {name: float(np.mean(values)) for name, values in collected.items() if values}

    def save(self, path: str | Path) -> None:
        data = {
            "algorithm": "maddpg",
            "config": self.cfg.to_dict(),
            "epsilon": self.epsilon,
            "actors": [cpu_state_dict(module) for module in self.actors],
            "target_actors": [cpu_state_dict(module) for module in self.target_actors],
            "critics": [cpu_state_dict(module) for module in self.critics],
            "target_critics": [cpu_state_dict(module) for module in self.target_critics],
        }
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(data, path)

    def load(self, path: str | Path) -> None:
        data = torch.load(Path(path), map_location=self.device)
        for module, state in zip(self.actors, data["actors"]):
            module.load_state_dict(state)
        for module, state in zip(self.target_actors, data.get("target_actors", data["actors"])):
            module.load_state_dict(state)
        for module, state in zip(self.critics, data["critics"]):
            module.load_state_dict(state)
        for module, state in zip(self.target_critics, data.get("target_critics", data["critics"])):
            module.load_state_dict(state)
        self.epsilon = float(data.get("epsilon", self.cfg.epsilon_end))


class DDPGController(BaseController):
    """Single actor-critic controlling all UEs, as described for DDPG baseline."""

    continuous_actions = True

    def __init__(self, config: PaperConfig, observation_dim: int):
        self.cfg = config
        self.M = config.num_ues
        self.obs_dim = observation_dim
        self.act_dim = config.continuous_action_dim_per_ue
        self.device = resolve_device(config)
        self.rng = np.random.default_rng(config.seed + 100)
        self.epsilon = float(config.epsilon_start)

        global_obs = self.M * self.obs_dim
        global_act = self.M * self.act_dim
        self.actor = GlobalActor(global_obs, self.M, self.act_dim, config.hidden_dim).to(self.device)
        self.target_actor = copy.deepcopy(self.actor).to(self.device)
        self.critic = GlobalCritic(global_obs, global_act, config.hidden_dim).to(self.device)
        self.target_critic = copy.deepcopy(self.critic).to(self.device)
        self.actor_opt = optim.Adam(self.actor.parameters(), lr=config.actor_learning_rate)
        self.critic_opt = optim.Adam(self.critic.parameters(), lr=config.critic_learning_rate)
        self.buffer = SingleAgentReplayBuffer(config.replay_capacity, config.seed + 100)

    def act(self, observations: np.ndarray, explore: bool = True) -> np.ndarray:
        state = np.asarray(observations, dtype=np.float32).reshape(1, -1)
        tensor = torch.as_tensor(state, device=self.device)
        self.actor.eval()
        with torch.no_grad():
            action = self.actor(tensor).cpu().numpy().reshape(self.M, self.act_dim)
        self.actor.train()
        if explore:
            masks = self.rng.random(self.M) <= self.epsilon
            noise = self.rng.normal(0.0, self.cfg.gaussian_noise_std, size=action.shape)
            action[masks] = np.clip(action[masks] + noise[masks], 0.0, 1.0)
            self.epsilon = max(
                self.cfg.epsilon_end,
                self.epsilon * self.cfg.epsilon_decay,
            )
        return normalise_hybrid_actions_np(action)

    def observe(self, observations, actions, rewards, next_observations, dones) -> None:
        self.buffer.push(
            np.asarray(observations).reshape(-1),
            np.asarray(actions).reshape(-1),
            float(np.sum(rewards)),
            np.asarray(next_observations).reshape(-1),
            float(np.max(dones)),
        )

    def update(self) -> Dict[str, float]:
        if len(self.buffer) < self.cfg.batch_size:
            return {}
        actor_losses, critic_losses = [], []
        for _ in range(self.cfg.updates_per_step):
            state, action, reward, next_state, done = self.buffer.sample(self.cfg.batch_size)
            s = torch.as_tensor(state, device=self.device)
            a = torch.as_tensor(action, device=self.device, dtype=torch.float32)
            r = torch.as_tensor(reward, device=self.device).unsqueeze(1)
            ns = torch.as_tensor(next_state, device=self.device)
            d = torch.as_tensor(done, device=self.device).unsqueeze(1)

            with torch.no_grad():
                next_a = self.target_actor(ns)
                y = r + self.cfg.gamma_discount * (1.0 - d) * self.target_critic(ns, next_a)
            q = self.critic(s, a)
            critic_loss = F.mse_loss(q, y)
            self.critic_opt.zero_grad(set_to_none=True)
            critic_loss.backward()
            nn.utils.clip_grad_norm_(self.critic.parameters(), self.cfg.gradient_clip_critic)
            self.critic_opt.step()

            for parameter in self.critic.parameters():
                parameter.requires_grad_(False)
            actor_loss = -self.critic(s, self.actor(s)).mean()
            self.actor_opt.zero_grad(set_to_none=True)
            actor_loss.backward()
            nn.utils.clip_grad_norm_(self.actor.parameters(), self.cfg.gradient_clip_actor)
            self.actor_opt.step()
            for parameter in self.critic.parameters():
                parameter.requires_grad_(True)

            soft_update(self.actor, self.target_actor, self.cfg.tau)
            soft_update(self.critic, self.target_critic, self.cfg.tau)
            actor_losses.append(float(actor_loss.detach().cpu()))
            critic_losses.append(float(critic_loss.detach().cpu()))
        return {
            "actor_loss": float(np.mean(actor_losses)),
            "critic_loss": float(np.mean(critic_losses)),
        }

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "algorithm": "ddpg",
                "config": self.cfg.to_dict(),
                "epsilon": self.epsilon,
                "actor": cpu_state_dict(self.actor),
                "target_actor": cpu_state_dict(self.target_actor),
                "critic": cpu_state_dict(self.critic),
                "target_critic": cpu_state_dict(self.target_critic),
            },
            path,
        )

    def load(self, path: str | Path) -> None:
        data = torch.load(Path(path), map_location=self.device)
        self.actor.load_state_dict(data["actor"])
        self.target_actor.load_state_dict(data.get("target_actor", data["actor"]))
        self.critic.load_state_dict(data["critic"])
        self.target_critic.load_state_dict(data.get("target_critic", data["critic"]))
        self.epsilon = float(data.get("epsilon", self.cfg.epsilon_end))


class SharedD3QNController(BaseController):
    """One shared Dueling Double-DQN used by every UE (D3QN benchmark)."""

    continuous_actions = False

    def __init__(self, config: PaperConfig, observation_dim: int):
        self.cfg = config
        self.M = config.num_ues
        self.obs_dim = observation_dim
        self.action_count = config.discrete_action_count
        self.device = resolve_device(config)
        self.rng = np.random.default_rng(config.seed + 200)
        self.epsilon = float(config.epsilon_start)
        self.update_count = 0

        self.online = DuelingQNetwork(observation_dim, self.action_count, config.hidden_dim).to(self.device)
        self.target = copy.deepcopy(self.online).to(self.device)
        self.opt = optim.Adam(self.online.parameters(), lr=config.dqn_learning_rate)
        self.buffer = SingleAgentReplayBuffer(config.replay_capacity, config.seed + 200)

    def act(self, observations: np.ndarray, explore: bool = True) -> np.ndarray:
        obs = np.asarray(observations, dtype=np.float32)
        with torch.no_grad():
            q = self.online(torch.as_tensor(obs, device=self.device))
            greedy = q.argmax(dim=1).cpu().numpy()
        if explore:
            random_mask = self.rng.random(self.M) <= self.epsilon
            random_actions = self.rng.integers(0, self.action_count, size=self.M)
            greedy[random_mask] = random_actions[random_mask]
            self.epsilon = max(
                self.cfg.epsilon_end,
                self.epsilon * self.cfg.epsilon_decay,
            )
        return greedy.astype(np.int64)

    def observe(self, observations, actions, rewards, next_observations, dones) -> None:
        for m in range(self.M):
            self.buffer.push(
                observations[m],
                int(actions[m]),
                float(rewards[m]),
                next_observations[m],
                float(dones[m]),
            )

    def update(self) -> Dict[str, float]:
        if len(self.buffer) < self.cfg.batch_size:
            return {}
        losses = []
        for _ in range(self.cfg.updates_per_step):
            state, action, reward, next_state, done = self.buffer.sample(self.cfg.batch_size)
            s = torch.as_tensor(state, device=self.device)
            a = torch.as_tensor(action, device=self.device, dtype=torch.long).reshape(-1, 1)
            r = torch.as_tensor(reward, device=self.device).reshape(-1, 1)
            ns = torch.as_tensor(next_state, device=self.device)
            d = torch.as_tensor(done, device=self.device).reshape(-1, 1)

            q = self.online(s).gather(1, a)
            with torch.no_grad():
                next_action = self.online(ns).argmax(dim=1, keepdim=True)
                next_q = self.target(ns).gather(1, next_action)
                y = r + self.cfg.gamma_discount * (1.0 - d) * next_q
            loss = F.smooth_l1_loss(q, y)
            self.opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(self.online.parameters(), self.cfg.gradient_clip_critic)
            self.opt.step()
            self.update_count += 1
            if self.update_count % self.cfg.target_update_interval_dqn == 0:
                self.target.load_state_dict(self.online.state_dict())
            losses.append(float(loss.detach().cpu()))
        return {"q_loss": float(np.mean(losses))}

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "algorithm": "d3qn",
                "config": self.cfg.to_dict(),
                "epsilon": self.epsilon,
                "online": cpu_state_dict(self.online),
                "target": cpu_state_dict(self.target),
            },
            path,
        )

    def load(self, path: str | Path) -> None:
        data = torch.load(Path(path), map_location=self.device)
        self.online.load_state_dict(data["online"])
        self.target.load_state_dict(data.get("target", data["online"]))
        self.epsilon = float(data.get("epsilon", self.cfg.epsilon_end))


class MADQNController(BaseController):
    """Independent DQN agent per UE with discretised hybrid actions."""

    continuous_actions = False

    def __init__(self, config: PaperConfig, observation_dim: int):
        self.cfg = config
        self.M = config.num_ues
        self.obs_dim = observation_dim
        self.action_count = config.discrete_action_count
        self.device = resolve_device(config)
        self.rng = np.random.default_rng(config.seed + 300)
        self.epsilon = float(config.epsilon_start)
        self.update_count = 0

        self.online = nn.ModuleList(
            [QNetwork(observation_dim, self.action_count, config.hidden_dim) for _ in range(self.M)]
        ).to(self.device)
        self.target = copy.deepcopy(self.online).to(self.device)
        self.optimisers = [
            optim.Adam(network.parameters(), lr=config.dqn_learning_rate)
            for network in self.online
        ]
        per_agent_capacity = config.replay_capacity
        self.buffers = [
            SingleAgentReplayBuffer(per_agent_capacity, config.seed + 300 + m)
            for m in range(self.M)
        ]

    def act(self, observations: np.ndarray, explore: bool = True) -> np.ndarray:
        obs = np.asarray(observations, dtype=np.float32)
        actions = np.zeros(self.M, dtype=np.int64)
        for m in range(self.M):
            if explore and self.rng.random() <= self.epsilon:
                actions[m] = int(self.rng.integers(0, self.action_count))
            else:
                with torch.no_grad():
                    q = self.online[m](
                        torch.as_tensor(obs[m], device=self.device).unsqueeze(0)
                    )
                    actions[m] = int(q.argmax(dim=1).item())
        if explore:
            self.epsilon = max(
                self.cfg.epsilon_end,
                self.epsilon * self.cfg.epsilon_decay,
            )
        return actions

    def observe(self, observations, actions, rewards, next_observations, dones) -> None:
        for m in range(self.M):
            self.buffers[m].push(
                observations[m],
                int(actions[m]),
                float(rewards[m]),
                next_observations[m],
                float(dones[m]),
            )

    def update(self) -> Dict[str, float]:
        losses = []
        for m in range(self.M):
            if len(self.buffers[m]) < self.cfg.batch_size:
                continue
            for _ in range(self.cfg.updates_per_step):
                state, action, reward, next_state, done = self.buffers[m].sample(self.cfg.batch_size)
                s = torch.as_tensor(state, device=self.device)
                a = torch.as_tensor(action, device=self.device, dtype=torch.long).reshape(-1, 1)
                r = torch.as_tensor(reward, device=self.device).reshape(-1, 1)
                ns = torch.as_tensor(next_state, device=self.device)
                d = torch.as_tensor(done, device=self.device).reshape(-1, 1)

                q = self.online[m](s).gather(1, a)
                with torch.no_grad():
                    next_q = self.target[m](ns).max(dim=1, keepdim=True).values
                    y = r + self.cfg.gamma_discount * (1.0 - d) * next_q
                loss = F.smooth_l1_loss(q, y)
                self.optimisers[m].zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(
                    self.online[m].parameters(),
                    self.cfg.gradient_clip_critic,
                )
                self.optimisers[m].step()
                losses.append(float(loss.detach().cpu()))

        self.update_count += 1
        if self.update_count % self.cfg.target_update_interval_dqn == 0:
            for online, target in zip(self.online, self.target):
                target.load_state_dict(online.state_dict())
        return {"q_loss": float(np.mean(losses))} if losses else {}

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "algorithm": "madqn",
                "config": self.cfg.to_dict(),
                "epsilon": self.epsilon,
                "online": [cpu_state_dict(module) for module in self.online],
                "target": [cpu_state_dict(module) for module in self.target],
            },
            path,
        )

    def load(self, path: str | Path) -> None:
        data = torch.load(Path(path), map_location=self.device)
        for module, state in zip(self.online, data["online"]):
            module.load_state_dict(state)
        for module, state in zip(self.target, data.get("target", data["online"])):
            module.load_state_dict(state)
        self.epsilon = float(data.get("epsilon", self.cfg.epsilon_end))


def build_controller(
    algorithm: str,
    config: PaperConfig,
    observation_dim: int,
) -> BaseController:
    name = algorithm.lower()
    if name in {"dt_maddpg", "maddpg"}:
        return MADDPGController(config, observation_dim)
    if name == "ddpg":
        return DDPGController(config, observation_dim)
    if name == "d3qn":
        return SharedD3QNController(config, observation_dim)
    if name == "madqn":
        return MADQNController(config, observation_dim)
    raise ValueError(f"Unsupported algorithm {algorithm!r}")
