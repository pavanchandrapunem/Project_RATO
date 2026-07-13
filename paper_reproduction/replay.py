"""Replay buffers used by the paper-reproduction agents."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Deque, List, Sequence, Tuple
import random
import numpy as np


class MultiAgentReplayBuffer:
    """Stores one joint transition for all UEs per item."""

    def __init__(self, capacity: int, seed: int = 0):
        self._buffer: Deque[Tuple[np.ndarray, ...]] = deque(maxlen=int(capacity))
        self._rng = random.Random(seed)

    def push(
        self,
        observations: np.ndarray,
        actions: np.ndarray,
        rewards: np.ndarray,
        next_observations: np.ndarray,
        dones: np.ndarray,
    ) -> None:
        self._buffer.append(
            (
                np.asarray(observations, dtype=np.float32).copy(),
                np.asarray(actions, dtype=np.float32).copy(),
                np.asarray(rewards, dtype=np.float32).copy(),
                np.asarray(next_observations, dtype=np.float32).copy(),
                np.asarray(dones, dtype=np.float32).copy(),
            )
        )

    def sample(self, batch_size: int):
        batch = self._rng.sample(self._buffer, int(batch_size))
        obs, act, rew, next_obs, done = zip(*batch)
        return (
            np.stack(obs, axis=0),
            np.stack(act, axis=0),
            np.stack(rew, axis=0),
            np.stack(next_obs, axis=0),
            np.stack(done, axis=0),
        )

    def __len__(self) -> int:
        return len(self._buffer)


class SingleAgentReplayBuffer:
    """Stores flat transitions for DDPG or DQN-style agents."""

    def __init__(self, capacity: int, seed: int = 0):
        self._buffer: Deque[Tuple[np.ndarray, ...]] = deque(maxlen=int(capacity))
        self._rng = random.Random(seed)

    def push(self, state, action, reward, next_state, done) -> None:
        self._buffer.append(
            (
                np.asarray(state, dtype=np.float32).copy(),
                np.asarray(action).copy(),
                float(reward),
                np.asarray(next_state, dtype=np.float32).copy(),
                float(done),
            )
        )

    def sample(self, batch_size: int):
        batch = self._rng.sample(self._buffer, int(batch_size))
        state, action, reward, next_state, done = zip(*batch)
        return (
            np.stack(state, axis=0),
            np.asarray(action),
            np.asarray(reward, dtype=np.float32),
            np.stack(next_state, axis=0),
            np.asarray(done, dtype=np.float32),
        )

    def __len__(self) -> int:
        return len(self._buffer)
