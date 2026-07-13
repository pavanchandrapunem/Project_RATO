#!/usr/bin/env python3
"""Fast structural validation of the no-GNN paper implementation."""

from __future__ import annotations

import sys
from pathlib import Path
import numpy as np

PKG = Path(__file__).resolve().parent
ROOT = PKG.parent
for path in (str(ROOT), str(PKG)):
    if path not in sys.path:
        sys.path.insert(0, path)

from paper_reproduction.config import PaperConfig
from paper_reproduction.environment import PaperRATOEnv


def main() -> None:
    cfg = PaperConfig()
    cfg.num_episodes = 1
    cfg.steps_per_episode = 1
    env = PaperRATOEnv(cfg, variant="dt_maddpg")
    obs = env.reset(task_size_mb=40.0, episode_seed=cfg.seed)
    assert obs.shape == (20, env.observation_dim)
    assert cfg.channel_bandwidth_hz == 20e6
    assert cfg.total_transmit_power_w == 10.0
    assert cfg.gaussian_noise_power_w == 2e-12
    assert cfg.tau == 0.0003
    assert cfg.batch_size == 64
    assert cfg.replay_capacity == 10_000
    assert cfg.discrete_levels == 17

    raw = np.full((cfg.num_ues, cfg.continuous_action_dim_per_ue), 0.5, dtype=np.float32)
    raw[:, 2] = 1.0  # local edge mode
    decoded = env.decode_continuous_actions(raw)
    next_obs, rewards, done, info = env.step(decoded)
    assert done
    assert np.all(np.isfinite(next_obs))
    assert np.all(np.isfinite(rewards))
    assert abs(float(np.sum(info["cluster_power_coefficients"])) - 1.0) < 1e-8
    assert 0.0 <= float(info["offload_success_rate"]) <= 1.0
    assert float(info["load_variance"]) >= 0.0

    print("Paper implementation structural validation: PASS")
    print(f"Observation dimension: {env.observation_dim}")
    print(f"Continuous action dimension per UE: {cfg.continuous_action_dim_per_ue}")
    print(f"D3QN/MADQN discrete actions per UE: {cfg.discrete_action_count}")


if __name__ == "__main__":
    main()
