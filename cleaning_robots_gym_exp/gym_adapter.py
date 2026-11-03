"""Gymnasium adapter for the readable paper baseline."""
from __future__ import annotations

import numpy as np
import gymnasium as gym
from gymnasium import spaces

from paper_baseline import PaperCleaningEnv


class PaperCleaningGymEnv(gym.Env):
    metadata = {"render_modes": ["ansi"]}

    def __init__(self, config=None, seed=12345):
        self.core = PaperCleaningEnv(config=config, seed=seed)
        self.action_space = spaces.Discrete(len(self.core.ACTIONS))
        # [row, col, battery, 9 local statuses, delta_row, delta_col]
        self.observation_space = spaces.Box(
            low=np.asarray([1, 1, 0] + [-2] * 9 + [-3, -3], dtype=np.float32),
            high=np.asarray([self.core.rows, self.core.cols, self.core.cfg["battery_max"]]
                             + [self.core.cfg["dmax"]] * 9 + [3, 3], dtype=np.float32),
            dtype=np.float32,
        )

    def reset(self, *, seed=None, options=None):
        if seed is not None:
            self.core.rng = np.random.default_rng(seed)
        obs, info = self.core.reset()
        return obs, info

    def step(self, action):
        return self.core.step(int(action))

    def render(self):
        return self.core.render_ascii()

    def close(self):
        pass


if __name__ == "__main__":
    env = PaperCleaningGymEnv()
    obs, _ = env.reset()
    print("observation shape:", obs.shape)
    obs, reward, terminated, truncated, info = env.step(0)
    print("step result:", reward, info["action"])
    print(env.render())
