import gymnasium as gym
import numpy as np


class NormalizedBoxObservation(gym.ObservationWrapper):
    def __init__(self, wrapped_env: gym.Env):
        super().__init__(wrapped_env)
        low = np.asarray(wrapped_env.observation_space.low, dtype=np.float32)
        high = np.asarray(wrapped_env.observation_space.high, dtype=np.float32)
        scale = high - low
        scale[scale == 0.0] = 1.0
        self._obs_low = low
        self._obs_scale = scale
        self.observation_space = gym.spaces.Box(
            low=-1.0,
            high=1.0,
            shape=wrapped_env.observation_space.shape,
            dtype=np.float32,
        )

    def observation(self, observation: np.ndarray) -> np.ndarray:
        normalized = 2.0 * ((np.asarray(observation, dtype=np.float32) - self._obs_low) / self._obs_scale) - 1.0
        return np.clip(normalized, -1.0, 1.0).astype(np.float32)


class FullMapObservation(gym.ObservationWrapper):
    """Fixed-size 7x7 exploratory observation with dirt and obstacle maps."""

    def __init__(self, wrapped_env: gym.Env):
        super().__init__(wrapped_env)
        rows = int(self.unwrapped.grid_rows)
        cols = int(self.unwrapped.grid_cols)
        if (rows, cols) != (7, 7):
            raise ValueError("FullMapObservation is currently intended for 7x7 experiments.")
        self._rows = rows
        self._cols = cols
        self.observation_space = gym.spaces.Box(
            low=-1.0, high=1.0, shape=(3 + rows * cols * 2,), dtype=np.float32
        )

    def observation(self, observation: np.ndarray) -> np.ndarray:
        state = self.unwrapped._current_state
        robot_row = 2.0 * (state.robot_pos[0] - 1) / max(self._rows - 1, 1) - 1.0
        robot_col = 2.0 * (state.robot_pos[1] - 1) / max(self._cols - 1, 1) - 1.0
        battery = 2.0 * float(state.battery) / max(self.unwrapped.battery_capacity, 1) - 1.0
        dirt_map = []
        obstacle_map = []
        obstacles = set(state.obstacles)
        for cell in self.unwrapped.cells:
            dirt = float(state.dirt[self.unwrapped.cell_to_idx[cell]])
            dirt_map.append(2.0 * dirt / max(self.unwrapped.dmax if self.unwrapped.dirt_mode == "continuous" else 3.0, 1e-9) - 1.0)
            obstacle_map.append(1.0 if cell in obstacles else -1.0)
        return np.asarray([robot_row, robot_col, battery, *dirt_map, *obstacle_map], dtype=np.float32)


class ClippedReward(gym.RewardWrapper):
    def __init__(self, wrapped_env: gym.Env, clip_value: float):
        super().__init__(wrapped_env)
        self.clip_value = float(clip_value)

    def reward(self, reward: float) -> float:
        return float(np.clip(reward, -self.clip_value, self.clip_value))


class ContinuousToDiscreteAction(gym.ActionWrapper):
    def __init__(self, wrapped_env: gym.Env):
        super().__init__(wrapped_env)
        if not isinstance(wrapped_env.action_space, gym.spaces.Discrete):
            raise TypeError("ContinuousToDiscreteAction requires a Discrete action space.")
        self._num_actions = int(wrapped_env.action_space.n)
        self.action_space = gym.spaces.Box(low=-1.0, high=1.0, shape=(1,), dtype=np.float32)

    def action(self, action: np.ndarray) -> int:
        scalar = float(np.asarray(action, dtype=np.float32).reshape(-1)[0])
        scaled = (np.clip(scalar, -1.0, 1.0) + 1.0) * 0.5 * (self._num_actions - 1)
        return int(np.rint(scaled))
