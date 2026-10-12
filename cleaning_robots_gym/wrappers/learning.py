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
