from gymnasium.envs.registration import register
from gymnasium.envs.registration import registry

ENV_ID = "CleaningRobots-v0"


def register_envs() -> None:
    """Register Cleaning Robots Gym environments with Gymnasium."""
    if ENV_ID in registry:
        return
    register(
        id=ENV_ID,
        entry_point="cleaning_robots_gym.envs.cleaning_robot_env:CleaningRobotEnv",
        kwargs={"config_name": "cleaning_robots_v0.yaml"},
        max_episode_steps=500,
        order_enforce=False,
        disable_env_checker=True,
    )


register_envs()

from cleaning_robots_gym.envs.cleaning_robot_env import CleaningRobotEnv
from cleaning_robots_gym.envs.cleaning_robot_env import VacuumCleaningEnv
from cleaning_robots_gym.envs.cleaning_robot_env import load_env_config

__all__ = [
    "CleaningRobotEnv",
    "ENV_ID",
    "VacuumCleaningEnv",
    "load_env_config",
    "register_envs",
]
