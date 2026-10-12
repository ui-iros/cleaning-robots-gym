from __future__ import annotations

import argparse
import sys
from pathlib import Path

import gymnasium as gym
from gymnasium.wrappers import RecordVideo

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))

import cleaning_robots_gym


def record_random_policy(
    episodes: int,
    steps_per_episode: int,
    output_dir: str | Path,
    seed: int,
) -> None:
    cleaning_robots_gym.register_envs()
    env = gym.make("CleaningRobots-v0", render_mode="rgb_array")
    env = RecordVideo(
        env,
        video_folder=str(output_dir),
        episode_trigger=lambda episode_id: episode_id < episodes,
        name_prefix="cleaning-robots-v0",
    )

    for episode in range(episodes):
        obs, _ = env.reset(seed=seed + episode)
        for _ in range(steps_per_episode):
            action = env.action_space.sample()
            obs, _, terminated, truncated, _ = env.step(action)
            if terminated or truncated:
                break

    env.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Record CleaningRobots-v0 rollout videos.")
    parser.add_argument("--episodes", type=int, default=1)
    parser.add_argument("--steps_per_episode", type=int, default=500)
    parser.add_argument("--output_dir", type=str, default="logs/videos")
    parser.add_argument("--seed", type=int, default=12345)
    args = parser.parse_args()
    record_random_policy(args.episodes, args.steps_per_episode, args.output_dir, args.seed)


if __name__ == "__main__":
    main()
