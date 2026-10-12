from __future__ import annotations

import json
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Type

import gymnasium as gym
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor

import _bootstrap  # noqa: F401 - enables direct execution from the checkout
import cleaning_robots_gym  # noqa: F401 - registers CleaningRobots-v0

ENV_ID = "CleaningRobots-v0"


def moving_average(data: List[float], window: int = 20) -> np.ndarray:
    if len(data) < window:
        return np.asarray(data, dtype=float)
    return np.convolve(np.asarray(data, dtype=float), np.ones(window) / window, mode="valid")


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


class EpisodeRewardCallback(BaseCallback):
    def __init__(
        self,
        algorithm_name: str,
        total_timesteps: int,
        log_interval_episodes: int = 50,
        log_interval_seconds: float = 30.0,
    ) -> None:
        super().__init__()
        self.algorithm_name = algorithm_name
        self.total_timesteps = int(total_timesteps)
        self.log_interval_episodes = int(log_interval_episodes)
        self.log_interval_seconds = float(log_interval_seconds)
        self.rewards: List[float] = []
        self.lengths: List[int] = []
        self.start_time = time.perf_counter()
        self.last_log_time = self.start_time
        self.last_log_episode = 0

    def _on_step(self) -> bool:
        infos = self.locals.get("infos", [])
        for info in infos:
            episode = info.get("episode")
            if episode is not None:
                self.rewards.append(float(episode["r"]))
                self.lengths.append(int(episode["l"]))

        episode_count = len(self.rewards)
        now = time.perf_counter()
        should_log_by_episode = (
            episode_count > 0
            and episode_count % self.log_interval_episodes == 0
            and episode_count != self.last_log_episode
        )
        should_log_by_time = now - self.last_log_time >= self.log_interval_seconds
        if should_log_by_episode or should_log_by_time:
            recent_rewards = self.rewards[-min(50, episode_count) :] if episode_count else []
            avg_reward = float(np.mean(recent_rewards)) if recent_rewards else float("nan")
            percent = 100.0 * min(self.num_timesteps, self.total_timesteps) / max(self.total_timesteps, 1)
            elapsed = now - self.start_time
            print(
                f"{self.algorithm_name} progress: "
                f"{self.num_timesteps}/{self.total_timesteps} timesteps "
                f"({percent:.1f}%), episodes={episode_count}, "
                f"avg_reward_50={avg_reward:.2f}, elapsed={elapsed:.1f}s",
                flush=True,
            )
            self.last_log_time = now
            self.last_log_episode = episode_count
        return True


def make_v0_env(
    seed: Optional[int] = None,
    reward_clip: Optional[float] = None,
    continuous_actions: bool = False,
    render_mode: Optional[str] = None,
) -> gym.Env:
    base_env = gym.make(ENV_ID, render_mode=render_mode)
    wrapped: gym.Env = NormalizedBoxObservation(base_env)
    if reward_clip is not None:
        wrapped = ClippedReward(wrapped, reward_clip)
    if continuous_actions:
        wrapped = ContinuousToDiscreteAction(wrapped)
    wrapped = Monitor(wrapped)
    if seed is not None:
        wrapped.reset(seed=int(seed))
    return wrapped


def make_v2_env(
    seed: Optional[int] = None,
    reward_clip: Optional[float] = None,
    continuous_actions: bool = False,
    render_mode: Optional[str] = None,
) -> gym.Env:
    return make_v0_env(
        seed=seed,
        reward_clip=reward_clip,
        continuous_actions=continuous_actions,
        render_mode=render_mode,
    )


def evaluate_model(
    model: Any,
    num_episodes: int,
    steps_per_episode: int,
    seed: int,
    continuous_actions: bool = False,
) -> Dict[str, Any]:
    eval_env = make_v0_env(seed=seed, reward_clip=None, continuous_actions=continuous_actions)
    rewards: List[float] = []
    steps: List[int] = []

    for episode_idx in range(num_episodes):
        obs, _ = eval_env.reset(seed=seed + episode_idx)
        episode_reward = 0.0
        episode_steps = 0
        for _ in range(steps_per_episode):
            action, _ = model.predict(obs, deterministic=True)
            if not continuous_actions:
                action = int(action)
            obs, reward, terminated, truncated, _ = eval_env.step(action)
            episode_reward += float(reward)
            episode_steps += 1
            if terminated or truncated:
                break
        rewards.append(episode_reward)
        steps.append(episode_steps)

    eval_env.close()
    return {
        "rewards": rewards,
        "steps": steps,
        "mean_reward": float(np.mean(rewards)),
        "std_reward": float(np.std(rewards)),
    }


def generate_sb3_plots(
    results: Dict[str, Dict[str, Any]],
    algorithm_name: str,
    output_dir: str | Path,
    filename: str,
    show: bool = False,
) -> Path:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    data = results[algorithm_name]
    rewards = data.get("rewards", [])
    test_rewards = data.get("test_rewards", [])

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle(f"{algorithm_name} Results (Stable-Baselines3)", fontsize=15)

    ax = axes[0]
    if rewards:
        ma = moving_average(rewards, window=20)
        x = range(20, len(rewards) + 1) if len(rewards) >= 20 else range(1, len(ma) + 1)
        ax.plot(x, ma)
    ax.set_title("Training Reward (Moving Average)")
    ax.set_xlabel("Episode")
    ax.set_ylabel("Reward")
    ax.grid(True)

    ax = axes[1]
    if test_rewards:
        ax.plot(range(1, len(test_rewards) + 1), test_rewards, marker="o")
    ax.set_title("Test Rewards")
    ax.set_xlabel("Evaluation Episode")
    ax.set_ylabel("Reward")
    ax.grid(True)

    plt.tight_layout()
    plot_file = output_dir / filename
    plt.savefig(plot_file, dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)
    return plot_file


def run_sb3_experiment(
    *,
    algorithm_name: str,
    model_class: Type[Any],
    config: Any,
    model_kwargs: Dict[str, Any],
    num_episodes: int,
    steps_per_episode: int,
    eval_episodes: int,
    output_dir: str | Path,
    results_filename: str,
    model_filename: str,
    plot_filename: str,
    show_plot: bool = False,
    implementation_label: str = "stable_baselines3",
    continuous_actions: bool = False,
) -> Dict[str, Dict[str, Any]]:
    total_start_time = time.perf_counter()
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    seed = int(getattr(config, "seed", 12345))
    reward_clip = getattr(config, "reward_clip", None)
    train_env = make_v0_env(seed=seed, reward_clip=reward_clip, continuous_actions=continuous_actions)
    total_timesteps = int(num_episodes * steps_per_episode)
    callback = EpisodeRewardCallback(
        algorithm_name=algorithm_name,
        total_timesteps=total_timesteps,
    )
    print("=" * 60)
    print(f"Training {algorithm_name} with Stable-Baselines3")
    print("=" * 60)

    train_start_time = time.perf_counter()
    model = model_class(
        "MlpPolicy",
        train_env,
        seed=seed,
        verbose=0,
        device="auto",
        policy_kwargs={
            "net_arch": [int(getattr(config, "hidden_dim", 128)), int(getattr(config, "hidden_dim", 128))],
            "activation_fn": torch.nn.ReLU,
        },
        **model_kwargs,
    )
    model.learn(total_timesteps=total_timesteps, callback=callback, progress_bar=False)
    train_time_seconds = time.perf_counter() - train_start_time
    train_env.close()

    eval_start_time = time.perf_counter()
    eval_results = evaluate_model(
        model,
        num_episodes=eval_episodes,
        steps_per_episode=steps_per_episode,
        seed=seed + 10_000,
        continuous_actions=continuous_actions,
    )
    eval_time_seconds = time.perf_counter() - eval_start_time
    total_time_seconds = time.perf_counter() - total_start_time

    results = {
        algorithm_name: {
            "name": algorithm_name,
            "implementation": implementation_label,
            "total_timesteps": total_timesteps,
            "rewards": callback.rewards,
            "steps": callback.lengths,
            "config": asdict(config),
            "test_rewards": eval_results["rewards"],
            "test_steps": eval_results["steps"],
            "test_mean": eval_results["mean_reward"],
            "test_std": eval_results["std_reward"],
            "runtime_seconds": {
                "training": train_time_seconds,
                "evaluation": eval_time_seconds,
                "total": total_time_seconds,
            },
        }
    }

    results_file = output_dir / results_filename
    with open(results_file, "w", encoding="utf-8") as file:
        json.dump(results, file, indent=2)

    model_file = output_dir / model_filename
    model.save(model_file)
    plot_file = generate_sb3_plots(
        results,
        algorithm_name=algorithm_name,
        output_dir=output_dir,
        filename=plot_filename,
        show=show_plot,
    )

    print(f"\n{algorithm_name} Test Performance:")
    print(f"  Mean Reward: {eval_results['mean_reward']:.2f}")
    print(f"  Std Reward: {eval_results['std_reward']:.2f}\n")
    print(f"{algorithm_name} Runtime:")
    print(f"  Training: {train_time_seconds:.2f}s")
    print(f"  Evaluation: {eval_time_seconds:.2f}s")
    print(f"  Total: {total_time_seconds:.2f}s\n")
    print(f"[OK] Saved {algorithm_name} results to {results_file}")
    print(f"[OK] Saved {algorithm_name} model to {model_file}")
    print(f"[OK] Saved {algorithm_name} plots to {plot_file}")

    return results
