"""
Deep Q-Network implementation for VacuumCleaningEnv.

discounted Q-learning objective used by the
existing TabularQLearning implementation, but replaces the tabular q_table with a
neural network approximation Q(s, a; theta).

Discounted DQN target used here:
    y = r + gamma * max_a' Q_target(s', a')       if the transition is non-terminal
    y = r                                         if the transition is terminal/truncated

Then the policy network is optimized so that:
    Q_policy(s, a) ~= y


Run directly:
    python dqn.py
"""

from __future__ import annotations

import json
import math
import random
import time
from collections import deque, namedtuple
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Deque, Dict, List, Optional, Tuple

import gymnasium as gym
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F

from env import VacuumCleaningEnv

DEFAULT_DQN_OUTPUT_DIR = Path(__file__).resolve().parent / "logs" / "dqn_v2"

Transition = namedtuple(
    "Transition",
    ("state", "action", "next_state", "reward", "done", "next_forced_action"),
)


def moving_average(data, window: int = 20) -> np.ndarray:
    if len(data) < window:
        return np.array(data)
    return np.convolve(data, np.ones(window) / window, mode="valid")


def generate_dqn_plots(
    results: Dict,
    output_dir: str | Path = DEFAULT_DQN_OUTPUT_DIR,
    show: bool = False,
) -> Path:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    dqn = results["DQN"]
    rewards = dqn.get("rewards", [])
    losses = dqn.get("losses", [])
    epsilons = dqn.get("epsilons", [])
    test_rewards = dqn.get("test_rewards", [])

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle("DQN Results", fontsize=16)

    ax = axes[0, 0]
    if rewards:
        ma = moving_average(rewards, window=20)
        x = range(20, len(rewards) + 1) if len(rewards) >= 20 else range(1, len(ma) + 1)
        ax.plot(x, ma)
    ax.set_title("Training Reward (Moving Average)")
    ax.set_xlabel("Episode")
    ax.set_ylabel("Reward")
    ax.grid(True)

    ax = axes[0, 1]
    if losses:
        ax.plot(range(1, len(losses) + 1), losses)
    ax.set_title("Training Loss")
    ax.set_xlabel("Optimization Step")
    ax.set_ylabel("Loss")
    ax.grid(True)

    ax = axes[1, 0]
    if epsilons:
        ax.plot(range(1, len(epsilons) + 1), epsilons)
    ax.set_title("Epsilon Decay")
    ax.set_xlabel("Episode")
    ax.set_ylabel("Epsilon")
    ax.grid(True)

    ax = axes[1, 1]
    if test_rewards:
        ax.plot(range(1, len(test_rewards) + 1), test_rewards, marker="o")
    ax.set_title("Test Rewards")
    ax.set_xlabel("Evaluation Episode")
    ax.set_ylabel("Reward")
    ax.grid(True)

    plt.tight_layout()
    plot_file = output_dir / "dqn_v2_plots.png"
    plt.savefig(plot_file, dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)
    return plot_file


class ReplayMemory:
    """Fixed-size replay buffer for off-policy DQN training."""

    def __init__(self, capacity: int):
        if capacity <= 0:
            raise ValueError("Replay memory capacity must be positive.")
        self.memory: Deque[Transition] = deque([], maxlen=capacity)

    def push(self, *args) -> None:
        self.memory.append(Transition(*args))

    def sample(self, batch_size: int) -> List[Transition]:
        return random.sample(self.memory, batch_size)

    def __len__(self) -> int:
        return len(self.memory)


class DQN(nn.Module):
    """Small MLP that approximates Q(s, a) for all discrete actions."""

    def __init__(self, n_observations: int, n_actions: int, hidden_dim: int = 128):
        super().__init__()
        self.layer1 = nn.Linear(n_observations, hidden_dim)
        self.layer2 = nn.Linear(hidden_dim, hidden_dim)
        self.layer3 = nn.Linear(hidden_dim, n_actions)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.layer1(x))
        x = F.relu(self.layer2(x))
        return self.layer3(x)


@dataclass
class DQNConfig:
    discount_factor: float = 0.95
    learning_rate: float = 1e-4
    batch_size: int = 128
    replay_memory_capacity: int = 100_000
    hidden_dim: int = 128
    epsilon_start: float = 1.00
    epsilon_end: float = 0.05
    epsilon_decay: int = 15_000
    tau: float = 0.005
    gradient_clip_value: float = 100.0
    seed: int = 12345
    reward_clip: Optional[float] = 10.0

class DQNAgent:
    """
    This mirrors the existing tabular update:
        Q(s,a) <- Q(s,a) + alpha * (r + gamma max_a' Q(s',a') - Q(s,a))
    """

    def __init__(self, env: gym.Env, config: Optional[DQNConfig] = None):
        self.env = env
        self.config = config or DQNConfig()

        self._set_seed(self.config.seed)

        if not isinstance(env.action_space, gym.spaces.Discrete):
            raise TypeError("DQNAgent requires a discrete action space.")
        if not hasattr(env.observation_space, "shape") or env.observation_space.shape is None:
            raise TypeError("DQNAgent requires a vector observation space.")

        self.device = torch.device(
            "cuda"
            if torch.cuda.is_available()
            else "mps"
            if torch.backends.mps.is_available()
            else "cpu"
        )

        self.n_observations = int(np.prod(env.observation_space.shape))
        self.n_actions = int(env.action_space.n)

        self.policy_net = DQN(
            n_observations=self.n_observations,
            n_actions=self.n_actions,
            hidden_dim=self.config.hidden_dim,
        ).to(self.device)
        self.target_net = DQN(
            n_observations=self.n_observations,
            n_actions=self.n_actions,
            hidden_dim=self.config.hidden_dim,
        ).to(self.device)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()

        self.optimizer = optim.AdamW(
            self.policy_net.parameters(),
            lr=self.config.learning_rate,
            amsgrad=True,
        )
        self.memory = ReplayMemory(self.config.replay_memory_capacity)

        self.steps_done = 0
        self.losses: List[float] = []

        low = np.asarray(env.observation_space.low, dtype=np.float32).reshape(-1)
        high = np.asarray(env.observation_space.high, dtype=np.float32).reshape(-1)
        scale = high - low
        scale[scale == 0.0] = 1.0
        self.obs_low = low
        self.obs_scale = scale

    def _set_seed(self, seed: int) -> None:
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

    def _normalize_obs(self, obs: np.ndarray) -> np.ndarray:
        """Normalize Box observation roughly into [-1, 1]."""
        obs_arr = np.asarray(obs, dtype=np.float32).reshape(-1)
        normalized = 2.0 * ((obs_arr - self.obs_low) / self.obs_scale) - 1.0
        return np.clip(normalized, -1.0, 1.0).astype(np.float32)

    def _obs_to_tensor(self, obs: np.ndarray) -> torch.Tensor:
        normalized = self._normalize_obs(obs)
        return torch.tensor(normalized, dtype=torch.float32, device=self.device).unsqueeze(0)

    def current_epsilon(self) -> float:
        eps_range = self.config.epsilon_start - self.config.epsilon_end
        return self.config.epsilon_end + eps_range * math.exp(
            -1.0 * self.steps_done / self.config.epsilon_decay
        )

    def get_action(self, obs: np.ndarray, training: bool = True) -> int:
        if training:
            eps_threshold = self.current_epsilon()
            self.steps_done += 1
            if random.random() < eps_threshold:
                return int(self.env.action_space.sample())

        with torch.no_grad():
            state = self._obs_to_tensor(obs)
            q_values = self.policy_net(state)
            return int(q_values.argmax(dim=1).item())

    def get_effective_action(self, obs: np.ndarray, training: bool = True) -> int:
        forced_action = self.get_forced_action_index()
        if forced_action is not None:
            return forced_action

        return self.get_action(obs, training=training)

    def get_forced_action_index(self) -> Optional[int]:
        current_state = getattr(self.env, "_current_state", None)
        if (
            current_state is not None
            and getattr(current_state, "lock_remaining", 0) > 0
            and getattr(current_state, "lock_action", "")
        ):
            return int(self.env.ACTIONS.index(current_state.lock_action))
        return None

    def remember(
        self,
        obs: np.ndarray,
        action: int,
        reward: float,
        next_obs: np.ndarray,
        done: bool,
        next_forced_action: Optional[int] = None,
    ) -> None:
        if self.config.reward_clip is not None:
            clip = float(self.config.reward_clip)
            reward = float(np.clip(reward, -clip, clip))

        self.memory.push(
            self._normalize_obs(obs),
            int(action),
            self._normalize_obs(next_obs),
            float(reward),
            bool(done),
            -1 if next_forced_action is None else int(next_forced_action),
        )

    def optimize_model(self) -> Optional[float]:
        if len(self.memory) < self.config.batch_size:
            return None

        transitions = self.memory.sample(self.config.batch_size)
        batch = Transition(*zip(*transitions))

        state_batch = torch.tensor(
            np.asarray(batch.state, dtype=np.float32),
            dtype=torch.float32,
            device=self.device,
        )
        action_batch = torch.tensor(
            batch.action,
            dtype=torch.long,
            device=self.device,
        ).unsqueeze(1)
        reward_batch = torch.tensor(
            batch.reward,
            dtype=torch.float32,
            device=self.device,
        )
        next_state_batch = torch.tensor(
            np.asarray(batch.next_state, dtype=np.float32),
            dtype=torch.float32,
            device=self.device,
        )
        done_batch = torch.tensor(
            batch.done,
            dtype=torch.bool,
            device=self.device,
        )
        next_forced_action_batch = torch.tensor(
            batch.next_forced_action,
            dtype=torch.long,
            device=self.device,
        )

        # Q_policy(s, a): select the predicted Q-value for the action taken.
        state_action_values = self.policy_net(state_batch).gather(1, action_batch).squeeze(1)

        # max_a' Q_target(s', a'), with zero future value for terminal/truncated states.
        next_state_values = torch.zeros(self.config.batch_size, device=self.device)
        with torch.no_grad():
            non_final_mask = ~done_batch
            if non_final_mask.any():
                non_final_next_states = next_state_batch[non_final_mask]
                non_final_forced_actions = next_forced_action_batch[non_final_mask]
                non_final_q_values = self.target_net(non_final_next_states)

                forced_mask = non_final_forced_actions >= 0
                if forced_mask.any():
                    forced_values = non_final_q_values[forced_mask].gather(
                        1,
                        non_final_forced_actions[forced_mask].unsqueeze(1),
                    ).squeeze(1)
                    next_state_values[non_final_mask.nonzero().squeeze(1)[forced_mask]] = forced_values

                if (~forced_mask).any():
                    free_values = non_final_q_values[~forced_mask].max(dim=1).values
                    next_state_values[non_final_mask.nonzero().squeeze(1)[~forced_mask]] = free_values

        expected_state_action_values = (
            reward_batch + self.config.discount_factor * next_state_values
        )

        loss = nn.SmoothL1Loss()(state_action_values, expected_state_action_values)

        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_value_(
            self.policy_net.parameters(), self.config.gradient_clip_value
        )
        self.optimizer.step()

        self._soft_update_target_network()

        loss_value = float(loss.item())
        self.losses.append(loss_value)
        return loss_value

    def _soft_update_target_network(self) -> None:
        tau = self.config.tau
        target_state_dict = self.target_net.state_dict()
        policy_state_dict = self.policy_net.state_dict()

        for key in policy_state_dict:
            target_state_dict[key] = (
                tau * policy_state_dict[key]
                + (1.0 - tau) * target_state_dict[key]
            )

        self.target_net.load_state_dict(target_state_dict)

    def train(self, num_episodes: int = 500, steps_per_episode: int = 100) -> Dict:
        rewards_per_episode: List[float] = []
        steps_per_episode_list: List[int] = []
        epsilons: List[float] = []

        for episode in range(num_episodes):
            obs, _ = self.env.reset()
            episode_reward = 0.0
            step = 0

            while step < steps_per_episode:
                action = self.get_effective_action(obs, training=True)
                next_obs, reward, terminated, truncated, _ = self.env.step(action)

                # To stay aligned with the previous TabularQLearning code,
                # both termination and truncation zero out the bootstrap target.
                done = bool(terminated or truncated)
                next_forced_action = None if done else self.get_forced_action_index()

                self.remember(obs, action, reward, next_obs, done, next_forced_action)
                self.optimize_model()

                episode_reward += float(reward)
                obs = next_obs
                step += 1

                if done:
                    break

            rewards_per_episode.append(episode_reward)
            steps_per_episode_list.append(step)
            epsilons.append(self.current_epsilon())

            if (episode + 1) % 50 == 0:
                avg_reward = float(np.mean(rewards_per_episode[-50:]))
                avg_loss = float(np.mean(self.losses[-50:])) if self.losses else 0.0
                print(
                    f"DQN Episode {episode + 1}/{num_episodes}, "
                    f"Avg Undiscounted Episode Reward: {avg_reward:.2f}, "
                    f"Epsilon: {self.current_epsilon():.3f}, "
                    f"Avg Loss: {avg_loss:.4f}"
                )

        return {
            "name": "DQN",
            "rewards": rewards_per_episode,
            "steps": steps_per_episode_list,
            "losses": self.losses,
            "epsilons": epsilons,
            "config": asdict(self.config),
        }

    def evaluate(self, num_episodes: int = 50, steps_per_episode: int = 100) -> Dict:
        rewards_per_episode: List[float] = []
        steps_per_episode_list: List[int] = []

        self.policy_net.eval()
        try:
            with torch.no_grad():
                for _ in range(num_episodes):
                    obs, _ = self.env.reset()
                    episode_reward = 0.0
                    step = 0

                    while step < steps_per_episode:
                        action = self.get_effective_action(obs, training=False)
                        obs, reward, terminated, truncated, _ = self.env.step(action)
                        episode_reward += float(reward)
                        step += 1

                        if terminated or truncated:
                            break

                    rewards_per_episode.append(episode_reward)
                    steps_per_episode_list.append(step)
        finally:
            self.policy_net.train()

        return {
            "name": "DQN",
            "rewards": rewards_per_episode,
            "steps": steps_per_episode_list,
            "mean_reward": float(np.mean(rewards_per_episode)),
            "std_reward": float(np.std(rewards_per_episode)),
        }

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "policy_net": self.policy_net.state_dict(),
                "target_net": self.target_net.state_dict(),
                "optimizer": self.optimizer.state_dict(),
                "steps_done": self.steps_done,
                "config": asdict(self.config),
            },
            path,
        )

    def load(self, path: str | Path) -> None:
        checkpoint = torch.load(path, map_location=self.device)
        self.policy_net.load_state_dict(checkpoint["policy_net"])
        self.target_net.load_state_dict(checkpoint["target_net"])
        self.optimizer.load_state_dict(checkpoint["optimizer"])
        self.steps_done = int(checkpoint.get("steps_done", 0))


def run_dqn_experiment(
    num_episodes: int = 5000,
    steps_per_episode: int = 500,
    eval_episodes: int = 50,
    output_dir: str | Path = DEFAULT_DQN_OUTPUT_DIR,
    show_plot: bool = False,
    config: Optional[DQNConfig] = None,
) -> Dict:
    total_start_time = time.perf_counter()
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    env = gym.make("VacuumCleaner-v2")
    agent = DQNAgent(env, config or DQNConfig())

    print("=" * 60)
    print("Training Discounted DQN Agent")
    print("=" * 60)
    train_start_time = time.perf_counter()
    train_results = agent.train(
        num_episodes=num_episodes,
        steps_per_episode=steps_per_episode,
    )
    train_time_seconds = time.perf_counter() - train_start_time

    eval_env = gym.make("VacuumCleaner-v2")
    agent.env = eval_env
    eval_start_time = time.perf_counter()
    eval_results = agent.evaluate(
        num_episodes=eval_episodes,
        steps_per_episode=steps_per_episode,
    )
    eval_time_seconds = time.perf_counter() - eval_start_time
    total_time_seconds = time.perf_counter() - total_start_time

    print("\nDQN Test Performance:")
    print(f"  Mean Reward: {eval_results['mean_reward']:.2f}")
    print(f"  Std Reward: {eval_results['std_reward']:.2f}\n")
    print("DQN Runtime:")
    print(f"  Training: {train_time_seconds:.2f}s")
    print(f"  Evaluation: {eval_time_seconds:.2f}s")
    print(f"  Total: {total_time_seconds:.2f}s\n")

    results = {
        "DQN": {
            **train_results,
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

    results_file = output_dir / "dqn_v2_results.json"
    with open(results_file, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    model_file = output_dir / "dqn_v2_policy.pt"
    agent.save(model_file)

    plot_file = generate_dqn_plots(results, output_dir=output_dir, show=show_plot)

    print(f"[OK] Saved DQN results to {results_file}")
    print(f"[OK] Saved DQN model to {model_file}")
    print(f"[OK] Saved DQN plots to {plot_file}")

    return results

if __name__ == "__main__":
    run_dqn_experiment()
