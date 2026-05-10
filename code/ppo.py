"""
Proximal Policy Optimization (PPO) for VacuumCleaningEnv.

Uses the clipped surrogate objective with a value-function baseline and
Generalized Advantage Estimation (GAE).
"""

from __future__ import annotations

import argparse
import json
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import gymnasium as gym
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.distributions import Categorical

from env import VacuumCleaningEnv

DEFAULT_PPO_OUTPUT_DIR = Path(__file__).resolve().parent / "logs" / "ppo_v2"


def moving_average(data: List[float], window: int = 20) -> np.ndarray:
    if len(data) < window:
        return np.asarray(data, dtype=float)
    return np.convolve(np.asarray(data, dtype=float), np.ones(window) / window, mode="valid")


class PolicyNetwork(nn.Module):
    def __init__(self, n_observations: int, n_actions: int, hidden_dim: int = 128):
        super().__init__()
        self.layer1 = nn.Linear(n_observations, hidden_dim)
        self.layer2 = nn.Linear(hidden_dim, hidden_dim)
        self.output = nn.Linear(hidden_dim, n_actions)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.layer1(x))
        x = F.relu(self.layer2(x))
        return self.output(x)

    def distribution(self, x: torch.Tensor) -> Categorical:
        logits = self.forward(x)
        return Categorical(logits=logits)


class ValueNetwork(nn.Module):
    def __init__(self, n_observations: int, hidden_dim: int = 128):
        super().__init__()
        self.layer1 = nn.Linear(n_observations, hidden_dim)
        self.layer2 = nn.Linear(hidden_dim, hidden_dim)
        self.output = nn.Linear(hidden_dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.layer1(x))
        x = F.relu(self.layer2(x))
        return self.output(x).squeeze(-1)


@dataclass
class PPOConfig:
    discount_factor: float = 0.95
    gae_lambda: float = 0.95
    clip_range: float = 0.2
    policy_learning_rate: float = 3e-4
    value_learning_rate: float = 1e-3
    entropy_coef: float = 0.01
    value_loss_coef: float = 0.5
    rollout_steps: int = 1024
    update_epochs: int = 10
    minibatch_size: int = 256
    hidden_dim: int = 128
    normalize_advantages: bool = True
    gradient_clip_norm: float = 1.0
    reward_clip: Optional[float] = 10.0
    seed: int = 12345


class PPOAgent:
    def __init__(self, env: gym.Env, config: Optional[PPOConfig] = None):
        self.env = env
        self.config = config or PPOConfig()

        self._set_seed(self.config.seed)

        if not isinstance(env.action_space, gym.spaces.Discrete):
            raise TypeError("PPOAgent requires a discrete action space.")
        if not hasattr(env.observation_space, "shape") or env.observation_space.shape is None:
            raise TypeError("PPOAgent requires a vector observation space.")

        self.device = torch.device(
            "cuda"
            if torch.cuda.is_available()
            else "mps"
            if torch.backends.mps.is_available()
            else "cpu"
        )

        self.n_observations = int(np.prod(env.observation_space.shape))
        self.n_actions = int(env.action_space.n)

        self.policy_net = PolicyNetwork(
            self.n_observations,
            self.n_actions,
            hidden_dim=self.config.hidden_dim,
        ).to(self.device)
        self.value_net = ValueNetwork(
            self.n_observations,
            hidden_dim=self.config.hidden_dim,
        ).to(self.device)

        self.policy_optimizer = optim.Adam(
            self.policy_net.parameters(),
            lr=self.config.policy_learning_rate,
        )
        self.value_optimizer = optim.Adam(
            self.value_net.parameters(),
            lr=self.config.value_learning_rate,
        )

        low = np.asarray(env.observation_space.low, dtype=np.float32).reshape(-1)
        high = np.asarray(env.observation_space.high, dtype=np.float32).reshape(-1)
        scale = high - low
        scale[scale == 0.0] = 1.0
        self.obs_low = low
        self.obs_scale = scale

        self.policy_losses: List[float] = []
        self.value_losses: List[float] = []
        self.entropies: List[float] = []
        self.approx_kls: List[float] = []

    def _set_seed(self, seed: int) -> None:
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

    def _normalize_obs(self, obs: np.ndarray) -> np.ndarray:
        obs_arr = np.asarray(obs, dtype=np.float32).reshape(-1)
        normalized = 2.0 * ((obs_arr - self.obs_low) / self.obs_scale) - 1.0
        return np.clip(normalized, -1.0, 1.0).astype(np.float32)

    def _obs_to_tensor(self, obs: np.ndarray) -> torch.Tensor:
        normalized = self._normalize_obs(obs)
        return torch.tensor(normalized, dtype=torch.float32, device=self.device).unsqueeze(0)

    def get_forced_action_index(self) -> Optional[int]:
        current_state = getattr(self.env, "_current_state", None)
        if (
            current_state is not None
            and getattr(current_state, "lock_remaining", 0) > 0
            and getattr(current_state, "lock_action", "")
        ):
            return int(self.env.ACTIONS.index(current_state.lock_action))
        return None

    def sample_action(
        self,
        obs: np.ndarray,
        training: bool = True,
    ) -> Tuple[int, float, float, float]:
        forced_action = self.get_forced_action_index()
        state = self._obs_to_tensor(obs)

        with torch.no_grad():
            dist = self.policy_net.distribution(state)
            value = float(self.value_net(state).item())

            if forced_action is not None:
                action_tensor = torch.tensor([forced_action], dtype=torch.long, device=self.device)
                action = forced_action
            elif training:
                action_tensor = dist.sample()
                action = int(action_tensor.item())
            else:
                action_tensor = torch.argmax(dist.probs, dim=-1)
                action = int(action_tensor.item())

            log_prob = float(dist.log_prob(action_tensor).item())
            entropy = float(dist.entropy().item())

        return action, log_prob, entropy, value

    def _compute_gae(
        self,
        rewards: List[float],
        values: List[float],
        dones: List[bool],
        bootstrap_value: float,
    ) -> Tuple[List[float], List[float]]:
        gamma = self.config.discount_factor
        lam = self.config.gae_lambda

        clipped_rewards = []
        for reward in rewards:
            if self.config.reward_clip is None:
                clipped_rewards.append(float(reward))
            else:
                clipped_rewards.append(
                    float(np.clip(reward, -self.config.reward_clip, self.config.reward_clip))
                )

        advantages = [0.0] * len(clipped_rewards)
        gae = 0.0
        next_value = float(bootstrap_value)

        for t in reversed(range(len(clipped_rewards))):
            mask = 0.0 if dones[t] else 1.0
            delta = clipped_rewards[t] + gamma * next_value * mask - float(values[t])
            gae = delta + gamma * lam * mask * gae
            advantages[t] = gae
            next_value = float(values[t])

        returns = [adv + val for adv, val in zip(advantages, values)]
        return advantages, returns

    def _collect_rollout_batch(
        self,
        episodes_remaining: int,
        steps_per_episode: int,
    ) -> Dict[str, object]:
        states: List[np.ndarray] = []
        actions: List[int] = []
        advantages: List[float] = []
        returns: List[float] = []
        old_log_probs: List[float] = []
        episode_rewards: List[float] = []
        episode_steps: List[int] = []
        episode_entropies: List[float] = []

        total_steps = 0
        episodes_collected = 0

        while episodes_collected < episodes_remaining:
            if episodes_collected > 0 and total_steps >= self.config.rollout_steps:
                break

            obs, _ = self.env.reset()
            episode_reward = 0.0
            step = 0

            traj_states: List[np.ndarray] = []
            traj_actions: List[int] = []
            traj_rewards: List[float] = []
            traj_values: List[float] = []
            traj_log_probs: List[float] = []
            traj_dones: List[bool] = []
            traj_entropies: List[float] = []

            terminated = False
            truncated = False

            while step < steps_per_episode:
                action, log_prob, entropy, value = self.sample_action(obs, training=True)
                next_obs, reward, terminated, truncated, _ = self.env.step(action)

                traj_states.append(self._normalize_obs(obs))
                traj_actions.append(int(action))
                traj_rewards.append(float(reward))
                traj_values.append(float(value))
                traj_log_probs.append(float(log_prob))
                traj_dones.append(bool(terminated or truncated))
                traj_entropies.append(float(entropy))

                episode_reward += float(reward)
                step += 1
                total_steps += 1
                obs = next_obs

                if terminated or truncated:
                    break

            if terminated or truncated:
                bootstrap_value = 0.0
            else:
                with torch.no_grad():
                    bootstrap_value = float(self.value_net(self._obs_to_tensor(obs)).item())

            traj_advantages, traj_returns = self._compute_gae(
                traj_rewards,
                traj_values,
                traj_dones,
                bootstrap_value,
            )

            states.extend(traj_states)
            actions.extend(traj_actions)
            advantages.extend(traj_advantages)
            returns.extend(traj_returns)
            old_log_probs.extend(traj_log_probs)
            episode_rewards.append(episode_reward)
            episode_steps.append(step)
            if traj_entropies:
                episode_entropies.append(float(np.mean(traj_entropies)))

            episodes_collected += 1

        return {
            "states": np.asarray(states, dtype=np.float32),
            "actions": np.asarray(actions, dtype=np.int64),
            "advantages": np.asarray(advantages, dtype=np.float32),
            "returns": np.asarray(returns, dtype=np.float32),
            "old_log_probs": np.asarray(old_log_probs, dtype=np.float32),
            "episode_rewards": episode_rewards,
            "episode_steps": episode_steps,
            "batch_entropy": float(np.mean(episode_entropies)) if episode_entropies else 0.0,
        }

    def update(self, batch: Dict[str, object]) -> Dict[str, float]:
        states = torch.tensor(batch["states"], dtype=torch.float32, device=self.device)
        actions = torch.tensor(batch["actions"], dtype=torch.long, device=self.device)
        advantages = torch.tensor(batch["advantages"], dtype=torch.float32, device=self.device)
        returns = torch.tensor(batch["returns"], dtype=torch.float32, device=self.device)
        old_log_probs = torch.tensor(batch["old_log_probs"], dtype=torch.float32, device=self.device)

        if self.config.normalize_advantages and advantages.numel() > 1:
            advantages = (advantages - advantages.mean()) / (advantages.std(unbiased=False) + 1e-8)

        dataset_size = states.shape[0]
        batch_size = min(self.config.minibatch_size, dataset_size)
        policy_losses: List[float] = []
        value_losses: List[float] = []
        entropies: List[float] = []
        approx_kls: List[float] = []

        for _ in range(self.config.update_epochs):
            permutation = torch.randperm(dataset_size, device=self.device)
            for start in range(0, dataset_size, batch_size):
                indices = permutation[start : start + batch_size]
                batch_states = states[indices]
                batch_actions = actions[indices]
                batch_advantages = advantages[indices]
                batch_returns = returns[indices]
                batch_old_log_probs = old_log_probs[indices]

                dist = self.policy_net.distribution(batch_states)
                new_log_probs = dist.log_prob(batch_actions)
                entropy = dist.entropy().mean()

                ratios = torch.exp(new_log_probs - batch_old_log_probs)
                unclipped = ratios * batch_advantages
                clipped = torch.clamp(
                    ratios,
                    1.0 - self.config.clip_range,
                    1.0 + self.config.clip_range,
                ) * batch_advantages
                policy_loss = -torch.mean(torch.min(unclipped, clipped))

                values = self.value_net(batch_states)
                value_loss = F.mse_loss(values, batch_returns)

                self.policy_optimizer.zero_grad()
                (policy_loss - self.config.entropy_coef * entropy).backward()
                torch.nn.utils.clip_grad_norm_(
                    self.policy_net.parameters(),
                    self.config.gradient_clip_norm,
                )
                self.policy_optimizer.step()

                self.value_optimizer.zero_grad()
                (self.config.value_loss_coef * value_loss).backward()
                torch.nn.utils.clip_grad_norm_(
                    self.value_net.parameters(),
                    self.config.gradient_clip_norm,
                )
                self.value_optimizer.step()

                approx_kl = float((batch_old_log_probs - new_log_probs).mean().item())
                policy_losses.append(float(policy_loss.item()))
                value_losses.append(float(value_loss.item()))
                entropies.append(float(entropy.item()))
                approx_kls.append(approx_kl)

        mean_policy_loss = float(np.mean(policy_losses)) if policy_losses else 0.0
        mean_value_loss = float(np.mean(value_losses)) if value_losses else 0.0
        mean_entropy = float(np.mean(entropies)) if entropies else 0.0
        mean_kl = float(np.mean(approx_kls)) if approx_kls else 0.0

        self.policy_losses.append(mean_policy_loss)
        self.value_losses.append(mean_value_loss)
        self.entropies.append(mean_entropy)
        self.approx_kls.append(mean_kl)

        return {
            "policy_loss": mean_policy_loss,
            "value_loss": mean_value_loss,
            "entropy": mean_entropy,
            "approx_kl": mean_kl,
        }

    def train(self, num_episodes: int = 5000, steps_per_episode: int = 100) -> Dict:
        rewards_per_episode: List[float] = []
        steps_per_episode_list: List[int] = []

        episodes_done = 0
        next_log_episode = 50
        while episodes_done < num_episodes:
            batch = self._collect_rollout_batch(
                episodes_remaining=num_episodes - episodes_done,
                steps_per_episode=steps_per_episode,
            )

            if len(batch["episode_rewards"]) == 0:
                break

            self.update(batch)

            rewards_per_episode.extend(batch["episode_rewards"])
            steps_per_episode_list.extend(batch["episode_steps"])
            episodes_done += len(batch["episode_rewards"])

            if episodes_done >= next_log_episode or episodes_done == num_episodes:
                avg_reward = float(np.mean(rewards_per_episode[-50:]))
                avg_policy_loss = (
                    float(np.mean(self.policy_losses[-10:])) if self.policy_losses else 0.0
                )
                avg_value_loss = (
                    float(np.mean(self.value_losses[-10:])) if self.value_losses else 0.0
                )
                avg_entropy = float(np.mean(self.entropies[-10:])) if self.entropies else 0.0
                avg_kl = float(np.mean(self.approx_kls[-10:])) if self.approx_kls else 0.0
                print(
                    f"PPO Episode {episodes_done}/{num_episodes}, "
                    f"Avg Undiscounted Episode Reward: {avg_reward:.2f}, "
                    f"Policy Loss: {avg_policy_loss:.4f}, "
                    f"Value Loss: {avg_value_loss:.4f}, "
                    f"Entropy: {avg_entropy:.4f}, "
                    f"KL: {avg_kl:.5f}"
                )
                next_log_episode += 50

        return {
            "name": "PPO",
            "rewards": rewards_per_episode,
            "steps": steps_per_episode_list,
            "policy_losses": self.policy_losses,
            "value_losses": self.value_losses,
            "entropies": self.entropies,
            "approx_kls": self.approx_kls,
            "config": asdict(self.config),
        }

    def evaluate(self, num_episodes: int = 50, steps_per_episode: int = 100) -> Dict:
        rewards_per_episode: List[float] = []
        steps_per_episode_list: List[int] = []

        self.policy_net.eval()
        self.value_net.eval()
        try:
            with torch.no_grad():
                for _ in range(num_episodes):
                    obs, _ = self.env.reset()
                    episode_reward = 0.0
                    step = 0

                    while step < steps_per_episode:
                        action, _, _, _ = self.sample_action(obs, training=False)
                        obs, reward, terminated, truncated, _ = self.env.step(action)
                        episode_reward += float(reward)
                        step += 1

                        if terminated or truncated:
                            break

                    rewards_per_episode.append(episode_reward)
                    steps_per_episode_list.append(step)
        finally:
            self.policy_net.train()
            self.value_net.train()

        return {
            "name": "PPO",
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
                "value_net": self.value_net.state_dict(),
                "policy_optimizer": self.policy_optimizer.state_dict(),
                "value_optimizer": self.value_optimizer.state_dict(),
                "config": asdict(self.config),
            },
            path,
        )

    def load(self, path: str | Path) -> None:
        checkpoint = torch.load(path, map_location=self.device)
        self.policy_net.load_state_dict(checkpoint["policy_net"])
        self.value_net.load_state_dict(checkpoint["value_net"])
        self.policy_optimizer.load_state_dict(checkpoint["policy_optimizer"])
        self.value_optimizer.load_state_dict(checkpoint["value_optimizer"])


def generate_ppo_plots(
    results: Dict,
    output_dir: str | Path = DEFAULT_PPO_OUTPUT_DIR,
    show: bool = False,
) -> Path:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    plot_file = output_dir / "ppo_v2_plots.png"

    data = results["PPO"]
    rewards = data.get("rewards", [])
    policy_losses = data.get("policy_losses", [])
    value_losses = data.get("value_losses", [])
    entropies = data.get("entropies", [])
    approx_kls = data.get("approx_kls", [])
    test_rewards = data.get("test_rewards", [])

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle("PPO Results", fontsize=16)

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
    if policy_losses:
        ax.plot(range(1, len(policy_losses) + 1), policy_losses, label="Policy Loss")
    if value_losses:
        ax.plot(range(1, len(value_losses) + 1), value_losses, label="Value Loss")
    ax.set_title("Training Losses")
    ax.set_xlabel("Update")
    ax.set_ylabel("Loss")
    ax.legend()
    ax.grid(True)

    ax = axes[1, 0]
    if entropies:
        ax.plot(range(1, len(entropies) + 1), entropies, label="Entropy")
    if approx_kls:
        ax.plot(range(1, len(approx_kls) + 1), approx_kls, label="Approx KL")
    ax.set_title("Policy Metrics")
    ax.set_xlabel("Update")
    ax.set_ylabel("Value")
    ax.legend()
    ax.grid(True)

    ax = axes[1, 1]
    if test_rewards:
        ax.plot(range(1, len(test_rewards) + 1), test_rewards, marker="o")
    ax.set_title("Test Rewards")
    ax.set_xlabel("Evaluation Episode")
    ax.set_ylabel("Reward")
    ax.grid(True)

    plt.tight_layout()
    plt.savefig(plot_file, dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)
    return plot_file


def run_ppo_experiment(
    num_episodes: int = 5000,
    steps_per_episode: int = 500,
    eval_episodes: int = 50,
    output_dir: str | Path = DEFAULT_PPO_OUTPUT_DIR,
    show_plot: bool = False,
    config: Optional[PPOConfig] = None,
) -> Dict:
    total_start_time = time.perf_counter()
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    env = gym.make("VacuumCleaner-v2")
    agent = PPOAgent(env, config or PPOConfig())

    print("=" * 60)
    print("Training PPO Agent")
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

    print("\nPPO Test Performance:")
    print(f"  Mean Reward: {eval_results['mean_reward']:.2f}")
    print(f"  Std Reward: {eval_results['std_reward']:.2f}\n")
    print("PPO Runtime:")
    print(f"  Training: {train_time_seconds:.2f}s")
    print(f"  Evaluation: {eval_time_seconds:.2f}s")
    print(f"  Total: {total_time_seconds:.2f}s\n")

    results = {
        "PPO": {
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

    results_file = output_dir / "ppo_v2_results.json"
    with open(results_file, "w", encoding="utf-8") as file:
        json.dump(results, file, indent=2)

    model_file = output_dir / "ppo_v2_policy.pt"
    agent.save(model_file)

    plot_file = generate_ppo_plots(results, output_dir=output_dir, show=show_plot)

    print(f"[OK] Saved PPO results to {results_file}")
    print(f"[OK] Saved PPO model to {model_file}")
    print(f"[OK] Saved PPO plots to {plot_file}")

    return results


def _build_config_from_args(args: argparse.Namespace) -> PPOConfig:
    return PPOConfig(
        discount_factor=args.discount_factor,
        gae_lambda=args.gae_lambda,
        clip_range=args.clip_range,
        policy_learning_rate=args.policy_learning_rate,
        value_learning_rate=args.value_learning_rate,
        entropy_coef=args.entropy_coef,
        value_loss_coef=args.value_loss_coef,
        rollout_steps=args.rollout_steps,
        update_epochs=args.update_epochs,
        minibatch_size=args.minibatch_size,
        hidden_dim=args.hidden_dim,
        normalize_advantages=not args.no_normalize_advantages,
        gradient_clip_norm=args.gradient_clip_norm,
        reward_clip=args.reward_clip,
        seed=args.seed,
    )


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train PPO on VacuumCleaner-v2.")
    parser.add_argument("--num_episodes", "--episodes", type=int, default=5000)
    parser.add_argument("--steps_per_episode", type=int, default=500)
    parser.add_argument("--eval_episodes", type=int, default=50)
    parser.add_argument("--output_dir", type=str, default=str(DEFAULT_PPO_OUTPUT_DIR))
    parser.add_argument("--show_plot", action="store_true")
    parser.add_argument("--discount_factor", type=float, default=0.95)
    parser.add_argument("--gae_lambda", type=float, default=0.95)
    parser.add_argument("--clip_range", type=float, default=0.2)
    parser.add_argument("--policy_learning_rate", type=float, default=3e-4)
    parser.add_argument("--value_learning_rate", type=float, default=1e-3)
    parser.add_argument("--entropy_coef", type=float, default=0.01)
    parser.add_argument("--value_loss_coef", type=float, default=0.5)
    parser.add_argument("--rollout_steps", type=int, default=1024)
    parser.add_argument("--update_epochs", type=int, default=10)
    parser.add_argument("--minibatch_size", type=int, default=256)
    parser.add_argument("--hidden_dim", type=int, default=128)
    parser.add_argument("--no_normalize_advantages", action="store_true")
    parser.add_argument("--gradient_clip_norm", type=float, default=1.0)
    parser.add_argument("--reward_clip", type=float, default=10.0)
    parser.add_argument("--seed", type=int, default=12345)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    config = _build_config_from_args(args)
    run_ppo_experiment(
        num_episodes=args.num_episodes,
        steps_per_episode=args.steps_per_episode,
        eval_episodes=args.eval_episodes,
        output_dir=args.output_dir,
        show_plot=args.show_plot,
        config=config,
    )


if __name__ == "__main__":
    main()
