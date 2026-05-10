"""
Deep Policy Gradient (REINFORCE) implementation for VacuumCleaningEnv.

Objective:
    V_gamma(theta) = E_{pi_theta}[ sum_t gamma^t r_t ]

REINFORCE estimator with an optional learned state-value baseline:
    grad V_gamma(theta) ~= sum_t (G_t - V_phi(s_t)) grad log pi_theta(a_t | s_t)

where:
    G_t = r_t + gamma r_{t+1} + gamma^2 r_{t+2} + ...
"""

from __future__ import annotations

import json
import argparse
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

DEFAULT_DEEP_PG_OUTPUT_DIR = Path(__file__).resolve().parent / "logs" / "deep_pg_v2"
DEFAULT_DEEP_PG_NO_BASELINE_OUTPUT_DIR = (
    Path(__file__).resolve().parent / "logs" / "deep_pg_no_baseline_v2"
)


def deep_pg_run_id(use_baseline: bool) -> str:
    return "deep_pg_v2" if use_baseline else "deep_pg_no_baseline_v2"


def default_deep_pg_output_dir(use_baseline: bool) -> Path:
    return DEFAULT_DEEP_PG_OUTPUT_DIR if use_baseline else DEFAULT_DEEP_PG_NO_BASELINE_OUTPUT_DIR


def train_variant_name(use_baseline: bool) -> str:
    return (
        "Deep Policy Gradient (REINFORCE with Baseline)"
        if use_baseline
        else "Deep Policy Gradient (REINFORCE without Baseline)"
    )


def moving_average(data: List[float], window: int = 20) -> np.ndarray:
    if len(data) < window:
        return np.asarray(data, dtype=float)
    return np.convolve(np.asarray(data, dtype=float), np.ones(window) / window, mode="valid")


class PolicyNetwork(nn.Module):
    """Stochastic policy pi_theta(a | s) for discrete action spaces."""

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
    """State-value baseline V_phi(s) used to reduce REINFORCE variance."""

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
class DeepPolicyGradientConfig:
    discount_factor: float = 0.95
    policy_learning_rate: float = 1e-4
    value_learning_rate: float = 1e-3
    hidden_dim: int = 128
    use_baseline: bool = True
    normalize_returns: bool = False
    normalize_advantages: bool = True
    entropy_coef: float = 0.05
    value_loss_coef: float = 0.5
    gradient_clip_norm: float = 1.0
    reward_clip: Optional[float] = 10.0
    seed: int = 12345


class DeepPolicyGradientAgent:
    """
    Deep Policy Gradient / REINFORCE agent under discounted reward.

    If use_baseline=True, the actor is updated using:
        -log pi(a_t | s_t) * (G_t - V_phi(s_t))

    If use_baseline=False, the actor is updated using:
        -log pi(a_t | s_t) * G_t

    The environment has locked cleaning actions. To keep behavior aligned with
    the Markov state in env.py and the DQN implementation, when the environment
    is in a locked state the agent executes the locked action directly.
    """

    def __init__(self, env: gym.Env, config: Optional[DeepPolicyGradientConfig] = None):
        self.env = env
        self.config = config or DeepPolicyGradientConfig()

        self._set_seed(self.config.seed)

        if not isinstance(env.action_space, gym.spaces.Discrete):
            raise TypeError("DeepPolicyGradientAgent requires a discrete action space.")
        if not hasattr(env.observation_space, "shape") or env.observation_space.shape is None:
            raise TypeError("DeepPolicyGradientAgent requires a vector observation space.")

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
    ) -> Tuple[int, torch.Tensor, torch.Tensor]:
        forced_action = self.get_forced_action_index()
        state = self._obs_to_tensor(obs)
        dist = self.policy_net.distribution(state)

        if forced_action is not None:
            action_tensor = torch.tensor([forced_action], dtype=torch.long, device=self.device)
            action = forced_action
        elif training:
            action_tensor = dist.sample()
            action = int(action_tensor.item())
        else:
            action_tensor = torch.argmax(dist.probs, dim=-1)
            action = int(action_tensor.item())

        log_prob = dist.log_prob(action_tensor).squeeze(0)
        entropy = dist.entropy().squeeze(0)
        return action, log_prob, entropy

    def compute_discounted_returns(self, rewards: List[float]) -> torch.Tensor:
        gamma = self.config.discount_factor
        discounted_returns: List[float] = []
        running_return = 0.0

        for reward in reversed(rewards):
            if self.config.reward_clip is not None:
                reward = float(np.clip(reward, -self.config.reward_clip, self.config.reward_clip))
            running_return = float(reward) + gamma * running_return
            discounted_returns.insert(0, running_return)

        returns = torch.tensor(discounted_returns, dtype=torch.float32, device=self.device)

        if self.config.normalize_returns and returns.numel() > 1:
            returns = (returns - returns.mean()) / (returns.std(unbiased=False) + 1e-8)

        return returns

    def update_policy(
        self,
        observations: List[np.ndarray],
        log_probs: List[torch.Tensor],
        entropies: List[torch.Tensor],
        rewards: List[float],
    ) -> Dict[str, float]:
        returns = self.compute_discounted_returns(rewards)

        states = torch.tensor(
            np.asarray([self._normalize_obs(obs) for obs in observations], dtype=np.float32),
            dtype=torch.float32,
            device=self.device,
        )
        log_prob_tensor = torch.stack(log_probs)
        entropy_tensor = torch.stack(entropies)

        if self.config.use_baseline:
            values = self.value_net(states)
            advantages = returns - values.detach()

            value_loss = F.mse_loss(values, returns)
            self.value_optimizer.zero_grad()
            (self.config.value_loss_coef * value_loss).backward()
            torch.nn.utils.clip_grad_norm_(self.value_net.parameters(), self.config.gradient_clip_norm)
            self.value_optimizer.step()
            value_loss_value = float(value_loss.item())
        else:
            advantages = returns
            value_loss_value = 0.0

        if self.config.normalize_advantages and advantages.numel() > 1:
            advantages = (advantages - advantages.mean()) / (advantages.std(unbiased=False) + 1e-8)

        policy_loss = -(log_prob_tensor * advantages).mean()
        entropy_bonus = entropy_tensor.mean()
        actor_loss = policy_loss - self.config.entropy_coef * entropy_bonus

        self.policy_optimizer.zero_grad()
        actor_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.policy_net.parameters(), self.config.gradient_clip_norm)
        self.policy_optimizer.step()

        policy_loss_value = float(policy_loss.item())
        entropy_value = float(entropy_bonus.item())

        self.policy_losses.append(policy_loss_value)
        self.value_losses.append(value_loss_value)
        self.entropies.append(entropy_value)

        return {
            "policy_loss": policy_loss_value,
            "value_loss": value_loss_value,
            "entropy": entropy_value,
        }

    def train(self, num_episodes: int = 5000, steps_per_episode: int = 100) -> Dict:
        rewards_per_episode: List[float] = []
        steps_per_episode_list: List[int] = []

        for episode in range(num_episodes):
            obs, _ = self.env.reset()
            episode_reward = 0.0
            step = 0

            observations: List[np.ndarray] = []
            rewards: List[float] = []
            log_probs: List[torch.Tensor] = []
            entropies: List[torch.Tensor] = []

            while step < steps_per_episode:
                action, log_prob, entropy = self.sample_action(obs, training=True)
                next_obs, reward, terminated, truncated, _ = self.env.step(action)

                observations.append(obs)
                rewards.append(float(reward))
                log_probs.append(log_prob)
                entropies.append(entropy)

                episode_reward += float(reward)
                obs = next_obs
                step += 1

                if terminated or truncated:
                    break

            self.update_policy(observations, log_probs, entropies, rewards)

            rewards_per_episode.append(episode_reward)
            steps_per_episode_list.append(step)

            if (episode + 1) % 50 == 0:
                avg_reward = float(np.mean(rewards_per_episode[-50:]))
                avg_policy_loss = float(np.mean(self.policy_losses[-50:])) if self.policy_losses else 0.0
                avg_value_loss = float(np.mean(self.value_losses[-50:])) if self.value_losses else 0.0
                avg_entropy = float(np.mean(self.entropies[-50:])) if self.entropies else 0.0
                print(
                    f"DeepPG Episode {episode + 1}/{num_episodes}, "
                    f"Avg Undiscounted Episode Reward: {avg_reward:.2f}, "
                    f"Policy Loss: {avg_policy_loss:.4f}, "
                    f"Value Loss: {avg_value_loss:.4f}, "
                    f"Entropy: {avg_entropy:.4f}"
                )

        return {
            "name": train_variant_name(self.config.use_baseline),
            "rewards": rewards_per_episode,
            "steps": steps_per_episode_list,
            "policy_losses": self.policy_losses,
            "value_losses": self.value_losses,
            "entropies": self.entropies,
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
                        action, _, _ = self.sample_action(obs, training=False)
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
            "name": "Deep Policy Gradient",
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


def generate_deep_pg_plots(
    results: Dict,
    output_dir: str | Path = DEFAULT_DEEP_PG_OUTPUT_DIR,
    show: bool = False,
    run_id: Optional[str] = None,
) -> Path:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    data = results["Deep Policy Gradient"]
    run_id = run_id or deep_pg_run_id(bool(data.get("config", {}).get("use_baseline", True)))
    rewards = data.get("rewards", [])
    policy_losses = data.get("policy_losses", [])
    value_losses = data.get("value_losses", [])
    entropies = data.get("entropies", [])
    test_rewards = data.get("test_rewards", [])

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle(f"{data.get('name', 'Deep Policy Gradient')} Results", fontsize=16)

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
    if value_losses and any(abs(v) > 1e-12 for v in value_losses):
        ax.plot(range(1, len(value_losses) + 1), value_losses, label="Value Loss")
    ax.set_title("Training Losses")
    ax.set_xlabel("Episode")
    ax.set_ylabel("Loss")
    ax.legend()
    ax.grid(True)

    ax = axes[1, 0]
    if entropies:
        ax.plot(range(1, len(entropies) + 1), entropies)
    ax.set_title("Policy Entropy")
    ax.set_xlabel("Episode")
    ax.set_ylabel("Entropy")
    ax.grid(True)

    ax = axes[1, 1]
    if test_rewards:
        ax.plot(range(1, len(test_rewards) + 1), test_rewards, marker="o")
    ax.set_title("Test Rewards")
    ax.set_xlabel("Evaluation Episode")
    ax.set_ylabel("Reward")
    ax.grid(True)

    plt.tight_layout()
    plot_file = output_dir / f"{run_id}_plots.png"
    plt.savefig(plot_file, dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)
    return plot_file


def run_deep_policy_gradient_experiment(
    num_episodes: int = 5000,
    steps_per_episode: int = 500,
    eval_episodes: int = 100,
    output_dir: Optional[str | Path] = None,
    show_plot: bool = False,
    config: Optional[DeepPolicyGradientConfig] = None,
) -> Dict:
    total_start_time = time.perf_counter()
    config = config or DeepPolicyGradientConfig()
    run_id = deep_pg_run_id(config.use_baseline)
    if output_dir is None:
        output_dir = default_deep_pg_output_dir(config.use_baseline)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    env = gym.make("VacuumCleaner-v2")
    agent = DeepPolicyGradientAgent(env, config)

    print("=" * 60)
    print(f"Training {train_variant_name(config.use_baseline)} Agent")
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

    print(f"\n{train_variant_name(config.use_baseline)} Test Performance:")
    print(f"  Mean Reward: {eval_results['mean_reward']:.2f}")
    print(f"  Std Reward: {eval_results['std_reward']:.2f}\n")
    print(f"{train_variant_name(config.use_baseline)} Runtime:")
    print(f"  Training: {train_time_seconds:.2f}s")
    print(f"  Evaluation: {eval_time_seconds:.2f}s")
    print(f"  Total: {total_time_seconds:.2f}s\n")

    results = {
        "Deep Policy Gradient": {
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

    results_file = output_dir / f"{run_id}_results.json"
    with open(results_file, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    model_file = output_dir / f"{run_id}_policy.pt"
    agent.save(model_file)

    plot_file = generate_deep_pg_plots(
        results,
        output_dir=output_dir,
        show=show_plot,
        run_id=run_id,
    )

    print(f"[OK] Saved Deep PG results to {results_file}")
    print(f"[OK] Saved Deep PG model to {model_file}")
    print(f"[OK] Saved Deep PG plots to {plot_file}")

    return results


# Backward-friendly aliases.
DeepPolicyGradient = DeepPolicyGradientAgent
REINFORCEAgent = DeepPolicyGradientAgent


def _build_config_from_args(args: argparse.Namespace, use_baseline: bool) -> DeepPolicyGradientConfig:
    return DeepPolicyGradientConfig(
        discount_factor=args.discount_factor,
        policy_learning_rate=args.policy_learning_rate,
        value_learning_rate=args.value_learning_rate,
        hidden_dim=args.hidden_dim,
        use_baseline=use_baseline,
        normalize_returns=args.normalize_returns,
        normalize_advantages=not args.no_normalize_advantages,
        entropy_coef=args.entropy_coef,
        value_loss_coef=args.value_loss_coef,
        gradient_clip_norm=args.gradient_clip_norm,
        reward_clip=args.reward_clip,
        seed=args.seed,
    )


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train Deep Policy Gradient / REINFORCE with or without a value baseline."
    )
    parser.add_argument(
        "--variant",
        choices=["baseline", "no_baseline", "both"],
        default="baseline",
        help="Which Deep PG variant to train (default: baseline).",
    )
    baseline_group = parser.add_mutually_exclusive_group()
    baseline_group.add_argument(
        "--usebaseline",
        dest="use_baseline_flag",
        action="store_true",
        default=None,
        help="Shortcut for --variant baseline.",
    )
    baseline_group.add_argument(
        "--no-usebaseline",
        dest="use_baseline_flag",
        action="store_false",
        help="Shortcut for --variant no_baseline.",
    )
    parser.add_argument("--num_episodes", "--episodes", type=int, default=5000)
    parser.add_argument("--steps_per_episode", type=int, default=100)
    parser.add_argument("--eval_episodes", type=int, default=100)
    parser.add_argument("--output_dir", type=str, default=None)
    parser.add_argument("--show_plot", action="store_true")
    parser.add_argument("--discount_factor", type=float, default=0.95)
    parser.add_argument("--policy_learning_rate", type=float, default=1e-4)
    parser.add_argument("--value_learning_rate", type=float, default=1e-3)
    parser.add_argument("--hidden_dim", type=int, default=128)
    parser.add_argument("--normalize_returns", action="store_true")
    parser.add_argument("--no_normalize_advantages", action="store_true")
    parser.add_argument("--entropy_coef", type=float, default=0.05)
    parser.add_argument("--value_loss_coef", type=float, default=0.5)
    parser.add_argument("--gradient_clip_norm", type=float, default=1.0)
    parser.add_argument("--reward_clip", type=float, default=10.0)
    parser.add_argument("--seed", type=int, default=12345)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()

    if args.use_baseline_flag is not None:
        variants = [bool(args.use_baseline_flag)]
    elif args.variant == "both":
        variants = [True, False]
    else:
        variants = [args.variant == "baseline"]

    for use_baseline in variants:
        config = _build_config_from_args(args, use_baseline)
        run_deep_policy_gradient_experiment(
            num_episodes=args.num_episodes,
            steps_per_episode=args.steps_per_episode,
            eval_episodes=args.eval_episodes,
            output_dir=args.output_dir,
            show_plot=args.show_plot,
            config=config,
        )


if __name__ == "__main__":
    main()
