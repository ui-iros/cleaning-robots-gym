"""
Trust Region Policy Optimization (TRPO) for VacuumCleaningEnv.

This implementation uses:
    - a categorical policy for the discrete action space,
    - a learned state-value baseline,
    - generalized advantage estimation (GAE),
    - conjugate gradient to solve the trust-region step, and
    - backtracking line search to enforce the KL constraint.
"""

from __future__ import annotations

import json
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use('Agg')  
import matplotlib.pyplot as plt

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.distributions import Categorical, kl_divergence


from env import VacuumCleaningEnv

DEFAULT_TRPO_OUTPUT_DIR = Path(__file__).resolve().parent / "logs" / "trpo_v2"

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
        return Categorical(logits=self.forward(x))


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
class TRPOConfig:
    discount_factor: float = 0.95
    gae_lambda: float = 0.97
    max_kl: float = 0.01
    cg_damping: float = 0.1
    cg_iterations: int = 10
    line_search_backtracks: int = 10
    line_search_coeff: float = 0.8
    accept_ratio: float = 0.1
    rollout_steps: int = 1024
    value_learning_rate: float = 1e-3
    value_epochs: int = 10
    value_batch_size: int = 256
    hidden_dim: int = 128
    normalize_advantages: bool = True
    gradient_clip_norm: float = 1.0
    reward_clip: Optional[float] = 10.0
    seed: int = 12345


class TRPOAgent:
    def __init__(self, env: gym.Env, config: Optional[TRPOConfig] = None):
        self.env = env
        self.config = config or TRPOConfig()

        self._set_seed(self.config.seed)

        if not isinstance(env.action_space, gym.spaces.Discrete):
            raise TypeError("TRPOAgent requires a discrete action space.")
        if not hasattr(env.observation_space, "shape") or env.observation_space.shape is None:
            raise TypeError("TRPOAgent requires a vector observation space.")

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

        self.policy_objectives: List[float] = []
        self.value_losses: List[float] = []
        self.kl_divergences: List[float] = []
        self.entropies: List[float] = []
        self.line_search_steps: List[float] = []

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
    ) -> Tuple[int, float, float, float, np.ndarray]:
        forced_action = self.get_forced_action_index()
        state = self._obs_to_tensor(obs)

        with torch.no_grad():
            logits = self.policy_net(state)
            dist = Categorical(logits=logits)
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

        return action, log_prob, entropy, value, logits.squeeze(0).cpu().numpy()

    def _compute_gae(
        self,
        rewards: List[float],
        values: List[float],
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
            delta = clipped_rewards[t] + gamma * next_value - float(values[t])
            gae = delta + gamma * lam * gae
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
        old_logits: List[np.ndarray] = []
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
            traj_logits: List[np.ndarray] = []
            traj_entropies: List[float] = []

            terminated = False
            truncated = False

            while step < steps_per_episode:
                action, log_prob, entropy, value, logits = self.sample_action(obs, training=True)
                next_obs, reward, terminated, truncated, _ = self.env.step(action)

                traj_states.append(self._normalize_obs(obs))
                traj_actions.append(int(action))
                traj_rewards.append(float(reward))
                traj_values.append(float(value))
                traj_log_probs.append(float(log_prob))
                traj_logits.append(np.asarray(logits, dtype=np.float32))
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
                bootstrap_value,
            )

            states.extend(traj_states)
            actions.extend(traj_actions)
            advantages.extend(traj_advantages)
            returns.extend(traj_returns)
            old_log_probs.extend(traj_log_probs)
            old_logits.extend(traj_logits)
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
            "old_logits": np.asarray(old_logits, dtype=np.float32),
            "episode_rewards": episode_rewards,
            "episode_steps": episode_steps,
            "batch_entropy": float(np.mean(episode_entropies)) if episode_entropies else 0.0,
        }

    @staticmethod
    def _flat_params(model: nn.Module) -> torch.Tensor:
        return torch.cat([param.data.view(-1) for param in model.parameters()])

    @staticmethod
    def _set_flat_params(model: nn.Module, flat_params: torch.Tensor) -> None:
        offset = 0
        for param in model.parameters():
            numel = param.numel()
            param.data.copy_(flat_params[offset : offset + numel].view_as(param))
            offset += numel

    @staticmethod
    def _flat_grad(
        output: torch.Tensor,
        params: List[nn.Parameter],
        retain_graph: bool = False,
        create_graph: bool = False,
    ) -> torch.Tensor:
        grads = torch.autograd.grad(
            output,
            params,
            retain_graph=retain_graph,
            create_graph=create_graph,
            allow_unused=False,
        )
        return torch.cat([grad.contiguous().view(-1) for grad in grads])

    def _surrogate_objective(
        self,
        states: torch.Tensor,
        actions: torch.Tensor,
        advantages: torch.Tensor,
        old_log_probs: torch.Tensor,
    ) -> torch.Tensor:
        dist = self.policy_net.distribution(states)
        new_log_probs = dist.log_prob(actions)
        ratios = torch.exp(new_log_probs - old_log_probs)
        return torch.mean(ratios * advantages)

    def _mean_kl(self, states: torch.Tensor, old_logits: torch.Tensor) -> torch.Tensor:
        old_dist = Categorical(logits=old_logits)
        new_dist = self.policy_net.distribution(states)
        return kl_divergence(old_dist, new_dist).mean()

    def _hessian_vector_product(
        self,
        states: torch.Tensor,
        old_logits: torch.Tensor,
        vector: torch.Tensor,
    ) -> torch.Tensor:
        params = list(self.policy_net.parameters())
        kl = self._mean_kl(states, old_logits)
        grad_kl = self._flat_grad(kl, params, retain_graph=True, create_graph=True)
        kl_v = torch.dot(grad_kl, vector)
        hessian_vector = self._flat_grad(kl_v, params, retain_graph=False, create_graph=False)
        return hessian_vector + self.config.cg_damping * vector

    def _conjugate_gradient(
        self,
        states: torch.Tensor,
        old_logits: torch.Tensor,
        b: torch.Tensor,
    ) -> torch.Tensor:
        x = torch.zeros_like(b)
        r = b.clone()
        p = b.clone()
        rdotr = torch.dot(r, r)

        for _ in range(self.config.cg_iterations):
            hvp = self._hessian_vector_product(states, old_logits, p)
            denom = torch.dot(p, hvp)
            if torch.abs(denom) < 1e-12:
                break
            alpha = rdotr / (denom + 1e-8)
            x = x + alpha * p
            r = r - alpha * hvp
            new_rdotr = torch.dot(r, r)
            if new_rdotr.item() < 1e-10:
                break
            beta = new_rdotr / (rdotr + 1e-8)
            p = r + beta * p
            rdotr = new_rdotr

        return x

    def _update_value_function(self, states: torch.Tensor, returns: torch.Tensor) -> float:
        dataset_size = states.shape[0]
        batch_size = min(self.config.value_batch_size, dataset_size)
        epoch_losses: List[float] = []

        for _ in range(self.config.value_epochs):
            permutation = torch.randperm(dataset_size, device=self.device)

            for start in range(0, dataset_size, batch_size):
                indices = permutation[start : start + batch_size]
                batch_states = states[indices]
                batch_returns = returns[indices]

                values = self.value_net(batch_states)
                value_loss = F.mse_loss(values, batch_returns)

                self.value_optimizer.zero_grad()
                value_loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    self.value_net.parameters(),
                    self.config.gradient_clip_norm,
                )
                self.value_optimizer.step()
                epoch_losses.append(float(value_loss.item()))

        return float(np.mean(epoch_losses)) if epoch_losses else 0.0

    def _update_policy(
        self,
        states: torch.Tensor,
        actions: torch.Tensor,
        advantages: torch.Tensor,
        old_log_probs: torch.Tensor,
        old_logits: torch.Tensor,
    ) -> Dict[str, float]:
        params = list(self.policy_net.parameters())

        old_objective = self._surrogate_objective(states, actions, advantages, old_log_probs)
        objective_grad = self._flat_grad(old_objective, params, retain_graph=True).detach()

        if torch.linalg.norm(objective_grad).item() < 1e-12:
            entropy = float(self.policy_net.distribution(states).entropy().mean().item())
            return {
                "policy_objective": float(old_objective.item()),
                "kl_divergence": 0.0,
                "entropy": entropy,
                "line_search_step": 0.0,
            }

        step_direction = self._conjugate_gradient(states, old_logits, objective_grad)
        fisher_step = self._hessian_vector_product(states, old_logits, step_direction)
        shs = 0.5 * torch.dot(step_direction, fisher_step)

        if not torch.isfinite(shs) or shs.item() <= 0.0:
            entropy = float(self.policy_net.distribution(states).entropy().mean().item())
            return {
                "policy_objective": float(old_objective.item()),
                "kl_divergence": 0.0,
                "entropy": entropy,
                "line_search_step": 0.0,
            }

        step_scale = torch.sqrt(self.config.max_kl / (shs + 1e-8))
        full_step = step_direction * step_scale
        expected_improve = torch.dot(objective_grad, full_step)

        if not torch.isfinite(expected_improve) or expected_improve.item() <= 0.0:
            entropy = float(self.policy_net.distribution(states).entropy().mean().item())
            return {
                "policy_objective": float(old_objective.item()),
                "kl_divergence": 0.0,
                "entropy": entropy,
                "line_search_step": 0.0,
            }

        old_params = self._flat_params(self.policy_net).detach()
        old_objective_value = float(old_objective.item())
        accepted_step = 0.0
        final_objective = old_objective_value
        final_kl = 0.0

        for backtrack in range(self.config.line_search_backtracks):
            step_fraction = self.config.line_search_coeff ** backtrack
            candidate_params = old_params + step_fraction * full_step
            self._set_flat_params(self.policy_net, candidate_params)

            with torch.no_grad():
                new_objective = self._surrogate_objective(
                    states,
                    actions,
                    advantages,
                    old_log_probs,
                )
                new_kl = self._mean_kl(states, old_logits)

            actual_improve = float(new_objective.item() - old_objective_value)
            expected_step_improve = float(expected_improve.item() * step_fraction)
            improve_ratio = actual_improve / (expected_step_improve + 1e-8)

            if (
                np.isfinite(actual_improve)
                and np.isfinite(float(new_kl.item()))
                and actual_improve > 0.0
                and improve_ratio >= self.config.accept_ratio
                and float(new_kl.item()) <= self.config.max_kl
            ):
                accepted_step = float(step_fraction)
                final_objective = float(new_objective.item())
                final_kl = float(new_kl.item())
                break

        if accepted_step == 0.0:
            self._set_flat_params(self.policy_net, old_params)

        with torch.no_grad():
            final_dist = self.policy_net.distribution(states)
            entropy = float(final_dist.entropy().mean().item())
            if accepted_step == 0.0:
                final_kl = float(self._mean_kl(states, old_logits).item())
                final_objective = float(
                    self._surrogate_objective(states, actions, advantages, old_log_probs).item()
                )

        return {
            "policy_objective": final_objective,
            "kl_divergence": final_kl,
            "entropy": entropy,
            "line_search_step": accepted_step,
        }

    def update(self, batch: Dict[str, object]) -> Dict[str, float]:
        states = torch.tensor(batch["states"], dtype=torch.float32, device=self.device)
        actions = torch.tensor(batch["actions"], dtype=torch.long, device=self.device)
        advantages = torch.tensor(batch["advantages"], dtype=torch.float32, device=self.device)
        returns = torch.tensor(batch["returns"], dtype=torch.float32, device=self.device)
        old_log_probs = torch.tensor(batch["old_log_probs"], dtype=torch.float32, device=self.device)
        old_logits = torch.tensor(batch["old_logits"], dtype=torch.float32, device=self.device)

        if self.config.normalize_advantages and advantages.numel() > 1:
            advantages = (advantages - advantages.mean()) / (advantages.std(unbiased=False) + 1e-8)

        value_loss = self._update_value_function(states, returns)
        policy_stats = self._update_policy(states, actions, advantages, old_log_probs, old_logits)

        self.policy_objectives.append(policy_stats["policy_objective"])
        self.value_losses.append(value_loss)
        self.kl_divergences.append(policy_stats["kl_divergence"])
        self.entropies.append(policy_stats["entropy"])
        self.line_search_steps.append(policy_stats["line_search_step"])

        return {
            "policy_objective": policy_stats["policy_objective"],
            "value_loss": value_loss,
            "kl_divergence": policy_stats["kl_divergence"],
            "entropy": policy_stats["entropy"],
            "line_search_step": policy_stats["line_search_step"],
        }

    def train(self, num_episodes: int = 2000, steps_per_episode: int = 100) -> Dict:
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
                avg_objective = (
                    float(np.mean(self.policy_objectives[-10:])) if self.policy_objectives else 0.0
                )
                avg_value_loss = (
                    float(np.mean(self.value_losses[-10:])) if self.value_losses else 0.0
                )
                avg_kl = float(np.mean(self.kl_divergences[-10:])) if self.kl_divergences else 0.0
                print(
                    f"TRPO Episode {episodes_done}/{num_episodes}, "
                    f"Avg Undiscounted Episode Reward: {avg_reward:.2f}, "
                    f"Objective: {avg_objective:.4f}, "
                    f"Value Loss: {avg_value_loss:.4f}, "
                    f"KL: {avg_kl:.5f}"
                )
                next_log_episode += 50

        return {
            "name": "TRPO",
            "rewards": rewards_per_episode,
            "steps": steps_per_episode_list,
            "policy_objectives": self.policy_objectives,
            "value_losses": self.value_losses,
            "kl_divergences": self.kl_divergences,
            "entropies": self.entropies,
            "line_search_steps": self.line_search_steps,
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
                        action, _, _, _, _ = self.sample_action(obs, training=False)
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
            "name": "TRPO",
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
                "value_optimizer": self.value_optimizer.state_dict(),
                "config": asdict(self.config),
            },
            path,
        )

    def load(self, path: str | Path) -> None:
        checkpoint = torch.load(path, map_location=self.device)
        self.policy_net.load_state_dict(checkpoint["policy_net"])
        self.value_net.load_state_dict(checkpoint["value_net"])
        self.value_optimizer.load_state_dict(checkpoint["value_optimizer"])


def generate_trpo_plots(
    results: Dict,
    output_dir: str | Path = DEFAULT_TRPO_OUTPUT_DIR,
    show: bool = False,
) -> Path:
    if plt is None:
        raise RuntimeError(
            "matplotlib is not available in this environment, so TRPO plots cannot be generated."
        )

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    plot_file = output_dir / "trpo_v2_plots.png"

    data = results["TRPO"]
    rewards = data.get("rewards", [])
    policy_objectives = data.get("policy_objectives", [])
    value_losses = data.get("value_losses", [])
    kl_divergences = data.get("kl_divergences", [])
    entropies = data.get("entropies", [])
    test_rewards = data.get("test_rewards", [])

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle("TRPO Results", fontsize=16)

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
    if policy_objectives:
        ax.plot(range(1, len(policy_objectives) + 1), policy_objectives, label="Objective")
    if value_losses:
        ax.plot(range(1, len(value_losses) + 1), value_losses, label="Value Loss")
    ax.set_title("Training Objectives")
    ax.set_xlabel("Update")
    ax.set_ylabel("Value")
    ax.legend()
    ax.grid(True)

    ax = axes[1, 0]
    if kl_divergences:
        ax.plot(range(1, len(kl_divergences) + 1), kl_divergences, label="KL")
    if entropies:
        ax.plot(range(1, len(entropies) + 1), entropies, label="Entropy")
    ax.set_title("Trust Region Metrics")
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


def run_trpo_experiment(
    num_episodes: int = 5000,
    steps_per_episode: int = 500,
    eval_episodes: int = 50,
    output_dir: str | Path = DEFAULT_TRPO_OUTPUT_DIR,
    show_plot: bool = False,
    config: Optional[TRPOConfig] = None,
) -> Dict:
    total_start_time = time.perf_counter()
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    env = gym.make("VacuumCleaner-v2")
    agent = TRPOAgent(env, config or TRPOConfig())

    print("=" * 60)
    print("Training TRPO Agent")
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

    print("\nTRPO Test Performance:")
    print(f"  Mean Reward: {eval_results['mean_reward']:.2f}")
    print(f"  Std Reward: {eval_results['std_reward']:.2f}\n")
    print("TRPO Runtime:")
    print(f"  Training: {train_time_seconds:.2f}s")
    print(f"  Evaluation: {eval_time_seconds:.2f}s")
    print(f"  Total: {total_time_seconds:.2f}s\n")

    results = {
        "TRPO": {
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

    results_file = output_dir / "trpo_v2_results.json"
    with open(results_file, "w", encoding="utf-8") as file:
        json.dump(results, file, indent=2)

    model_file = output_dir / "trpo_v2_policy.pt"
    agent.save(model_file)

    plot_file = None
    plot_file = generate_trpo_plots(results, output_dir=output_dir, show=show_plot)
    print(f"[OK] Saved TRPO plots to {plot_file}")

    print(f"[OK] Saved TRPO results to {results_file}")
    print(f"[OK] Saved TRPO model to {model_file}")

    return results


TrustRegionPolicyOptimizationAgent = TRPOAgent
TRPO = TRPOAgent


if __name__ == "__main__":
    run_trpo_experiment()
