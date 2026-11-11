"""Single-file PPO training entry point for Kaggle.

Run from the repository root with:
    python experiments/kaggle.py
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import EvalCallback
from stable_baselines3.common.callbacks import BaseCallback, CallbackList
from stable_baselines3.common.monitor import Monitor

if "__file__" in globals():
    EXPERIMENTS = Path(__file__).resolve().parent
else:
    current_dir = Path.cwd()
    EXPERIMENTS = current_dir if current_dir.name == "experiments" else current_dir / "experiments"
    if not EXPERIMENTS.exists():
        EXPERIMENTS = current_dir



class StandaloneCleaningRobotEnv(gym.Env):
    """Self-contained nondynamic deterministic CleaningRobots environment."""
    # Stay is intentionally excluded: every decision must move, clean, or charge.
    ACTIONS = ("N", "S", "E", "W", "Clean", "Charge")
    OFFSETS = ((0, 0), (-1, 0), (0, 1), (1, 0), (0, -1), (-1, -1), (-1, 1), (1, 1), (1, -1))

    def __init__(self, cfg):
        self.cfg = cfg
        self.rows, self.cols = cfg["grid_rows"], cfg["grid_cols"]
        self.max_steps = cfg["max_steps"]
        self.capacity = cfg["battery_capacity"]
        self.rng = np.random.default_rng(cfg.get("random_seed", 12345))
        # 3 global values + 9-cell local view + 2 scaled dock-distance values.
        self.observation_space = spaces.Box(-1, 1, (14,), dtype=np.float32)
        self.action_space = spaces.Discrete(len(self.ACTIONS))

    def reset(self, seed=None, options=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        docks = self.cfg["dock"].get("positions", [])
        if docks:
            self.dock = tuple(docks[int(self.rng.integers(len(docks)))])
        else:
            self.dock = (int(self.rng.integers(1, self.rows + 1)), int(self.rng.integers(1, self.cols + 1)))
        all_cells = [(r, c) for r in range(1, self.rows + 1) for c in range(1, self.cols + 1) if (r, c) != self.dock]
        obstacle_cfg = self.cfg["obstacle"]
        if obstacle_cfg.get("mode") == "fixed" and obstacle_cfg.get("positions"):
            self.obstacles = {tuple(cell) for cell in obstacle_cfg["positions"] if tuple(cell) != self.dock}
        else:
            picked = self.rng.choice(len(all_cells), obstacle_cfg["count"], replace=False)
            self.obstacles = {all_cells[int(i)] for i in picked}
        if self.cfg.get("initial_position") == "random":
            start_cells = [cell for cell in all_cells if cell not in self.obstacles]
            self.pos = start_cells[int(self.rng.integers(len(start_cells)))]
        else:
            self.pos = self.dock
        self.battery = float(self.cfg["initial_battery"])
        dirt_min = float(self.cfg.get("initial_dirt_min", 0.0))
        dirt_max = float(self.cfg.get("initial_dirt_max", self.cfg["dmax"]))
        self.dirt = {cell: float(self.rng.uniform(dirt_min, dirt_max)) for cell in all_cells if cell not in self.obstacles}
        self.steps = 0
        return self._obs(), {"dock": self.dock, "obstacles": list(self.obstacles)}

    def _obs(self):
        def status(cell):
            if not (1 <= cell[0] <= self.rows and 1 <= cell[1] <= self.cols) or cell in self.obstacles: return -1.0
            if cell == self.dock: return -2.0
            return self.dirt.get(cell, 0.0)
        local = [status((self.pos[0] + dr, self.pos[1] + dc)) for dr, dc in self.OFFSETS]
        dx = 3 * (self.dock[0] - self.pos[0]) / max(self.rows - 1, 1)
        dy = 3 * (self.dock[1] - self.pos[1]) / max(self.cols - 1, 1)
        return np.asarray([2*self.pos[0]/self.rows-1, 2*self.pos[1]/self.cols-1, 2*self.battery/self.capacity-1, *local, dx, dy], dtype=np.float32).clip(-1, 1)

    def step(self, action):
        name = self.ACTIONS[int(action)]
        rewards = self.cfg["rewards"]
        old_total = sum(self.dirt.values())
        reward = 0.0
        if name in ("N", "S", "E", "W"):
            reward -= rewards["move_cost"]
            delta = {"N": (-1, 0), "S": (1, 0), "E": (0, 1), "W": (0, -1)}[name]
            target = (self.pos[0] + delta[0], self.pos[1] + delta[1])
            if (1 <= target[0] <= self.rows and 1 <= target[1] <= self.cols
                    and target not in self.obstacles
                    and self.rng.random() < float(self.cfg.get("p_move", 1.0))):
                self.pos = target
            self.battery = max(0, self.battery - 1)
        elif name == "Clean":
            before = self.dirt.get(self.pos, 0.0)
            if self.pos == self.dock: reward -= rewards["clean_cost"] + rewards["dock_clean_penalty"]
            elif before <= self.cfg.get("clean_threshold", 0.0): reward -= rewards["clean_cost"] + rewards["waste_penalty"]
            else:
                removed = min(before, 0.25); self.dirt[self.pos] = before - removed
                reward += rewards["alpha_clean"] * removed - rewards["clean_cost"]
            self.battery = max(0, self.battery - 2)
        elif name == "Charge":
            if self.pos != self.dock: reward -= rewards["charge_cost"] + rewards["away_charge_penalty"]
            elif self.battery >= self.capacity: reward -= rewards["charge_cost"] + rewards["full_charge_penalty"]
            else: reward -= rewards["charge_cost"]; self.battery = min(self.capacity, self.battery + self.cfg["charge_amount"])
        if self.cfg.get("dirt_dynamic", False):
            increment = float(self.cfg.get("dirt_increment_mean", 0.0))
            for cell in self.dirt:
                if increment > 0:
                    delta = self.rng.exponential(increment) if self.cfg.get("stochastic_transition", False) else increment
                    self.dirt[cell] = min(self.cfg["dmax"], self.dirt[cell] + delta)
        battery_depleted = self.battery == 0 and self.pos != self.dock
        if battery_depleted:
            self.pos = self.dock; reward -= rewards["reloc_penalty"]
        dirt_after = sum(self.dirt.values())
        if self.cfg.get("reward_objective", "discounted") == "average":
            reward -= rewards["alpha_global"] * dirt_after / max(self.cfg["dmax"] * len(self.dirt), 1)
        else:
            reward += rewards["alpha_global"] * (old_total - dirt_after) / max(self.cfg["dmax"] * len(self.dirt), 1)
        self.steps += 1
        if self.steps >= self.cfg["max_steps"]:
            reward -= float(self.cfg.get("unfinished_dirt_penalty", 0.0)) * dirt_after / max(self.cfg["dmax"] * len(self.dirt), 1)
        total_dirt = sum(self.dirt.values())
        terminated = bool(self.cfg.get("terminate_on_clean", False) and total_dirt <= self.cfg.get("clean_threshold", 0.0))
        return self._obs(), float(reward), terminated, self.steps >= self.max_steps, {"action": name, "dock": self.dock, "total_dirt": total_dirt, "battery_depleted": battery_depleted, "manual_reset": battery_depleted}


class EpisodeMetricsCallback(BaseCallback):
    def __init__(self):
        super().__init__()
        self.rewards, self.lengths, self.timesteps = [], [], []

    def _on_step(self):
        for info in self.locals.get("infos", []):
            episode = info.get("episode")
            if episode:
                self.rewards.append(float(episode["r"]))
                self.lengths.append(int(episode["l"]))
                self.timesteps.append(int(self.num_timesteps))
        return True


def save_training_plot(callback, output_dir: Path, metrics: dict | None = None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    evaluation_file = output_dir / "evaluation" / "evaluations.npz"
    data = np.load(evaluation_file) if evaluation_file.exists() else None
    rewards = np.asarray(callback.rewards)
    lengths = np.asarray(callback.lengths)
    fig, axes = plt.subplots(2, 3, figsize=(16, 8.5), constrained_layout=True)
    ax = axes[0, 0]
    if len(rewards):
        ax.plot(rewards, alpha=.2, label="episode reward")
        window = min(50, len(rewards))
        ax.plot(np.convolve(rewards, np.ones(window)/window, mode="valid"), label="moving avg (50)")
    ax.set_title("Training reward"); ax.set_xlabel("Episode"); ax.set_ylabel("Return"); ax.legend(); ax.grid(alpha=.25)
    if data is not None:
        mean = data["results"].mean(axis=1)
        std = data["results"].std(axis=1)
        ax = axes[0, 1]
        ax.plot(data["timesteps"], mean, label="mean")
        ax.fill_between(data["timesteps"], mean-std, mean+std, alpha=.2, label="±1 std")
        ax.set_title("Evaluation reward"); ax.set_xlabel("Timesteps"); ax.set_ylabel("Return"); ax.legend(); ax.grid(alpha=.25)

        # These episode-level diagnostics are more useful than another
        # episode-length curve: they explain *why* the policy is good/bad.
        if metrics:
            ax = axes[0, 2]
            fractions = metrics["action_fractions"]
            names = list(fractions)
            values = [fractions[name] for name in names]
            bars = ax.bar(names, values, color="#4c78a8")
            ax.set_title("Evaluation action distribution")
            ax.set_ylabel("Fraction of actions"); ax.set_ylim(0, 1); ax.tick_params(axis="x", rotation=35)
            ax.grid(axis="y", alpha=.25)
            for bar, value in zip(bars, values):
                if value > 0.03: ax.text(bar.get_x() + bar.get_width()/2, value + .02, f"{value:.0%}", ha="center", fontsize=8)

            ax = axes[1, 0]
            ax.bar(np.arange(len(metrics["episode_final_dirt"])) + 1, metrics["episode_final_dirt"], color="#e45756")
            ax.set_title("Final dirt per evaluation episode"); ax.set_xlabel("Episode"); ax.set_ylabel("Dirt remaining"); ax.grid(axis="y", alpha=.25)

            ax = axes[1, 1]
            ax.bar(np.arange(len(metrics["episode_relocations"])) + 1, metrics["episode_relocations"], color="#f2cf5b")
            ax.set_title("Battery depletions per episode"); ax.set_xlabel("Episode"); ax.set_ylabel("Count"); ax.grid(axis="y", alpha=.25)
        else:
            axes[0, 2].axis("off"); axes[1, 0].axis("off"); axes[1, 1].axis("off")

        ax = axes[1, 2]; ax.axis("off")
        text = f"Best eval reward: {mean.max():.2f}\nFinal eval reward: {mean[-1]:.2f}\nBest timestep: {int(data['timesteps'][mean.argmax()]):,}"
        if metrics:
            text += (f"\n\nSuccess rate: {metrics['success_rate']:.1%}"
                     f"\nMean final dirt: {metrics['mean_final_dirt']:.2f}"
                     f"\nMean depletions: {metrics['mean_relocations']:.2f}"
                     f"\nMean eval length: {metrics['mean_episode_length']:.1f} steps"
                     f"\nEval reward: {metrics['mean_reward']:.2f} ± {metrics['std_reward']:.2f}"
                     f"\nClean actions: {metrics['action_fractions']['Clean']:.1%}"
                     f"\nMove actions: {sum(metrics['action_fractions'][name] for name in ('N', 'S', 'E', 'W')):.1%}")
        ax.text(.05, .9, text, fontsize=11, va="top")
    fig.suptitle("Cleaning Robots PPO experiment")
    fig.savefig(output_dir / "training_and_evaluation.png", dpi=160)
    plt.close(fig)


def evaluate_metrics(model, environment_config: dict, episodes: int, seed: int) -> dict:
    rewards, final_dirt, relocations, lengths, successes = [], [], [], [], []
    action_counts = {name: 0 for name in StandaloneCleaningRobotEnv.ACTIONS}
    for episode in range(episodes):
        env = StandaloneCleaningRobotEnv(environment_config)
        obs, _ = env.reset(seed=seed + episode)
        total, depletions = 0.0, 0
        for _ in range(environment_config["max_steps"]):
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(int(np.asarray(action).item()))
            total += float(reward)
            action_counts[info["action"]] += 1
            depletions += int(info.get("battery_depleted", False))
            if terminated or truncated:
                break
        rewards.append(total); final_dirt.append(sum(env.dirt.values()))
        relocations.append(depletions); lengths.append(env.steps)
        successes.append(sum(env.dirt.values()) <= environment_config.get("clean_threshold", 0.05) * max(1, len(env.dirt)))
    total_actions = max(1, sum(action_counts.values()))
    action_fractions = {name: count / total_actions for name, count in action_counts.items()}
    return {"episodes": episodes, "mean_reward": float(np.mean(rewards)), "std_reward": float(np.std(rewards)),
            "success_rate": float(np.mean(successes)),
            "mean_final_dirt": float(np.mean(final_dirt)), "mean_relocations": float(np.mean(relocations)),
            "mean_episode_length": float(np.mean(lengths)), "episode_rewards": rewards,
            "episode_final_dirt": final_dirt, "episode_relocations": relocations,
            "action_counts": action_counts, "action_fractions": action_fractions}


# Everything needed for the first tuning round lives in this file so it can be
# uploaded to Kaggle and run without the repository YAML file.
BASE_CONFIG = {
    "environment": {
        "id": "CleaningRobots-v0",
        "dirt_mode": "continuous",
        "dirt_dynamic": False,
        "stochastic_transition": False,
        "grid_rows": 7, "grid_cols": 7,
        "battery_capacity": 100, "charge_amount": 5, "max_steps": 2000,
        "dock": {"mode": "random", "positions": []},
        "dock_position": [1, 1],
        "obstacle": {"mode": "random", "count": 5, "positions": []},
        "p_move": 1.0,
        "dirt_dynamics": {"rho0": 0.0, "rho1": 0.0, "rho2": 0.0, "rho3": 0.0},
        "random_seed": 12345,
        "initial_battery": 100,
        "dmax": 1.0, "clean_amount": 0.25, "clean_threshold": 0.0,
        "initial_dirt_min": 0.35, "initial_dirt_max": 0.60,
        "initial_position": "random",
        "move_consumption": 1.0, "stay_consumption": 1.0, "clean_consumption": 2.0,
        "dirt_increment_mean": 0.0,
        "terminate_on_clean": False,
        "rewards": {
            "alpha_clean": 60.0, "move_cost": 1.0, "clean_cost": 2.0,
            "waste_penalty": 4.0, "dock_clean_penalty": 8.0,
            "charge_cost": 1.0, "full_charge_penalty": 5.0,
            "away_charge_penalty": 10.0, "alpha_global": 10.0,
            "reloc_penalty": 600.0,
        },
        "reward_objective": "discounted",
    },
    "ppo": {
        "total_timesteps": 3_000_000, "seed": 12345, "device": "cpu",
        "policy": "MlpPolicy", "n_steps": 1024, "batch_size": 256,
        "n_epochs": 10, "learning_rate": 0.0003, "gamma": 0.95,
        "gae_lambda": 0.95, "clip_range": 0.2, "ent_coef": 0.003,
        "vf_coef": 0.5, "max_grad_norm": 1.0, "net_arch": [128, 128],
    },
    "evaluation": {"episodes": 5, "seed": 50000},
}

PAPER_OBSTACLES = [[2, 4], [3, 6], [4, 2], [5, 5], [6, 3]]
SMALL_OBSTACLES = [[2, 3], [3, 2]]
FIXED_LAYOUT = {"mode": "fixed", "count": 5, "positions": PAPER_OBSTACLES}
SMALL_FIXED_LAYOUT = {"mode": "fixed", "count": 2, "positions": SMALL_OBSTACLES}
RANDOM_LAYOUT = {"mode": "random", "count": 5, "positions": []}
FIXED_DOCK = {"mode": "fixed", "positions": [[1, 1]]}
RANDOM_DOCK = {"mode": "random", "positions": []}


def layout_profile(name, *, dock, obstacle, p_move, dynamic, steps, timesteps, dirt_min, dirt_max, increment=0.0):
    return {"environment": {"dock": dock, "obstacle": obstacle, "p_move": p_move,
                             "dirt_dynamic": dynamic, "stochastic_transition": p_move < 1.0,
                             "max_steps": steps, "initial_dirt_min": dirt_min,
                             "initial_dirt_max": dirt_max, "initial_position": "random",
                             "dirt_increment_mean": increment},
            "ppo": {"total_timesteps": timesteps, "gamma": 0.99 if p_move < 1.0 or dynamic else 0.95}}


TUNING_EXPERIMENTS = {
    "7x7_nondyn_deterministic_fixed": layout_profile("det_fixed", dock=FIXED_DOCK, obstacle=FIXED_LAYOUT, p_move=1.0, dynamic=False, steps=2000, timesteps=3_000_000, dirt_min=0.35, dirt_max=0.60),
    "7x7_nondyn_deterministic_random": layout_profile("det_random", dock=RANDOM_DOCK, obstacle=RANDOM_LAYOUT, p_move=1.0, dynamic=False, steps=2000, timesteps=3_000_000, dirt_min=0.35, dirt_max=0.60),
    "7x7_nondyn_stochastic_fixed": layout_profile("stoch_fixed", dock=FIXED_DOCK, obstacle=FIXED_LAYOUT, p_move=0.9, dynamic=False, steps=2000, timesteps=4_000_000, dirt_min=0.35, dirt_max=0.60),
    "7x7_nondyn_stochastic_random": layout_profile("stoch_random", dock=RANDOM_DOCK, obstacle=RANDOM_LAYOUT, p_move=0.9, dynamic=False, steps=2000, timesteps=4_000_000, dirt_min=0.35, dirt_max=0.60),
    "7x7_dyn_stochastic_fixed": layout_profile("dyn_fixed", dock=FIXED_DOCK, obstacle=FIXED_LAYOUT, p_move=0.9, dynamic=True, steps=2000, timesteps=5_000_000, dirt_min=0.25, dirt_max=0.45, increment=0.001),
    "7x7_dyn_stochastic_random": layout_profile("dyn_random", dock=RANDOM_DOCK, obstacle=RANDOM_LAYOUT, p_move=0.9, dynamic=True, steps=2000, timesteps=5_000_000, dirt_min=0.25, dirt_max=0.45, increment=0.001),
    "4x4_dyn_deterministic": {"environment": {"grid_rows": 4, "grid_cols": 4, "dock": FIXED_DOCK, "obstacle": SMALL_FIXED_LAYOUT,
                                                  "p_move": 1.0, "dirt_dynamic": True, "stochastic_transition": False,
                                                  "max_steps": 2000, "initial_dirt_min": 0.25, "initial_dirt_max": 0.45,
                                                  "initial_position": "random",
                                                  "dirt_increment_mean": 0.001},
                              "ppo": {"total_timesteps": 3_000_000, "gamma": 0.95}},
    "4x4_nondyn_stochastic": {"environment": {"grid_rows": 4, "grid_cols": 4, "dock": FIXED_DOCK, "obstacle": SMALL_FIXED_LAYOUT,
                                                 "p_move": 0.9, "dirt_dynamic": False, "stochastic_transition": True,
                                                 "max_steps": 2000, "initial_dirt_min": 0.35, "initial_dirt_max": 0.60,
                                                 "initial_position": "random"},
                               "ppo": {"total_timesteps": 3_000_000, "gamma": 0.99}},
    "4x4_nondyn_deterministic_avg_tuned": {
        "environment": {"grid_rows": 4, "grid_cols": 4, "dock": FIXED_DOCK, "obstacle": SMALL_FIXED_LAYOUT,
                         "p_move": 1.0, "dirt_dynamic": False, "stochastic_transition": False,
                         "max_steps": 2000, "initial_dirt_min": 0.35, "initial_dirt_max": 0.60,
                         "initial_position": "random", "rewards": {"alpha_global": 1.0}},
        "ppo": {"total_timesteps": 200_000, "gamma": 0.95, "ent_coef": 0.01},
    },
    "4x4_smoke_average_light": {
        "environment": {"grid_rows": 4, "grid_cols": 4, "dock": FIXED_DOCK, "obstacle": SMALL_FIXED_LAYOUT,
                         "p_move": 1.0, "dirt_dynamic": False, "stochastic_transition": False,
                         "max_steps": 2000, "initial_dirt_min": 0.25, "initial_dirt_max": 0.45,
                         "rewards": {"alpha_global": 0.1}},
        "ppo": {"total_timesteps": 100_000, "gamma": 0.95, "ent_coef": 0.01},
    },
    "4x4_smoke_discounted": {
        "environment": {"grid_rows": 4, "grid_cols": 4, "dock": FIXED_DOCK, "obstacle": SMALL_FIXED_LAYOUT,
                         "p_move": 1.0, "dirt_dynamic": False, "stochastic_transition": False,
                         "max_steps": 2000, "initial_dirt_min": 0.25, "initial_dirt_max": 0.45,
                         "reward_objective": "discounted"},
        "ppo": {"total_timesteps": 100_000, "gamma": 0.95, "ent_coef": 0.01},
    },
    "4x4_smoke_terminal_dirt": {
        "environment": {"grid_rows": 4, "grid_cols": 4, "dock": FIXED_DOCK, "obstacle": SMALL_FIXED_LAYOUT,
                         "p_move": 1.0, "dirt_dynamic": False, "stochastic_transition": False,
                         "max_steps": 2000, "initial_dirt_min": 0.25, "initial_dirt_max": 0.45,
                         "reward_objective": "discounted", "unfinished_dirt_penalty": 50.0},
        "ppo": {"total_timesteps": 100_000, "gamma": 0.95, "ent_coef": 0.01},
    },
    "4x4_smoke_easy_terminate": {
        "environment": {"grid_rows": 4, "grid_cols": 4, "dock": FIXED_DOCK, "obstacle": SMALL_FIXED_LAYOUT,
                         "p_move": 1.0, "dirt_dynamic": False, "stochastic_transition": False,
                         "max_steps": 2000, "initial_dirt_min": 0.10, "initial_dirt_max": 0.25,
                         "terminate_on_clean": True, "reward_objective": "discounted"},
        "ppo": {"total_timesteps": 100_000, "gamma": 0.95, "ent_coef": 0.01},
    },
    "4x4_smoke_random_start": {
        "environment": {"grid_rows": 4, "grid_cols": 4, "dock": FIXED_DOCK, "obstacle": SMALL_FIXED_LAYOUT,
                         "p_move": 1.0, "dirt_dynamic": False, "stochastic_transition": False,
                         "initial_position": "random", "max_steps": 2000,
                         "initial_dirt_min": 0.10, "initial_dirt_max": 0.25,
                         "terminate_on_clean": True, "reward_objective": "discounted"},
        "ppo": {"total_timesteps": 100_000, "gamma": 0.95, "ent_coef": 0.01},
    },
    "4x4_smoke_random_start_clean_fast": {
        "environment": {"grid_rows": 4, "grid_cols": 4, "dock": FIXED_DOCK, "obstacle": SMALL_FIXED_LAYOUT,
                         "p_move": 1.0, "dirt_dynamic": False, "stochastic_transition": False,
                         "initial_position": "random", "max_steps": 2000,
                         "initial_dirt_min": 0.05, "initial_dirt_max": 0.15,
                         "clean_amount": 0.5, "terminate_on_clean": True,
                         "reward_objective": "discounted"},
        "ppo": {"total_timesteps": 100_000, "gamma": 0.95, "ent_coef": 0.01},
    },
    "4x4_smoke_random_start_explore": {
        "environment": {"grid_rows": 4, "grid_cols": 4, "dock": FIXED_DOCK, "obstacle": SMALL_FIXED_LAYOUT,
                         "p_move": 1.0, "dirt_dynamic": False, "stochastic_transition": False,
                         "initial_position": "random", "max_steps": 2000,
                         "initial_dirt_min": 0.10, "initial_dirt_max": 0.25,
                         "terminate_on_clean": True, "reward_objective": "discounted"},
        "ppo": {"total_timesteps": 100_000, "gamma": 0.95, "ent_coef": 0.05,
                "n_steps": 256, "batch_size": 64},
    },
    "4x4_smoke_random_start_high_dirt": {
        "environment": {"grid_rows": 4, "grid_cols": 4, "dock": FIXED_DOCK, "obstacle": SMALL_FIXED_LAYOUT,
                         "p_move": 1.0, "dirt_dynamic": False, "stochastic_transition": False,
                         "initial_position": "random", "max_steps": 2000,
                         "initial_dirt_min": 0.35, "initial_dirt_max": 0.60,
                         "terminate_on_clean": True, "reward_objective": "discounted"},
        "ppo": {"total_timesteps": 100_000, "gamma": 0.95, "ent_coef": 0.01},
    },
    "4x4_smoke_random_start_alpha_clean_high": {
        "environment": {"grid_rows": 4, "grid_cols": 4, "dock": FIXED_DOCK, "obstacle": SMALL_FIXED_LAYOUT,
                         "p_move": 1.0, "dirt_dynamic": False, "stochastic_transition": False,
                         "initial_position": "random", "max_steps": 2000,
                         "initial_dirt_min": 0.35, "initial_dirt_max": 0.60,
                         "terminate_on_clean": True, "reward_objective": "discounted",
                         "rewards": {"alpha_clean": 60.0}},
        "ppo": {"total_timesteps": 100_000, "gamma": 0.95, "ent_coef": 0.01},
    },
    "4x4_smoke_random_start_alpha_clean_90": {
        "environment": {"grid_rows": 4, "grid_cols": 4, "dock": FIXED_DOCK, "obstacle": SMALL_FIXED_LAYOUT,
                         "p_move": 1.0, "dirt_dynamic": False, "stochastic_transition": False,
                         "initial_position": "random", "max_steps": 2000,
                         "initial_dirt_min": 0.35, "initial_dirt_max": 0.60,
                         "terminate_on_clean": True, "reward_objective": "discounted",
                         "rewards": {"alpha_clean": 90.0}},
        "ppo": {"total_timesteps": 100_000, "gamma": 0.95, "ent_coef": 0.01},
    },
}


def merge_config(base: dict, override: dict) -> dict:
    result = {key: (value.copy() if isinstance(value, dict) else value) for key, value in base.items()}
    for key, value in override.items():
        if isinstance(value, dict):
            result[key] = merge_config(result.get(key, {}), value)
        else:
            result[key] = value
    return result


def make_env(environment_config: dict, seed: int):
    env = StandaloneCleaningRobotEnv(environment_config)
    env = Monitor(env)
    env.reset(seed=seed)
    return env


def run(config: dict, experiment_name: str, timesteps: int | None = None, seed: int | None = None,
        eval_episodes: int | None = None, horizon: int | None = None) -> Path:
    env_config = dict(config["environment"])
    env_config.pop("id", None)
    ppo_config = dict(config["ppo"])
    if timesteps is not None:
        ppo_config["total_timesteps"] = timesteps
    if seed is not None:
        ppo_config["seed"] = seed
    if eval_episodes is not None:
        config["evaluation"]["episodes"] = eval_episodes
    if horizon is not None:
        env_config["max_steps"] = horizon

    # Keep the requested newest_config root while preserving every profile run.
    ent_tag = str(ppo_config["ent_coef"]).replace(".", "p")
    run_name = f"{env_config['grid_rows']}x{env_config['grid_cols']}_{experiment_name}_seed{ppo_config['seed']}_ent{ent_tag}_steps{ppo_config['total_timesteps']}"
    output_dir = EXPERIMENTS / "logs" / "newest_config" / run_name
    output_dir.mkdir(parents=True, exist_ok=True)
    tensorboard_log = str(output_dir / "tensorboard") if importlib.util.find_spec("tensorboard") else None
    if tensorboard_log is None:
        print("TensorBoard tidak terpasang; training tetap berjalan tanpa TensorBoard log.")
    train_env = make_env(env_config, int(ppo_config["seed"]))
    eval_env = make_env(env_config, int(config.get("evaluation", {}).get("seed", 50000)))
    metrics_callback = EpisodeMetricsCallback()
    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path=str(output_dir / "best_model"),
        log_path=str(output_dir / "evaluation"),
        eval_freq=50_000,
        n_eval_episodes=int(config.get("evaluation", {}).get("episodes", 5)),
        deterministic=True,
        render=False,
    )
    model = PPO(
        ppo_config["policy"], train_env, seed=ppo_config["seed"], verbose=1,
        n_steps=ppo_config["n_steps"], batch_size=ppo_config["batch_size"],
        n_epochs=ppo_config["n_epochs"], learning_rate=ppo_config["learning_rate"],
        gamma=ppo_config["gamma"], gae_lambda=ppo_config["gae_lambda"],
        clip_range=ppo_config["clip_range"], ent_coef=ppo_config["ent_coef"],
        vf_coef=ppo_config["vf_coef"], max_grad_norm=ppo_config["max_grad_norm"],
        device=ppo_config["device"], policy_kwargs={"net_arch": ppo_config["net_arch"]},
        tensorboard_log=tensorboard_log,
    )
    started = time.perf_counter()
    model.learn(total_timesteps=int(ppo_config["total_timesteps"]), callback=CallbackList([metrics_callback, eval_callback]), progress_bar=False)
    model.save(output_dir / "ppo_model")
    metrics = evaluate_metrics(model, env_config, int(config.get("evaluation", {}).get("episodes", 5)), int(config.get("evaluation", {}).get("seed", 50000)))
    (output_dir / "training_history.json").write_text(json.dumps({"reward": metrics_callback.rewards, "length": metrics_callback.lengths, "timesteps": metrics_callback.timesteps}, indent=2), encoding="utf-8")
    snapshot = {
        "experiment": experiment_name,
        "runner": "standalone_kaggle",
        "config": config,
        "environment_config": env_config,
        "seed": ppo_config["seed"],
        "total_timesteps": ppo_config["total_timesteps"],
        "runtime_seconds": time.perf_counter() - started,
        "model": str(output_dir / "ppo_model.zip"),
        "plot": str(output_dir / "training_and_evaluation.png"),
        "evaluation_metrics": metrics,
    }
    save_training_plot(metrics_callback, output_dir, metrics)
    (output_dir / "results.json").write_text(json.dumps(snapshot, indent=2), encoding="utf-8")
    train_env.close()
    eval_env.close()
    print(json.dumps(snapshot, indent=2))
    return output_dir / "ppo_model.zip"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", choices=sorted(TUNING_EXPERIMENTS), default="7x7_nondyn_deterministic_random")
    parser.add_argument("--timesteps", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--eval-episodes", type=int)
    parser.add_argument("--horizon", type=int, help="Override episode horizon (max_steps).")
    args = parser.parse_args(argv)
    config = merge_config(BASE_CONFIG, TUNING_EXPERIMENTS[args.experiment])
    run(config, args.experiment, args.timesteps, args.seed, args.eval_episodes, args.horizon)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
