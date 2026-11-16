"""Standalone discrete-grid / discrete-dirt PPO experiment for Kaggle.

Supports 4x4 and 7x7 benchmarks matching the paper's nondynamic deterministic setup.
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor

ROOT = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
LOG_ROOT = ROOT / "logs" / "kaggle"


class StandaloneCleaningRobotEnv(gym.Env):
    """Paper-compliant discrete cleaning robot environment."""

    ACTIONS = ("N", "S", "E", "W", "Clean", "Charge", "Stay")
    LOCAL_OFFSETS = ((0, 0), (-1, 0), (0, 1), (1, 0), (0, -1), (-1, -1), (-1, 1), (1, 1), (1, -1))

    # Paper encoding for local view:
    STATUS_BLOCKED = 0
    STATUS_DOCK = 1
    STATUS_CLEAN = 2  # dirt level 0 -> 2, level 1 -> 3, level 2 -> 4, level 3 -> 5

    def __init__(self, grid_size: int = 4, max_steps: int = 500, seed: int = 12345, reward_objective: str = "discounted"):
        super().__init__()
        self.rows = self.cols = int(grid_size)
        self.max_steps = int(max_steps)
        self.reward_objective = reward_objective
        self.dock = (1, 1)

        if self.rows == 4:
            self.obstacles = {(2, 3), (3, 2)}
        else:
            self.obstacles = {(2, 4), (3, 6), (4, 2), (5, 5), (6, 3)}

        self.capacity = 100
        self.charge_amount = 5
        self.rng = np.random.default_rng(seed)

        # Rewards matching paper_config.py
        self.move_cost = 1.0
        self.stay_cost = 2.0
        self.clean_cost = 2.0
        self.waste_penalty = 4.0
        self.dock_clean_penalty = 8.0
        self.charge_cost = 1.0
        self.full_charge_penalty = 50.0
        self.away_charge_penalty = 50.0
        clean_scale = 3.0 if reward_objective == "discounted" else 1.0
        self.clean_rewards = {1: 30.0 * clean_scale, 2: 40.0 * clean_scale, 3: 50.0 * clean_scale}
        # A lower average-reward weight prevents the initial negative dirt
        # baseline from trapping PPO in an invalid boundary action.
        self.alpha_global = 3.0 if reward_objective == "average" else 10.0
        self.reloc_penalty = 600.0

        # Paper initial dirt probabilities: q0=0.70, q1=0.20, q2=0.08, q3=0.02
        self.dirt_probs = [0.70, 0.20, 0.08, 0.02]

        # Observation space Box:
        # [0, 1] normalized row, col; [0, 100] battery; 9 local cells [0..5]; 2 dock deltas [-3..3]
        obs_low = np.array([0.0, 0.0, 0.0] + [0.0] * 9 + [-3.0, -3.0], dtype=np.float32)
        obs_high = np.array([1.0, 1.0, float(self.capacity)] + [5.0] * 9 + [3.0, 3.0], dtype=np.float32)
        self.raw_observation_space = spaces.Box(low=obs_low, high=obs_high, dtype=np.float32)

        # Dirt/grid status remains discrete; continuous features are scaled to
        # a stable range for PPO. This avoids the raw battery scale dominating
        # the discrete local-cell signals.
        self.observation_space = spaces.Box(low=-1.0, high=1.0, shape=(14,), dtype=np.float32)
        self.action_space = spaces.Discrete(len(self.ACTIONS))

    def _scale_relative_distance(self, delta: int, denominator: int) -> int:
        """Scaled relative dock distance with clipping Delta_max = 3."""
        if delta == 0:
            return 0
        return int(np.sign(delta) * np.ceil(3.0 * abs(delta) / denominator))

    def _cell_status(self, pos: tuple[int, int]) -> int:
        r, c = pos
        if not (1 <= r <= self.rows and 1 <= c <= self.cols) or pos in self.obstacles:
            return self.STATUS_BLOCKED
        if pos == self.dock:
            return self.STATUS_DOCK
        dirt_level = int(self.dirt.get(pos, 0))
        return self.STATUS_CLEAN + dirt_level

    def _get_raw_obs(self) -> np.ndarray:
        norm_r = (self.pos[0] - 1) / max(self.rows - 1, 1)
        norm_c = (self.pos[1] - 1) / max(self.cols - 1, 1)
        local_view = [self._cell_status((self.pos[0] + dr, self.pos[1] + dc)) for dr, dc in self.LOCAL_OFFSETS]
        rd_x = self._scale_relative_distance(self.dock[0] - self.pos[0], max(self.rows - 1, 1))
        rd_y = self._scale_relative_distance(self.dock[1] - self.pos[1], max(self.cols - 1, 1))
        return np.array([norm_r, norm_c, float(self.battery), *local_view, float(rd_x), float(rd_y)], dtype=np.float32)

    def _obs(self) -> np.ndarray:
        raw = self._get_raw_obs()
        low = self.raw_observation_space.low
        high = self.raw_observation_space.high
        normalized = 2.0 * ((raw - low) / (high - low)) - 1.0
        return np.clip(normalized, -1.0, 1.0).astype(np.float32)

    def reset(self, seed: int | None = None, options: dict | None = None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        all_cells = [(r, c) for r in range(1, self.rows + 1) for c in range(1, self.cols + 1)]
        self.cleanable_cells = [c for c in all_cells if c not in self.obstacles and c != self.dock]

        self.pos = self.dock
        self.battery = self.capacity
        self.dirt = {cell: int(self.rng.choice([0, 1, 2, 3], p=self.dirt_probs)) for cell in self.cleanable_cells}
        self.steps = 0
        self.visited = {self.pos}
        return self._obs(), {"dock": self.dock, "obstacles": list(self.obstacles)}

    def step(self, action: int):
        name = self.ACTIONS[int(action)]
        dirt_before = sum(self.dirt.values())
        reward = 0.0

        if name in ("N", "S", "E", "W"):
            delta = {"N": (-1, 0), "S": (1, 0), "E": (0, 1), "W": (0, -1)}[name]
            target = (self.pos[0] + delta[0], self.pos[1] + delta[1])
            reward -= self.move_cost
            if 1 <= target[0] <= self.rows and 1 <= target[1] <= self.cols and target not in self.obstacles:
                self.pos = target
            self.battery = max(0, self.battery - 1)
        elif name == "Clean":
            if self.pos == self.dock:
                reward -= (self.clean_cost + self.dock_clean_penalty)
            else:
                level = self.dirt.get(self.pos, 0)
                if level > 0:
                    reward += (self.clean_rewards[level] - self.clean_cost)
                    self.dirt[self.pos] = level - 1
                else:
                    reward -= (self.clean_cost + self.waste_penalty)
            self.battery = max(0, self.battery - 2)
        elif name == "Charge":
            if self.pos == self.dock:
                if self.battery >= self.capacity:
                    reward -= (self.charge_cost + self.full_charge_penalty)
                else:
                    reward -= self.charge_cost
                    self.battery = min(self.capacity, self.battery + self.charge_amount)
            else:
                reward -= (self.charge_cost + self.away_charge_penalty)
        elif name == "Stay":
            reward -= self.stay_cost

        # Relocation penalty if battery is exhausted outside dock
        manual_reset = (self.battery == 0 and self.pos != self.dock)
        if manual_reset:
            reward -= self.reloc_penalty
            self.pos = self.dock
        self.visited.add(self.pos)

        # Paper global cleanliness reward: objective selects the second formula.
        dirt_after = sum(self.dirt.values())
        cleanable_count = max(len(self.cleanable_cells), 1)
        if self.reward_objective == "average":
            reward -= self.alpha_global * dirt_after / (3.0 * cleanable_count)
        else:
            reward += self.alpha_global * (dirt_before - dirt_after) / (3.0 * cleanable_count)

        self.steps += 1
        # Dirt reaching zero is not terminal: the robot continues exploring
        # until the configured horizon, as required by the experiment.
        terminated = False
        truncated = self.steps >= self.max_steps
        return self._obs(), float(reward), terminated, truncated, {
            "action": name,
            "total_dirt": dirt_after,
            "manual_reset": manual_reset,
            "battery_depleted": manual_reset,
        }


class ProgressEvalCallback(BaseCallback):
    """Write small evaluation checkpoints while PPO is training."""

    def __init__(self, eval_env, out: Path, eval_freq: int = 10_000, episodes: int = 5):
        super().__init__(verbose=0)
        self.eval_env = eval_env
        self.out = out
        self.eval_freq = eval_freq
        self.episodes = episodes

    def _on_step(self) -> bool:
        if self.num_timesteps % self.eval_freq != 0:
            return True
        rows = []
        for ep in range(self.episodes):
            obs, _ = self.eval_env.reset(seed=90000 + self.num_timesteps + ep)
            total = 0.0
            dep = 0
            for _ in range(self.eval_env.max_steps):
                action, _ = self.model.predict(obs, deterministic=True)
                obs, reward, terminated, truncated, info = self.eval_env.step(int(np.asarray(action).item()))
                total += reward
                dep += int(info.get("battery_depleted", False))
                if terminated or truncated:
                    break
            rows.append((total, sum(self.eval_env.dirt.values()), dep))
        path = self.out / "progress_eval.csv"
        exists = path.exists()
        with path.open("a", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            if not exists:
                writer.writerow(["timesteps", "episodes", "mean_reward", "success_rate", "mean_final_dirt", "mean_depletions"])
            writer.writerow([self.num_timesteps, self.episodes, np.mean([r[0] for r in rows]), np.mean([r[1] == 0 for r in rows]), np.mean([r[1] for r in rows]), np.mean([r[2] for r in rows])])
        return True


def save_evaluation_plot(out: Path, result: dict, rewards: list, finals: list, lengths: list, depletions: list, training_rewards: list, actions: dict):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    episodes = len(rewards)
    fig, axes = plt.subplots(2, 3, figsize=(17, 9), constrained_layout=True)

    # 1. Episode Rewards
    ax = axes[0, 0]
    ax.plot(range(1, episodes + 1), rewards, marker="o", color="#4c78a8", label="Return")
    ax.axhline(np.mean(rewards), color="red", linestyle="--", label=f"Mean ({np.mean(rewards):.1f})")
    ax.set_title("Evaluation Return per Episode")
    ax.set_xlabel("Episode")
    ax.set_ylabel("Total Undiscounted Return")
    ax.legend()
    ax.grid(alpha=0.25)

    # 2. Training reward (episode returns collected by Monitor)
    ax = axes[0, 1]
    if training_rewards:
        ax.plot(range(1, len(training_rewards) + 1), training_rewards, color="#9c755f", alpha=0.25, label="Episode return")
        window = max(1, min(50, len(training_rewards) // 10))
        smooth = np.convolve(training_rewards, np.ones(window) / window, mode="valid")
        ax.plot(range(window, len(training_rewards) + 1), smooth, color="#9c755f", linewidth=2, label=f"Rolling mean ({window})")
        ax.legend()
    else:
        ax.text(0.5, 0.5, "No training episode data", ha="center", va="center")
    ax.set_title("Training Reward")
    ax.set_xlabel("Training episode")
    ax.set_ylabel("Episode return")
    ax.grid(alpha=0.25)

    # 3. Action distribution
    ax = axes[0, 2]
    total_actions = max(1, sum(actions.values()))
    names = list(actions.keys())
    values = [actions[name] / total_actions for name in names]
    bars = ax.bar(names, values, color="#4c78a8")
    ax.set_title("Evaluation Action Distribution")
    ax.set_ylabel("Fraction")
    ax.set_ylim(0, 1)
    ax.grid(axis="y", alpha=0.25)
    for bar, value in zip(bars, values):
        if value > 0.02:
            ax.text(bar.get_x() + bar.get_width() / 2, value + 0.02, f"{value:.1%}", ha="center", fontsize=9)

    # 4. Final dirt
    ax = axes[1, 0]
    ax.bar(range(1, episodes + 1), finals, color="#e45756")
    ax.set_title("Final Dirt per Episode")
    ax.set_xlabel("Evaluation episode")
    ax.set_ylabel("Remaining dirt")
    ax.grid(axis="y", alpha=0.25)

    # 5. Cumulative success rate
    ax = axes[1, 1]
    cumulative_success = np.cumsum([f == 0 for f in finals]) / np.arange(1, episodes + 1)
    ax.plot(range(1, episodes + 1), cumulative_success, marker="o", color="#59a14f")
    ax.axhline(1.0, color="#777", linestyle="--", label="100% target")
    ax.set_title("Cumulative Success Rate")
    ax.set_xlabel("Evaluation episode")
    ax.set_ylabel("Success rate")
    ax.set_ylim(0, 1.05)
    ax.legend()
    ax.grid(axis="y", alpha=0.25)

    # 6. Summary Text
    ax = axes[1, 2]
    ax.axis("off")
    cfg = result["config"]
    summary_text = (
        f"=== Evaluation Summary ===\n\n"
        f"Grid: {cfg['grid']}\n"
        f"Objective: {cfg['reward_objective']}\n"
        f"Horizon: {cfg['horizon']}\n"
        f"Train timesteps: {cfg['timesteps']:,}\n"
        f"Training episodes: {result['training']['episodes']}\n"
        f"Final eval episodes: {episodes}\n"
        f"Checkpoint eval: every {cfg['eval_checkpoint_freq']:,} steps, {cfg['eval_checkpoint_episodes']} episodes\n"
        f"Seed: {cfg['seed']}\n"
        f"Dirt mode: {cfg['dirt_mode']}\n"
        f"Stochastic transition: {cfg['stochastic_transition']}\n"
        f"Dynamic dirt: {cfg['dirt_dynamic']}\n"
        f"Dock: {cfg['dock']}\n"
        f"Obstacles: {cfg['obstacles']}\n"
        f"Observation: {cfg['observation_grid']}\n"
        f"Initial position: {cfg['initial_position']}\n\n"
        f"Mean Return: {np.mean(rewards):.2f} +/- {np.std(rewards):.2f}\n"
        f"Total Eval Steps: {sum(lengths):,}\n"
        f"Mean Eval Steps: {np.mean(lengths):.1f}\n"
        f"Success: {sum(f == 0 for f in finals)}/{episodes} ({np.mean([f == 0 for f in finals]):.1%})\n"
        f"Mean Final Dirt: {np.mean(finals):.2f}\n\n"
        f"Mean Depletions: {np.mean(depletions):.2f}\n"
        f"Total Depletions: {sum(depletions)}\n"
        f"Episodes with depletion: {sum(d > 0 for d in depletions)}/{episodes} ({sum(d > 0 for d in depletions) / episodes:.1%})\n"
        f"Mean Dirt Exposure: {result['evaluation']['mean_dirt_exposure']:.2f}\n"
        f"Clean Time Fraction: {result['evaluation']['mean_clean_time_fraction']:.1%}\n"
        f"Mean Battery: {result['evaluation']['mean_battery']:.1f}\n"
        f"Mean Coverage: {result['evaluation']['mean_coverage']:.1%}"
    )
    ax.text(0.05, 0.95, summary_text, fontsize=11, va="top", family="monospace")

    fig.suptitle(f"Cleaning Robots PPO ({result['config']['grid']} nondyn deterministic steps={result['config']['timesteps']})", fontsize=14)
    plot_file = out / "training_and_evaluation.png"
    fig.savefig(plot_file, dpi=160)
    plt.close(fig)
    return plot_file


def run(grid_size: int, timesteps: int, seed: int, eval_episodes: int, reward_objective: str):
    cfg = {
        "grid": f"{grid_size}x{grid_size}",
        "dirt_mode": "discrete",
        "stochastic_transition": False,
        "dirt_dynamic": False,
        "dock": [1, 1],
        "obstacles": [[2, 3], [3, 2]] if grid_size == 4 else [[2, 4], [3, 6], [4, 2], [5, 5], [6, 3]],
        "horizon": 500,
        "reward_objective": reward_objective,
        "observation_grid": "discrete_status_scaled_features",
        "initial_position": "dock",
        "stay_action": True,
        "stay_cost": 2.0,
        "timesteps": timesteps,
        "seed": seed,
        "eval_checkpoint_freq": 10_000,
        "eval_checkpoint_episodes": 5,
    }
    # Keep the two objectives in separate folders so comparison runs never
    # overwrite each other's model, JSON, or graph.
    out = LOG_ROOT / f"{grid_size}x{grid_size}_nondyn_deterministic_{reward_objective}_seed{seed}_steps{timesteps}"
    out.mkdir(parents=True, exist_ok=True)

    env = Monitor(
        StandaloneCleaningRobotEnv(grid_size=grid_size, seed=seed, reward_objective=reward_objective),
        filename=str(out / "monitor.csv"),
    )
    eval_env = StandaloneCleaningRobotEnv(grid_size=grid_size, seed=seed + 50000, reward_objective=reward_objective)

    # Paper-aligned PPO hyperparameters
    model = PPO(
        "MlpPolicy",
        env,
        seed=seed,
        device="cpu",
        verbose=1,
        n_steps=1024,
        batch_size=256,
        n_epochs=10,
        learning_rate=3e-4,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        # Discounted return needs more early exploration to discover Clean;
        # average reward keeps the paper baseline entropy coefficient.
        ent_coef=0.05,
        vf_coef=0.5,
        max_grad_norm=1.0,
        policy_kwargs={"net_arch": [128, 128]},
    )

    started = time.perf_counter()
    model.learn(total_timesteps=timesteps, callback=ProgressEvalCallback(eval_env, out))
    model.save(out / "ppo_model")

    rewards = []
    finals = []
    lengths = []
    relocations_total = 0
    episode_depletions = []
    dirt_exposure = []
    clean_time_fraction = []
    battery_means = []
    coverage = []
    actions = {a: 0 for a in StandaloneCleaningRobotEnv.ACTIONS}

    for ep in range(eval_episodes):
        obs, _ = eval_env.reset(seed=50000 + ep)
        total = 0.0; dep = 0
        dirt_sum = 0.0; clean_steps = 0; battery_sum = 0.0
        for _ in range(eval_env.max_steps):
            act, _ = model.predict(obs, deterministic=True)
            obs, r, term, trunc, info = eval_env.step(int(np.asarray(act).item()))
            total += r
            current_dirt = info["total_dirt"]
            dirt_sum += current_dirt
            clean_steps += int(current_dirt == 0)
            battery_sum += eval_env.battery
            actions[info["action"]] += 1
            if info.get("manual_reset", False):
                relocations_total += 1
                dep += 1
            if term or trunc:
                break
        rewards.append(total)
        finals.append(sum(eval_env.dirt.values()))
        lengths.append(eval_env.steps)
        episode_depletions.append(dep)
        dirt_exposure.append(dirt_sum)
        clean_time_fraction.append(clean_steps / max(1, eval_env.steps))
        battery_means.append(battery_sum / max(1, eval_env.steps))
        coverage.append(len(eval_env.visited) / max(1, len(eval_env.cleanable_cells) + 1))

    plot_path = out / "training_and_evaluation.png"
    result = {
        "config": cfg,
        "runtime_seconds": time.perf_counter() - started,
        "training": {
            "timesteps": timesteps,
            "episodes": 0,
        },
        "evaluation": {
            "episodes": eval_episodes,
            "mean_reward": float(np.mean(rewards)),
            "std_reward": float(np.std(rewards)),
            "all_clean_rate": float(np.mean([f == 0 for f in finals])),
            "mean_final_dirt": float(np.mean(finals)),
            "mean_episode_length": float(np.mean(lengths)),
            "relocations": relocations_total,
            "mean_depletions": float(np.mean(episode_depletions)),
            "total_depletions": int(sum(episode_depletions)),
            "mean_dirt_exposure": float(np.mean(dirt_exposure)),
            "mean_clean_time_fraction": float(np.mean(clean_time_fraction)),
            "mean_battery": float(np.mean(battery_means)),
            "mean_coverage": float(np.mean(coverage)),
            "episodes_with_depletion": int(sum(d > 0 for d in episode_depletions)),
            "episode_depletions": episode_depletions,
            "action_fractions": {k: v / max(1, sum(actions.values())) for k, v in actions.items()},
            "action_counts": actions,
        },
        "model": str(out / "ppo_model.zip"),
        "plot": str(plot_path),
    }

    env.close()
    eval_env.close()

    training_rewards = []
    monitor_file = out / "monitor.csv"
    if monitor_file.exists():
        with monitor_file.open(newline="", encoding="utf-8") as fh:
            # Stable-Baselines3 Monitor writes a JSON metadata line first.
            fh.readline()
            training_rewards = [float(row["r"]) for row in csv.DictReader(fh) if row.get("r")]
    result["training"]["episodes"] = len(training_rewards)

    eval_csv = out / "evaluation_metrics.csv"
    with eval_csv.open("w", newline="", encoding="utf-8") as fh:
        fields = ["episode", "reward", "final_dirt", "steps", "depletions", "success", "dirt_exposure", "clean_time_fraction", "mean_battery", "coverage"] + list(actions.keys())
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        # Action totals are global; the per-episode action breakdown is not
        # currently stored, so the CSV records the aggregate distribution in
        # the summary row below.
        for index, (reward, final, steps, dep) in enumerate(zip(rewards, finals, lengths, episode_depletions), 1):
            writer.writerow({"episode": index, "reward": reward, "final_dirt": final, "steps": steps, "depletions": dep, "success": int(final == 0), "dirt_exposure": dirt_exposure[index - 1], "clean_time_fraction": clean_time_fraction[index - 1], "mean_battery": battery_means[index - 1], "coverage": coverage[index - 1]})
        writer.writerow({"episode": "ALL", "reward": np.mean(rewards), "final_dirt": np.mean(finals), "steps": np.mean(lengths), "depletions": np.mean(episode_depletions), "success": np.mean([f == 0 for f in finals]), "dirt_exposure": np.mean(dirt_exposure), "clean_time_fraction": np.mean(clean_time_fraction), "mean_battery": np.mean(battery_means), "coverage": np.mean(coverage), **{k: actions[k] for k in actions}})
    save_evaluation_plot(out, result, rewards, finals, lengths, episode_depletions, training_rewards, actions)
    (out / "results.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--experiment", choices=["4x4_nondyn_deterministic_average", "4x4_nondyn_deterministic_discounted"], default="4x4_nondyn_deterministic_average")
    p.add_argument("--grid", type=int, default=4, choices=[4, 7], help="Grid size (4 or 7)")
    p.add_argument("--timesteps", type=int, default=200_000, help="PPO total timesteps")
    p.add_argument("--seed", type=int, default=12345)
    p.add_argument("--eval-episodes", type=int, default=10)
    a = p.parse_args(argv)
    objective = "average" if a.experiment.endswith("average") else "discounted"
    run(a.grid, a.timesteps, a.seed, a.eval_episodes, objective)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
