"""Shared training metrics and plotting helpers for experiments."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from stable_baselines3.common.callbacks import BaseCallback


class EpisodeMetricsCallback(BaseCallback):
    """Collect Monitor episode reward/length without affecting training."""

    def __init__(self):
        super().__init__()
        self.rewards: list[float] = []
        self.lengths: list[int] = []
        self.timesteps: list[int] = []

    def _on_step(self) -> bool:
        for info in self.locals.get("infos", []):
            episode = info.get("episode")
            if episode is not None:
                self.rewards.append(float(episode["r"]))
                self.lengths.append(int(episode["l"]))
                self.timesteps.append(int(self.num_timesteps))
        return True

    def history(self) -> dict:
        return {
            "episode": list(range(1, len(self.rewards) + 1)),
            "timesteps": self.timesteps,
            "reward": self.rewards,
            "length": self.lengths,
        }


def save_training_history(callback: EpisodeMetricsCallback, path: Path) -> None:
    path.write_text(json.dumps(callback.history(), indent=2), encoding="utf-8")


def save_training_plot(history: dict, evaluation: dict, path: Path) -> None:
    """Save a compact, presentation-ready training/evaluation figure."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rewards = np.asarray(history.get("reward", []), dtype=float)
    lengths = np.asarray(history.get("length", []), dtype=float)
    episodes = np.asarray(history.get("episode", []), dtype=float)

    def moving_average(values, window=50):
        if len(values) == 0:
            return values
        window = min(window, len(values))
        return np.convolve(values, np.ones(window) / window, mode="valid")

    fig, axes = plt.subplots(2, 3, figsize=(16, 8.5), constrained_layout=True)
    ax = axes[0, 0]
    if len(rewards):
        ax.plot(episodes, rewards, alpha=0.22, label="episode reward")
        avg = moving_average(rewards)
        ax.plot(episodes[len(episodes) - len(avg):], avg, linewidth=2, label="moving avg (50)")
    ax.set_title("Training reward")
    ax.set_xlabel("Episode")
    ax.set_ylabel("Clipped return")
    ax.legend(loc="best")
    ax.grid(alpha=0.25)

    ax = axes[0, 1]
    if len(lengths):
        ax.plot(episodes, lengths, alpha=0.25, label="episode length")
        avg = moving_average(lengths)
        ax.plot(episodes[len(episodes) - len(avg):], avg, linewidth=2, label="moving avg (50)")
    ax.set_title("Episode length")
    ax.set_xlabel("Episode")
    ax.set_ylabel("Steps")
    ax.legend(loc="best")
    ax.grid(alpha=0.25)

    sizes = list(evaluation.keys())
    ratios = [evaluation[size]["mean_clean_cell_ratio"] for size in sizes]
    success = [100 * evaluation[size]["success_rate"] for size in sizes]
    xlabels = [f"{size}x{size}" for size in sizes]

    ax = axes[1, 0]
    ax.bar(xlabels, ratios, color="#4c78a8")
    ax.set_title("Evaluation: clean-cell ratio")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Ratio")
    ax.grid(axis="y", alpha=0.25)

    ax = axes[1, 1]
    ax.bar(xlabels, success, color="#59a14f")
    ax.set_title("Evaluation: success rate")
    ax.set_ylim(0, 105)
    ax.set_ylabel("Percent")
    ax.grid(axis="y", alpha=0.25)

    final_dirt = [evaluation[size].get("mean_final_dirt", np.nan) for size in sizes]
    ax = axes[0, 2]
    ax.bar(xlabels, final_dirt, color="#e15759")
    ax.set_title("Evaluation: dirt remaining")
    ax.set_ylabel("Mean dirt units")
    ax.grid(axis="y", alpha=0.25)

    relocations = [evaluation[size].get("mean_relocations", np.nan) for size in sizes]
    ax = axes[1, 2]
    ax.bar(xlabels, relocations, color="#f28e2b")
    ax.set_title("Evaluation: battery depletions")
    ax.set_ylabel("Mean relocations / episode")
    ax.grid(axis="y", alpha=0.25)

    fig.suptitle("Cleaning Robots PPO experiment", fontsize=14)
    fig.savefig(path, dpi=160)
    plt.close(fig)
