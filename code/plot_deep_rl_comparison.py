import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parent.parent
LOGS_DIR = ROOT / "code" / "logs"
FIGS_DIR = ROOT / "tex" / "figs"


def _load_result(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as handle:
        data = json.load(handle)
    return next(iter(data.values()))


def build_deep_rl_comparison_figure() -> Path:
    FIGS_DIR.mkdir(parents=True, exist_ok=True)

    specs = [
        (
            "DQN",
            LOGS_DIR / "dqn_v2" / "dqn_v2_results.json",
            "#1f77b4",
        ),
        (
            "REINFORCE\n+ baseline",
            LOGS_DIR / "deep_pg_v2" / "deep_pg_v2_results.json",
            "#2ca02c",
        ),
        (
            "REINFORCE\nno baseline",
            LOGS_DIR / "deep_pg_no_baseline_v2" / "deep_pg_no_baseline_v2_results.json",
            "#d62728",
        ),
        (
            "TRPO",
            LOGS_DIR / "trpo_v2" / "trpo_v2_results.json",
            "#ff7f0e",
        ),
        (
            "PPO",
            LOGS_DIR / "ppo_v2" / "ppo_v2_results.json",
            "#9467bd",
        ),
        (
            "A2C",
            LOGS_DIR / "a2c_v2" / "a2c_v2_results.json",
            "#8c564b",
        ),
    ]

    labels = []
    means = []
    stds = []
    runtimes = []
    eval_counts = []
    colors = []

    for label, path, color in specs:
        result = _load_result(path)
        labels.append(label)
        means.append(float(result["test_mean"]))
        stds.append(float(result["test_std"]))
        runtimes.append(float(result["runtime_seconds"]["total"]))
        eval_counts.append(len(result.get("test_rewards", [])))
        colors.append(color)

    x = np.arange(len(labels))
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))

    ax = axes[0]
    ax.bar(
        x,
        means,
        yerr=stds,
        capsize=8,
        color=colors,
        edgecolor="black",
        alpha=0.85,
    )
    ax.set_title("Test Reward Comparison on VacuumCleaner-v2", fontsize=12, fontweight="bold")
    ax.set_ylabel("Mean test reward", fontsize=10)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.grid(True, axis="y", alpha=0.3)

    for idx, (mean, std, count) in enumerate(zip(means, stds, eval_counts)):
        ax.text(
            idx,
            mean + std + 20,
            f"{mean:.1f}\n±{std:.1f}\n(n={count})",
            ha="center",
            va="bottom",
            fontsize=8,
        )

    ax = axes[1]
    ax.bar(
        x,
        runtimes,
        color=colors,
        edgecolor="black",
        alpha=0.85,
    )
    ax.set_title("Runtime Comparison on VacuumCleaner-v2", fontsize=12, fontweight="bold")
    ax.set_ylabel("Total runtime (s)", fontsize=10)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.grid(True, axis="y", alpha=0.3)

    for idx, runtime in enumerate(runtimes):
        ax.text(
            idx,
            runtime + max(runtimes) * 0.025,
            f"{runtime:.1f}",
            ha="center",
            va="bottom",
            fontsize=8,
        )

    fig.suptitle("Deep RL Comparison Summary", fontsize=14, fontweight="bold")
    plt.tight_layout()

    output_path = FIGS_DIR / "deep_rl_v2_comparison.png"
    plt.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return output_path


if __name__ == "__main__":
    path = build_deep_rl_comparison_figure()
    print(path)
