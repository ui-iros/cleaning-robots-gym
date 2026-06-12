from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parent.parent
SUMMARY_FILE = ROOT / "code" / "logs" / "multiseed_v2" / "multiseed_summary.json"
FIGS_DIR = ROOT / "tex" / "figs"


def _load_summary(path: Path) -> dict:
    import json

    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def build_deep_rl_comparison_figure() -> Path:
    FIGS_DIR.mkdir(parents=True, exist_ok=True)

    colors_by_label = {
        "DQN": "#1f77b4",
        "TRPO": "#17becf",
        "PPO": "#9467bd",
        "A2C": "#8c564b",
        "SAC": "#2ca02c",
    }
    summary = _load_summary(SUMMARY_FILE)

    labels = []
    means = []
    stds = []
    runtimes = []
    eval_counts = []
    colors = []

    for label, color in colors_by_label.items():
        if label not in summary:
            continue
        result = summary[label]
        labels.append(label)
        means.append(float(result["test_mean_across_seeds"]))
        stds.append(float(result["test_std_across_seeds"]))
        runtimes.append(float(result["runtime_total_mean_seconds"]))
        eval_counts.append(int(result["num_seeds"]))
        colors.append(color)

    if not labels:
        raise FileNotFoundError(f"No multi-seed summary data found in {SUMMARY_FILE}")

    x = np.arange(len(labels))
    fig, axes = plt.subplots(1, 2, figsize=(13.8, 5.4))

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

    reward_top = max(mean + std for mean, std in zip(means, stds))
    reward_bottom = min(mean - std for mean, std in zip(means, stds))
    reward_span = max(reward_top - reward_bottom, 1.0)
    ax.set_ylim(min(0.0, reward_bottom - reward_span * 0.10), reward_top + reward_span * 0.28)

    for idx, (mean, std, count) in enumerate(zip(means, stds, eval_counts)):
        ax.text(
            idx,
            mean + std + reward_span * 0.035,
            f"{mean:.1f}\n±{std:.1f}\n(seeds={count})",
            ha="center",
            va="bottom",
            fontsize=7.5,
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

    runtime_top = max(runtimes)
    ax.set_ylim(0.0, runtime_top * 1.14)

    for idx, runtime in enumerate(runtimes):
        ax.text(
            idx,
            runtime + runtime_top * 0.025,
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
