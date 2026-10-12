from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


DEFAULT_MULTI_SEED_DIR = Path(__file__).resolve().parents[1] / "logs" / "multiseed_v2"

ALGORITHMS = {
    "DQN": ("dqn", "dqn_v2_results.json", "DQN"),
    "TRPO": ("trpo", "trpo_v2_results.json", "TRPO"),
    "PPO": ("ppo", "ppo_v2_results.json", "PPO"),
    "A2C": ("a2c", "a2c_v2_results.json", "A2C"),
    "SAC": ("sac", "sac_v2_results.json", "SAC"),
}


def _aggregate_run_summaries(run_summaries: List[Dict]) -> Dict:
    test_means = np.asarray([item["test_mean"] for item in run_summaries], dtype=float)
    test_stds = np.asarray([item["test_std"] for item in run_summaries], dtype=float)
    runtimes = np.asarray([item["runtime_total_seconds"] for item in run_summaries], dtype=float)
    return {
        "num_seeds": int(len(run_summaries)),
        "seeds": [int(item["seed"]) for item in run_summaries],
        "test_mean_across_seeds": float(np.mean(test_means)),
        "test_std_across_seeds": float(np.std(test_means)),
        "within_run_test_std_mean": float(np.mean(test_stds)),
        "runtime_total_mean_seconds": float(np.mean(runtimes)),
        "runtime_total_std_seconds": float(np.std(runtimes)),
        "runs": run_summaries,
    }


def _plot_multiseed_summary(summary: Dict[str, Dict], output_dir: Path) -> Path:
    labels = list(summary.keys())
    mean_rewards = [summary[label]["test_mean_across_seeds"] for label in labels]
    std_rewards = [summary[label]["test_std_across_seeds"] for label in labels]
    mean_runtimes = [summary[label]["runtime_total_mean_seconds"] for label in labels]
    std_runtimes = [summary[label]["runtime_total_std_seconds"] for label in labels]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    axes[0].bar(labels, mean_rewards, yerr=std_rewards, capsize=5)
    axes[0].set_title("Mean Test Reward Across Seeds")
    axes[0].set_ylabel("Reward")
    axes[0].grid(True, axis="y", alpha=0.3)
    axes[0].tick_params(axis="x", rotation=20)

    axes[1].bar(labels, mean_runtimes, yerr=std_runtimes, capsize=5)
    axes[1].set_title("Mean Total Runtime Across Seeds")
    axes[1].set_ylabel("Seconds")
    axes[1].grid(True, axis="y", alpha=0.3)
    axes[1].tick_params(axis="x", rotation=20)

    plt.tight_layout()
    plot_path = output_dir / "multiseed_summary.png"
    plt.savefig(plot_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return plot_path


def aggregate_existing_results(output_dir: str | Path = DEFAULT_MULTI_SEED_DIR) -> Dict[str, Dict]:
    output_dir = Path(output_dir)
    summary: Dict[str, Dict] = {}

    for label, (subdir, filename, key) in ALGORITHMS.items():
        run_summaries: List[Dict] = []
        for seed_dir in sorted((output_dir / subdir).glob("seed_*")):
            result_file = seed_dir / filename
            if not result_file.exists():
                continue
            with result_file.open("r", encoding="utf-8") as file:
                data = json.load(file)[key]
            seed = int(seed_dir.name.replace("seed_", ""))
            run_summaries.append(
                {
                    "seed": seed,
                    "output_dir": str(seed_dir),
                    "test_mean": float(data["test_mean"]),
                    "test_std": float(data["test_std"]),
                    "runtime_total_seconds": float(data["runtime_seconds"]["total"]),
                }
            )

        if run_summaries:
            summary[label] = _aggregate_run_summaries(run_summaries)

    if not summary:
        raise FileNotFoundError(f"No seed result files found under {output_dir}")

    summary_file = output_dir / "multiseed_summary.json"
    with summary_file.open("w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2)
    plot_file = _plot_multiseed_summary(summary, output_dir)

    print(f"[OK] Aggregated {sum(item['num_seeds'] for item in summary.values())} runs")
    print(f"[OK] Saved summary to {summary_file}")
    print(f"[OK] Saved plot to {plot_file}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Aggregate existing multi-seed result folders.")
    parser.add_argument("--output_dir", type=str, default=str(DEFAULT_MULTI_SEED_DIR))
    args = parser.parse_args()
    aggregate_existing_results(args.output_dir)


if __name__ == "__main__":
    main()
