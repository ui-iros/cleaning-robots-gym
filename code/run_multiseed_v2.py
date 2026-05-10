from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Iterable, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from deep_policy_gradient import (
    DeepPolicyGradientConfig,
    run_deep_policy_gradient_experiment,
)
from a2c import A2CConfig, run_a2c_experiment
from dqn import DQNConfig, run_dqn_experiment
from ppo import PPOConfig, run_ppo_experiment
from trpo import TRPOConfig, run_trpo_experiment


DEFAULT_MULTI_SEED_DIR = Path(__file__).resolve().parent / "logs" / "multiseed_v2"


def _seed_dir(base_dir: Path, run_name: str, seed: int) -> Path:
    return base_dir / run_name / f"seed_{seed}"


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

    ax = axes[0]
    ax.bar(labels, mean_rewards, yerr=std_rewards, capsize=5)
    ax.set_title("Mean Test Reward Across Seeds")
    ax.set_ylabel("Reward")
    ax.grid(True, axis="y", alpha=0.3)
    ax.tick_params(axis="x", rotation=20)

    ax = axes[1]
    ax.bar(labels, mean_runtimes, yerr=std_runtimes, capsize=5)
    ax.set_title("Mean Total Runtime Across Seeds")
    ax.set_ylabel("Seconds")
    ax.grid(True, axis="y", alpha=0.3)
    ax.tick_params(axis="x", rotation=20)

    plt.tight_layout()
    plot_path = output_dir / "multiseed_summary.png"
    plt.savefig(plot_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return plot_path


def run_multiseed_experiment(
    seeds: Iterable[int],
    num_episodes: int = 5000,
    steps_per_episode: int = 500,
    eval_episodes: int = 50,
    output_dir: str | Path = DEFAULT_MULTI_SEED_DIR,
) -> Dict[str, Dict]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    seeds = [int(seed) for seed in seeds]
    summary: Dict[str, Dict] = {}

    dqn_runs: List[Dict] = []
    for seed in seeds:
        run_output_dir = _seed_dir(output_dir, "dqn", seed)
        results = run_dqn_experiment(
            num_episodes=num_episodes,
            steps_per_episode=steps_per_episode,
            eval_episodes=eval_episodes,
            output_dir=run_output_dir,
            show_plot=False,
            config=DQNConfig(seed=seed),
        )
        dqn_data = results["DQN"]
        dqn_runs.append(
            {
                "seed": seed,
                "output_dir": str(run_output_dir),
                "test_mean": float(dqn_data["test_mean"]),
                "test_std": float(dqn_data["test_std"]),
                "runtime_total_seconds": float(dqn_data["runtime_seconds"]["total"]),
            }
        )
    summary["DQN"] = _aggregate_run_summaries(dqn_runs)

    deep_pg_runs: List[Dict] = []
    for seed in seeds:
        run_output_dir = _seed_dir(output_dir, "deep_pg_baseline", seed)
        results = run_deep_policy_gradient_experiment(
            num_episodes=num_episodes,
            steps_per_episode=steps_per_episode,
            eval_episodes=eval_episodes,
            output_dir=run_output_dir,
            show_plot=False,
            config=DeepPolicyGradientConfig(seed=seed, use_baseline=True),
        )
        pg_data = results["Deep Policy Gradient"]
        deep_pg_runs.append(
            {
                "seed": seed,
                "output_dir": str(run_output_dir),
                "test_mean": float(pg_data["test_mean"]),
                "test_std": float(pg_data["test_std"]),
                "runtime_total_seconds": float(pg_data["runtime_seconds"]["total"]),
            }
        )
    summary["REINFORCE with baseline"] = _aggregate_run_summaries(deep_pg_runs)

    deep_pg_no_baseline_runs: List[Dict] = []
    for seed in seeds:
        run_output_dir = _seed_dir(output_dir, "deep_pg_no_baseline", seed)
        results = run_deep_policy_gradient_experiment(
            num_episodes=num_episodes,
            steps_per_episode=steps_per_episode,
            eval_episodes=eval_episodes,
            output_dir=run_output_dir,
            show_plot=False,
            config=DeepPolicyGradientConfig(seed=seed, use_baseline=False),
        )
        pg_data = results["Deep Policy Gradient"]
        deep_pg_no_baseline_runs.append(
            {
                "seed": seed,
                "output_dir": str(run_output_dir),
                "test_mean": float(pg_data["test_mean"]),
                "test_std": float(pg_data["test_std"]),
                "runtime_total_seconds": float(pg_data["runtime_seconds"]["total"]),
            }
        )
    summary["REINFORCE without baseline"] = _aggregate_run_summaries(deep_pg_no_baseline_runs)

    trpo_runs: List[Dict] = []
    for seed in seeds:
        run_output_dir = _seed_dir(output_dir, "trpo", seed)
        results = run_trpo_experiment(
            num_episodes=num_episodes,
            steps_per_episode=steps_per_episode,
            eval_episodes=eval_episodes,
            output_dir=run_output_dir,
            show_plot=False,
            config=TRPOConfig(seed=seed),
        )
        trpo_data = results["TRPO"]
        trpo_runs.append(
            {
                "seed": seed,
                "output_dir": str(run_output_dir),
                "test_mean": float(trpo_data["test_mean"]),
                "test_std": float(trpo_data["test_std"]),
                "runtime_total_seconds": float(trpo_data["runtime_seconds"]["total"]),
            }
        )
    summary["TRPO"] = _aggregate_run_summaries(trpo_runs)

    ppo_runs: List[Dict] = []
    for seed in seeds:
        run_output_dir = _seed_dir(output_dir, "ppo", seed)
        results = run_ppo_experiment(
            num_episodes=num_episodes,
            steps_per_episode=steps_per_episode,
            eval_episodes=eval_episodes,
            output_dir=run_output_dir,
            show_plot=False,
            config=PPOConfig(seed=seed),
        )
        ppo_data = results["PPO"]
        ppo_runs.append(
            {
                "seed": seed,
                "output_dir": str(run_output_dir),
                "test_mean": float(ppo_data["test_mean"]),
                "test_std": float(ppo_data["test_std"]),
                "runtime_total_seconds": float(ppo_data["runtime_seconds"]["total"]),
            }
        )
    summary["PPO"] = _aggregate_run_summaries(ppo_runs)

    a2c_runs: List[Dict] = []
    for seed in seeds:
        run_output_dir = _seed_dir(output_dir, "a2c", seed)
        results = run_a2c_experiment(
            num_episodes=num_episodes,
            steps_per_episode=steps_per_episode,
            eval_episodes=eval_episodes,
            output_dir=run_output_dir,
            show_plot=False,
            config=A2CConfig(seed=seed),
        )
        a2c_data = results["A2C"]
        a2c_runs.append(
            {
                "seed": seed,
                "output_dir": str(run_output_dir),
                "test_mean": float(a2c_data["test_mean"]),
                "test_std": float(a2c_data["test_std"]),
                "runtime_total_seconds": float(a2c_data["runtime_seconds"]["total"]),
            }
        )
    summary["A2C"] = _aggregate_run_summaries(a2c_runs)

    summary_file = output_dir / "multiseed_summary.json"
    with open(summary_file, "w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2)

    plot_file = _plot_multiseed_summary(summary, output_dir)

    print(f"[OK] Saved multi-seed summary to {summary_file}")
    print(f"[OK] Saved multi-seed plot to {plot_file}")
    return summary


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run multi-seed deep RL experiments on VacuumCleaner-v2."
    )
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=[12345, 12346, 12347],
        help="List of random seeds to run.",
    )
    parser.add_argument("--num_episodes", type=int, default=5000)
    parser.add_argument("--steps_per_episode", type=int, default=500)
    parser.add_argument("--eval_episodes", type=int, default=50)
    parser.add_argument("--output_dir", type=str, default=str(DEFAULT_MULTI_SEED_DIR))
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    run_multiseed_experiment(
        seeds=args.seeds,
        num_episodes=args.num_episodes,
        steps_per_episode=args.steps_per_episode,
        eval_episodes=args.eval_episodes,
        output_dir=args.output_dir,
    )


if __name__ == "__main__":
    main()
