from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional

from stable_baselines3 import SAC as SB3SAC

from common.sb3_experiments import generate_sb3_plots, run_sb3_experiment

DEFAULT_SAC_OUTPUT_DIR = Path(__file__).resolve().parents[1] / "logs" / "sac_v2"


@dataclass
class SACConfig:
    discount_factor: float = 0.95
    learning_rate: float = 3e-4
    batch_size: int = 256
    buffer_size: int = 100_000
    learning_starts: int = 1_000
    train_freq: int = 1
    gradient_steps: int = 1
    tau: float = 0.005
    ent_coef: Any = "auto"  # Can be float or "auto"
    target_entropy: Optional[float] = None
    hidden_dim: int = 128
    gradient_clip_norm: float = 1.0
    reward_clip: Optional[float] = 10.0
    seed: int = 12345


def generate_sac_plots(results: Dict, output_dir: str | Path = DEFAULT_SAC_OUTPUT_DIR, show: bool = False) -> Path:
    return generate_sb3_plots(results, "SAC", output_dir, "sac_v2_plots.png", show=show)


def run_sac_experiment(
    num_episodes: int = 5000,
    steps_per_episode: int = 500,
    eval_episodes: int = 50,
    output_dir: str | Path = DEFAULT_SAC_OUTPUT_DIR,
    show_plot: bool = False,
    config: Optional[SACConfig] = None,
) -> Dict:
    config = config or SACConfig()
    return run_sb3_experiment(
        algorithm_name="SAC",
        model_class=SB3SAC,
        config=config,
        model_kwargs={
            "learning_rate": config.learning_rate,
            "buffer_size": config.buffer_size,
            "batch_size": config.batch_size,
            "gamma": config.discount_factor,
            "tau": config.tau,
            "ent_coef": config.ent_coef,
            "train_freq": config.train_freq,
            "gradient_steps": config.gradient_steps,
            "learning_starts": config.learning_starts,
        },
        num_episodes=num_episodes,
        steps_per_episode=steps_per_episode,
        eval_episodes=eval_episodes,
        output_dir=output_dir,
        results_filename="sac_v2_results.json",
        model_filename="sac_v2_policy.zip",
        plot_filename="sac_v2_plots.png",
        show_plot=show_plot,
        continuous_actions=True,
    )


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train Stable-Baselines3 SAC on CleaningRobots-v0.")
    parser.add_argument("--num_episodes", "--episodes", type=int, default=5000)
    parser.add_argument("--steps_per_episode", type=int, default=500)
    parser.add_argument("--eval_episodes", type=int, default=50)
    parser.add_argument("--output_dir", type=str, default=str(DEFAULT_SAC_OUTPUT_DIR))
    parser.add_argument("--show_plot", action="store_true")
    parser.add_argument("--seed", type=int, default=12345)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    run_sac_experiment(
        num_episodes=args.num_episodes,
        steps_per_episode=args.steps_per_episode,
        eval_episodes=args.eval_episodes,
        output_dir=args.output_dir,
        show_plot=args.show_plot,
        config=SACConfig(seed=args.seed),
    )


if __name__ == "__main__":
    main()
