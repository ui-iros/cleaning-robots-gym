from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional

from stable_baselines3 import A2C as SB3A2C

from common.sb3_experiments import generate_sb3_plots, run_sb3_experiment

DEFAULT_A2C_OUTPUT_DIR = Path(__file__).resolve().parents[1] / "logs" / "a2c_v2"


@dataclass
class A2CConfig:
    discount_factor: float = 0.95
    gae_lambda: float = 0.95
    policy_learning_rate: float = 3e-4
    value_learning_rate: float = 1e-3
    entropy_coef: float = 0.01
    value_loss_coef: float = 0.5
    rollout_steps: int = 1024
    update_epochs: int = 4
    minibatch_size: int = 256
    hidden_dim: int = 128
    normalize_advantages: bool = True
    gradient_clip_norm: float = 1.0
    reward_clip: Optional[float] = 10.0
    seed: int = 12345


def generate_a2c_plots(results: Dict, output_dir: str | Path = DEFAULT_A2C_OUTPUT_DIR, show: bool = False) -> Path:
    return generate_sb3_plots(results, "A2C", output_dir, "a2c_v2_plots.png", show=show)


def run_a2c_experiment(
    num_episodes: int = 5000,
    steps_per_episode: int = 500,
    eval_episodes: int = 50,
    output_dir: str | Path = DEFAULT_A2C_OUTPUT_DIR,
    show_plot: bool = False,
    config: Optional[A2CConfig] = None,
) -> Dict:
    config = config or A2CConfig()
    return run_sb3_experiment(
        algorithm_name="A2C",
        model_class=SB3A2C,
        config=config,
        model_kwargs={
            "learning_rate": config.policy_learning_rate,
            "n_steps": config.rollout_steps,
            "gamma": config.discount_factor,
            "gae_lambda": config.gae_lambda,
            "ent_coef": config.entropy_coef,
            "vf_coef": config.value_loss_coef,
            "max_grad_norm": config.gradient_clip_norm,
            "normalize_advantage": config.normalize_advantages,
        },
        num_episodes=num_episodes,
        steps_per_episode=steps_per_episode,
        eval_episodes=eval_episodes,
        output_dir=output_dir,
        results_filename="a2c_v2_results.json",
        model_filename="a2c_v2_policy.zip",
        plot_filename="a2c_v2_plots.png",
        show_plot=show_plot,
    )


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train Stable-Baselines3 A2C on CleaningRobots-v0.")
    parser.add_argument("--num_episodes", "--episodes", type=int, default=5000)
    parser.add_argument("--steps_per_episode", type=int, default=500)
    parser.add_argument("--eval_episodes", type=int, default=50)
    parser.add_argument("--output_dir", type=str, default=str(DEFAULT_A2C_OUTPUT_DIR))
    parser.add_argument("--show_plot", action="store_true")
    parser.add_argument("--seed", type=int, default=12345)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    run_a2c_experiment(
        num_episodes=args.num_episodes,
        steps_per_episode=args.steps_per_episode,
        eval_episodes=args.eval_episodes,
        output_dir=args.output_dir,
        show_plot=args.show_plot,
        config=A2CConfig(seed=args.seed),
    )


if __name__ == "__main__":
    main()
