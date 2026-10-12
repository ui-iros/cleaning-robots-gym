from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional

from sb3_contrib import TRPO as SB3TRPO

from common.sb3_experiments import generate_sb3_plots, run_sb3_experiment

DEFAULT_TRPO_OUTPUT_DIR = Path(__file__).resolve().parents[1] / "logs" / "trpo_v2"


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


def generate_trpo_plots(results: Dict, output_dir: str | Path = DEFAULT_TRPO_OUTPUT_DIR, show: bool = False) -> Path:
    return generate_sb3_plots(results, "TRPO", output_dir, "trpo_v2_plots.png", show=show)


def run_trpo_experiment(
    num_episodes: int = 5000,
    steps_per_episode: int = 500,
    eval_episodes: int = 50,
    output_dir: str | Path = DEFAULT_TRPO_OUTPUT_DIR,
    show_plot: bool = False,
    config: Optional[TRPOConfig] = None,
) -> Dict:
    config = config or TRPOConfig()
    return run_sb3_experiment(
        algorithm_name="TRPO",
        model_class=SB3TRPO,
        config=config,
        model_kwargs={
            "learning_rate": config.value_learning_rate,
            "n_steps": config.rollout_steps,
            "batch_size": config.value_batch_size,
            "gamma": config.discount_factor,
            "gae_lambda": config.gae_lambda,
            "cg_max_steps": config.cg_iterations,
            "cg_damping": config.cg_damping,
            "line_search_max_iter": config.line_search_backtracks,
            "line_search_shrinking_factor": config.line_search_coeff,
            "n_critic_updates": config.value_epochs,
            "target_kl": config.max_kl,
            "normalize_advantage": config.normalize_advantages,
        },
        num_episodes=num_episodes,
        steps_per_episode=steps_per_episode,
        eval_episodes=eval_episodes,
        output_dir=output_dir,
        results_filename="trpo_v2_results.json",
        model_filename="trpo_v2_policy.zip",
        plot_filename="trpo_v2_plots.png",
        show_plot=show_plot,
        implementation_label="sb3_contrib",
    )


if __name__ == "__main__":
    run_trpo_experiment()
