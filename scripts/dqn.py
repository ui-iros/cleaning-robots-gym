from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional

from stable_baselines3 import DQN as SB3DQN

from common.sb3_experiments import generate_sb3_plots, run_sb3_experiment

DEFAULT_DQN_OUTPUT_DIR = Path(__file__).resolve().parents[1] / "logs" / "dqn_v2"


@dataclass
class DQNConfig:
    discount_factor: float = 0.95
    learning_rate: float = 1e-4
    batch_size: int = 128
    replay_memory_capacity: int = 100_000
    hidden_dim: int = 128
    epsilon_start: float = 1.00
    epsilon_end: float = 0.05
    epsilon_decay: int = 15_000
    tau: float = 0.005
    gradient_clip_value: float = 100.0
    seed: int = 12345
    reward_clip: Optional[float] = 10.0


def generate_dqn_plots(results: Dict, output_dir: str | Path = DEFAULT_DQN_OUTPUT_DIR, show: bool = False) -> Path:
    return generate_sb3_plots(results, "DQN", output_dir, "dqn_v2_plots.png", show=show)


def run_dqn_experiment(
    num_episodes: int = 5000,
    steps_per_episode: int = 500,
    eval_episodes: int = 50,
    output_dir: str | Path = DEFAULT_DQN_OUTPUT_DIR,
    show_plot: bool = False,
    config: Optional[DQNConfig] = None,
) -> Dict:
    config = config or DQNConfig()
    total_timesteps = max(1, num_episodes * steps_per_episode)
    exploration_fraction = min(1.0, max(0.0, config.epsilon_decay / float(total_timesteps)))
    return run_sb3_experiment(
        algorithm_name="DQN",
        model_class=SB3DQN,
        config=config,
        model_kwargs={
            "learning_rate": config.learning_rate,
            "buffer_size": config.replay_memory_capacity,
            "batch_size": config.batch_size,
            "gamma": config.discount_factor,
            "tau": config.tau,
            "exploration_initial_eps": config.epsilon_start,
            "exploration_final_eps": config.epsilon_end,
            "exploration_fraction": exploration_fraction,
            "max_grad_norm": config.gradient_clip_value,
        },
        num_episodes=num_episodes,
        steps_per_episode=steps_per_episode,
        eval_episodes=eval_episodes,
        output_dir=output_dir,
        results_filename="dqn_v2_results.json",
        model_filename="dqn_v2_policy.zip",
        plot_filename="dqn_v2_plots.png",
        show_plot=show_plot,
    )


if __name__ == "__main__":
    run_dqn_experiment()
