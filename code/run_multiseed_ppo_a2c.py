from __future__ import annotations

import argparse
from pathlib import Path
from typing import Iterable

from a2c import A2CConfig, run_a2c_experiment
from ppo import PPOConfig, run_ppo_experiment


DEFAULT_MULTI_SEED_DIR = Path(__file__).resolve().parent / "logs" / "multiseed_v2"


def _seed_dir(base_dir: Path, run_name: str, seed: int) -> Path:
    return base_dir / run_name / f"seed_{seed}"


def run_multiseed_ppo_a2c(
    seeds: Iterable[int],
    num_episodes: int = 5000,
    steps_per_episode: int = 500,
    eval_episodes: int = 50,
    output_dir: str | Path = DEFAULT_MULTI_SEED_DIR,
) -> None:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    seeds = [int(seed) for seed in seeds]

    for seed in seeds:
        run_output_dir = _seed_dir(output_dir, "ppo", seed)
        run_ppo_experiment(
            num_episodes=num_episodes,
            steps_per_episode=steps_per_episode,
            eval_episodes=eval_episodes,
            output_dir=run_output_dir,
            show_plot=False,
            config=PPOConfig(seed=seed),
        )

    for seed in seeds:
        run_output_dir = _seed_dir(output_dir, "a2c", seed)
        run_a2c_experiment(
            num_episodes=num_episodes,
            steps_per_episode=steps_per_episode,
            eval_episodes=eval_episodes,
            output_dir=run_output_dir,
            show_plot=False,
            config=A2CConfig(seed=seed),
        )


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run multi-seed PPO and A2C experiments on VacuumCleaner-v2."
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
    run_multiseed_ppo_a2c(
        seeds=args.seeds,
        num_episodes=args.num_episodes,
        steps_per_episode=args.steps_per_episode,
        eval_episodes=args.eval_episodes,
        output_dir=args.output_dir,
    )


if __name__ == "__main__":
    main()
