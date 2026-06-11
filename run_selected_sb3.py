from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Callable, Dict, Iterable, List

SCRIPT_DIR = Path(__file__).resolve().parent
CODE_DIR = SCRIPT_DIR / "code"
sys.path.insert(0, str(CODE_DIR))

from a2c import A2CConfig, run_a2c_experiment
from dqn import DQNConfig, run_dqn_experiment
from ppo import PPOConfig, run_ppo_experiment
from sac import SACConfig, run_sac_experiment
from trpo import TRPOConfig, run_trpo_experiment


DEFAULT_OUTPUT_DIR = CODE_DIR / "logs" / "multiseed_v2"


def _seed_dir(base_dir: Path, run_name: str, seed: int) -> Path:
    return base_dir / run_name / f"seed_{seed}"


def _run_dqn(seed: int, output_dir: Path, num_episodes: int, steps_per_episode: int, eval_episodes: int) -> None:
    run_dqn_experiment(
        num_episodes=num_episodes,
        steps_per_episode=steps_per_episode,
        eval_episodes=eval_episodes,
        output_dir=output_dir,
        show_plot=False,
        config=DQNConfig(seed=seed),
    )


def _run_trpo(seed: int, output_dir: Path, num_episodes: int, steps_per_episode: int, eval_episodes: int) -> None:
    run_trpo_experiment(
        num_episodes=num_episodes,
        steps_per_episode=steps_per_episode,
        eval_episodes=eval_episodes,
        output_dir=output_dir,
        show_plot=False,
        config=TRPOConfig(seed=seed),
    )


def _run_ppo(seed: int, output_dir: Path, num_episodes: int, steps_per_episode: int, eval_episodes: int) -> None:
    run_ppo_experiment(
        num_episodes=num_episodes,
        steps_per_episode=steps_per_episode,
        eval_episodes=eval_episodes,
        output_dir=output_dir,
        show_plot=False,
        config=PPOConfig(seed=seed),
    )


def _run_a2c(seed: int, output_dir: Path, num_episodes: int, steps_per_episode: int, eval_episodes: int) -> None:
    run_a2c_experiment(
        num_episodes=num_episodes,
        steps_per_episode=steps_per_episode,
        eval_episodes=eval_episodes,
        output_dir=output_dir,
        show_plot=False,
        config=A2CConfig(seed=seed),
    )


def _run_sac(seed: int, output_dir: Path, num_episodes: int, steps_per_episode: int, eval_episodes: int) -> None:
    run_sac_experiment(
        num_episodes=num_episodes,
        steps_per_episode=steps_per_episode,
        eval_episodes=eval_episodes,
        output_dir=output_dir,
        show_plot=False,
        config=SACConfig(seed=seed),
    )


RUNNERS: Dict[str, tuple[str, Callable[[int, Path, int, int, int], None]]] = {
    "dqn": ("dqn", _run_dqn),
    "trpo": ("trpo", _run_trpo),
    "ppo": ("ppo", _run_ppo),
    "a2c": ("a2c", _run_a2c),
    "sac": ("sac", _run_sac),
}


def run_selected(
    algorithms: Iterable[str],
    seeds: Iterable[int],
    num_episodes: int,
    steps_per_episode: int,
    eval_episodes: int,
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
    skip_existing: bool = True,
) -> None:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    algorithms = [algo.lower().strip() for algo in algorithms]
    seeds = [int(seed) for seed in seeds]

    for algo in algorithms:
        if algo not in RUNNERS:
            raise ValueError(f"Unknown algorithm '{algo}'. Choose from: {', '.join(RUNNERS)}")

    for algo in algorithms:
        subdir, runner = RUNNERS[algo]
        result_filename = f"{subdir}_v2_results.json"
        for seed in seeds:
            run_output_dir = _seed_dir(output_dir, subdir, seed)
            result_file = run_output_dir / result_filename
            if skip_existing and result_file.exists():
                print(f"[SKIP] {algo.upper()} seed {seed}: {result_file} already exists")
                continue

            print("=" * 72)
            print(f"Running {algo.upper()} seed {seed}")
            print(f"Output: {run_output_dir}")
            print("=" * 72)
            runner(seed, run_output_dir, num_episodes, steps_per_episode, eval_episodes)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run selected SB3/SB3-Contrib algorithms on VacuumCleaner-v2."
    )
    parser.add_argument(
        "--algorithms",
        nargs="+",
        choices=sorted(RUNNERS.keys()),
        required=True,
        help="Algorithms to run, e.g. --algorithms ppo a2c",
    )
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=[12345, 12346, 12347, 12348, 12349],
        help="Seeds to run.",
    )
    parser.add_argument("--num_episodes", type=int, default=5000)
    parser.add_argument("--steps_per_episode", type=int, default=500)
    parser.add_argument("--eval_episodes", type=int, default=20)
    parser.add_argument("--output_dir", type=str, default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Rerun even when a result file already exists.",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    run_selected(
        algorithms=args.algorithms,
        seeds=args.seeds,
        num_episodes=args.num_episodes,
        steps_per_episode=args.steps_per_episode,
        eval_episodes=args.eval_episodes,
        output_dir=args.output_dir,
        skip_existing=not args.overwrite,
    )


if __name__ == "__main__":
    main()
