"""Diagnose oscillation, failed movement, and battery depletion in a checkpoint."""
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import gymnasium as gym
import numpy as np
from stable_baselines3 import PPO

ROOT = Path(__file__).resolve().parents[2]
import sys
sys.path.insert(0, str(ROOT))

import cleaning_robots_gym  # noqa: F401
from cleaning_robots_gym.wrappers import NormalizedBoxObservation
from scripts.common.paper_config import make_paper_config
from scripts.common.reward_tuning import adaptive_core_explore_profile


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--grid", type=int, default=10)
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--seed", type=int, default=60_000)
    parser.add_argument("--dynamic", action="store_true", help="enable paper dirt dynamics")
    args = parser.parse_args()

    model = PPO.load(str(args.checkpoint), device="cpu")
    action_names = ["N", "S", "E", "W", "Clean", "Charge"]
    total = Counter()
    reversals = 0
    unchanged = 0
    failed_moves = 0
    relocations = 0
    battery_samples = []
    examples = []

    for episode in range(args.episodes):
        # Evaluate transfer with the same adaptive-core reward family used in
        # training; using the paper defaults here silently changes the task.
        config = make_paper_config(
            args.grid,
            stochastic=args.dynamic,
            dirt_rate_scale=1.0 if args.dynamic else 0.0,
            reward_overrides=adaptive_core_explore_profile(args.grid),
        )
        config["initial_battery"] = 100
        env = gym.make("CleaningRobots-v0", config=config)
        env = NormalizedBoxObservation(env)
        obs, _ = env.reset(seed=args.seed + episode)
        previous_action = None
        previous_position = None
        sequence = []
        for _ in range(500):
            action, _ = model.predict(obs, deterministic=True)
            action = int(np.asarray(action).item())
            name = action_names[action]
            obs, reward, terminated, truncated, info = env.step(action)
            state = info["state"]
            position = tuple(state.robot_pos)
            total[name] += 1
            battery_samples.append(float(info["battery"]))
            sequence.append(name)
            if previous_action is not None and {previous_action, name} in ({"N", "S"}, {"E", "W"}):
                reversals += 1
            if previous_position is not None and position == previous_position and name in {"N", "S", "E", "W"}:
                unchanged += 1
            if info.get("move_case") in {"slip", "bump"}:
                failed_moves += 1
            if info.get("manual_reset"):
                relocations += 1
            previous_action = name
            previous_position = position
            if terminated or truncated:
                break
        if len(examples) < 3:
            examples.append(" ".join(sequence[:50]))
        env.close()

    total_actions = sum(total.values())
    print(f"episodes={args.episodes} grid={args.grid} total_actions={total_actions}")
    print("action_counts=" + str(dict(total)))
    print(f"reversal_pairs={reversals}")
    print(f"failed_or_slipped_moves={failed_moves}")
    print(f"unchanged_position_after_move={unchanged}")
    print(f"relocations={relocations}")
    print(f"mean_battery={np.mean(battery_samples):.2f} min_battery={np.min(battery_samples):.2f}")
    print("example_sequences:")
    for example in examples:
        print("  " + example)


if __name__ == "__main__":
    main()
