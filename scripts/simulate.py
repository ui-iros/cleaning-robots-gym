"""
Run a saved policy and export episode trajectories for DQN, TRPO, PPO, A2C, or SAC.

Usage:
    python simulate.py --algorithm dqn --num_episodes 10
    python simulate.py --algorithm trpo --num_episodes 3
    python simulate.py --algorithm ppo --num_episodes 3
    python simulate.py --algorithm a2c --num_episodes 3
    python simulate.py --algorithm sac --num_episodes 3
"""

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import gymnasium as gym
import numpy as np
from sb3_contrib import TRPO as SB3TRPO
from stable_baselines3 import A2C as SB3A2C
from stable_baselines3 import DQN as SB3DQN
from stable_baselines3 import PPO as SB3PPO
from stable_baselines3 import SAC as SB3SAC

from common.sb3_experiments import make_v0_env


SCRIPT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_SIMULATION_DIR = SCRIPT_DIR / "logs" / "simulations"


def default_model_path(algorithm: str, seed: int = 12345) -> Path:
    algorithm = algorithm.lower().strip()
    return SCRIPT_DIR / "logs" / "multiseed_v2" / algorithm / f"seed_{seed}" / f"{algorithm}_v2_policy.zip"


def simulate_trained_policy(
    algorithm: str,
    model_path: str | Path,
    num_episodes: int = 3,
    steps_per_episode: int = 100,
    output_dir: str | Path = DEFAULT_SIMULATION_DIR,
    render_mode: Optional[str] = None,
    render_delay: float = 0.0,
) -> Dict:
    """
    Run a trained policy and export episode trajectories.
    
    Args:
        algorithm: One of 'dqn', 'trpo', 'ppo', 'a2c', or 'sac'
        model_path: Path to the trained model checkpoint
        num_episodes: Number of episodes to simulate
        steps_per_episode: Max steps per episode
        output_dir: Directory to save trajectories and results
        render_mode: Optional Gymnasium render mode: 'human', 'rgb_array', or 'ansi'
        render_delay: Extra delay after each rendered step, in seconds
    
    Returns:
        Dictionary containing simulation results and trajectories
    """
    model_path = Path(model_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    if not model_path.exists():
        raise FileNotFoundError(f"Model file not found: {model_path}")
    
    algorithm = algorithm.lower().strip()
    
    if algorithm not in ['dqn', 'trpo', 'ppo', 'a2c', 'sac']:
        raise ValueError(
            f"Unknown algorithm: {algorithm}. Must be 'dqn', 'trpo', 'ppo', 'a2c', or 'sac'"
        )
    
    sb3_models = {
        "dqn": ("DQN", SB3DQN),
        "trpo": ("TRPO", SB3TRPO),
        "ppo": ("PPO", SB3PPO),
        "a2c": ("A2C", SB3A2C),
        "sac": ("SAC", SB3SAC),
    }

    continuous_actions = algorithm == "sac"
    env = make_v0_env(
        seed=12345,
        reward_clip=None,
        continuous_actions=continuous_actions,
        render_mode=render_mode,
    )
    env.unwrapped.render_source = f"{algo_name} policy"

    algo_name, model_class = sb3_models[algorithm]
    model = model_class.load(model_path, env=env)
    
    print("=" * 60)
    print(f"Simulating {algo_name} Policy")
    print("=" * 60)
    
    trajectories: List[Dict] = []
    episode_rewards: List[float] = []
    episode_lengths: List[int] = []
    
    for episode_num in range(num_episodes):
        obs, info = env.reset()
        episode_reward = 0.0
        episode_length = 0

        trajectory: Dict = {
            "episode": episode_num,
            "steps": [],
            "total_reward": 0.0,
            "final_length": 0,
        }

        for step in range(steps_per_episode):
            action, _ = model.predict(obs, deterministic=True)
            if not continuous_actions:
                action = int(action)
            next_obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            if render_mode == "ansi":
                print(env.render())
            if render_delay > 0:
                time.sleep(render_delay)

            step_data = {
                "step": step,
                "observation": obs.tolist() if isinstance(obs, np.ndarray) else list(obs),
                "action": action.tolist() if isinstance(action, np.ndarray) else int(action),
                "reward": float(reward),
                "next_observation": next_obs.tolist() if isinstance(next_obs, np.ndarray) else list(next_obs),
                "done": bool(done),
            }

            trajectory["steps"].append(step_data)
            episode_reward += float(reward)
            episode_length += 1
            obs = next_obs

            if done:
                break

        trajectory["total_reward"] = episode_reward
        trajectory["final_length"] = episode_length
        trajectories.append(trajectory)
        episode_rewards.append(episode_reward)
        episode_lengths.append(episode_length)

        print(f"Episode {episode_num + 1}/{num_episodes}: "
              f"Reward={episode_reward:.2f}, Length={episode_length}")
    
    env.close()
    
    # Prepare results
    results = {
        "algorithm": algo_name,
        "model_path": str(model_path),
        "num_episodes": num_episodes,
        "steps_per_episode": steps_per_episode,
        "episode_rewards": episode_rewards,
        "episode_lengths": episode_lengths,
        "mean_reward": float(np.mean(episode_rewards)),
        "std_reward": float(np.std(episode_rewards)),
        "mean_length": float(np.mean(episode_lengths)),
        "trajectories": trajectories,
    }
    
    # Save results
    results_file = output_dir / f"{algorithm}_simulation_results.json"
    with open(results_file, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    
    print("\n" + "=" * 60)
    print(f"Simulation Results for {algo_name}")
    print("=" * 60)
    print(f"Mean Reward: {results['mean_reward']:.2f} ± {results['std_reward']:.2f}")
    print(f"Mean Episode Length: {results['mean_length']:.2f}")
    print(f"[OK] Saved results to {results_file}")
    print("=" * 60 + "\n")
    
    return results


def simulate_all_algorithms(
    num_episodes: int = 3,
    steps_per_episode: int = 100,
    output_dir: str | Path = DEFAULT_SIMULATION_DIR,
    seed: int = 12345,
    render_mode: Optional[str] = None,
    render_delay: float = 0.0,
) -> Dict[str, Dict]:
    """
    Run simulations for all supported algorithms.
    
    Args:
        num_episodes: Number of episodes per algorithm
        steps_per_episode: Max steps per episode
        output_dir: Base directory to save all results
    
    Returns:
        Dictionary with results for each algorithm
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    all_results = {}
    
    algorithms = [
        ("dqn", default_model_path("dqn", seed)),
        ("trpo", default_model_path("trpo", seed)),
        ("ppo", default_model_path("ppo", seed)),
        ("a2c", default_model_path("a2c", seed)),
        ("sac", default_model_path("sac", seed)),
    ]
    
    for algo_name, model_path in algorithms:
        try:
            algo_dir = output_dir / algo_name
            results = simulate_trained_policy(
                algorithm=algo_name,
                model_path=model_path,
                num_episodes=num_episodes,
                steps_per_episode=steps_per_episode,
                output_dir=algo_dir,
                render_mode=render_mode,
                render_delay=render_delay,
            )
            all_results[algo_name] = results
        except FileNotFoundError as e:
            print(f"[WARN] Skipping {algo_name}: {e}\n")
        except Exception as e:
            print(f"[ERROR] Failed to simulate {algo_name}: {e}\n")
    
    # Save combined results
    combined_file = output_dir / "all_simulations_summary.json"
    summary = {
        "algorithms": list(all_results.keys()),
        "comparisons": {
            algo: {
                "mean_reward": all_results[algo]["mean_reward"],
                "std_reward": all_results[algo]["std_reward"],
                "mean_length": all_results[algo]["mean_length"],
            }
            for algo in all_results
        },
    }
    
    with open(combined_file, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    
    print(f"[OK] Saved combined summary to {combined_file}")
    
    return all_results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run saved RL policies and export trajectories")
    parser.add_argument(
        "--algorithm",
        type=str,
        default="all",
        choices=["dqn", "trpo", "ppo", "a2c", "sac", "all"],
        help="Algorithm to simulate (default: all)",
    )
    parser.add_argument(
        "--model_path",
        type=str,
        default=None,
        help="Path to trained model (required if algorithm is not 'all')",
    )
    parser.add_argument(
        "--num_episodes",
        type=int,
        default=3,
        help="Number of episodes to simulate (default: 3)",
    )
    parser.add_argument(
        "--steps_per_episode",
        type=int,
        default=100,
        help="Max steps per episode (default: 100)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=12345,
        help="Policy seed folder to use when model_path is omitted (default: 12345)",
    )
    parser.add_argument(
        "--render_mode",
        type=str,
        default=None,
        choices=["human", "rgb_array", "ansi"],
        help="Render mode for simulation. Use 'human' to open the visual window.",
    )
    parser.add_argument(
        "--render_delay",
        type=float,
        default=0.0,
        help="Extra delay in seconds after each step during rendering.",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=str(DEFAULT_SIMULATION_DIR),
        help="Output directory for results (default: logs/simulations)",
    )
    
    args = parser.parse_args()
    
    if args.algorithm == "all":
        simulate_all_algorithms(
            num_episodes=args.num_episodes,
            steps_per_episode=args.steps_per_episode,
            output_dir=args.output_dir,
            seed=args.seed,
            render_mode=args.render_mode,
            render_delay=args.render_delay,
        )
    else:
        if args.model_path is None:
            args.model_path = default_model_path(args.algorithm, args.seed)
        
        simulate_trained_policy(
            algorithm=args.algorithm,
            model_path=args.model_path,
            num_episodes=args.num_episodes,
            steps_per_episode=args.steps_per_episode,
            output_dir=args.output_dir,
            render_mode=args.render_mode,
            render_delay=args.render_delay,
        )
