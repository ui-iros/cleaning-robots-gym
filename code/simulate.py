"""
Run a saved policy and export episode trajectories for DQN, Deep Policy Gradient, TRPO, PPO, or A2C.

Usage:
    python simulate.py --algorithm dqn --num_episodes 10
    python simulate.py --algorithm deep_pg --num_episodes 5
    python simulate.py --algorithm trpo --num_episodes 3
    python simulate.py --algorithm ppo --num_episodes 3
    python simulate.py --algorithm a2c --num_episodes 3
"""

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import gymnasium as gym
import numpy as np
import torch

from dqn import DQNAgent, DQNConfig
from deep_policy_gradient import DeepPolicyGradientAgent, DeepPolicyGradientConfig
from a2c import A2CAgent, A2CConfig
from ppo import PPOAgent, PPOConfig
from trpo import TRPOAgent, TRPOConfig


def simulate_trained_policy(
    algorithm: str,
    model_path: str | Path,
    num_episodes: int = 3,
    steps_per_episode: int = 100,
    output_dir: str | Path = "logs",
) -> Dict:
    """
    Run a trained policy and export episode trajectories.
    
    Args:
        algorithm: One of 'dqn', 'deep_pg', or 'trpo'
        model_path: Path to the trained model checkpoint
        num_episodes: Number of episodes to simulate
        steps_per_episode: Max steps per episode
        output_dir: Directory to save trajectories and results
    
    Returns:
        Dictionary containing simulation results and trajectories
    """
    model_path = Path(model_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    if not model_path.exists():
        raise FileNotFoundError(f"Model file not found: {model_path}")
    
    algorithm = algorithm.lower().strip()
    
    if algorithm not in ['dqn', 'deep_pg', 'deep_policy_gradient', 'trpo', 'ppo', 'a2c']:
        raise ValueError(
            f"Unknown algorithm: {algorithm}. Must be 'dqn', 'deep_pg', 'trpo', 'ppo', or 'a2c'"
        )
    
    # Normalize algorithm name
    if algorithm == 'deep_policy_gradient':
        algorithm = 'deep_pg'
    
    # Create environment
    env = gym.make("VacuumCleaner-v2")
    
    # Initialize agent and load model
    if algorithm == 'dqn':
        agent = DQNAgent(env, DQNConfig())
        agent.load(model_path)
        agent.policy_net.eval()
        algo_name = "DQN"
    elif algorithm == 'deep_pg':
        agent = DeepPolicyGradientAgent(env, DeepPolicyGradientConfig())
        agent.load(model_path)
        agent.policy_net.eval()
        agent.value_net.eval()
        algo_name = "Deep Policy Gradient"
    elif algorithm == 'trpo':
        agent = TRPOAgent(env, TRPOConfig())
        agent.load(model_path)
        agent.policy_net.eval()
        agent.value_net.eval()
        algo_name = "TRPO"
    elif algorithm == 'ppo':
        agent = PPOAgent(env, PPOConfig())
        agent.load(model_path)
        agent.policy_net.eval()
        agent.value_net.eval()
        algo_name = "PPO"
    elif algorithm == 'a2c':
        agent = A2CAgent(env, A2CConfig())
        agent.load(model_path)
        agent.policy_net.eval()
        agent.value_net.eval()
        algo_name = "A2C"
    
    print("=" * 60)
    print(f"Simulating {algo_name} Policy")
    print("=" * 60)
    
    trajectories: List[Dict] = []
    episode_rewards: List[float] = []
    episode_lengths: List[int] = []
    
    with torch.no_grad():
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
                # Get action from policy
                if algorithm == 'dqn':
                    action = agent.get_effective_action(obs, training=False)
                elif algorithm == 'deep_pg':
                    action, _, _ = agent.sample_action(obs, training=False)
                elif algorithm == 'trpo':
                    action, _, _, _, _ = agent.sample_action(obs, training=False)
                elif algorithm == 'ppo':
                    action, _, _, _ = agent.sample_action(obs, training=False)
                elif algorithm == 'a2c':
                    action, _, _, _ = agent.sample_action(obs, training=False)
                
                # Execute action
                next_obs, reward, terminated, truncated, info = env.step(action)
                done = terminated or truncated
                
                # Record step
                step_data = {
                    "step": step,
                    "observation": obs.tolist() if isinstance(obs, np.ndarray) else list(obs),
                    "action": int(action),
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
    output_dir: str | Path = "simulations",
) -> Dict[str, Dict]:
    """
    Run simulations for all three algorithms.
    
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
        ('dqn', 'logs/dqn_v2/dqn_v2_policy.pt'),
        ('deep_pg', 'logs/deep_pg_v2/deep_pg_v2_policy.pt'),
        ('trpo', 'logs/trpo_v2/trpo_v2_policy.pt'),
        ('ppo', 'logs/ppo_v2/ppo_v2_policy.pt'),
        ('a2c', 'logs/a2c_v2/a2c_v2_policy.pt'),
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
        choices=["dqn", "deep_pg", "trpo", "all"],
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
        "--output_dir",
        type=str,
        default="simulations",
        help="Output directory for results (default: simulations)",
    )
    
    args = parser.parse_args()
    
    if args.algorithm == "all":
        simulate_all_algorithms(
            num_episodes=args.num_episodes,
            steps_per_episode=args.steps_per_episode,
            output_dir=args.output_dir,
        )
    else:
        if args.model_path is None:
            # Use default paths
            default_paths = {
                "dqn": "logs/dqn_v2/dqn_v2_policy.pt",
                "deep_pg": "logs/deep_pg_v2/deep_pg_v2_policy.pt",
                "trpo": "logs/trpo_v2/trpo_v2_policy.pt",
            }
            args.model_path = default_paths.get(args.algorithm)
            if args.model_path is None:
                print(f"Unknown algorithm: {args.algorithm}")
                exit(1)
        
        simulate_trained_policy(
            algorithm=args.algorithm,
            model_path=args.model_path,
            num_episodes=args.num_episodes,
            steps_per_episode=args.steps_per_episode,
            output_dir=args.output_dir,
        )
