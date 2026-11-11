"""Focused PPO experiments: nondynamic, dynamic, and adaptive reward runs."""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import gymnasium as gym
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import cleaning_robots_gym  # noqa: F401
from cleaning_robots_gym.wrappers import NormalizedBoxObservation
from scripts.common.metrics import EpisodeMetricsCallback, save_training_history, save_training_plot
from scripts.common.paper_config import make_paper_config
from scripts.common.reward_tuning import (
    adaptive_reward_profile,
    adaptive_dynamic_clean_profile,
    adaptive_dynamic_minimal_shaping_profile,
    adaptive_dynamic_coverage_profile,
    adaptive_core_only_profile,
    adaptive_core_tuned_profile,
    adaptive_core_explore_profile,
    adaptive_core_dynamic_profile,
    core_dynamic_profile,
    dynamic_7x7_profile,
    nondyn_clean_priority_profile,
    nondyn_movement_cost_profile,
    nondyn_coverage_profile,
    nondyn_safe_full_charge_profile,
    nondyn_safe_coverage_profile,
    nondyn_7x7_six_action_profile,
)


def build_config(grid_size: int, mode: str, dirt_rate_scale: float) -> dict:
    """Build exactly one fixed-size configuration for the requested run."""
    if mode == "paper_nondyn":
        config = make_paper_config(grid_size, stochastic=False, dirt_rate_scale=0.0)
        config["p_move"] = 1.0
    elif mode == "nondyn":
        config = make_paper_config(grid_size, stochastic=False, dirt_rate_scale=0.0,
                                   reward_overrides=nondyn_7x7_six_action_profile())
        config["p_move"] = 1.0
    elif mode == "nondyn_clean":
        config = make_paper_config(grid_size, stochastic=False, dirt_rate_scale=0.0,
                                   reward_overrides=nondyn_clean_priority_profile())
        config["p_move"] = 1.0
    elif mode == "nondyn_move":
        config = make_paper_config(grid_size, stochastic=False, dirt_rate_scale=0.0,
                                   reward_overrides=nondyn_movement_cost_profile())
        config["p_move"] = 1.0
    elif mode == "nondyn_coverage":
        config = make_paper_config(grid_size, stochastic=False, dirt_rate_scale=0.0,
                                   reward_overrides=nondyn_coverage_profile())
        config["p_move"] = 1.0
    elif mode == "nondyn_safe":
        config = make_paper_config(grid_size, stochastic=False, dirt_rate_scale=0.0,
                                   reward_overrides=nondyn_safe_coverage_profile())
        config["p_move"] = 1.0
    elif mode == "nondyn_safe_charge":
        config = make_paper_config(grid_size, stochastic=False, dirt_rate_scale=0.0,
                                   reward_overrides=nondyn_safe_full_charge_profile())
        config["p_move"] = 1.0
    elif mode == "dyn":
        config = make_paper_config(grid_size, stochastic=True,
                                   dirt_rate_scale=dirt_rate_scale,
                                   reward_overrides=dynamic_7x7_profile())
        config["p_move"] = 1.0
    elif mode == "adaptive_nondyn":
        config = make_paper_config(grid_size, stochastic=False, dirt_rate_scale=0.0,
                                   reward_overrides=adaptive_reward_profile(
                                       grid_size,
                                       base_profile=nondyn_safe_full_charge_profile(),
                                   ))
        config["p_move"] = 1.0
    elif mode == "adaptive_dyn":
        config = make_paper_config(grid_size, stochastic=True,
                                   dirt_rate_scale=dirt_rate_scale,
                                   reward_overrides=adaptive_reward_profile(
                                       grid_size,
                                       base_profile=nondyn_safe_full_charge_profile(),
                                   ))
        config["p_move"] = 1.0
    elif mode == "adaptive_dyn_clean":
        config = make_paper_config(grid_size, stochastic=True,
                                   dirt_rate_scale=dirt_rate_scale,
                                   reward_overrides=adaptive_dynamic_clean_profile(grid_size))
        config["p_move"] = 1.0
    elif mode == "adaptive_dyn_minimal":
        config = make_paper_config(grid_size, stochastic=True,
                                   dirt_rate_scale=dirt_rate_scale,
                                   reward_overrides=adaptive_dynamic_minimal_shaping_profile(grid_size))
        config["p_move"] = 1.0
    elif mode == "adaptive_dyn_coverage":
        config = make_paper_config(grid_size, stochastic=True,
                                   dirt_rate_scale=dirt_rate_scale,
                                   reward_overrides=adaptive_dynamic_coverage_profile(grid_size))
        config["p_move"] = 1.0
    elif mode == "adaptive_core_nondyn":
        config = make_paper_config(grid_size, stochastic=False,
                                   dirt_rate_scale=0.0,
                                   reward_overrides=adaptive_core_explore_profile(grid_size))
        config["p_move"] = 1.0
    elif mode == "adaptive_core_tuned":
        config = make_paper_config(grid_size, stochastic=False,
                                   dirt_rate_scale=0.0,
                                   reward_overrides=adaptive_core_tuned_profile(grid_size))
        config["p_move"] = 1.0
    elif mode == "adaptive_core_explore":
        config = make_paper_config(grid_size, stochastic=False,
                                   dirt_rate_scale=0.0,
                                   reward_overrides=adaptive_core_explore_profile(grid_size))
        config["p_move"] = 1.0
    elif mode == "adaptive_core_dyn":
        config = make_paper_config(grid_size, stochastic=True,
                                   dirt_rate_scale=dirt_rate_scale,
                                   reward_overrides=adaptive_core_dynamic_profile(
                                       grid_size, dirt_rate_scale))
        config["p_move"] = 1.0
    elif mode == "core_dyn":
        config = make_paper_config(grid_size, stochastic=True,
                                   dirt_rate_scale=dirt_rate_scale,
                                   reward_overrides=core_dynamic_profile())
        for key in ("lambda_return", "low_battery_threshold",
                    "battery_return_margin", "emergency_return_penalty"):
            config["rewards"].pop(key, None)
        config["p_move"] = 1.0
    else:
        raise ValueError("unsupported experiment mode")
    config["terminate_on_clean"] = False
    config["initial_battery"] = 100
    return config


def make_env(config: dict, seed: int):
    env = gym.make("CleaningRobots-v0", config=config)
    env = NormalizedBoxObservation(env)
    env = Monitor(env)
    env.reset(seed=seed)
    return env


def evaluate(model, config: dict, seed: int = 50_000, episodes: int = 30) -> list[dict]:
    rows = []
    for episode in range(episodes):
        env = make_env(config, seed + episode)
        obs, _ = env.reset(seed=seed + episode)
        total_reward = 0.0
        first_all_clean = None
        relocations = 0
        clean_actions = 0
        final_dirt = 0.0
        for step in range(config["max_steps"]):
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(int(action))
            total_reward += float(reward)
            clean_actions += info.get("action") == "Clean"
            relocations += bool(info.get("manual_reset", False))
            final_dirt = float(info.get("total_dirt", 0.0))
            if final_dirt == 0 and first_all_clean is None:
                first_all_clean = step + 1
            if terminated or truncated:
                break
        rows.append({
            "reward": total_reward,
            "time_to_all_clean": first_all_clean or config["max_steps"],
            "success": first_all_clean is not None,
            "clean_cell_ratio": max(0.0, 1.0 - final_dirt / max(1.0, 3.0 * (config["grid_rows"] * config["grid_cols"] - 1))),
            "relocations": relocations,
            "clean_actions": clean_actions,
            "final_dirt": final_dirt,
        })
        env.close()
    return rows


def main() -> None:
    timesteps = int(sys.argv[1]) if len(sys.argv) > 1 else 500_000
    seed = int(sys.argv[2]) if len(sys.argv) > 2 else 12345
    ent_coef = float(sys.argv[3]) if len(sys.argv) > 3 else 0.003
    mode = sys.argv[4] if len(sys.argv) > 4 else "nondyn"
    dirt_rate_scale = float(sys.argv[5]) if len(sys.argv) > 5 else 1.0
    device = sys.argv[6] if len(sys.argv) > 6 else os.environ.get("PPO_DEVICE", "cpu")
    grid_size = int(sys.argv[7]) if len(sys.argv) > 7 else 7
    if grid_size < 4:
        raise ValueError("grid_size must be at least 4")
    config = build_config(grid_size, mode, dirt_rate_scale)
    ent_tag = str(ent_coef).replace(".", "p")
    run_name = f"{grid_size}x{grid_size}_{mode}_seed{seed}_ent{ent_tag}_steps{timesteps}"
    out = ROOT / "logs" / "ppo" / run_name
    out.mkdir(parents=True, exist_ok=True)

    start = time.perf_counter()
    env = make_env(config, seed)
    model = PPO(
        "MlpPolicy", env, seed=seed, verbose=1, n_steps=1024,
        batch_size=256, n_epochs=10, learning_rate=3e-4,
        gamma=0.95, gae_lambda=0.95, clip_range=0.2,
        ent_coef=ent_coef, vf_coef=0.5, max_grad_norm=1.0,
        device=device, policy_kwargs={"net_arch": [128, 128]},
    )
    callback = EpisodeMetricsCallback()
    model.learn(total_timesteps=timesteps, progress_bar=False, callback=callback)
    model.save(out / f"ppo_{grid_size}x{grid_size}_{mode}")
    env.close()

    rows = evaluate(model, config)
    summary = {
        "environment": f"{grid_size}x{grid_size}_{mode}",
        "grid_rows": config["grid_rows"],
        "grid_cols": config["grid_cols"],
        "mode": mode,
        "seed": seed,
        "timesteps": timesteps,
        "horizon": config["max_steps"],
        "ppo_rollout_length": 1024,
        "training_episodes_recorded": len(callback.rewards),
        "entropy_coefficient": ent_coef,
        "device": device,
        "config": config,
        "mean_reward": float(np.mean([r["reward"] for r in rows])),
        "mean_time_to_all_clean": float(np.mean([r["time_to_all_clean"] for r in rows])),
        "mean_clean_cell_ratio": float(np.mean([r["clean_cell_ratio"] for r in rows])),
        "success_rate": float(np.mean([r["success"] for r in rows])),
        "mean_relocations": float(np.mean([r["relocations"] for r in rows])),
        "mean_final_dirt": float(np.mean([r["final_dirt"] for r in rows])),
        "mean_clean_actions": float(np.mean([r["clean_actions"] for r in rows])),
        "runtime_seconds": time.perf_counter() - start,
        "episodes": rows,
    }
    history_file = out / "training_history.json"
    plot_file = out / "training_and_evaluation.png"
    save_training_history(callback, history_file)
    save_training_plot(callback.history(), {str(grid_size): summary}, plot_file)
    summary["training_history"] = str(history_file)
    summary["plot"] = str(plot_file)
    (out / "results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "episodes"}, indent=2))


if __name__ == "__main__":
    main()
