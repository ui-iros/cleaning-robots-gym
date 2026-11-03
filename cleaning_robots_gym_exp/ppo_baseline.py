"""Small PPO experiment for the paper-aligned 4x4 baseline."""
from __future__ import annotations

import json
from pathlib import Path
import sys

from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from gym_adapter import PaperCleaningGymEnv  # noqa: E402


CONFIG = {
    "rows": 4,
    "cols": 4,
    "battery_max": 30.0,
    "max_steps": 100,
    "p_move": 1.0,
    "dirt_increment_mean": 0.0,
    "obstacles": ((3, 3),),
    "terminate_on_clean": True,
}


def make_env(seed: int):
    return Monitor(PaperCleaningGymEnv(config=CONFIG, seed=seed))


def evaluate(model, episodes: int = 10):
    results = []
    for episode in range(episodes):
        env = make_env(10_000 + episode)
        obs, _ = env.reset(seed=10_000 + episode)
        total_reward = 0.0
        cleaned_steps = 0
        for _ in range(CONFIG["max_steps"]):
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(int(action))
            total_reward += float(reward)
            if info["action"] == "Clean" and info["reward_breakdown"]["cleaning"] > 0:
                cleaned_steps += 1
            if terminated or truncated:
                break
        results.append({"reward": total_reward, "cleaned_steps": cleaned_steps})
        env.close()
    return results


def main():
    output_dir = HERE / "logs" / "ppo_deterministic_4x4"
    output_dir.mkdir(parents=True, exist_ok=True)
    env = make_env(12345)
    model = PPO(
        "MlpPolicy",
        env,
        seed=12345,
        verbose=1,
        n_steps=256,
        batch_size=64,
        n_epochs=10,
        learning_rate=3e-4,
        gamma=0.95,
        gae_lambda=0.95,
        ent_coef=0.01,
        policy_kwargs=dict(net_arch=[64, 64]),
    )
    model.learn(total_timesteps=10_000, progress_bar=False)
    model.save(output_dir / "ppo_4x4_deterministic")
    env.close()

    evaluation = evaluate(model)
    summary = {
        "environment": "paper_baseline_4x4",
        "transition": "deterministic movement and no dirt accumulation",
        "algorithm": "PPO",
        "timesteps": 10_000,
        "evaluation": evaluation,
        "mean_reward": sum(x["reward"] for x in evaluation) / len(evaluation),
    }
    (output_dir / "results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
