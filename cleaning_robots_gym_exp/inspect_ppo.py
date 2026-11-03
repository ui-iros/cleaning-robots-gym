"""Inspect one deterministic rollout from the saved PPO baseline."""
from __future__ import annotations

from pathlib import Path
import sys

from stable_baselines3 import PPO

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from gym_adapter import PaperCleaningGymEnv  # noqa: E402
from ppo_baseline import CONFIG  # noqa: E402


def main():
    model_path = HERE / "logs" / "ppo_deterministic_4x4" / "ppo_4x4_deterministic.zip"
    model = PPO.load(model_path)
    env = PaperCleaningGymEnv(config=CONFIG, seed=10_000)
    obs, _ = env.reset(seed=10_000)
    print("initial map:\n" + env.render())

    for step in range(CONFIG["max_steps"]):
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(int(action))
        state = info["state"]
        remaining_dirt = sum(state.dirt)
        print(
            f"step={step + 1:03d} action={info['action']:7s} "
            f"pos={state.g} battery={state.b:5.1f} "
            f"dirt={remaining_dirt:5.2f} reward={reward:7.2f} "
            f"move={info['move_case']}"
        )
        if step < 10 or info["reward_breakdown"]["cleaning"] != 0:
            print("  breakdown:", info["reward_breakdown"])
            print(env.render())
        if terminated or truncated:
            break
    env.close()


if __name__ == "__main__":
    main()
