"""Pure Stable-Baselines3 PPO runner driven by config.yaml."""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import gymnasium as gym
import yaml
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor

EXPERIMENTS = Path(__file__).resolve().parents[1]
ROOT = EXPERIMENTS.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import cleaning_robots_gym  # noqa: F401
from cleaning_robots_gym.wrappers import NormalizedBoxObservation


def load_config(path: Path) -> dict:
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(data, dict):
        raise ValueError("config.yaml must contain a mapping")
    return data


def train(config: dict, config_path: Path, timesteps: int | None = None, seed: int | None = None) -> Path:
    env_config = dict(config["environment"])
    env_config.pop("id", None)
    ppo = config["ppo"]
    if timesteps is not None:
        ppo["total_timesteps"] = timesteps
    if seed is not None:
        ppo["seed"] = seed
    output = EXPERIMENTS / config["output"]["directory"]
    output.mkdir(parents=True, exist_ok=True)
    env = Monitor(NormalizedBoxObservation(gym.make("CleaningRobots-v0", config=env_config)))
    env.reset(seed=ppo["seed"])
    model = PPO(
        ppo["policy"], env, seed=ppo["seed"], verbose=1,
        n_steps=ppo["n_steps"], batch_size=ppo["batch_size"], n_epochs=ppo["n_epochs"],
        learning_rate=ppo["learning_rate"], gamma=ppo["gamma"], gae_lambda=ppo["gae_lambda"],
        clip_range=ppo["clip_range"], ent_coef=ppo["ent_coef"], vf_coef=ppo["vf_coef"],
        max_grad_norm=ppo["max_grad_norm"], device=ppo["device"],
        policy_kwargs={"net_arch": ppo["net_arch"]},
        tensorboard_log=str(output / "tensorboard") if importlib.util.find_spec("tensorboard") else None,
    )
    model.learn(total_timesteps=ppo["total_timesteps"], progress_bar=False)
    run_name = config["output"].get("run_name", "ppo_cleaning_robot")
    run_dir = output / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    model_path = run_dir / "ppo_model"
    model.save(model_path)
    # The legacy viewer discovers the experiment config beside the checkpoint.
    (run_dir / "results.json").write_text(
        json.dumps({"config": env_config, "mode": "ppo", "seed": ppo["seed"]}, indent=2),
        encoding="utf-8",
    )
    env.close()
    return model_path.with_suffix(".zip")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "config.yaml")
    parser.add_argument("--timesteps", type=int)
    parser.add_argument("--seed", type=int)
    args = parser.parse_args(argv)
    model_path = train(load_config(args.config), args.config, args.timesteps, args.seed)
    print(f"Saved PPO model: {model_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
