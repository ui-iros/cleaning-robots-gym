"""Simple root runner: train PPO or open the viewer."""
from __future__ import annotations

import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    train = sub.add_parser("train", help="train pure Stable-Baselines3 PPO")
    train.add_argument("--config", default=str(ROOT / "config.yaml"))
    train.add_argument("--timesteps", type=int)
    train.add_argument("--seed", type=int)
    view = sub.add_parser("view", help="open the interactive viewer")
    view.add_argument("--seed", type=int, default=12345)
    view.add_argument("--algorithm", choices=["a2c", "dqn", "ppo", "sac", "trpo"])
    view.add_argument("--model_path")
    args = parser.parse_args(argv)
    if args.command == "train":
        from ppo.train import main as train_main
        train_args = ["--config", args.config]
        if args.timesteps is not None:
            train_args.extend(["--timesteps", str(args.timesteps)])
        if args.seed is not None:
            train_args.extend(["--seed", str(args.seed)])
        return train_main(train_args)
    from viewer.main import main as viewer_main
    viewer_args = ["--seed", str(args.seed)]
    if args.algorithm:
        viewer_args.extend(["--algorithm", args.algorithm])
    if args.model_path:
        viewer_args.extend(["--model_path", args.model_path])
    return viewer_main(viewer_args)


if __name__ == "__main__":
    raise SystemExit(main())
