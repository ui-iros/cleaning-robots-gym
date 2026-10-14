"""Open the interactive viewer or run a noninteractive environment demo."""

import argparse
from pathlib import Path
import sys

import gymnasium as gym

import cleaning_robots_gym


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--viewer", action="store_true", help="Open the interactive Tkinter viewer")
    parser.add_argument("--render-mode", choices=["none", "human", "rgb_array", "ansi"], default="human")
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--seed", type=int, default=12345)
    parser.add_argument("--snapshot", type=Path, help="Save the last RGB frame as a PNG")
    argv = sys.argv[1:]
    if not argv or "--viewer" in argv:
        try:
            from cleaning_robots_gym.viewer import main as viewer_main
        except ImportError as exc:
            parser.error(f"Viewer dependencies are unavailable ({exc}). Install cleaning-robots-gym[render] and ensure Tkinter is available.")

        return viewer_main([arg for arg in argv if arg != "--viewer"])
    args = parser.parse_args(argv)
    if args.steps < 0:
        parser.error("--steps must be nonnegative")
    if args.snapshot is not None and args.render_mode != "rgb_array":
        parser.error("--snapshot requires --render-mode rgb_array")

    env = gym.make(cleaning_robots_gym.ENV_ID, render_mode=None if args.render_mode == "none" else args.render_mode)
    env.unwrapped.render_source = "Random policy"
    try:
        obs, _ = env.reset(seed=args.seed)
        env.action_space.seed(args.seed)
        total_reward = 0.0
        for _ in range(args.steps):
            obs, reward, terminated, truncated, _ = env.step(env.action_space.sample())
            total_reward += reward
            if terminated or truncated:
                break
        if args.render_mode == "ansi":
            print(env.render())
        if args.snapshot is not None:
            from PIL import Image

            args.snapshot.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(env.render()).save(args.snapshot)
            print(f"Snapshot: {args.snapshot.resolve()}")
        print(f"Environment: {env.spec.id}; observation: {obs.shape}; return: {total_reward:.1f}")
        print(f"Package: {Path(cleaning_robots_gym.__file__).resolve()}")
    finally:
        env.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
