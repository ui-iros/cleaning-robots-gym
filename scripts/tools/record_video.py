from __future__ import annotations

import argparse
import sys
from pathlib import Path

import gymnasium as gym
import numpy as np
from gymnasium.wrappers import RecordVideo

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))

import cleaning_robots_gym


def record_rollouts(
    episodes: int,
    steps_per_episode: int,
    output_dir: str | Path,
    seed: int,
    algorithm: str | None = None,
    model_path: Path | None = None,
) -> list[Path]:
    if episodes < 1 or steps_per_episode < 1:
        raise ValueError("episodes and steps_per_episode must be positive")
    output_dir = Path(output_dir).resolve()
    cleaning_robots_gym.register_envs()
    env = gym.make("CleaningRobots-v0", render_mode="rgb_array")
    env.unwrapped.render_source = f"{algorithm.upper()} policy" if model_path is not None else "Random policy"
    model = None
    if model_path is not None:
        from stable_baselines3 import A2C, DQN, PPO, SAC
        from cleaning_robots_gym.wrappers import ContinuousToDiscreteAction, NormalizedBoxObservation

        algorithms = {"a2c": A2C, "dqn": DQN, "ppo": PPO, "sac": SAC}
        if algorithm == "trpo":
            from sb3_contrib import TRPO

            algorithms["trpo"] = TRPO
        env = NormalizedBoxObservation(env)
        if algorithm == "sac":
            env = ContinuousToDiscreteAction(env)
        model = algorithms[algorithm].load(str(model_path), device="cpu")

    prefix = f"cleaning-robots-v0-{algorithm or 'random'}-{seed}"
    paths = [output_dir / f"{prefix}-episode-{episode}.mp4" for episode in range(episodes)]
    # if any(path.exists() for path in paths):
    #     env.close()
    #     raise FileExistsError("Recordings already exist; choose a new output_dir or seed")
    env = RecordVideo(
        env,
        video_folder=str(output_dir),
        episode_trigger=lambda episode_id: episode_id < episodes,
        name_prefix=prefix,
    )

    try:
        for episode in range(episodes):
            obs, _ = env.reset(seed=seed + episode)
            env.action_space.seed(seed + episode)
            total_reward = 0.0
            for step in range(steps_per_episode):
                if model is None:
                    action = env.action_space.sample()
                else:
                    action, _ = model.predict(obs, deterministic=True)
                    if algorithm != "sac":
                        action = int(np.asarray(action).item())
                obs, reward, terminated, truncated, _ = env.step(action)
                total_reward += reward
                if terminated or truncated:
                    break
            print(f"Episode {episode}: steps={step + 1}, reward={total_reward:.1f}")
    finally:
        env.close()
    return paths


def export_gif(videos: list[Path], output: Path, seconds: float, width: int) -> None:
    from moviepy import VideoFileClip
    from PIL import Image

    if seconds <= 0 or width < 1:
        raise ValueError("gif_seconds and gif_width must be positive")
    durations = []
    for path in videos:
        with VideoFileClip(str(path)) as clip:
            durations.append(clip.duration)
    longest = videos[int(np.argmax(durations))]
    output.parent.mkdir(parents=True, exist_ok=True)
    with VideoFileClip(str(longest)) as clip:
        preview = clip.subclipped(0, min(seconds, clip.duration)).resized(width=width)
        # GIF is an indexed format.  Reserve part of its palette for the UI's
        # continuous heatmap and use the remainder for the frame itself.  This
        # keeps the bar smooth without adding dithering noise to map cells.
        frame_palette_size = 176
        heatmap_palette_size = 80
        adaptive_palette = Image.fromarray(preview.get_frame(0)).quantize(colors=frame_palette_size)
        palette_values = adaptive_palette.getpalette()[: frame_palette_size * 3]
        heatmap_stops = [(255, 255, 255), (220, 166, 26), (199, 55, 62), (81, 18, 124)]
        for index in range(heatmap_palette_size):
            position = index / max(heatmap_palette_size - 1, 1) * (len(heatmap_stops) - 1)
            left_index = min(int(position), len(heatmap_stops) - 2)
            amount = position - left_index
            left, right = heatmap_stops[left_index], heatmap_stops[left_index + 1]
            palette_values.extend(round(a + (b - a) * amount) for a, b in zip(left, right))
        palette = Image.new("P", (1, 1))
        palette.putpalette(palette_values[:768])
        frames = [
            Image.fromarray(frame).quantize(palette=palette, dither=Image.Dither.NONE)
            for frame in preview.iter_frames(fps=8, dtype="uint8")
        ]
        frames[0].save(
            output, save_all=True, append_images=frames[1:],
            duration=125, loop=0, optimize=True,
        )
        preview.save_frame(str(output.with_suffix(".png")), t=0)
    print(f"GIF: {output.resolve()} (source: {longest.name})")


def main() -> None:
    parser = argparse.ArgumentParser(description="Record CleaningRobots-v0 rollout videos.")
    parser.add_argument("--episodes", type=int, default=1)
    parser.add_argument("--steps_per_episode", type=int, default=500)
    parser.add_argument("--output_dir", type=Path, default=ROOT_DIR / "logs" / "videos")
    parser.add_argument("--seed", type=int, default=12345)
    parser.add_argument("--algorithm", choices=["a2c", "dqn", "ppo", "sac", "trpo"])
    parser.add_argument("--model_path", type=Path)
    parser.add_argument("--gif", type=Path, help="Export a GIF and PNG preview from the longest episode")
    parser.add_argument("--gif_seconds", type=float, default=15.0)
    parser.add_argument("--gif_width", type=int, default=760)
    args = parser.parse_args()
    if bool(args.algorithm) != bool(args.model_path):
        parser.error("--algorithm and --model_path must be provided together")
    paths = record_rollouts(
        args.episodes, args.steps_per_episode, args.output_dir, args.seed,
        algorithm=args.algorithm, model_path=args.model_path,
    )
    for path in paths:
        print(f"MP4: {path}")
    if args.gif is not None:
        export_gif(paths, args.gif, args.gif_seconds, args.gif_width)


if __name__ == "__main__":
    main()
