"""Check the installed environment; run with python -I to avoid checkout imports."""

import argparse
from importlib.metadata import version
from pathlib import Path
import tempfile

import gymnasium as gym
from gymnasium.utils.env_checker import check_env
import numpy as np

import cleaning_robots_gym


def check_installation(video: bool = False) -> None:
    env = cleaning_robots_gym.CleaningRobotEnv()
    try:
        check_env(env, skip_render_check=True)
    finally:
        env.close()

    # Identical seeds and actions must reproduce stochastic transitions.
    first = gym.make(cleaning_robots_gym.ENV_ID)
    second = gym.make(cleaning_robots_gym.ENV_ID)
    try:
        assert first.spec.max_episode_steps == 500
        obs1, _ = first.reset(seed=12345)
        obs2, _ = second.reset(seed=12345)
        np.testing.assert_array_equal(obs1, obs2)
        for action in [0, 1, 2, 3, 4, 5, 6] * 3:
            obs1, reward1, terminated1, truncated1, _ = first.step(action)
            obs2, reward2, terminated2, truncated2, _ = second.step(action)
            np.testing.assert_array_equal(obs1, obs2)
            assert (reward1, terminated1, truncated1) == (reward2, terminated2, truncated2)
            assert first.observation_space.contains(obs1)
            if terminated1 or truncated1:
                break
    finally:
        first.close()
        second.close()

    if video:
        from gymnasium.wrappers import RecordVideo

        with tempfile.TemporaryDirectory() as folder:
            env = gym.make(cleaning_robots_gym.ENV_ID, render_mode="rgb_array")
            recorder = RecordVideo(env, video_folder=folder, episode_trigger=lambda _: True)
            try:
                recorder.reset(seed=12345)
                frame = recorder.render()
                assert frame.ndim == 3 and frame.shape[2] == 3
                assert frame.dtype == np.uint8 and np.ptp(frame) > 0
                for _ in range(8):
                    _, _, terminated, truncated, _ = recorder.step(4)
                    if terminated or truncated:
                        break
            finally:
                recorder.close()
            videos = list(Path(folder).glob("*.mp4"))
            assert videos and all(path.stat().st_size > 0 for path in videos)

    print(f"Installed cleaning-robots-gym {version('cleaning-robots-gym')} checks passed")
    print(f"Imported from {cleaning_robots_gym.__file__}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", action="store_true")
    check_installation(parser.parse_args().video)
