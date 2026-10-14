"""Layout validation and reproducibility without changing journal defaults."""

from copy import deepcopy
import unittest

import gymnasium as gym
import numpy as np
import cleaning_robots_gym
from cleaning_robots_gym.envs.common.defaults import JOURNAL_CONFIG
from cleaning_robots_gym.utils.layouts import random_layout, validate_layout


class LayoutTests(unittest.TestCase):
    def test_invalid_layouts(self):
        for rows, cols, dock, blocked in [
            (0, 4, (1, 1), []), (3.5, 4, (1, 1), []),
            (3, 3, (0, 1), []), (3, 3, (1, 1), [(1, 1)]),
            (3, 3, (1, 1), [(2, 2), (2, 2)]),
            (3, 3, (1, 1), [(4, 2)]), (3, 3, (1, 1), [(2.5, 2)]),
            (3, 3, (1, 1), [(1, 2), (2, 1)]),
        ]:
            with self.subTest(rows=rows, cols=cols, dock=dock, blocked=blocked):
                with self.assertRaises(ValueError):
                    validate_layout(rows, cols, dock, blocked)

    def test_random_sizes_densities_and_seed(self):
        for rows, cols, count in [(1, 1, 0), (2, 2, 0), (2, 2, 3), (5, 9, 8),
                                  (20, 20, 100), (20, 20, 390)]:
            with self.subTest(rows=rows, cols=cols, count=count):
                first = random_layout(rows, cols, (1, 1), count, np.random.default_rng(12345))
                second = random_layout(rows, cols, (1, 1), count, np.random.default_rng(12345))
                self.assertEqual(first, second)
                self.assertEqual(len(first), count)
                validate_layout(rows, cols, (1, 1), first)

    def test_random_environment_reset_and_static_episode(self):
        env = gym.make("CleaningRobots-v0", config={"grid_rows": 12, "grid_cols": 12,
                       "obstacle": {"mode": "random", "count": 20}})
        self.addCleanup(env.close)
        obs1, _ = env.reset(seed=57)
        obstacles = env.unwrapped.obstacles
        self.assertEqual(len(env.unwrapped.possible_obstacle_sets), 1)
        for _ in range(5):
            env.step(4)
            self.assertEqual(env.unwrapped.obstacles, obstacles)
        obs2, _ = env.reset(seed=57)
        self.assertEqual(env.unwrapped.obstacles, obstacles)
        np.testing.assert_array_equal(obs1, obs2)
        env.reset(seed=58)
        self.assertNotEqual(env.unwrapped.obstacles, obstacles)
        with self.assertRaises(ValueError):
            env.unwrapped.enumerate_all_states()

    def test_defaults_unchanged(self):
        original = deepcopy(JOURNAL_CONFIG)
        journal = gym.make("CleaningRobots-v0")
        custom = gym.make("CleaningRobots-v0", config={"grid_rows": 3, "grid_cols": 4,
                          "dock_position": [3, 4], "obstacle": {"mode": "fixed", "count": 1, "positions": [[2, 2]]}})
        self.addCleanup(journal.close)
        self.addCleanup(custom.close)
        obs, _ = custom.reset(seed=4)
        self.assertTrue(custom.observation_space.contains(obs))
        self.assertEqual(custom.unwrapped.dock_pos, (3, 4))
        self.assertEqual(JOURNAL_CONFIG, original)
        self.assertEqual(journal.unwrapped.config, original)


if __name__ == "__main__":
    unittest.main()
