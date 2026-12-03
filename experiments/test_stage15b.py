import unittest
from copy import deepcopy

import numpy as np

from experiments.kaggle_stage15b import StandaloneCleaningRobotEnv, TaskConfig


class Stage15DynamicDirtTests(unittest.TestCase):
    def env(self, **kwargs):
        env = StandaloneCleaningRobotEnv(TaskConfig(**kwargs))
        env.reset(seed=123)
        return env

    def test_zero_spawn_preserves_static_dirt(self):
        env = self.env(movement_success_probability=.9,
                       dirt_spawn_probability=0., dirt_increment=(0., .05))
        expected = dict(env.dirt)
        for _ in range(20):
            _, _, _, _, info = env.step(6)
            self.assertEqual(info['exogenous_added'], 0.)
        self.assertEqual(env.dirt, expected)

    def test_growth_is_continuous_capped_and_excludes_dock(self):
        env = self.env(dirt_spawn_probability=1., dirt_increment=(.05, .05))
        env.dirt = dict.fromkeys(env.dirt, 0.)
        _, _, _, _, info = env.step(6)
        self.assertGreater(info['exogenous_added'], 0.)
        self.assertTrue(all(0. <= d <= 3. for d in env.dirt.values()))
        self.assertTrue(any(0. < d < 1. for d in env.dirt.values()))
        self.assertNotIn(env.dock, env.dirt)

    def test_seeded_dynamic_replay(self):
        a = self.env(movement_success_probability=.9,
                     dirt_spawn_probability=.02, dirt_increment=(0., .05))
        b = deepcopy(a)
        for action in [2, 4, 1, 6, 0, 3] * 30:
            x, y = a.step(action), b.step(action)
            np.testing.assert_array_equal(x[0], y[0])
            self.assertEqual(x[1:], y[1:])

    def test_invalid_growth_parameters_are_rejected(self):
        for kwargs in ({'dirt_spawn_probability': -1.},
                       {'dirt_spawn_probability': 1.1},
                       {'dirt_increment': (-.1, .1)}):
            with self.assertRaises(ValueError):
                self.env(**kwargs)


if __name__ == '__main__':
    unittest.main()
