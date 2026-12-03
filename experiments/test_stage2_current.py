import unittest

import numpy as np

from experiments.kaggle_stage2_current import StandaloneCleaningRobotEnv, TaskConfig


class Stage2DynamicsTests(unittest.TestCase):
    def config(self, **overrides):
        values = dict(
            movement_success_probability=.9,
            dirt_spawn_probability=.01,
            dirt_increment=(0., .05),
            move_energy=(.9, 1.1),
            clean_energy=(1.8, 2.2),
            stay_energy=(.08, .12),
            charge_gain=(4.5, 5.5),
            cleaning_amount=(1., 1.),
        )
        values.update(overrides)
        return TaskConfig(**values)

    def test_seeded_environment_replays_exactly(self):
        a = StandaloneCleaningRobotEnv(self.config())
        b = StandaloneCleaningRobotEnv(self.config())
        np.testing.assert_array_equal(a.reset(seed=123)[0], b.reset(seed=123)[0])
        for action in [2, 1, 4, 3, 6, 5] * 30:
            x, y = a.step(action), b.step(action)
            np.testing.assert_array_equal(x[0], y[0])
            self.assertEqual(x[1:], y[1:])

    def test_energy_noise_is_active_and_bounded(self):
        env = StandaloneCleaningRobotEnv(self.config(dirt_spawn_probability=0.))
        env.reset(seed=321)
        draws = []
        for _ in range(30):
            before = env.battery
            env.step(6)
            draws.append(before - env.battery)
        self.assertTrue(all(.08 <= value <= .12 for value in draws))
        self.assertGreater(np.std(draws), 0.)

    def test_cleaning_stays_deterministic_in_energy_mild(self):
        env = StandaloneCleaningRobotEnv(self.config())
        env.reset(seed=123)
        cell = env.cleanable_cells[0]
        env.pos = cell
        env.dirt[cell] = 2.
        _, _, _, _, info = env.step(4)
        self.assertEqual(info['dirt_removed'], 1.)


if __name__ == '__main__':
    unittest.main()
