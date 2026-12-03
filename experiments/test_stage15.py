import unittest
from copy import deepcopy

import numpy as np

import experiments.kaggle_stage15 as runner


class Stage15MovementTests(unittest.TestCase):
    def env(self, p):
        env = runner.StandaloneCleaningRobotEnv(
            runner.TaskConfig(movement_success_probability=p))
        env.reset(seed=123)
        return env

    def test_p_one_preserves_deterministic_baseline(self):
        a = self.env(1.0)
        b = deepcopy(a)
        b.np_random = np.random.default_rng(999)
        for action in [2, 1, 0, 3] * 8:
            x, y = a.step(action), b.step(action)
            np.testing.assert_array_equal(x[0], y[0])
            self.assertEqual(x[1:], y[1:])

    def test_zero_move_success_is_rejected(self):
        with self.assertRaises(ValueError):
            self.env(0.0)

    def test_seeded_slip_replays_exactly(self):
        a = self.env(.9)
        b = self.env(.9)
        for action in [2, 1, 0, 3] * 20:
            x, y = a.step(action), b.step(action)
            np.testing.assert_array_equal(x[0], y[0])
            self.assertEqual(x[1:], y[1:])

    def test_only_movement_is_stochastic(self):
        env = self.env(.9)
        initial_dirt = dict(env.dirt)
        for _ in range(20):
            _, _, _, _, info = env.step(6)
            self.assertEqual(info['exogenous_added'], 0)
        self.assertEqual(env.dirt, initial_dirt)

    def test_cli_exposes_transition_and_evaluation_counts(self):
        from unittest.mock import patch
        with patch.object(runner, 'run') as run:
            runner.main(['--move-success', '.95', '--validation-episodes', '8',
                         '--eval-episodes', '20'])
            args = run.call_args.args[0]
            self.assertEqual(args.move_success, .95)
            self.assertEqual((args.validation_episodes, args.eval_episodes), (8, 20))


if __name__ == '__main__':
    unittest.main()
