import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from copy import deepcopy
import numpy as np
import experiments.kaggle_stage1 as runner
from experiments.kaggle_stage1 import StandaloneCleaningRobotEnv, TaskConfig


class LocalStaticTests(unittest.TestCase):
    def env(self, **kwargs):
        e = StandaloneCleaningRobotEnv(TaskConfig(**kwargs))
        e.reset(seed=123)
        return e

    def test_local_observation_has_no_history_or_unseen_map(self):
        for size in (4, 7):
            e = self.env(grid_size=size)
            self.assertEqual(e._obs().shape, (14,))
            for name in ('observed', 'visited', 'memory_dirt', 'action_masks'):
                self.assertFalse(hasattr(e, name))
            obs = e._obs().copy()
            e.dirt[(size,size)] = (e.dirt[(size,size)]+1)%4
            np.testing.assert_array_equal(obs, e._obs())
            e.pos = (size,size)
            np.testing.assert_array_equal(e._relative_dock(), [-3,3])

    def test_transitions_independent_of_rng_and_dirt_remains_discrete(self):
        a = self.env()
        b = deepcopy(a)
        b.np_random = np.random.default_rng(999)
        for action in [2,4,4,1,4,0,3,5,6]*8:
            x,y = a.step(action), b.step(action)
            np.testing.assert_array_equal(x[0], y[0])
            self.assertEqual(x[1:], y[1:])
            self.assertTrue(all(d == int(d) and 0 <= d <= 3 for d in a.dirt.values()))
            self.assertEqual(x[4]['exogenous_added'], 0)

    def test_exact_reward_without_exploration_or_completion_bonus(self):
        e = self.env()
        e.dirt = dict.fromkeys(e.dirt, 0)
        e.pos = (1,2)
        e.dirt[e.pos] = 1
        _,r,term,trunc,info = e.step(4)
        self.assertTrue(term)
        self.assertFalse(trunc)
        self.assertAlmostEqual(r, 5-.1+10/(3*len(e.cleanable_cells)))
        self.assertAlmostEqual(sum(info['reward_parts'].values()), r)
        _,r,_,_,_ = e.step(6)
        self.assertEqual(r,-1)

    def test_static_growth_and_time_limit(self):
        e = self.env(max_steps=2)
        dirt = dict(e.dirt)
        e.step(6)
        _,_,term,trunc,_ = e.step(6)
        self.assertEqual(dirt,e.dirt)
        self.assertFalse(term)
        self.assertTrue(trunc)

    def test_no_special_collision_penalty(self):
        e = self.env()
        _,blocked_reward,_,_,_ = e.step(0)
        _,move_reward,_,_,_ = e.step(2)
        self.assertEqual(blocked_reward,move_reward)
        self.assertEqual(move_reward,-.05)

    def test_config_cannot_enable_stochastic_or_continuous_dirt(self):
        for kwargs in ({'movement_success_probability':.9}, {'dirt_increment':(0,.02)},
                       {'cleaning_amount':(.5,.5)}, {'move_energy':(.8,1.2)}):
            with self.assertRaises(ValueError):
                self.env(**kwargs)

    def test_notebook_args_and_objective(self):
        with patch.object(runner,'run') as run:
            runner.main(['--objective','discounted','--grid','7','--timesteps','2000000',
                         '--seed','123','--eval-episodes','100','--ipython-extra','value'])
            args = run.call_args.args[0]
            self.assertEqual((args.grid,args.objective,args.timesteps),(7,'discounted',2000000))

    def test_pasted_notebook_source_is_archived(self):
        from types import SimpleNamespace
        cell = Path(runner.__file__).read_text(encoding='utf-8')
        shell = SimpleNamespace(history_manager=SimpleNamespace(input_hist_raw=['',cell]),
                                transform_cell=lambda raw:raw)
        original = runner.__dict__.pop('__file__')
        try:
            with tempfile.TemporaryDirectory() as temp, patch.object(runner,'get_ipython',return_value=shell,create=True):
                digest = runner.snapshot_source(Path(temp))
                self.assertEqual(len(digest),64)
                self.assertEqual((Path(temp)/'source_snapshot.py').read_text(encoding='utf-8'),cell)
        finally:
            runner.__file__ = original


if __name__ == '__main__':
    unittest.main()
