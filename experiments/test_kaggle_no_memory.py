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

    def test_observation_mode_shapes_and_global_feature(self):
        local = self.env(observation_mode='local')
        current = self.env(observation_mode='global_current')
        combined = self.env(observation_mode='local_global')
        progressive = self.env(observation_mode='local_global_stagnation', stagnation_beta=1)
        self.assertEqual(local._obs().shape, (14,))
        self.assertEqual(current._obs().shape, (7,))
        self.assertEqual(combined._obs().shape, (15,))
        self.assertEqual(progressive._obs().shape, (16,))
        np.testing.assert_array_equal(combined._obs()[:12], local._obs()[:12])
        np.testing.assert_array_equal(combined._obs()[-2:], local._obs()[-2:])
        expected = 2*(1-sum(combined.dirt.values())/(3*len(combined.cleanable_cells)))-1
        self.assertAlmostEqual(combined._obs()[12], expected)
        self.assertEqual(progressive._obs()[13], -1)

    def test_progressive_remaining_penalty_is_markov_and_bounded(self):
        e = self.env(observation_mode='local_global_stagnation', reward_mode='remaining',
                     stagnation_beta=2, stagnation_cap=2)
        _, first, _, _, _ = e.step(6)
        self.assertEqual(e.steps_since_clean, 1)
        self.assertEqual(e._obs()[13], 0)
        _, second, _, _, _ = e.step(6)
        self.assertEqual(e.steps_since_clean, 2)
        self.assertEqual(e._obs()[13], 1)
        self.assertLess(second, first)
        _, third, _, _, _ = e.step(6)
        self.assertEqual(e.steps_since_clean, 2)
        self.assertAlmostEqual(third, second)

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
        self.assertFalse(term)
        self.assertFalse(trunc)
        self.assertAlmostEqual(r, 5-.1+10/(3*len(e.cleanable_cells)))
        self.assertAlmostEqual(sum(info['reward_parts'].values()), r)
        _,r,_,_,_ = e.step(6)
        self.assertEqual(r,0)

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

    def test_notebook_args_and_defaults(self):
        with patch.object(runner, 'run') as run:
            runner.main(['--seed', '9', '-f', 'kernel.json'])
            args = run.call_args.args[0]
            self.assertEqual((args.grid, args.seed, args.map_seed), (4, 9, 2026))
            self.assertEqual((args.stay_cost,args.blocked_move_penalty,
                              args.ent_coef,args.final_ent_coef),(0.,0.,.03,None))
            self.assertEqual((args.away_charge_penalty,args.final_learning_rate),(2.,1e-5))
        with self.assertRaises(SystemExit), patch.object(runner, 'run'):
            runner.main(['--typo', 'value'])

    def test_tuning_arguments_are_explicit(self):
        with patch.object(runner,'run') as run:
            runner.main(['--stay-cost','.1','--blocked-move-penalty','.5',
                         '--away-charge-penalty','10','--ent-coef','.003',
                         '--final-learning-rate','0'])
            args = run.call_args.args[0]
            self.assertEqual((args.stay_cost,args.blocked_move_penalty,
                              args.ent_coef,args.final_ent_coef),(.1,.5,.003,None))
            self.assertEqual((args.away_charge_penalty,args.final_learning_rate),(10.,0.))
        for bad in ('-.1','.004','nan'):
            with self.assertRaises(SystemExit), patch.object(runner,'run'):
                runner.main(['--ent-coef','.003','--final-ent-coef',bad])
        with self.assertRaises(SystemExit), patch.object(runner,'run'):
            runner.main(['--blocked-move-penalty','-.1'])
        with self.assertRaises(SystemExit), patch.object(runner,'run'):
            runner.main(['--away-charge-penalty','-.1'])
        with self.assertRaises(SystemExit), patch.object(runner,'run'):
            runner.main(['--final-learning-rate','-.1'])

    def test_blocked_move_penalty_only_applies_to_blocked_move(self):
        env = self.env(blocked_move_penalty=.5)
        _,blocked_reward,_,_,blocked_info = env.step(0)
        _,move_reward,_,_,move_info = env.step(2)
        self.assertEqual(blocked_reward,-.55)
        self.assertEqual(blocked_info['reward_parts']['blocked_move'],-.5)
        self.assertEqual(move_reward,-.05)
        self.assertEqual(move_info['reward_parts']['blocked_move'],0.)

    def test_entropy_schedule_reaches_zero_on_last_update(self):
        from types import SimpleNamespace
        cb = runner.LearningCurveCallback(TaskConfig(),Path('.'),50,100,2000000,.003,0.)
        cb.model = SimpleNamespace(ent_coef=None)
        cb.num_timesteps = 0
        cb._set_entropy()
        self.assertEqual(cb.model.ent_coef,.003)
        cb.num_timesteps = 1000000
        cb._set_entropy()
        self.assertAlmostEqual(cb.model.ent_coef,.0015)
        cb.num_timesteps = 2000896
        cb._set_entropy()
        self.assertEqual(cb.model.ent_coef,0.)

    def test_fixed_map_across_resets_and_training_seeds(self):
        e = self.env()
        expected = dict(e.dirt)
        for seed in (None, 0, 9, 123):
            e.step(2)
            e.step(4)
            e.reset(seed=seed)
            self.assertEqual(e.dirt, expected)
            self.assertEqual(e.pos, e.dock)
            self.assertEqual(e.battery, 100)

    def test_training_repeats_and_only_saves_last(self):
        import csv
        import torch
        from stable_baselines3 import PPO
        with tempfile.TemporaryDirectory() as temp:
            outputs = []
            for name in ('repeat_a', 'repeat_b'):
                runner.main(['--seed', '3', '--horizon', '32', '--timesteps', '1024',
                             '--n-envs', '2', '--eval-freq', '256', '--mean-window', '4',
                             '--output-root', temp, '--run-name', name])
                outputs.append(Path(temp)/'4x4'/name)
            self.assertEqual((outputs[0]/'learning_curve.csv').read_bytes(),
                             (outputs[1]/'learning_curve.csv').read_bytes())
            self.assertEqual((outputs[0]/'policy_eval.csv').read_bytes(),
                             (outputs[1]/'policy_eval.csv').read_bytes())
            models = [PPO.load(out/'last_model.zip', device='cpu') for out in outputs]
            policy = models[0].policy
            actor = policy.mlp_extractor.policy_net
            critic = policy.mlp_extractor.value_net
            self.assertEqual([(m.in_features, m.out_features) for m in actor
                              if isinstance(m, torch.nn.Linear)], [(14,128), (128,128)])
            self.assertEqual([(m.in_features, m.out_features) for m in critic
                              if isinstance(m, torch.nn.Linear)], [(14,128), (128,128)])
            self.assertFalse({id(p) for p in actor.parameters()} &
                             {id(p) for p in critic.parameters()})
            self.assertEqual(policy.action_net.out_features, 7)
            self.assertEqual(policy.value_net.out_features, 1)
            obs = torch.zeros((2,14))
            distribution = policy.get_distribution(obs)
            self.assertIsInstance(distribution.distribution, torch.distributions.Categorical)
            policy.optimizer.zero_grad()
            (-distribution.log_prob(torch.tensor([0,1])).mean()
             + (policy.predict_values(obs)-1).square().mean()).backward()
            for network in (actor, critic):
                self.assertTrue(any(p.grad is not None and p.grad.abs().sum() > 0
                                    for p in network.parameters()))
            for key, value in models[0].policy.state_dict().items():
                self.assertTrue(torch.equal(value, models[1].policy.state_dict()[key]), key)
            for out in outputs:
                self.assertEqual([f.name for f in out.glob('*.zip')], ['last_model.zip'])
                self.assertTrue((out/'learning_curve.png').is_file())
            with (outputs[0]/'learning_curve.csv').open() as f:
                rows = list(csv.DictReader(f))
            rewards = [float(r['total_reward']) for r in rows]
            for i, row in enumerate(rows):
                self.assertAlmostEqual(float(row['mean_reward']), np.mean(rewards[max(0,i-3):i+1]))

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
