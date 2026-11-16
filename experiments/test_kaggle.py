"""Focused regression tests: python -m unittest discover -s experiments -p test_kaggle.py."""
import unittest
import numpy as np
import torch
from experiments.logs.archive.memory.kaggle_100_memory import StandaloneCleaningRobotEnv, TaskConfig, evaluate_model


class EnvTests(unittest.TestCase):
    def make(self, **kwargs):
        env = StandaloneCleaningRobotEnv(TaskConfig(**kwargs))
        env.reset(seed=123)
        return env

    def test_seed_and_deterministic_transitions(self):
        a,b = self.make(),self.make()
        for action in [2,4,1,4,3,0,5,6]:
            x,y = a.step(action),b.step(action)
            np.testing.assert_array_equal(x[0],y[0])
            self.assertEqual(x[1:],y[1:])

    def test_unseen_dirt_not_exposed(self):
        env = self.make()
        obs,mask = env._obs(),env.action_masks()
        env.dirt[(7,7)] = (env.dirt[(7,7)]+1)%4
        np.testing.assert_array_equal(obs,env._obs())
        np.testing.assert_array_equal(mask,env.action_masks())

    def test_memory_persists_and_getter_is_pure(self):
        env = self.make()
        env.pos = (7,7)
        env._sense()
        remembered = env.memory_dirt[env.index[(7,7)]]
        env.pos = env.dock
        for _ in range(110):
            env.step(6)
        self.assertIn((7,7),env.observed)
        self.assertEqual(remembered,env.memory_dirt[env.index[(7,7)]])
        np.testing.assert_array_equal(env._obs(),env._obs())

    def test_masks_and_stay_cost(self):
        env = self.make()
        np.testing.assert_array_equal(env.action_masks(),[False,True,True,False,False,False,True])
        self.assertEqual(env.step(6)[1],-env.config.stay_cost)
        env.battery = 0
        np.testing.assert_array_equal(env.action_masks(),[False,False,False,False,False,True,True])
        env.step(5)
        self.assertEqual(env.battery,5)

    def test_clean_reward_proportional_to_removed_dirt(self):
        rewards = []
        for level in (1,2,3):
            env = self.make()
            env.step(2)
            env.dirt[env.pos] = level
            _,reward,_,_,info = env.step(4)
            self.assertEqual(info['dirt_removed'],1)
            rewards.append(reward)
        self.assertEqual(rewards,[4.9]*3)

    def test_success_and_time_limit_distinct(self):
        env = self.make(max_steps=1)
        _,_,term,trunc,_ = env.step(6)
        self.assertFalse(term)
        self.assertTrue(trunc)
        env = self.make()
        env.step(2)
        env.dirt = dict.fromkeys(env.dirt,0)
        env.dirt[env.pos] = 1
        _,_,term,trunc,info = env.step(4)
        self.assertTrue(term)
        self.assertFalse(trunc)
        self.assertTrue(info['is_success'])

    def test_depletion_does_not_recharge_or_terminate(self):
        env = self.make()
        env.battery = 1
        _,_,term,trunc,info = env.step(2)
        self.assertTrue(info['battery_depleted'])
        self.assertEqual(env.pos,env.dock)
        self.assertEqual(env.battery,0)
        self.assertFalse(term or trunc)
        self.assertIn((1,2),env.visited)

    def test_eval_preserves_rng_and_records_all_actions(self):
        class RandomMaskedPolicy:
            def predict(self,obs,deterministic,action_masks):
                weights = torch.tensor(action_masks,dtype=torch.float32)
                return torch.multinomial(weights,1).numpy().ravel(),None
        torch.manual_seed(77)
        before = torch.get_rng_state().clone()
        config = TaskConfig(max_steps=12)
        first,rows = evaluate_model(RandomMaskedPolicy(),config,[1,2,3])
        self.assertTrue(torch.equal(before,torch.get_rng_state()))
        second,_ = evaluate_model(RandomMaskedPolicy(),config,[1,2,3])
        self.assertEqual(first,second)
        for row in rows:
            self.assertEqual(row['steps'],sum(row[a] for a in StandaloneCleaningRobotEnv.ACTIONS))
            self.assertLessEqual(row['coverage'],1)
            self.assertLessEqual(row['observed_coverage'],1)
            self.assertEqual(row['invalid_actions'],0)


if __name__ == '__main__':
    unittest.main()
