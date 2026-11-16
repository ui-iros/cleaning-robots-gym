import unittest
import numpy as np
from experiments.kaggle_stage2 import ContinuousCleaningEnv, TaskConfig


class DynamicTests(unittest.TestCase):
    def env(self,**kwargs):
        e=ContinuousCleaningEnv(TaskConfig(**kwargs))
        e.reset(seed=123)
        return e

    def test_local_only_and_continuous(self):
        e=self.env()
        self.assertEqual(e._obs().shape,(14,))
        self.assertFalse(hasattr(e,'action_masks'))
        self.assertFalse(hasattr(e,'memory_dirt'))
        self.assertTrue(any(d!=int(d) for d in e.dirt.values()))
        before=e._obs().copy()
        e.dirt[(4,4)]=2.345
        np.testing.assert_array_equal(before,e._obs())
        e.pos=(4,4)
        self.assertAlmostEqual(float(e._obs()[3]),2*(2+2.345)/5-1,places=6)

    def test_dock_distance_physical_axes_and_scaling(self):
        e=self.env(grid_size=7)
        e.pos=(7,7)
        np.testing.assert_array_equal(e._relative_dock(),[-3,3])
        e.pos=(2,3)
        np.testing.assert_array_equal(e._relative_dock(),[-1,1])
        e.pos=e.dock
        np.testing.assert_array_equal(e._relative_dock(),[0,0])

    def test_seeded_stochastic_replay(self):
        a,b=self.env(),self.env()
        for action in [1,4,2,4,0,3,5,6]*10:
            x,y=a.step(action),b.step(action)
            np.testing.assert_array_equal(x[0],y[0])
            self.assertEqual(x[1:],y[1:])

    def test_movement_slip_and_uniform_energy(self):
        e=self.env(movement_success_probability=0.)
        _,_,_,_,info=e.step(2)
        self.assertEqual(e.pos,e.dock)
        self.assertTrue(info['slipped'])
        self.assertTrue(98.8<=e.battery<=99.2)
        self.assertEqual(info['reward_parts']['move'],-.05)

    def test_clean_then_exogenous_and_local_reward(self):
        e=self.env(cleaning_amount=(1.,1.),dirt_increment=(.1,.1),dirt_weights=(1.,.6,.3,0.))
        e.pos=(1,2)
        e.dirt[e.pos]=.5
        before=sum(e.dirt.values())
        _,r,_,_,info=e.step(4)
        self.assertAlmostEqual(e.dirt[e.pos],.1)  # cleaned to 0 then clean-category increment
        self.assertAlmostEqual(info['dirt_removed'],.5)
        self.assertAlmostEqual(info['reward_parts']['clean'],15*.5/3-.1)
        self.assertAlmostEqual(sum(e.dirt.values()),before-.5+info['exogenous_added'])
        self.assertAlmostEqual(r,sum(info['reward_parts'].values()))
        self.assertAlmostEqual(info['reward_parts']['global_cleanliness'],10*(before-sum(e.dirt.values()))/(3*13))

    def test_continuing_even_when_clean_and_negative_stay(self):
        e=self.env(max_steps=2,dirt_increment=(0.,0.))
        e.dirt=dict.fromkeys(e.dirt,0.)
        _,r,term,trunc,_=e.step(6)
        self.assertEqual(r,-1)
        self.assertFalse(term or trunc)
        self.assertLess(e.battery,100)
        _,_,term,trunc,_=e.step(6)
        self.assertFalse(term)
        self.assertTrue(trunc)

    def test_depletion_relocates_without_reset_or_charge(self):
        e=self.env(movement_success_probability=1.,dirt_increment=(0.,0.))
        e.battery=.1
        initial=dict(e.dirt)
        _,_,term,_,info=e.step(2)
        self.assertTrue(info['battery_depleted'])
        self.assertEqual(e.pos,e.dock)
        self.assertEqual(e.battery,0)
        self.assertEqual(e.dirt,initial)
        self.assertFalse(term)
        e.step(5)
        self.assertTrue(4<=e.battery<=6)

    def test_dynamics_on_every_step_and_dock_exclusion(self):
        e=self.env(dirt_increment=(.02,.02))
        e.dirt=dict.fromkeys(e.dirt,0.)
        e.step(6)
        self.assertTrue(all(d==.02 for d in e.dirt.values()))
        self.assertNotIn(e.dock,e.dirt)
        self.assertTrue(all(p not in e.dirt for p in e.obstacles))


if __name__=='__main__':
    unittest.main()
