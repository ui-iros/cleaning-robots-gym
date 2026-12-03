import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
import torch
from experiments.stage1_debug import DebugSession, snapshot_environment, state_record, resolve_run_directory
from experiments.logs.archive.memory.kaggle_100_memory import StandaloneCleaningRobotEnv, TaskConfig

ROOT = Path(__file__).parent/'logs/memory/stage1_static_discrete_deterministic'


class DebugTests(unittest.TestCase):
    def setUp(self):
        self.session = DebugSession(ROOT/'7x7/verified_200ep_seed123_memory_masked')

    def tearDown(self):
        self.session.close()

    def test_snapshot_matches_training_environment(self):
        for grid in [4,7]:
            env,manifest = snapshot_environment(ROOT/f'{grid}x{grid}/verified_200ep_seed123_memory_masked')
            original = StandaloneCleaningRobotEnv(TaskConfig(**manifest['config']))
            x,_ = env.reset(seed=42)
            y,_ = original.reset(seed=42)
            np.testing.assert_array_equal(x,y)
            for action in [2,4,1,4,6,5,3,0]*4:
                x,y = env.step(action),original.step(action)
                np.testing.assert_array_equal(x[0],y[0])
                self.assertEqual(x[1:],y[1:])

    def test_inspection_does_not_change_state_or_rng(self):
        s = self.session
        before = state_record(s.env)
        obs,rng,global_rng = s.obs.copy(),s.rng.clone(),torch.get_rng_state().clone()
        record = s.inspect()
        self.assertEqual(before,state_record(s.env))
        np.testing.assert_array_equal(obs,s.obs)
        self.assertTrue(torch.equal(rng,s.rng))
        self.assertTrue(torch.equal(global_rng,torch.get_rng_state()))
        self.assertAlmostEqual(sum(a['probability'] for a in record['alternatives']),1,places=5)
        for a in record['alternatives']:
            self.assertAlmostEqual(a['immediate_reward'],sum(a['reward_parts'].values()))
            if not a['allowed']:
                self.assertEqual(a['probability'],0)

    def test_undo_replays_exact_sample(self):
        s = self.session
        first = s.advance()
        s.back()
        self.assertEqual(first,s.advance())
        s.reset()
        self.assertEqual(first,s.advance())

    def test_real_reward_audit_and_serialization(self):
        s = self.session
        for _ in range(30):
            if s.finished:
                break
            r = s.advance()
            self.assertAlmostEqual(r['reward'],sum(r['reward_parts'].values()))
            self.assertEqual(r['observation_after'],s.obs.tolist())
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'trace.json'
            s.export(path)
            data = json.loads(path.read_text())
            self.assertEqual(len(data['trace']),len(s.trace))
            self.assertEqual(data['summary']['horizon'],2000)
            self.assertEqual(data['summary']['loaded_checkpoint_timesteps'],400000)

    def test_manual_invalid_action_is_explicit(self):
        r = self.session.advance(manual='N')
        self.assertEqual(r['control'],'manual')
        self.assertTrue(r['info']['bump'])
        self.assertFalse(r['mask'][0])

    def test_nested_and_relocated_checkpoint_metadata(self):
        with tempfile.TemporaryDirectory() as folder:
            run = Path(folder)/'run'
            checkpoint = run/'checkpoints'/'iteration_100.zip'
            checkpoint.parent.mkdir(parents=True)
            checkpoint.write_bytes(b'path-discovery-only')
            (run/'manifest.json').write_text(json.dumps({'algorithm':'MaskablePPO','task':'episodic_all_clean'}))
            (run/'source_snapshot.py').write_text('# path discovery fixture')
            self.assertEqual(resolve_run_directory(checkpoint),(checkpoint.resolve(),run.resolve()))
            moved = Path(folder)/'downloaded.zip'
            moved.write_bytes(b'path-discovery-only')
            self.assertEqual(resolve_run_directory(moved,run),(moved.resolve(),run.resolve()))
            with self.assertRaisesRegex(ValueError,'ZIP alone'):
                resolve_run_directory(moved)

    def test_configuration_follows_zip_not_filename(self):
        s = DebugSession(ROOT/'4x4/verified_200ep_seed123_memory_masked/last_model.zip')
        self.assertEqual(s.env.rows,4)
        self.assertEqual(s.env.max_steps,500)
        self.assertEqual(s.obs.shape,(78,))
        self.assertEqual(self.session.obs.shape,(210,))
        s.close()

    def test_new_local_ppo_snapshot_and_undo(self):
        path = Path(__file__).parent/'logs/no_memory/stage1_static_discrete_deterministic/4x4/smoke_only_2048steps_h32'
        s = DebugSession(path)
        try:
            self.assertEqual(s.obs.shape,(14,))
            self.assertFalse(s.masked)
            self.assertFalse(s.summary()['memory'])
            self.assertTrue(all(s.inspect()['mask']))
            first = s.advance()
            s.back()
            self.assertEqual(first,s.advance())
        finally:
            s.close()


class KaggleViewerCompatibilityTests(unittest.TestCase):
    def test_cross_python_kaggle_checkpoint_loads_for_inference(self):
        path = (Path(__file__).parent/'logs/kaggle/stage1_4x4_seed0_v1/stage1/4x4/'
                'map2026_seed0_h500_2m/last_model.zip')
        if not path.exists():
            self.skipTest('Downloaded Kaggle checkpoint is not available')
        s = DebugSession(path,seed=2026)
        try:
            self.assertEqual(s.model.num_timesteps,2000896)
            self.assertEqual(s.summary()['completed_training_episodes'],4000)
            json.dumps(s.summary())
            self.assertEqual(s.inspect()['argmax'],'Stay')
            self.assertEqual(s.advance(mode='argmax')['action'],'Stay')
            with tempfile.TemporaryDirectory() as folder:
                export = Path(folder)/'trace.json'
                s.export(export)
                self.assertEqual(json.loads(export.read_text())['trace'][0]['action'],'Stay')
        finally:
            s.close()


if __name__ == '__main__':
    unittest.main()
