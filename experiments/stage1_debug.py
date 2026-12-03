"""Exact stage-1 checkpoint loading and inspectable rollouts (no GUI dependency)."""
from __future__ import annotations
import ast
import csv
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import sys
import types

import gymnasium as gym
import numpy as np


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def json_safe(value):
    """Convert model metadata to stable, human-readable JSON values."""
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if isinstance(value, type):
        return f'{value.__module__}.{value.__qualname__}'
    return str(value)


def stage1_manifest(model_path):
    path = Path(model_path)
    path = path/'best_model.zip' if path.is_dir() else path
    manifest = path.parent/'manifest.json'
    if manifest.exists() and read_json(manifest).get('algorithm') == 'MaskablePPO':
        return manifest
    return None


def resolve_run_directory(model_path, run_dir=None):
    """Find metadata beside a ZIP or above a nested checkpoint directory."""
    path = Path(model_path).expanduser().resolve()
    if path.is_dir():
        path /= 'best_model.zip'
    if not path.is_file() or path.suffix.lower() != '.zip':
        raise ValueError(f'Model ZIP not found: {path}')
    candidates = [Path(run_dir).expanduser().resolve()] if run_dir else list(path.parents)[:3]
    for folder in candidates:
        manifest_file = folder/'manifest.json'
        if not manifest_file.is_file():
            continue
        manifest = read_json(manifest_file)
        if (manifest.get('algorithm'),manifest.get('task')) not in (
                ('MaskablePPO','episodic_all_clean'),('PPO','episodic_all_clean'),('PPO','continuing_cleanliness')):
            raise ValueError(f'Unsupported experiment format in {manifest_file}. '
                             'This debugger supports static PPO/MaskablePPO and dynamic continuous PPO snapshot runs; '
                             'other runners need an explicit environment adapter.')
        if not (folder/'source_snapshot.py').is_file():
            raise ValueError(f'Missing source_snapshot.py in {folder}; keep the training snapshot with the run metadata.')
        return path,folder
    raise ValueError('Cannot infer the training environment from a ZIP alone. Keep manifest.json and '
                     'source_snapshot.py beside it (or in its parent run folder), or pass --run-dir. '
                     'Legacy results.json without a verified source snapshot is not enough for exact replay.')


def snapshot_environment(run_dir):
    """Load only the two environment definitions, never the training entrypoint.

    Snapshots are executable Python from a local experiment and must be trusted
    just like the checkpoint. Hash verification detects accidental source drift.
    """
    folder = Path(run_dir)
    manifest = read_json(folder/'manifest.json')
    source = (folder/'source_snapshot.py').read_bytes()
    digest = hashlib.sha256(source).hexdigest()
    if digest != manifest.get('source_sha256'):
        raise ValueError('Source snapshot hash mismatch; cannot verify training environment')
    tree = ast.parse(source.decode('utf-8-sig'))
    env_class = manifest.get('environment_class','StandaloneCleaningRobotEnv')
    if env_class not in ('StandaloneCleaningRobotEnv','ContinuousCleaningEnv'):
        raise ValueError('Unsupported environment class in manifest')
    definitions = [n for n in tree.body if isinstance(n,ast.ClassDef)
                   and n.name in ('TaskConfig',env_class)]
    if len(definitions) != 2:
        raise ValueError('Snapshot does not contain the supported stage-1 environment')
    module_name = '_cleaning_stage1_'+digest
    if module_name not in sys.modules:
        from dataclasses import dataclass
        module = types.ModuleType(module_name)
        module.__dict__.update(gym=gym,np=np,spaces=gym.spaces,dataclass=dataclass)
        sys.modules[module_name] = module
        try:
            exec(compile(ast.Module(body=definitions,type_ignores=[]),str(folder/'source_snapshot.py'),'exec'),module.__dict__)
        except Exception:
            del sys.modules[module_name]
            raise
    module = sys.modules[module_name]
    return getattr(module,env_class)(module.TaskConfig(**manifest['config'])), manifest


def inference_load_overrides(manifest):
    """Replace serialized training schedules that are irrelevant to inference.

    Cloudpickle functions saved by a newer Python runtime may not deserialize on
    an older local Python.  SB3 accepts these replacements before unpickling the
    saved data; model parameters and policy outputs are not modified.
    """
    arguments = manifest.get('arguments', {})
    learning_rate = float(arguments.get(
        'final_learning_rate', arguments.get('learning_rate', 3e-4)))
    clip_range = float(arguments.get('clip_range', .2))
    return {
        'learning_rate': learning_rate,
        'lr_schedule': lambda _remaining: learning_rate,
        'clip_range': clip_range,
    }


def state_record(env):
    return dict(position=list(env.pos),battery=env.battery,step=env.steps,
                total_dirt=sum(env.dirt.values()),depletions=env.depletions,
                dirt={f'{r},{c}':v for (r,c),v in env.dirt.items()},
                observed=[list(p) for p in sorted(getattr(env,'observed',set()))],
                visited=[list(p) for p in sorted(getattr(env,'visited',set()))])


def reward_parts(before, after, action, info):
    """Audit the stage-1 reward from the actual before/after transition."""
    if 'reward_parts' in info:
        return dict(info['reward_parts'])
    c = before.config
    parts = {}
    if action < 4:
        parts['movement'] = -c.move_cost
        if info['bump']:
            parts['collision'] = -c.collision_cost
    elif action == 4:
        parts['clean_cost'] = -c.clean_cost
        parts['dirt_removed'] = c.clean_reward_per_unit*info['dirt_removed']
        if info['invalid_action']:
            parts['invalid_clean'] = -c.invalid_cost
    elif action == 5:
        parts['charge_cost'] = -c.charge_cost
        if info['invalid_action']:
            parts['invalid_charge'] = -c.invalid_cost
    else:
        parts['stay'] = -c.stay_cost
    parts['new_visit'] = c.visit_bonus*len(after.visited-before.visited)
    parts['new_observation'] = c.observe_bonus*len(after.observed-before.observed)
    if info['battery_depleted']:
        parts['relocation'] = -c.relocation_cost
    if c.reward_mode == 'remaining':
        parts['remaining_dirt'] = -.1*sum(after.dirt.values())/(3*len(after.cleanable_cells))
    if sum(after.dirt.values()) == 0 and sum(before.dirt.values()) > 0:
        parts['completion'] = c.completion_bonus
    return parts


class DebugSession:
    def __init__(self, model_path, seed=1000000, policy_seed=4242, run_dir=None, spawn_probability=None):
        import torch
        from sb3_contrib import MaskablePPO
        from stable_baselines3 import PPO
        torch.set_num_threads(1)
        self.path,self.run_dir = resolve_run_directory(model_path,run_dir)
        self.env,self.manifest = snapshot_environment(self.run_dir)
        self.viewer_overrides = {}
        if spawn_probability is not None:
            from dataclasses import replace
            if not 0 <= spawn_probability <= 1:
                raise ValueError('Spawn probability must be between 0 and 1')
            if hasattr(self.env.config,'dirt_spawn_probability'):
                self.env.config = replace(self.env.config,dirt_spawn_probability=spawn_probability)
            else:
                self.viewer_overrides['static_viewer_spawn'] = True
            self.viewer_overrides['dirt_spawn_probability'] = spawn_probability
        self.masked = self.manifest['algorithm']=='MaskablePPO'
        self.model = (MaskablePPO if self.masked else PPO).load(
            self.path, device='cpu', custom_objects=inference_load_overrides(self.manifest))
        if self.model.observation_space != self.env.observation_space or self.model.action_space != self.env.action_space:
            raise ValueError('Checkpoint spaces do not match the saved environment')
        self.results = read_json(self.run_dir/'results.json') if (self.run_dir/'results.json').exists() else {}
        self.best = read_json(self.run_dir/'best_checkpoint.json') if (self.run_dir/'best_checkpoint.json').exists() else {}
        self.seed,self.policy_seed = seed,policy_seed
        self.reset()

    def reset(self, seed=None, policy_seed=None):
        import torch
        self.seed = self.seed if seed is None else int(seed)
        self.policy_seed = self.policy_seed if policy_seed is None else int(policy_seed)
        if self.seed < 0 or self.policy_seed < 0:
            raise ValueError('Seeds must be nonnegative')
        self.obs,_ = self.env.reset(seed=self.seed)
        self.rng = torch.Generator(device='cpu').manual_seed(self.policy_seed).get_state()
        self.trace,self.undo = [],[]
        self.total_reward = 0.
        self.finished = self.manifest['task']=='episodic_all_clean' and sum(self.env.dirt.values())==0

    def inspect(self):
        import torch
        masks = self.env.action_masks() if self.masked else np.ones(len(self.env.ACTIONS),dtype=bool)
        with torch.no_grad():
            obs_tensor,_ = self.model.policy.obs_to_tensor(self.obs)
            raw = self.model.policy.get_distribution(obs_tensor).distribution.probs[0].cpu().numpy()
            masked = (self.model.policy.get_distribution(obs_tensor,action_masks=masks).distribution.probs[0].cpu().numpy()
                      if self.masked else raw.copy())
            value = float(self.model.policy.predict_values(obs_tensor).item())
        visible = []
        for dr,dc in self.env.LOCAL_OFFSETS:
            p = (self.env.pos[0]+dr,self.env.pos[1]+dc)
            if self.env.dirt.get(p,0)>0:
                visible.append(dict(cell=list(p),dirt=self.env.dirt[p],current=p==self.env.pos))
        alternatives = []
        for a,name in enumerate(self.env.ACTIONS):
            reason = 'valid' if self.masked else 'unmasked policy: all actions selectable'
            if not masks[a]:
                if a < 4:
                    reason = 'battery empty' if self.env.battery == 0 else 'wall or obstacle'
                elif a == 4:
                    reason = 'battery below 2' if self.env.battery < 2 else 'current cell has no dirt (or dock)'
                elif a == 5:
                    reason = 'away from dock' if self.env.pos != self.env.dock else 'battery full'
            clone = deepcopy(self.env)
            _,r,term,trunc,info = clone.step(a)
            parts = reward_parts(self.env,clone,a,info)
            if not np.isclose(sum(parts.values()),r):
                raise ValueError('Reward audit mismatch: snapshot reward formula is unsupported')
            alternatives.append(dict(action=name,allowed=bool(masks[a]),mask_reason=reason,raw_probability=float(raw[a]),
                                     probability=float(masked[a]),immediate_reward=r,reward_parts=parts,
                                     next_position=list(clone.pos),next_battery=clone.battery,
                                     dirt_removed=info['dirt_removed'],depleted=info['battery_depleted']))
        return dict(before=state_record(self.env),observation_before=self.obs.tolist(),
                    visible_dirty=visible,value_estimate=value,alternatives=alternatives,
                    mask=masks.tolist(),argmax=self.env.ACTIONS[int(np.argmax(masked))])

    def advance(self, mode='sampled', manual=None):
        import torch
        if self.finished:
            return None
        if mode not in ('sampled','argmax'):
            raise ValueError('Policy mode must be sampled or argmax')
        record = self.inspect()
        self.undo.append((deepcopy(self.env),self.obs.copy(),self.rng.clone(),self.total_reward))
        before = deepcopy(self.env)
        if manual is None:
            with torch.random.fork_rng(devices=[]):
                torch.set_rng_state(self.rng)
                kwargs = {'action_masks':self.env.action_masks()} if self.masked else {}
                action,_ = self.model.predict(self.obs,deterministic=mode=='argmax',**kwargs)
                self.rng = torch.get_rng_state().clone()
            action = int(np.asarray(action).item())
        else:
            action = self.env.ACTIONS.index(manual)
        self.obs,reward,term,trunc,info = self.env.step(action)
        if self.viewer_overrides.get('static_viewer_spawn'):
            # Viewer-only static->occasional dirt adapter. The checkpoint and
            # training environment remain unchanged; new dirt is level 1.
            for cell in self.env.cleanable_cells:
                if self.env.dirt[cell] == 0 and self.env.np_random.random() < self.viewer_overrides['dirt_spawn_probability']:
                    self.env.dirt[cell] = 1
            self.obs = self.env._obs()
        parts = reward_parts(before,self.env,action,info)
        if not np.isclose(sum(parts.values()),reward):
            raise ValueError('Actual reward does not match reward audit')
        self.total_reward += reward
        self.finished = term or trunc
        record.update(action=self.env.ACTIONS[action],control='manual' if manual else mode,
                      reward=reward,reward_parts=parts,after=state_record(self.env),
                      observation_after=self.obs.tolist(),terminated=term,truncated=trunc,
                      info=info,total_reward=self.total_reward,
                      skipped_current=before.dirt.get(before.pos,0)>0 and action!=4)
        self.trace.append(record)
        return record

    def back(self):
        if not self.undo:
            return
        self.env,self.obs,self.rng,self.total_reward = self.undo.pop()
        self.trace.pop()
        self.finished = False

    def summary(self):
        episodes = 0
        for path in self.run_dir.glob('train_*.monitor.csv'):
            with path.open(encoding='utf-8') as f:
                next(f)
                episodes += sum(1 for _ in csv.DictReader(f))
        if not episodes:
            episodes = self.results.get('completed_episodes', 0)
        return dict(model=str(self.path),run_directory=str(self.run_dir),model_sha256=hashlib.sha256(self.path.read_bytes()).hexdigest(),
                    source_sha256=self.manifest['source_sha256'],source_verified=True,
                    algorithm=self.manifest['algorithm'],observation_features=int(self.env.observation_space.shape[0]),
                    memory=self.manifest.get('memory',self.manifest['config'].get('observation')=='memory'),
                    action_masking=self.masked,
                    loaded_checkpoint_timesteps=self.model.num_timesteps,
                    training_actual_timesteps=self.results.get('actual_timesteps'),
                    completed_training_episodes=episodes,
                    configured_training_budget=self.manifest['arguments'].get('timesteps'),
                    horizon=self.env.max_steps,training_seed=self.manifest['arguments'].get('seed'),
                    best_checkpoint_validation=self.best,config=self.manifest['config'],
                    viewer_overrides=self.viewer_overrides,
                    ppo={k:getattr(self.model,k) for k in ('n_steps','batch_size','n_epochs','gamma','gae_lambda',
                                                         'ent_coef','max_grad_norm','target_kl','learning_rate')},
                    policy_kwargs=json_safe(self.model.policy_kwargs),evaluations=self.results.get('evaluations',{}),
                    note='Single-episode sampling is reproducible here; its RNG sequence differs from batched test evaluation.')

    def export(self, path):
        data = dict(schema_version=1,summary=self.summary(),environment_seed=self.seed,
                    policy_seed=self.policy_seed,trace=self.trace)
        Path(path).write_text(json.dumps(json_safe(data),indent=2),encoding='utf-8')

    def close(self):
        self.env.close()
