"""Standalone static / deterministic / discrete-dirt PPO experiment, WITHOUT memory.
The filename denotes a target, not an achieved 100% success rate.

Kaggle dependency cell: !pip install -q stable-baselines3 gymnasium matplotlib
Run one seed: python kaggle_stage1.py --seed 0 (repeat separately for seeds 0..9).
Paper Section 3 dynamics/rewards, with tuned constants and requested Stay cost.
No memory, recurrent policy, action masks, exploration or completion bonuses.
"""
import argparse
import sys
import csv
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
import platform
import random
from collections import deque
import time
import gymnasium as gym
from gymnasium import spaces
import numpy as np
import torch
import stable_baselines3
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.utils import obs_as_tensor

ROOT = Path(__file__).resolve().parent if '__file__' in globals() else Path.cwd()
LOG_ROOT = ROOT/'logs'/'no_memory'/'stage1_static_discrete_deterministic'


@dataclass
class TaskConfig:
    replay_probability: float = 0.
    charging_curriculum: bool = False
    charge_explore_probability: float = 0.
    low_battery_threshold: float = 0.2
    low_battery_multiplier: float = 1.0
    map_seed: int = 2026  # fixed initial map, independent of training seed
    grid_size: int = 4
    max_steps: int = 500
    dmax: float = 3.
    capacity: float = 100.
    movement_success_probability: float = 1.  # paper p_slip means success, not failure
    move_energy: tuple = (1.,1.)
    clean_energy: tuple = (2.,2.)
    stay_energy: tuple = (.1,.1)
    charge_gain: tuple = (5.,5.)
    cleaning_amount: tuple = (1.,1.)  # same distribution at every dirt level
    dirt_increment: tuple = (0.,0.)  # common base distribution across categories
    dirt_weights: tuple = (1.,.6,.3,0.)  # clean / low / medium / high
    initial_battery: tuple = (100.,100.)  # valid degenerate P_B; subsequent battery is continuous
    initial_dirt_probs: tuple = (.45,.25,.20,.10)
    move_cost: float = .05
    blocked_move_penalty: float = 0.
    stay_cost: float = 0.
    clean_cost: float = .1
    alpha_clean: float = 15.  # alpha_clean * removed / Dmax = 5 * removed
    waste_penalty: float = 2.
    dock_clean_penalty: float = 2.
    charge_cost: float = .05
    full_charge_penalty: float = 2.
    away_charge_penalty: float = 2.
    relocation_cost: float = 60.
    alpha_global: float = 10.
    reward_mode: str = 'progress'  # progress delta or remaining dirt; both trained with discounted PPO
    remaining_exponent: float = 1.  # q<1 emphasizes the final residual dirt without uniformly scaling alpha
    global_completion_bonus: float = 0.  # optional part of the global-cleanliness formula
    observation_mode: str = 'local'  # local: 3x3; global_current: current + global; local_global: 3x3 + global
    stagnation_beta: float = 0.  # progressive multiplier for remaining reward after no cleaning progress
    stagnation_cap: int = 50  # counter cap; the normalized counter is observed in stagnation mode
    near_clean_fraction: float = .05  # diagnostic threshold only; not a transition/reward threshold



def numpy_json_value(value):
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f'Cannot serialize {type(value).__name__}')

class ArrayDirt:
    def __init__(self, values):
        self.keys = tuple(values)
        self.index = {p:i for i,p in enumerate(self.keys)}
        self.data = np.array(list(values.values()), dtype=float)
    def __getitem__(self, p):
        return self.data[self.index[p]]
    def __setitem__(self, p, value):
        self.data[self.index[p]] = value
    def values(self):
        return self.data
    def items(self):
        return zip(self.keys, self.data)
    def get(self, p, default=None):
        return self[p] if p in self.index else default


class StandaloneCleaningRobotEnv(gym.Env):
    ACTIONS = ('N','S','E','W','Clean','Charge','Stay')
    LOCAL_OFFSETS = ((0,0),(-1,0),(0,1),(1,0),(0,-1),(-1,-1),(-1,1),(1,1),(1,-1))
    DELTAS = ((-1,0),(1,0),(0,1),(0,-1))

    def __init__(self, config=None):
        super().__init__()
        self.config = config or TaskConfig()
        c = self.config
        if c.grid_size not in (3,4,7,40,50) or c.max_steps<1 or c.dmax<=0 or c.capacity<=0:
            raise ValueError('Invalid grid, horizon, dirt or battery capacity')
        if (not 0 <= c.movement_success_probability <= 1 or c.stay_cost<0 or
                c.blocked_move_penalty<0):
            raise ValueError('Movement probability must be in [0,1]; action costs must be nonnegative')
        for name in ('move_energy','clean_energy','stay_energy','charge_gain','cleaning_amount','dirt_increment','initial_battery'):
            bounds = getattr(c,name)
            if len(bounds)!=2 or not 0 <= bounds[0] <= bounds[1]:
                raise ValueError(f'Invalid uniform bounds for {name}')
        if c.initial_battery[1]>c.capacity or len(c.dirt_weights)!=4 or min(c.dirt_weights)<0:
            raise ValueError('Invalid initial battery or dirt weights')
        if len(c.initial_dirt_probs)!=4 or min(c.initial_dirt_probs)<0 or not np.isclose(sum(c.initial_dirt_probs),1):
            raise ValueError('Initial dirt probabilities must sum to one')
        if c.reward_mode not in ('progress','remaining'):
            raise ValueError('Unknown reward mode')
        if not np.isfinite(c.remaining_exponent) or c.remaining_exponent <= 0:
            raise ValueError('Remaining exponent must be finite and positive')
        if not np.isfinite(c.global_completion_bonus) or c.global_completion_bonus < 0:
            raise ValueError('Global completion bonus must be finite and nonnegative')
        if c.observation_mode not in ('local','global_current','local_global','local_global_stagnation'):
            raise ValueError('Unknown observation mode')
        if not np.isfinite(c.stagnation_beta) or c.stagnation_beta < 0 or c.stagnation_cap < 1:
            raise ValueError('Stagnation beta must be nonnegative and cap must be positive')
        if (c.dmax != 3 or c.movement_success_probability != 1 or
                c.dirt_increment != (0.,0.) and list(c.dirt_increment) != [0.,0.]):
            raise ValueError('Static variant requires Dmax=3, movement success=1 and no growth')
        for name in ('move_energy','clean_energy','stay_energy','charge_gain','cleaning_amount'):
            if getattr(c,name)[0] != getattr(c,name)[1]:
                raise ValueError(f'{name} must be deterministic')
        if c.cleaning_amount[0] != 1:
            raise ValueError('Discrete cleaning removes one dirt unit')
        if not isinstance(c.map_seed, int) or c.map_seed < 0:
            raise ValueError("map_seed must be a nonnegative integer")
        self.rows = self.cols = c.grid_size
        self.max_steps = c.max_steps
        self.capacity = c.capacity
        self.dock = (1,1)
        self.obstacles = (set() if c.grid_size==3 else
                          {(2,3),(3,2)} if c.grid_size==4 else
                          {(2,4),(3,6),(4,2),(5,5),(6,3)})
        self.cells = [(r,col) for r in range(1,self.rows+1) for col in range(1,self.cols+1)]
        self.cleanable_cells = [p for p in self.cells if p not in self.obstacles and p!=self.dock]
        self.action_space = spaces.Discrete(7)
        observation_features = {'local':14, 'global_current':7, 'local_global':15,
                                'local_global_stagnation':16}[c.observation_mode]
        self.observation_space = spaces.Box(-1,1,(observation_features,),dtype=np.float32)

    def _valid(self,p):
        return 1<=p[0]<=self.rows and 1<=p[1]<=self.cols and p not in self.obstacles

    def _category(self,d):
        return 0 if d==0 else 1 if d<.4*self.config.dmax else 2 if d<.8*self.config.dmax else 3

    def _relative_dock(self):
        # Grid rows increase south; physical x increases east and y north.
        # Thus positive delta_y means dock north of robot, as in Section 3.1.4.
        delta = np.array([self.dock[1]-self.pos[1],self.pos[0]-self.dock[0]],dtype=float)
        return np.sign(delta)*np.ceil(3*np.abs(delta)/np.array([self.cols-1,self.rows-1]))

    def _obs(self):
        c = self.config
        row = (self.pos[0]-1)*2/(self.rows-1)-1
        col = (self.pos[1]-1)*2/(self.cols-1)-1
        battery = self.battery*2/c.capacity-1
        if c.observation_mode == 'global_current':
            current_status = 1. if self.pos==self.dock else 2.+self.dirt[self.pos]
            current = 2*current_status/(2+c.dmax)-1
            denominator = c.dmax*len(self.cleanable_cells)
            cleanliness = 1.-float(self.dirt.data.sum())/denominator
            global_cleanliness = 2*cleanliness-1
            return np.array([row,col,battery,current,global_cleanliness,
                             *(self._relative_dock()/3)],dtype=np.float32)
        local = []
        for dr,dc in self.LOCAL_OFFSETS:
            p = (self.pos[0]+dr,self.pos[1]+dc)
            status = 0. if not self._valid(p) else 1. if p==self.dock else 2.+self.dirt[p]
            local.append(2*status/(2+c.dmax)-1)
        if c.observation_mode in ('local_global','local_global_stagnation'):
            denominator = c.dmax*len(self.cleanable_cells)
            cleanliness = 1.-float(self.dirt.data.sum())/denominator
            global_cleanliness = 2*cleanliness-1
            if c.observation_mode == 'local_global_stagnation':
                stagnation = 2*min(self.steps_since_clean,c.stagnation_cap)/c.stagnation_cap-1
                return np.array([row,col,battery,*local,global_cleanliness,stagnation,
                                 *(self._relative_dock()/3)],dtype=np.float32)
            return np.array([row,col,battery,*local,global_cleanliness,
                             *(self._relative_dock()/3)],dtype=np.float32)
        return np.array([row,col,battery,*local,*(self._relative_dock()/3)],dtype=np.float32)

    def set_training_progress(self, progress):
        self.training_progress = progress

    def reset(self,*,seed=None,options=None):
        super().reset(seed=seed)
        c = self.config
        self.pos = self.dock
        self.battery = (float(c.initial_battery[0]) if c.initial_battery[0]==c.initial_battery[1]
                        else float(self.np_random.uniform(*c.initial_battery)))
        if c.charging_curriculum and self.np_random.random() < .8:
            self.battery = 0. if self.np_random.random() < .25 else float(self.np_random.uniform(1.,20.))
        self.reset_battery = self.battery
        map_rng = np.random.default_rng(c.map_seed)
        self.dirt = ArrayDirt({p:int(map_rng.choice(4,p=c.initial_dirt_probs)) for p in self.cleanable_cells})
        replay_states = []
        progress = getattr(self, 'training_progress', 0.)
        probability = c.replay_probability
        if probability > 0 and self.np_random.random() < probability:
            state = replay_states[int(self.np_random.integers(len(replay_states)))]
            self.pos = tuple(state['pos'])
            self.battery = state['battery']
            self.reset_battery = self.battery
            self.dirt = ArrayDirt({tuple(p):d for p,d in state['dirt']})
        self.initial_dirt = float(self.dirt.data.sum())
        self.steps = 0
        self.steps_since_clean = 0
        self.depletions = 0
        return self._obs(), {'initial_dirt':self.initial_dirt, 'initial_battery':self.reset_battery}

    def step(self,action):
        if not self.action_space.contains(action):
            raise ValueError('Action must be an integer in 0..6')
        a = int(action)
        c = self.config
        discharge_factor = c.low_battery_multiplier if self.battery <= c.low_battery_threshold*c.capacity else 1.0
        before = float(self.dirt.data.sum())
        parts = dict(move=0.,blocked_move=0.,clean=0.,charge=0.,relocation=0.,
                     global_cleanliness=0.,stay=0.)
        removed = 0.
        blocked = slipped = False
        if a<4:
            dr,dc = self.DELTAS[a]
            target = (self.pos[0]+dr,self.pos[1]+dc)
            blocked = not self._valid(target)
            if not blocked:
                self.pos = target
            parts['move'] = -c.move_cost
            if blocked:
                parts['blocked_move'] = -c.blocked_move_penalty
            self.battery = max(0.,self.battery-discharge_factor*float(c.move_energy[0]))
        elif a==4:
            parts['clean'] = -c.clean_cost
            if self.pos==self.dock:
                parts['clean'] -= c.dock_clean_penalty
            elif self.dirt[self.pos]>0:
                removed = min(self.dirt[self.pos],float(c.cleaning_amount[0]))
                self.dirt[self.pos] -= removed
                parts['clean'] += c.alpha_clean*removed/c.dmax
            else:
                parts['clean'] -= c.waste_penalty
            self.battery = max(0.,self.battery-discharge_factor*float(c.clean_energy[0]))
        elif a==5:
            parts['charge'] = -c.charge_cost
            if self.pos!=self.dock:
                parts['charge'] -= c.away_charge_penalty
            elif self.battery>=c.capacity:
                parts['charge'] -= c.full_charge_penalty
            else:
                self.battery = min(c.capacity,self.battery+float(c.charge_gain[0]))
        else:
            parts['stay'] = -c.stay_cost
            self.battery = max(0.,self.battery-discharge_factor*float(c.stay_energy[0]))
        depleted = self.battery==0 and self.pos!=self.dock
        if depleted:
            self.pos = self.dock
            self.depletions += 1
            parts['relocation'] = -c.relocation_cost
        # Static Stage 1: no growth and no transition RNG draws.
        exogenous = 0.
        after = float(self.dirt.data.sum())
        self.steps_since_clean = 0 if after < before else min(self.steps_since_clean+1,c.stagnation_cap)
        denominator = c.dmax*len(self.cleanable_cells)
        if c.reward_mode == 'progress':
            parts['global_cleanliness'] = c.alpha_global*(before-after)/denominator
        else:
            remaining_fraction = after/denominator
            progressive = 1.+c.stagnation_beta*self.steps_since_clean/c.stagnation_cap
            parts['global_cleanliness'] = (-c.alpha_global*remaining_fraction**c.remaining_exponent
                                           * progressive)
            if before > 0 and after == 0:
                parts['global_cleanliness'] += c.global_completion_bonus
        self.steps += 1
        return self._obs(),float(sum(parts.values())),False,self.steps>=self.max_steps,{
            'action':self.ACTIONS[a],'is_success':after==0,'total_dirt':after,'normalized_dirt':after/denominator,
            'dirt_removed':removed,'exogenous_added':exogenous,'reward_parts':parts,
            'battery_depleted':depleted,'manual_reset':depleted,'blocked':blocked,'slipped':slipped,
            'clean_cell_fraction':int(np.count_nonzero(self.dirt.data==0))/len(self.cleanable_cells),
            'near_clean_cell_fraction':int(np.count_nonzero(self.dirt.data<=c.near_clean_fraction*c.dmax))/len(self.cleanable_cells)}



def trace_final_model(model, config):
    env=StandaloneCleaningRobotEnv(config)
    obs,_=env.reset(seed=2026)
    visited=set();seen=set();first_clean=None;last_clean=0
    counts={name:0 for name in env.ACTIONS}
    low_steps=stay_dirty=blocked=away_charge=0
    charge_before_depletion=charge_after_depletion=0
    depletion_events=[]
    for step in range(1,config.max_steps+1):
        visited.add(env.pos)
        for dr,dc in env.LOCAL_OFFSETS:
            p=env.pos[0]+dr,env.pos[1]+dc
            if env.dirt.get(p,0)>0:seen.add(p)
        action,_=model.predict(obs,deterministic=True)
        action=int(action);counts[env.ACTIONS[action]]+=1
        low_steps+=int(env.battery<=.2*config.capacity)
        stay_dirty+=int(action==6 and sum(env.dirt.values())>0)
        if action==5:
            away_charge+=int(env.pos!=env.dock)
            if env.pos==env.dock:
                charge_before_depletion+=int(env.depletions==0)
                charge_after_depletion+=int(env.depletions>0)
        obs,_,_,_,info=env.step(action)
        blocked+=int(info['blocked'])
        if info['dirt_removed']>0:last_clean=step
        if info['is_success'] and first_clean is None:first_clean=step
        if info['battery_depleted'] and len(depletion_events)<10:depletion_events.append(step)
    remaining={p for p,d in env.dirt.items() if d>0}
    result=dict(initial_battery=env.reset_battery,horizon=config.max_steps,
                initial_dirt=env.initial_dirt,final_dirt=float(sum(env.dirt.values())),
                first_full_clean_step=first_clean,last_clean_step=last_clean,depletions=env.depletions,
                first_depletion_steps=depletion_events,low_battery_steps=low_steps,stay_with_dirt=stay_dirty,
                blocked=blocked,away_charge=away_charge,actions=counts,
                dock_charge_actions_before_first_depletion=charge_before_depletion,
                dock_charge_actions_after_first_depletion=charge_after_depletion,
                remaining_cells=len(remaining),remaining_never_visited=len(remaining-visited),
                remaining_never_seen=len(remaining-seen),visited_cleanable_cells=len(visited&set(env.cleanable_cells)))
    env.close()
    return result

def write_json(path,value):
    Path(path).write_text(json.dumps(value,indent=2,default=numpy_json_value),encoding='utf-8')


def save_rows(path,rows):
    with Path(path).open('w',newline='',encoding='utf-8') as f:
        w = csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def evaluate_model(model, config, seeds, deterministic=True, policy_seed=4242):
    """Fixed ordered seed batch; callbacks preserve the training torch RNG."""
    envs = [StandaloneCleaningRobotEnv(config) for _ in seeds]
    obs = np.array([e.reset(seed=int(s))[0] for e,s in zip(envs,seeds)])
    rows = [dict(seed=int(s),initial_dirt=e.initial_dirt,final_dirt=e.initial_dirt,
                 success=e.initial_dirt == 0,steps=0,reward=0.,depletions=0,
                 bumps=0,invalid_actions=0,last_clean_step=0,
                 **{a:0 for a in e.ACTIONS}) for e,s in zip(envs,seeds)]
    active = np.ones(len(envs),dtype=bool)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(policy_seed)
        while active.any():
            idx = np.flatnonzero(active)
            actions,_ = model.predict(obs[idx],deterministic=deterministic)
            for i,a in zip(idx,actions):
                e,row = envs[i],rows[i]
                obs[i],r,term,trunc,info = e.step(a)
                row['reward'] += r
                row['steps'] += 1
                row['depletions'] += int(info['battery_depleted'])
                row['bumps'] += int(info['blocked'])
                row['invalid_actions'] += int(info['blocked'] or (int(a)==4 and info['dirt_removed']==0) or (int(a)==5 and info['reward_parts']['charge'] < -config.charge_cost))
                row[info['action']] += 1
                if info['dirt_removed']:
                    row['last_clean_step'] = row['steps']
                if term or trunc:
                    active[i] = False
                    row.update(final_dirt=sum(e.dirt.values()),success=sum(e.dirt.values())==0)
    for e in envs:
        e.close()
    n = sum(r['success'] for r in rows)
    metrics = dict(episodes=len(rows),successes=n,success_rate=n/len(rows),
                   mean_final_dirt=float(np.mean([r['final_dirt'] for r in rows])),
                   mean_steps=float(np.mean([r['steps'] for r in rows])),
                   mean_reward=float(np.mean([r['reward'] for r in rows])),
                   mean_depletions=float(np.mean([r['depletions'] for r in rows])),
                   depletion_free_success_rate=float(np.mean([r['success'] and not r['depletions'] for r in rows])),
                   deterministic_policy=deterministic,policy_seed=policy_seed,
                   failed_seeds=[r['seed'] for r in rows if not r['success']])
    return metrics,rows


class LearningCurveCallback(BaseCallback):
    """Stream episode returns; evaluate and save interval checkpoints after updates."""
    def __init__(self, config, out, freq, window, total_timesteps,
                 ent_coef_start, ent_coef_end, ent_decay_fraction=1.0, checkpoint_freq=1000000):
        super().__init__()
        self.config, self.out, self.freq = TaskConfig(**{**asdict(config), 'initial_battery':(100.,100.), 'replay_probability':0., 'charging_curriculum':False, 'charge_explore_probability':0.}), out, freq
        self.total_timesteps = total_timesteps
        self.ent_coef_start, self.ent_coef_end = ent_coef_start, ent_coef_end
        self.ent_decay_fraction = ent_decay_fraction
        self.recent = deque(maxlen=window)
        self.checkpoint_freq = checkpoint_freq
        self.next_checkpoint = checkpoint_freq
        self.checkpoint_records = []
        (self.out/'checkpoints').mkdir(exist_ok=True)
        self.next_eval = freq
        self.history = []
        self.episodes = 0
        self.critic_history = []
        self.critic_observations = None

    def _on_training_start(self):
        self.file = (self.out/'learning_curve.csv').open('w', newline='', encoding='utf-8')
        self.writer = csv.DictWriter(self.file, fieldnames=[
            'timesteps', 'episode', 'env_index', 'total_reward', 'mean_reward'])
        self.writer.writeheader()
        self._set_entropy()
        self.evaluate()

    def _set_entropy(self):
        progress = self.num_timesteps/self.total_timesteps
        fraction = min(1., progress/self.ent_decay_fraction)
        self.model.ent_coef = (self.ent_coef_start
                               + fraction*(self.ent_coef_end-self.ent_coef_start))

    def evaluate(self):
        # One fixed map + argmax: repeated evaluation episodes are identical.
        metrics, _ = evaluate_model(self.model, self.config, [self.config.map_seed])
        self.history.append(dict(timesteps=self.num_timesteps,
                                 ent_coef=float(self.model.ent_coef),
                                 total_reward=metrics['mean_reward'],
                                 success_rate=metrics['success_rate'],
                                 remaining_dirt=metrics['mean_final_dirt'],
                                 depletions=metrics['mean_depletions']))
        save_rows(self.out/'policy_eval.csv', self.history)
        with torch.no_grad():
            branch_obs = torch.tensor([[-1.0, -1.0, 1.0, -0.6000000238418579, -1.0, -0.20000000298023224, 0.20000000298023224, -1.0, -1.0, -1.0, 0.20000000298023224, -1.0, 0.0, 0.0], [-0.9591836929321289, -0.8367347121238708, 0.39890000224113464, -0.20000000298023224, -0.20000000298023224, -0.20000000298023224, 0.20000000298023224, -1.0, 0.20000000298023224, -0.20000000298023224, -1.0, -0.20000000298023224, -0.3333333432674408, 0.3333333432674408], [-0.795918345451355, -0.4285714328289032, 0.7710999846458435, -0.20000000298023224, 0.6000000238418579, -0.20000000298023224, 0.20000000298023224, 1.0, 0.6000000238418579, -0.20000000298023224, -0.20000000298023224, -0.20000000298023224, -0.3333333432674408, 0.3333333432674408], [-0.5510203838348389, -0.1428571492433548, 0.894599974155426, -0.20000000298023224, 1.0, -0.20000000298023224, 0.20000000298023224, -0.20000000298023224, 0.20000000298023224, -0.20000000298023224, 0.20000000298023224, 0.6000000238418579, -0.6666666865348816, 0.3333333432674408], [-0.5510203838348389, -0.10204081982374191, 0.8949000239372253, -0.20000000298023224, -0.20000000298023224, 0.20000000298023224, 0.20000000298023224, 0.20000000298023224, 1.0, -0.20000000298023224, 0.6000000238418579, 0.20000000298023224, -0.6666666865348816, 0.3333333432674408], [-0.4285714328289032, -0.18367347121238708, 0.4862000048160553, -0.20000000298023224, -0.20000000298023224, 0.20000000298023224, 1.0, 1.0, -0.20000000298023224, -0.20000000298023224, 0.20000000298023224, 0.20000000298023224, -0.6666666865348816, 0.3333333432674408], [-0.4285714328289032, -0.06122449040412903, 0.6891000270843506, -0.20000000298023224, -0.20000000298023224, -0.20000000298023224, 1.0, 0.6000000238418579, -0.20000000298023224, -0.20000000298023224, -0.20000000298023224, -0.20000000298023224, -0.6666666865348816, 0.3333333432674408], [-0.3469387888908386, -0.26530611515045166, 0.6669999957084656, -0.20000000298023224, 0.20000000298023224, -0.20000000298023224, -0.20000000298023224, 0.6000000238418579, 1.0, 0.20000000298023224, -0.20000000298023224, 0.20000000298023224, -0.6666666865348816, 0.3333333432674408], [-0.3877550959587097, -0.18367347121238708, 0.4855000078678131, -0.20000000298023224, -0.20000000298023224, 0.20000000298023224, -0.20000000298023224, 0.20000000298023224, 1.0, 0.20000000298023224, -0.20000000298023224, -0.20000000298023224, -0.6666666865348816, 0.3333333432674408], [0.10204081982374191, -0.22448979318141937, 0.6470000147819519, -0.20000000298023224, -0.20000000298023224, 0.20000000298023224, 0.20000000298023224, -0.20000000298023224, -0.20000000298023224, 0.20000000298023224, 0.20000000298023224, -0.20000000298023224, -0.6666666865348816, 0.6666666865348816]], dtype=torch.float32, device=self.model.device)
            branch_probs = self.model.policy.get_distribution(branch_obs).distribution.probs.cpu().numpy().tolist()
        with (self.out/'branch_probabilities.jsonl').open('a') as branch_file:
            branch_file.write(json.dumps(dict(timesteps=self.num_timesteps, probabilities=branch_probs))+'\n')

        if self.critic_observations is not None:
            with torch.no_grad():
                tensor = torch.as_tensor(self.critic_observations, device=self.model.device)
                features = self.model.policy.mlp_extractor.value_net(tensor)
                values = self.model.policy.value_net(features).flatten()
            self.critic_history.append(dict(
                timesteps=self.num_timesteps,
                value_min=float(values.min()), value_max=float(values.max()),
                value_std=float(values.std()),
                tanh_saturated_fraction=float((features.abs() > .99).float().mean()),
                **{key.replace('train/', ''): float(self.model.logger.name_to_value.get(key, float('nan')))
                   for key in ('train/value_loss', 'train/explained_variance', 'train/approx_kl', 'train/entropy_loss')}))
            save_rows(self.out/'critic_diagnostics.csv', self.critic_history)
        print(f"[{self.num_timesteps:,}] train mean={np.mean(self.recent) if self.recent else float('nan'):.2f} "
              f"argmax reward={metrics['mean_reward']:.2f} dirt={metrics['mean_final_dirt']:g}", flush=True)

    def save_due_checkpoint(self):
        if self.num_timesteps < self.next_checkpoint:
            return
        crossed = list(range(self.next_checkpoint, self.num_timesteps+1, self.checkpoint_freq))
        filename = f'checkpoint_{self.num_timesteps}.zip'
        self.model.save(self.out/'checkpoints'/filename)
        self.checkpoint_records.append(dict(file=filename,actual_timesteps=self.num_timesteps,
            scheduled_thresholds=crossed,optimizer_updates=int(self.model._n_updates),
            phase='after_completed_PPO_update',selection='diagnostic_only'))
        write_json(self.out/'checkpoints'/'index.json',self.checkpoint_records)
        self.next_checkpoint = (self.num_timesteps//self.checkpoint_freq+1)*self.checkpoint_freq
        print(f'Checkpoint: {filename}',flush=True)

    def _on_rollout_start(self):
        self.training_env.env_method("set_training_progress", self.num_timesteps/self.total_timesteps)
        self.save_due_checkpoint()
        # SB3 calls this after the preceding PPO update has completed.
        if self.num_timesteps >= self.next_eval:
            self.evaluate()
            self.next_eval = (self.num_timesteps // self.freq + 1) * self.freq

    def _on_rollout_end(self):
        # SB3 resets the buffer before _on_rollout_start; preserve real observations
        # here for diagnostics after the following optimizer update.
        observations = self.model.rollout_buffer.observations.reshape(-1, self.model.observation_space.shape[0])
        self.critic_observations = observations[::8].copy()
        # The following PPO update uses this coefficient. The last full rollout
        # therefore receives exactly ent_coef_end even when SB3 rounds the budget.
        self._set_entropy()

    def _on_step(self):
        for i, info in enumerate(self.locals['infos']):
            if 'episode' in info:
                reward = float(info['episode']['r'])
                self.recent.append(reward)
                self.episodes += 1
                self.writer.writerow(dict(timesteps=self.num_timesteps, episode=self.episodes,
                                          env_index=i, total_reward=reward,
                                          mean_reward=float(np.mean(self.recent))))
        self.file.flush()
        return True

    def _on_training_end(self):
        self.save_due_checkpoint()
        self.file.close()
        self.evaluate()  # includes the final gradient update


def plot_history(out, window=100):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    with (out/'learning_curve.csv').open(encoding='utf-8') as f:
        rows = list(csv.DictReader(f))
    fig, ax = plt.subplots(figsize=(10, 4), constrained_layout=True)
    x = [int(r['timesteps']) for r in rows]
    ax.plot(x, [float(r['total_reward']) for r in rows], alpha=.25, lw=.6,
            label='Total reward per training episode (sampled PPO)')
    ax.plot(x, [float(r['mean_reward']) for r in rows], lw=1.5,
            label=f'Mean of last {window} completed episodes')
    ax.set(xlabel='Training transitions', ylabel='Undiscounted episode reward',
           title='Stage 1 learning curve')
    ax.legend()
    ax.grid(alpha=.2)
    fig.savefig(out/'learning_curve.png', dpi=160)
    plt.close(fig)


def snapshot_source(out, source_file=None):
    """Archive a script or the current IPython cell, including pasted Kaggle runs."""
    source = Path(source_file) if source_file else Path(__file__) if '__file__' in globals() else None
    if source is not None and source.is_file():
        text = source.read_text(encoding='utf-8-sig')
    else:
        try:
            shell = get_ipython()
            cells = shell.history_manager.input_hist_raw
            raw = next(cell for cell in reversed(cells)
                       if 'class TaskConfig:' in cell and 'class StandaloneCleaningRobotEnv(' in cell)
            text = shell.transform_cell(raw)
        except (NameError, AttributeError, StopIteration) as exc:
            raise RuntimeError('Cannot archive notebook code; supply --source-file or run the whole script in one cell.') from exc
    target = out/'source_snapshot.py'
    target.write_text(text,encoding='utf-8')
    return hashlib.sha256(target.read_bytes()).hexdigest()


class ScaleTrainingReward(gym.RewardWrapper):
    """Place outside Monitor so episode logs retain original reward units."""
    def __init__(self, env, scale):
        super().__init__(env)
        self.scale = scale

    def reward(self, reward):
        return self.scale * reward



class ChargeForcePPO(PPO):
    """Training-only charge intervention with action/log-prob consistency."""
    def __init__(self, *args, charge_force_probability=0.0, **kwargs):
        super().__init__(*args, **kwargs)
        self.charge_force_probability = float(charge_force_probability)
        self.charge_forced_count = 0

    def collect_rollouts(self, env, callback, rollout_buffer, n_rollout_steps):
        assert self._last_obs is not None
        self.policy.set_training_mode(False)
        n_steps = 0
        rollout_buffer.reset()
        if self.use_sde:
            self.policy.reset_noise(env.num_envs)
        callback.on_rollout_start()
        while n_steps < n_rollout_steps:
            if self.use_sde and self.sde_sample_freq > 0 and n_steps % self.sde_sample_freq == 0:
                self.policy.reset_noise(env.num_envs)
            with torch.no_grad():
                obs_tensor = obs_as_tensor(self._last_obs, self.device)
                actions, values, log_probs = self.policy(obs_tensor)
            actions = actions.cpu().numpy()
            forced = []
            for i, (pos, dock, battery) in enumerate(zip(env.get_attr('pos'), env.get_attr('dock'), env.get_attr('battery'))):
                yes = (self.charge_force_probability > 0 and tuple(pos) == tuple(dock)
                       and float(battery) <= .2 * float(env.get_attr('config')[i].capacity)
                       and np.random.random() < self.charge_force_probability)
                forced.append(bool(yes))
                if yes:
                    actions[i] = 5
            if any(forced):
                with torch.no_grad():
                    forced_actions = torch.as_tensor(actions, device=self.device).long().flatten()
                    _, _, forced_log_probs = self.policy.evaluate_actions(obs_tensor, forced_actions)
                mask = torch.as_tensor(forced, device=self.device)
                log_probs = torch.where(mask, forced_log_probs, log_probs)
                self.charge_forced_count += int(sum(forced))
            clipped_actions = actions
            new_obs, rewards, dones, infos = env.step(clipped_actions)
            self.num_timesteps += env.num_envs
            callback.update_locals(locals())
            if not callback.on_step():
                return False
            self._update_info_buffer(infos, dones)
            n_steps += 1
            if isinstance(self.action_space, spaces.Discrete):
                actions = actions.reshape(-1, 1)
            for idx, done in enumerate(dones):
                if done and infos[idx].get('terminal_observation') is not None and infos[idx].get('TimeLimit.truncated', False):
                    terminal_obs = self.policy.obs_to_tensor(infos[idx]['terminal_observation'])[0]
                    with torch.no_grad():
                        terminal_value = self.policy.predict_values(terminal_obs)[0]
                    rewards[idx] += self.gamma * terminal_value
            rollout_buffer.add(self._last_obs, actions, rewards, self._last_episode_starts, values, log_probs)
            self._last_obs = new_obs
            self._last_episode_starts = dones
        with torch.no_grad():
            values = self.policy.predict_values(obs_as_tensor(new_obs, self.device))
        rollout_buffer.compute_returns_and_advantage(last_values=values, dones=dones)
        callback.update_locals(locals())
        callback.on_rollout_end()
        return True

def run(args):
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True)
    config = TaskConfig(grid_size=args.grid, max_steps=args.horizon,
                        map_seed=args.map_seed, reward_mode=args.reward_mode,
                        move_cost=args.move_cost,
                        alpha_global=args.alpha_global,
                        remaining_exponent=args.remaining_exponent,
                        global_completion_bonus=args.global_completion_bonus,
                        observation_mode=args.observation_mode,
                        stagnation_beta=args.stagnation_beta,
                        stagnation_cap=args.stagnation_cap,
                        stay_cost=args.stay_cost,
                        blocked_move_penalty=args.blocked_move_penalty,
                        away_charge_penalty=args.away_charge_penalty)
    if args.config:
        config = TaskConfig(**json.loads(Path(args.config).read_text(encoding='utf-8')))
    StandaloneCleaningRobotEnv(config).close()
    name = args.run_name or f'map{config.map_seed}_seed{args.seed}'
    if Path(name).name != name or name in ('.', '..'):
        raise ValueError('run-name must be a single folder name')
    out = Path(args.output_root)/f'{config.grid_size}x{config.grid_size}'/name
    out.mkdir(parents=True, exist_ok=False)
    digest = snapshot_source(out, args.source_file)
    ent_coef_end = args.ent_coef if args.final_ent_coef is None else args.final_ent_coef
    manifest = dict(environment_implementation='numpy_static_equivalent_v1', schema_version=4, task='continuing_cleanliness', algorithm='PPO',
                    environment_class='StandaloneCleaningRobotEnv', config_class='TaskConfig',
                    config=asdict(config), arguments=vars(args), source_sha256=digest,
                    source_snapshot_available=True,
                    observation_features=StandaloneCleaningRobotEnv(config).observation_space.shape[0],
                    observation_mode=config.observation_mode,
                    observation_spec=(['row','column','battery','current_cell','global_cleanliness',
                                       'relative_dock_x','relative_dock_y']
                                      if config.observation_mode == 'global_current' else
                                      ['row','column','battery','local_3x3','global_cleanliness',
                                       'steps_since_clean','relative_dock_x','relative_dock_y']
                                      if config.observation_mode == 'local_global_stagnation' else
                                      ['row','column','battery','local_3x3','global_cleanliness',
                                       'relative_dock_x','relative_dock_y']
                                      if config.observation_mode == 'local_global' else
                                      ['row','column','battery','local_3x3','relative_dock_x','relative_dock_y']),
                    memory=False,
                    action_masking=False, transition='deterministic given initial state', initial_map='fixed',
                    initial_battery_distribution='seeded_uniform' if config.initial_battery[0]!=config.initial_battery[1] else 'fixed',
                    callback_evaluation_initial_battery=100.,
                    selection='last training update is primary; interval checkpoints for diagnosis, no best selection or early stopping',
                    checkpoints=dict(interval=args.checkpoint_freq, phase='after_completed_PPO_update', actual_steps_in_filename=True),
                    evaluation_policy='deterministic argmax on the fixed training map; not generalization',
                    training_policy='seeded stochastic PPO exploration', planned_training_seeds=[args.seed],
                    entropy_schedule=dict(start=args.ent_coef,end=ent_coef_end,
                                          shape='linear_by_collected_transitions',
                                          decay_end_fraction=args.entropy_decay_fraction),
                    learning_rate_schedule=dict(start=args.learning_rate,
                                                end=args.final_learning_rate,
                                                shape='linear_by_collected_transitions',
                                                decay_end_fraction=args.lr_decay_fraction),
                    actor_critic=dict(
                                      actor=[StandaloneCleaningRobotEnv(config).observation_space.shape[0],128,128,7],
                                      critic=[StandaloneCleaningRobotEnv(config).observation_space.shape[0],128,128,1],
                                      hidden_activation='Tanh', action_distribution='Categorical',
                                      separate_hidden_parameters=True, critic_target='GAE lambda return'),
                    versions=dict(python=platform.python_version(), torch=torch.__version__,
                                  numpy=np.__version__, gymnasium=gym.__version__,
                                  stable_baselines3=stable_baselines3.__version__))
    write_json(out/'manifest.json', manifest)
    env = DummyVecEnv([lambda: ScaleTrainingReward(Monitor(StandaloneCleaningRobotEnv(config)), args.reward_scale)
                       for _ in range(args.n_envs)])
    env.seed(args.seed)
    # Smaller updates and a nonzero LR floor reduce late-policy drift; not a convergence guarantee.
    lr_start, lr_end = args.learning_rate, args.final_learning_rate
    def schedule(remaining):
        progress = 1. - remaining
        fraction = min(1., max(0., progress/args.lr_decay_fraction))
        return lr_start + fraction*(lr_end-lr_start)
    model = ChargeForcePPO('MlpPolicy', env, seed=args.seed, device='cpu', verbose=0,
                n_steps=args.rollout_steps, batch_size=256, n_epochs=1, learning_rate=schedule, charge_force_probability=config.charge_explore_probability,
                gamma=args.gamma, gae_lambda=args.gae_lambda, ent_coef=args.ent_coef,
                clip_range=args.clip_range, max_grad_norm=.5, target_kl=.01, vf_coef=0.05,
                policy_kwargs=dict(net_arch=dict(pi=[128,128], vf=[128,128]),
                                   activation_fn=torch.nn.Tanh, ortho_init=True))
    import io, zipfile, hashlib
    parent_path = Path('/kaggle/working/parent_model.zip')
    if not parent_path.exists():
        parent_path = Path(__file__).with_name('parent_model.zip')
    with zipfile.ZipFile(parent_path) as archive:
        weights = torch.load(io.BytesIO(archive.read('policy.pth')), map_location='cpu', weights_only=True)
    model.policy.load_state_dict(weights, strict=True)
    assert all(torch.equal(v.cpu(), weights[k].cpu()) for k,v in model.policy.state_dict().items())
    write_json(out/'warm_start.json', dict(parent_sha256=hashlib.sha256(parent_path.read_bytes()).hexdigest(),
        parent_training_steps=5001216, optimizer='fresh Adam', actor_and_critic='all weights restored',
        curriculum='constant reset probability; disabled in evaluation'))
    cb = LearningCurveCallback(config, out, args.eval_freq, args.mean_window,
                               args.timesteps, args.ent_coef, ent_coef_end,
                               args.entropy_decay_fraction, checkpoint_freq=args.checkpoint_freq)
    print(f'Output: {out} | seed={args.seed} | fixed map={config.map_seed} | budget={args.timesteps:,}', flush=True)
    started = time.perf_counter()
    try:
        model.learn(total_timesteps=args.timesteps, callback=cb)
        model.save(out/'last_model')
        write_json(out/'results.json', dict(actual_timesteps=model.num_timesteps,
                   training_seconds=time.perf_counter()-started,
                   final_policy=cb.history[-1], completed_episodes=cb.episodes,
                   final_train_mean=float(np.mean(cb.recent)) if cb.recent else None,
                   convergence_status='not_certified; inspect all ten full-budget runs'))
        plot_history(out, args.mean_window)
        if config.grid_size in (40,50):
            common_config = TaskConfig(**{**asdict(config), 'max_steps': 10000, 'initial_battery':(100.,100.), 'replay_probability':0., 'charging_curriculum':False, 'charge_explore_probability':0.})
            common_metrics, common_rows = evaluate_model(model, common_config, [2026])
            write_json(out/'common_h10000_eval.json', common_metrics)
            save_rows(out/'common_h10000_eval.csv', common_rows)
        # Native training condition and a common full-battery test are kept separate.
        standard_horizon=10000 if config.grid_size in (40,50) else 500
        conditions={'native':TaskConfig(**{**asdict(config), 'replay_probability':0., 'charging_curriculum':False, 'charge_explore_probability':0.}), 'standard_b100':TaskConfig(**{**asdict(config),
                    'initial_battery':(100.,100.), 'replay_probability':0., 'charging_curriculum':False, 'charge_explore_probability':0., 'max_steps':standard_horizon})}
        conditions['extended_b100'] = TaskConfig(**{**asdict(config), 'replay_probability':0., 'charging_curriculum':False, 'charge_explore_probability':0., 'initial_battery':(100.,100.), 'max_steps':20000})
        conditions['extended30k_b100'] = TaskConfig(**{**asdict(config), 'replay_probability':0., 'charging_curriculum':False, 'charge_explore_probability':0., 'initial_battery':(100.,100.), 'max_steps':30000})
        for label,eval_config in conditions.items():
            write_json(out/f'final_trace_{label}.json',trace_final_model(model,eval_config))
    finally:
        if hasattr(cb, 'file') and not cb.file.closed:
            cb.file.close()
        env.close()
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--grid', type=int, choices=[3,4,7,40,50], default=4)
    p.add_argument('--horizon', type=int, default=2000)
    p.add_argument('--timesteps', type=int, default=2000000)
    p.add_argument('--seed', type=int, default=0, help='Run separately with seeds 0 through 9')
    p.add_argument('--map-seed', type=int, default=2026, help='Keep identical across all ten training seeds')
    p.add_argument('--clip-range', type=float, default=.1)
    p.add_argument('--gamma', type=float, default=.995)
    p.add_argument('--rollout-steps', type=int, default=256)
    p.add_argument('--n-envs', type=int, default=8)
    p.add_argument('--threads', type=int, default=1)
    p.add_argument('--gae-lambda', type=float, default=.95)
    p.add_argument('--reward-scale', type=float, default=1.,
                   help='Positive training reward multiplier; evaluation and episode logs use original units')
    p.add_argument('--checkpoint-freq', type=int, default=1000000)
    p.add_argument('--eval-freq', type=int, default=50000)
    p.add_argument('--mean-window', type=int, default=100)
    p.add_argument('--learning-rate', type=float, default=1e-4)
    p.add_argument('--final-learning-rate', type=float, default=1e-5)
    p.add_argument('--lr-decay-fraction', type=float, default=1.,
                   help='Fraction of training by which final learning rate is reached')
    p.add_argument('--ent-coef', type=float, default=.03)
    p.add_argument('--final-ent-coef', type=float,
                   help='Final entropy coefficient; omitted keeps entropy constant')
    p.add_argument('--entropy-decay-fraction', type=float, default=1.,
                   help='Fraction of training by which final entropy coefficient is reached')
    p.add_argument('--stay-cost', type=float, default=0.,
                   help='Reward cost for Stay; 0.05 removes the free Stay trap')
    p.add_argument('--move-cost', type=float, default=.05,
                   help='Cost applied equally to valid and blocked movement commands')
    p.add_argument('--blocked-move-penalty', type=float, default=0.,
                   help='Additional penalty when movement hits a wall or obstacle')
    p.add_argument('--away-charge-penalty', type=float, default=2.,
                   help='Additional penalty for Charge away from the dock')
    p.add_argument('--reward-mode', choices=['progress','remaining'], default='progress')
    p.add_argument('--alpha-global', type=float, default=10.)
    p.add_argument('--remaining-exponent', type=float, default=1.)
    p.add_argument('--global-completion-bonus', type=float, default=0.)
    p.add_argument('--observation-mode', choices=['local','global_current','local_global','local_global_stagnation'], default='local')
    p.add_argument('--stagnation-beta', type=float, default=0.)
    p.add_argument('--stagnation-cap', type=int, default=50)
    p.add_argument('--run-name')
    p.add_argument('--output-root', default=str(LOG_ROOT))
    p.add_argument('--config', help='Complete TaskConfig JSON; overrides task-related flags')
    p.add_argument('--source-file', help='Exact source file when pasting into a notebook')
    p.add_argument('-f', help=argparse.SUPPRESS)
    args = p.parse_args(argv)
    if not 0 < args.clip_range < 1:
        p.error('clip-range must be between 0 and 1')
    if args.checkpoint_freq < 1:
        p.error('checkpoint-freq must be positive')
    if not 0 < args.gamma < 1 or args.rollout_steps < 1:
        p.error('invalid gamma or rollout steps')
    if not np.isfinite(args.reward_scale) or args.reward_scale <= 0:
        p.error('reward-scale must be finite and positive')
    for key in ('horizon','timesteps','n_envs','threads','eval_freq','mean_window'):
        if getattr(args, key) < 1:
            p.error(f'{key} must be positive')
    if args.seed < 0 or args.map_seed < 0:
        p.error('seed and map-seed must be nonnegative')
    if (not np.isfinite(args.learning_rate) or not np.isfinite(args.final_learning_rate) or
            not 0 <= args.final_learning_rate <= args.learning_rate or args.learning_rate <= 0):
        p.error('require 0 <= final-learning-rate <= learning-rate < infinity and learning-rate > 0')
    if (not np.isfinite(args.lr_decay_fraction) or
            not 0 < args.lr_decay_fraction <= 1):
        p.error('lr-decay-fraction must be in (0, 1]')
    if not np.isfinite(args.ent_coef) or args.ent_coef < 0:
        p.error('ent-coef must be finite and nonnegative')
    if (args.final_ent_coef is not None and
            (not np.isfinite(args.final_ent_coef) or
             not 0 <= args.final_ent_coef <= args.ent_coef)):
        p.error('final-ent-coef must be finite and between zero and ent-coef')
    if (not np.isfinite(args.entropy_decay_fraction) or
            not 0 < args.entropy_decay_fraction <= 1):
        p.error('entropy-decay-fraction must be in (0, 1]')
    if not np.isfinite(args.stay_cost) or args.stay_cost < 0:
        p.error('stay-cost must be finite and nonnegative')
    if not np.isfinite(args.move_cost) or args.move_cost < 0:
        p.error('move-cost must be finite and nonnegative')
    if not np.isfinite(args.blocked_move_penalty) or args.blocked_move_penalty < 0:
        p.error('blocked-move-penalty must be finite and nonnegative')
    if not np.isfinite(args.away_charge_penalty) or args.away_charge_penalty < 0:
        p.error('away-charge-penalty must be finite and nonnegative')
    if not np.isfinite(args.alpha_global) or args.alpha_global <= 0:
        p.error('alpha-global must be finite and positive')
    if not np.isfinite(args.remaining_exponent) or args.remaining_exponent <= 0:
        p.error('remaining-exponent must be finite and positive')
    if not np.isfinite(args.global_completion_bonus) or args.global_completion_bonus < 0:
        p.error('global-completion-bonus must be finite and nonnegative')
    if not np.isfinite(args.stagnation_beta) or args.stagnation_beta < 0 or args.stagnation_cap < 1:
        p.error('stagnation-beta must be nonnegative and stagnation-cap must be positive')
    run(args)
    return 0


if __name__ == '__main__':
    main()
