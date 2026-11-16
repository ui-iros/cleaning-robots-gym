"""Standalone dynamic / stochastic / continuous-dirt PPO experiment.

Kaggle dependency cell: !pip install -q stable-baselines3 gymnasium matplotlib
Run this file directly, or: python kaggle.py --run-name dynamic01
Paper Section 3 reward structure with tuned constants and zero Stay action cost.
No memory, recurrent policy, action masks, exploration or completion bonuses.
"""
get_ipython().system('pip install -q stable-baselines3 gymnasium matplotlib')
"""Standalone dynamic / stochastic / continuous-dirt PPO experiment.

Kaggle dependency cell: !pip install -q stable-baselines3 gymnasium matplotlib
Run this file directly, or: python kaggle.py --run-name dynamic01
Paper Section 3 reward structure with tuned constants and zero Stay action cost.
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
import shutil
import time
import gymnasium as gym
from gymnasium import spaces
import numpy as np
import torch
import stable_baselines3
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, VecEnvWrapper

ROOT = Path(__file__).resolve().parent if '__file__' in globals() else Path.cwd()
LOG_ROOT = ROOT/'logs'/'stage2_dynamic_stochastic_continuous'


@dataclass
class TaskConfig:
    grid_size: int = 4
    max_steps: int = 500
    dmax: float = 3.
    capacity: float = 100.
    movement_success_probability: float = .9  # paper p_slip means success, not failure
    move_energy: tuple = (.8,1.2)
    clean_energy: tuple = (1.6,2.4)
    stay_energy: tuple = (.05,.15)
    charge_gain: tuple = (4.,6.)
    cleaning_amount: tuple = (.8,1.2)  # same distribution at every dirt level
    dirt_increment: tuple = (0.,.10)  # amount per occasional growth event
    dirt_spawn_probability: float = .05  # independent event probability per cell per step
    dirt_cooldown_steps: int = 0  # experimental hidden environment timer, not policy memory
    dirt_weights: tuple = (1.,.6,.3,0.)  # clean / low / medium / high
    initial_battery: tuple = (100.,100.)  # valid degenerate P_B; subsequent battery is continuous
    initial_dirt_probs: tuple = (.45,.25,.20,.10)
    move_cost: float = .05
    stay_cost: float = 0.  # global dirt reward and depletion penalty still apply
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
    near_clean_fraction: float = .05  # diagnostic threshold only; not a transition/reward threshold


class ContinuousCleaningEnv(gym.Env):
    ACTIONS = ('N','S','E','W','Clean','Charge','Stay')
    LOCAL_OFFSETS = ((0,0),(-1,0),(0,1),(1,0),(0,-1),(-1,-1),(-1,1),(1,1),(1,-1))
    DELTAS = ((-1,0),(1,0),(0,1),(0,-1))

    def __init__(self, config=None):
        super().__init__()
        self.config = config or TaskConfig()
        c = self.config
        if c.grid_size not in (4,7) or c.max_steps<1 or c.dmax<=0 or c.capacity<=0:
            raise ValueError('Invalid grid, horizon, dirt or battery capacity')
        if not 0 <= c.movement_success_probability <= 1 or c.stay_cost<0:
            raise ValueError('Movement probability must be in [0,1]; Stay cost must be nonnegative')
        if not 0 <= c.dirt_spawn_probability <= 1:
            raise ValueError('Invalid dirt spawn probability')
        if not isinstance(c.dirt_cooldown_steps,int) or c.dirt_cooldown_steps<0:
            raise ValueError('Cooldown must be a nonnegative integer')
        for name in ('move_energy','clean_energy','stay_energy','charge_gain','cleaning_amount','dirt_increment','initial_battery'):
            bounds = getattr(c,name)
            if len(bounds)!=2 or not 0 <= bounds[0] <= bounds[1]:
                raise ValueError(f'Invalid uniform bounds for {name}')
        if c.initial_battery[1]>c.capacity or len(c.dirt_weights)!=4 or min(c.dirt_weights)<0:
            raise ValueError('Invalid initial battery or dirt weights')
        if len(c.initial_dirt_probs)!=4 or min(c.initial_dirt_probs)<0 or not np.isclose(sum(c.initial_dirt_probs),1):
            raise ValueError('Initial dirt probabilities must sum to one')
        if c.reward_mode not in ('progress','remaining') or c.stay_cost != 0:
            raise ValueError('Expected progress/remaining reward and Stay cost zero')
        self.rows = self.cols = c.grid_size
        self.max_steps = c.max_steps
        self.capacity = c.capacity
        self.dock = (1,1)
        self.obstacles = {(2,3),(3,2)} if c.grid_size==4 else {(2,4),(3,6),(4,2),(5,5),(6,3)}
        self.cells = [(r,col) for r in range(1,self.rows+1) for col in range(1,self.cols+1)]
        self.cleanable_cells = [p for p in self.cells if p not in self.obstacles and p!=self.dock]
        self.action_space = spaces.Discrete(7)
        self.observation_space = spaces.Box(-1,1,(14,),dtype=np.float32)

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
        local = []
        for dr,dc in self.LOCAL_OFFSETS:
            p = (self.pos[0]+dr,self.pos[1]+dc)
            status = 0. if not self._valid(p) else 1. if p==self.dock else 2.+self.dirt[p]
            local.append(2*status/(2+c.dmax)-1)
        return np.array([(self.pos[0]-1)*2/(self.rows-1)-1,(self.pos[1]-1)*2/(self.cols-1)-1,
                         self.battery*2/c.capacity-1,*local,*(self._relative_dock()/3)],dtype=np.float32)

    def reset(self,*,seed=None,options=None):
        super().reset(seed=seed)
        c = self.config
        self.pos = self.dock
        self.battery = float(self.np_random.uniform(*c.initial_battery))
        bounds = ((0,0),(0,.4*c.dmax),(.4*c.dmax,.8*c.dmax),(.8*c.dmax,c.dmax))
        self.dirt = {}
        for p in self.cleanable_cells:
            category = int(self.np_random.choice(4,p=c.initial_dirt_probs))
            self.dirt[p] = float(self.np_random.uniform(*bounds[category])) if category else 0.
        self.initial_dirt = sum(self.dirt.values())
        self.dirt_cooldown = dict.fromkeys(self.cleanable_cells,0)
        self.steps = 0
        self.depletions = 0
        return self._obs(), {'initial_dirt':self.initial_dirt}

    def step(self,action):
        if not self.action_space.contains(action):
            raise ValueError('Action must be an integer in 0..6')
        a = int(action)
        c = self.config
        before = sum(self.dirt.values())
        parts = dict(move=0.,clean=0.,charge=0.,relocation=0.,global_cleanliness=0.,stay=0.)
        removed = 0.
        blocked = slipped = False
        if a<4:
            dr,dc = self.DELTAS[a]
            target = (self.pos[0]+dr,self.pos[1]+dc)
            blocked = not self._valid(target)
            if not blocked:
                if self.np_random.random()<c.movement_success_probability:
                    self.pos = target
                else:
                    slipped = True
            parts['move'] = -c.move_cost  # same for success, collision and slip
            self.battery = max(0.,self.battery-float(self.np_random.uniform(*c.move_energy)))
        elif a==4:
            parts['clean'] = -c.clean_cost
            if self.pos==self.dock:
                parts['clean'] -= c.dock_clean_penalty
            elif self.dirt[self.pos]>0:
                removed = min(self.dirt[self.pos],float(self.np_random.uniform(*c.cleaning_amount)))
                self.dirt[self.pos] -= removed
                parts['clean'] += c.alpha_clean*removed/c.dmax
                if self.dirt[self.pos]==0 and removed>0:
                    self.dirt_cooldown[self.pos] = c.dirt_cooldown_steps
            else:
                parts['clean'] -= c.waste_penalty
            self.battery = max(0.,self.battery-float(self.np_random.uniform(*c.clean_energy)))
        elif a==5:
            parts['charge'] = -c.charge_cost
            if self.pos!=self.dock:
                parts['charge'] -= c.away_charge_penalty
            elif self.battery>=c.capacity:
                parts['charge'] -= c.full_charge_penalty
            else:
                self.battery = min(c.capacity,self.battery+float(self.np_random.uniform(*c.charge_gain)))
        else:
            parts['stay'] = -c.stay_cost
            self.battery = max(0.,self.battery-float(self.np_random.uniform(*c.stay_energy)))
        depleted = self.battery==0 and self.pos!=self.dock
        if depleted:
            self.pos = self.dock
            self.depletions += 1
            parts['relocation'] = -c.relocation_cost
        # Categorize intermediate dirt AFTER cleaning, then apply a common base law.
        exogenous = 0.
        for p in self.cleanable_cells:
            d = self.dirt[p]
            if self.dirt_cooldown[p]>0:
                self.dirt_cooldown[p] -= 1
                continue
            if self.np_random.random()>=c.dirt_spawn_probability:
                continue
            increment = c.dirt_weights[self._category(d)]*float(self.np_random.uniform(*c.dirt_increment))
            self.dirt[p] = min(c.dmax,d+increment)
            exogenous += self.dirt[p]-d
        after = sum(self.dirt.values())
        denominator = c.dmax*len(self.cleanable_cells)
        parts['global_cleanliness'] = c.alpha_global*((before-after) if c.reward_mode=='progress' else -after)/denominator
        self.steps += 1
        return self._obs(),float(sum(parts.values())),False,self.steps>=self.max_steps,{
            'action':self.ACTIONS[a],'total_dirt':after,'normalized_dirt':after/denominator,
            'dirt_removed':removed,'exogenous_added':exogenous,'reward_parts':parts,
            'battery_depleted':depleted,'manual_reset':depleted,'blocked':blocked,'slipped':slipped,
            'clean_cell_fraction':sum(d==0 for d in self.dirt.values())/len(self.cleanable_cells),
            'near_clean_cell_fraction':sum(d<=c.near_clean_fraction*c.dmax for d in self.dirt.values())/len(self.cleanable_cells)}


def write_json(path,value):
    Path(path).write_text(json.dumps(value,indent=2),encoding='utf-8')


def save_rows(path,rows):
    with Path(path).open('w',newline='',encoding='utf-8') as f:
        w = csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def evaluate_model(model,config,seeds,deterministic=False,policy_seed=4242):
    envs = [ContinuousCleaningEnv(config) for _ in seeds]
    obs = np.array([e.reset(seed=int(s))[0] for e,s in zip(envs,seeds)])
    rows = [dict(seed=int(s),initial_dirt=e.initial_dirt,reward=0.,mean_normalized_dirt=0.,
                 mean_clean_cell_fraction=0.,mean_near_clean_cell_fraction=0.,
                 depletions=0,dirt_removed=0.,exogenous_added=0.,all_clean_time_fraction=0.,
                 **{a:0 for a in e.ACTIONS}) for e,s in zip(envs,seeds)]
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(policy_seed)
        for _ in range(config.max_steps):
            actions,_ = model.predict(obs,deterministic=deterministic)
            for i,(e,a) in enumerate(zip(envs,actions)):
                obs[i],r,_,_,info = e.step(a)
                row = rows[i]
                row['reward'] += r
                row['mean_normalized_dirt'] += info['normalized_dirt']/config.max_steps
                row['mean_clean_cell_fraction'] += info['clean_cell_fraction']/config.max_steps
                row['mean_near_clean_cell_fraction'] += info['near_clean_cell_fraction']/config.max_steps
                row['all_clean_time_fraction'] += int(info['total_dirt']==0)/config.max_steps
                row['depletions'] += int(info['battery_depleted'])
                row['dirt_removed'] += info['dirt_removed']
                row['exogenous_added'] += info['exogenous_added']
                row[info['action']] += 1
    for row,e in zip(rows,envs):
        row.update(final_dirt=sum(e.dirt.values()),final_all_clean=sum(e.dirt.values())==0,steps=e.steps)
        e.close()
    keys = ['mean_normalized_dirt','mean_clean_cell_fraction','mean_near_clean_cell_fraction','all_clean_time_fraction']
    metrics = {k:float(np.mean([r[k] for r in rows])) for k in keys}
    metrics.update(episodes=len(rows),mean_reward=float(np.mean([r['reward'] for r in rows])),
                   mean_final_dirt=float(np.mean([r['final_dirt'] for r in rows])),
                   mean_depletions=float(np.mean([r['depletions'] for r in rows])),
                   final_all_clean_rate=float(np.mean([r['final_all_clean'] for r in rows])),
                   deterministic_policy=deterministic,policy_seed=policy_seed)
    return metrics,rows


class DifferentialRewardEnv(VecEnvWrapper):
    """Online average-reward baseline for differential PPO (gamma=1).

    Monitor and evaluation retain raw reward. Centering occurs before SB3 adds
    timeout value bootstraps, so those estimates never contaminate rho.
    """
    def __init__(self,venv,beta=.001):
        super().__init__(venv)
        self.beta = beta
        self.rho = 0.
        self.initialized = False

    def reset(self):
        return self.venv.reset()

    def step_wait(self):
        obs,rewards,dones,infos = self.venv.step_wait()
        mean_reward = float(np.mean(rewards))
        if not self.initialized:
            self.rho = mean_reward
            self.initialized = True
        baseline = self.rho
        self.rho += self.beta*(mean_reward-self.rho)
        return obs,rewards-baseline,dones,infos


class ProgressEvalCallback(BaseCallback):
    def __init__(self,config,out,freq,episodes):
        super().__init__()
        self.config,self.out,self.freq = config,out,freq
        self.seeds = list(range(90000,90000+episodes))
        self.next_eval = freq
        self.best = None
        self.history = []
        self.counts = dict.fromkeys(ContinuousCleaningEnv.ACTIONS,0)

    def evaluate(self,phase='rollout'):
        metrics,_ = evaluate_model(self.model,self.config,self.seeds)
        # Predeclared operational criterion: sustained cleanliness, then depletion.
        # Predeclared safety constraint: at most 0.05 depletions per 1000 steps.
        dep_rate = metrics['mean_depletions']*1000/self.config.max_steps
        feasible = dep_rate <= .05
        rank = (int(feasible),0. if feasible else -dep_rate,
                -metrics['mean_normalized_dirt'],-dep_rate,metrics['mean_reward'])
        if self.best is None or rank>self.best:
            self.best = rank
            self.model.save(self.out/'best_model')
            write_json(self.out/'best_checkpoint.json',dict(timesteps=self.num_timesteps,
                       average_reward_estimate=getattr(self.model.get_env(),'rho',None),**metrics))
        n = sum(self.counts.values())
        self.history.append(dict(timesteps=self.num_timesteps,phase=phase,train_transitions=n,
                                 **metrics,**{f'train_{a}':v/n if n else None for a,v in self.counts.items()}))
        save_rows(self.out/'progress_eval.csv',self.history)
        self.counts = dict.fromkeys(self.counts,0)
        print(f"[validation {self.num_timesteps:,}] mean dirt={metrics['mean_normalized_dirt']:.2%} "
              f"near-clean cells={metrics['mean_near_clean_cell_fraction']:.2%} "
              f"depletion/episode={metrics['mean_depletions']:.2f}",flush=True)

    def _on_step(self):
        for info in self.locals['infos']:
            self.counts[info['action']] += 1
        if self.num_timesteps>=self.next_eval:
            self.next_eval += self.freq
            self.evaluate()
        return True

    def _on_training_end(self):
        # Include the final updated policy, not just a mid-rollout checkpoint.
        self.evaluate(phase='training_end')


def plot_history(out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    with (out/'progress_eval.csv').open(encoding='utf-8') as f:
        rows = list(csv.DictReader(f))
    fig,axes = plt.subplots(1,3,figsize=(13,4),constrained_layout=True)
    for ax,key,label in zip(axes,['mean_normalized_dirt','mean_near_clean_cell_fraction','mean_depletions'],
                            ['Mean normalized dirt (fraction)','Near-clean cells (fraction)','Depletions per episode']):
        ax.plot([int(r['timesteps']) for r in rows],[float(r[key]) for r in rows])
        ax.set(xlabel='Training transitions',ylabel=label,title=label)
        ax.grid(alpha=.2)
    fig.savefig(out/'validation.png',dpi=140)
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
                       if 'class TaskConfig:' in cell and 'class ContinuousCleaningEnv(' in cell)
            text = shell.transform_cell(raw)
        except (NameError, AttributeError, StopIteration) as exc:
            raise RuntimeError('Cannot archive notebook code; supply --source-file or run the whole script in one cell.') from exc
    target = out/'source_snapshot.py'
    target.write_text(text,encoding='utf-8')
    return hashlib.sha256(target.read_bytes()).hexdigest()


def run(args):
    torch.set_num_threads(args.threads)
    config = TaskConfig(grid_size=args.grid,max_steps=args.horizon,reward_mode=args.reward_mode or ('progress' if args.objective=='discounted' else 'remaining'),
                        movement_success_probability=args.move_success,dirt_increment=(0.,args.dirt_increment_max))
    if args.config:
        config = TaskConfig(**json.loads(Path(args.config).read_text(encoding='utf-8')))
    if args.alpha_global is not None:
        config.alpha_global = args.alpha_global
    expected_mode = 'remaining' if args.objective=='average' else 'progress'
    if config.reward_mode != expected_mode:
        raise ValueError('Reward mode must match objective: average/remaining or discounted/progress')
    if not args.config:
        config.dirt_spawn_probability = args.spawn_probability if args.spawn_probability is not None else (.005 if args.scenario=='rare' else .05)
        config.dirt_cooldown_steps = args.cooldown_steps if args.cooldown_steps is not None else (20 if args.scenario=='cooldown' else 0)
    ContinuousCleaningEnv(config).close()  # validate before creating output
    name = args.run_name or f'{args.objective}_{config.reward_mode}_{args.scenario}_p{config.dirt_spawn_probability:g}_cd{config.dirt_cooldown_steps}_stay0_a{config.alpha_global:g}_lr1e-4_h{config.max_steps}_{args.timesteps/1e6:g}m'
    if Path(name).name!=name or name in ('.','..'):
        raise ValueError('run-name must be a single folder name')
    out = LOG_ROOT/f'{config.grid_size}x{config.grid_size}'/name
    if not args.run_name:
        repeat = 2
        while out.exists():
            out = LOG_ROOT/f'{config.grid_size}x{config.grid_size}'/f'{name}_repeat{repeat}'
            repeat += 1
    out.mkdir(parents=True,exist_ok=False)
    digest = snapshot_source(out,args.source_file)
    manifest = dict(schema_version=3,task='continuing_cleanliness',algorithm='PPO',
                    environment_class='ContinuousCleaningEnv',config_class='TaskConfig',
                    observation='14 local features; no memory; no action masks; delta_x east/delta_y north',
                    dirt='dynamic_continuous',transition='stochastic',config=asdict(config),arguments=vars(args),
                    source_sha256=digest,source_snapshot_available=digest is not None,
                    validation_seeds=list(range(90000,90000+args.validation_episodes)),
                    test_seeds=list(range(1000000,1000000+args.eval_episodes)),
                    selection='sampled: prefer depletion rate <=0.05 per 1000 steps, then minimum dirt; if none feasible minimize depletion rate first',
                    policy_sampling_seed=4242,observation_features=14,memory=False,action_masking=False,
                    optimizer_objective=('differential PPO: remaining reward minus online rho; gamma=1, lambda=.95'
                                         if args.objective=='average' else 'discounted PPO: progress reward; gamma=.995'),
                    average_reward_beta=args.average_reward_beta if args.objective=='average' else None,
                    paper_deviations=['post-clean cooldown introduces hidden per-cell timers beyond Section 3'] if config.dirt_cooldown_steps else [],
                    dirt_distribution=dict(event_probability=config.dirt_spawn_probability,base_increment=config.dirt_increment,
                                           cooldown_steps=config.dirt_cooldown_steps,cooldown_includes_cleaning_transition=True),
                    stochastic_parameters='Explicit experiment choices; not numerical claims from paper Sections 3-4',
                    versions=dict(python=platform.python_version(),torch=torch.__version__,numpy=np.__version__,
                                  gymnasium=gym.__version__,stable_baselines3=stable_baselines3.__version__))
    write_json(out/'manifest.json',manifest)
    env = DummyVecEnv([lambda i=i:Monitor(ContinuousCleaningEnv(config),str(out/f'train_{i}.monitor.csv')) for i in range(args.n_envs)])
    env.seed(args.seed)
    if args.objective=='average':
        env = DifferentialRewardEnv(env,args.average_reward_beta)
    model = PPO('MlpPolicy',env,seed=args.seed,device='cpu',verbose=0,n_steps=256,batch_size=256,
                n_epochs=4,learning_rate=1e-4,gamma=1. if args.objective=='average' else .995,gae_lambda=.95,ent_coef=.03,
                clip_range=.2,max_grad_norm=.5,target_kl=.03,policy_kwargs=dict(net_arch=[128,128]))
    cb = ProgressEvalCallback(config,out,args.eval_freq,args.validation_episodes)
    print(f'Output: {out}\nConfig: {asdict(config)}\nNo memory, no masks. Budget {args.timesteps:,}',flush=True)
    started = time.perf_counter()
    model.learn(total_timesteps=args.timesteps,callback=cb)
    model.save(out/'last_model')
    result = dict(config=asdict(config),actual_timesteps=model.num_timesteps,
                  average_reward_estimate=getattr(env,'rho',None),
                  training_seconds=time.perf_counter()-started,evaluations={},test_status='not_run')
    if not args.skip_test:
        for checkpoint in ('best','last'):
            candidate = PPO.load(out/f'{checkpoint}_model.zip',device='cpu')
            for deterministic in (False,True):
                mode = 'argmax' if deterministic else 'sampled'
                metrics,rows = evaluate_model(candidate,config,manifest['test_seeds'],deterministic)
                result['evaluations'][f'{checkpoint}_{mode}'] = metrics
                save_rows(out/f'test_{checkpoint}_{mode}.csv',rows)
                print(f'[test {checkpoint} {mode}] {metrics}',flush=True)
        result['test_status'] = 'evaluated_once_after_training'
    write_json(out/'results.json',result)
    plot_history(out)
    env.close()
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--grid',type=int,choices=[4,7],default=4)
    p.add_argument('--horizon',type=int,default=2000)
    p.add_argument('--timesteps',type=int,default=10000000)
    p.add_argument('--seed',type=int,default=123)
    p.add_argument('--n-envs',type=int,default=8)
    p.add_argument('--threads',type=int,default=1)
    p.add_argument('--eval-freq',type=int,default=50000)
    p.add_argument('--validation-episodes',type=int,default=128)
    p.add_argument('--eval-episodes',type=int,default=100)
    p.add_argument('--objective',choices=['discounted','average'],default='discounted')
    p.add_argument('--average-reward-beta',type=float,default=.001,help='Online rho update rate for differential PPO')
    p.add_argument('--reward-mode',choices=['progress','remaining'],help='Must match objective')
    p.add_argument('--move-success',type=float,default=.9)
    p.add_argument('--dirt-increment-max',type=float,default=.10)
    p.add_argument('--run-name')
    p.add_argument('--scenario',choices=['baseline','rare','cooldown'],default='rare')
    p.add_argument('--spawn-probability',type=float,help='Override scenario event probability per cell')
    p.add_argument('--cooldown-steps',type=int,help='Growth updates skipped after clearing positive dirt, including that transition')
    p.add_argument('--alpha-global',type=float)
    p.add_argument('--tuning',type=int,choices=range(1,6),help='7x7 preset; overrides grid, horizon, budget and reward settings')
    p.add_argument('--config',help='Complete TaskConfig JSON; overrides task-related flags')
    p.add_argument('--source-file',help='For pasted notebook cells: path to this same source to archive')
    p.add_argument('--skip-test',action='store_true')
    p.add_argument('-f',help=argparse.SUPPRESS)
    args,unknown = p.parse_known_args(argv)
    if unknown:
        print(f"Ignoring notebook/unknown arguments: {unknown}",flush=True)
    if not 0 < args.average_reward_beta <= 1:
        p.error('--average-reward-beta must be in (0,1]')
    if args.tuning:
        if args.tuning != 1:
            p.error('Old tuning 2-5 used remaining reward with discounted PPO; use archived snapshots for those experiments')
        if args.config:
            p.error('--tuning cannot be combined with --config')
        # Compare one change at a time; stochastic dynamics stay fixed.
        presets = {1:('discounted',1000,5000000,10.),
                   2:('average',1000,5000000,10.),
                   3:('average',2000,5000000,10.),
                   4:('average',2000,5000000,15.),
                   5:('average',2000,5000000,20.)}
        args.objective,args.horizon,args.timesteps,args.alpha_global = presets[args.tuning]
        args.grid,args.reward_mode,args.move_success,args.dirt_increment_max = 7,None,.9,.02
        args.run_name = args.run_name or f'dyn7_tuning{args.tuning}_seed{args.seed}_'+time.strftime('%Y%m%d_%H%M%S')
    for key in ('horizon','timesteps','n_envs','threads','eval_freq','validation_episodes','eval_episodes'):
        if getattr(args,key)<1:
            p.error(f'{key} must be positive')
    run(args)
    return 0


if __name__=='__main__':
    flags = {'--average-reward-beta','--scenario','--spawn-probability','--cooldown-steps','--tuning','--alpha-global','--objective','--timesteps','--seed','--eval-episodes','--grid','--horizon',
             '--n-envs','--threads','--eval-freq','--validation-episodes','--reward-mode',
             '--move-success','--dirt-increment-max','--run-name','--config','--source-file','--skip-test','--help','-h'}
    if any(x.split('=',1)[0] in flags for x in sys.argv[1:]):
        raise SystemExit(main())
    # Section 3 discounted branch; standalone Kaggle entrypoint.
    raise SystemExit(main(['--scenario','baseline','--objective','average','--grid','4','--horizon','2000',
                           '--alpha-global','10','--timesteps','10000000',
                           '--seed','123','--eval-episodes','100']))
