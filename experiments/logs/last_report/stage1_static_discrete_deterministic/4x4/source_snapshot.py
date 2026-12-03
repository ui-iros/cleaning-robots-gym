"""Standalone dynamic / stochastic / continuous-dirt PPO experiment.

Kaggle dependency cell: !pip install -q stable-baselines3 gymnasium matplotlib
Run this file directly, or: python kaggle.py --run-name dynamic01
Paper Section 3 reward structure with tuned constants and zero Stay action cost.
No memory, recurrent policy, action masks, exploration or completion bonuses.
"""
get_ipython().system('pip install -q stable-baselines3 gymnasium matplotlib')
"""Standalone static / deterministic / discrete-dirt PPO experiment, WITHOUT memory.
The filename denotes a target, not an achieved 100% success rate.

Kaggle dependency cell: !pip install -q stable-baselines3 gymnasium matplotlib
Run this file directly, or: python kaggle_100_nondyn_deter_diskret.py --run-name static_local01
Paper Section 3 dynamics/rewards, with tuned constants and requested Stay cost.
No memory, recurrent policy, action masks, exploration or completion bonuses.
"""
get_ipython().system('pip install -q stable-baselines3 gymnasium matplotlib')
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
from stable_baselines3.common.vec_env import DummyVecEnv

ROOT = Path(__file__).resolve().parent if '__file__' in globals() else Path.cwd()
LOG_ROOT = ROOT/'logs'/'no_memory'/'stage1_static_discrete_deterministic'


@dataclass
class TaskConfig:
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
    near_clean_fraction: float = .05  # diagnostic threshold only; not a transition/reward threshold


class StandaloneCleaningRobotEnv(gym.Env):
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
        if (c.dmax != 3 or c.movement_success_probability != 1 or
                c.dirt_increment != (0.,0.) and list(c.dirt_increment) != [0.,0.]):
            raise ValueError('Static variant requires Dmax=3, movement success=1 and no growth')
        for name in ('move_energy','clean_energy','stay_energy','charge_gain','cleaning_amount','initial_battery'):
            if getattr(c,name)[0] != getattr(c,name)[1]:
                raise ValueError(f'{name} must be deterministic')
        if c.cleaning_amount[0] != 1:
            raise ValueError('Discrete cleaning removes one dirt unit')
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
        self.dirt = {p:int(self.np_random.choice(4,p=c.initial_dirt_probs)) for p in self.cleanable_cells}
        self.initial_dirt = sum(self.dirt.values())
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
            increment = c.dirt_weights[self._category(d)]*float(self.np_random.uniform(*c.dirt_increment))
            self.dirt[p] = min(c.dmax,d+increment)
            exogenous += self.dirt[p]-d
        after = sum(self.dirt.values())
        denominator = c.dmax*len(self.cleanable_cells)
        parts['global_cleanliness'] = c.alpha_global*((before-after) if c.reward_mode=='progress' else -after)/denominator
        self.steps += 1
        return self._obs(),float(sum(parts.values())),False,self.steps>=self.max_steps,{
            'action':self.ACTIONS[a],'is_success':after==0,'total_dirt':after,'normalized_dirt':after/denominator,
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


def evaluate_model(model, config, seeds, deterministic=False, policy_seed=4242):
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


class ProgressEvalCallback(BaseCallback):
    def __init__(self,config,out,freq,episodes):
        super().__init__()
        self.config,self.out,self.freq = config,out,freq
        self.seeds = list(range(90000,90000+episodes))
        self.next_eval = freq
        self.best = None
        self.history = []
        self.counts = dict.fromkeys(StandaloneCleaningRobotEnv.ACTIONS,0)

    def evaluate(self,phase='rollout'):
        metrics,_ = evaluate_model(self.model,self.config,self.seeds)
        # Predeclared static criterion: all-clean success, dirt, depletion, steps.
        rank = (metrics['success_rate'],-metrics['mean_final_dirt'],-metrics['mean_depletions'],-metrics['mean_steps'])
        if self.best is None or rank>self.best:
            self.best = rank
            self.model.save(self.out/'best_model')
            write_json(self.out/'best_checkpoint.json',dict(timesteps=self.num_timesteps,**metrics))
        n = sum(self.counts.values())
        self.history.append(dict(timesteps=self.num_timesteps,phase=phase,train_transitions=n,
                                 **metrics,**{f'train_{a}':v/n if n else None for a,v in self.counts.items()}))
        save_rows(self.out/'progress_eval.csv',self.history)
        self.counts = dict.fromkeys(self.counts,0)
        print(f"[validation {self.num_timesteps:,}] SR={metrics['success_rate']:.1%} "
              f"remaining dirt={metrics['mean_final_dirt']:.3f} "
              f"depletions={metrics['mean_depletions']:.2f}",flush=True)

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
    for ax,key,label in zip(axes,['success_rate','mean_final_dirt','mean_depletions'],
                            ['All-clean success fraction','Remaining dirt (units)','Depletions per episode']):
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
                       if 'class TaskConfig:' in cell and 'class StandaloneCleaningRobotEnv(' in cell)
            text = shell.transform_cell(raw)
        except (NameError, AttributeError, StopIteration) as exc:
            raise RuntimeError('Cannot archive notebook code; supply --source-file or run the whole script in one cell.') from exc
    target = out/'source_snapshot.py'
    target.write_text(text,encoding='utf-8')
    return hashlib.sha256(target.read_bytes()).hexdigest()


def run(args):
    torch.set_num_threads(args.threads)
    config = TaskConfig(grid_size=args.grid,max_steps=args.horizon or (500 if args.grid==4 else 2000),reward_mode=args.reward_mode or ('progress' if args.objective=='discounted' else 'remaining'),
                        movement_success_probability=args.move_success,dirt_increment=(0.,args.dirt_increment_max))
    if args.config:
        config = TaskConfig(**json.loads(Path(args.config).read_text(encoding='utf-8')))
    StandaloneCleaningRobotEnv(config).close()  # validate before creating output
    stay_label = '0' if config.stay_cost==0 else f'minus{config.stay_cost:g}'
    name = args.run_name or f'static_stay{stay_label}_lr3e-4_h{config.max_steps}_{args.timesteps/1e6:g}m'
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
                    environment_class='StandaloneCleaningRobotEnv',config_class='TaskConfig',
                    observation='14 local features; no memory; no action masks; delta_x east/delta_y north',
                    dirt='static_discrete',transition='deterministic',config=asdict(config),arguments=vars(args),
                    source_sha256=digest,source_snapshot_available=digest is not None,
                    validation_seeds=list(range(90000,90000+args.validation_episodes)),
                    test_seeds=list(range(1000000,1000000+args.eval_episodes)),
                    selection='maximum all-clean SR, then minimum dirt, depletions, steps; sampled policy',
                    policy_sampling_seed=4242,observation_features=14,memory=False,action_masking=False,
                    optimizer_objective='discounted PPO, gamma=0.995; objective selects global reward formula only',
                    paper_deviations=['static dirt, deterministic transition, discrete dirt requested'],
                    comparison_baseline='20261115_090240; restored snapshot with Stay cost changed to zero',
                    transition_parameters='Fixed action effects; initial dirt map sampled per episode',
                    versions=dict(python=platform.python_version(),torch=torch.__version__,numpy=np.__version__,
                                  gymnasium=gym.__version__,stable_baselines3=stable_baselines3.__version__))
    write_json(out/'manifest.json',manifest)
    env = DummyVecEnv([lambda i=i:Monitor(StandaloneCleaningRobotEnv(config),str(out/f'train_{i}.monitor.csv')) for i in range(args.n_envs)])
    env.seed(args.seed)
    model = PPO('MlpPolicy',env,seed=args.seed,device='cpu',verbose=0,n_steps=256,batch_size=256,
                n_epochs=4,learning_rate=3e-4,gamma=.995,gae_lambda=.95,ent_coef=.03,
                clip_range=.2,max_grad_norm=.5,target_kl=.03,policy_kwargs=dict(net_arch=[128,128]))
    cb = ProgressEvalCallback(config,out,args.eval_freq,args.validation_episodes)
    print(f'Output: {out}\nConfig: {asdict(config)}\nNo memory, no masks. Budget {args.timesteps:,}',flush=True)
    started = time.perf_counter()
    model.learn(total_timesteps=args.timesteps,callback=cb)
    model.save(out/'last_model')
    result = dict(config=asdict(config),actual_timesteps=model.num_timesteps,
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
    p.add_argument('--horizon',type=int)
    p.add_argument('--timesteps',type=int,default=2000000)
    p.add_argument('--seed',type=int,default=123)
    p.add_argument('--n-envs',type=int,default=8)
    p.add_argument('--threads',type=int,default=1)
    p.add_argument('--eval-freq',type=int,default=50000)
    p.add_argument('--validation-episodes',type=int,default=32)
    p.add_argument('--eval-episodes',type=int,default=100)
    p.add_argument('--objective',choices=['average','discounted'],default='discounted',
                   help='Select paper global reward formula; PPO still uses gamma=0.995 in both modes')
    p.add_argument('--reward-mode',choices=['progress','remaining'],help='Explicit override for global reward formula')
    p.add_argument('--move-success',type=float,choices=[1.],default=1.)
    p.add_argument('--dirt-increment-max',type=float,choices=[0.],default=0.)
    p.add_argument('--run-name')
    p.add_argument('--config',help='Complete TaskConfig JSON; overrides task-related flags')
    p.add_argument('--source-file',help='For pasted notebook cells: path to this same source to archive')
    p.add_argument('--skip-test',action='store_true')
    p.add_argument('-f',help=argparse.SUPPRESS)
    args,unknown = p.parse_known_args(argv)
    if unknown:
        print(f"Ignoring notebook/unknown arguments: {unknown}",flush=True)
    for key in ('horizon','timesteps','n_envs','threads','eval_freq','validation_episodes','eval_episodes'):
        if getattr(args,key) is not None and getattr(args,key)<1:
            p.error(f'{key} must be positive')
    run(args)
    return 0


if __name__=='__main__':
    flags = {'--objective','--timesteps','--seed','--eval-episodes','--grid','--horizon',
             '--n-envs','--threads','--eval-freq','--validation-episodes','--reward-mode',
             '--move-success','--dirt-increment-max','--run-name','--config','--source-file','--skip-test','--help','-h'}
    if any(x.split('=',1)[0] in flags for x in sys.argv[1:]):
        raise SystemExit(main())
    # Next stage: 7x7. Completed 4x4 runs retain their exact source snapshots.
    raise SystemExit(main(['--objective','discounted','--grid','4','--horizon','2000','--timesteps','2000000',
                           '--seed','123','--eval-episodes','100']))
