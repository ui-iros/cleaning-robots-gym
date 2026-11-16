"""Static discrete dirt, deterministic transitions, episodic all-clean benchmark.

Kaggle: !pip install -q stable-baselines3 sb3-contrib gymnasium matplotlib
Run: python experiments/kaggle_100_memory.py --grid 7 --run-name pilot01
This masked-PPO variant is NOT a reproduction of the old paper configuration.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import platform
import shutil
import time
from dataclasses import asdict, dataclass
from pathlib import Path
import gymnasium as gym
import numpy as np
import torch
import stable_baselines3
import sb3_contrib
from gymnasium import spaces
from sb3_contrib import MaskablePPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv

ROOT = Path(__file__).resolve().parent if '__file__' in globals() else Path.cwd()
LOG_ROOT = ROOT / 'logs' / 'memory' / 'stage1_static_discrete_deterministic'


@dataclass
class TaskConfig:
    grid_size: int = 7
    max_steps: int = 2000
    dirt_profile: str = 'heavy'
    observation: str = 'memory'
    reward_mode: str = 'progress'
    move_cost: float = .05
    stay_cost: float = 1.
    collision_cost: float = 2.
    clean_reward_per_unit: float = 5.
    clean_cost: float = .1
    invalid_cost: float = 2.
    charge_cost: float = .05
    relocation_cost: float = 60.
    visit_bonus: float = .5
    observe_bonus: float = .1
    completion_bonus: float = 20.


class StandaloneCleaningRobotEnv(gym.Env):
    """Local sensing plus persistent memory, with no unseen dirt in obs/masks.

    Masking removes invalid actions, not navigation choices. Stay remains valid.
    Success means all dirt zero; depletion-free success is a separate metric.
    """
    ACTIONS = ('N', 'S', 'E', 'W', 'Clean', 'Charge', 'Stay')
    LOCAL_OFFSETS = ((0,0),(-1,0),(0,1),(1,0),(0,-1),(-1,-1),(-1,1),(1,1),(1,-1))
    DELTAS = ((-1,0),(1,0),(0,1),(0,-1))

    def __init__(self, config: TaskConfig | None = None):
        super().__init__()
        self.config = config or TaskConfig()
        c = self.config
        if c.grid_size not in (4,7) or c.max_steps < 1:
            raise ValueError('grid_size must be 4 or 7 and max_steps positive')
        if c.observation not in ('local','memory') or c.dirt_profile not in ('light','heavy'):
            raise ValueError('Unknown observation or dirt profile')
        self.rows = self.cols = c.grid_size
        self.max_steps = c.max_steps
        self.dock = (1,1)
        self.obstacles = ({(2,3),(3,2)} if self.rows == 4 else {(2,4),(3,6),(4,2),(5,5),(6,3)})
        self.cells = [(r,col) for r in range(1,self.rows+1) for col in range(1,self.cols+1)]
        self.cleanable_cells = [p for p in self.cells if p not in self.obstacles and p != self.dock]
        self.index = {p:i for i,p in enumerate(self.cells)}
        self.capacity = 100
        self.dirt_probs = ([.70,.20,.08,.02] if c.dirt_profile == 'light' else [.45,.25,.20,.10])
        size = 14 if c.observation == 'local' else 14+4*len(self.cells)
        self.observation_space = spaces.Box(-1,1,(size,),dtype=np.float32)
        self.action_space = spaces.Discrete(7)

    def _valid(self, p):
        return 1 <= p[0] <= self.rows and 1 <= p[1] <= self.cols and p not in self.obstacles

    def _sense(self):
        # Once per transition; observation getters never mutate memory. No TTL.
        before = len(self.observed)
        for dr,dc in self.LOCAL_OFFSETS:
            p = (self.pos[0]+dr,self.pos[1]+dc)
            if p in self.index:
                self.observed.add(p)
                self.memory_dirt[self.index[p]] = self.dirt.get(p,0)/3
        return len(self.observed)-before

    def _obs(self):
        local = []
        for dr,dc in self.LOCAL_OFFSETS:
            p = (self.pos[0]+dr,self.pos[1]+dc)
            status = 0 if not self._valid(p) else 1 if p == self.dock else 2+self.dirt[p]
            local.append(2*status/5-1)
        delta = np.array(self.dock)-np.array(self.pos)
        relative = np.sign(delta)*np.ceil(3*np.abs(delta)/(self.rows-1))/3
        obs = [(self.pos[0]-1)*2/(self.rows-1)-1,(self.pos[1]-1)*2/(self.cols-1)-1,
               self.battery/50-1,*local,*relative]
        if self.config.observation == 'memory':
            # Separate known / blocked / remembered dirt / visited channels.
            obs.extend([*[float(p in self.observed) for p in self.cells],
                        *[float(p in self.observed and p in self.obstacles) for p in self.cells],
                        *self.memory_dirt,*[float(p in self.visited) for p in self.cells]])
        return np.asarray(obs,dtype=np.float32)

    def action_masks(self):
        moves = [self.battery > 0 and self._valid((self.pos[0]+dr,self.pos[1]+dc)) for dr,dc in self.DELTAS]
        return np.array([*moves,self.battery >= 2 and self.dirt.get(self.pos,0)>0,
                         self.pos == self.dock and self.battery < self.capacity,True],dtype=bool)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.pos = self.dock
        self.battery = self.capacity
        self.dirt = {p:int(self.np_random.choice(4,p=self.dirt_probs)) for p in self.cleanable_cells}
        self.initial_dirt = sum(self.dirt.values())
        self.steps = self.depletions = 0
        self.visited = {self.pos}
        self.observed = set()
        self.memory_dirt = np.zeros(len(self.cells),dtype=np.float32)
        self._sense()
        return self._obs(), {'initial_dirt':self.initial_dirt}

    def step(self, action):
        a = int(action)
        if not self.action_space.contains(a):
            raise ValueError('Invalid action index')
        c = self.config
        before = sum(self.dirt.values())
        reward = 0.
        bump = invalid = False
        if a < 4:
            dr,dc = self.DELTAS[a]
            target = (self.pos[0]+dr,self.pos[1]+dc)
            reward -= c.move_cost
            if self.battery > 0 and self._valid(target):
                self.pos = target
            else:
                bump = invalid = True
                reward -= c.collision_cost
            self.battery = max(0,self.battery-1)
        elif a == 4:
            reward -= c.clean_cost
            if self.battery >= 2 and self.dirt.get(self.pos,0)>0:
                self.dirt[self.pos] -= 1
                reward += c.clean_reward_per_unit
            else:
                invalid = True
                reward -= c.invalid_cost
            self.battery = max(0,self.battery-2)
        elif a == 5:
            reward -= c.charge_cost
            if self.pos == self.dock and self.battery < self.capacity:
                self.battery = min(self.capacity,self.battery+5)
            else:
                invalid = True
                reward -= c.invalid_cost
        else:
            reward -= c.stay_cost
        new_visit = self.pos not in self.visited
        self.visited.add(self.pos)
        reward += c.visit_bonus*new_visit + c.observe_bonus*self._sense()
        depleted = self.battery == 0 and self.pos != self.dock
        if depleted:
            self.depletions += 1
            reward -= c.relocation_cost
            self.pos = self.dock
            self._sense()
        after = sum(self.dirt.values())
        if c.reward_mode == 'remaining':
            reward -= .1*after/(3*len(self.cleanable_cells))
        self.steps += 1
        success = after == 0
        if success and before > 0:
            reward += c.completion_bonus
        return self._obs(),float(reward),success,self.steps >= self.max_steps and not success, {
            'action':self.ACTIONS[a],'total_dirt':after,'is_success':success,
            'battery_depleted':depleted,'manual_reset':depleted,'bump':bump,
            'invalid_action':invalid,'dirt_removed':before-after}


def write_json(path, value):
    Path(path).write_text(json.dumps(value,indent=2),encoding='utf-8')


def save_rows(path, rows):
    with Path(path).open('w',newline='',encoding='utf-8') as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def evaluate_model(model, config, seeds, deterministic=False, policy_seed=4242):
    """Fixed ordered seed batch; callbacks preserve the training torch RNG."""
    envs = [StandaloneCleaningRobotEnv(config) for _ in seeds]
    obs = np.array([e.reset(seed=int(s))[0] for e,s in zip(envs,seeds)])
    rows = [dict(seed=int(s),initial_dirt=e.initial_dirt,final_dirt=e.initial_dirt,
                 success=e.initial_dirt == 0,steps=0,reward=0.,depletions=0,
                 bumps=0,invalid_actions=0,last_clean_step=0,
                 coverage=1/(len(e.cleanable_cells)+1),
                 observed_coverage=len(e.observed-set(e.obstacles))/(len(e.cleanable_cells)+1),
                 **{a:0 for a in e.ACTIONS}) for e,s in zip(envs,seeds)]
    active = np.array([e.initial_dirt>0 for e in envs])
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(policy_seed)
        while active.any():
            idx = np.flatnonzero(active)
            masks = np.array([envs[i].action_masks() for i in idx])
            actions,_ = model.predict(obs[idx],deterministic=deterministic,action_masks=masks)
            for i,a in zip(idx,actions):
                e,row = envs[i],rows[i]
                obs[i],r,term,trunc,info = e.step(a)
                row['reward'] += r
                row['steps'] += 1
                row['depletions'] += int(info['battery_depleted'])
                row['bumps'] += int(info['bump'])
                row['invalid_actions'] += int(info['invalid_action'])
                row[info['action']] += 1
                if info['dirt_removed']:
                    row['last_clean_step'] = row['steps']
                if term or trunc:
                    active[i] = False
                    row.update(final_dirt=sum(e.dirt.values()),success=bool(term),
                               coverage=len(e.visited)/(len(e.cleanable_cells)+1),
                               observed_coverage=len(e.observed-set(e.obstacles))/(len(e.cleanable_cells)+1))
    for e in envs:
        e.close()
    n = sum(r['success'] for r in rows)
    metrics = dict(episodes=len(rows),successes=n,success_rate=n/len(rows),
                   mean_final_dirt=float(np.mean([r['final_dirt'] for r in rows])),
                   mean_steps=float(np.mean([r['steps'] for r in rows])),
                   mean_reward=float(np.mean([r['reward'] for r in rows])),
                   mean_depletions=float(np.mean([r['depletions'] for r in rows])),
                   depletion_free_success_rate=float(np.mean([r['success'] and not r['depletions'] for r in rows])),
                   mean_coverage=float(np.mean([r['coverage'] for r in rows])),
                   deterministic_policy=deterministic,policy_seed=policy_seed,
                   failed_seeds=[r['seed'] for r in rows if not r['success']])
    return metrics,rows


class ProgressEvalCallback(BaseCallback):
    def __init__(self, config, out, freq=50_000, episodes=32, patience=3):
        super().__init__()
        self.config,self.out,self.freq = config,out,freq
        self.seeds = list(range(90000,90000+episodes))
        self.patience = patience
        self.next_eval = freq
        self.best = None
        self.streak = 0
        self.history = []
        self.counts = dict.fromkeys(StandaloneCleaningRobotEnv.ACTIONS,0)

    def _on_step(self):
        # Count actual transitions, not shadowed Monitor attributes.
        for info in self.locals['infos']:
            self.counts[info['action']] += 1
        if self.num_timesteps < self.next_eval:
            return True
        self.next_eval += self.freq
        metrics,_ = evaluate_model(self.model,self.config,self.seeds)
        rank = (metrics['success_rate'],-metrics['mean_final_dirt'],-metrics['mean_depletions'],-metrics['mean_steps'])
        if self.best is None or rank > self.best:
            self.best = rank
            self.model.save(self.out/'best_model')
            write_json(self.out/'best_checkpoint.json',dict(timesteps=self.num_timesteps,**metrics))
        total = max(1,sum(self.counts.values()))
        self.history.append(dict(timesteps=self.num_timesteps,
                                 **{k:v for k,v in metrics.items() if k != 'failed_seeds'},
                                 **{f'train_{a}':v/total for a,v in self.counts.items()}))
        save_rows(self.out/'progress_eval.csv',self.history)
        self.counts = dict.fromkeys(self.counts,0)
        self.streak = self.streak+1 if metrics['success_rate'] == 1 else 0
        print(f"[validation {self.num_timesteps:,}] SR={metrics['success_rate']:.1%} "
              f"dirt={metrics['mean_final_dirt']:.2f} depletion={metrics['mean_depletions']:.2f} "
              f"steps={metrics['mean_steps']:.0f} perfect_streak={self.streak}",flush=True)
        return not (self.patience>0 and self.streak>=self.patience)


def plot_history(out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    with (out/'progress_eval.csv').open(encoding='utf-8') as f:
        rows = list(csv.DictReader(f))
    fig,axes = plt.subplots(1,3,figsize=(13,4),constrained_layout=True)
    for ax,key,label in zip(axes,['success_rate','mean_final_dirt','mean_depletions'],
                            ['Validation success fraction','Remaining dirt (units)','Depletions / episode']):
        ax.plot([int(r['timesteps']) for r in rows],[float(r[key]) for r in rows])
        ax.set(xlabel='Training transitions',ylabel=label,title=label)
        ax.grid(alpha=.2)
    fig.savefig(out/'validation.png',dpi=140)
    plt.close(fig)


def evaluate_saved_run(out):
    """One final test of frozen best/last models on the preregistered seed set."""
    out = Path(out)
    manifest = json.loads((out/'manifest.json').read_text(encoding='utf-8'))
    result = json.loads((out/'results.json').read_text(encoding='utf-8'))
    if result['test_status'] != 'not_run' or list(out.glob('test_*.csv')):
        raise ValueError('This run already has test evidence; refusing to overwrite it')
    config = TaskConfig(**manifest['config'])
    for checkpoint in ['best','last']:
        candidate = MaskablePPO.load(out/f'{checkpoint}_model.zip',device='cpu')
        for deterministic in [False,True]:
            mode = 'argmax' if deterministic else 'sampled'
            metrics,rows = evaluate_model(candidate,config,manifest['test_seeds'],deterministic,
                                         manifest['policy_sampling_seed'])
            result['evaluations'][f'{checkpoint}_{mode}'] = metrics
            save_rows(out/f'test_{checkpoint}_{mode}.csv',rows)
            print(f'[test {checkpoint} {mode}] {metrics}',flush=True)
    result['test_status'] = 'evaluated_once_after_training'
    write_json(out/'results.json',result)
    return result


def run(args):
    torch.set_num_threads(args.threads)
    config = TaskConfig(grid_size=args.grid,max_steps=args.horizon or (500 if args.grid==4 else 2000),
                        dirt_profile=args.dirt_profile,observation=args.observation,reward_mode=args.reward_mode,
                        visit_bonus=args.visit_bonus,observe_bonus=args.observe_bonus,relocation_cost=args.relocation_cost)
    budget = args.timesteps or (500_000 if args.grid==4 else 2_000_000)
    name = args.run_name or time.strftime('%Y%m%d_%H%M%S')
    if Path(name).name != name or name in ('.','..'):
        raise ValueError('run-name must be a single folder name')
    out = LOG_ROOT/f'{args.grid}x{args.grid}'/name
    out.mkdir(parents=True,exist_ok=False)
    source = Path(__file__) if '__file__' in globals() else None
    digest = hashlib.sha256(source.read_bytes()).hexdigest() if source and source.exists() else None
    if source and source.exists():
        shutil.copy2(source,out/'source_snapshot.py')
    manifest = dict(schema_version=2,task='episodic_all_clean',transition='deterministic',dirt='static_discrete',
                    algorithm='MaskablePPO',config=asdict(config),arguments=vars(args),
                    selection='fixed validation seeds; sampled policy; SR, dirt, depletion, steps',
                    validation_seeds=list(range(90000,90000+args.validation_episodes)),
                    test_seeds=list(range(args.test_seed_start,args.test_seed_start+args.eval_episodes)),
                    policy_sampling_seed=4242,source_sha256=digest,
                    versions=dict(python=platform.python_version(),torch=torch.__version__,
                                  stable_baselines3=stable_baselines3.__version__,sb3_contrib=sb3_contrib.__version__,
                                  gymnasium=gym.__version__,numpy=np.__version__))
    write_json(out/'manifest.json',manifest)
    env = DummyVecEnv([lambda i=i: Monitor(StandaloneCleaningRobotEnv(config),str(out/f'train_{i}.monitor.csv'))
                       for i in range(args.n_envs)])
    env.seed(args.seed)
    model = MaskablePPO('MlpPolicy',env,seed=args.seed,device='cpu',verbose=0,n_steps=256,batch_size=256,
                        n_epochs=4,learning_rate=args.learning_rate,gamma=.995,gae_lambda=.95,
                        ent_coef=args.ent_coef,clip_range=.2,max_grad_norm=.5,target_kl=.03,
                        policy_kwargs=dict(net_arch=[128,128]))
    cb = ProgressEvalCallback(config,out,args.eval_freq,args.validation_episodes,args.patience)
    start = time.perf_counter()
    print(f'Output: {out}\nConfig: {asdict(config)}\nBudget: {budget:,}',flush=True)
    model.learn(total_timesteps=budget,callback=cb)
    model.save(out/'last_model')
    if cb.best is None:
        metrics,_ = evaluate_model(model,config,cb.seeds)
        model.save(out/'best_model')
        write_json(out/'best_checkpoint.json',dict(timesteps=model.num_timesteps,**metrics))
    result = dict(actual_timesteps=model.num_timesteps,training_seconds=time.perf_counter()-start,
                  success_definition='total remaining dirt == 0 by horizon; depletion reported separately',
                  config=asdict(config),evaluations={})
    result['test_status'] = 'not_run'
    write_json(out/'results.json',result)
    if not args.skip_test:
        evaluate_saved_run(out)
    if cb.history:
        plot_history(out)
    env.close()
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--grid',type=int,choices=[4,7],default=7)
    p.add_argument('--timesteps',type=int)
    p.add_argument('--horizon',type=int)
    p.add_argument('--seed',type=int,default=123)
    p.add_argument('--run-name')
    p.add_argument('--evaluate-run',type=Path,help='Test an existing --skip-test run once, without retraining')
    p.add_argument('--dirt-profile',choices=['light','heavy'],default='heavy')
    p.add_argument('--observation',choices=['local','memory'],default='memory')
    p.add_argument('--reward-mode',choices=['progress','remaining'],default='progress')
    p.add_argument('--visit-bonus',type=float,default=.5)
    p.add_argument('--observe-bonus',type=float,default=.1)
    p.add_argument('--relocation-cost',type=float,default=60.)
    p.add_argument('--learning-rate',type=float,default=3e-4)
    p.add_argument('--ent-coef',type=float,default=.03)
    p.add_argument('--n-envs',type=int,default=8)
    p.add_argument('--threads',type=int,default=1)
    p.add_argument('--eval-freq',type=int,default=50_000)
    p.add_argument('--validation-episodes',type=int,default=32)
    p.add_argument('--eval-episodes',type=int,default=200)
    p.add_argument('--test-seed-start',type=int,default=1000000)
    p.add_argument('--patience',type=int,default=3,help='Consecutive perfect validations before stopping; 0 disables')
    p.add_argument('--skip-test',action='store_true',help='Tuning run; reserve final test set')
    p.add_argument('-f',help=argparse.SUPPRESS)  # IPython only; do not ignore mistyped experiment flags.
    args = p.parse_args(argv)
    for key in ['n_envs','threads','eval_freq','validation_episodes','eval_episodes']:
        if getattr(args,key)<1:
            p.error(f'{key} must be positive')
    if args.timesteps is not None and args.timesteps<1:
        p.error('timesteps must be positive')
    if args.horizon is not None and args.horizon<1:
        p.error('horizon must be positive')
    if args.patience<0:
        p.error('patience must be nonnegative')
    if set(range(90000,90000+args.validation_episodes)) & set(range(args.test_seed_start,args.test_seed_start+args.eval_episodes)):
        p.error('Validation and test seeds must not overlap')
    if args.evaluate_run:
        torch.set_num_threads(args.threads)
        evaluate_saved_run(args.evaluate_run)
    else:
        run(args)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
