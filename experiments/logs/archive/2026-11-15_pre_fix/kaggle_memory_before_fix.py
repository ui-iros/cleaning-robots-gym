"""Standalone PPO visited-map experiment.

Kaggle dependency cell:
    # !pip install -q stable-baselines3 gymnasium matplotlib
"""
from __future__ import annotations
import argparse,csv,json,sys,time
from pathlib import Path
import gymnasium as gym
import numpy as np
from gymnasium import spaces
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

class StandaloneCleaningRobotEnv(gym.Env):
    ACTIONS=("N","S","E","W","Clean","Charge","Stay")
    OFF=((0,0),(-1,0),(0,1),(1,0),(0,-1),(-1,-1),(-1,1),(1,1),(1,-1))
    def __init__(self,objective="average",seed=123,max_steps=2000,observed_ttl=100):
        super().__init__(); self.rows=self.cols=7; self.objective=objective; self.max_steps=max_steps; self.observed_ttl=observed_ttl; self.dock=(1,1); self.obstacles={(2,4),(3,6),(4,2),(5,5),(6,3)}; self.rng=np.random.default_rng(seed); self.action_space=spaces.Discrete(7); self.observation_space=spaces.Box(-1,1,(14,),dtype=np.float32)
    def reset(self,seed=None,options=None):
        if seed is not None:self.rng=np.random.default_rng(seed)
        cells=[(r,c) for r in range(1,8) for c in range(1,8)]; self.cleanable=[p for p in cells if p not in self.obstacles and p!=self.dock]; self.pos=self.dock; self.battery=100; self.dirt={p:int(self.rng.choice([0,1,2,3],p=[.45,.25,.20,.10])) for p in self.cleanable}; self.steps=0; self.odom=[0,0]; self.visited={self.pos}; self.observed={self.dock}; self.observed_age={self.dock:0}; self.memory_status={self.dock:1.0}; self.action_counts={a:0 for a in self.ACTIONS}; return self._obs(),{}
    def _status(self,p):
        if not(1<=p[0]<=7 and 1<=p[1]<=7) or p in self.obstacles:return 0.
        return 1. if p==self.dock else 2.+self.dirt.get(p,0)
    def _obs(self):
        for cell in list(self.observed_age):
            if cell == self.dock:
                continue
            self.observed_age[cell] += 1
            if self.observed_age[cell] > self.observed_ttl:
                self.observed_age.pop(cell, None)
                self.observed.discard(cell)
                self.memory_status.pop(cell, None)
        for dr,dc in self.OFF:
            cell=(self.pos[0]+dr,self.pos[1]+dc)
            if 1<=cell[0]<=7 and 1<=cell[1]<=7 and cell not in self.obstacles:self.observed.add(cell)
            if cell in self.observed and cell != self.dock:self.observed_age[cell]=0
            if cell in self.observed:
                self.memory_status[cell] = 1.0 if cell == self.dock else float(self.dirt.get(cell, 0)) / 3.0
        raw=np.array([(self.pos[0]-1)/6,(self.pos[1]-1)/6,self.battery,*[self._status((self.pos[0]+r,self.pos[1]+c)) for r,c in self.OFF],np.clip(self.odom[0],-3,3),np.clip(self.odom[1],-3,3)],dtype=np.float32); lo=np.array([0,0,0]+[0]*9+[-3,-3],dtype=np.float32); hi=np.array([1,1,100]+[5]*9+[3,3],dtype=np.float32); return np.clip(2*(raw-lo)/(hi-lo)-1,-1,1).astype(np.float32)
    def step(self,a):
        n=self.ACTIONS[int(a)]; self.action_counts[n]+=1; before=sum(self.dirt.values()); r=0.; d={"N":(-1,0),"S":(1,0),"E":(0,1),"W":(0,-1)}
        if n in d:
            dr,dc=d[n]; t=(self.pos[0]+dr,self.pos[1]+dc); r-=.5
            if 1<=t[0]<=7 and 1<=t[1]<=7 and t not in self.obstacles:self.pos=t; self.odom[0]+=dr; self.odom[1]+=dc
            self.battery=max(0,self.battery-1)
        elif n=="Clean":
            if self.pos==self.dock:r-=10
            else:
                level=self.dirt.get(self.pos,0)
                if level>0:
                    r+={1:120,2:160,3:200}[level]-2; self.dirt[self.pos]=level-1
                else:r-=6
            self.battery=max(0,self.battery-2)
        elif n=="Charge":
            if self.pos==self.dock:
                if self.battery>=100:r-=21
                else:r-=1; self.battery=min(100,self.battery+5)
            else:r-=31
        else:r-=8
        dep=self.battery==0 and self.pos!=self.dock
        if dep:r-=600; self.pos=self.dock; self.odom=[0,0]
        if self.pos==self.dock:self.odom=[0,0]
        self.visited.add(self.pos); after=sum(self.dirt.values()); ncell=max(1,len(self.cleanable)); r+=10*(before-after)/(3*ncell) if self.objective=="discounted" else -3*after/(3*ncell); self.steps+=1
        return self._obs(),float(r),False,self.steps>=self.max_steps,{"action":n,"total_dirt":after,"battery_depleted":dep}

class VisitedMapObservation(gym.Wrapper):
    def __init__(self,env):
        super().__init__(env); self.max_steps=env.max_steps; self.cells=[(r,c) for r in range(1,env.rows+1) for c in range(1,env.cols+1)]; self.idx={p:i for i,p in enumerate(self.cells)}; self.observation_space=spaces.Box(-1,1,(12+len(self.cells),),dtype=np.float32)
    def _map(self,o):
        m=np.full(len(self.cells),-1.0,dtype=np.float32)
        for p, status in self.env.memory_status.items():m[self.idx[p]]=status
        return np.r_[o[:-2],m].astype(np.float32)
    def __getattr__(self,name):
        # Keep environment diagnostics available to the standalone callback.
        # This forwards dirt, observed, battery, action_counts, etc.
        return getattr(self.env,name)
    def reset(self,**kw):o,i=self.env.reset(**kw);return self._map(o),i
    def step(self,a):o,r,t,tr,i=self.env.step(a);return self._map(o),r,t,tr,i

class ProgressEvalCallback(BaseCallback):
    def __init__(self,ev,out,freq=25000,episodes=10):super().__init__(0);self.ev=ev;self.out=Path(out);self.freq=freq;self.episodes=episodes;self.best_success=-float("inf");self.best_dirt=float("inf");self.best_reward=-float("inf")
    def _on_step(self):
        if self.num_timesteps%self.freq:return True
        rows=[]; counts={a:0 for a in StandaloneCleaningRobotEnv.ACTIONS}
        for e in range(self.episodes):
            o,_=self.ev.reset(seed=90000+self.num_timesteps+e); total=0; dep=0
            for _ in range(self.ev.max_steps):
                a,_=self.model.predict(o,deterministic=True);o,r,t,tr,i=self.ev.step(int(np.asarray(a).item()));total+=r;counts[i['action']]+=1;dep+=int(i['battery_depleted'])
                if t or tr:break
            rows.append((total,sum(self.ev.dirt.values()),dep))
        p=self.out/'progress_eval.csv'; new=not p.exists()
        with p.open('a',newline='') as f:
            w=csv.writer(f)
            if new:w.writerow(['timesteps','episodes','mean_reward','success_rate','mean_final_dirt','mean_depletions']+[f'eval_{a}' for a in counts])
            w.writerow([self.num_timesteps,self.episodes,np.mean([x[0] for x in rows]),np.mean([x[1]==0 for x in rows]),np.mean([x[1] for x in rows]),np.mean([x[2] for x in rows]),*[counts[a]/max(1,sum(counts.values())) for a in counts]])
        mean_reward=float(np.mean([x[0] for x in rows])); mean_dirt=float(np.mean([x[1] for x in rows])); mean_success=float(np.mean([x[1] == 0 for x in rows]));
        if mean_success > self.best_success or (mean_success == self.best_success and (mean_dirt < self.best_dirt or (mean_dirt == self.best_dirt and mean_reward > self.best_reward))):
            self.best_success, self.best_dirt, self.best_reward = mean_success, mean_dirt, mean_reward
            self.model.save(self.out / "best_model")
            (self.out / "best_checkpoint.json").write_text(json.dumps({"timesteps":self.num_timesteps,"success_rate":mean_success,"mean_final_dirt":mean_dirt,"mean_reward":mean_reward},indent=2),encoding="utf-8")
        print(f"[EVAL {self.num_timesteps:,}/{self.model._total_timesteps:,}] reward={mean_reward:.1f} success={mean_success:.0%} final_dirt={mean_dirt:.2f} best_success={self.best_success:.0%}",flush=True);return True

def save_plot(out, checkpoints, training_rewards, result):
    x=np.array([int(r["timesteps"]) for r in checkpoints]); reward=np.array([float(r["mean_reward"]) for r in checkpoints]); dirt=np.array([float(r["mean_final_dirt"]) for r in checkpoints]); success=np.array([float(r["success_rate"]) for r in checkpoints]); names=StandaloneCleaningRobotEnv.ACTIONS; last=checkpoints[-1]
    fig,ax=plt.subplots(2,3,figsize=(18,10),constrained_layout=True); ax[0,0].plot(training_rewards); ax[0,0].set_title("Training episode reward"); ax[0,1].plot(x,reward,marker="o"); ax[0,1].set_title("Checkpoint evaluation reward"); ax[0,2].plot(x,dirt,marker="o",color="tab:red"); ax[0,2].set_title("Checkpoint final dirt"); ax[1,0].plot(x,success,marker="o",color="tab:green"); ax[1,0].set_title("Checkpoint success rate"); ax[1,0].set_ylim(0,1.05); ax[1,1].bar(names,[result['last_evaluation']['action_fractions'].get(n,0) for n in names],alpha=.55,label='Last model'); ax[1,1].bar(names,[result['best_evaluation']['action_fractions'].get(n,0) for n in names],alpha=.55,label='Best model'); ax[1,1].set_title("Action distribution: last vs best"); ax[1,1].tick_params(axis='x',rotation=35); ax[1,1].legend(); ax[1,2].axis('off'); ax[1,2].text(.03,.97,"\n".join(["=== Last vs Best Model ===",f"Objective: {result['config']['objective']}",f"Timesteps: {result['config']['timesteps']:,}",f"Evaluation episodes: {result['evaluation']['episodes']}","",f"LAST success: {result['last_evaluation']['success_rate']:.1%}",f"LAST final dirt: {result['last_evaluation']['mean_final_dirt']:.2f}","",f"BEST success: {result['best_evaluation']['success_rate']:.1%}",f"BEST final dirt: {result['best_evaluation']['mean_final_dirt']:.2f}",f"BEST checkpoint: {result['best_checkpoint']['timesteps']:,}","", "Observation: local 3x3 + per-cell memory status"]),va='top',family='monospace'); fig.suptitle('Cleaning Robots PPO — status memory'); fig.savefig(out/'training_and_evaluation.png',dpi=150); plt.close(fig)

def evaluate_model(model, env, episodes):
    rewards=[]; finals=[]; actions={a:0 for a in StandaloneCleaningRobotEnv.ACTIONS}; cover=[]
    for ep in range(episodes):
        obs,_=env.reset(seed=50000+ep); total=0.
        for _ in range(env.max_steps):
            action,_=model.predict(obs,deterministic=True); obs,r,term,trunc,info=env.step(int(np.asarray(action).item())); total+=r; actions[info['action']]+=1
            if term or trunc: break
        rewards.append(total); finals.append(sum(env.dirt.values())); cover.append(len(env.observed)/max(1,len(env.cleanable)))
    return {'episodes':episodes,'mean_reward':float(np.mean(rewards)),'std_reward':float(np.std(rewards)),'success_rate':float(np.mean([x==0 for x in finals])),'mean_final_dirt':float(np.mean(finals)),'mean_coverage':float(np.mean(cover)),'action_counts':actions,'action_fractions':{k:v/max(1,sum(actions.values())) for k,v in actions.items()}}

def run(obj,steps,seed,eps):
    root = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd(); out=root/'logs'/'kaggle_memory'/f'7x7_memory_{obj}_seed{seed}_steps{steps}'; out.mkdir(parents=True,exist_ok=True); start=time.perf_counter(); tr=VisitedMapObservation(StandaloneCleaningRobotEnv(obj,seed)); ev=VisitedMapObservation(StandaloneCleaningRobotEnv(obj,seed+50000)); env=Monitor(tr,filename=str(out/'monitor.csv')); model=PPO('MlpPolicy',env,seed=seed,device='cpu',verbose=1,n_steps=1024,batch_size=256,n_epochs=10,learning_rate=3e-4,gamma=.99,gae_lambda=.95,ent_coef=.05,policy_kwargs={'net_arch':[128,128]}); callback=ProgressEvalCallback(ev,out); model.learn(total_timesteps=steps,callback=callback); model.save(out/'ppo_model')
    last_eval=evaluate_model(model,ev,eps); best_model=PPO.load(out/'best_model.zip',device='cpu'); best_eval=evaluate_model(best_model,ev,eps)
    result={'config':{'grid':'7x7','objective':obj,'timesteps':steps,'horizon':2000,'seed':seed,'dirt_mode':'discrete','initial_dirt_probs':[.45,.25,.20,.10],'observation':'local 3x3 + per-cell memory status','memory_status_encoding':{'unknown':-1.0,'clean':0.0,'dirt_q1':1/3,'dirt_q2':2/3,'dirt_q3':1.0,'dock':1.0},'observed_ttl':100,'dock_memory':'persistent','obstacle_cells_excluded':True,'eval_checkpoint_freq':25000,'eval_checkpoint_episodes':10},'runtime_seconds':time.perf_counter()-start,'training':{'timesteps':steps},'evaluation':{'episodes':eps},'last_evaluation':last_eval,'best_evaluation':best_eval,'best_checkpoint':{'timesteps':None,'mean_final_dirt':callback.best_dirt,'mean_reward':callback.best_reward},'model':str(out/'ppo_model.zip'),'best_model':str(out/'best_model.zip')}
    checkpoints=list(csv.DictReader((out/'progress_eval.csv').open(encoding='utf-8'))); training=[]
    with (out/'monitor.csv').open(encoding='utf-8') as f: next(f); training=[float(r['r']) for r in csv.DictReader(f) if r.get('r')]
    best_file=out/'best_checkpoint.json'
    if best_file.exists(): result['best_checkpoint']=json.loads(best_file.read_text(encoding='utf-8'))
    else: result['best_checkpoint']['timesteps']=min(checkpoints,key=lambda r:float(r['mean_final_dirt']))['timesteps']
    save_plot(out,checkpoints,training,result); (out/'best_evaluation.json').write_text(json.dumps(best_eval,indent=2),encoding='utf-8'); (out/'results.json').write_text(json.dumps(result,indent=2),encoding='utf-8'); print(json.dumps(result,indent=2)); env.close(); ev.close()

def main(argv=None):
    p=argparse.ArgumentParser();p.add_argument('--objective',choices=['average','discounted'],default='average');p.add_argument('--timesteps',type=int,default=2000000);p.add_argument('--seed',type=int,default=123);p.add_argument('--eval-episodes',type=int,default=100);a,_=p.parse_known_args(argv);run(a.objective,a.timesteps,a.seed,a.eval_episodes);return 0
if __name__=='__main__':
    flags={'--objective','--timesteps','--seed','--eval-episodes'}
    if any(x.split('=',1)[0] in flags for x in sys.argv[1:]):raise SystemExit(main())
    raise SystemExit(main(['--objective','average','--timesteps','2000000','--seed','123','--eval-episodes','100']))
