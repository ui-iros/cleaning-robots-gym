"""Matched finite-horizon counterfactuals; forced routes are diagnostics only."""
import copy,json,math
import torch
from scale50_diagnostics import ROOT,load_env
from trace_last_policy import load_actor
from debug_scale50_policy import path_to

torch.set_num_threads(1)
folder=next((ROOT/'logs/kaggle/return_dock/s1-50x50-return-charge20-s0-10m').rglob('manifest.json')).parent
cfg=json.loads((folder/'manifest.json').read_text())['config']
ns=load_env((folder/'source_snapshot.py').read_text())
env=ns['StandaloneCleaningRobotEnv'](ns['TaskConfig'](**cfg));env.reset(seed=2026)
predict=load_actor(folder/'last_model.zip')
states={}
for step in range(7501):
 if step in (5000,5800,7000,7500):states[step]=copy.deepcopy(env)
 a,_=predict(env._obs());env.step(a)
rows=[]
for step,start in states.items():
 for horizon in sorted(set([2000]+([6000-step] if step<6000 else []))):
  for mode in ('policy','nearest_dirt_then_policy','dock_charge_then_policy'):
   e=copy.deepcopy(start);e.max_steps=step+horizon;forced=[]
   if mode=='nearest_dirt_then_policy':
    target,forced=path_to(e,{p for p,d in e.dirt.items() if d>0})
    forced += [4]*math.ceil(e.dirt[target]/e.config.cleaning_amount[0])
   if mode=='dock_charge_then_policy':
    _,forced=path_to(e,{e.dock})
    arrival=e.battery-len(forced)*e.config.move_energy[0]
    forced += [5]*math.ceil((e.config.capacity-max(0,arrival))/e.config.charge_gain[0])
   ret=raw=0.;firstdep=None;initialdep=e.depletions
   for t in range(horizon):
    a=forced[t] if t<len(forced) else predict(e._obs())[0]
    _,r,_,_,info=e.step(a);ret+=.999**t*r;raw+=r
    if info['battery_depleted'] and firstdep is None:firstdep=t+1
   rows.append(dict(start_step=step,horizon=horizon,mode=mode,start_battery=start.battery,
    start_dirt=float(sum(start.dirt.values())),forced_steps=len(forced),discounted_return=ret,
    undiscounted_return=raw,final_dirt=float(sum(e.dirt.values())),depletions=e.depletions-initialdep,
    first_depletion=firstdep))
out=ROOT/'reports/return_dock/route_comparison.json'
out.write_text(json.dumps(dict(gamma=.999,reward_units='raw; training multiplies all by .01',
 note='Same saved state and horizon per comparison; no terminal bootstrap. Forced routes use full map and are not policy successes. Extended horizons exceed training horizon.',rows=rows),indent=2))
for r in rows:print(json.dumps(r))
