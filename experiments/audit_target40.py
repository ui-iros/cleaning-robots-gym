"""Frozen trajectory and observation/reward audit; no training changes."""
import copy,io,json,zipfile
from collections import Counter
import numpy as np
import torch
from scale50_diagnostics import ROOT,load_env
from trace_last_policy import load_actor
from debug_scale50_policy import path_to
torch.set_num_threads(1)
folder=next((ROOT/'logs/kaggle/targeted_curriculum/s1-50x50-target-p5-s0-5m').rglob('manifest.json')).parent
cfg=json.loads((folder/'manifest.json').read_text())['config'];cfg.update(replay_probability=0.,max_steps=30000)
ns=load_env((folder/'source_snapshot.py').read_text());env=ns['StandaloneCleaningRobotEnv'](ns['TaskConfig'](**cfg));env.reset(seed=2026)
predict=load_actor(folder/'last_model.zip')
with zipfile.ZipFile(folder/'last_model.zip') as z:weights=torch.load(io.BytesIO(z.read('policy.pth')),map_location='cpu',weights_only=True)
def value(o):
 x=torch.as_tensor(o).reshape(1,-1)
 with torch.no_grad():
  for i in (0,2):x=torch.tanh(torch.nn.functional.linear(x,weights[f'mlp_extractor.value_net.{i}.weight'],weights[f'mlp_extractor.value_net.{i}.bias']))
  return float(torch.nn.functional.linear(x,weights['value_net.weight'],weights['value_net.bias']).item())
states={};points=[];lastclean=0;firstdep=firstzero=None;miss=0;counts=Counter();visits=Counter();window=Counter()
for step in range(1,30001):
 a,p=predict(env._obs());miss+=int(env.dirt.get(env.pos,0)>0 and a!=4)
 if a==6 and not any(k not in (10000,15000) for k in states):states[step-1]=copy.deepcopy(env)
 visits[env.pos]+=1;window[env.pos]+=1;counts[env.ACTIONS[a]]+=1
 _,r,_,_,info=env.step(a)
 assert np.isclose(info['reward_parts']['global_cleanliness'],-20*sum(env.dirt.values())/(3*len(env.cleanable_cells)))
 assert np.isclose(r,sum(info['reward_parts'].values()))
 if info['dirt_removed']:lastclean=step
 if info['battery_depleted'] and firstdep is None:firstdep=step
 if sum(env.dirt.values())==0 and firstzero is None:firstzero=step
 if step in (10000,15000,20000,30000):
  points.append(dict(step=step,dirt=float(sum(env.dirt.values())),battery=env.battery,last_clean=lastclean,depletions=env.depletions,actions=dict(counts),window_unique_positions=len(window),window_top=window.most_common(4)))
  window.clear()
 if step in (10000,15000):states[step]=copy.deepcopy(env)
assert points[0]['dirt']==40
probes=[]
for step,e in states.items():
 original=e._obs();altered=copy.deepcopy(e);remote=0
 for pos,d in list(altered.dirt.items()):
  if max(abs(pos[0]-e.pos[0]),abs(pos[1]-e.pos[1]))>1:
   remote+=d;altered.dirt[pos]=0
 assert np.array_equal(original,altered._obs())
 a,p=predict(original);_,r,_,_,_=copy.deepcopy(e).step(a);_,r2,_,_,_=altered.step(a)
 _,route=path_to(e,{pos for pos,d in e.dirt.items() if d>0});target=e.pos
 outcomes=[]
 for mode in ('policy','nearest_then_policy','dock_then_policy'):
  sim=copy.deepcopy(e);forced=[]
  if mode=='nearest_then_policy':
   target,forced=path_to(sim,{pos for pos,d in sim.dirt.items() if d>0});forced += [4]*int(sim.dirt[target])
  if mode=='dock_then_policy':
   import math
   _,forced=path_to(sim,{sim.dock})
   forced += [5]*math.ceil((100-sim.battery+len(forced)*sim.config.move_energy[0])/5)
  ret=0
  for t in range(2000):
   act=forced[t] if t<len(forced) else predict(sim._obs())[0]
   _,rew,_,_,_=sim.step(act);ret+=.995**t*.01*rew
  outcomes.append(dict(mode=mode,forced_steps=len(forced),return_scaled=ret,dirt=float(sum(sim.dirt.values())),depletions=sim.depletions-e.depletions))
 probes.append(dict(step=step,pos=e.pos,battery=e.battery,nearest_distance=len(route),remote_dirt_removed=remote,
  identical_observation=True,actor_action=e.ACTIONS[a],probabilities=p.tolist(),critic=value(original),raw_reward=r,raw_reward_remote_clean=r2,outcomes=outcomes))
result=dict(points=points,first_depletion=firstdep,first_zero=firstzero,missed_clean_on_dirty_cell=miss,probes=probes,
 architecture={k:list(v.shape) for k,v in weights.items() if k.endswith('weight')},all_weights_finite=all(bool(torch.isfinite(v).all()) for v in weights.values()),
 limitations='Counterfactual remote dirt and guided route are diagnostic only. Finite argmax returns are not exact sampled-policy critic targets.')
out=ROOT/'reports/targeted_curriculum/actor_critic_audit.json';out.write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True)
