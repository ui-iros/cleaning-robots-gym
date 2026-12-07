"""Frozen-policy counterfactual tests; no training or production config changes."""
import json
from collections import Counter
import torch
from scale50_diagnostics import ROOT,load_env
from trace_last_policy import load_actor
from debug_scale50_policy import path_to

MODELS={
 'creditlong':('scale_credit','s1-50x50-credit-creditlong-s0-10m'),
}

def main():
 torch.set_num_threads(1)
 coverage=[];returns=[];dock_controls=[]
 for label,(group,slug) in MODELS.items():
  folder=next((ROOT/'logs/kaggle'/group/slug).rglob('manifest.json')).parent
  ns=load_env((folder/'source_snapshot.py').read_text());cfg=json.loads((folder/'manifest.json').read_text())['config']
  predict=load_actor(folder/'last_model.zip')
  def make():
   e=ns['StandaloneCleaningRobotEnv'](ns['TaskConfig'](**cfg));e.reset(seed=2026);return e
  for mode in ('normal','zero_energy'):
   e=make();e.max_steps=20000;e.battery=100.
   if mode=='zero_energy':
    for k in ('move_energy','clean_energy','stay_energy'):setattr(e.config,k,(0.,0.))
   visits=Counter();actions=Counter();points=[];first_clean=None;last_clean=0
   for t in range(1,20001):
    a,_=predict(e._obs());visits[e.pos]+=1;actions[e.ACTIONS[a]]+=1
    _,_,_,_,i=e.step(a)
    if i['dirt_removed']>0:last_clean=t
    if i['is_success'] and first_clean is None:first_clean=t
    if t in (6000,10000,20000):points.append(dict(step=t,dirt=float(sum(e.dirt.values())),depletions=e.depletions,visited=len(visits),battery=e.battery))
   coverage.append(dict(model=label,mode=mode,points=points,actions=dict(actions),first_full_clean=first_clean,last_clean=last_clean,top_positions=visits.most_common(4)))
   print(label,mode,points,flush=True)
  for dirt_mode in ('original','clean'):
   for pos in ((2,7),(10,10),(25,25),(48,48)):
    for battery_margin in (1.,5.,20.):
     e=make();e.pos=pos
     if dirt_mode=='clean':
      for p in e.cleanable_cells:e.dirt[p]=0.
     _,route=path_to(e,{e.dock});min_energy=len(route)*e.config.move_energy[0]
     battery=min_energy+battery_margin;e.battery=battery
     arrived=None;charged=False;dep=False;actions=Counter()
     for t in range(1,1001):
      a,_=predict(e._obs());before_pos=e.pos;before_battery=e.battery;actions[e.ACTIONS[a]]+=1
      _,_,_,_,info=e.step(a)
      if info['battery_depleted']:dep=True;break
      if e.pos==e.dock and arrived is None:arrived=t
      if before_pos==e.dock and a==5 and e.battery>before_battery:charged=True;break
     returns.append(dict(model=label,dirt_mode=dirt_mode,start_pos=pos,start_battery=battery,
       shortest_path_steps=len(route),minimum_energy=min_energy,arrived_step=arrived,
       charged=charged,depleted=dep,steps=t,actions=dict(actions),final_pos=e.pos))
  for battery in (0.,2.,5.,20.):
   e=make();e.battery=battery;a,p=predict(e._obs());_,_,_,_,info=e.step(a)
   dock_controls.append(dict(model=label,battery=battery,action=e.ACTIONS[a],charge_probability=float(p[5]),battery_after=e.battery))
 out=ROOT/'reports/coverage_return';out.mkdir(exist_ok=True)
 result=dict(protocol='Frozen argmax last models; 20k-step coverage; 1000-step return probes; scripted starts are out-of-distribution diagnostics. Zero energy holds battery at 100, so also changes battery observations. Relocation is never counted as successful return.',coverage=coverage,returns=returns,dock_controls=dock_controls)
 (out/'results.json').write_text(json.dumps(result,indent=2))
 for label in MODELS:
  for dirt_mode in ('original','clean'):
   rows=[r for r in returns if r['model']==label and r['dirt_mode']==dirt_mode]
   print(label,dirt_mode,'returned',sum(r['arrived_step'] is not None for r in rows),'charged',sum(r['charged'] for r in rows),'depleted',sum(r['depleted'] for r in rows),'of',len(rows),flush=True)

if __name__=='__main__':main()
