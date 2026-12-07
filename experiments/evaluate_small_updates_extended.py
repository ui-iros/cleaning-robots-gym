"""Extended deterministic last-policy evaluation, with original battery dynamics."""
import json
from collections import Counter
import torch
from scale50_diagnostics import ROOT,load_env
from trace_last_policy import load_actor

torch.set_num_threads(1)
results=[]
for lr in (1,3):
 slug=f's1-50x50-small-e1-lr{lr}-s0-5m'
 folder=next((ROOT/'logs/kaggle/small_updates'/slug).rglob('manifest.json')).parent
 ns=load_env((folder/'source_snapshot.py').read_text())
 cfg=json.loads((folder/'manifest.json').read_text())['config']
 cfg.update(max_steps=30000,replay_probability=0.,initial_battery=[100.,100.])
 e=ns['StandaloneCleaningRobotEnv'](ns['TaskConfig'](**cfg));e.reset(seed=2026)
 predict=load_actor(folder/'last_model.zip')
 visits=Counter();actions=Counter();points=[];firstdep=firstclean=None;lastclean=0;charges_before=charges_after=0
 for step in range(1,30001):
  a,_=predict(e._obs());visits[e.pos]+=1;actions[e.ACTIONS[a]]+=1
  before_battery=e.battery;before_deps=e.depletions;before_pos=e.pos
  _,_,_,_,info=e.step(a)
  if a==5 and before_pos==e.dock and e.battery>before_battery:
   charges_before+=int(before_deps==0);charges_after+=int(before_deps>0)
  if info['dirt_removed']:lastclean=step
  if info['battery_depleted'] and firstdep is None:firstdep=step
  dirt=float(sum(e.dirt.values()))
  if dirt==0 and firstclean is None:firstclean=step
  if step in (10000,15000,20000,25000,30000):
   points.append(dict(step=step,dirt=dirt,battery=e.battery,depletion_steps=e.depletions,
     last_clean=lastclean,visited_cleanable=len(set(visits)&set(e.cleanable_cells)),
     charge_before_depletion=charges_before,charge_after_depletion=charges_after,actions=dict(actions)))
 recorded=json.loads((folder/'final_trace_standard_b100.json').read_text())
 assert points[0]['dirt']==recorded['final_dirt'] and points[0]['depletion_steps']==recorded['depletions']
 result=dict(run=slug,first_depletion=firstdep,first_full_clean=firstclean,points=points,
   note='Frozen last model; only evaluation horizon extended. Depletion counter counts steps with battery zero away from dock, including repeated relocations, not independent episodes.')
 results.append(result);print(json.dumps(result),flush=True)
out=ROOT/'reports/small_updates/extended_evaluation.json';out.write_text(json.dumps(results,indent=2))
