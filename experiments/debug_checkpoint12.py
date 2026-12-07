import copy,json
from collections import Counter
import torch
from scale50_diagnostics import ROOT,load_env
from trace_last_policy import load_actor
from debug_scale50_policy import path_to
torch.set_num_threads(1)
folder=next((ROOT/'logs/kaggle/finetune50/s1-50x50-ft-p0-lr3-s0-5m').rglob('manifest.json')).parent
source=(folder/'source_snapshot.py').read_text();ns=load_env(source)
cfg=json.loads((folder/'manifest.json').read_text())['config'];cfg['replay_probability']=0
predict=load_actor(folder/'checkpoints/checkpoint_1001472.zip')
e=ns['StandaloneCleaningRobotEnv'](ns['TaskConfig'](**cfg));e.reset(seed=2026)
states={};visits=Counter();seen=set();lastclean=0;firstdep=None;missedclean=0
for t in range(1,10001):
 a,p=predict(e._obs());visits[e.pos]+=1
 for dr,dc in e.LOCAL_OFFSETS:seen.add((e.pos[0]+dr,e.pos[1]+dc))
 missedclean+=int(e.dirt.get(e.pos,0)>0 and a!=4)
 if t in (6001,7001,7501):states[t-1]=copy.deepcopy(e)
 _,_,_,_,info=e.step(a)
 if info['dirt_removed']:lastclean=t
 if info['battery_depleted'] and firstdep is None:firstdep=t
remaining=[dict(pos=p,dirt=float(d),visits=visits[p],seen=p in seen) for p,d in e.dirt.items() if d>0]
rows=[]
for step,start in states.items():
 for mode in ('policy','refill_once','guide_remaining'):
  e=copy.deepcopy(start);initialdep=e.depletions;forced=[]
  if mode=='refill_once':e.battery=100.
  for t in range(4000):
   if mode=='guide_remaining' and not forced and sum(e.dirt.values())>0:
    target,forced=path_to(e,{p for p,d in e.dirt.items() if d>0});forced += [4]*int(e.dirt[target])
   a=forced.pop(0) if forced else predict(e._obs())[0]
   e.step(a)
   if sum(e.dirt.values())==0:break
  rows.append(dict(step=step,mode=mode,start_dirt=float(sum(start.dirt.values())),start_battery=start.battery,
   dirt=float(sum(e.dirt.values())),depletions=e.depletions-initialdep,steps=t+1))
result=dict(last_clean=lastclean,first_depletion=firstdep,missed_clean_steps=missedclean,remaining=remaining,interventions=rows,
 note='Checkpoint diagnosis only. Refill and full-map routes are artificial probes, not valid policy success.')
out=ROOT/'reports/finetune50/checkpoint12_debug.json';out.write_text(json.dumps(result,indent=2));print(json.dumps(result))
