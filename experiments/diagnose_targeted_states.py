"""Find local dirt bypass states; verify finite-horizon route alternatives."""
import copy,json
import torch
from scale50_diagnostics import ROOT,load_env
from trace_last_policy import load_actor
from debug_scale50_policy import path_to
torch.set_num_threads(1)
folder=next((ROOT/'logs/kaggle/small_updates/s1-50x50-small-e1-lr1-s0-5m').rglob('manifest.json')).parent
cfg=json.loads((folder/'manifest.json').read_text())['config'];cfg['replay_probability']=0
ns=load_env((folder/'source_snapshot.py').read_text());e=ns['StandaloneCleaningRobotEnv'](ns['TaskConfig'](**cfg));e.reset(seed=2026)
predict=load_actor(folder/'last_model.zip');candidates=[];seen=set()
for _ in range(15000):e.step(predict(e._obs())[0])
remaining={pos for pos,d in e.dirt.items() if d>0}
e.reset(seed=2026)
for step in range(17000):
 a,p=predict(e._obs())
 if e.pos not in seen and e.dirt.get(e.pos,0)==0:
  nearby={ (e.pos[0]+dr,e.pos[1]+dc) for dr,dc in e.LOCAL_OFFSETS if (e.pos[0]+dr,e.pos[1]+dc) in remaining and e.dirt.get((e.pos[0]+dr,e.pos[1]+dc),0)>0 }
  if nearby:
   target,route=path_to(e,nearby)
   if len(route)<=3 and route[0]!=a:
    candidates.append((step,copy.deepcopy(e),target,route,p.tolist()));seen.add(e.pos)
 e.step(a)
if len(candidates)>12:
 candidates=[candidates[round(i*(len(candidates)-1)/11)] for i in range(12)]
rows=[];accepted=[]
for step,start,target,route,p in candidates:
 outcomes={}
 for mode in ('policy','toward_dirt'):
  env=copy.deepcopy(start);forced=route+[4]*int(env.dirt[target]) if mode=='toward_dirt' else []
  ret=0;longret=0;raw=0
  for t in range(2000):
   a=forced[t] if t<len(forced) else predict(env._obs())[0]
   _,r,_,_,_=env.step(a);ret+=.995**t*r;longret+=.999**t*r;raw+=r
  outcomes[mode]=dict(return_scaled=.01*ret,return_gamma999=.01*longret,undiscounted=.01*raw,dirt=float(sum(env.dirt.values())),depletions=env.depletions-start.depletions)
 better=outcomes['toward_dirt']['return_scaled']>outcomes['policy']['return_scaled']
 rows.append(dict(step=step,pos=start.pos,battery=start.battery,target=target,route=route,probabilities=p,better=better,outcomes=outcomes))
 if better:
  accepted.append(dict(step=step,pos=list(start.pos),battery=start.battery,dirt=[[list(pos),float(d)] for pos,d in start.dirt.items()]))
out=ROOT/'reports/targeted_curriculum';out.mkdir(exist_ok=True)
(out/'diagnosis.json').write_text(json.dumps(rows,indent=2));(out/'states.json').write_text(json.dumps(accepted))
print(json.dumps(dict(candidates=len(rows),accepted=len(accepted),rows=rows),indent=2))
