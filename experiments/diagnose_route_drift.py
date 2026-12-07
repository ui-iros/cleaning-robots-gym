"""Shared-state actor/critic comparison and finite-horizon route probes."""
import copy,io,json,zipfile
from collections import Counter
import torch
from scale50_diagnostics import ROOT,load_env
from trace_last_policy import load_actor
from debug_scale50_policy import path_to
torch.set_num_threads(1)
folder=next((ROOT/'logs/kaggle/energy_finetune/s1-50x50-energy50-g995-s0-5m').rglob('manifest.json')).parent
cfg=json.loads((folder/'manifest.json').read_text())['config'];cfg['replay_probability']=0
ns=load_env((folder/'source_snapshot.py').read_text())
paths={'4M':folder/'checkpoints/checkpoint_4001792.zip','5M':folder/'last_model.zip'}
actors={k:load_actor(p) for k,p in paths.items()};weights={}
for k,p in paths.items():
 with zipfile.ZipFile(p) as z:weights[k]=torch.load(io.BytesIO(z.read('policy.pth')),map_location='cpu',weights_only=True)
def value(k,o):
 w=weights[k];x=torch.as_tensor(o).reshape(1,-1)
 with torch.no_grad():
  for i in (0,2):x=torch.tanh(torch.nn.functional.linear(x,w[f'mlp_extractor.value_net.{i}.weight'],w[f'mlp_extractor.value_net.{i}.bias']))
  return float(torch.nn.functional.linear(x,w['value_net.weight'],w['value_net.bias']).item())
result={};states=[]
for label,actor in actors.items():
 e=ns['StandaloneCleaningRobotEnv'](ns['TaskConfig'](**cfg));e.reset(seed=2026)
 visits=Counter();flips=miss=0;examples=[]
 for t in range(10000):
  o=e._obs();a,p=actor(o);b,q=actors['5M' if label=='4M' else '4M'](o)
  flips+=a!=b;miss+=int(e.dirt.get(e.pos,0)>0 and a!=4);visits[e.pos]+=1
  if a!=b and len(examples)<3:examples.append(dict(step=t,pos=e.pos,battery=e.battery,action=e.ACTIONS[a],other=e.ACTIONS[b],p=p.tolist(),q=q.tolist(),values={k:value(k,o) for k in actors}))
  if t in (5000,7500):states.append((label,t,copy.deepcopy(e)))
  e.step(a)
 result[label]=dict(dirt=float(sum(e.dirt.values())),action_disagreements=int(flips),missed_clean=miss,first_divergences=examples,top_visits=visits.most_common(3))
probes=[]
for label,t,start in states:
 for mode in ('policy','nearest_then_policy'):
  e=copy.deepcopy(start);forced=[]
  if mode!='policy':
   target,forced=path_to(e,{p for p,d in e.dirt.items() if d>0});forced += [4]*int(e.dirt[target])
  ret=0
  for j in range(2000):
   a=forced[j] if j<len(forced) else actors[label](e._obs())[0]
   _,r,_,_,_=e.step(a);ret+=.995**j*r
  probes.append(dict(policy=label,step=t,mode=mode,forced_steps=len(forced),discounted_scaled_return=ret*.01,critic=value(label,start._obs()),dirt=float(sum(e.dirt.values())),depletions=e.depletions))
result['probes']=probes
result['limitations']='4M is the saved 36-dirt checkpoint, not unsaved 2.5M/16-dirt weights. Critic describes sampled-policy discounted return; argmax finite-horizon returns are not exact critic error targets.'
(ROOT/'reports/energy_finetune/route_drift.json').write_text(json.dumps(result,indent=2));print(json.dumps(result))
