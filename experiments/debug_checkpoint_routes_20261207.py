"""Matched frozen-policy checkpoint traces and explicit counterfactual route probes."""
import copy,csv,io,json,zipfile
from collections import Counter
from pathlib import Path
import numpy as np
import torch
from scale50_diagnostics import load_env
from debug_scale50_policy import path_to
torch.set_num_threads(1)
root=Path(__file__).resolve().parent
out=root/'reports/checkpoint_routes_20261207';out.mkdir(exist_ok=True)
folder=next((root/'logs/kaggle/visit_splitlr').rglob('last_model.zip')).parent
ns=load_env((folder/'source_snapshot.py').read_text())
cfg=json.loads((folder/'manifest.json').read_text())['config']
cfg.update(replay_probability=0,max_steps=30000)
if 'charging_curriculum' in cfg:cfg['charging_curriculum']=False
paths={'checkpoint4m':next(folder.rglob('checkpoint_4001792.zip')),'last5m':folder/'last_model.zip'}
weights={}
for k,p in paths.items():
 with zipfile.ZipFile(p) as z:weights[k]=torch.load(io.BytesIO(z.read('policy.pth')),map_location='cpu',weights_only=True)
def forward(label,obs):
 w=weights[label];x=torch.as_tensor(obs,dtype=torch.float32);outputs=[]
 with torch.no_grad():
  for branch,head in [('policy_net','action_net'),('value_net','value_net')]:
   p='mlp_extractor.'+branch+'.'
   h=torch.tanh(torch.nn.functional.linear(x[:14],w[p+'0.old_weight'],w[p+'0.bias'])+torch.nn.functional.linear(x[14:],w[p+'0.new_weight']))
   h=torch.tanh(torch.nn.functional.linear(h,w[p+'2.weight'],w[p+'2.bias']))
   outputs.append(torch.nn.functional.linear(h,w[head+'.weight'],w[head+'.bias']))
 return torch.softmax(outputs[0],-1).numpy(),float(outputs[1].item())
result={};snapshots={}
for label in paths:
 e=ns['StandaloneCleaningRobotEnv'](ns['TaskConfig'](**cfg));e.reset(seed=2026)
 visits=Counter();actions=Counter();seen=set();lastclean=0;disagree=0;examples=[];rows=[];on_dirty_nonclean=0
 for t in range(10000):
  obs=e._obs();p,v=forward(label,obs);q,vq=forward('last5m' if label=='checkpoint4m' else 'checkpoint4m',obs);a=int(p.argmax());b=int(q.argmax())
  if a!=b:
   disagree+=1
   if len(examples)<10:examples.append(dict(step=t+1,pos=e.pos,battery=e.battery,action=e.ACTIONS[a],other=e.ACTIONS[b],probabilities=p.tolist(),other_probabilities=q.tolist()))
  visits[e.pos]+=1;actions[e.ACTIONS[a]]+=1
  for dr,dc in e.LOCAL_OFFSETS:
   cell=(e.pos[0]+dr,e.pos[1]+dc)
   if e.dirt.get(cell,0)>0:seen.add(cell)
  on_dirty_nonclean+=int(e.dirt.get(e.pos,0)>0 and a!=4)
  rows.append(dict(step=t+1,row=e.pos[0],col=e.pos[1],battery=e.battery,dirt=sum(e.dirt.values()),action=e.ACTIONS[a],p_action=float(p[a]),value=v))
  if t in (0,5000,8000,9000):snapshots[(label,t)]=copy.deepcopy(e)
  _,_,_,_,info=e.step(a)
  if info['dirt_removed']>0:lastclean=t+1
 remaining=[dict(pos=pos,dirt=float(d),visits=visits[pos],seen=pos in seen) for pos,d in e.dirt.items() if d>0]
 result[label]=dict(last_clean_step=lastclean,remaining_dirt=float(sum(e.dirt.values())),depletions=e.depletions,actions=dict(actions),on_dirty_nonclean=on_dirty_nonclean,remaining=remaining,shared_state_action_disagreements=disagree,first_disagreements=examples)
 with (out/(label+'_trajectory.csv')).open('w',newline='') as f:
  writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
 print(label,json.dumps(result[label]),flush=True)
probes=[]
for (label,t),start in snapshots.items():
 if t not in (8000,9000):continue
 for mode in ('argmax','sampled','nearest_then_argmax'):
  e=copy.deepcopy(start);forced=[];rng=np.random.default_rng(2026)
  if mode=='nearest_then_argmax':
   target,forced=path_to(e,{p for p,d in e.dirt.items() if d>0});forced+= [4]*int(np.ceil(e.dirt[target]))
  ret=0;counts=Counter()
  for j in range(2000):
   p,v=forward(label,e._obs())
   a=forced[j] if j<len(forced) else (int(rng.choice(7,p=p/p.sum())) if mode=='sampled' else int(p.argmax()))
   counts[e.ACTIONS[a]]+=1;_,r,_,_,_=e.step(a);ret+=(.995**j)*r*.01
  probes.append(dict(model=label,start_step=t,mode=mode,forced_steps=len(forced),start_dirt=float(sum(start.dirt.values())),final_dirt=float(sum(e.dirt.values())),scaled_discounted_return=ret,critic=forward(label,start._obs())[1],depletions=e.depletions,actions=dict(counts)))
result['probes']=probes
tail_states=[]
for (label,t),e in snapshots.items():
 if label=='checkpoint4m' and t in (5000,8000,9000):
  tail_states.append(dict(step=t,pos=list(e.pos),battery=e.battery,dirt=[[list(p),float(d)] for p,d in e.dirt.items()],visited=[list(p) for p in sorted(e.visited)]))
(out/'tail_states.json').write_text(json.dumps(tail_states))
result['limitations']='Checkpoint is diagnostic, not selected final result. Forced shortest route uses privileged simulator state only to test whether better actions exist. One seeded sampled rollout is not a success-rate estimate. Greedy finite-horizon return is not the exact sampled-policy critic target.'
(out/'summary.json').write_text(json.dumps(result,indent=2))
print('PROBES',json.dumps(probes),flush=True)
