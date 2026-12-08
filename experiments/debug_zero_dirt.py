"""Local-observation-only action interventions; hybrid diagnostics, not PPO results."""
import io,json,zipfile
from collections import Counter,deque
import sys
from pathlib import Path
import numpy as np
import torch
from scale50_diagnostics import load_env

ROOT=Path(__file__).resolve().parent
torch.set_num_threads(1)
base=next((ROOT/'logs/kaggle/parent_kl_v1/kl1').rglob('source_snapshot.py')).parent
ns=load_env((base/'source_snapshot.py').read_text())
cfg=json.loads((base/'manifest.json').read_text())['config']
cfg.update(replay_probability=0,max_steps=10000)
paths={'parent':ROOT/'logs/kaggle/scale_vf_multiseed_v2/s2/parent_model.zip',
       'kl0':next((ROOT/'logs/kaggle/parent_kl_v1/kl0').rglob('last_model.zip')),
       'kl1':base/'last_model.zip'}
out=ROOT/'reports/zero_dirt_debug';out.mkdir(exist_ok=True)
results=[]
for label,path in paths.items():
 with zipfile.ZipFile(path) as z:w=torch.load(io.BytesIO(z.read('policy.pth')),weights_only=True,map_location='cpu')
 def predict(obs):
  x=torch.tensor(obs,dtype=torch.float32);p='mlp_extractor.policy_net.'
  with torch.no_grad():
   h=torch.tanh(torch.nn.functional.linear(x[:14],w[p+'0.old_weight'],w[p+'0.bias'])+torch.nn.functional.linear(x[14:],w[p+'0.new_weight']))
   h=torch.tanh(torch.nn.functional.linear(h,w[p+'2.weight'],w[p+'2.bias']))
   return torch.softmax(torch.nn.functional.linear(h,w['action_net.weight'],w['action_net.bias']),-1).numpy()
 for mode in (('remembered_tail',) if '--memory' in sys.argv else ('baseline','local_dirt_priority')):
  e=ns['StandaloneCleaningRobotEnv'](ns['TaskConfig'](**cfg));obs,_=e.reset(seed=2026)
  changes=0;actions=Counter();opportunities=0;examples=[];first_zero=None;memory={};plans=0
  for t in range(10000):
   probs=predict(obs);a=int(probs.argmax());original=a
   # Decode only the existing nine local-status observation features.
   status=np.rint((obs[3:12]+1)*2.5).astype(int)
   dirty=status>2
   pos=tuple(int(round((float(x)+1)*49/2))+1 for x in obs[:2])
   offsets=((0,0),(-1,0),(0,1),(1,0),(0,-1),(-1,-1),(-1,1),(1,1),(1,-1))
   for st,(dr,dc) in zip(status,offsets):memory[(pos[0]+dr,pos[1]+dc)]=int(st)
   if dirty[0]:preferred=4
   else:
    candidates=[]
    for idx,act in ((1,0),(3,1),(2,2),(4,3)):
     if dirty[idx]:candidates.append(act)
    if not candidates:
     for idx,acts in ((5,(0,3)),(6,(0,2)),(7,(1,2)),(8,(1,3))):
      if dirty[idx]:
       for act in acts:
        local_idx={0:1,1:3,2:2,3:4}[act]
        if status[local_idx]>0:candidates.append(act)
    preferred=max(candidates,key=lambda x:probs[x]) if candidates else a
   if preferred!=a:
    opportunities+=1
    if len(examples)<12:examples.append(dict(step=t+1,position=e.pos,policy=e.ACTIONS[a],local_priority=e.ACTIONS[preferred],probabilities=probs.tolist(),local_status=status.tolist()))
   if mode=='local_dirt_priority':a=preferred
   if mode=='remembered_tail' and t>=8000:
    if dirty[0]:a=4
    else:
     targets={p for p,st in memory.items() if st>2}
     if not targets:
      targets={p for p,st in memory.items() if st>0 and any((p[0]+dr,p[1]+dc) not in memory for dr,dc in offsets[1:5])}
     queue=deque([(pos,[])]);seen={pos};route=[]
     while queue:
      cell,route0=queue.popleft()
      if cell in targets:route=route0;break
      for act,(dr,dc) in enumerate(((-1,0),(1,0),(0,1),(0,-1))):
       nxt=(cell[0]+dr,cell[1]+dc)
       if nxt not in seen and memory.get(nxt,0)>0:
        seen.add(nxt);queue.append((nxt,route0+[act]))
     if route:a=route[0];plans+=1
   changes+=int(a!=original);actions[e.ACTIONS[a]]+=1
   obs,_,_,_,info=e.step(a)
   if sum(e.dirt.values())==0 and first_zero is None:
    first_zero=t+1
  row=dict(model=label,mode=mode,steps=t+1,final_dirt=float(sum(e.dirt.values())),first_zero=first_zero,depletions=e.depletions,battery=e.battery,overrides=changes,planned_moves=plans,missed_local_opportunities=opportunities,actions=dict(actions),examples=examples)
  results.append(row);print(json.dumps({k:v for k,v in row.items() if k!='examples'}),flush=True)
  (out/('memory_results.json' if '--memory' in sys.argv else 'results.json')).write_text(json.dumps(results,indent=2))
