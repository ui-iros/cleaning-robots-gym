"""Frozen checkpoint comparison on shared observations and deterministic trajectories."""
import json
from collections import Counter
import numpy as np
import torch
from scale50_diagnostics import ROOT,load_env
from trace_last_policy import load_actor

torch.set_num_threads(1)
folder=next((ROOT/'logs/kaggle/crossscale_followup_v2/s1-50x50-e001-b20-s0-10m').rglob('manifest.json')).parent
ns=load_env((folder/'source_snapshot.py').read_text())
cfg=json.loads((folder/'manifest.json').read_text())['config']
models={label:load_actor(folder/'checkpoints'/name) for label,name in [('9M','checkpoint_9000960.zip'),('10M','checkpoint_10000384.zip')]}
result={};shared=[]
for label,model in models.items():
    e=ns['StandaloneCleaningRobotEnv'](ns['TaskConfig'](**cfg));o,_=e.reset(seed=2026)
    counts=Counter();visits=Counter();points=[];charge=[];flips=0;divergences=[];kl=[];dirty_current=missclean=0
    for step in range(1,6001):
        a,p=model(o);b,q=models['10M' if label=='9M' else '9M'](o)
        flips+=int(a!=b);kl.append(float(np.sum(p*np.log((p+1e-12)/(q+1e-12)))))
        if a!=b and len(divergences)<5:
            divergences.append(dict(step=step,pos=e.pos,battery=e.battery,current=float(e.dirt.get(e.pos,0)),
                chosen=e.ACTIONS[a],other=e.ACTIONS[b],probabilities=p.tolist(),other_probabilities=q.tolist()))
        dirty_current+=int(e.dirt.get(e.pos,0)>0);missclean+=int(e.dirt.get(e.pos,0)>0 and a!=4)
        if a==5 and len(charge)<25:charge.append(dict(step=step,pos=e.pos,battery=e.battery))
        visits[e.pos]+=1;counts[e.ACTIONS[a]]+=1
        o,_,_,_,info=e.step(a)
        if step%1000==0:points.append(dict(step=step,dirt=float(sum(e.dirt.values())),visited=len(visits),battery=e.battery))
    result[label]=dict(final_dirt=float(sum(e.dirt.values())),depletions=e.depletions,actions=dict(counts),
        visited=len(visits),most_visited=visits.most_common(5),points=points,charges=charge,
        shared_state_action_disagreement=flips/6000,mean_KL=float(np.mean(kl)),first_disagreements=divergences,
        current_dirty_steps=dirty_current,nonclean_when_current_dirty=missclean)
# Probes from identical reset map at dock, and counterfactual dirt near the repeated loop.
probes=[]
for battery in [0,5,20,40,100]:
    e=ns['StandaloneCleaningRobotEnv'](ns['TaskConfig'](**cfg));e.reset(seed=2026);e.battery=battery
    probes.append(dict(battery=battery,policies={label:dict(action=e.ACTIONS[m(e._obs())[0]],p_charge=float(m(e._obs())[1][5])) for label,m in models.items()}))
result['dock_probes']=probes
out=ROOT/'reports/crossscale_followup/checkpoint_comparison.json'
out.write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
