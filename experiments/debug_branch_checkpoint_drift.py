"""Compare checkpoint decisions on identical parent states and full trajectories."""
import json
from collections import Counter
from pathlib import Path
import numpy as np
import torch
from scale50_diagnostics import load_env
from trace_last_policy import load_actor
root=Path(__file__).resolve().parent
base=root/'kaggle/s1-50x50-branchpoint-branch-s0-5m'
ns=load_env((base/'train.py').read_text())
cfg=json.loads((base/'task.json').read_text());cfg.update(replay_probability=0.,max_steps=30000)
folder=next((root/'logs/kaggle/branchpoint/branch').rglob('last_model.zip')).parent
parent=next((root/'logs/kaggle/lowbattery_curriculum/p5').rglob('last_model.zip'))
models={'parent':parent,'0.5M':folder/'checkpoints/checkpoint_501760.zip','1M':folder/'checkpoints/checkpoint_1001472.zip','5M':folder/'last_model.zip'}
torch.set_num_threads(1)
actors={k:load_actor(p) for k,p in models.items()}
e=ns['StandaloneCleaningRobotEnv'](ns['TaskConfig'](**cfg));e.reset(seed=2026)
states=[];parent_actions=[]
for t in range(16000):
    obs=e._obs();a,_=actors['parent'](obs)
    states.append(obs.copy());parent_actions.append(a);e.step(a)
rows={}
for label,predict in actors.items():
    changes=[i+1 for i,o in enumerate(states) if predict(o)[0]!=parent_actions[i]]
    e=ns['StandaloneCleaningRobotEnv'](ns['TaskConfig'](**cfg));e.reset(seed=2026)
    counts=Counter();visits=set();points=[];first_diff=None
    for t in range(30000):
        a,_=predict(e._obs())
        if t<len(parent_actions) and first_diff is None and a!=parent_actions[t]:
            first_diff=dict(step=t+1,pos=e.pos,battery=e.battery,parent=e.ACTIONS[parent_actions[t]],current=e.ACTIONS[a])
        visits.add(e.pos);counts[e.ACTIONS[a]]+=1;e.step(a)
        if t+1 in (10000,20000,30000):points.append(dict(step=t+1,dirt=float(sum(e.dirt.values())),actions=dict(counts),depletions=e.depletions))
    rows[label]=dict(changed_parent_states=len(changes),first_changed_states=changes[:10],first_route_divergence=first_diff,points=points)
    print(label,json.dumps(rows[label]),flush=True)
out=root/'reports/branchpoint/checkpoint_drift.json';out.write_text(json.dumps(rows,indent=2))
