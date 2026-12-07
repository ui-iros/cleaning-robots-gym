"""Read-only frozen-policy trace; save coverage and discharge exposure."""
import ast
import collections
import dataclasses
import json
from pathlib import Path
import numpy as np
import gymnasium as gym
from gymnasium import spaces
from trace_last_policy import load_actor

root=Path(__file__).resolve().parent
p=next((root/'logs/kaggle/scale_discharge/s1-50x50-discharge1p0-s0-10m').rglob('manifest.json')).parent
tree=ast.parse((p/'source_snapshot.py').read_text())
tree.body=[n for n in tree.body if isinstance(n,ast.ClassDef) and n.name in ('TaskConfig','StandaloneCleaningRobotEnv')]
ns=dict(dataclass=dataclasses.dataclass,np=np,gym=gym,spaces=spaces)
exec(compile(tree,'saved_env','exec'),ns)
env=ns['StandaloneCleaningRobotEnv'](ns['TaskConfig'](**json.loads((p/'manifest.json').read_text())['config']))
obs,_=env.reset(seed=2026)
predict=load_actor(p/'last_model.zip')
initial=sum(env.dirt.values()); visits=collections.Counter(); actions=collections.Counter(); checkpoints=[]; charges=[]; depletion_steps=[]
low_steps=0
for step in range(10000):
    action,_=predict(obs)
    visits[env.pos]+=1;actions[env.ACTIONS[action]]+=1
    low_steps+=int(env.battery<=20)
    if action==5: charges.append(dict(step=step+1,pos=env.pos,battery=env.battery))
    obs,_,_,_,info=env.step(action)
    if info['battery_depleted']:depletion_steps.append(step+1)
    if (step+1)%1000==0:checkpoints.append(dict(step=step+1,dirt=sum(env.dirt.values()),coverage=len(set(visits)&set(env.cleanable_cells))/len(env.cleanable_cells),battery=env.battery))
result=dict(initial_dirt=initial,final_dirt=sum(env.dirt.values()),actions=dict(actions),low_battery_steps=low_steps,charge_events=charges,depletion_steps=depletion_steps,checkpoints=checkpoints,most_visited=[dict(pos=p,visits=n) for p,n in visits.most_common(10)])
out=root/'reports/stage1_scale_followup';out.mkdir(exist_ok=True,parents=True)
(out/'baseline_trajectory.json').write_text(json.dumps(result,indent=2))
print(json.dumps(result,indent=2))
