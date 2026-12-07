"""Trace one exact dynamic evaluation seed and check reward/battery code contracts."""
import json
from collections import Counter
import numpy as np
import torch
from debug_scale50_policy import load
from scale50_diagnostics import ROOT

torch.set_num_threads(1)
env,predict,_=load('s2-50x50-discharge1p0-s0-10m')
obs,_=env.reset(seed=1000000)
events=[];counts=Counter();first_depletion=None
for step in range(1,10001):
    action,_=predict(obs)
    before=dict(pos=env.pos,battery=env.battery)
    obs,r,_,_,info=env.step(action)
    counts[env.ACTIONS[action]]+=1
    if action==5 or info['battery_depleted']:
        events.append(dict(step=step,action=env.ACTIONS[action],**before,
                           depleted=bool(info['battery_depleted']),battery_after=env.battery))
    if info['battery_depleted'] and first_depletion is None:first_depletion=step
result=dict(seed=1000000,final_dirt=float(sum(env.dirt.values())),depletions=env.depletions,events=events,actions=dict(counts))
# Check all actions continue to pay global remaining penalty, and valid dock Charge works.
e,_,_=load('s1-50x50-np-entropy001-s0')
checks=[]
for a in range(7):
    e.reset(seed=2026);e.battery=5
    obs,reward,term,trunc,info=e.step(a)
    expected=-20*float(sum(e.dirt.values()))/(3*len(e.cleanable_cells))
    assert np.isclose(info['reward_parts']['global_cleanliness'],expected)
    assert np.isclose(reward,sum(info['reward_parts'].values()))
    if a==5:assert e.battery==10 and not info['battery_depleted']
    checks.append(dict(action=e.ACTIONS[a],global_penalty=expected,battery=e.battery))
result['code_checks']=checks
# The declared battery interval currently uses its lower endpoint, not a draw.
e.config.initial_battery=(20.,100.)
result['initial_battery_interval_probe']=[float(e.reset(seed=i)[0][2]) for i in range(3)]
result['initial_battery_interval_probe_units']='normalized observation; -0.6 means battery 20 every reset'
out=ROOT/'reports/scale50_tuning/dynamic_debug.json'
out.write_text(json.dumps(result,indent=2))
print(json.dumps(result,indent=2))
