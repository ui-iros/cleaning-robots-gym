"""Counterfactual diagnostic interventions, not changes to final policy/evaluation."""
import copy
import json
from collections import Counter
import torch
from debug_scale50_policy import load,path_to
from scale50_diagnostics import ROOT

torch.set_num_threads(1)
env,predict,_=load('s1-50x50-np-entropy001-s0')
obs,_=env.reset(seed=2026)
for step in range(1,10001):
    a,_=predict(obs)
    if a==6:break
    obs,*_=env.step(a)
start=copy.deepcopy(env)
rows=[]
for mode in ('unchanged','exclude_stay_diagnostic','restore_battery_only','guide_dock_and_charge','guide_nearest_dirt'):
    e=copy.deepcopy(start);forced=[]
    if mode=='restore_battery_only':e.battery=100.
    if mode=='guide_dock_and_charge':
        _,forced=path_to(e,{e.dock})
        # Enough Charge actions to refill; stop Charge when full.
        forced=forced+[5]*20
    if mode=='guide_nearest_dirt':
        target,forced=path_to(e,{p for p,d in e.dirt.items() if d>0})
        forced=forced+[4]*int(e.dirt[target])
    counts=Counter();dep=0;charge_away=0;invalid=0;first_dep=None
    for t in range(4000):
        a,p=predict(e._obs())
        if t<len(forced):
            a=forced[t]
            if a==5 and e.battery==100.:a=p.argmax().item()
        elif mode=='exclude_stay_diagnostic' and a==6:
            p[6]=-1;a=int(p.argmax())
        counts[e.ACTIONS[a]]+=1
        charge_away+=int(a==5 and e.pos!=e.dock)
        _,_,_,_,info=e.step(a)
        dep+=int(info['battery_depleted']);invalid+=int(info['blocked'])
        if info['battery_depleted'] and first_dep is None:first_dep=t+1
    rows.append(dict(mode=mode,additional_steps=4000,remaining=float(sum(e.dirt.values())),battery=e.battery,
                     depletions=dep,first_depletion_after_intervention=first_dep,
                     away_charges=charge_away,blocked=invalid,actions=dict(counts)))
result=dict(start_step=step,start_pos=start.pos,start_battery=start.battery,
            note='Artificial frozen-policy probes only. No retraining, checkpoint selection, or production action mask.',results=rows)
out=ROOT/'reports/scale50_tuning/interventions.json'
out.write_text(json.dumps(result,indent=2))
print(json.dumps(result,indent=2))
