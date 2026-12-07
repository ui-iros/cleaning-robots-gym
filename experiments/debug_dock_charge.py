"""Fixed dock-start interventions; no training or forced charging."""
from pathlib import Path
import json
from collections import Counter
root=Path(__file__).resolve().parent
# Reuse split-layer actor loader without executing its trajectory loop.
setup=(root/'debug_visit_depletion.py').read_text().split("actors={'4M'")[0]
exec(compile(setup,'split_actor_setup','exec'))
results={}
for label,subdir in [('control','visit_splitlr'),('curriculum','visit_lowbattery')]:
    folder=next((root/'logs/kaggle'/subdir).rglob('last_model.zip')).parent
    ns=load_env((folder/'source_snapshot.py').read_text())
    cfg=json.loads((folder/'manifest.json').read_text())['config']
    cfg.update(replay_probability=0.,max_steps=2000)
    if 'charging_curriculum' in cfg:cfg['charging_curriculum']=False
    actor=load(folder/'last_model.zip');rows=[]
    for battery in (0.,5.,20.,100.):
        e=ns['StandaloneCleaningRobotEnv'](ns['TaskConfig'](**{**cfg,'initial_battery':(battery,battery)}))
        obs,_=e.reset(seed=2026);a,p=actor(obs);counts=Counter();first=[];charge_steps=[]
        for t in range(2000):
            a,probs=actor(obs)
            before=dict(step=t+1,pos=e.pos,battery=e.battery,action=e.ACTIONS[a])
            obs,r,_,_,info=e.step(a);counts[e.ACTIONS[a]]+=1
            if t<12:first.append({**before,'battery_after':e.battery,'depleted':info['battery_depleted']})
            if a==5:charge_steps.append(t+1)
        rows.append(dict(initial_battery=battery,initial_action=e.ACTIONS[int(p.argmax())],initial_probabilities=dict(zip(e.ACTIONS,map(float,p))),
            first_steps=first,actions=dict(counts),first_charge=charge_steps[0] if charge_steps else None,
            final_battery=e.battery,final_dirt=float(sum(e.dirt.values())),depletions=e.depletions))
    results[label]=rows
dest=root/'reports/visit_lowbattery/dock_charge.json';dest.write_text(json.dumps(results,indent=2))
for label,rows in results.items():
    for r in rows:print(json.dumps(dict(model=label,**{k:v for k,v in r.items() if k!='first_steps'})))
