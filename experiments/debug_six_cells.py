"""Trace last model, then inspect clean-cell encounters with its missed targets."""
import copy,json
from collections import Counter
from pathlib import Path
import torch
from scale50_diagnostics import load_env
from trace_last_policy import load_actor
root=Path(__file__).resolve().parent
folder=next((root/'logs/kaggle/fastbatch/ent001').rglob('last_model.zip')).parent
cfg=json.loads((folder/'manifest.json').read_text())['config']
cfg.update(replay_probability=0.,max_steps=30000,initial_battery=(100.,100.))
ns=load_env((folder/'source_snapshot.py').read_text())
e=ns['StandaloneCleaningRobotEnv'](ns['TaskConfig'](**cfg))
predict=load_actor(folder/'last_model.zip');torch.set_num_threads(1)
e.reset(seed=2026);counts=Counter();points=[];firststay=None;lastclean=None
for t in range(30000):
    a,p=predict(e._obs());before=float(sum(e.dirt.values()))
    if a==6 and firststay is None:
        firststay=dict(step=t+1,pos=e.pos,battery=e.battery,dirt=before,probs=p.tolist())
        staystate=copy.deepcopy(e)
    counts[e.ACTIONS[a]]+=1;e.step(a)
    if sum(e.dirt.values())<before:lastclean=t+1
    if (t+1)%1000==0:points.append(dict(step=t+1,dirt=float(sum(e.dirt.values())),battery=e.battery,actions=dict(counts)))
targets={p:d for p,d in e.dirt.items() if d>0}
e.reset(seed=2026);encounters={}
for t in range(16000):
    a,probs=predict(e._obs())
    for target in targets:
        dist=abs(target[0]-e.pos[0])+abs(target[1]-e.pos[1])
        if e.dirt.get(e.pos,0)==0 and (target not in encounters or dist<encounters[target]['distance']):
            toward=next((i for i,(dr,dc) in enumerate(e.DELTAS) if (e.pos[0]+dr,e.pos[1]+dc)==target),None)
            encounters[target]=dict(target=target,distance=dist,step=t+1,pos=e.pos,battery=e.battery,
                action=e.ACTIONS[a],toward=None if toward is None else e.ACTIONS[toward],
                toward_probability=None if toward is None else float(probs[toward]),probs=probs.tolist())
    e.step(a)
counterfactual=[]
for battery in (None,100.):
    trial=copy.deepcopy(staystate)
    if battery is not None:trial.battery=battery
    actions=Counter()
    for t in range(5000):
        a,_=predict(trial._obs());actions[trial.ACTIONS[a]]+=1;trial.step(a)
    counterfactual.append(dict(battery_override=battery,dirt=float(sum(trial.dirt.values())),actions=dict(actions),depletions=trial.depletions))
out=dict(first_stay=firststay,last_clean=lastclean,remaining=[dict(pos=p,dirt=d) for p,d in targets.items()],
    encounters=list(encounters.values()),points=points,battery_counterfactual=counterfactual)
dest=root/'reports/fastbatch/six_cells.json';dest.write_text(json.dumps(out,indent=2))
print(json.dumps({k:v for k,v in out.items() if k!='points'},indent=2))
