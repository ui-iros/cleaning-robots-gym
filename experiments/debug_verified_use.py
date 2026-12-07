"""Same-state checkpoint audit and visited-feature interventions, diagnostic only."""
import json
from pathlib import Path
import numpy as np
import torch
from scale50_diagnostics import load_env
from trace_last_policy import load_actor
root=Path(__file__).resolve().parent;torch.set_num_threads(1);results={}
for label,checkpoint in [('baseline','checkpoint_3000320.zip'),('visited','checkpoint_1501184.zip')]:
    folder=next((root/'logs/kaggle/verified_visit'/label).rglob('last_model.zip')).parent
    ns=load_env((folder/'source_snapshot.py').read_text())
    cfg=json.loads((folder/'manifest.json').read_text())['config'];cfg.update(max_steps=30000,replay_probability=0.)
    early=load_actor(folder/'checkpoints'/checkpoint);late=load_actor(folder/'last_model.zip')
    e=ns['StandaloneCleaningRobotEnv'](ns['TaskConfig'](**cfg));obs,_=e.reset(seed=2026)
    changed=[];interventions={mode:dict(flips=0,tv=0.,max_tv=0.) for mode in ('zero','unvisited','visited','invert')};points=[]
    for t in range(30000):
        a,p=early(obs);b,q=late(obs)
        if a!=b:changed.append(dict(step=t+1,pos=e.pos,early=e.ACTIONS[a],late=e.ACTIONS[b],battery=e.battery))
        if label=='visited':
            for mode,row in interventions.items():
                altered=obs.copy()
                altered[14:]=0 if mode=='zero' else -1 if mode=='unvisited' else 1 if mode=='visited' else -obs[14:]
                c,r=late(altered);tv=float(np.abs(q-r).sum()/2)
                row['flips']+=int(c!=b);row['tv']+=tv;row['max_tv']=max(row['max_tv'],tv)
        obs,_,_,_,_=e.step(a)
        if t+1 in (10000,20000,30000):points.append(dict(step=t+1,dirt=float(sum(e.dirt.values()))))
    for row in interventions.values():row['mean_tv']=row.pop('tv')/30000
    norms={}
    if label=='visited':
        import zipfile,io
        for name,path in [('early',folder/'checkpoints'/checkpoint),('last',folder/'last_model.zip')]:
            with zipfile.ZipFile(path) as z:w=torch.load(io.BytesIO(z.read('policy.pth')),map_location='cpu',weights_only=True)
            norms[name]={key:float(w[key][:,14:].norm()) for key in ('mlp_extractor.policy_net.0.weight','mlp_extractor.value_net.0.weight')}
    results[label]=dict(checkpoint=checkpoint,checkpoint_trace=points,changed_states=len(changed),first_changes=changed[:8],interventions=interventions if label=='visited' else {},new_weight_norms=norms)
    print(label,json.dumps(results[label]),flush=True)
out=root/'reports/verified_visit/feature_audit.json';out.write_text(json.dumps(results,indent=2))
