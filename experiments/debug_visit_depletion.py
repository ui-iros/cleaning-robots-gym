import io,json,zipfile
from pathlib import Path
from collections import Counter
import numpy as np
import torch
from scale50_diagnostics import load_env
root=Path(__file__).resolve().parent;torch.set_num_threads(1)
folder=next((root/'logs/kaggle/visit_splitlr').rglob('last_model.zip')).parent
ns=load_env((folder/'source_snapshot.py').read_text());cfg=json.loads((folder/'manifest.json').read_text())['config'];cfg.update(max_steps=30000,replay_probability=0.)
def load(path):
    with zipfile.ZipFile(path) as z:w=torch.load(io.BytesIO(z.read('policy.pth')),map_location='cpu',weights_only=True)
    def predict(obs):
        x=torch.tensor(obs,dtype=torch.float32)
        with torch.no_grad():
            prefix='mlp_extractor.policy_net.0.'
            x=torch.tanh(torch.nn.functional.linear(x[:14],w[prefix+'old_weight'],w[prefix+'bias'])+torch.nn.functional.linear(x[14:],w[prefix+'new_weight']))
            x=torch.tanh(torch.nn.functional.linear(x,w['mlp_extractor.policy_net.2.weight'],w['mlp_extractor.policy_net.2.bias']))
            p=torch.softmax(torch.nn.functional.linear(x,w['action_net.weight'],w['action_net.bias']),dim=-1).numpy()
        return int(p.argmax()),p
    return predict
actors={'4M':load(folder/'checkpoints/checkpoint_4001792.zip'),'last':load(folder/'last_model.zip')};results={}
for label,actor in actors.items():
    e=ns['StandaloneCleaningRobotEnv'](ns['TaskConfig'](**cfg));obs,_=e.reset(seed=2026)
    actions=Counter();points=[];events=[];lastclean=0;changed=[]
    for t in range(30000):
        a,p=actor(obs);other,q=actors['last' if label=='4M' else '4M'](obs)
        if a!=other and len(changed)<8:changed.append(dict(step=t+1,pos=e.pos,battery=e.battery,action=e.ACTIONS[a],other=e.ACTIONS[other],probs=p.tolist(),other_probs=q.tolist()))
        before=float(sum(e.dirt.values()));pos=e.pos;b=e.battery
        obs,r,_,_,info=e.step(a);actions[e.ACTIONS[a]]+=1
        if info['dirt_removed']:lastclean=t+1
        if info['battery_depleted'] and len(events)<5:events.append(dict(step=t+1,pos=pos,battery=b,action=e.ACTIONS[a],probs=p.tolist(),other_probs=q.tolist(),dirt=before))
        if t+1 in (10000,15000,20000,30000):points.append(dict(step=t+1,dirt=float(sum(e.dirt.values())),battery=e.battery,actions=dict(actions),depletions=e.depletions,lastclean=lastclean))
    results[label]=dict(points=points,first_depletions=events,first_differences=changed,remaining=[dict(pos=p,dirt=d) for p,d in e.dirt.items() if d>0])
    print(label,json.dumps(results[label]),flush=True)
(root/'reports/visit_splitlr/depletion_comparison.json').write_text(json.dumps(results,indent=2))
