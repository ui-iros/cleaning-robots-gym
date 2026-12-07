"""Read-only dock interventions and sampled-policy diagnostics; no training."""
import io,json,zipfile
from pathlib import Path
from collections import Counter
import numpy as np
import torch
from scale50_diagnostics import load_env
torch.set_num_threads(1)
root=Path(__file__).resolve().parent
results={}
for label in ('slow','faster'):
    folder=next((root/'logs/kaggle/charge80'/label).rglob('last_model.zip')).parent
    ns=load_env((folder/'source_snapshot.py').read_text())
    cfg=json.loads((folder/'manifest.json').read_text())['config']
    cfg.update(charging_curriculum=False,replay_probability=0.,max_steps=10000)
    with zipfile.ZipFile(folder/'last_model.zip') as z:
        w=torch.load(io.BytesIO(z.read('policy.pth')),map_location='cpu',weights_only=True)
    def forward(obs):
        x=torch.as_tensor(obs,dtype=torch.float32)
        out=[]
        with torch.no_grad():
            for branch,head in [('policy_net','action_net'),('value_net','value_net')]:
                p='mlp_extractor.'+branch+'.'
                h=torch.tanh(torch.nn.functional.linear(x[:14],w[p+'0.old_weight'],w[p+'0.bias'])+torch.nn.functional.linear(x[14:],w[p+'0.new_weight']))
                h=torch.tanh(torch.nn.functional.linear(h,w[p+'2.weight'],w[p+'2.bias']))
                out.append(torch.nn.functional.linear(h,w[head+'.weight'],w[head+'.bias']))
        return torch.softmax(out[0],-1).numpy(),float(out[1].item())
    def env(b):
        return ns['StandaloneCleaningRobotEnv'](ns['TaskConfig'](**{**cfg,'initial_battery':(b,b)}))
    interventions=[]
    for b in (0.,5.,20.,100.):
        for a in range(7):
            e=env(b);obs,_=e.reset(seed=2026);p,v=forward(obs)
            nxt,r,_,_,info=e.step(a);_,vn=forward(nxt)
            interventions.append(dict(battery=b,action=e.ACTIONS[a],probability=float(p[a]),reward=r,reward_parts=info['reward_parts'],next_battery=e.battery,value=v,next_value=vn,one_step_td=.01*r+.995*vn-v))
    sampled=[]
    for seed in range(5):
        e=env(0.);obs,_=e.reset(seed=2026);rng=np.random.default_rng(seed);counts=Counter();first=None
        for t in range(10000):
            p,_=forward(obs);a=int(rng.choice(7,p=p/p.sum()));counts[e.ACTIONS[a]]+=1
            if a==5 and first is None:first=t+1
            obs,_,_,_,_=e.step(a)
        sampled.append(dict(seed=seed,first_charge=first,actions=dict(counts),depletions=e.depletions,final_dirt=float(sum(e.dirt.values()))))
    results[label]=dict(interventions=interventions,sampled_frozen_policy=sampled)
    print(label,json.dumps(results[label]),flush=True)
dest=root/'reports/charge80/value_diagnosis.json'
dest.write_text(json.dumps(results,indent=2))
