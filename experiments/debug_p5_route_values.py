"""Actor/critic diagnostics, oracle return is not the on-policy value target."""
import io, zipfile
import numpy as np
from pathlib import Path
# Reuse setup and BFS without executing the earlier experiment loop.
setup=Path(__file__).with_name('debug_p5_returns.py').read_text().split('results=[]')[0]
exec(compile(setup,'diagnostic_setup','exec'))
with zipfile.ZipFile(folder/'last_model.zip') as z:
    weights=torch.load(io.BytesIO(z.read('policy.pth')),map_location='cpu',weights_only=True)
def value(obs):
    x=torch.tensor(obs,dtype=torch.float32)
    with torch.no_grad():
        for layer in (0,2):
            x=torch.tanh(torch.nn.functional.linear(x,weights[f'mlp_extractor.value_net.{layer}.weight'],weights[f'mlp_extractor.value_net.{layer}.bias']))
        return float(torch.nn.functional.linear(x,weights['value_net.weight'],weights['value_net.bias']).item())
start=copy.deepcopy(env)
pending=deque();rows=[]
while sum(env.dirt.values())>0:
    obs=env._obs();greedy,probs=predict(obs)
    if env.dirt.get(env.pos,0)>0:a=4
    else:
        if not pending:pending=deque(route(env,{p for p,d in env.dirt.items() if d>0}))
        a=pending.popleft()
    row=dict(step=len(rows)+1,pos=env.pos,battery=env.battery,dirt=float(sum(env.dirt.values())),
             oracle=env.ACTIONS[a],greedy=env.ACTIONS[greedy],oracle_probability=float(probs[a]),
             oracle_rank=int(1+np.sum(probs>probs[a])),value_scaled=value(obs))
    obs,r,_,_,_=env.step(a)
    row.update(reward_scaled=.01*r,td_scaled=.01*r+.995*value(obs)-row['value_scaled'])
    rows.append(row)
g=0.
for row in reversed(rows):
    g=row['reward_scaled']+.995*g
    row['oracle_return_scaled']=g
# Sampled-policy continuation estimates the policy value, unlike oracle return.
samples=[]
for seed in range(20):
    e=copy.deepcopy(start);rng=np.random.default_rng(seed);g=0.;actions=Counter()
    for t in range(2000):
        _,p=predict(e._obs());a=int(rng.choice(7,p=p/p.sum()))
        _,r,_,_,_=e.step(a);g+=(.995**t)*.01*r;actions[e.ACTIONS[a]]+=1
    samples.append(dict(seed=seed,return_scaled=g,dirt=float(sum(e.dirt.values())),depletions=e.depletions,actions=dict(actions)))
summary=dict(route_steps=len(rows),mismatches=sum(r['oracle']!=r['greedy'] for r in rows),
    low_probability_steps=sum(r['oracle_probability']<.05 for r in rows),
    initial_critic=rows[0]['value_scaled'],oracle_return=rows[0]['oracle_return_scaled'],
    sampled_return_mean=float(np.mean([s['return_scaled'] for s in samples])),
    sampled_return_std=float(np.std([s['return_scaled'] for s in samples])),
    sampled_final_dirt_mean=float(np.mean([s['dirt'] for s in samples])),
    sampled_final_dirt_min=min(s['dirt'] for s in samples),
    sampled_zero_count=sum(s['dirt']==0 for s in samples),first_steps=rows[:8])
(root/'reports/lowbattery_curriculum/p5_route_values.json').write_text(json.dumps(dict(summary=summary,route=rows,sampled=samples),indent=2))
print(json.dumps(summary,indent=2))
