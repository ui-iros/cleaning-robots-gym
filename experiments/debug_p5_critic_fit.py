"""Local critic-only calibration pilot, independent rollout holdout."""
import io,zipfile
import numpy as np
from pathlib import Path
setup=Path(__file__).with_name('debug_p5_returns.py').read_text().split('results=[]')[0]
exec(compile(setup,'setup','exec'))
with zipfile.ZipFile(folder/'last_model.zip') as z:
    w=torch.load(io.BytesIO(z.read('policy.pth')),map_location='cpu',weights_only=True)
critic=torch.nn.Sequential(torch.nn.Linear(14,128),torch.nn.Tanh(),torch.nn.Linear(128,128),torch.nn.Tanh(),torch.nn.Linear(128,1))
for dest,src in [(0,'mlp_extractor.value_net.0'),(2,'mlp_extractor.value_net.2'),(4,'value_net')]:
    critic[dest].load_state_dict({k:w[src+'.'+k] for k in ('weight','bias')})
actor_before={k:v.clone() for k,v in w.items() if 'policy_net' in k or 'action_net' in k}
datasets=[]
rollout_diagnostics=[]
for seeds in (range(8),range(100,104)):
    xs=[];ys=[];start_returns=[]
    for seed in seeds:
        e=copy.deepcopy(env);rng=np.random.default_rng(seed);obs=[];rewards=[]
        components=Counter();action_counts=Counter()
        for t in range(3000):
            o=e._obs();_,p=predict(o);a=int(rng.choice(7,p=p/p.sum()))
            _,r,_,_,info=e.step(a);obs.append(o);rewards.append(.01*r)
            action_counts[e.ACTIONS[a]]+=1
            components.update(info['reward_parts'])
        g=0.;targets=[]
        for r in reversed(rewards):g=r+.995*g;targets.append(g)
        targets=targets[::-1];start_returns.append(targets[0])
        rollout_diagnostics.append(dict(seed=seed,target_min=min(targets),target_max=max(targets),
            reward_min=min(rewards),reward_max=max(rewards),components=dict(components),
            actions=dict(action_counts),depletions=e.depletions,final_battery=e.battery))
        # Exclude final 1000 states to avoid material zero-tail bias.
        xs.extend(obs[:2000:8]);ys.extend(targets[:2000:8])
    datasets.append((torch.tensor(np.array(xs),dtype=torch.float32),torch.tensor(ys,dtype=torch.float32),start_returns))
def mse(data):
    with torch.no_grad():return float(((critic(data[0]).flatten()-data[1])**2).mean())
before=[mse(d) for d in datasets]
start_obs=torch.tensor(env._obs(),dtype=torch.float32)
with torch.no_grad():initial=float(critic(start_obs).item())
torch.manual_seed(0)
opt=torch.optim.Adam(critic.parameters(),lr=1e-4)
x,y,_=datasets[0]
for epoch in range(30):
    for idx in torch.randperm(len(x)).split(256):
        loss=((critic(x[idx]).flatten()-y[idx])**2).mean()
        opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(critic.parameters(),.5);opt.step()
with torch.no_grad():final=float(critic(start_obs).item())
assert all(torch.equal(w[k],v) for k,v in actor_before.items())
report=dict(scope='low-battery state and sampled continuations only; not global validation',train_rollouts=8,heldout_rollouts=4,
    rollout_steps=3000,retained_steps=2000,gamma=.995,epochs=30,critic_lr=1e-4,
    mse_before=dict(train=before[0],heldout=before[1]),mse_after=dict(train=mse(datasets[0]),heldout=mse(datasets[1])),
    start_value_before=initial,start_value_after=final,heldout_start_returns=datasets[1][2],actor_unchanged=True,
    rollout_diagnostics=rollout_diagnostics)
out=root/'reports/lowbattery_curriculum'
torch.save(critic.state_dict(),out/'critic_calibration_pilot.pt')
(out/'critic_calibration_pilot.json').write_text(json.dumps(report,indent=2))
print(json.dumps(report,indent=2))
