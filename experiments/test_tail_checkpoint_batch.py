import importlib.util,io,json,sys,zipfile
from pathlib import Path
import numpy as np
import torch
root=Path(__file__).resolve().parent
jobs=json.loads((root/'reports/tail_checkpoint/batch.json').read_text())
torch.set_num_threads(1)
p=Path(jobs[2]['directory'])/'train.py'
spec=importlib.util.spec_from_file_location('tail_smoke',p);ns=importlib.util.module_from_spec(spec);sys.modules[spec.name]=ns;spec.loader.exec_module(ns)
cfg=json.loads(p.with_name('task.json').read_text());cfg.update(replay_probability=1.,max_steps=64)
env=ns.StandaloneCleaningRobotEnv(ns.TaskConfig(**cfg));obs,_=env.reset(seed=1)
states=json.loads((root/'reports/checkpoint_routes_20261207/tail_states.json').read_text())
matched=[s for s in states if tuple(s['pos'])==env.pos and s['battery']==env.battery]
assert len(matched)==1 and env.visited=={tuple(x) for x in matched[0]['visited']}
assert dict(env.dirt.items())=={tuple(k):v for k,v in matched[0]['dirt']}
parent=next((root/'logs/kaggle/visit_splitlr').rglob('checkpoint_4001792.zip'))
with zipfile.ZipFile(parent) as z:w=torch.load(io.BytesIO(z.read('policy.pth')),map_location='cpu',weights_only=True)
model=ns.VisitedLRPPO('MlpPolicy',env,n_steps=16,batch_size=16,n_epochs=1,learning_rate=lambda p:3e-8+(3e-7-3e-8)*p,policy_kwargs=dict(net_arch=dict(pi=[128,128],vf=[128,128]),activation_fn=torch.nn.Tanh),verbose=0,device='cpu')
for branch in ('policy_net','value_net'):
 prefix='mlp_extractor.'+branch+'.0.'
 w[prefix+'weight']=torch.cat([w.pop(prefix+'old_weight'),w.pop(prefix+'new_weight')],1)
model.policy.load_state_dict(w)
with torch.no_grad():before=model.policy.get_distribution(torch.tensor(obs).reshape(1,-1)).distribution.probs.clone()
for network in (model.policy.mlp_extractor.policy_net,model.policy.mlp_extractor.value_net):network[0]=ns.SplitInput(network[0])
with torch.no_grad():after=model.policy.get_distribution(torch.tensor(obs).reshape(1,-1)).distribution.probs
assert torch.allclose(before,after,atol=1e-7)
groups=[dict(params=[p],visited=n.endswith('new_weight')) for n,p in model.policy.named_parameters()]
model.policy.optimizer=torch.optim.Adam(groups,eps=1e-5)
model.learn(64)
for job in jobs:
 args=json.loads((Path(job['directory'])/'launch_args.json').read_text());a=float(args[args.index('--learning-rate')+1]);b=float(args[args.index('--final-learning-rate')+1]);assert a>b
assert 'charge_explore_probability' not in p.read_text()
result=dict(replay_state_restored=True,visited_history_restored=True,actor_load_max_error=float((before-after).abs().max()),ppo_training_smoke_steps=64,lr_endpoints_valid=True,no_forced_actions=True)
(root/'reports/tail_checkpoint/preflight.json').write_text(json.dumps(result,indent=2));print(json.dumps(result))
