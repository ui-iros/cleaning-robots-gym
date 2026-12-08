import importlib.util,io,json,sys,zipfile
from pathlib import Path
import torch
root=Path(__file__).resolve().parent
jobs=json.loads((root/'reports/scale_vf/batch.json').read_text())
parent=next((root/'logs/kaggle/visit_splitlr').rglob('checkpoint_4001792.zip'))
with zipfile.ZipFile(parent) as z:original=torch.load(io.BytesIO(z.read('policy.pth')),map_location='cpu',weights_only=True)
torch.set_num_threads(1);results=[]
for i,job in enumerate(jobs):
 p=Path(job['directory'])/'train.py';spec=importlib.util.spec_from_file_location(f'scale_smoke{i}',p);ns=importlib.util.module_from_spec(spec);sys.modules[spec.name]=ns;spec.loader.exec_module(ns)
 cfg=json.loads(p.with_name('task.json').read_text());cfg['max_steps']=64
 env=ns.ScaleTrainingReward(ns.Monitor(ns.StandaloneCleaningRobotEnv(ns.TaskConfig(**cfg))),job['reward_scale'])
 model=ns.VisitedLRPPO('MlpPolicy',env,n_steps=16,batch_size=16,n_epochs=1,vf_coef=ns.VF_COEF,learning_rate=lambda p:3e-8+(3e-7-3e-8)*p,policy_kwargs=dict(net_arch=dict(pi=[128,128],vf=[128,128]),activation_fn=torch.nn.Tanh),verbose=0,device='cpu')
 w={k:v.clone() for k,v in original.items()}
 for branch in ('policy_net','value_net'):
  prefix='mlp_extractor.'+branch+'.0.';w[prefix+'weight']=torch.cat([w.pop(prefix+'old_weight'),w.pop(prefix+'new_weight')],1)
 model.policy.load_state_dict(w);obs,_=env.reset(seed=2026);x=torch.tensor(obs).reshape(1,-1)
 with torch.no_grad():before=model.policy.get_distribution(x).distribution.probs.clone();vbefore=model.policy.predict_values(x).clone()
 model.policy.load_state_dict(ns.rescale_critic_weights(w,job['reward_scale']))
 for network in (model.policy.mlp_extractor.policy_net,model.policy.mlp_extractor.value_net):network[0]=ns.SplitInput(network[0])
 with torch.no_grad():after=model.policy.get_distribution(x).distribution.probs;vafter=model.policy.predict_values(x)
 assert torch.allclose(before,after,atol=1e-7)
 assert torch.allclose(vafter,vbefore*job['critic_head_factor'],atol=1e-6)
 assert model.vf_coef==job['vf_coef']
 model.policy.optimizer=torch.optim.Adam([dict(params=[p],visited=n.endswith('new_weight')) for n,p in model.policy.named_parameters()],eps=1e-5)
 dest=root/'reports/scale_vf'/f'smoke{i}';dest.mkdir(exist_ok=True);model.diagnostic_out=dest;model.learn(64)
 assert (dest/'gradient.jsonl').exists()
 results.append(dict(id=job['id'],actor_max_error=float((before-after).abs().max()),critic_max_error=float((vafter-vbefore*job['critic_head_factor']).abs().max()),vf_coef=model.vf_coef,training_smoke_steps=64,gradient_logging=True))
(root/'reports/scale_vf/preflight.json').write_text(json.dumps(results,indent=2));print(json.dumps(results,indent=2))
