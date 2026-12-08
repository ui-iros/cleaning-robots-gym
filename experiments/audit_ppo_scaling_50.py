"""Measure losses/gradients on identical collected rollouts at three reward scales."""
import importlib.util,io,json,sys,zipfile
from pathlib import Path
import numpy as np
import torch
root=Path(__file__).resolve().parent
p=root/'kaggle/s1-50-tail4m-p10-lr1-s1-2m/train.py'
spec=importlib.util.spec_from_file_location('audit_train',p);ns=importlib.util.module_from_spec(spec);sys.modules[spec.name]=ns;spec.loader.exec_module(ns)
torch.set_num_threads(1)
parent=next((root/'logs/kaggle/visit_splitlr').rglob('checkpoint_4001792.zip'))
with zipfile.ZipFile(parent) as z:original=torch.load(io.BytesIO(z.read('policy.pth')),map_location='cpu',weights_only=True)
weights={k:v.clone() for k,v in original.items()}
for branch in ('policy_net','value_net'):
 prefix='mlp_extractor.'+branch+'.0.'
 weights[prefix+'weight']=torch.cat([weights.pop(prefix+'old_weight'),weights.pop(prefix+'new_weight')],1)
class Capture(ns.VisitedLRPPO):
 def train(self):pass
def norm(grads):return float(torch.sqrt(sum(g.square().sum() for g in grads if g is not None)))
results={}
for condition,replay in [('normal',0.),('tail',1.)]:
 cfg=json.loads(p.with_name('task.json').read_text());cfg['replay_probability']=replay
 env=ns.DummyVecEnv([lambda:ns.ScaleTrainingReward(ns.Monitor(ns.StandaloneCleaningRobotEnv(ns.TaskConfig(**cfg))),.01) for _ in range(8)])
 model=Capture('MlpPolicy',env,n_steps=256,batch_size=256,n_epochs=1,gamma=.995,gae_lambda=.995,ent_coef=.01,clip_range=.05,max_grad_norm=.5,seed=1,policy_kwargs=dict(net_arch=dict(pi=[128,128],vf=[128,128]),activation_fn=torch.nn.Tanh),verbose=0,device='cpu')
 model.policy.load_state_dict(weights)
 for network in (model.policy.mlp_extractor.policy_net,model.policy.mlp_extractor.value_net):network[0]=ns.SplitInput(network[0])
 model.learn(2048)
 buf=model.rollout_buffer
 # Cache identical minibatches; no parameter updates are performed.
 batches=list(buf.get(256));scale_rows=[]
 for factor in (.1,1.,10.):
  model.policy.load_state_dict(original)
  with torch.no_grad():model.policy.value_net.weight.mul_(factor);model.policy.value_net.bias.mul_(factor)
  actor=[v for n,v in model.policy.named_parameters() if not ('mlp_extractor.value_net.' in n or n.startswith('value_net.'))]
  critic=[v for n,v in model.policy.named_parameters() if 'mlp_extractor.value_net.' in n or n.startswith('value_net.')]
  measurements=[]
  for batch in batches:
   values,logp,entropy=model.policy.evaluate_actions(batch.observations,batch.actions.long().flatten());values=values.flatten()
   advantages=batch.advantages*factor;advantages=(advantages-advantages.mean())/(advantages.std()+1e-8)
   ratio=torch.exp(logp-batch.old_log_prob)
   pg=-torch.min(advantages*ratio,advantages*torch.clamp(ratio,.95,1.05)).mean()
   ent=-entropy.mean();vloss=torch.nn.functional.mse_loss(values,batch.returns*factor)
   pg_norm=norm(torch.autograd.grad(pg,actor,retain_graph=True,allow_unused=True))
   ent_norm=norm(torch.autograd.grad(.01*ent,actor,retain_graph=True,allow_unused=True))
   ga=torch.autograd.grad(pg+.01*ent,actor,retain_graph=True,allow_unused=True)
   gc=torch.autograd.grad(.5*vloss,critic,allow_unused=True)
   an,cn=norm(ga),norm(gc);clip=min(1.,.5/(np.hypot(an,cn)+1e-6))
   measurements.append(dict(actor_norm=an,critic_norm=cn,policy_gradient_norm=pg_norm,entropy_gradient_norm=ent_norm,shared_clip_factor=clip,value_loss=float(vloss.detach()),effective_actor_norm=an*clip))
  scale_rows.append(dict(reward_scale=.01*factor,critic_rescaled_consistently=True,**{k:float(np.mean([r[k] for r in measurements])) for k in measurements[0]}))
 v=buf.values.flatten();ret=buf.returns.flatten();adv=buf.advantages.flatten()
 results[condition]=dict(rollout_steps=2048,raw_reward_range=(buf.rewards.min()/.01,buf.rewards.max()/.01),value_mean=float(v.mean()),return_mean=float(ret.mean()),advantage_mean=float(adv.mean()),advantage_std=float(adv.std()),value_explained_variance=float(1-np.var(ret-v)/np.var(ret)),action_counts=np.bincount(buf.actions.astype(int).flatten(),minlength=7).tolist(),scaling=scale_rows)
 env.close()
out=root/'reports/reward_signal_audit';out.mkdir(exist_ok=True)
out.joinpath('gradient_audit.json').write_text(json.dumps(results,indent=2,default=float));print(json.dumps(results,indent=2,default=float))
