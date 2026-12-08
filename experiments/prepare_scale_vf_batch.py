"""Matched scale x value-loss continuation; preserve actor and rescale critic units."""
import base64,hashlib,json,zlib
from pathlib import Path
root=Path(__file__).resolve().parent
base=root/'kaggle/s1-50-tail4m-p0-lr1-s1-2m'
original=(base/'train.py').read_text()
parent=next((root/'logs/kaggle/visit_splitlr').rglob('checkpoint_4001792.zip'))
helper='''def rescale_critic_weights(weights, reward_scale):
    factor=reward_scale/.01
    for key in ('value_net.weight','value_net.bias'):
        weights[key]=weights[key]*factor
    return weights

'''
source=original.replace('class VisitedLRPPO(PPO):',helper+'class VisitedLRPPO(PPO):')
source=source.replace('    model.policy.load_state_dict(weights, strict=True)','    weights=rescale_critic_weights(weights,args.reward_scale)\n    model.policy.load_state_dict(weights, strict=True)')
source=source.replace('clip_range=args.clip_range, max_grad_norm=.5, target_kl=.01,','clip_range=args.clip_range, max_grad_norm=.5, target_kl=.01, vf_coef=VF_COEF,')
instrument='''    def train(self):
        original_clip=torch.nn.utils.clip_grad_norm_
        measurements=[]
        def measured_clip(parameters,max_norm,*args,**kwargs):
            norms={'actor':0.,'critic':0.}
            for name,p in self.policy.named_parameters():
                if p.grad is not None:
                    key='critic' if ('mlp_extractor.value_net.' in name or name.startswith('value_net.')) else 'actor'
                    norms[key]+=float(p.grad.detach().square().sum())
            total=original_clip(parameters,max_norm,*args,**kwargs)
            measurements.append(dict(actor_norm=norms['actor']**.5,critic_norm=norms['critic']**.5,clip_factor=min(1.,float(max_norm)/(float(total)+1e-6))))
            return total
        torch.nn.utils.clip_grad_norm_=measured_clip
        try:
            super().train()
        finally:
            torch.nn.utils.clip_grad_norm_=original_clip
        if measurements:
            with (self.diagnostic_out/'gradient.jsonl').open('a') as f:
                f.write(json.dumps(dict(timesteps=self.num_timesteps,**{k:float(np.mean([r[k] for r in measurements])) for k in measurements[0]}))+'\\n')

'''
source=source.replace('class ArrayDirt:',instrument+'class ArrayDirt:')
source=source.replace('    cb = LearningCurveCallback','    model.diagnostic_out=out\n    write_json(out/\'scale_vf_protocol.json\', dict(reward_scale=args.reward_scale, vf_coef=VF_COEF, parent_reward_scale=.01, critic_head_factor=args.reward_scale/.01, actor_initialization=\'unchanged\', replay_probability=config.replay_probability))\n    cb = LearningCurveCallback')
source=source.replace("actor_and_critic='all weights restored from diagnostic 4M visited checkpoint; split columns concatenated exactly'","actor_and_critic='actor preserved; critic output head rescaled to new reward units'")
assert source.count('target_kl=.01, vf_coef=VF_COEF,')==1
jobs=[]
for scale in (.01,.001):
 for vf in (.5,.05):
  slug=f's1-50-scale{str(scale).replace(".","p")}-vf{str(vf).replace(".","p")}-s1'
  src=source.replace('class VisitedLRPPO(PPO):',f'VF_COEF={vf}\n\nclass VisitedLRPPO(PPO):')
  compile(src,slug,'exec')
  args=json.loads((base/'launch_args.json').read_text())
  for flag,value in {'--run-name':slug,'--output-root':'/kaggle/working/scale_vf','--reward-scale':str(scale)}.items():args[args.index(flag)+1]=value
  cfg=json.loads((base/'task.json').read_text());assert cfg['replay_probability']==cfg['stay_cost']==cfg['blocked_move_penalty']==0
  nb=json.loads((base/'run.ipynb').read_text());meta=json.loads((base/'kernel-metadata.json').read_text());meta.update(id='chevin77/'+slug,title=slug)
  code="import base64,zlib,subprocess,sys\nfrom pathlib import Path\nsubprocess.run([sys.executable,'-m','pip','install','-q','stable-baselines3==2.9.2','gymnasium==1.2.0','matplotlib'],check=True)\n"
  code+=f"Path('/kaggle/working/parent_model.zip').write_bytes(base64.b64decode({base64.b64encode(parent.read_bytes()).decode()!r}))\nPath('/kaggle/working/train.py').write_bytes(zlib.decompress(base64.b64decode({base64.b64encode(zlib.compress(src.encode(),9)).decode()!r})))\nPath('/kaggle/working/task.json').write_text({json.dumps(cfg)!r})\nsubprocess.run([sys.executable,'-u','/kaggle/working/train.py']+{args!r},check=True)\n"
  nb['cells'][0]['source']=code.splitlines(True)
  dest=root/'kaggle'/slug;dest.mkdir(exist_ok=True)
  for name,obj in [('run.ipynb',nb),('task.json',cfg),('launch_args.json',args),('kernel-metadata.json',meta)]: (dest/name).write_text(json.dumps(obj,indent=2))
  (dest/'train.py').write_text(src)
  jobs.append(dict(id=meta['id'],directory=str(dest),reward_scale=scale,vf_coef=vf,critic_head_factor=scale/.01,parent_sha256=hashlib.sha256(parent.read_bytes()).hexdigest(),seed=1,timesteps=2000000,horizon=10000,n_envs=8,checkpoint_freq=250000,features=23,selection='last model; checkpoints diagnostic only'))
out=root/'reports/scale_vf';out.mkdir(exist_ok=True);(out/'batch.json').write_text(json.dumps(jobs,indent=2));print(json.dumps(jobs,indent=2))
